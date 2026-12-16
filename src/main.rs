/// Default UI server port; overridable with `--port`.
const DEFAULT_UI_PORT: u16 = 7860;

use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use qwen4_neon::{
    bench_suite, config, fa4_neon, gguf, memory_budget, metal_backend, neural_rag, pipeline,
    real_engine, tokenizer_qwen4, ui_server, vision,
};

use memory_budget::{
    parse_context_spec, parse_ram_spec, DrafterMode, MtpQuantMode, RamBudgetSpec, RamOverrides,
};
use neural_rag::{RagConfig, RagMode};
use real_engine::PrefillMode;

/// Shared parser for common RAM / Context / Drafter / 2-Zone flags across CLI subcommands.
/// Returns `Some(extra_consumed)` if `args[i]` was recognized (`0` for bool flag, `1` for flag+value).
fn try_parse_budget_flag(
    args: &[String],
    i: usize,
    ram_spec: &mut RamBudgetSpec,
    ram_overrides: &mut RamOverrides,
) -> Option<usize> {
    match args[i].as_str() {
        "--ram" => {
            if let Some(v) = args.get(i + 1) {
                *ram_spec = parse_ram_spec(v).expect("Invalid --ram argument");
                return Some(1);
            }
            Some(0)
        }
        "--ram-force" => {
            ram_overrides.force = true;
            Some(0)
        }
        "--ram-slots" => {
            if let Some(v) = args.get(i + 1) {
                ram_overrides.ram_slots = v.parse().ok();
                return Some(1);
            }
            Some(0)
        }
        "--kv-ram-cap" => {
            if let Some(v) = args.get(i + 1) {
                ram_overrides.kv_ram_cap = v.parse().ok();
                return Some(1);
            }
            Some(0)
        }
        "--kv-cold-ram" => {
            if let Some(v) = args.get(i + 1) {
                if let Ok(RamBudgetSpec::FixedBytes(b)) = parse_ram_spec(v) {
                    ram_overrides.kv_cold_ram_bytes = Some(b);
                }
                return Some(1);
            }
            Some(0)
        }
        "--kv-spill-path" => {
            if let Some(v) = args.get(i + 1) {
                ram_overrides.kv_spill_path = Some(PathBuf::from(v));
                return Some(1);
            }
            Some(0)
        }
        "--kv-eps" => {
            if let Some(v) = args.get(i + 1) {
                ram_overrides.kv_eps_override = v.parse::<f32>().ok().map(|e| e.clamp(0.0, 0.5));
                return Some(1);
            }
            Some(0)
        }
        "--drafter" => {
            if let Some(v) = args.get(i + 1) {
                ram_overrides.drafter_mode = DrafterMode::parse(v)
                    .expect("Invalid --drafter (expected 'auto', 'dflash2', or 'mtp')");
                return Some(1);
            }
            Some(0)
        }
        "--mtp-quant" => {
            if let Some(v) = args.get(i + 1) {
                ram_overrides.mtp_quant_mode = MtpQuantMode::parse(v)
                    .expect("Invalid --mtp-quant (expected 'auto', 'q2k', or 'native')");
                return Some(1);
            }
            Some(0)
        }
        "--max-context" => {
            if let Some(v) = args.get(i + 1) {
                ram_overrides.max_context_tokens =
                    Some(parse_context_spec(v).expect("Invalid --max-context argument"));
                return Some(1);
            }
            Some(0)
        }
        "--layer-scratch-only" => {
            ram_overrides.layer_scratch_only = true;
            Some(0)
        }
        "--scratch-slots" => {
            if let Some(v) = args.get(i + 1) {
                ram_overrides.scratch_slots_override = v.parse().ok();
                return Some(1);
            }
            Some(0)
        }
        "--no-split-overlap" => {
            ram_overrides.disable_split_overlap = true;
            Some(0)
        }
        "--spec-draft-max" => {
            if let Some(v) = args.get(i + 1) {
                ram_overrides.spec_max_draft = v.parse::<usize>().ok().map(|n| n.clamp(1, 7));
                return Some(1);
            }
            Some(0)
        }
        "--dflash-full-vocab" => {
            ram_overrides.dflash_full_vocab = Some(true);
            Some(0)
        }
        "--dflash-shortlist" => {
            ram_overrides.dflash_full_vocab = Some(false);
            Some(0)
        }
        "--io-threads" => {
            if let Some(v) = args.get(i + 1) {
                ram_overrides.io_threads = v.parse::<usize>().ok().map(|n| n.clamp(1, 16));
                return Some(1);
            }
            Some(0)
        }
        _ => None,
    }
}

/// Derives a default `.q4exp` filename beside a custom `--model` GGUF (stripping `-00001-of-0000N` shard suffix).
fn derive_q4exp_for_model(model_path: &Path) -> PathBuf {
    let parent = model_path.parent().unwrap_or_else(|| Path::new("models"));
    let stem = model_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("routed_experts");
    let clean_stem = if let Some((left, _)) = stem.rsplit_once("-of-") {
        if let Some((prefix, idx)) = left.rsplit_once('-') {
            if !idx.is_empty() && idx.chars().all(|c| c.is_ascii_digit()) {
                prefix
            } else {
                stem
            }
        } else {
            stem
        }
    } else {
        stem
    };
    parent.join(format!("{clean_stem}.q4exp"))
}

fn main() {
    let raw_args: Vec<String> = env::args().collect();

    // Parse global model path overrides (`--model`/`--shard1`, `--ple`/`--shard2`, `--q4exp`, `--tokenizer`, `--dflash`)
    // anywhere on the command line so ALL subcommands (`ui`, `chat`, `bench-suite`, `test-multi-needle`, `verify-metal`, `repack`)
    // work plug-and-play with `IQ3_XXS`, `Q4_K_M`, or any multi-shard GGUF quant!
    let mut dflash_path = PathBuf::from("models/dflash-Qwen4-35B-A3B-Q4_K_M.gguf");
    let mut shard1_path = PathBuf::from("models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf");
    let mut shard2_path = PathBuf::from("models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf");
    let mut q4exp_path = PathBuf::from("models/routed_experts.q4exp");
    let mut tiktoken_path = PathBuf::from("models/tokenizer/tiktoken.model");
    let mut mmproj_path = PathBuf::from(vision::MMPROJ_DEFAULT_PATH);
    let mut predictor_path: Option<PathBuf> = None;
    let mut rag_config = RagConfig::default();
    let mut custom_model = false;
    let mut custom_q4exp = false;
    let mut config_path: Option<PathBuf> = None;

    let mut args: Vec<String> = Vec::with_capacity(raw_args.len());
    if !raw_args.is_empty() {
        args.push(raw_args[0].clone());
    }
    let mut ri = 1usize;
    while ri < raw_args.len() {
        match raw_args[ri].as_str() {
            "--config" => {
                if let Some(v) = raw_args.get(ri + 1) {
                    config_path = Some(PathBuf::from(v));
                    ri += 2;
                    continue;
                }
            }
            "--model" | "--shard1" => {
                if let Some(v) = raw_args.get(ri + 1) {
                    shard1_path = PathBuf::from(v);
                    custom_model = true;
                    ri += 2;
                    continue;
                }
            }
            "--ple" | "--shard2" => {
                if let Some(v) = raw_args.get(ri + 1) {
                    shard2_path = PathBuf::from(v);
                    ri += 2;
                    continue;
                }
            }
            "--q4exp" => {
                if let Some(v) = raw_args.get(ri + 1) {
                    q4exp_path = PathBuf::from(v);
                    custom_q4exp = true;
                    ri += 2;
                    continue;
                }
            }
            "--tokenizer" => {
                if let Some(v) = raw_args.get(ri + 1) {
                    tiktoken_path = PathBuf::from(v);
                    ri += 2;
                    continue;
                }
            }
            "--dflash" => {
                if let Some(v) = raw_args.get(ri + 1) {
                    dflash_path = PathBuf::from(v);
                    ri += 2;
                    continue;
                }
            }
            "--mmproj" => {
                if let Some(v) = raw_args.get(ri + 1) {
                    mmproj_path = PathBuf::from(v);
                    ri += 2;
                    continue;
                }
            }
            "--predictor" => {
                if let Some(v) = raw_args.get(ri + 1) {
                    predictor_path = Some(PathBuf::from(v));
                    ri += 2;
                    continue;
                }
            }
            "--rag-model" => {
                if let Some(v) = raw_args.get(ri + 1) {
                    rag_config.model_path = Some(PathBuf::from(v));
                    ri += 2;
                    continue;
                }
            }
            "--rag-index" => {
                if let Some(v) = raw_args.get(ri + 1) {
                    rag_config.index_path = Some(PathBuf::from(v));
                    if rag_config.mode == RagMode::Off {
                        rag_config.mode = RagMode::Index;
                    }
                    ri += 2;
                    continue;
                }
            }
            "--rag-mode" => {
                if let Some(v) = raw_args.get(ri + 1) {
                    rag_config.mode = RagMode::parse(v)
                        .expect("Invalid --rag-mode (expected 'off', 'funnel', or 'index')");
                    ri += 2;
                    continue;
                }
            }
            "--rag-layers" => {
                if let Some(v) = raw_args.get(ri + 1) {
                    if let Ok(n) = v.parse::<usize>() {
                        rag_config.truncate_layers = n.clamp(1, 32);
                    }
                    ri += 2;
                    continue;
                }
            }
            "--rag-trigger" => {
                if let Some(v) = raw_args.get(ri + 1) {
                    if let Ok(n) = v.parse::<usize>() {
                        rag_config.funnel_trigger_tokens = n;
                    }
                    ri += 2;
                    continue;
                }
            }
            "--rag-top-k" => {
                if let Some(v) = raw_args.get(ri + 1) {
                    if let Ok(n) = v.parse::<usize>() {
                        rag_config.final_top_k = n.max(1);
                    }
                    ri += 2;
                    continue;
                }
            }
            _ => {}
        }
        args.push(raw_args[ri].clone());
        ri += 1;
    }
    if let Err(e) = config::init(config_path.as_deref()) {
        eprintln!("Invalid config: {e}");
        std::process::exit(2);
    }
    if custom_model && !custom_q4exp {
        q4exp_path = derive_q4exp_for_model(&shard1_path);
    }

    let dflash_path = dflash_path.as_path();
    let shard1_path = shard1_path.as_path();
    let shard2_path = shard2_path.as_path();
    let q4exp_path = q4exp_path.as_path();
    let tiktoken_path = tiktoken_path.as_path();

    let cmd = args.get(1).map(|s| s.as_str()).unwrap_or("real");

    match cmd {
        "exp0" => {
            pipeline::run_phase0_gate_kl_experiment();
        }
        "bench-dflash2" => {
            pipeline::run_real_dflash2_neon_benchmark(dflash_path)
                .expect("Failed to benchmark real DFlash2 GGUF");
        }
        "full-plan" => {
            pipeline::run_full_plan_neon_pipeline(dflash_path)
                .expect("Failed to run 40-layer Full Plan NEON pipeline");
        }
        "fa4" => {
            fa4_neon::run_fa4_verification_benchmark();
        }
        "repack" => {
            let src = args
                .get(2)
                .expect("Usage: qwen4-neon repack <shard1.gguf> <out.q4exp>");
            let dst = args
                .get(3)
                .expect("Usage: qwen4-neon repack <shard1.gguf> <out.q4exp>");
            println!("Repacking {src} -> 16KB-aligned {dst} ...");
            let hdr = gguf::repack_gguf_experts_to_q4exp(src, dst, 40, 256)
                .expect("GGUF -> .q4exp repack failed");
            println!(
                "Repacked {} layers x {} experts successfully!",
                hdr.num_layers, hdr.num_experts
            );
        }
        "verify-metal" => {
            real_engine::run_metal_vs_neon_verify_suite(
                shard1_path,
                shard2_path,
                q4exp_path,
                tiktoken_path,
            )
            .expect("Metal vs NEON verify suite failed");
        }
        "verify-vision" => {
            vision::run_vision_verify_and_benchmark(mmproj_path.as_path())
                .expect("Vision Metal GPU verify & benchmark suite failed");
        }
        "verify-rag" => {
            neural_rag::run_verify_rag_suite(
                rag_config.model_path.as_deref(),
                Some(tiktoken_path),
                rag_config.truncate_layers,
            )
            .expect("Stage-1 NeuralRAG parity & memory hygiene suite failed");
        }
        "repack-mlx-qwen35" => {
            let mlx_dir = args
                .get(2)
                .expect("Usage: qwen4-neon repack-mlx-qwen35 <mlx_snapshot_dir> <out.gguf>");
            let out_gguf = args
                .get(3)
                .expect("Usage: qwen4-neon repack-mlx-qwen35 <mlx_snapshot_dir> <out.gguf>");
            println!(
                "Repacking MLX 4-bit Qwen3.5 `{mlx_dir}` -> bit-exact Q4_1 GGUF `{out_gguf}` ..."
            );
            let s = neural_rag::repack_mlx_qwen35_to_gguf(Path::new(mlx_dir), Path::new(out_gguf))
                .expect("Failed repacking MLX Qwen3.5 snapshot to GGUF");
            println!(
                "Repacked {} layers ({} tensors, {:.2} GiB) in {:.1} ms (0 re-quantization loss!)",
                s.num_layers,
                s.num_tensors,
                s.output_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                s.elapsed_ms,
            );
        }
        "collect-trace" => {
            let mut corpus_paths: Vec<PathBuf> = Vec::new();
            let mut out_trace = PathBuf::from("models/qwen4_trace.q4trace");
            let mut max_samples = 12_288usize;
            let mut stride = 2usize;
            let mut ram_spec = RamBudgetSpec::FixedBytes(6 * memory_budget::GIB_U64);
            let mut ram_overrides = RamOverrides::default();
            let mut i = 2usize;
            while i < args.len() {
                if let Some(extra) =
                    try_parse_budget_flag(&args, i, &mut ram_spec, &mut ram_overrides)
                {
                    i += 1 + extra;
                    continue;
                }
                match args[i].as_str() {
                    "--corpus" => {
                        if let Some(v) = args.get(i + 1) {
                            for part in v.split(',') {
                                let trimmed = part.trim();
                                if !trimmed.is_empty() {
                                    corpus_paths.push(PathBuf::from(trimmed));
                                }
                            }
                            i += 1;
                        }
                    }
                    "--out" | "-o" => {
                        if let Some(v) = args.get(i + 1) {
                            out_trace = PathBuf::from(v);
                            i += 1;
                        }
                    }
                    "--max-samples" => {
                        if let Some(v) = args.get(i + 1) {
                            if let Ok(n) = v.parse::<usize>() {
                                max_samples = n.max(64);
                            }
                            i += 1;
                        }
                    }
                    "--stride" => {
                        if let Some(v) = args.get(i + 1) {
                            if let Ok(n) = v.parse::<usize>() {
                                stride = n.max(1);
                            }
                            i += 1;
                        }
                    }
                    _ => {}
                }
                i += 1;
            }
            if corpus_paths.is_empty() {
                corpus_paths.push(PathBuf::from("src"));
                corpus_paths.push(PathBuf::from("shaders"));
                corpus_paths.push(PathBuf::from("benchmarks/datasets/wikitext2_test.txt"));
                corpus_paths.push(PathBuf::from(
                    "benchmarks/datasets/mt_bench_questions.jsonl",
                ));
            }
            real_engine::expert_predictor::trace::run_collect_trace_corpus(
                shard1_path,
                shard2_path,
                q4exp_path,
                tiktoken_path,
                &corpus_paths,
                out_trace.as_path(),
                max_samples,
                stride,
                ram_spec,
                ram_overrides,
            )
            .expect("Failed collecting self-supervised .q4trace");
        }
        "train-predictor" => {
            let trace_in = args
                .get(2)
                .expect("Usage: qwen4-neon train-predictor <in.q4trace> <out.q4pred> [--rank 128] [--epochs 16] [--lr 0.0025]");
            let pred_out = args
                .get(3)
                .expect("Usage: qwen4-neon train-predictor <in.q4trace> <out.q4pred> [--rank 128] [--epochs 16] [--lr 0.0025]");
            let mut cfg = real_engine::expert_predictor::trainer::PredictorTrainConfig::default();
            let mut i = 4usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--rank" => {
                        if let Some(v) = args.get(i + 1) {
                            if let Ok(r) = v.parse::<usize>() {
                                cfg.rank = (r / 32 * 32)
                                    .clamp(32, real_engine::expert_predictor::MAX_PREDICTOR_RANK);
                            }
                            i += 1;
                        }
                    }
                    "--epochs" => {
                        if let Some(v) = args.get(i + 1) {
                            if let Ok(e) = v.parse::<usize>() {
                                cfg.epochs = e.max(1);
                            }
                            i += 1;
                        }
                    }
                    "--batch-size" => {
                        if let Some(v) = args.get(i + 1) {
                            if let Ok(b) = v.parse::<usize>() {
                                cfg.batch_size = b.clamp(16, 1024);
                            }
                            i += 1;
                        }
                    }
                    "--lr" => {
                        if let Some(v) = args.get(i + 1) {
                            if let Ok(lr) = v.parse::<f32>() {
                                cfg.lr = lr;
                            }
                            i += 1;
                        }
                    }
                    "--horizon" => {
                        if let Some(v) = args.get(i + 1) {
                            if let Ok(h) = v.parse::<usize>() {
                                cfg.horizon = h
                                    .clamp(1, real_engine::expert_predictor::MAX_PREDICTOR_HORIZON);
                            }
                            i += 1;
                        }
                    }
                    "--no-d2" => cfg.horizon = 1,
                    _ => {}
                }
                i += 1;
            }
            real_engine::expert_predictor::trainer::train_predictor_from_trace(
                Path::new(trace_in),
                Path::new(pred_out),
                &cfg,
            )
            .expect("Failed training .q4pred expert trajectory predictor");
        }
        "rag-index" => {
            let input_dir = args.get(2).expect(
                "Usage: qwen4-neon rag-index <dir_or_file> <out.q4rag> [--rag-model <qwen35.gguf>]",
            );
            let out_idx = args.get(3).expect(
                "Usage: qwen4-neon rag-index <dir_or_file> <out.q4rag> [--rag-model <qwen35.gguf>]",
            );
            let metal = metal_backend::MetalContext::init();
            let tok = tokenizer_qwen4::Qwen4Tokenizer::load_tiktoken(tiktoken_path)
                .expect("Failed to load tiktoken.model for rag-index");
            let summary = neural_rag::build_q4rag_index(
                &metal,
                &tok,
                &rag_config,
                Path::new(input_dir),
                Path::new(out_idx),
            )
            .expect("Failed building .q4rag index");
            println!(
                "Built .q4rag index `{out_idx}`: {} chunks | embed_dim={} (Qwen3.5 neural: {}) | {:.1} ms | Peak Metal Delta: +{:.1} MiB | Retained: {} B",
                summary.num_chunks,
                summary.embed_dim,
                summary.used_qwen35_neural,
                summary.elapsed_ms,
                summary.peak_metal_delta_bytes as f64 / (1024.0 * 1024.0),
                summary.retained_metal_delta_bytes,
            );
        }
        "ui" => {
            let mut host = std::env::var("QWEN4_UI_HOST")
                .ok()
                .filter(|v| !v.trim().is_empty())
                .unwrap_or_else(|| "127.0.0.1".to_string());
            let mut port: u16 = DEFAULT_UI_PORT;
            let mut ram_spec = RamBudgetSpec::Auto;
            let mut ram_overrides = RamOverrides {
                predictor_path: predictor_path.clone(),
                dflash_path: Some(dflash_path.to_path_buf()),
                ..Default::default()
            };
            let mut i = 2;
            while i < args.len() {
                if let Some(extra) =
                    try_parse_budget_flag(&args, i, &mut ram_spec, &mut ram_overrides)
                {
                    i += 1 + extra;
                    continue;
                }
                match args[i].as_str() {
                    "--host" => {
                        if let Some(v) = args.get(i + 1) {
                            host = v.clone();
                            i += 1;
                        }
                    }
                    "--port" | "-p" => {
                        if let Some(v) = args.get(i + 1) {
                            port = v.parse().unwrap_or(DEFAULT_UI_PORT);
                            i += 1;
                        }
                    }
                    "--top-k" => {
                        if let Some(v) = args.get(i + 1) {
                            ram_overrides.verify_top_k = v.parse().unwrap_or(6);
                            i += 1;
                        }
                    }
                    other => {
                        if let Ok(p) = other.parse::<u16>() {
                            port = p;
                        }
                    }
                }
                i += 1;
            }
            if rag_config.mode != RagMode::Off {
                ram_overrides.rag_enabled = true;
            }
            ui_server::run_telemetry_ui_server(
                shard1_path,
                shard2_path,
                q4exp_path,
                tiktoken_path,
                mmproj_path.as_path(),
                &host,
                port,
                ram_spec,
                ram_overrides,
                rag_config,
            )
            .expect("Failed to start Telemetry Web UI Server");
        }
        "test-kv-ssd" => {
            let mut kv_ram_cap = 1024usize;
            let mut target_tokens: Option<usize> = None;
            let mut prefill_mode = PrefillMode::Normal;
            let mut pos_idx = 0usize;
            let mut i = 2usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--ultra" | "--ultra-turbo" => prefill_mode = PrefillMode::UltraTurbo,
                    "--adaptive" | "--turbo" => prefill_mode = PrefillMode::Turbo,
                    "--exact" | "--normal" => prefill_mode = PrefillMode::Normal,
                    "--prefill-mode" => {
                        if let Some(v) = args.get(i + 1) {
                            prefill_mode = PrefillMode::parse(v)
                                .expect("Invalid --prefill-mode (expected 'exact'/'normal', 'adaptive'/'turbo', or 'ultra')");
                            i += 1;
                        }
                    }
                    other => {
                        if let Ok(n) = other.parse::<usize>() {
                            if pos_idx == 0 {
                                kv_ram_cap = n;
                            } else if pos_idx == 1 {
                                target_tokens = Some(n);
                            }
                            pos_idx += 1;
                        }
                    }
                }
                i += 1;
            }
            real_engine::run_kv_ssd_needle_test(
                shard1_path,
                shard2_path,
                q4exp_path,
                tiktoken_path,
                kv_ram_cap,
                target_tokens,
                prefill_mode,
            )
            .expect("KV SSD needle-in-a-haystack verification failed");
        }
        "test-multi-needle" => {
            let mut kv_ram_cap = 2048usize;
            let mut target_tokens = 16384usize;
            let mut prefill_mode = PrefillMode::Normal;
            let mut ram_spec = RamBudgetSpec::Auto;
            let mut ram_overrides = RamOverrides::default();
            let mut pos_idx = 0usize;
            let mut i = 2usize;
            while i < args.len() {
                if let Some(extra) =
                    try_parse_budget_flag(&args, i, &mut ram_spec, &mut ram_overrides)
                {
                    i += 1 + extra;
                    continue;
                }
                match args[i].as_str() {
                    "--ultra" | "--ultra-turbo" => prefill_mode = PrefillMode::UltraTurbo,
                    "--adaptive" | "--turbo" => prefill_mode = PrefillMode::Turbo,
                    "--exact" | "--normal" => prefill_mode = PrefillMode::Normal,
                    "--prefill-mode" => {
                        if let Some(v) = args.get(i + 1) {
                            prefill_mode = PrefillMode::parse(v).expect(
                                "Invalid --prefill-mode (expected 'exact', 'adaptive', or 'ultra')",
                            );
                            i += 1;
                        }
                    }
                    other => {
                        if let Ok(n) = other.parse::<usize>() {
                            if pos_idx == 0 {
                                kv_ram_cap = n;
                            } else if pos_idx == 1 {
                                target_tokens = n;
                            }
                            pos_idx += 1;
                        }
                    }
                }
                i += 1;
            }
            real_engine::run_multi_needle_code_zero_write_test(
                shard1_path,
                shard2_path,
                q4exp_path,
                tiktoken_path,
                kv_ram_cap,
                target_tokens,
                prefill_mode,
                ram_spec,
                ram_overrides,
            )
            .expect("Multi-needle code retrieval zero-write test failed");
        }
        "bench-suite" => {
            let mut opts = bench_suite::BenchSuiteOptions {
                predictor_path: predictor_path.clone(),
                dflash_path: Some(dflash_path.to_path_buf()),
                ..Default::default()
            };
            let mut i = 2usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--full" => opts.full_mode = true,
                    "--quick" => opts.full_mode = false,
                    "--ultra" | "--ultra-turbo" => opts.prefill_mode = PrefillMode::UltraTurbo,
                    "--adaptive" | "--turbo" => opts.prefill_mode = PrefillMode::Turbo,
                    "--exact" | "--normal" => opts.prefill_mode = PrefillMode::Normal,
                    "--prefill-mode" => {
                        if let Some(v) = args.get(i + 1) {
                            opts.prefill_mode = PrefillMode::parse(v)
                                .expect("Invalid --prefill-mode (expected 'exact'/'normal', 'adaptive'/'turbo', or 'ultra')");
                            i += 1;
                        }
                    }
                    "--top-k" => {
                        if let Some(v) = args.get(i + 1) {
                            opts.verify_top_k = v.parse().unwrap_or(6);
                            i += 1;
                        }
                    }
                    "--ram" => {
                        if let Some(v) = args.get(i + 1) {
                            opts.ram_spec = parse_ram_spec(v).expect("Invalid --ram argument");
                            i += 1;
                        }
                    }
                    "--ram-force" => opts.ram_force = true,
                    "--ram-slots" => {
                        if let Some(v) = args.get(i + 1) {
                            opts.ram_slots_override = v.parse().ok();
                            i += 1;
                        }
                    }
                    "--kv-ram-cap" => {
                        if let Some(v) = args.get(i + 1) {
                            opts.kv_ram_cap_override = v.parse().ok();
                            i += 1;
                        }
                    }
                    "--kv-cold-ram" => {
                        if let Some(v) = args.get(i + 1) {
                            if let Ok(RamBudgetSpec::FixedBytes(b)) = parse_ram_spec(v) {
                                opts.kv_cold_ram_bytes = Some(b);
                            }
                            i += 1;
                        }
                    }
                    "--kv-spill-path" => {
                        if let Some(v) = args.get(i + 1) {
                            opts.kv_spill_path = Some(std::path::PathBuf::from(v));
                            i += 1;
                        }
                    }
                    "--kv-eps" => {
                        if let Some(v) = args.get(i + 1) {
                            opts.kv_eps_override = v.parse::<f32>().ok().map(|e| e.clamp(0.0, 0.5));
                            i += 1;
                        }
                    }
                    "--drafter" => {
                        if let Some(v) = args.get(i + 1) {
                            opts.drafter_mode = DrafterMode::parse(v)
                                .expect("Invalid --drafter (expected 'auto', 'dflash2', or 'mtp')");
                            i += 1;
                        }
                    }
                    "--mtp-quant" => {
                        if let Some(v) = args.get(i + 1) {
                            opts.mtp_quant_mode = MtpQuantMode::parse(v).expect(
                                "Invalid --mtp-quant (expected 'auto', 'q2k', or 'native')",
                            );
                            i += 1;
                        }
                    }
                    "--max-context" => {
                        if let Some(v) = args.get(i + 1) {
                            opts.max_context_tokens = Some(
                                parse_context_spec(v).expect("Invalid --max-context argument"),
                            );
                            i += 1;
                        }
                    }
                    "--layer-scratch-only" => opts.layer_scratch_only = true,
                    "--scratch-slots" => {
                        if let Some(v) = args.get(i + 1) {
                            opts.scratch_slots_override = v.parse().ok();
                            i += 1;
                        }
                    }
                    "--no-split-overlap" => opts.disable_split_overlap = true,
                    "--spec-draft-max" => {
                        if let Some(v) = args.get(i + 1) {
                            opts.spec_max_draft = v.parse::<usize>().ok().map(|n| n.clamp(1, 7));
                            i += 1;
                        }
                    }
                    "--dflash-full-vocab" => opts.dflash_full_vocab = Some(true),
                    "--dflash-shortlist" => opts.dflash_full_vocab = Some(false),
                    "--io-threads" => {
                        if let Some(v) = args.get(i + 1) {
                            opts.io_threads = v.parse::<usize>().ok().map(|n| n.clamp(1, 16));
                            i += 1;
                        }
                    }
                    other if !other.starts_with("--") => {
                        opts.filter = other.to_string();
                    }
                    _ => {}
                }
                i += 1;
            }
            bench_suite::run_post_kernel_benchmark_suite(
                shard1_path,
                shard2_path,
                q4exp_path,
                tiktoken_path,
                opts,
            )
            .expect("Post-kernel Metal GPU benchmark suite failed");
        }
        "chat" => {
            let default_prompt = "Giải thích ngắn gọn bằng tiếng Việt vì sao Apple Silicon Unified Memory kết hợp Metal GPU và NVMe F_NOCACHE giúp chạy mô hình MoE 35B nhanh với ít RAM, kèm 1 hàm Rust ngắn minh họa.";
            let mut prompt_owned: Option<String> = None;
            let mut prompt_arg_idx = 2usize;
            if args.get(2).map(|s| s.as_str()) == Some("--prompt-file") {
                if let Some(p) = args.get(3) {
                    prompt_owned = Some(
                        fs::read_to_string(p)
                            .unwrap_or_else(|e| panic!("Failed reading --prompt-file `{p}`: {e}")),
                    );
                    prompt_arg_idx = 4;
                }
            }
            let prompt_inline = if prompt_owned.is_none() {
                args.get(2)
                    .filter(|s| !s.starts_with("--"))
                    .map(|s| s.as_str())
                    .unwrap_or(default_prompt)
            } else {
                ""
            };
            let mut max_tokens = 128usize;
            let mut use_speculative = true;
            let mut verify_top_k = 6usize;
            let mut ram_spec = RamBudgetSpec::Auto;
            let mut ram_overrides = RamOverrides::default();
            let mut prefill_mode = PrefillMode::Normal;
            let mut images: Vec<PathBuf> = Vec::new();
            let mut vision_mode: Option<vision::VisionMode> = None;
            let mut vision_max_pixels: Option<usize> = None;
            let mut vision_full_load = false;

            let mut i = if prompt_owned.is_some() {
                prompt_arg_idx
            } else if args.get(2).map(|s| s.starts_with("--")).unwrap_or(false) {
                2
            } else {
                3
            };
            while i < args.len() {
                if let Some(extra) =
                    try_parse_budget_flag(&args, i, &mut ram_spec, &mut ram_overrides)
                {
                    i += 1 + extra;
                    continue;
                }
                match args[i].as_str() {
                    "--prompt-file" => {
                        if let Some(v) = args.get(i + 1) {
                            prompt_owned = Some(fs::read_to_string(v).unwrap_or_else(|e| {
                                panic!("Failed reading --prompt-file `{v}`: {e}")
                            }));
                            i += 1;
                        }
                    }
                    "--greedy" => use_speculative = false,
                    "--speculative" => use_speculative = true,
                    "--ultra" | "--ultra-turbo" => prefill_mode = PrefillMode::UltraTurbo,
                    "--adaptive" | "--turbo" => prefill_mode = PrefillMode::Turbo,
                    "--exact" | "--normal" => prefill_mode = PrefillMode::Normal,
                    "--prefill-mode" => {
                        if let Some(v) = args.get(i + 1) {
                            prefill_mode = PrefillMode::parse(v)
                                .expect("Invalid --prefill-mode (expected 'exact'/'normal', 'adaptive'/'turbo', or 'ultra')");
                            i += 1;
                        }
                    }
                    "--image" | "-i" => {
                        if let Some(v) = args.get(i + 1) {
                            images.push(PathBuf::from(v));
                            i += 1;
                        }
                    }
                    "--vision-mode" => {
                        if let Some(v) = args.get(i + 1) {
                            vision_mode = Some(vision::VisionMode::parse(v).expect(
                                "Invalid --vision-mode (expected 'hybrid', 'vit', or 'ocr')",
                            ));
                            i += 1;
                        }
                    }
                    "--vision-max-pixels" => {
                        if let Some(v) = args.get(i + 1) {
                            if let Ok(px) = v.parse::<usize>() {
                                vision_max_pixels = Some(
                                    px.clamp(vision::DEFAULT_MIN_PIXELS, vision::HARD_MAX_PIXELS),
                                );
                            }
                            i += 1;
                        }
                    }
                    "--vision-full-load" => vision_full_load = true,
                    "--top-k" => {
                        if let Some(v) = args.get(i + 1) {
                            verify_top_k = v.parse().unwrap_or(6);
                            i += 1;
                        }
                    }
                    "--max-tokens" => {
                        if let Some(v) = args.get(i + 1) {
                            max_tokens = v.parse().unwrap_or(128);
                            i += 1;
                        }
                    }
                    other => {
                        if let Ok(n) = other.parse::<usize>() {
                            max_tokens = n;
                        }
                    }
                }
                i += 1;
            }

            if rag_config.mode != RagMode::Off {
                ram_overrides.rag_enabled = true;
            }
            ram_overrides.verify_top_k = verify_top_k;
            ram_overrides.predictor_path = predictor_path.clone();
            ram_overrides.dflash_path = Some(dflash_path.to_path_buf());
            let prompt_ref: &str = prompt_owned.as_deref().unwrap_or(prompt_inline);
            real_engine::run_real_chat_generation_with_options(real_engine::ChatRunOptions {
                shard1_path,
                shard2_path,
                q4exp_path,
                tiktoken_path,
                mmproj_path: mmproj_path.as_path(),
                prompt: prompt_ref,
                images: &images,
                vision_mode,
                vision_max_pixels,
                vision_full_load,
                max_new_tokens: max_tokens,
                use_speculative,
                verify_top_k,
                ram_spec,
                ram_overrides,
                prefill_mode,
                rag_config,
            })
            .expect("Real-weight Metal chat generation failed");
        }
        _ => {
            real_engine::run_metal_vs_neon_verify_suite(
                shard1_path,
                shard2_path,
                q4exp_path,
                tiktoken_path,
            )
            .expect("Metal vs NEON verify suite failed");
            real_engine::run_real_chat_generation_with_budget(
                shard1_path,
                shard2_path,
                q4exp_path,
                tiktoken_path,
                "Viết một hàm Rust tính dãy Fibonacci bằng vòng lặp và giải thích ngắn gọn độ phức tạp thời gian, không gian bằng tiếng Việt.",
                96,
                true,
                6,
                RamBudgetSpec::Auto,
                RamOverrides::default(),
                PrefillMode::Normal,
            )
            .expect("Real-weight Metal chat generation failed");
        }
    }
}
