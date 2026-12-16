#![allow(dead_code, clippy::too_many_arguments, clippy::needless_range_loop)]

use std::fs;
use std::io::{self, Write};
use std::path::Path;
use std::process::Command;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::fa4_neon::{flash_attention4_qsa_int8_gqa_neon, Int8Group64Head256, LOG2_E};
use crate::gguf::GgmlType;
use crate::memory_budget::{DrafterMode, MtpQuantMode, RamBudgetSpec, RamOverrides};
use crate::metal_backend::{
    Fa4QsaParams, GdnParams, GpuRouterB64Params, GpuRouterParams, MacOsMemorySnapshot,
    PrefillMoeB64Params, QGemmParams, UniqueMoeLayerParams,
};
use crate::quant_neon::{
    execute_swiglu_expert_grouped_neon, gemm_batch_quant_parallel_neon, quantize_row_q8, ActQ8Block,
};
use crate::real_engine::{
    act_off, PrefillMode, Qwen4RealEngine, SublayerKind, TreeRingSchedule, HC_DIM, HIDDEN_SIZE,
    INTER_SIZE, MAX_BATCH, NUM_EXPERTS, PREFILL_ACT_LAYOUT, QSA_KV_HEADS, RING_SLOTS,
    SHORTLIST_VOCAB, TOP_K_EXPERTS, VOCAB_SIZE,
};
use crate::tokenizer_qwen4::{Qwen4Tokenizer, Utf8StreamDecoder};

#[derive(Clone, Debug)]
pub struct BenchSuiteOptions {
    pub filter: String, // "all" | "kernels" | "ppl" | "pp-tg" | "humaneval" | "mtbench" | "niah"
    pub ram_spec: RamBudgetSpec,
    pub ram_force: bool,
    pub ram_slots_override: Option<usize>,
    pub kv_ram_cap_override: Option<usize>,
    pub kv_cold_ram_bytes: Option<u64>,
    pub kv_spill_path: Option<std::path::PathBuf>,
    pub kv_eps_override: Option<f32>,
    pub drafter_mode: DrafterMode,
    pub mtp_quant_mode: MtpQuantMode,
    pub max_context_tokens: Option<usize>,
    pub layer_scratch_only: bool,
    pub scratch_slots_override: Option<usize>,
    pub predictor_path: Option<std::path::PathBuf>,
    pub dflash_path: Option<std::path::PathBuf>,
    pub disable_split_overlap: bool,
    pub spec_max_draft: Option<usize>,
    pub dflash_full_vocab: Option<bool>,
    pub io_threads: Option<usize>,
    pub ram_slots: usize,
    pub kv_ram_cap: usize,
    pub verify_top_k: usize,
    pub full_mode: bool,
    pub prefill_mode: PrefillMode,
}

impl Default for BenchSuiteOptions {
    fn default() -> Self {
        Self {
            filter: "all".to_string(),
            ram_spec: RamBudgetSpec::Auto,
            ram_force: false,
            ram_slots_override: None,
            kv_ram_cap_override: None,
            kv_cold_ram_bytes: None,
            kv_spill_path: None,
            kv_eps_override: None,
            drafter_mode: DrafterMode::Auto,
            mtp_quant_mode: MtpQuantMode::Auto,
            max_context_tokens: None,
            layer_scratch_only: false,
            scratch_slots_override: None,
            predictor_path: None,
            dflash_path: None,
            disable_split_overlap: false,
            spec_max_draft: None,
            dflash_full_vocab: None,
            io_threads: None,
            ram_slots: 0,
            kv_ram_cap: 0,
            verify_top_k: 6,
            full_mode: false,
            prefill_mode: PrefillMode::Normal,
        }
    }
}

#[derive(Clone, Debug, Default)]
struct GenRunMetrics {
    prompt_tokens: usize,
    prefill_ms: f64,
    prefill_tps: f64,
    gen_tokens: usize,
    gen_ms: f64,
    overall_tps: f64,
    warm_tps: f64,
    peak_burst_tps: f64,
    verify_steps: usize,
    fused_passes: usize,
    replays: usize,
    shortlist_hits: usize,
    drafted_total: usize,
    accepted_drafts: usize,
    tree_b_rescues: usize,
    avg_tok_per_pass: f64,
    cache_hit_pct: f64,
    nvme_mib: f64,
    nvme_mib_per_tok: f64,
    transient_bypasses: u64,
    markov_preloads: u64,
    trunk_gpu_ms_per_pass: f64,
    lm_head_ms_per_pass: f64,
    nvme_wait_ms_per_pass: f64,
    mtp_draft_ms_per_pass: f64,
    output_text: String,
}

#[derive(Clone, Debug)]
struct KernelRooflineRow {
    name: String,
    shape_desc: String,
    neon_ms: f64,
    metal_wall_ms: f64,
    metal_hw_ms: f64,
    bw_gbps: f64,
    speedup: f64,
    cosine: f64,
    max_err: f32,
}

#[derive(Clone, Debug, Default)]
struct PplMetrics {
    tokens_evaluated: usize,
    ppl_top8: f64,
    ppl_top4: f64,
    delta_ppl_pct: f64,
    mean_kl_nats: f64,
    top1_agree_pct: f64,
    top5_contain_pct: f64,
    eval_tok_per_sec: f64,
}

const MIN_KERNEL_PARITY_COSINE: f64 = 0.999;

fn cosine_and_max_err(a: &[f32], b: &[f32]) -> (f64, f32) {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let mut max_err = 0.0f32;
    let mut has_nan = false;
    for (&x, &y) in a.iter().zip(b.iter()) {
        if x.is_nan() || y.is_nan() {
            has_nan = true;
        }
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
        let diff = (x - y).abs();
        if diff.is_nan() {
            has_nan = true;
        } else if diff > max_err {
            max_err = diff;
        }
    }
    if has_nan {
        return (f64::NAN, f32::NAN);
    }
    let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-30);
    (cos, max_err)
}

fn validate_kernel_roofline_parity(rows: &[KernelRooflineRow]) -> io::Result<()> {
    let mut failures = Vec::new();
    for r in rows {
        if !r.cosine.is_finite() || !r.max_err.is_finite() || r.cosine < MIN_KERNEL_PARITY_COSINE {
            failures.push(format!(
                "`{}` ({}) -> cos={}, max_err={}",
                r.name, r.shape_desc, r.cosine, r.max_err
            ));
        }
    }
    if failures.is_empty() {
        Ok(())
    } else {
        Err(io::Error::other(format!(
            "Metal vs NEON micro-kernel parity check FAILED ({} kernel(s)): {}",
            failures.len(),
            failures.join("; ")
        )))
    }
}

/// Zero-dependency RFC-8259 JSON string field extractor (`"key": "escaped value"`).
fn extract_json_string_field(json_line: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\"");
    let mut search_from = 0usize;
    while let Some(rel) = json_line[search_from..].find(&needle) {
        let pos = search_from + rel + needle.len();
        let rest = json_line[pos..].trim_start();
        if let Some(after_colon) = rest.strip_prefix(':') {
            let val_start = after_colon.trim_start();
            if let Some(mut chars_slice) = val_start.strip_prefix('"') {
                let mut out = String::with_capacity(128);
                let mut chars = chars_slice.chars();
                while let Some(c) = chars.next() {
                    if c == '"' {
                        return Some(out);
                    }
                    if c == '\\' {
                        if let Some(esc) = chars.next() {
                            match esc {
                                'n' => out.push('\n'),
                                'r' => out.push('\r'),
                                't' => out.push('\t'),
                                '"' => out.push('"'),
                                '\\' => out.push('\\'),
                                '/' => out.push('/'),
                                'u' => {
                                    let mut hex = String::with_capacity(4);
                                    for _ in 0..4 {
                                        if let Some(hc) = chars.next() {
                                            hex.push(hc);
                                        }
                                    }
                                    if let Ok(code) = u32::from_str_radix(&hex, 16) {
                                        if let Some(uc) = char::from_u32(code) {
                                            out.push(uc);
                                        }
                                    }
                                }
                                other => out.push(other),
                            }
                        }
                    } else {
                        out.push(c);
                    }
                }
                let _ = &mut chars_slice;
            }
        }
        search_from = pos;
    }
    None
}

/// Zero-dependency JSON string-array extractor (`"turns": ["...", "..."]` or `"test_list": ["assert ...", ...]`).
fn extract_json_string_array(json_line: &str, key: &str) -> Vec<String> {
    let needle = format!("\"{key}\"");
    let Some(rel) = json_line.find(&needle) else {
        return Vec::new();
    };
    let rest = json_line[rel + needle.len()..].trim_start();
    let Some(after_colon) = rest.strip_prefix(':') else {
        return Vec::new();
    };
    let Some(after_bracket) = after_colon.trim_start().strip_prefix('[') else {
        return Vec::new();
    };

    let mut items = Vec::new();
    let mut chars = after_bracket.chars().peekable();
    while let Some(&c) = chars.peek() {
        if c.is_whitespace() || c == ',' {
            chars.next();
            continue;
        }
        if c == ']' {
            break;
        }
        if c == '"' {
            chars.next();
            let mut s = String::new();
            while let Some(ch) = chars.next() {
                if ch == '"' {
                    break;
                }
                if ch == '\\' {
                    if let Some(esc) = chars.next() {
                        match esc {
                            'n' => s.push('\n'),
                            'r' => s.push('\r'),
                            't' => s.push('\t'),
                            '"' => s.push('"'),
                            '\\' => s.push('\\'),
                            '/' => s.push('/'),
                            'u' => {
                                let mut hex = String::with_capacity(4);
                                for _ in 0..4 {
                                    if let Some(hc) = chars.next() {
                                        hex.push(hc);
                                    }
                                }
                                if let Ok(code) = u32::from_str_radix(&hex, 16) {
                                    if let Some(uc) = char::from_u32(code) {
                                        s.push(uc);
                                    }
                                }
                            }
                            other => s.push(other),
                        }
                    }
                } else {
                    s.push(ch);
                }
            }
            items.push(s);
        } else {
            chars.next();
        }
    }
    items
}

/// Splits top-level JSON objects inside a pretty-printed `[ { ... }, { ... } ]` JSON array file.
fn split_top_level_json_objects(raw_json_array: &str) -> Vec<String> {
    let mut objs = Vec::new();
    let mut depth = 0i32;
    let mut in_str = false;
    let mut escape = false;
    let mut obj_start = None;

    for (byte_i, ch) in raw_json_array.char_indices() {
        if in_str {
            if escape {
                escape = false;
            } else if ch == '\\' {
                escape = true;
            } else if ch == '"' {
                in_str = false;
            }
            continue;
        }
        match ch {
            '"' => in_str = true,
            '{' => {
                if depth == 0 {
                    obj_start = Some(byte_i);
                }
                depth += 1;
            }
            '}' => {
                depth -= 1;
                if depth == 0 {
                    if let Some(s) = obj_start.take() {
                        objs.push(raw_json_array[s..=byte_i].to_string());
                    }
                }
            }
            _ => {}
        }
    }
    objs
}

fn format_mem_snap(snap: &MacOsMemorySnapshot) -> String {
    let gib = 1024.0 * 1024.0 * 1024.0;
    format!(
        "Mach phys_footprint = {:.2} GiB | RSS = {:.2} GiB | Metal Alloc = {:.2} GiB | Sys Free = {:.2}/{:.0} GiB | Wired = {:.2} GiB | Swap = {:.2} GiB",
        snap.phys_footprint_bytes as f64 / gib,
        snap.resident_rss_bytes as f64 / gib,
        snap.metal_allocated_bytes as f64 / gib,
        snap.sys_avail_bytes as f64 / gib,
        snap.sys_total_bytes as f64 / gib,
        snap.wired_bytes as f64 / gib,
        snap.swap_used_bytes as f64 / gib,
    )
}

/// Runs silent/instrumented prompt prefill + generation using `Qwen4RealEngine` and returns exact telemetry.
fn run_instrumented_generation(
    engine: &mut Qwen4RealEngine,
    prompt_ids: &[u32],
    max_new_tokens: usize,
    use_speculative: bool,
    verify_top_k: usize,
    reset_seq_first: bool,
) -> GenRunMetrics {
    if reset_seq_first {
        engine.reset_state();
    }

    let t_prefill = Instant::now();
    let (last_slot, last_batch_len) = engine.prefill_prompt_metal(prompt_ids, TOP_K_EXPERTS, true);
    let next_tok = engine.verify_slot_argmax(last_slot, last_batch_len);
    let prefill_s = t_prefill.elapsed().as_secs_f64();
    let prefill_ms = prefill_s * 1000.0;
    let prefill_tps = (prompt_ids.len() as f64) / prefill_s.max(1e-6);
    engine.warm_fused_mode = true;

    let mut utf8_stream = Utf8StreamDecoder::default();
    let mut out_text = String::with_capacity(max_new_tokens * 4);
    let mut generated: Vec<u32> = Vec::with_capacity(max_new_tokens + 4);

    let hits_0 = engine.expert_cache.cache_hits;
    let misses_0 = engine.expert_cache.cache_misses;
    let bypass_0 = engine.expert_cache.transient_bypasses;
    let markov_0 = engine.markov_preloader.markov_preloads;
    let nvme_0 = engine.expert_cache.nvme_bytes_read;

    engine.prof_trunk_gpu_ms = 0.0;
    engine.prof_lm_head_ms = 0.0;
    engine.prof_nvme_ms = 0.0;
    engine.prof_ple_cpu_ms = 0.0;
    engine.prof_mtp_draft_ms = 0.0;
    engine.prof_commit_ms = 0.0;
    engine.stat_fused_passes = 0;
    engine.stat_cluster_replays = 0;
    engine.stat_tree_alt_hits = 0;
    engine.stat_shortlist_fast_hits = 0;

    let mut verify_steps = 0usize;
    let mut drafted_total = 0usize;
    let mut accepted_drafts = 0usize;

    let t_gen = Instant::now();
    let mut warm_start_time: Option<Instant> = None;
    let mut warm_start_toks = 0usize;
    let mut peak_window_tps = 0.0f64;
    let mut win_timer = Instant::now();
    let mut win_tok_mark = 0usize;

    if !Qwen4Tokenizer::is_stop_token(next_tok) && max_new_tokens > 0 {
        out_text.push_str(&utf8_stream.push_bytes(engine.tokenizer.token_bytes(next_tok)));
        generated.push(next_tok);
    }

    let mut cur_unverified_tok = next_tok;

    while generated.len() < max_new_tokens && !Qwen4Tokenizer::is_stop_token(cur_unverified_tok) {
        if generated.len() >= 32 && warm_start_time.is_none() {
            warm_start_time = Some(Instant::now());
            warm_start_toks = generated.len();
        }
        if generated.len().saturating_sub(win_tok_mark) >= 24 {
            let dt = win_timer.elapsed().as_secs_f64();
            if dt > 0.003 {
                let w_tps = (generated.len() - win_tok_mark) as f64 / dt;
                if w_tps > peak_window_tps {
                    peak_window_tps = w_tps;
                }
            }
            win_timer = Instant::now();
            win_tok_mark = generated.len();
        }

        if !use_speculative || !engine.has_speculative_drafter() {
            let batch = [cur_unverified_tok];
            engine.forward_verify_batch_metal(&batch, verify_top_k);
            let sampled = engine.verify_slot_argmax(0, 1);
            engine.commit_accepted_tokens(&batch, 1);
            verify_steps += 1;
            cur_unverified_tok = sampled;
            if Qwen4Tokenizer::is_stop_token(cur_unverified_tok) {
                break;
            }
            out_text.push_str(
                &utf8_stream.push_bytes(engine.tokenizer.token_bytes(cur_unverified_tok)),
            );
            generated.push(cur_unverified_tok);
            continue;
        }

        let (verify_batch, parents, sched, spine_depth) =
            engine.draft_adaptive_mtp_tree_gpu(cur_unverified_tok);
        let nb_len = verify_batch.len();
        drafted_total += spine_depth;

        engine.forward_verify_tree_metal(&verify_batch, verify_top_k, sched);
        verify_steps += 1;

        let mut accepted_nodes = Vec::with_capacity(nb_len);
        accepted_nodes.push(0usize);
        let mut cur_node = 0usize;
        let bonus_or_corr_tok: u32;
        let mut emit_stop = false;

        loop {
            let pick = engine.verify_slot_argmax(cur_node, nb_len);
            let mut matched_child: Option<usize> = None;
            for child in (cur_node + 1)..nb_len {
                if parents[child] == Some(cur_node) && verify_batch[child] == pick {
                    matched_child = Some(child);
                    break;
                }
            }
            if let Some(win_child) = matched_child {
                accepted_drafts += 1;
                if win_child != cur_node + 1 {
                    engine.stat_tree_alt_hits += 1;
                }
                accepted_nodes.push(win_child);
                if Qwen4Tokenizer::is_stop_token(pick) || generated.len() >= max_new_tokens {
                    bonus_or_corr_tok = pick;
                    emit_stop = true;
                    break;
                }
                out_text.push_str(&utf8_stream.push_bytes(engine.tokenizer.token_bytes(pick)));
                generated.push(pick);
                cur_node = win_child;
            } else {
                bonus_or_corr_tok = pick;
                break;
            }
        }

        if engine.last_head_used_shortlist {
            engine.stat_shortlist_fast_hits += 1;
        }
        if accepted_nodes.iter().enumerate().all(|(d, &n)| n == d) {
            engine.commit_accepted_tokens(&verify_batch, accepted_nodes.len());
        } else {
            engine.commit_tree_path(&verify_batch, &accepted_nodes);
        }
        if emit_stop {
            break;
        }

        if generated
            .last()
            .copied()
            .map(Qwen4Tokenizer::is_stop_token)
            .unwrap_or(false)
            || generated.len() >= max_new_tokens
        {
            break;
        }

        cur_unverified_tok = bonus_or_corr_tok;
        if Qwen4Tokenizer::is_stop_token(cur_unverified_tok) {
            break;
        }
        out_text
            .push_str(&utf8_stream.push_bytes(engine.tokenizer.token_bytes(cur_unverified_tok)));
        generated.push(cur_unverified_tok);
    }

    let gen_s = t_gen.elapsed().as_secs_f64();
    let gen_toks = generated.len();
    let overall_tps = (gen_toks as f64) / gen_s.max(1e-6);
    let warm_tps = if let Some(wt) = warm_start_time {
        let dt = wt.elapsed().as_secs_f64();
        let dtok = gen_toks.saturating_sub(warm_start_toks);
        if dt > 0.005 && dtok >= 12 {
            (dtok as f64) / dt
        } else {
            overall_tps
        }
    } else {
        overall_tps
    };
    if peak_window_tps < warm_tps {
        peak_window_tps = warm_tps;
    }

    let gen_hits = engine.expert_cache.cache_hits - hits_0;
    let gen_misses = engine.expert_cache.cache_misses - misses_0;
    let hit_rate = (gen_hits as f64 * 100.0) / ((gen_hits + gen_misses).max(1) as f64);
    let nvme_mib = (engine.expert_cache.nvme_bytes_read - nvme_0) as f64 / (1024.0 * 1024.0);
    let vp = verify_steps.max(1) as f64;

    GenRunMetrics {
        prompt_tokens: prompt_ids.len(),
        prefill_ms,
        prefill_tps,
        gen_tokens: gen_toks,
        gen_ms: gen_s * 1000.0,
        overall_tps,
        warm_tps,
        peak_burst_tps: peak_window_tps,
        verify_steps,
        fused_passes: engine.stat_fused_passes,
        replays: engine.stat_cluster_replays,
        shortlist_hits: engine.stat_shortlist_fast_hits,
        drafted_total,
        accepted_drafts,
        tree_b_rescues: engine.stat_tree_alt_hits,
        avg_tok_per_pass: (gen_toks as f64) / vp,
        cache_hit_pct: hit_rate,
        nvme_mib,
        nvme_mib_per_tok: nvme_mib / (gen_toks.max(1) as f64),
        transient_bypasses: engine.expert_cache.transient_bypasses - bypass_0,
        markov_preloads: engine.markov_preloader.markov_preloads - markov_0,
        trunk_gpu_ms_per_pass: engine.prof_trunk_gpu_ms / vp,
        lm_head_ms_per_pass: engine.prof_lm_head_ms / vp,
        nvme_wait_ms_per_pass: engine.prof_nvme_ms / vp,
        mtp_draft_ms_per_pass: engine.prof_mtp_draft_ms / vp,
        output_text: out_text,
    }
}

// ============================================================================
// PILLAR 1: MICRO-KERNEL HARDWARE ROOFLINE & NUMERICAL PARITY (`kernels`)
// ============================================================================
fn run_pillar1_kernel_roofline(engine: &mut Qwen4RealEngine) -> io::Result<Vec<KernelRooflineRow>> {
    println!("\n================================================================================");
    println!("  [PILLAR 1] MICRO-KERNEL HARDWARE ROOFLINE & NUMERICAL PARITY (14-CORE METAL)");
    println!("================================================================================");
    let mut rows = Vec::new();
    engine.clear_cluster_miss_info();

    let mut x_batch = vec![0.0f32; 4 * 4096];
    for (i, v) in x_batch.iter_mut().enumerate() {
        let u = ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as f32 / (1u32 << 24) as f32;
        *v = (u - 0.5) * 0.4;
    }
    engine
        .act_arena
        .f32_mut_slice_at(act_off::CUR_2048 as usize, 4 * HIDDEN_SIZE)
        .copy_from_slice(&x_batch[..4 * HIDDEN_SIZE]);

    // Helper for QGEMM Roofline across Tiers 1, 2, 3
    let mut bench_qgemm_tier = |label: &str,
                                shape_desc: &str,
                                w_off: u64,
                                w_bytes: usize,
                                ggml_ty: GgmlType,
                                n_in: usize,
                                n_out: usize,
                                x_off: u32,
                                y_off: u32,
                                iters: usize| {
        let mut x_host = vec![0.0f32; 4 * n_in];
        for (i, v) in x_host.iter_mut().enumerate() {
            *v = x_batch[i % x_batch.len()];
        }
        engine
            .act_arena
            .f32_mut_slice_at(x_off as usize, 4 * n_in)
            .copy_from_slice(&x_host);

        let n_q8_blks = n_in / 32;
        let mut q8_vecs: Vec<Vec<ActQ8Block>> = (0..4)
            .map(|b| {
                let mut q = vec![
                    ActQ8Block {
                        qs: [0; 32],
                        d: 0.0,
                        sum_q: 0,
                    };
                    n_q8_blks
                ];
                quantize_row_q8(&x_host[b * n_in..(b + 1) * n_in], &mut q);
                q
            })
            .collect();
        let xf_refs = [
            &x_host[0..n_in],
            &x_host[n_in..2 * n_in],
            &x_host[2 * n_in..3 * n_in],
            &x_host[3 * n_in..4 * n_in],
        ];
        let (q0, rest) = q8_vecs.split_at_mut(1);
        let (q1, rest2) = rest.split_at_mut(1);
        let (q2, q3) = rest2.split_at_mut(1);
        let xq_refs: [&[ActQ8Block]; 4] = [&q0[0], &q1[0], &q2[0], &q3[0]];

        let w_slice = engine.core_arena.slice_at(w_off as usize, w_bytes);
        let mut neon_y = vec![0.0f32; 4 * n_out];
        let t_neon = Instant::now();
        gemm_batch_quant_parallel_neon(
            ggml_ty,
            w_slice,
            n_in,
            n_out,
            &xf_refs,
            &xq_refs,
            &mut neon_y,
            6,
        );
        let neon_ms = t_neon.elapsed().as_secs_f64() * 1000.0;

        let params = QGemmParams {
            w_byte_offset: w_off,
            x_byte_offset: x_off,
            y_byte_offset: y_off,
            ggml_type: ggml_ty as u32,
            n_in: n_in as u32,
            n_out: n_out as u32,
            n_batch: 4,
            accumulate: 0,
            alpha: 1.0,
            miss_info_byte_offset: act_off::CLUSTER_MISS_INFO,
            pad0: 0,
        };
        for _ in 0..4 {
            engine.metal.begin_batch();
            engine
                .metal
                .encode_qgemm(&engine.core_arena, &engine.act_arena, &params);
            engine.metal.commit_and_wait();
        }
        let mut best_hw_ms = f64::INFINITY;
        let mut best_wall_ms = f64::INFINITY;
        for _ in 0..iters {
            let tw = Instant::now();
            engine.metal.begin_batch();
            engine
                .metal
                .encode_qgemm(&engine.core_arena, &engine.act_arena, &params);
            let hw = engine.metal.commit_and_wait();
            let wall = tw.elapsed().as_secs_f64() * 1000.0;
            if hw > 0.001 && hw < best_hw_ms {
                best_hw_ms = hw;
            }
            if wall < best_wall_ms {
                best_wall_ms = wall;
            }
        }
        if !best_hw_ms.is_finite() {
            best_hw_ms = best_wall_ms;
        }
        let mtl_y = engine.act_arena.f32_slice_at(y_off as usize, 4 * n_out);
        let (cos, max_err) = cosine_and_max_err(&neon_y, mtl_y);
        let total_bytes = (w_bytes + 4 * n_in * 4 + 4 * n_out * 4) as f64;
        let bw_gbps = (total_bytes / 1e9) / (best_hw_ms / 1000.0).max(1e-9);

        println!(
            "  * {:<28} {:<26} | HW {:>6.3} ms (Wall {:>6.3} ms) | {:>5.1} GB/s | {:>5.1}x vs NEON | cos={:.6} err={:.4}",
            label, shape_desc, best_hw_ms, best_wall_ms, bw_gbps, neon_ms / best_wall_ms.max(1e-6), cos, max_err
        );
        rows.push(KernelRooflineRow {
            name: label.to_string(),
            shape_desc: shape_desc.to_string(),
            neon_ms,
            metal_wall_ms: best_wall_ms,
            metal_hw_ms: best_hw_ms,
            bw_gbps,
            speedup: neon_ms / best_wall_ms.max(1e-6),
            cosine: cos,
            max_err,
        });
    };

    // 1A) Tier-1 NR0=4 half4: 248,320 Full LM Head (dynamic `output.weight` quant: Q6_K / Q8_0 / etc.)
    let out_w = engine.output_weight;
    let full_head_desc = format!(
        "LM Head {:?} [{}->{}]",
        out_w.ggml_type, HIDDEN_SIZE, VOCAB_SIZE
    );
    bench_qgemm_tier(
        "QGEMM Tier-1 (NR0=4 half4)",
        &full_head_desc,
        out_w.offset,
        out_w.byte_len,
        out_w.ggml_type,
        HIDDEN_SIZE,
        VOCAB_SIZE,
        act_off::CUR_2048,
        act_off::LOGITS_OUT,
        6,
    );

    // 1B) Tier-1 NR0=4 half4: 49,152 Hot-Vocab Shortlist Head (same quant & row stride as `output.weight`)
    debug_assert_eq!(
        engine.shortlist.head_row_bytes,
        out_w.ggml_type.row_bytes(HIDDEN_SIZE)
    );
    let sl_bytes = SHORTLIST_VOCAB * engine.shortlist.head_row_bytes;
    let sl_head_desc = format!(
        "Stage-1 {:?} [{}->{}]",
        out_w.ggml_type, HIDDEN_SIZE, SHORTLIST_VOCAB
    );
    bench_qgemm_tier(
        "QGEMM Shortlist-49K (NR0=4)",
        &sl_head_desc,
        engine.shortlist.head_q6k_offset,
        sl_bytes,
        out_w.ggml_type,
        HIDDEN_SIZE,
        SHORTLIST_VOCAB,
        act_off::CUR_2048,
        act_off::LOGITS_OUT,
        8,
    );

    // 1C) Tier-2 NR0=2 float4: Hyper-Connection `hc_attn.up` (`[256 -> 8192]`, 0 FP16 drift!)
    let hc_up = engine.layers[0].hc_attn.up;
    let hc_up_desc = format!("HC Up {:?} [256->{}]", hc_up.ggml_type, HC_DIM);
    bench_qgemm_tier(
        "QGEMM Tier-2 (NR0=2 FP32)",
        &hc_up_desc,
        hc_up.offset,
        hc_up.byte_len,
        hc_up.ggml_type,
        256,
        HC_DIM,
        act_off::HC_LO_SILU,
        act_off::HC_GATE,
        10,
    );

    // 1D) Tier-3 NR0=1 float4: GDN `ssm_out` (`[4096 -> 2048]`)
    if let SublayerKind::Gdn(gdn0) = engine.layers[0].sublayer {
        let gdn_out_desc = format!(
            "GDN Out {:?} [4096->{}]",
            gdn0.ssm_out.ggml_type, HIDDEN_SIZE
        );
        bench_qgemm_tier(
            "QGEMM Tier-3 (NR0=1 FP32)",
            &gdn_out_desc,
            gdn0.ssm_out.offset,
            gdn0.ssm_out.byte_len,
            gdn0.ssm_out.ggml_type,
            4096,
            HIDDEN_SIZE,
            act_off::GDN_GATED_OUT,
            act_off::SUB_OUT,
            10,
        );

        // 1E) Phase B4+B5 Bank-Conflict-Free Hardware `simdgroup_matrix<half, 8, 8>` Prefill QGEMM (`M = 32`, `GDN QKV [2048 -> 12288]`)!
        let m_pf = 32usize;
        let mut x32 = vec![0.0f32; m_pf * HIDDEN_SIZE];
        for (i, v) in x32.iter_mut().enumerate() {
            *v = x_batch[i % x_batch.len()];
        }
        PREFILL_ACT_LAYOUT
            .cur_2048
            .subrows(0, m_pf)
            .mut_slice(&mut engine.act_arena)
            .copy_from_slice(&x32);

        let q8_32: Vec<Vec<ActQ8Block>> = (0..m_pf)
            .map(|b| {
                let mut q = vec![
                    ActQ8Block {
                        qs: [0; 32],
                        d: 0.0,
                        sum_q: 0,
                    };
                    HIDDEN_SIZE / 32
                ];
                quantize_row_q8(&x32[b * HIDDEN_SIZE..(b + 1) * HIDDEN_SIZE], &mut q);
                q
            })
            .collect();
        let w_qkv = engine
            .core_arena
            .slice_at(gdn0.qkv_gate.offset as usize, gdn0.qkv_gate.byte_len);
        let mut neon_qkv32 = vec![0.0f32; m_pf * 12288];
        let t_n32 = Instant::now();
        for ch in (0..m_pf).step_by(4) {
            let xf_c = [
                &x32[ch * HIDDEN_SIZE..(ch + 1) * HIDDEN_SIZE],
                &x32[(ch + 1) * HIDDEN_SIZE..(ch + 2) * HIDDEN_SIZE],
                &x32[(ch + 2) * HIDDEN_SIZE..(ch + 3) * HIDDEN_SIZE],
                &x32[(ch + 3) * HIDDEN_SIZE..(ch + 4) * HIDDEN_SIZE],
            ];
            let xq_c: [&[ActQ8Block]; 4] =
                [&q8_32[ch], &q8_32[ch + 1], &q8_32[ch + 2], &q8_32[ch + 3]];
            gemm_batch_quant_parallel_neon(
                gdn0.qkv_gate.ggml_type,
                w_qkv,
                HIDDEN_SIZE,
                12288,
                &xf_c,
                &xq_c,
                &mut neon_qkv32[ch * 12288..(ch + 4) * 12288],
                6,
            );
        }
        let neon32_ms = t_n32.elapsed().as_secs_f64() * 1000.0;

        let p32 = QGemmParams {
            w_byte_offset: gdn0.qkv_gate.offset,
            x_byte_offset: PREFILL_ACT_LAYOUT.cur_2048.offset(),
            y_byte_offset: PREFILL_ACT_LAYOUT.gdn_qkvz.offset(),
            ggml_type: gdn0.qkv_gate.ggml_type as u32,
            n_in: HIDDEN_SIZE as u32,
            n_out: 12288,
            n_batch: m_pf as u32,
            accumulate: 0,
            alpha: 1.0,
            miss_info_byte_offset: PREFILL_ACT_LAYOUT.cluster_miss_info.offset(),
            pad0: 0,
        };
        for _ in 0..4 {
            engine.metal.begin_batch();
            engine
                .metal
                .encode_qgemm(&engine.core_arena, &engine.act_arena, &p32);
            engine.metal.commit_and_wait();
        }
        let mut best_hw32 = f64::INFINITY;
        let mut best_wall32 = f64::INFINITY;
        for _ in 0..10 {
            let tw = Instant::now();
            engine.metal.begin_batch();
            engine
                .metal
                .encode_qgemm(&engine.core_arena, &engine.act_arena, &p32);
            let hw = engine.metal.commit_and_wait();
            let wall = tw.elapsed().as_secs_f64() * 1000.0;
            if hw > 0.001 && hw < best_hw32 {
                best_hw32 = hw;
            }
            if wall < best_wall32 {
                best_wall32 = wall;
            }
        }
        if !best_hw32.is_finite() {
            best_hw32 = best_wall32;
        }
        let mtl_qkv32 = PREFILL_ACT_LAYOUT
            .gdn_qkvz
            .subrows(0, m_pf)
            .slice(&engine.act_arena);
        let (cos32, err32) = cosine_and_max_err(&neon_qkv32, mtl_qkv32);
        let flops32 = (2 * m_pf * HIDDEN_SIZE * 12288) as f64;
        let tflops32 = (flops32 / 1e12) / (best_hw32 / 1000.0).max(1e-9);
        let bytes32 = (gdn0.qkv_gate.byte_len + m_pf * (HIDDEN_SIZE + 12288) * 4) as f64;
        let bw32 = (bytes32 / 1e9) / (best_hw32 / 1000.0).max(1e-9);
        let qkv_desc = format!(
            "GDN QKV {:?} [{}->12288]",
            gdn0.qkv_gate.ggml_type, HIDDEN_SIZE
        );
        println!(
            "  * {:<28} {:<26} | HW {:>6.3} ms (Wall {:>6.3} ms) | {:>5.1} GB/s ({:.2} TF) | {:>5.1}x vs NEON | cos={:.6} err={:.4}",
            "QGEMM simd8x8 (M=32)",
            qkv_desc,
            best_hw32,
            best_wall32,
            bw32,
            tflops32,
            neon32_ms / best_wall32.max(1e-6),
            cos32,
            err32
        );
        rows.push(KernelRooflineRow {
            name: "QGEMM simd8x8 (M=32)".to_string(),
            shape_desc: qkv_desc,
            neon_ms: neon32_ms,
            metal_wall_ms: best_wall32,
            metal_hw_ms: best_hw32,
            bw_gbps: bw32,
            speedup: neon32_ms / best_wall32.max(1e-6),
            cosine: cos32,
            max_err: err32,
        });
    }

    // 2) Unique-Expert MoE (`32 tasks -> 14 unique experts`, `NR0=1/2` pure `float4`, `0 B` SRAM!)
    {
        let exp_ids: Vec<usize> = (0..16).collect();
        let slot_map = engine.expert_cache.ensure_layer_experts(0, &exp_ids);
        let l0_meta = engine.expert_cache.hdr.layers[0];
        let mut router_logits = vec![-20.0f32; 4 * NUM_EXPERTS];
        let mut neon_moe_out = vec![0.0f32; 4 * HIDDEN_SIZE];

        let mut q8_0 = vec![
            ActQ8Block {
                qs: [0; 32],
                d: 0.0,
                sum_q: 0,
            };
            HIDDEN_SIZE / 32
        ];
        let mut q8_1 = q8_0.clone();
        let mut q8_2 = q8_0.clone();
        let mut q8_3 = q8_0.clone();
        quantize_row_q8(&x_batch[0..2048], &mut q8_0);
        quantize_row_q8(&x_batch[2048..4096], &mut q8_1);
        quantize_row_q8(&x_batch[4096..6144], &mut q8_2);
        quantize_row_q8(&x_batch[6144..8192], &mut q8_3);
        let xf_refs = [
            &x_batch[0..2048],
            &x_batch[2048..4096],
            &x_batch[4096..6144],
            &x_batch[6144..8192],
        ];
        let xq_refs: [&[ActQ8Block]; 4] = [&q8_0, &q8_1, &q8_2, &q8_3];

        engine
            .act_arena
            .f32_mut_slice_at(act_off::CUR_2048 as usize, 4 * HIDDEN_SIZE)
            .copy_from_slice(&x_batch[0..4 * HIDDEN_SIZE]);

        let t_neon = Instant::now();
        for t in 0..4 {
            let mut raw_l = [0.0f32; 8];
            for k_i in 0..8 {
                let eid = (t * 2 + k_i) % 16;
                let lv = 2.0 - (k_i as f32) * 0.15;
                router_logits[t * NUM_EXPERTS + eid] = lv;
                raw_l[k_i] = lv;
            }
            let max_l = raw_l[0];
            let sum8: f32 = raw_l.iter().map(|v| (v - max_l).exp()).sum();
            for k_i in 0..8 {
                let eid = (t * 2 + k_i) % 16;
                let w = (raw_l[k_i] - max_l).exp() / sum8;
                let blob = engine
                    .expert_cache
                    .arena_for_layer(0)
                    .slice_at(slot_map[&eid] as usize, l0_meta.raw_expert_bytes as usize);
                let out_sl = &mut neon_moe_out[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE];
                execute_swiglu_expert_grouped_neon(
                    blob,
                    GgmlType::from_u32(l0_meta.gate_type).unwrap(),
                    GgmlType::from_u32(l0_meta.up_type).unwrap(),
                    GgmlType::from_u32(l0_meta.down_type).unwrap(),
                    HIDDEN_SIZE,
                    INTER_SIZE,
                    &[xf_refs[t]],
                    &[xq_refs[t]],
                    &[w],
                    &mut [out_sl],
                );
            }
        }
        let neon_moe_ms = t_neon.elapsed().as_secs_f64() * 1000.0;

        engine
            .act_arena
            .f32_mut_slice_at(act_off::ROUTER_LOGITS as usize, 4 * NUM_EXPERTS)
            .copy_from_slice(&router_logits);
        engine.clear_cluster_miss_info();

        let r_params = GpuRouterParams {
            logits_byte_offset: act_off::ROUTER_LOGITS,
            unique_tasks_byte_offset: act_off::UNIQUE_MOE_TASKS,
            unique_count_byte_offset: act_off::UNIQUE_MOE_COUNT,
            miss_info_byte_offset: act_off::CLUSTER_MISS_INFO,
            layer_idx: 0,
            table_base_idx: 0,
            mandatory_k: 8,
            n_batch: 4,
            check_miss: 0,
            min_gate_mass: 0.0,
            inter_size: INTER_SIZE as u32,
        };
        let u_moe_params = UniqueMoeLayerParams {
            x_byte_offset: act_off::CUR_2048,
            inter_byte_offset: act_off::MOE_INTER,
            y_byte_offset: act_off::FFN_OUT,
            unique_tasks_byte_offset: act_off::UNIQUE_MOE_TASKS,
            unique_count_byte_offset: act_off::UNIQUE_MOE_COUNT,
            hidden_size: HIDDEN_SIZE as u32,
            inter_size: INTER_SIZE as u32,
            gate_bytes: l0_meta.gate_bytes,
            up_bytes: l0_meta.up_bytes,
            down_bytes: l0_meta.down_bytes,
            gate_type: l0_meta.gate_type,
            up_type: l0_meta.up_type,
            down_type: l0_meta.down_type,
            n_batch: 4,
        };

        for _ in 0..4 {
            engine
                .act_arena
                .f32_mut_slice_at(act_off::FFN_OUT as usize, 4 * HIDDEN_SIZE)
                .fill(0.0);
            engine.metal.begin_batch();
            engine.metal.encode_gpu_routed_moe(
                engine.expert_cache.arena_for_layer(0),
                &engine.act_arena,
                &engine.expert_cache.offset_table_arena,
                &r_params,
                &u_moe_params,
            );
            engine.metal.commit_and_wait();
        }
        let mut best_hw = f64::INFINITY;
        let mut best_wall = f64::INFINITY;
        for _ in 0..10 {
            engine
                .act_arena
                .f32_mut_slice_at(act_off::FFN_OUT as usize, 4 * HIDDEN_SIZE)
                .fill(0.0);
            let tw = Instant::now();
            engine.metal.begin_batch();
            engine.metal.encode_gpu_routed_moe(
                engine.expert_cache.arena_for_layer(0),
                &engine.act_arena,
                &engine.expert_cache.offset_table_arena,
                &r_params,
                &u_moe_params,
            );
            let hw = engine.metal.commit_and_wait();
            let wall = tw.elapsed().as_secs_f64() * 1000.0;
            if hw > 0.001 && hw < best_hw {
                best_hw = hw;
            }
            if wall < best_wall {
                best_wall = wall;
            }
        }
        let mtl_moe_out = engine
            .act_arena
            .f32_slice_at(act_off::FFN_OUT as usize, 4 * HIDDEN_SIZE);
        let (cos_moe, err_moe) = cosine_and_max_err(&neon_moe_out, mtl_moe_out);
        let moe_bytes = (14 * l0_meta.raw_expert_bytes as usize) as f64;
        let bw_moe = (moe_bytes / 1e9) / (best_hw / 1000.0).max(1e-9);
        let l0_gt = GgmlType::from_u32(l0_meta.gate_type).unwrap();
        let l0_dt = GgmlType::from_u32(l0_meta.down_type).unwrap();
        let moe_shape_desc = format!("32->14 Uniq {:?}/{:?}", l0_gt, l0_dt);
        println!(
            "  * {:<28} {:<26} | HW {:>6.3} ms (Wall {:>6.3} ms) | {:>5.1} GB/s | {:>5.1}x vs NEON | cos={:.6} err={:.4}",
            "Unique-Expert MoE (NR0=2)",
            moe_shape_desc,
            best_hw,
            best_wall,
            bw_moe,
            neon_moe_ms / best_wall.max(1e-6),
            cos_moe,
            err_moe
        );
        rows.push(KernelRooflineRow {
            name: "Unique-Expert MoE (NR0=2)".to_string(),
            shape_desc: moe_shape_desc,
            neon_ms: neon_moe_ms,
            metal_wall_ms: best_wall,
            metal_hw_ms: best_hw,
            bw_gbps: bw_moe,
            speedup: neon_moe_ms / best_wall.max(1e-6),
            cosine: cos_moe,
            max_err: err_moe,
        });

        // 2B) Phase B4 Hardware `simdgroup_matrix<half, 8, 8>` (`K = 8` Unique-Expert MoE, `64 -> 16` Unique Experts!)
        let mut x8_host = vec![0.0f32; 8 * HIDDEN_SIZE];
        for (i, v) in x8_host.iter_mut().enumerate() {
            *v = x_batch[i % x_batch.len()];
        }
        let q8_8: Vec<Vec<ActQ8Block>> = (0..8)
            .map(|b| {
                let mut q = vec![
                    ActQ8Block {
                        qs: [0; 32],
                        d: 0.0,
                        sum_q: 0,
                    };
                    HIDDEN_SIZE / 32
                ];
                quantize_row_q8(&x8_host[b * HIDDEN_SIZE..(b + 1) * HIDDEN_SIZE], &mut q);
                q
            })
            .collect();
        let mut router8 = vec![-20.0f32; 8 * NUM_EXPERTS];
        let mut neon_moe8 = vec![0.0f32; 8 * HIDDEN_SIZE];
        let t_n8 = Instant::now();
        for t in 0..8 {
            let mut raw_l = [0.0f32; 8];
            for k_i in 0..8 {
                let eid = (t * 2 + k_i) % 16;
                let lv = 2.0 - (k_i as f32) * 0.15;
                router8[t * NUM_EXPERTS + eid] = lv;
                raw_l[k_i] = lv;
            }
            let max_l = raw_l[0];
            let sum8: f32 = raw_l.iter().map(|v| (v - max_l).exp()).sum();
            for k_i in 0..8 {
                let eid = (t * 2 + k_i) % 16;
                let w = (raw_l[k_i] - max_l).exp() / sum8;
                let blob = engine
                    .expert_cache
                    .arena_for_layer(0)
                    .slice_at(slot_map[&eid] as usize, l0_meta.raw_expert_bytes as usize);
                let out_sl = &mut neon_moe8[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE];
                execute_swiglu_expert_grouped_neon(
                    blob,
                    GgmlType::from_u32(l0_meta.gate_type).unwrap(),
                    GgmlType::from_u32(l0_meta.up_type).unwrap(),
                    GgmlType::from_u32(l0_meta.down_type).unwrap(),
                    HIDDEN_SIZE,
                    INTER_SIZE,
                    &[&x8_host[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE]],
                    &[&q8_8[t]],
                    &[w],
                    &mut [out_sl],
                );
            }
        }
        let neon_moe8_ms = t_n8.elapsed().as_secs_f64() * 1000.0;

        engine
            .act_arena
            .f32_mut_slice_at(act_off::CUR_2048 as usize, 8 * HIDDEN_SIZE)
            .copy_from_slice(&x8_host);
        engine
            .act_arena
            .f32_mut_slice_at(act_off::ROUTER_LOGITS as usize, 8 * NUM_EXPERTS)
            .copy_from_slice(&router8);
        engine.clear_cluster_miss_info();

        let r8_params = GpuRouterParams {
            n_batch: 8,
            min_gate_mass: 0.99, // Strict Top-8 parity check across all 8 tokens!
            ..r_params
        };
        let u8_params = UniqueMoeLayerParams {
            n_batch: 8,
            ..u_moe_params
        };
        for _ in 0..4 {
            engine
                .act_arena
                .f32_mut_slice_at(act_off::FFN_OUT as usize, 8 * HIDDEN_SIZE)
                .fill(0.0);
            engine.metal.begin_batch();
            engine.metal.encode_gpu_routed_moe(
                engine.expert_cache.arena_for_layer(0),
                &engine.act_arena,
                &engine.expert_cache.offset_table_arena,
                &r8_params,
                &u8_params,
            );
            engine.metal.commit_and_wait();
        }
        let mut best_hw8 = f64::INFINITY;
        let mut best_wall8 = f64::INFINITY;
        for _ in 0..10 {
            engine
                .act_arena
                .f32_mut_slice_at(act_off::FFN_OUT as usize, 8 * HIDDEN_SIZE)
                .fill(0.0);
            let tw = Instant::now();
            engine.metal.begin_batch();
            engine.metal.encode_gpu_routed_moe(
                engine.expert_cache.arena_for_layer(0),
                &engine.act_arena,
                &engine.expert_cache.offset_table_arena,
                &r8_params,
                &u8_params,
            );
            let hw = engine.metal.commit_and_wait();
            let wall = tw.elapsed().as_secs_f64() * 1000.0;
            if hw > 0.001 && hw < best_hw8 {
                best_hw8 = hw;
            }
            if wall < best_wall8 {
                best_wall8 = wall;
            }
        }
        let mtl_moe8 = engine
            .act_arena
            .f32_slice_at(act_off::FFN_OUT as usize, 8 * HIDDEN_SIZE);
        let (cos_moe8, err_moe8) = cosine_and_max_err(&neon_moe8, mtl_moe8);
        let moe8_bytes = (16 * l0_meta.raw_expert_bytes as usize) as f64;
        let bw_moe8 = (moe8_bytes / 1e9) / (best_hw8 / 1000.0).max(1e-9);
        println!(
            "  * {:<28} {:<26} | HW {:>6.3} ms (Wall {:>6.3} ms) | {:>5.1} GB/s | {:>5.1}x vs NEON | cos={:.6} err={:.4}",
            "Unique-Expert MoE (K=8)",
            "64->16 Uniq 8-Tok Coalesced",
            best_hw8,
            best_wall8,
            bw_moe8,
            neon_moe8_ms / best_wall8.max(1e-6),
            cos_moe8,
            err_moe8
        );
        rows.push(KernelRooflineRow {
            name: "Unique-Expert MoE (K=8)".to_string(),
            shape_desc: "64->16 Uniq 8-Tok Coalesced".to_string(),
            neon_ms: neon_moe8_ms,
            metal_wall_ms: best_wall8,
            metal_hw_ms: best_hw8,
            bw_gbps: bw_moe8,
            speedup: neon_moe8_ms / best_wall8.max(1e-6),
            cosine: cos_moe8,
            max_err: err_moe8,
        });

        // 2C) Phase B5 True 1-Pass CSR B=64 Prefill Grouped MoE (`512 tasks -> 16 Unique Experts` across 64 tokens!)
        let mut x64_host = vec![0.0f32; 64 * HIDDEN_SIZE];
        for (i, v) in x64_host.iter_mut().enumerate() {
            *v = x8_host[i % x8_host.len()];
        }
        let mut router64 = vec![-20.0f32; 64 * NUM_EXPERTS];
        for t in 0..64 {
            for k_i in 0..8 {
                let eid = ((t % 8) * 2 + k_i) % 16;
                router64[t * NUM_EXPERTS + eid] = 2.0 - (k_i as f32) * 0.15;
            }
        }
        let pl = &PREFILL_ACT_LAYOUT;
        pl.cur_2048
            .subrows(0, 64)
            .mut_slice(&mut engine.act_arena)
            .copy_from_slice(&x64_host);
        pl.router_logits
            .subrows(0, 64)
            .mut_slice(&mut engine.act_arena)
            .copy_from_slice(&router64);
        engine.clear_cluster_miss_info();

        let rb64_p = GpuRouterB64Params {
            logits_byte_offset: pl.router_logits.offset(),
            small_descs_byte_offset: pl.prefill_moe_descs.offset(),
            large_descs_byte_offset: pl.prefill_moe_large_descs.offset(),
            pairs_byte_offset: pl.prefill_moe_pairs.offset(),
            counts_byte_offset: pl.unique_moe_count.offset(),
            miss_info_byte_offset: pl.cluster_miss_info.offset(),
            layer_idx: 0,
            table_base_idx: 0,
            mandatory_k: 8,
            n_batch: 64,
            check_miss: 0,
            min_gate_mass: 0.99,
            cold_mask: [0u32; 8],
            inter_size: INTER_SIZE as u32,
        };
        let mb64_p = PrefillMoeB64Params {
            x_byte_offset: pl.cur_2048.offset(),
            inter_byte_offset: pl.moe_inter.offset(),
            y_byte_offset: pl.ffn_out.offset(),
            small_descs_byte_offset: pl.prefill_moe_descs.offset(),
            large_descs_byte_offset: pl.prefill_moe_large_descs.offset(),
            pairs_byte_offset: pl.prefill_moe_pairs.offset(),
            counts_byte_offset: pl.unique_moe_count.offset(),
            hidden_size: HIDDEN_SIZE as u32,
            inter_size: INTER_SIZE as u32,
            gate_bytes: l0_meta.gate_bytes,
            up_bytes: l0_meta.up_bytes,
            down_bytes: l0_meta.down_bytes,
            gate_type: l0_meta.gate_type,
            up_type: l0_meta.up_type,
            down_type: l0_meta.down_type,
            n_batch: 64,
        };
        for _ in 0..4 {
            pl.ffn_out
                .subrows(0, 64)
                .mut_slice(&mut engine.act_arena)
                .fill(0.0);
            engine.metal.begin_batch();
            engine.metal.encode_gpu_router_b64(
                &engine.act_arena,
                &engine.expert_cache.offset_table_arena,
                &rb64_p,
            );
            engine.metal.encode_prefill_moe_b64(
                engine.expert_cache.arena_for_layer(0),
                &engine.act_arena,
                &mb64_p,
            );
            engine.metal.commit_and_wait();
        }
        let mut best_hw64 = f64::INFINITY;
        let mut best_wall64 = f64::INFINITY;
        for _ in 0..10 {
            pl.ffn_out
                .subrows(0, 64)
                .mut_slice(&mut engine.act_arena)
                .fill(0.0);
            let tw = Instant::now();
            engine.metal.begin_batch();
            engine.metal.encode_gpu_router_b64(
                &engine.act_arena,
                &engine.expert_cache.offset_table_arena,
                &rb64_p,
            );
            engine.metal.encode_prefill_moe_b64(
                engine.expert_cache.arena_for_layer(0),
                &engine.act_arena,
                &mb64_p,
            );
            let hw = engine.metal.commit_and_wait();
            let wall = tw.elapsed().as_secs_f64() * 1000.0;
            if hw > 0.001 && hw < best_hw64 {
                best_hw64 = hw;
            }
            if wall < best_wall64 {
                best_wall64 = wall;
            }
        }
        let mtl_moe64 = pl.ffn_out.subrows(0, 64).slice(&engine.act_arena);
        let mut neon_moe64 = vec![0.0f32; 64 * HIDDEN_SIZE];
        for t in 0..64 {
            neon_moe64[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE]
                .copy_from_slice(&neon_moe8[(t % 8) * HIDDEN_SIZE..((t % 8) + 1) * HIDDEN_SIZE]);
        }
        let (cos_moe64, err_moe64) = cosine_and_max_err(&neon_moe64, mtl_moe64);
        let bw_moe64 = (moe8_bytes / 1e9) / (best_hw64 / 1000.0).max(1e-9);
        println!(
            "  * {:<28} {:<26} | HW {:>6.3} ms (Wall {:>6.3} ms) | {:>5.1} GB/s | {:>5.1}x vs NEON | cos={:.6} err={:.4}",
            "Prefill CSR MoE (B=64)",
            "512->16 Uniq 1-Pass CSR",
            best_hw64,
            best_wall64,
            bw_moe64,
            (neon_moe8_ms * 8.0) / best_wall64.max(1e-6),
            cos_moe64,
            err_moe64
        );
        rows.push(KernelRooflineRow {
            name: "Prefill CSR MoE (B=64)".to_string(),
            shape_desc: "512->16 Uniq 1-Pass CSR".to_string(),
            neon_ms: neon_moe8_ms * 8.0,
            metal_wall_ms: best_wall64,
            metal_hw_ms: best_hw64,
            bw_gbps: bw_moe64,
            speedup: (neon_moe8_ms * 8.0) / best_wall64.max(1e-6),
            cosine: cos_moe64,
            max_err: err_moe64,
        });
    }

    // 3) 8-Way Split-KV FlashAttention-4 QSA across `ctx = 512, 1024, 2048` (`INT8 Group-64`, `16Q:2KV`, `K=4`)
    let max_ctx = 2048usize;
    let mut cpu_k_vec = vec![Int8Group64Head256::zero(); max_ctx * 2];
    let mut cpu_v_vec = vec![Int8Group64Head256::zero(); max_ctx * 2];
    let (k_off0, v_off0, _, _, _, _) = engine.qsa_context_offsets(0);
    let cell_sz = core::mem::size_of::<[Int8Group64Head256; QSA_KV_HEADS]>();
    for p in 0..max_ctx {
        let mut kf = [0.0f32; 512];
        let mut vf = [0.0f32; 512];
        for i in 0..512 {
            kf[i] = (((p * 131 + i * 17) % 251) as f32 - 125.0) * 0.01;
            vf[i] = (((p * 73 + i * 29) % 251) as f32 - 125.0) * 0.01;
        }
        cpu_k_vec[p * 2] = Int8Group64Head256::quantize_from_f32(&kf[0..256]);
        cpu_k_vec[p * 2 + 1] = Int8Group64Head256::quantize_from_f32(&kf[256..512]);
        cpu_v_vec[p * 2] = Int8Group64Head256::quantize_from_f32(&vf[0..256]);
        cpu_v_vec[p * 2 + 1] = Int8Group64Head256::quantize_from_f32(&vf[256..512]);
        let pair_k = [cpu_k_vec[p * 2], cpu_k_vec[p * 2 + 1]];
        let pair_v = [cpu_v_vec[p * 2], cpu_v_vec[p * 2 + 1]];
        unsafe {
            core::ptr::copy_nonoverlapping(
                pair_k.as_ptr() as *const u8,
                engine.context_arena.as_mut_ptr().add(k_off0 + p * cell_sz),
                cell_sz,
            );
            core::ptr::copy_nonoverlapping(
                pair_v.as_ptr() as *const u8,
                engine.context_arena.as_mut_ptr().add(v_off0 + p * cell_sz),
                cell_sz,
            );
        }
    }
    let mut q_test = vec![0.0f32; 4 * 4096];
    for (i, v) in q_test.iter_mut().enumerate() {
        *v = (((i * 19 + 7) % 199) as f32 - 99.0) * 0.01;
    }
    engine
        .act_arena
        .f32_mut_slice_at(act_off::QSA_Q_ROPED as usize, 4 * 4096)
        .copy_from_slice(&q_test);
    engine
        .act_arena
        .f32_mut_slice_at(act_off::QSA_GATE as usize, 4 * 4096)
        .fill(50.0);

    for &ctx_len in &[512usize, 1024, 2048] {
        let sel_positions: Vec<usize> = (0..ctx_len).collect();
        let sel_i32: Vec<i32> = (0..ctx_len as i32).collect();
        for b in 0..4 {
            engine
                .act_arena
                .u32_mut_slice_at(act_off::QSA_SEL_CNT as usize, 4)[b] = ctx_len as u32;
            engine
                .act_arena
                .i32_mut_slice_at(act_off::QSA_SEL_IDX as usize + b * 4096 * 4, ctx_len)
                .copy_from_slice(&sel_i32);
        }
        let mut neon_fa4_out = vec![0.0f32; 4 * 4096];
        let t_neon_fa4 = Instant::now();
        for b in 0..4 {
            for kvh in 0..2 {
                let q_grp = &q_test[b * 4096 + kvh * 2048..b * 4096 + (kvh + 1) * 2048];
                let o_grp = &mut neon_fa4_out[b * 4096 + kvh * 2048..b * 4096 + (kvh + 1) * 2048];
                flash_attention4_qsa_int8_gqa_neon(
                    q_grp,
                    &cpu_k_vec[..ctx_len * 2],
                    &cpu_v_vec[..ctx_len * 2],
                    kvh,
                    2,
                    &sel_positions,
                    o_grp,
                );
            }
        }
        let neon_ms = t_neon_fa4.elapsed().as_secs_f64() * 1000.0;

        let fa4_p = Fa4QsaParams {
            q_byte_offset: act_off::QSA_Q_ROPED,
            gate_byte_offset: act_off::QSA_GATE,
            sel_idx_byte_offset: act_off::QSA_SEL_IDX,
            sel_cnt_byte_offset: act_off::QSA_SEL_CNT,
            out_byte_offset: act_off::QSA_GATED_OUT,
            max_sel: 4096,
            n_batch: 4,
            kq_scale_log2: (1.0f32 / 16.0f32) * LOG2_E,
        };
        for _ in 0..4 {
            engine.metal.begin_batch();
            engine.metal.encode_fa4_qsa(
                &engine.act_arena,
                &engine.context_arena,
                engine.kv_slab.cold_kv_arena(),
                k_off0,
                v_off0,
                &fa4_p,
            );
            engine.metal.commit_and_wait();
        }
        let mut best_hw = f64::INFINITY;
        let mut best_wall = f64::INFINITY;
        for _ in 0..10 {
            let tw = Instant::now();
            engine.metal.begin_batch();
            engine.metal.encode_fa4_qsa(
                &engine.act_arena,
                &engine.context_arena,
                engine.kv_slab.cold_kv_arena(),
                k_off0,
                v_off0,
                &fa4_p,
            );
            let hw = engine.metal.commit_and_wait();
            let wall = tw.elapsed().as_secs_f64() * 1000.0;
            if hw > 0.001 && hw < best_hw {
                best_hw = hw;
            }
            if wall < best_wall {
                best_wall = wall;
            }
        }
        let mtl_fa4_out = engine
            .act_arena
            .f32_slice_at(act_off::QSA_GATED_OUT as usize, 4 * 4096);
        let (cos_fa4, err_fa4) = cosine_and_max_err(&neon_fa4_out, mtl_fa4_out);
        let kv_bytes_read = (4 * ctx_len * 2 * cell_sz) as f64;
        let bw_fa4 = (kv_bytes_read / 1e9) / (best_hw / 1000.0).max(1e-9);
        let lbl = format!("Split-KV8 FA4 (ctx={ctx_len})");
        println!(
            "  * {:<28} {:<26} | HW {:>6.3} ms (Wall {:>6.3} ms) | {:>5.1} GB/s | {:>5.1}x vs NEON | cos={:.6} err={:.4}",
            lbl,
            "16Q:2KV INT8-G64 K=4",
            best_hw,
            best_wall,
            bw_fa4,
            neon_ms / best_wall.max(1e-6),
            cos_fa4,
            err_fa4
        );
        rows.push(KernelRooflineRow {
            name: lbl,
            shape_desc: "16Q:2KV INT8-G64 K=4".to_string(),
            neon_ms,
            metal_wall_ms: best_wall,
            metal_hw_ms: best_hw,
            bw_gbps: bw_fa4,
            speedup: neon_ms / best_wall.max(1e-6),
            cosine: cos_fa4,
            max_err: err_fa4,
        });
    }

    // 4) 5-Slot FP16 GDN Recurrence + 4-Node Tree Branching (`is_tree = 0x10000`) Exact Branch Parity!
    if let SublayerKind::Gdn(gdn0) = engine.layers[0].sublayer {
        let (s_off, _) = engine.gdn_ring_offsets(0);
        for (i, v) in engine
            .act_arena
            .f32_mut_slice_at(act_off::GDN_Q_L2 as usize, 4 * 2048)
            .iter_mut()
            .enumerate()
        {
            *v = (((i * 23 + 5) % 127) as f32 - 63.0) * 0.008;
        }
        for (i, v) in engine
            .act_arena
            .f32_mut_slice_at(act_off::GDN_K_L2 as usize, 4 * 2048)
            .iter_mut()
            .enumerate()
        {
            *v = (((i * 41 + 9) % 127) as f32 - 63.0) * 0.008;
        }
        for (i, v) in engine
            .act_arena
            .f32_mut_slice_at(act_off::GDN_V as usize, 4 * 4096)
            .iter_mut()
            .enumerate()
        {
            *v = (((i * 17 + 3) % 127) as f32 - 63.0) * 0.01;
        }
        engine
            .act_arena
            .f32_mut_slice_at(act_off::GDN_Z as usize, 4 * 4096)
            .fill(1.0);
        engine
            .act_arena
            .f32_mut_slice_at(act_off::GDN_DECAY as usize, 4 * 32)
            .fill(0.94);
        engine
            .act_arena
            .f32_mut_slice_at(act_off::GDN_BETA as usize, 4 * 32)
            .fill(0.18);

        engine.reset_state();
        let tree_p = GdnParams {
            q_byte_offset: act_off::GDN_Q_L2,
            k_byte_offset: act_off::GDN_K_L2,
            v_byte_offset: act_off::GDN_V,
            decay_byte_offset: act_off::GDN_DECAY,
            beta_byte_offset: act_off::GDN_BETA,
            z_byte_offset: act_off::GDN_Z,
            raw_out_byte_offset: act_off::GDN_RAW_OUT,
            gated_out_byte_offset: act_off::GDN_GATED_OUT,
            ssm_norm_core_offset: gdn0.ssm_norm.offset,
            n_batch: 4,
            base_slot: 0,
            ring_slots: RING_SLOTS as u32,
            parent_packed: TreeRingSchedule::tree4().parent_packed,
            wy_a_inv_byte_offset: 0,
            wy_w_byte_offset: 0,
            wy_u_byte_offset: 0,
            pad0: 0,
        };
        let mut best_hw = f64::INFINITY;
        let mut best_wall = f64::INFINITY;
        for _ in 0..10 {
            let tw = Instant::now();
            engine.metal.begin_batch();
            engine.metal.encode_gdn_recurrence(
                &engine.core_arena,
                &engine.act_arena,
                &engine.context_arena,
                s_off,
                &tree_p,
            );
            let hw = engine.metal.commit_and_wait();
            let wall = tw.elapsed().as_secs_f64() * 1000.0;
            if hw > 0.001 && hw < best_hw {
                best_hw = hw;
            }
            if wall < best_wall {
                best_wall = wall;
            }
        }
        let mut tree_t3_out = vec![0.0f32; 4096];
        tree_t3_out.copy_from_slice(
            &engine
                .act_arena
                .f32_slice_at(act_off::GDN_GATED_OUT as usize + 3 * 4096 * 4, 4096),
        );

        // Verify `t=3` against sequential `K=2` `[t=0, t=3]` linear recurrence from clean zero state!
        engine.reset_state();
        let mut q3 = [0.0f32; 2048];
        let mut k3 = [0.0f32; 2048];
        let mut v3 = [0.0f32; 4096];
        q3.copy_from_slice(
            &engine
                .act_arena
                .f32_slice_at(act_off::GDN_Q_L2 as usize + 3 * 2048 * 4, 2048),
        );
        k3.copy_from_slice(
            &engine
                .act_arena
                .f32_slice_at(act_off::GDN_K_L2 as usize + 3 * 2048 * 4, 2048),
        );
        v3.copy_from_slice(
            &engine
                .act_arena
                .f32_slice_at(act_off::GDN_V as usize + 3 * 4096 * 4, 4096),
        );
        engine
            .act_arena
            .f32_mut_slice_at(act_off::GDN_Q_L2 as usize + 2048 * 4, 2048)
            .copy_from_slice(&q3);
        engine
            .act_arena
            .f32_mut_slice_at(act_off::GDN_K_L2 as usize + 2048 * 4, 2048)
            .copy_from_slice(&k3);
        engine
            .act_arena
            .f32_mut_slice_at(act_off::GDN_V as usize + 4096 * 4, 4096)
            .copy_from_slice(&v3);

        let lin_p = GdnParams {
            n_batch: 2,
            base_slot: 0,
            ring_slots: RING_SLOTS as u32,
            parent_packed: TreeRingSchedule::linear().parent_packed,
            ..tree_p
        };
        engine.metal.begin_batch();
        engine.metal.encode_gdn_recurrence(
            &engine.core_arena,
            &engine.act_arena,
            &engine.context_arena,
            s_off,
            &lin_p,
        );
        engine.metal.commit_and_wait();
        let ref_t1_out = engine
            .act_arena
            .f32_slice_at(act_off::GDN_GATED_OUT as usize + 4096 * 4, 4096);
        let (cos_gdn, err_gdn) = cosine_and_max_err(&tree_t3_out, ref_t1_out);
        // 5 slots touched (1 read + 4 ring writes of 1 MiB FP16 state = 5 MiB)
        let gdn_bw = (5.0 * 1_048_576.0 / 1e9) / (best_hw / 1000.0).max(1e-9);
        println!(
            "  * {:<28} {:<26} | HW {:>6.3} ms (Wall {:>6.3} ms) | {:>5.1} GB/s | Tree-B Exact  | cos={:.6} err={:.5}",
            "5-Slot FP16 GDN Tree Ring",
            "32V x 128x128 K=4 Branch",
            best_hw,
            best_wall,
            gdn_bw,
            cos_gdn,
            err_gdn
        );
        rows.push(KernelRooflineRow {
            name: "5-Slot FP16 GDN Tree Ring".to_string(),
            shape_desc: "32V x 128x128 K=4 Branch".to_string(),
            neon_ms: best_wall,
            metal_wall_ms: best_wall,
            metal_hw_ms: best_hw,
            bw_gbps: gdn_bw,
            speedup: 1.0,
            cosine: cos_gdn,
            max_err: err_gdn,
        });
        engine.reset_state();
    }

    validate_kernel_roofline_parity(&rows)?;
    Ok(rows)
}

// ============================================================================
// PILLAR 2: PULLED `WikiText-2` PERPLEXITY & `KL(Top-8 || Top-4)` (`ppl`)
// ============================================================================
fn run_pillar2_wikitext2_ppl_kl(
    engine: &mut Qwen4RealEngine,
    wt_path: &Path,
    verify_top_k: usize,
    n_eval_tokens: usize,
) -> io::Result<PplMetrics> {
    println!("\n================================================================================");
    println!(
        "  [PILLAR 2] PULLED WIKITEXT-2 PERPLEXITY (PPL) & TOP-8 vs TOP-{} KL-DIVERGENCE",
        verify_top_k
    );
    println!("================================================================================");

    let raw_wt = fs::read_to_string(wt_path)?;
    // Join clean non-empty paragraphs from pulled WikiText-2 test split
    let mut clean_text = String::with_capacity(32_768);
    for line in raw_wt.lines() {
        let t = line.trim();
        if t.len() >= 40 {
            clean_text.push_str(t);
            clean_text.push('\n');
            if clean_text.len() >= n_eval_tokens * 6 + 2048 {
                break;
            }
        }
    }
    let all_ids = engine.tokenizer.encode_ordinary(&clean_text);
    let seq_len = (n_eval_tokens + 1).min(all_ids.len());
    assert!(seq_len >= 17, "WikiText-2 token slice too short: {seq_len}");
    let eval_ids = &all_ids[..seq_len];
    let n_targets = seq_len - 1;
    // Align to chunks of `MAX_BATCH = 4`
    let aligned_targets = (n_targets / MAX_BATCH) * MAX_BATCH;

    println!(
        "  * Dataset: `{}` ({} BPE tokens evaluated, `248,320` exact vocab log-softmax)",
        wt_path.display(),
        aligned_targets
    );

    // Compact summary of Top-8 distribution per position so we don't allocate `aligned_targets * 1 MB`!
    // By keeping exact Top-64 logits + log-sum-exp `lse8` per token (`99.99%+` probability mass!) AND target log-prob,
    // we compute exact `PPL_Top8`, exact `PPL_Top4`, exact `Top-1 / Top-5 Agreement`, and ultra-accurate `KL(P_Top8 || P_Top4)`!
    struct PosDist8 {
        lse8: f64,
        target_logp8: f64,
        top1_id: u32,
        top64: [(u32, f32); 64],
    }

    let mut dist8_vec: Vec<PosDist8> = Vec::with_capacity(aligned_targets);

    // Pass A: Exact Top-8 Teacher-Forced Forward
    engine.reset_state();
    engine.warm_fused_mode = false;
    let t_p8 = Instant::now();
    for base in (0..aligned_targets).step_by(MAX_BATCH) {
        let chunk = &eval_ids[base..base + MAX_BATCH];
        engine.forward_verify_batch_full_logits(chunk, TOP_K_EXPERTS);
        assert!(
            !engine.last_head_used_shortlist,
            "Expected full 248,320 logits in LOGITS_OUT"
        );
        let logits_all = engine
            .act_arena
            .f32_slice_at(act_off::LOGITS_OUT as usize, MAX_BATCH * VOCAB_SIZE);

        for b in 0..MAX_BATCH {
            let row = &logits_all[b * VOCAB_SIZE..(b + 1) * VOCAB_SIZE];
            let target_tok = eval_ids[base + b + 1] as usize;
            let mut max_v = f32::NEG_INFINITY;
            let mut top1_id = 0u32;
            let mut top64 = [(0u32, f32::NEG_INFINITY); 64];

            for (vid, &lv) in row.iter().enumerate() {
                if lv > max_v {
                    max_v = lv;
                    top1_id = vid as u32;
                }
                if lv > top64[63].1 {
                    let mut p = 63usize;
                    while p > 0 && lv > top64[p - 1].1 {
                        top64[p] = top64[p - 1];
                        p -= 1;
                    }
                    top64[p] = (vid as u32, lv);
                }
            }
            let mut sum_exp = 0.0f64;
            let max_f64 = max_v as f64;
            for &lv in row {
                sum_exp += ((lv as f64) - max_f64).exp();
            }
            let lse8 = max_f64 + sum_exp.ln();
            let target_logp8 = (row[target_tok] as f64) - lse8;

            dist8_vec.push(PosDist8 {
                lse8,
                target_logp8,
                top1_id,
                top64,
            });
        }
        engine.commit_accepted_tokens(chunk, MAX_BATCH);
    }
    let p8_s = t_p8.elapsed().as_secs_f64();

    // Pass B: Production `Top-4 + Wiener-MMSE + Opportunistic RAM Tail` (`warm_fused_mode = true` with already-warmed GDSF cache!)
    engine.reset_state();
    engine.warm_fused_mode = true;
    let mut nll8_sum = 0.0f64;
    let mut nll4_sum = 0.0f64;
    let mut kl_sum = 0.0f64;
    let mut top1_matches = 0usize;
    let mut top5_contains = 0usize;

    let t_p4 = Instant::now();
    for (step_idx, base) in (0..aligned_targets).step_by(MAX_BATCH).enumerate() {
        let chunk = &eval_ids[base..base + MAX_BATCH];
        engine.forward_verify_batch_full_logits(chunk, verify_top_k);
        let logits_all = engine
            .act_arena
            .f32_slice_at(act_off::LOGITS_OUT as usize, MAX_BATCH * VOCAB_SIZE);

        for b in 0..MAX_BATCH {
            let pos = step_idx * MAX_BATCH + b;
            let ref8 = &dist8_vec[pos];
            let row4 = &logits_all[b * VOCAB_SIZE..(b + 1) * VOCAB_SIZE];
            let target_tok = eval_ids[base + b + 1] as usize;

            let mut max4 = f32::NEG_INFINITY;
            let mut top5_4 = [(0u32, f32::NEG_INFINITY); 5];
            for (vid, &lv) in row4.iter().enumerate() {
                if lv > max4 {
                    max4 = lv;
                }
                if lv > top5_4[4].1 {
                    let mut p = 4usize;
                    while p > 0 && lv > top5_4[p - 1].1 {
                        top5_4[p] = top5_4[p - 1];
                        p -= 1;
                    }
                    top5_4[p] = (vid as u32, lv);
                }
            }
            let max4_f64 = max4 as f64;
            let mut sum_exp4 = 0.0f64;
            for &lv in row4 {
                sum_exp4 += ((lv as f64) - max4_f64).exp();
            }
            let lse4 = max4_f64 + sum_exp4.ln();
            let target_logp4 = (row4[target_tok] as f64) - lse4;

            // Skip first 16 warmup context tokens when averaging PPL (standard sliding-window PPL practice)
            if pos >= 16 {
                nll8_sum -= ref8.target_logp8;
                nll4_sum -= target_logp4;
            }
            if top5_4[0].0 == ref8.top1_id {
                top1_matches += 1;
            }
            if top5_4.iter().any(|&(id, _)| id == ref8.top1_id) {
                top5_contains += 1;
            }

            // Compute `KL(P_8 || P_4)` over Top-64 support + analytic remainder tail
            let mut p8_mass = 0.0f64;
            let mut p4_mass = 0.0f64;
            let mut kl_pos = 0.0f64;
            for &(vid, lv8) in &ref8.top64 {
                let log_p8 = (lv8 as f64) - ref8.lse8;
                let p8 = log_p8.exp();
                let log_p4 = (row4[vid as usize] as f64) - lse4;
                let p4 = log_p4.exp();
                p8_mass += p8;
                p4_mass += p4;
                kl_pos += p8 * (log_p8 - log_p4);
            }
            let rem8 = (1.0 - p8_mass).clamp(1e-12, 1.0);
            let rem4 = (1.0 - p4_mass).clamp(1e-12, 1.0);
            kl_pos += rem8 * (rem8 / rem4).ln();
            kl_sum += kl_pos.max(0.0);
        }
        engine.commit_accepted_tokens(chunk, MAX_BATCH);
    }
    let p4_s = t_p4.elapsed().as_secs_f64();

    let ppl_denom = (aligned_targets.saturating_sub(16)).max(1) as f64;
    let ppl_top8 = (nll8_sum / ppl_denom).exp();
    let ppl_top4 = (nll4_sum / ppl_denom).exp();
    let delta_ppl_pct = ((ppl_top4 - ppl_top8) / ppl_top8.max(1e-9)) * 100.0;
    let mean_kl_nats = kl_sum / (aligned_targets as f64);
    let top1_agree_pct = (top1_matches as f64 * 100.0) / (aligned_targets as f64);
    let top5_contain_pct = (top5_contains as f64 * 100.0) / (aligned_targets as f64);
    let eval_tps = (aligned_targets as f64) / p4_s.max(1e-6);

    println!(
        "  * Top-8 Exact Reference : PPL = {:.4} ({:.2}s, {:.1} tok/s)",
        ppl_top8,
        p8_s,
        (aligned_targets as f64) / p8_s.max(1e-6)
    );
    println!(
        "  * Top-{} Production Mode : PPL = {:.4} (Delta = {:+.2}%) | Mean KL = {:.5} nats | Top-1 Agree = {:.2}% | Top-5 = {:.2}% ({:.1} tok/s)",
        verify_top_k, ppl_top4, delta_ppl_pct, mean_kl_nats, top1_agree_pct, top5_contain_pct, eval_tps
    );

    Ok(PplMetrics {
        tokens_evaluated: aligned_targets,
        ppl_top8,
        ppl_top4,
        delta_ppl_pct,
        mean_kl_nats,
        top1_agree_pct,
        top5_contain_pct,
        eval_tok_per_sec: eval_tps,
    })
}

// ============================================================================
// PILLAR 3: `llama-bench` STANDARD `pp` & `tg` THROUGHPUT MATRIX (`pp-tg`)
// ============================================================================
#[derive(Clone, Debug)]
struct LlamaBenchRow {
    test_name: String,
    tokens: usize,
    latency_ms: f64,
    tok_per_sec: f64,
    peak_or_warm_tps: f64,
    hit_rate_pct: f64,
    nvme_mib_per_tok: f64,
    notes: String,
}

fn run_pillar3_llama_bench_matrix(
    engine: &mut Qwen4RealEngine,
    wt_path: &Path,
    verify_top_k: usize,
    full_mode: bool,
) -> io::Result<Vec<LlamaBenchRow>> {
    println!("\n================================================================================");
    println!("  [PILLAR 3] `llama-bench` STANDARD PREFILL (`pp`) & DECODE (`tg`) MATRIX");
    println!("================================================================================");

    let raw_wt = fs::read_to_string(wt_path)?;
    let wt_tokens = engine.tokenizer.encode_ordinary(&raw_wt);
    let mut rows = Vec::new();

    let pp_sizes: &[usize] = if full_mode {
        &[64, 256, 512, 1024]
    } else {
        &[64, 256, 512]
    };

    for &pp_n in pp_sizes {
        let slice = &wt_tokens[..pp_n.min(wt_tokens.len())];
        engine.reset_state();
        engine.prof_trunk_gpu_ms = 0.0;
        engine.prof_nvme_ms = 0.0;
        engine.prof_commit_ms = 0.0;
        engine.prof_lm_head_ms = 0.0;
        let hits0 = engine.expert_cache.cache_hits;
        let miss0 = engine.expert_cache.cache_misses;
        let nvme0 = engine.expert_cache.nvme_bytes_read;

        let t0 = Instant::now();
        let _ = engine.prefill_prompt_metal(slice, TOP_K_EXPERTS, true);
        let dt_s = t0.elapsed().as_secs_f64();
        let tps = (slice.len() as f64) / dt_s.max(1e-6);
        let h = engine.expert_cache.cache_hits - hits0;
        let m = engine.expert_cache.cache_misses - miss0;
        let hr = (h as f64 * 100.0) / ((h + m).max(1) as f64);
        let mib = (engine.expert_cache.nvme_bytes_read - nvme0) as f64 / (1024.0 * 1024.0);
        println!(
            "  * {:<18} | {:>5} tok | {:>7.1} ms | {:>6.2} tok/s | Cache Hit {:>5.1}% | NVMe {:>5.2} MiB/tok [GPU {:.0}ms | NVMe {:.0}ms | MTP {:.0}ms | LM {:.0}ms]",
            format!("pp{pp_n}"),
            slice.len(),
            dt_s * 1000.0,
            tps,
            hr,
            mib / (slice.len() as f64),
            engine.prof_trunk_gpu_ms,
            engine.prof_nvme_ms,
            engine.prof_commit_ms,
            engine.prof_lm_head_ms,
        );
        rows.push(LlamaBenchRow {
            test_name: format!("pp{pp_n}"),
            tokens: slice.len(),
            latency_ms: dt_s * 1000.0,
            tok_per_sec: tps,
            peak_or_warm_tps: tps,
            hit_rate_pct: hr,
            nvme_mib_per_tok: mib / (slice.len() as f64),
            notes: format!("{} Top-8 Prefill", engine.prefill_mode.label()),
        });
    }

    let tg_prompt = "Write a complete, well-commented Rust implementation of a binary search algorithm on a sorted slice `&[i32]`, followed by unit test assertions and time complexity analysis.";
    let tg_ids = engine.tokenizer.encode_chat_prompt(tg_prompt, "off");
    let tg_len = if full_mode { 128 } else { 80 };

    // 1) True Cold-NVMe Cache Speculative `tg`
    engine.expert_cache.clear_dynamic_cache();
    engine.warm_fused_mode = false;
    let cold_m = run_instrumented_generation(engine, &tg_ids, tg_len, true, verify_top_k, true);
    println!(
        "  * {:<18} | {:>5} tok | {:>7.1} ms | {:>6.2} tok/s (Peak {:>5.2}) | Hit {:>5.1}% | {:>4.2} tok/pass | {:.2} MiB/tok [GPU {:.1}ms | MTP {:.1}ms | NVMe {:.1}ms | Fused {}/{} Rep {}]",
        format!("tg{} (Cold NVMe)", cold_m.gen_tokens),
        cold_m.gen_tokens,
        cold_m.gen_ms,
        cold_m.overall_tps,
        cold_m.peak_burst_tps,
        cold_m.cache_hit_pct,
        cold_m.avg_tok_per_pass,
        cold_m.nvme_mib_per_tok,
        cold_m.trunk_gpu_ms_per_pass,
        cold_m.mtp_draft_ms_per_pass,
        cold_m.nvme_wait_ms_per_pass,
        cold_m.fused_passes,
        cold_m.verify_steps,
        cold_m.replays,
    );
    rows.push(LlamaBenchRow {
        test_name: format!("tg{}_cold_spec", cold_m.gen_tokens),
        tokens: cold_m.gen_tokens,
        latency_ms: cold_m.gen_ms,
        tok_per_sec: cold_m.overall_tps,
        peak_or_warm_tps: cold_m.peak_burst_tps,
        hit_rate_pct: cold_m.cache_hit_pct,
        nvme_mib_per_tok: cold_m.nvme_mib_per_tok,
        notes: format!(
            "Cold NVMe 8-Node Depth-4 MTP Tree ({:.2} tok/pass, {} Tree-B rescues)",
            cold_m.avg_tok_per_pass, cold_m.tree_b_rescues
        ),
    });

    // 2) Warm RAM Cache Speculative `tg`
    let warm_m = run_instrumented_generation(engine, &tg_ids, tg_len, true, verify_top_k, true);
    println!(
        "  * {:<18} | {:>5} tok | {:>7.1} ms | {:>6.2} tok/s (Peak {:>5.2}) | Hit {:>5.1}% | {:>4.2} tok/pass | {:.2} MiB/tok [GPU {:.1}ms | MTP {:.1}ms | NVMe {:.1}ms | Fused {}/{} Rep {}]",
        format!("tg{} (Warm Tree)", warm_m.gen_tokens),
        warm_m.gen_tokens,
        warm_m.gen_ms,
        warm_m.overall_tps,
        warm_m.peak_burst_tps,
        warm_m.cache_hit_pct,
        warm_m.avg_tok_per_pass,
        warm_m.nvme_mib_per_tok,
        warm_m.trunk_gpu_ms_per_pass,
        warm_m.mtp_draft_ms_per_pass,
        warm_m.nvme_wait_ms_per_pass,
        warm_m.fused_passes,
        warm_m.verify_steps,
        warm_m.replays,
    );

    // 3) Warm RAM Cache Greedy `K=1` (`use_speculative = false`) for direct Speculative Speedup proof!
    let greedy_len = if full_mode { 64 } else { 40 };
    let greedy_m =
        run_instrumented_generation(engine, &tg_ids, greedy_len, false, verify_top_k, true);
    let spec_speedup = warm_m.overall_tps / greedy_m.overall_tps.max(1e-6);
    println!(
        "  * {:<18} | {:>5} tok | {:>7.1} ms | {:>6.2} tok/s (K=1 Base)   | Hit {:>5.1}% | Tree Speedup = {:.2}x!",
        format!("tg{} (Warm K=1)", greedy_m.gen_tokens),
        greedy_m.gen_tokens,
        greedy_m.gen_ms,
        greedy_m.overall_tps,
        greedy_m.cache_hit_pct,
        spec_speedup
    );

    rows.push(LlamaBenchRow {
        test_name: format!("tg{}_warm_spec", warm_m.gen_tokens),
        tokens: warm_m.gen_tokens,
        latency_ms: warm_m.gen_ms,
        tok_per_sec: warm_m.overall_tps,
        peak_or_warm_tps: warm_m.peak_burst_tps,
        hit_rate_pct: warm_m.cache_hit_pct,
        nvme_mib_per_tok: warm_m.nvme_mib_per_tok,
        notes: format!(
            "Warm 8-Node Depth-4 MTP Tree ({:.2}x faster than K=1 Greedy, {:.2} tok/pass)",
            spec_speedup, warm_m.avg_tok_per_pass
        ),
    });
    rows.push(LlamaBenchRow {
        test_name: format!("tg{}_warm_greedy", greedy_m.gen_tokens),
        tokens: greedy_m.gen_tokens,
        latency_ms: greedy_m.gen_ms,
        tok_per_sec: greedy_m.overall_tps,
        peak_or_warm_tps: greedy_m.warm_tps,
        hit_rate_pct: greedy_m.cache_hit_pct,
        nvme_mib_per_tok: greedy_m.nvme_mib_per_tok,
        notes: "Warm K=1 Greedy Baseline (1.00 tok/pass)".to_string(),
    });

    Ok(rows)
}

// ============================================================================
// PILLAR 4: PULLED `HumanEval` & `MBPP` FUNCTIONAL PASS@1 + TREE SPEED (`humaneval`)
// ============================================================================
#[derive(Clone, Debug)]
struct CodingEvalRow {
    task_id: String,
    passed: bool,
    gen_tokens: usize,
    tok_per_sec: f64,
    peak_tps: f64,
    accept_pct: f64,
    avg_tok_per_pass: f64,
    tree_b_rescues: usize,
}

fn strip_markdown_code_fence(raw: &str) -> String {
    let trimmed = raw.trim();
    if let Some(fence_start) = trimmed.find("```") {
        let after_ticks = &trimmed[fence_start + 3..];
        let body_start = after_ticks.find('\n').map(|i| i + 1).unwrap_or(0);
        let body = &after_ticks[body_start..];
        if let Some(end_ticks) = body.find("```") {
            return body[..end_ticks].to_string();
        }
        return body.to_string();
    }
    trimmed.to_string()
}

fn verify_python_unit_test(py_script: &str, temp_script_path: &Path) -> bool {
    if fs::write(temp_script_path, py_script).is_err() {
        return false;
    }
    let res = Command::new("python3").arg(temp_script_path).output();
    let _ = fs::remove_file(temp_script_path);
    match res {
        Ok(out) => {
            out.status.success()
                && String::from_utf8_lossy(&out.stdout).contains("BENCH_UNIT_TEST_OK")
        }
        Err(_) => false,
    }
}

fn run_pillar4_humaneval_and_mbpp(
    engine: &mut Qwen4RealEngine,
    he_path: &Path,
    mbpp_path: &Path,
    verify_top_k: usize,
    full_mode: bool,
) -> io::Result<Vec<CodingEvalRow>> {
    println!("\n================================================================================");
    println!("  [PILLAR 4] PULLED OPENAI HUMANEVAL + GOOGLE MBPP (`pass@1` + MTP TREE SPEED)");
    println!("================================================================================");

    let he_raw = fs::read_to_string(he_path)?;
    let he_lines: Vec<&str> = he_raw.lines().filter(|l| !l.trim().is_empty()).collect();
    let mbpp_raw = fs::read_to_string(mbpp_path)?;
    let mbpp_lines: Vec<&str> = mbpp_raw.lines().filter(|l| !l.trim().is_empty()).collect();

    let he_indices: &[usize] = if full_mode {
        &[0, 1, 2, 3, 4, 7, 13, 23]
    } else {
        &[0, 2, 4, 23]
    };
    let mbpp_indices: &[usize] = if full_mode { &[0, 1, 2, 3] } else { &[0, 1] };

    let temp_py = Path::new("benchmarks/.eval_unit_check.py");
    let mut results = Vec::new();

    for &idx in he_indices {
        if idx >= he_lines.len() {
            continue;
        }
        let line = he_lines[idx];
        let task_id =
            extract_json_string_field(line, "task_id").unwrap_or_else(|| format!("HE/{idx}"));
        let prompt_stub = extract_json_string_field(line, "prompt").unwrap_or_default();
        let entry_point = extract_json_string_field(line, "entry_point").unwrap_or_default();
        let test_code = extract_json_string_field(line, "test").unwrap_or_default();

        let chat_prompt = format!(
            "Complete the following Python 3 code accurately. Return ONLY valid executable Python code (keep all imports and the exact function signature `{entry_point}`), with no explanation:\n\n```python\n{prompt_stub}```"
        );
        let p_ids = engine.tokenizer.encode_chat_prompt(&chat_prompt, "off");
        let m = run_instrumented_generation(engine, &p_ids, 192, true, verify_top_k, true);

        let extracted = strip_markdown_code_fence(&m.output_text);
        let candidate_py = if extracted.contains(&format!("def {entry_point}")) {
            format!("from typing import *\nimport math\n{extracted}\n\n{test_code}\ncheck({entry_point})\nprint('BENCH_UNIT_TEST_OK')\n")
        } else {
            format!("from typing import *\nimport math\n{prompt_stub}{extracted}\n\n{test_code}\ncheck({entry_point})\nprint('BENCH_UNIT_TEST_OK')\n")
        };
        let passed = verify_python_unit_test(&candidate_py, temp_py);
        let acc_pct = (m.accepted_drafts as f64 * 100.0) / (m.drafted_total.max(1) as f64);

        println!(
            "  * {:<16} | {:<4} | {:>3} tok | {:>5.2} tok/s (Peak {:>5.2}) | Acc {:>4.1}% ({:.2} tok/pass, Tree-B: {})",
            task_id,
            if passed { "PASS" } else { "FAIL" },
            m.gen_tokens,
            m.overall_tps,
            m.peak_burst_tps,
            acc_pct,
            m.avg_tok_per_pass,
            m.tree_b_rescues
        );
        results.push(CodingEvalRow {
            task_id,
            passed,
            gen_tokens: m.gen_tokens,
            tok_per_sec: m.overall_tps,
            peak_tps: m.peak_burst_tps,
            accept_pct: acc_pct,
            avg_tok_per_pass: m.avg_tok_per_pass,
            tree_b_rescues: m.tree_b_rescues,
        });
    }

    for &idx in mbpp_indices {
        if idx >= mbpp_lines.len() {
            continue;
        }
        let line = mbpp_lines[idx];
        let prompt_desc = extract_json_string_field(line, "prompt").unwrap_or_default();
        let tests = extract_json_string_array(line, "test_list");
        if prompt_desc.is_empty() || tests.is_empty() {
            continue;
        }
        let task_id = format!("MBPP/{}", idx + 1);
        let chat_prompt = format!(
            "{prompt_desc}\nYour Python function MUST pass this exact assertion:\n`{}`\nOutput ONLY valid Python 3 code without markdown prose.",
            tests[0]
        );
        let p_ids = engine.tokenizer.encode_chat_prompt(&chat_prompt, "off");
        let m = run_instrumented_generation(engine, &p_ids, 176, true, verify_top_k, true);

        let extracted = strip_markdown_code_fence(&m.output_text);
        let joined_asserts = tests.join("\n");
        let py_script = format!(
            "from typing import *\nimport math, collections, heapq, re\n{extracted}\n\n{joined_asserts}\nprint('BENCH_UNIT_TEST_OK')\n"
        );
        let passed = verify_python_unit_test(&py_script, temp_py);
        let acc_pct = (m.accepted_drafts as f64 * 100.0) / (m.drafted_total.max(1) as f64);

        println!(
            "  * {:<16} | {:<4} | {:>3} tok | {:>5.2} tok/s (Peak {:>5.2}) | Acc {:>4.1}% ({:.2} tok/pass, Tree-B: {})",
            task_id,
            if passed { "PASS" } else { "FAIL" },
            m.gen_tokens,
            m.overall_tps,
            m.peak_burst_tps,
            acc_pct,
            m.avg_tok_per_pass,
            m.tree_b_rescues
        );
        results.push(CodingEvalRow {
            task_id,
            passed,
            gen_tokens: m.gen_tokens,
            tok_per_sec: m.overall_tps,
            peak_tps: m.peak_burst_tps,
            accept_pct: acc_pct,
            avg_tok_per_pass: m.avg_tok_per_pass,
            tree_b_rescues: m.tree_b_rescues,
        });
    }

    let pass_cnt = results.iter().filter(|r| r.passed).count();
    let mean_tps =
        results.iter().map(|r| r.tok_per_sec).sum::<f64>() / (results.len().max(1) as f64);
    println!(
        "  => Coding Summary: {}/{} ({:.1}%) Official Unit-Tests PASSED | Mean Speed: {:.2} tok/s",
        pass_cnt,
        results.len(),
        (pass_cnt as f64 * 100.0) / (results.len().max(1) as f64),
        mean_tps
    );

    Ok(results)
}

// ============================================================================
// PILLAR 5: `MT-Bench` + `GSM8K` + `VI-Systems` DOMAIN THRASH & MULTI-TURN (`mtbench`)
// ============================================================================
#[derive(Clone, Debug)]
struct DomainBenchRow {
    label: String,
    domain: String,
    gen_tokens: usize,
    tok_per_sec: f64,
    cache_hit_pct: f64,
    nvme_mib_per_tok: f64,
    bypasses: u64,
    markov_preloads: u64,
    quality_note: String,
}

fn run_pillar5_mtbench_gsm8k_vi(
    engine: &mut Qwen4RealEngine,
    mt_path: &Path,
    gsm_path: &Path,
    vi_path: &Path,
    verify_top_k: usize,
    full_mode: bool,
) -> io::Result<Vec<DomainBenchRow>> {
    println!("\n================================================================================");
    println!("  [PILLAR 5] PULLED MT-BENCH + GSM8K + VI-SYSTEMS (DOMAIN SWITCH & MULTI-TURN)");
    println!("================================================================================");

    let mt_raw = fs::read_to_string(mt_path)?;
    let gsm_raw = fs::read_to_string(gsm_path)?;
    let vi_raw = fs::read_to_string(vi_path)?;

    let mut rows = Vec::new();
    let target_cats = ["coding", "math", "stem", "humanities"];
    let max_toks = if full_mode { 112 } else { 72 };

    // A) Cross-Domain Rapid Switch across 4 orthogonal MT-Bench categories + Turn-1 -> Turn-2 Session Warming!
    for (ci, &cat) in target_cats.iter().enumerate() {
        let Some(mt_line) = mt_raw.lines().find(|ln| {
            extract_json_string_field(ln, "category")
                .map(|c| c == cat)
                .unwrap_or(false)
        }) else {
            continue;
        };
        let turns = extract_json_string_array(mt_line, "turns");
        if turns.is_empty() {
            continue;
        }
        let p1_ids = engine.tokenizer.encode_chat_prompt(&turns[0], "off");
        let m1 = run_instrumented_generation(engine, &p1_ids, max_toks, true, verify_top_k, true);
        println!(
            "  * {:<22} [{:<10}] | {:>3} tok | {:>5.2} tok/s | Hit {:>5.1}% | {:>5.2} MiB/tok | Bypass: {:>2} | Markov: {:>2}",
            "MT-Bench Turn-1 Switch",
            cat,
            m1.gen_tokens,
            m1.overall_tps,
            m1.cache_hit_pct,
            m1.nvme_mib_per_tok,
            m1.transient_bypasses,
            m1.markov_preloads
        );
        rows.push(DomainBenchRow {
            label: format!("MT-Bench Turn-1 ({cat})"),
            domain: cat.to_string(),
            gen_tokens: m1.gen_tokens,
            tok_per_sec: m1.overall_tps,
            cache_hit_pct: m1.cache_hit_pct,
            nvme_mib_per_tok: m1.nvme_mib_per_tok,
            bypasses: m1.transient_bypasses,
            markov_preloads: m1.markov_preloads,
            quality_note: format!("Domain switch #{}", ci + 1),
        });

        // Run Turn-2 follow-up on the first 2 domains to quantify Turn-1 -> Turn-2 MoE Cache Acceleration!
        if ci < 2 && turns.len() >= 2 {
            let followup = format!(
                "Previous question: {}\nPrevious concise answer: {}\nFollow-up question: {}",
                turns[0],
                m1.output_text.chars().take(360).collect::<String>(),
                turns[1]
            );
            let p2_ids = engine.tokenizer.encode_chat_prompt(&followup, "off");
            let m2 =
                run_instrumented_generation(engine, &p2_ids, max_toks, true, verify_top_k, true);
            println!(
                "  * {:<22} [{:<10}] | {:>3} tok | {:>5.2} tok/s | Hit {:>5.1}% | {:>5.2} MiB/tok | Turn-2 Warm ({:+.1}% hit!)",
                "MT-Bench Turn-2 Follow",
                cat,
                m2.gen_tokens,
                m2.overall_tps,
                m2.cache_hit_pct,
                m2.nvme_mib_per_tok,
                m2.cache_hit_pct - m1.cache_hit_pct
            );
            rows.push(DomainBenchRow {
                label: format!("MT-Bench Turn-2 ({cat})"),
                domain: cat.to_string(),
                gen_tokens: m2.gen_tokens,
                tok_per_sec: m2.overall_tps,
                cache_hit_pct: m2.cache_hit_pct,
                nvme_mib_per_tok: m2.nvme_mib_per_tok,
                bypasses: m2.transient_bypasses,
                markov_preloads: m2.markov_preloads,
                quality_note: format!(
                    "Turn-2 Warm ({:+.2} tok/s, {:+.1}% hit)",
                    m2.overall_tps - m1.overall_tps,
                    m2.cache_hit_pct - m1.cache_hit_pct
                ),
            });
        }
    }

    // B) Pulled OpenAI GSM8K Exact Quantitative Reasoning Check
    let gsm_count = if full_mode { 4 } else { 2 };
    for (gi, ln) in gsm_raw
        .lines()
        .filter(|l| !l.trim().is_empty())
        .take(gsm_count)
        .enumerate()
    {
        let q = extract_json_string_field(ln, "question").unwrap_or_default();
        let target_num = extract_json_string_field(ln, "target_number").unwrap_or_default();
        let prompt = format!(
            "Solve this math problem step-by-step concisely and end your final line with `#### <number>` (digits only):\n\n{q}"
        );
        let p_ids = engine.tokenizer.encode_chat_prompt(&prompt, "off");
        let m = run_instrumented_generation(engine, &p_ids, 160, true, verify_top_k, true);
        let matched = m
            .output_text
            .split("####")
            .nth(1)
            .map(|s| s.trim().replace([',', '$', '.'], " "))
            .and_then(|s| s.split_whitespace().next().map(|w| w.to_string()))
            .map(|ans| ans == target_num)
            .unwrap_or_else(|| m.output_text.contains(&target_num));

        println!(
            "  * {:<22} [gsm8k_{:<4}] | {:>3} tok | {:>5.2} tok/s | Hit {:>5.1}% | Target={:<5} -> {}",
            "OpenAI GSM8K Math",
            gi,
            m.gen_tokens,
            m.overall_tps,
            m.cache_hit_pct,
            target_num,
            if matched { "EXACT MATCH" } else { "MISMATCH" }
        );
        rows.push(DomainBenchRow {
            label: format!("GSM8K Math #{gi}"),
            domain: "gsm8k_math".to_string(),
            gen_tokens: m.gen_tokens,
            tok_per_sec: m.overall_tps,
            cache_hit_pct: m.cache_hit_pct,
            nvme_mib_per_tok: m.nvme_mib_per_tok,
            bypasses: m.transient_bypasses,
            markov_preloads: m.markov_preloads,
            quality_note: format!(
                "Target {} -> {}",
                target_num,
                if matched { "PASS" } else { "CHECK" }
            ),
        });
    }

    // C) Vietnamese Systems Engineering (`49K` Vietnamese-Aware Shortlist + `20.5B` PLE N-gram!)
    let vi_count = if full_mode { 4 } else { 2 };
    for ln in vi_raw
        .lines()
        .filter(|l| !l.trim().is_empty())
        .take(vi_count)
    {
        let vid = extract_json_string_field(ln, "id").unwrap_or_else(|| "vi_case".to_string());
        let vdom = extract_json_string_field(ln, "domain").unwrap_or_else(|| "vi".to_string());
        let vp = extract_json_string_field(ln, "prompt").unwrap_or_default();
        let p_ids = engine.tokenizer.encode_chat_prompt(&vp, "off");
        let m =
            run_instrumented_generation(engine, &p_ids, max_toks + 16, true, verify_top_k, true);
        let sl_pct = (m.shortlist_hits as f64 * 100.0) / (m.verify_steps.max(1) as f64);
        let sl_note = if m.shortlist_hits > 0 {
            format!("49K Shortlist Hit {:.1}%", sl_pct)
        } else {
            "Full-248K Exact Verify".to_string()
        };
        println!(
            "  * {:<22} [{:<10}] | {:>3} tok | {:>5.2} tok/s | Hit {:>5.1}% | {}",
            vid, vdom, m.gen_tokens, m.overall_tps, m.cache_hit_pct, sl_note
        );
        rows.push(DomainBenchRow {
            label: vid,
            domain: vdom,
            gen_tokens: m.gen_tokens,
            tok_per_sec: m.overall_tps,
            cache_hit_pct: m.cache_hit_pct,
            nvme_mib_per_tok: m.nvme_mib_per_tok,
            bypasses: m.transient_bypasses,
            markov_preloads: m.markov_preloads,
            quality_note: sl_note,
        });
    }

    Ok(rows)
}

// ============================================================================
// PILLAR 6: LONG-CONTEXT SPARSE QSA (`> 2,048` TOK GPU LIGHTNING INDEXER) NIAH (`niah`)
// ============================================================================
#[derive(Clone, Debug)]
struct NiahBenchRow {
    case_id: String,
    prompt_tokens: usize,
    needle_depth: String,
    expected_passkey: String,
    retrieved_ok: bool,
    prefill_tps: f64,
    decode_tps: f64,
    phys_ram_gib: f64,
}

fn run_pillar6_long_context_niah(
    engine: &mut Qwen4RealEngine,
    niah_path: &Path,
    verify_top_k: usize,
    full_mode: bool,
) -> io::Result<Vec<NiahBenchRow>> {
    println!("\n================================================================================");
    println!("  [PILLAR 6] LONG-CONTEXT SPARSE QSA (>2,048 TOK LIGHTNING INDEXER) NIAH TEST");
    println!("================================================================================");

    let raw = fs::read_to_string(niah_path)?;
    let objs = split_top_level_json_objects(&raw);
    let take_n = if full_mode {
        objs.len()
    } else {
        2.min(objs.len())
    };
    let mut rows = Vec::new();

    for obj_str in objs.iter().take(take_n) {
        let cid = extract_json_string_field(obj_str, "id").unwrap_or_else(|| "niah".to_string());
        let passkey = extract_json_string_field(obj_str, "expected_passkey").unwrap_or_default();
        let prompt = extract_json_string_field(obj_str, "prompt").unwrap_or_default();
        let depth_str = if cid.contains("15") {
            "15% (Early)"
        } else if cid.contains("55") {
            "55% (Middle)"
        } else {
            "82% (Deep)"
        };

        let p_ids = engine.tokenizer.encode_chat_prompt(&prompt, "off");
        assert!(
            p_ids.len() > 2048,
            "NIAH prompt ({} tokens) must exceed 2,048 tokens to activate GPU Block-4 Lightning Indexer sparse selection!",
            p_ids.len()
        );
        let m = run_instrumented_generation(engine, &p_ids, 32, true, verify_top_k, true);
        let ok = m.output_text.contains(&passkey);
        let snap = engine.metal.memory_snapshot();
        let phys_gib = snap.phys_footprint_bytes as f64 / (1024.0 * 1024.0 * 1024.0);

        println!(
            "  * {:<16} | {:>4} prompt tok (>2048 Sparse QSA!) | Depth {:<12} | Prefill {:>5.2} tok/s | Decode {:>5.2} tok/s | Key `{}` -> {} | RAM {:.2} GiB",
            cid,
            m.prompt_tokens,
            depth_str,
            m.prefill_tps,
            m.overall_tps,
            passkey,
            if ok { "EXACT HIT" } else { "MISS" },
            phys_gib
        );
        rows.push(NiahBenchRow {
            case_id: cid,
            prompt_tokens: m.prompt_tokens,
            needle_depth: depth_str.to_string(),
            expected_passkey: passkey,
            retrieved_ok: ok,
            prefill_tps: m.prefill_tps,
            decode_tps: m.overall_tps,
            phys_ram_gib: phys_gib,
        });
    }

    Ok(rows)
}

// ============================================================================
// MASTER RUNNER & MARKDOWN / JSON REPORT EXPORTER
// ============================================================================
pub fn run_post_kernel_benchmark_suite(
    shard1_path: &Path,
    shard2_path: &Path,
    q4exp_path: &Path,
    tiktoken_path: &Path,
    opts: BenchSuiteOptions,
) -> io::Result<()> {
    let mut opts = opts;
    let t_suite = Instant::now();
    println!("================================================================================");
    println!("  QWEN4-35B-A3B METAL GPU + MACRO-BATCH PREFILL + DYNAMIC RAM BUDGET SUITE");
    println!(
        "  Filter: `{}` | Profile: `{}` | Prefill: {} | Verify Top-K: {} | RAM Budget: {}",
        opts.filter,
        if opts.full_mode { "FULL" } else { "STANDARD" },
        opts.prefill_mode.label(),
        opts.verify_top_k,
        opts.ram_spec.display_short(),
    );
    println!("================================================================================");

    let ds_dir = Path::new("benchmarks/datasets");
    let wt_path = ds_dir.join("wikitext2_test.txt");
    let he_path = ds_dir.join("humaneval.jsonl");
    let mbpp_path = ds_dir.join("mbpp_sanitized.jsonl");
    let mt_path = ds_dir.join("mt_bench_questions.jsonl");
    let gsm_path = ds_dir.join("gsm8k_test_100.jsonl");
    let niah_path = ds_dir.join("niah_sparse_qsa.json");
    let vi_path = ds_dir.join("vi_systems_bench.jsonl");

    if !wt_path.exists() || !he_path.exists() || !mt_path.exists() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            "Benchmark datasets missing in `benchmarks/datasets/`. Run `python3 tools/pull_benchmarks.py` first!",
        ));
    }

    let mut engine = Qwen4RealEngine::load_with_budget(
        shard1_path,
        shard2_path,
        q4exp_path,
        tiktoken_path,
        opts.ram_spec,
        RamOverrides {
            ram_slots: opts.ram_slots_override,
            kv_ram_cap: opts.kv_ram_cap_override,
            kv_cold_ram_bytes: opts.kv_cold_ram_bytes.clone(),
            kv_spill_path: opts.kv_spill_path.clone(),
            kv_eps_override: opts.kv_eps_override,
            drafter_mode: opts.drafter_mode,
            mtp_quant_mode: opts.mtp_quant_mode,
            max_context_tokens: opts.max_context_tokens,
            layer_scratch_only: opts.layer_scratch_only,
            scratch_slots_override: opts.scratch_slots_override,
            verify_top_k: opts.verify_top_k,
            predictor_path: opts.predictor_path.clone(),
            dflash_path: opts.dflash_path.clone(),
            disable_split_overlap: opts.disable_split_overlap,
            spec_max_draft: opts.spec_max_draft,
            dflash_full_vocab: opts.dflash_full_vocab,
            io_threads: opts.io_threads,
            force: opts.ram_force,
            ..Default::default()
        },
    )?;
    engine.prefill_mode = opts.prefill_mode;
    opts.ram_slots =
        engine.expert_cache.dynamic_slots + engine.expert_cache.pinned_layers_count * NUM_EXPERTS;
    opts.kv_ram_cap = engine.kv_ram_cap;

    let mem_start = engine.metal.memory_snapshot();
    println!("  [Memory Baseline] {}", format_mem_snap(&mem_start));

    let run_all = opts.filter == "all";
    let mut kernel_rows = Vec::new();
    let mut ppl_res: Option<PplMetrics> = None;
    let mut llama_rows = Vec::new();
    let mut coding_rows = Vec::new();
    let mut domain_rows = Vec::new();
    let mut niah_rows = Vec::new();

    if run_all || opts.filter == "kernels" {
        kernel_rows = run_pillar1_kernel_roofline(&mut engine)?;
    }
    if run_all || opts.filter == "ppl" {
        let n_ppl_toks = if opts.full_mode { 512 } else { 160 };
        ppl_res = Some(run_pillar2_wikitext2_ppl_kl(
            &mut engine,
            &wt_path,
            opts.verify_top_k,
            n_ppl_toks,
        )?);
    }
    if run_all || opts.filter == "pp-tg" {
        llama_rows = run_pillar3_llama_bench_matrix(
            &mut engine,
            &wt_path,
            opts.verify_top_k,
            opts.full_mode,
        )?;
    }
    if run_all || opts.filter == "humaneval" {
        coding_rows = run_pillar4_humaneval_and_mbpp(
            &mut engine,
            &he_path,
            &mbpp_path,
            opts.verify_top_k,
            opts.full_mode,
        )?;
    }
    if run_all || opts.filter == "mtbench" {
        domain_rows = run_pillar5_mtbench_gsm8k_vi(
            &mut engine,
            &mt_path,
            &gsm_path,
            &vi_path,
            opts.verify_top_k,
            opts.full_mode,
        )?;
    }
    if run_all || opts.filter == "niah" {
        niah_rows = run_pillar6_long_context_niah(
            &mut engine,
            &niah_path,
            opts.verify_top_k,
            opts.full_mode,
        )?;
    }

    let mem_end = engine.metal.memory_snapshot();
    let total_elapsed = t_suite.elapsed().as_secs_f64();
    println!("\n================================================================================");
    println!("  [Memory Final]    {}", format_mem_snap(&mem_end));
    println!(
        "  [Suite Complete]  Finished in {:.2}s (`F_NOCACHE` OS Page-Cache Drift = {:+.2} GiB)",
        total_elapsed,
        (mem_end.phys_footprint_bytes as f64 - mem_start.phys_footprint_bytes as f64)
            / (1024.0 * 1024.0 * 1024.0)
    );
    println!("================================================================================");

    // Export Markdown & JSON reports
    let model_label = shard1_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("Qwen4-35B-A3B.gguf");
    write_reports(
        &opts,
        model_label,
        engine.output_weight.ggml_type,
        &engine.metal.device_name,
        &mem_start,
        &mem_end,
        total_elapsed,
        &kernel_rows,
        ppl_res.as_ref(),
        &llama_rows,
        &coding_rows,
        &domain_rows,
        &niah_rows,
    )?;

    Ok(())
}

fn write_reports(
    opts: &BenchSuiteOptions,
    model_label: &str,
    lm_head_quant: GgmlType,
    gpu_name: &str,
    mem_start: &MacOsMemorySnapshot,
    mem_end: &MacOsMemorySnapshot,
    elapsed_s: f64,
    kernels: &[KernelRooflineRow],
    ppl: Option<&PplMetrics>,
    llama_rows: &[LlamaBenchRow],
    coding_rows: &[CodingEvalRow],
    domain_rows: &[DomainBenchRow],
    niah_rows: &[NiahBenchRow],
) -> io::Result<()> {
    let epoch = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let gib = 1024.0 * 1024.0 * 1024.0;

    let mut md = String::with_capacity(16_384);
    md.push_str(
        "# Báo cáo Kiểm thử Hiệu năng & Chất lượng `Qwen4-35B-A3B` (`qwen4-neon` Metal GPU)\n\n",
    );
    md.push_str(&format!(
        "- **Model**: `{}` (`LM Head {:?}`) | **Prefill**: `{}`\n",
        model_label,
        lm_head_quant,
        opts.prefill_mode.label()
    ));
    md.push_str(&format!(
        "- **Thiết bị GPU**: `{}` | **Verify Top-K**: `{}` | **GDSF Hot Slots**: `{}` | **Hot KV Cap**: `{}` tokens\n",
        gpu_name, opts.verify_top_k, opts.ram_slots, opts.kv_ram_cap
    ));
    md.push_str(&format!(
        "- **Bộ nhớ Vật lý (`Mach phys_footprint`)**: Bắt đầu `{:.2} GiB` -> Kết thúc `{:.2} GiB` (RSS `{:.2} GiB`, Metal Alloc `{:.2} GiB`, Swap `{:.2} GiB`)\n",
        mem_start.phys_footprint_bytes as f64 / gib,
        mem_end.phys_footprint_bytes as f64 / gib,
        mem_end.resident_rss_bytes as f64 / gib,
        mem_end.metal_allocated_bytes as f64 / gib,
        mem_end.swap_used_bytes as f64 / gib,
    ));
    md.push_str(&format!(
        "- **Tổng thời gian chạy Suite**: `{:.2}s` (Timestamp `{}`)\n\n",
        elapsed_s, epoch
    ));

    if !kernels.is_empty() {
        md.push_str("## 1. Micro-Kernel Hardware Roofline (`MTLCommandBuffer` Pure GPU Timer)\n\n");
        md.push_str("| Kernel | Cấu hình | GPU HW (ms) | Wall (ms) | Băng thông (GB/s) | Tăng tốc vs NEON | Cosine | Max Err |\n");
        md.push_str("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |\n");
        for r in kernels {
            md.push_str(&format!(
                "| `{}` | `{}` | {:.3} | {:.3} | {:.1} | {:.1}x | {:.6} | {:.5} |\n",
                r.name,
                r.shape_desc,
                r.metal_hw_ms,
                r.metal_wall_ms,
                r.bw_gbps,
                r.speedup,
                r.cosine,
                r.max_err
            ));
        }
        md.push('\n');
    }

    if let Some(p) = ppl {
        md.push_str(
            "## 2. Độ chuẩn xác Ngôn ngữ trên `WikiText-2` (`Perplexity` & `KL-Divergence`)\n\n",
        );
        md.push_str("| Chỉ số | Giá trị |\n| :--- | ---: |\n");
        md.push_str(&format!(
            "| Số token đánh giá (`248,320` full vocab) | `{}` |\n",
            p.tokens_evaluated
        ));
        md.push_str(&format!(
            "| `PPL` (`Top-8` Exact Reference) | `{:.4}` |\n",
            p.ppl_top8
        ));
        md.push_str(&format!(
            "| `PPL` (`Top-{}` + Wiener-MMSE + RAM Tail) | `{:.4}` (`{:+.2}%`) |\n",
            opts.verify_top_k, p.ppl_top4, p.delta_ppl_pct
        ));
        md.push_str(&format!(
            "| Mean Forward `KL(P_Top8 \\|\\| P_Top{})` | `{:.5} nats` |\n",
            opts.verify_top_k, p.mean_kl_nats
        ));
        md.push_str(&format!(
            "| `Top-1` Next-Token Agreement | `{:.2}%` |\n",
            p.top1_agree_pct
        ));
        md.push_str(&format!(
            "| `Top-5` Containment | `{:.2}%` |\n\n",
            p.top5_contain_pct
        ));
    }

    if !llama_rows.is_empty() {
        md.push_str("## 3. Ma trận Thông lượng Chuẩn `llama-bench` (`pp` & `tg`)\n\n");
        md.push_str("| Bài test | Tokens | Độ trễ (ms) | Tốc độ (tok/s) | Peak/Warm (tok/s) | Cache Hit (%) | NVMe (MiB/tok) | Ghi chú |\n");
        md.push_str("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |\n");
        for r in llama_rows {
            md.push_str(&format!(
                "| `{}` | {} | {:.1} | **{:.2}** | {:.2} | {:.1}% | {:.2} | {} |\n",
                r.test_name,
                r.tokens,
                r.latency_ms,
                r.tok_per_sec,
                r.peak_or_warm_tps,
                r.hit_rate_pct,
                r.nvme_mib_per_tok,
                r.notes
            ));
        }
        md.push('\n');
    }

    if !coding_rows.is_empty() {
        md.push_str(
            "## 4. Kiểm thử Sinh Code Thực tế `OpenAI HumanEval` & `Google MBPP` (`pass@1`)\n\n",
        );
        md.push_str("| Task ID | Unit Test | Tokens | Tốc độ (tok/s) | Peak (tok/s) | Draft Accept (%) | Avg Tok/Pass | Tree-B Rescues |\n");
        md.push_str("| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |\n");
        for r in coding_rows {
            md.push_str(&format!(
                "| `{}` | **{}** | {} | {:.2} | {:.2} | {:.1}% | {:.2} | {} |\n",
                r.task_id,
                if r.passed { "PASS" } else { "FAIL" },
                r.gen_tokens,
                r.tok_per_sec,
                r.peak_tps,
                r.accept_pct,
                r.avg_tok_per_pass,
                r.tree_b_rescues
            ));
        }
        md.push('\n');
    }

    if !domain_rows.is_empty() {
        md.push_str(
            "## 5. Đa miền `LMSYS MT-Bench` + Toán `GSM8K` + `VI-Systems` (MoE Cache Stress)\n\n",
        );
        md.push_str("| Bài test | Miền | Tokens | Tốc độ (tok/s) | Cache Hit (%) | NVMe (MiB/tok) | Bypass | Markov | Ghi chú |\n");
        md.push_str("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |\n");
        for r in domain_rows {
            md.push_str(&format!(
                "| `{}` | `{}` | {} | {:.2} | {:.1}% | {:.2} | {} | {} | {} |\n",
                r.label,
                r.domain,
                r.gen_tokens,
                r.tok_per_sec,
                r.cache_hit_pct,
                r.nvme_mib_per_tok,
                r.bypasses,
                r.markov_preloads,
                r.quality_note
            ));
        }
        md.push('\n');
    }

    if !niah_rows.is_empty() {
        md.push_str("## 6. Ngữ cảnh Dài `> 2,048` Tokens (`GPU Block-4 Lightning Indexer` Sparse QSA NIAH)\n\n");
        md.push_str("| Case ID | Prompt Tokens | Vị trí Kim | Passkey | Kết quả | Prefill (tok/s) | Decode (tok/s) | Mach RAM (GiB) |\n");
        md.push_str("| :--- | ---: | :--- | :--- | :---: | ---: | ---: | ---: |\n");
        for r in niah_rows {
            md.push_str(&format!(
                "| `{}` | {} | {} | `{}` | **{}** | {:.2} | {:.2} | {:.2} |\n",
                r.case_id,
                r.prompt_tokens,
                r.needle_depth,
                r.expected_passkey,
                if r.retrieved_ok { "PASS" } else { "MISS" },
                r.prefill_tps,
                r.decode_tps,
                r.phys_ram_gib
            ));
        }
        md.push('\n');
    }

    let (md_path, json_path) = if opts.filter == "all" {
        (
            std::path::PathBuf::from("benchmarks/LATEST_BENCHMARK_REPORT.md"),
            std::path::PathBuf::from("benchmarks/latest_metrics.json"),
        )
    } else {
        let safe_filter: String = opts
            .filter
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        (
            std::path::PathBuf::from(format!(
                "benchmarks/LATEST_BENCHMARK_REPORT_{safe_filter}.md"
            )),
            std::path::PathBuf::from(format!("benchmarks/latest_metrics_{safe_filter}.json")),
        )
    };
    fs::write(&md_path, &md)?;

    // Also write compact JSON summary
    let pass_coding = coding_rows.iter().filter(|r| r.passed).count();
    let pass_niah = niah_rows.iter().filter(|r| r.retrieved_ok).count();
    let json_summary = format!(
        "{{\n  \"timestamp\": {},\n  \"model\": \"{}\",\n  \"lm_head_quant\": \"{:?}\",\n  \"gpu\": \"{}\",\n  \"verify_top_k\": {},\n  \"ram_slots\": {},\n  \"kv_ram_cap\": {},\n  \"phys_footprint_start_gib\": {:.3},\n  \"phys_footprint_end_gib\": {:.3},\n  \"swap_used_end_gib\": {:.3},\n  \"elapsed_sec\": {:.2},\n  \"ppl_top8\": {:.4},\n  \"ppl_prod\": {:.4},\n  \"mean_kl_nats\": {:.6},\n  \"top1_agree_pct\": {:.2},\n  \"coding_passed\": {},\n  \"coding_total\": {},\n  \"niah_passed\": {},\n  \"niah_total\": {}\n}}\n",
        epoch,
        model_label,
        lm_head_quant,
        gpu_name,
        opts.verify_top_k,
        opts.ram_slots,
        opts.kv_ram_cap,
        mem_start.phys_footprint_bytes as f64 / gib,
        mem_end.phys_footprint_bytes as f64 / gib,
        mem_end.swap_used_bytes as f64 / gib,
        elapsed_s,
        ppl.map(|p| p.ppl_top8).unwrap_or(0.0),
        ppl.map(|p| p.ppl_top4).unwrap_or(0.0),
        ppl.map(|p| p.mean_kl_nats).unwrap_or(0.0),
        ppl.map(|p| p.top1_agree_pct).unwrap_or(0.0),
        pass_coding,
        coding_rows.len(),
        pass_niah,
        niah_rows.len(),
    );
    let mut jf = fs::File::create(&json_path)?;
    jf.write_all(json_summary.as_bytes())?;

    println!(
        "  [Report Saved]    `{}` & `{}`",
        md_path.display(),
        json_path.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_row(name: &str, cosine: f64, max_err: f32) -> KernelRooflineRow {
        KernelRooflineRow {
            name: name.to_string(),
            shape_desc: "test".to_string(),
            neon_ms: 1.0,
            metal_wall_ms: 0.2,
            metal_hw_ms: 0.1,
            bw_gbps: 100.0,
            speedup: 5.0,
            cosine,
            max_err,
        }
    }

    #[test]
    fn cosine_and_max_err_propagates_nan_and_inf() {
        let (cos_ok, err_ok) = cosine_and_max_err(&[1.0, -2.0, 3.0], &[1.0, -2.0, 3.0]);
        assert!((cos_ok - 1.0).abs() < 1e-6);
        assert_eq!(err_ok, 0.0);

        let (cos_nan, err_nan) = cosine_and_max_err(&[1.0, f32::NAN, 3.0], &[1.0, 2.0, 3.0]);
        assert!(cos_nan.is_nan(), "expected NaN cosine, got {cos_nan}");
        assert!(err_nan.is_nan(), "expected NaN max_err, got {err_nan}");

        let (cos_inf, err_inf) = cosine_and_max_err(&[1.0, f32::INFINITY], &[1.0, 2.0]);
        assert!(
            !cos_inf.is_finite(),
            "expected non-finite cosine, got {cos_inf}"
        );
        assert!(
            err_inf.is_infinite(),
            "expected infinite max_err, got {err_inf}"
        );
    }

    #[test]
    fn validate_kernel_roofline_parity_rejects_broken_kernels() {
        let ok_rows = vec![sample_row("QGEMM Shortlist-49K", 0.999992, 0.0025)];
        assert!(validate_kernel_roofline_parity(&ok_rows).is_ok());

        let nan_rows = vec![sample_row("QGEMM Shortlist-49K", f64::NAN, f32::INFINITY)];
        let err = validate_kernel_roofline_parity(&nan_rows).unwrap_err();
        assert!(err.to_string().contains("QGEMM Shortlist-49K"));

        let low_cos_rows = vec![sample_row("Bad Kernel", 0.85, 0.1)];
        assert!(validate_kernel_roofline_parity(&low_cos_rows).is_err());
    }
}
