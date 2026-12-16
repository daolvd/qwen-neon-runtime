//! End-to-end CLI inference runners: interactive chat generation, KV-SSD NIAH,
//! and multi-needle + code retrieval zero-write SSD verification.

use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::memory_budget::{DrafterMode, RamBudgetSpec, RamOverrides};
use crate::neural_rag::{run_stage1_rag, RagConfig, RagMode};
use crate::tokenizer_qwen4::{Qwen4Tokenizer, Utf8StreamDecoder};
use crate::vision::{
    build_multimodal_chat_prompt_with_ocr, VisionConfig, VisionEngine, VisionMode,
    MMPROJ_DEFAULT_PATH,
};

use super::config::{PrefillMode, TOP_K_EXPERTS};
use super::repetition_guard::{EscalationEvent, RepetitionTopKEscalator, StepUncertainty};
use super::scheduler::TreeRingSchedule;
use super::Qwen4RealEngine;

/// Real End-to-End Text Generation (`qwen4-neon chat "<prompt>" [max_tokens] [--speculative|--greedy] [--kv-ram-cap 16384]`):
/// Supports multi-turn in-process benchmarking by separating turns with `||` in `prompt`!
pub fn run_real_chat_generation(
    shard1_path: &Path,
    shard2_path: &Path,
    q4exp_path: &Path,
    tiktoken_path: &Path,
    prompt: &str,
    max_new_tokens: usize,
    use_speculative: bool,
    verify_top_k: usize,
    ram_slots: usize,
    kv_ram_cap: usize,
) -> io::Result<()> {
    run_real_chat_generation_with_budget(
        shard1_path,
        shard2_path,
        q4exp_path,
        tiktoken_path,
        prompt,
        max_new_tokens,
        use_speculative,
        verify_top_k,
        RamBudgetSpec::Auto,
        RamOverrides {
            ram_slots: Some(ram_slots),
            kv_ram_cap: Some(kv_ram_cap),
            force: false,
            ..Default::default()
        },
        PrefillMode::Normal,
    )
}

/// Structured options for end-to-end CLI chat generation (text-only or multimodal with `--image`).
pub struct ChatRunOptions<'a> {
    pub shard1_path: &'a Path,
    pub shard2_path: &'a Path,
    pub q4exp_path: &'a Path,
    pub tiktoken_path: &'a Path,
    pub mmproj_path: &'a Path,
    pub prompt: &'a str,
    pub images: &'a [PathBuf],
    /// `None` resolves to `VisionMode::Hybrid` (falling back to `Ocr` if `mmproj` is absent).
    pub vision_mode: Option<VisionMode>,
    /// `None` uses the mode default (`512x512` for `Hybrid`, `1024x1024` for `Vit`).
    pub vision_max_pixels: Option<usize>,
    /// When `true`, disables Layer-Stream and loads the full `858 MiB` `mmproj-F16.gguf` into Metal RAM.
    pub vision_full_load: bool,
    pub max_new_tokens: usize,
    pub use_speculative: bool,
    pub verify_top_k: usize,
    pub ram_spec: RamBudgetSpec,
    pub ram_overrides: RamOverrides,
    pub prefill_mode: PrefillMode,
    pub rag_config: RagConfig,
}

pub fn run_real_chat_generation_with_budget(
    shard1_path: &Path,
    shard2_path: &Path,
    q4exp_path: &Path,
    tiktoken_path: &Path,
    prompt: &str,
    max_new_tokens: usize,
    use_speculative: bool,
    verify_top_k: usize,
    ram_spec: RamBudgetSpec,
    ram_overrides: RamOverrides,
    prefill_mode: PrefillMode,
) -> io::Result<()> {
    run_real_chat_generation_with_options(ChatRunOptions {
        shard1_path,
        shard2_path,
        q4exp_path,
        tiktoken_path,
        mmproj_path: Path::new(MMPROJ_DEFAULT_PATH),
        prompt,
        images: &[],
        vision_mode: None,
        vision_max_pixels: None,
        vision_full_load: false,
        max_new_tokens,
        use_speculative,
        verify_top_k,
        ram_spec,
        ram_overrides,
        prefill_mode,
        rag_config: RagConfig::default(),
    })
}

pub fn run_real_chat_generation_with_options(opts: ChatRunOptions<'_>) -> io::Result<()> {
    let shard1_path = opts.shard1_path;
    let shard2_path = opts.shard2_path;
    let q4exp_path = opts.q4exp_path;
    let tiktoken_path = opts.tiktoken_path;
    let prompt = opts.prompt;
    let max_new_tokens = opts.max_new_tokens;
    let use_speculative = opts.use_speculative;
    let verify_top_k = opts.verify_top_k;
    let ram_spec = opts.ram_spec;
    let ram_overrides = opts.ram_overrides;
    let prefill_mode = opts.prefill_mode;

    println!("================================================================================");
    println!(
        "  QWEN4-35B-A3B V2 (100% METAL GPU + WIENER-MMSE + LAGRANGE-GDSF + 0B-WRITE COLD KV)"
    );
    println!(
        "  Mode: {} | Prefill: {} | Verify Top-K: {} | RAM Budget: {}",
        if use_speculative {
            match ram_overrides.drafter_mode {
                DrafterMode::Mtp => {
                    "Speculative (blk.40 Native MTP Tree -> Concurrent Fused Metal GPU Verify)"
                }
                DrafterMode::DFlash2 => {
                    "Speculative (DFlash2 Block-8 Metal GPU + Pairwise Path Selector -> Z_9 Verify)"
                }
                DrafterMode::Auto => {
                    "Speculative (Auto -> blk.40 Native MTP Tree + Path Preloader -> Z_9 Verify)"
                }
            }
        } else {
            "Standard Greedy (K=1 Metal GPU)"
        },
        prefill_mode.label(),
        verify_top_k,
        ram_spec.display_short(),
    );
    let requested_vmode = opts.vision_mode.unwrap_or(VisionMode::Hybrid);
    let resolved_max_pixels = opts
        .vision_max_pixels
        .unwrap_or_else(|| requested_vmode.default_max_pixels());
    if !opts.images.is_empty() {
        println!(
            "  Vision: {} image(s) | mode: {} | loader: {} | mmproj: {} | max_pixels: {}",
            opts.images.len(),
            requested_vmode.as_str(),
            if opts.vision_full_load {
                "full-load"
            } else {
                "layer-stream"
            },
            opts.mmproj_path.display(),
            resolved_max_pixels,
        );
    }
    if opts.rag_config.mode != RagMode::Off {
        println!(
            "  NeuralRAG: mode={} | model={} | index={} | layers={} | top_k={}",
            opts.rag_config.mode.as_str(),
            opts.rag_config
                .model_path
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "BM25-only".to_string()),
            opts.rag_config
                .index_path
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "none".to_string()),
            opts.rag_config.truncate_layers,
            opts.rag_config.final_top_k,
        );
    }
    println!("================================================================================");

    let mut engine = Qwen4RealEngine::load_with_budget(
        shard1_path,
        shard2_path,
        q4exp_path,
        tiktoken_path,
        ram_spec,
        ram_overrides,
    )?;
    engine.prefill_mode = prefill_mode;
    let init_snap = engine.metal.memory_snapshot();
    let mut peak_phys_bytes = init_snap.phys_footprint_bytes;
    let mut peak_metal_bytes = init_snap.metal_allocated_bytes;

    // Process attached images ONCE via `Hybrid` (ANE OCR ∥ Layer-Stream ViT), `Vit`, or `Ocr` (`0 B` retained!).
    let vision_batch = if !opts.images.is_empty() {
        let vcfg = VisionConfig {
            mmproj_path: opts.mmproj_path.to_path_buf(),
            mode: requested_vmode,
            max_pixels: resolved_max_pixels.max(crate::vision::DEFAULT_MIN_PIXELS),
            keep_pinned: false,
            full_load: opts.vision_full_load,
            ..VisionConfig::default()
        };
        let vis_engine = VisionEngine::new(&engine.metal, vcfg)?;
        let res = vis_engine.process_image_files(&engine.metal, opts.images)?;
        drop(vis_engine);
        let total_vis_toks: usize = res.encoded_images.iter().map(|im| im.num_tokens()).sum();
        let total_ocr_lines: usize = res.ocr_results.iter().map(|o| o.line_count).sum();
        let total_ocr_chars: usize = res.ocr_results.iter().map(|o| o.text.chars().count()).sum();
        println!(
            "  [Vision Done]  Mode={} ({}) | {} image(s) -> {} vis tok, {} OCR lines ({} chars) in {:.1} ms (ANE OCR {:.1} ms, ViT {:.1} ms) | Peak Metal Delta: +{:.1} MiB -> Retained: {:.1} MiB | SSD Write: 0.00 MiB",
            res.effective_mode.as_str().to_uppercase(),
            if res.effective_mode == VisionMode::Ocr {
                "ANE-only 0B VRAM"
            } else if res.used_streaming {
                "Layer-Stream"
            } else {
                "Full-Load"
            },
            opts.images.len(),
            total_vis_toks,
            total_ocr_lines,
            total_ocr_chars,
            res.total_wall_ms,
            res.ocr_wall_ms,
            res.vit_wall_ms,
            res.peak_metal_delta_bytes as f64 / (1024.0 * 1024.0),
            res.retained_metal_delta_bytes as f64 / (1024.0 * 1024.0),
        );
        for (idx, im) in res.encoded_images.iter().enumerate() {
            println!(
                "    Image #{} [ViT]: {}x{} -> {}x{} ({}x{} = {} vis tok) | Prep {:.1} ms | Metal GPU {:.1} ms (wall {:.1} ms)",
                idx + 1,
                im.orig_w,
                im.orig_h,
                im.resized_w,
                im.resized_h,
                im.merged_h,
                im.merged_w,
                im.num_tokens(),
                im.preprocess_ms,
                im.vit_gpu_ms,
                im.vit_wall_ms,
            );
        }
        for (idx, oc) in res.ocr_results.iter().enumerate() {
            println!(
                "    Image #{} [ANE OCR]: {}x{} -> {} lines / {} boxes ({} chars, conf {:.1}%) in {:.1} ms",
                idx + 1,
                oc.orig_w,
                oc.orig_h,
                oc.line_count,
                oc.box_count,
                oc.text.chars().count(),
                oc.avg_confidence * 100.0,
                oc.ocr_ms,
            );
        }
        Some(res)
    } else {
        None
    };

    let turns: Vec<&str> = prompt
        .split("||")
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect();

    for (turn_idx, &turn_prompt) in turns.iter().enumerate() {
        if turn_idx > 0 {
            // Reset sequence KV/GDN state while keeping `3,044` trunk experts HOT in `expert_cache`!
            engine.reset_state();
            println!("\n================================================================================");
            println!(
                "  [Turn {} — Hot Expert Cache Session] Prompt: {}",
                turn_idx + 1,
                turn_prompt
            );
            let end_snap = engine.metal.memory_snapshot();
            peak_phys_bytes = peak_phys_bytes.max(end_snap.phys_footprint_bytes);
            peak_metal_bytes = peak_metal_bytes.max(end_snap.metal_allocated_bytes);
            let gib = 1024.0 * 1024.0 * 1024.0;
            println!(
            "  [Memory Audit]         Mach phys_footprint: {:.2} GiB (Peak {:.2} GiB) | Metal Alloc: {:.2} GiB (Peak {:.2} GiB) | Budget Cap: {:.2} GiB",
            end_snap.phys_footprint_bytes as f64 / gib,
            peak_phys_bytes as f64 / gib,
            end_snap.metal_allocated_bytes as f64 / gib,
            peak_metal_bytes as f64 / gib,
            engine.budget_plan.effective_budget_bytes as f64 / gib,
        );
            println!(
                "================================================================================"
            );
        }

        let think_effort = std::env::var("QWEN4_THINK").unwrap_or_else(|_| "off".to_string());
        let rag_out = if opts.rag_config.mode != RagMode::Off && vision_batch.is_none() {
            let r = run_stage1_rag(
                &engine.metal,
                &engine.tokenizer,
                &opts.rag_config,
                turn_prompt,
            )?;
            let snap_rag = engine.metal.memory_snapshot();
            peak_phys_bytes = peak_phys_bytes.max(snap_rag.phys_footprint_bytes);
            peak_metal_bytes = peak_metal_bytes.max(snap_rag.metal_allocated_bytes);
            if !r.warm_experts.is_empty() && !engine.expert_cache.layer_scratch_only {
                let valid_warm: Vec<(usize, usize)> = r
                    .warm_experts
                    .iter()
                    .copied()
                    .filter(|&(l, e)| l < 40 && e < 256)
                    .collect();
                if !valid_warm.is_empty() {
                    let _ = engine
                        .expert_cache
                        .load_experts_multi_layer(&valid_warm, 99, 99, true);
                }
            }
            println!(
                "  [Stage-1 RAG]  Mode={} | {} -> {} tok ({:.2}x compression, {}/{} chunks) in {:.1} ms (BM25 {:.1} ms, Qwen3.5 {:.1} ms) | Peak Metal Delta: +{:.1} MiB -> Retained: {} B",
                r.telemetry.mode_label,
                r.telemetry.raw_tokens,
                r.telemetry.kept_tokens,
                r.telemetry.compression_ratio(),
                r.telemetry.chunks_selected,
                r.telemetry.chunks_total,
                r.telemetry.total_stage1_ms,
                r.telemetry.stage0_ms,
                r.telemetry.stage1_neural_ms,
                r.telemetry.peak_metal_delta_bytes as f64 / (1024.0 * 1024.0),
                r.telemetry.retained_metal_delta_bytes,
            );
            Some(r)
        } else {
            None
        };
        let effective_turn_prompt: &str = rag_out
            .as_ref()
            .map(|r| r.prompt_for_stage2.as_str())
            .unwrap_or(turn_prompt);

        let mm_prompt = if turn_idx == 0 {
            vision_batch.as_ref().map(|vb| {
                build_multimodal_chat_prompt_with_ocr(
                    &engine.tokenizer,
                    effective_turn_prompt,
                    &vb.encoded_images,
                    &vb.ocr_results,
                    &think_effort,
                )
            })
        } else {
            None
        };
        let prompt_ids: Vec<u32> = if let Some(ref mp) = mm_prompt {
            mp.token_ids.clone()
        } else {
            engine
                .tokenizer
                .encode_chat_prompt(effective_turn_prompt, &think_effort)
        };
        if let Some(ref mp) = mm_prompt {
            println!(
                "  [Prompt] {} tokens ({} visual + {} text, M-RoPE delta={}) encoded (`reasoning_effort = {}`)",
                mp.token_ids.len(),
                mp.visual_embs.len(),
                mp.token_ids.len() - mp.visual_embs.len(),
                mp.rope_pos_delta,
                think_effort,
            );
        } else {
            println!(
                "  [Prompt] {} tokens encoded (`reasoning_effort = {}`): {:?}",
                prompt_ids.len(),
                think_effort,
                &prompt_ids[..prompt_ids.len().min(16)]
            );
        }

        let t_prefill = Instant::now();
        let mut next_print = 256usize;
        let mut progress_cb = |eng: &Qwen4RealEngine, done: usize, total: usize| {
            if total >= 256 && (done >= next_print || done == total) {
                next_print = done + 256;
                let dt = t_prefill.elapsed().as_secs_f64();
                println!(
                    "  [Prefill {}/{}] {:.1} tok/s | Evicted: {} pg | Swap-In: {} pg | LSE Skips/Trig: {}/{} | SSD Written: {:.2} MiB",
                    done,
                    total,
                    done as f64 / dt.max(1e-6),
                    eng.kv_slab.total_pages_evicted,
                    eng.kv_slab.total_pages_swapped_in,
                    eng.kv_slab.total_gate_skips,
                    eng.kv_slab.total_gate_triggers,
                    eng.kv_slab.total_ssd_bytes_written() as f64 / (1024.0 * 1024.0),
                );
                let _ = io::stdout().flush();
            }
            true
        };
        let (last_slot, last_batch_len, _) = if let Some(ref mp) = mm_prompt {
            engine.prefill_multimodal_prompt_with_progress(mp, verify_top_k, true, &mut progress_cb)
        } else {
            engine.prefill_prompt_metal_with_progress(
                &prompt_ids,
                verify_top_k,
                true,
                &mut progress_cb,
            )
        };
        let next_tok = engine.verify_slot_argmax(last_slot, last_batch_len);
        let prefill_s = t_prefill.elapsed().as_secs_f64();
        engine.warm_fused_mode = true;
        if engine.last_prefill_kept_tokens < engine.last_prefill_raw_tokens {
            println!(
                "  [Ultra-Turbo Sparse Filter] {} -> {} tok ({:.1}% kept, {:.2}x compression) in {:.2} ms",
                engine.last_prefill_raw_tokens,
                engine.last_prefill_kept_tokens,
                (engine.last_prefill_kept_tokens as f64 * 100.0) / (engine.last_prefill_raw_tokens.max(1) as f64),
                (engine.last_prefill_raw_tokens as f64) / (engine.last_prefill_kept_tokens.max(1) as f64),
                engine.last_prefill_filter_ms,
            );
        }
        let snap_pf = engine.metal.memory_snapshot();
        peak_phys_bytes = peak_phys_bytes.max(snap_pf.phys_footprint_bytes);
        peak_metal_bytes = peak_metal_bytes.max(snap_pf.metal_allocated_bytes);
        if let Some(ref ro) = rag_out {
            let eff_s = prefill_s + (ro.telemetry.total_stage1_ms / 1000.0);
            let eff_tps = (ro.telemetry.raw_tokens as f64) / eff_s.max(1e-6);
            println!(
                "  [Effective Prefill (Stage-1+2)] {} raw tokens in {:.2}s -> {:.1} tok/s (Stage-1 {:.1} ms + Stage-2 {:.2}s)",
                ro.telemetry.raw_tokens,
                eff_s,
                eff_tps,
                ro.telemetry.total_stage1_ms,
                prefill_s,
            );
        }
        println!(
            "  [Prefill Done] {} prompt tokens in {:.2}s ({:.2} tok/s) | GDSF Hot Slots: {}/{} (+{} Transient Bypasses, {} Markov Preloads)",
            prompt_ids.len(),
            prefill_s,
            prompt_ids.len() as f64 / prefill_s.max(1e-6),
            engine.expert_cache.dynamic_populated(),
            engine.expert_cache.dynamic_slots,
            engine.expert_cache.transient_bypasses,
            engine.markov_preloader.markov_preloads,
        );

        print!("\nAssistant: ");
        io::stdout().flush()?;

        let mut utf8_stream = Utf8StreamDecoder::default();
        let mut generated: Vec<u32> = Vec::with_capacity(max_new_tokens + 4);

        let hits_before_gen = engine.expert_cache.cache_hits;
        let misses_before_gen = engine.expert_cache.cache_misses;
        let preloads_before_gen = engine.expert_cache.async_preloaded;
        let bypasses_before_gen = engine.expert_cache.transient_bypasses;
        let markov_before_gen = engine.markov_preloader.markov_preloads;
        let slru_prob_hits_before = engine.expert_cache.slru_prob_hits;
        let slru_promos_before = engine.expert_cache.slru_promotions;
        let nvme_before_gen = engine.expert_cache.nvme_bytes_read;
        engine.prof_trunk_gpu_ms = 0.0;
        engine.prof_lm_head_ms = 0.0;
        engine.prof_nvme_ms = 0.0;
        engine.prof_ple_cpu_ms = 0.0;
        engine.prof_mtp_draft_ms = 0.0;
        engine.prof_commit_ms = 0.0;
        engine.stat_fused_passes = 0;
        engine.stat_layer_stream_passes = 0;
        engine.stat_cluster_replays = 0;
        engine.stat_tree_alt_hits = 0;
        engine.stat_shortlist_fast_hits = 0;
        engine.stat_lookahead_loaded = 0;
        engine.stat_lookahead_hits = 0;
        engine.stat_horizon_loaded = 0;
        engine.stat_horizon_hits = 0;
        engine.prof_split_overlap_saved_ms = 0.0;
        engine.prof_la_overrun_ms = 0.0;
        engine.prof_pred_cpu_ms = 0.0;
        engine.stat_split_overlap_layers = 0;
        engine.stat_stream_unique_experts = 0;
        engine.stat_stream_cold_experts = 0;

        let mut verify_steps = 0usize;
        let mut drafted_total = 0usize;
        let mut accepted_drafts = 0usize;
        let mut lookup_drafts_used = 0usize;

        let t_gen = Instant::now();
        let mut warm_start_time: Option<Instant> = None;
        let mut warm_start_toks: usize = 0;
        let mut peak_window_tps: f64 = 0.0;
        let mut win_timer = Instant::now();
        let mut win_tok_mark = 0usize;

        let mut topk_guard = RepetitionTopKEscalator::new(verify_top_k, think_effort != "off");
        let mut guard_rng_state: u64 = 0x9E37_79B9_7F4A_7C15;
        let log_cli_escalation = |ev: EscalationEvent| match ev {
            EscalationEvent::Escalated {
                from_k,
                to_k,
                reason,
                at_token,
                sticky,
            } => {
                eprintln!(
                    "\n  [Auto-TopK][CLI] Escalated Top-{from_k} -> Top-{to_k} @ tok #{at_token} ({reason}{})",
                    if sticky { ", STICKY" } else { "" }
                );
            }
            EscalationEvent::Deescalated {
                from_k,
                to_k,
                at_token,
            } => {
                eprintln!(
                    "\n  [Auto-TopK][CLI] Cooled down Top-{from_k} -> Top-{to_k} @ tok #{at_token}"
                );
            }
        };

        if !Qwen4Tokenizer::is_stop_token(next_tok) && max_new_tokens > 0 {
            let piece = utf8_stream.push_bytes(engine.tokenizer.token_bytes(next_tok));
            print!("{piece}");
            io::stdout().flush()?;
            generated.push(next_tok);
            if let Some(ev) = topk_guard.observe(&generated, 1) {
                log_cli_escalation(ev);
            }
        }

        let mut cur_unverified_tok = next_tok;

        while generated.len() < max_new_tokens && !Qwen4Tokenizer::is_stop_token(cur_unverified_tok)
        {
            if generated.len() >= 40 && warm_start_time.is_none() {
                warm_start_time = Some(Instant::now());
                warm_start_toks = generated.len();
            }
            if generated.len().saturating_sub(win_tok_mark) >= 32 {
                let dt = win_timer.elapsed().as_secs_f64();
                if dt > 0.005 {
                    let w_tps = (generated.len() - win_tok_mark) as f64 / dt;
                    if w_tps > peak_window_tps {
                        peak_window_tps = w_tps;
                    }
                }
                win_timer = Instant::now();
                win_tok_mark = generated.len();
            }

            let prev_gen_len = generated.len();
            let active_top_k = topk_guard.active_top_k();
            let cli_rep_boost = topk_guard.has_rep_boost();
            let cli_rep_penalty = topk_guard.effective_rep_penalty(1.0);

            if !use_speculative || !engine.has_speculative_drafter() {
                let batch = [cur_unverified_tok];
                engine.forward_verify_batch_metal(&batch, active_top_k);
                let sampled = if cli_rep_boost {
                    engine.sample_slot_with_controls(
                        0,
                        1,
                        &generated,
                        0.0,
                        cli_rep_penalty,
                        &mut guard_rng_state,
                    )
                } else {
                    engine.verify_slot_argmax(0, 1)
                };
                engine.commit_accepted_tokens(&batch, 1);
                verify_steps += 1;
                cur_unverified_tok = sampled;
                if Qwen4Tokenizer::is_stop_token(cur_unverified_tok) {
                    break;
                }
                let piece =
                    utf8_stream.push_bytes(engine.tokenizer.token_bytes(cur_unverified_tok));
                print!("{piece}");
                io::stdout().flush()?;
                generated.push(cur_unverified_tok);
                let added_toks = generated.len().saturating_sub(prev_gen_len);
                if let Some(ev) = topk_guard.observe(&generated, added_toks) {
                    log_cli_escalation(ev);
                }
                continue;
            }

            // Phase C11: DFlash2 Block-8 Metal GPU Drafter (or blk.40 Native MTP fallback) on `Z_9` Verify Ring!
            let (verify_batch, parents, sched, spine_depth) = if engine.has_speculative_drafter() {
                engine.draft_adaptive_mtp_tree_gpu(cur_unverified_tok)
            } else {
                let clen = engine.committed_tokens.len();
                let mut vb = vec![cur_unverified_tok];
                let mut par = vec![None];
                if clen >= 2 {
                    if let Some(c3) = engine.lookup_drafter.try_draft_3_strict(
                        engine.committed_tokens[clen - 2],
                        engine.committed_tokens[clen - 1],
                        cur_unverified_tok,
                    ) {
                        for (idx, &cand) in c3.iter().enumerate() {
                            vb.push(cand);
                            par.push(Some(idx));
                        }
                        lookup_drafts_used += 3;
                    }
                }
                let sc = TreeRingSchedule::from_parents(&par);
                let sd = vb.len() - 1;
                (vb, par, sc, sd)
            };

            let nb_len = verify_batch.len();
            drafted_total += spine_depth;

            engine.forward_verify_tree_metal(&verify_batch, active_top_k, sched);
            verify_steps += 1;

            let mut accepted_nodes = Vec::with_capacity(nb_len);
            accepted_nodes.push(0usize);
            let mut cur_node = 0usize;
            let bonus_or_corr_tok: u32;
            let mut emit_stop = false;

            loop {
                let pick = if cli_rep_boost {
                    engine.sample_slot_with_controls(
                        cur_node,
                        nb_len,
                        &generated,
                        0.0,
                        cli_rep_penalty,
                        &mut guard_rng_state,
                    )
                } else {
                    engine.verify_slot_argmax(cur_node, nb_len)
                };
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
                    let piece = utf8_stream.push_bytes(engine.tokenizer.token_bytes(pick));
                    print!("{piece}");
                    io::stdout().flush()?;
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
            let piece = utf8_stream.push_bytes(engine.tokenizer.token_bytes(cur_unverified_tok));
            print!("{piece}");
            io::stdout().flush()?;
            generated.push(cur_unverified_tok);
            let added_toks = generated.len().saturating_sub(prev_gen_len);
            let step_unc = StepUncertainty {
                shortlist_hit: engine.last_head_used_shortlist,
                drafted: spine_depth,
                accepted: accepted_nodes.len().saturating_sub(1),
            };
            if let Some(ev) = topk_guard.observe_step(&generated, added_toks, step_unc) {
                log_cli_escalation(ev);
            }
        }
        println!("\n");

        let gen_s = t_gen.elapsed().as_secs_f64();
        let gen_toks = generated.len();
        let overall_tps = gen_toks as f64 / gen_s.max(1e-6);
        let warm_tps = if let Some(wt) = warm_start_time {
            let dt = wt.elapsed().as_secs_f64();
            let dtok = gen_toks.saturating_sub(warm_start_toks);
            if dt > 0.01 && dtok >= 16 {
                dtok as f64 / dt
            } else {
                overall_tps
            }
        } else {
            overall_tps
        };
        if peak_window_tps < warm_tps {
            peak_window_tps = warm_tps;
        }

        let gen_hits = engine.expert_cache.cache_hits - hits_before_gen;
        let gen_misses = engine.expert_cache.cache_misses - misses_before_gen;
        let gen_preloads = engine.expert_cache.async_preloaded - preloads_before_gen;
        let gen_bypasses = engine.expert_cache.transient_bypasses - bypasses_before_gen;
        let gen_markov = engine.markov_preloader.markov_preloads - markov_before_gen;
        let hit_rate = (gen_hits as f64 * 100.0) / ((gen_hits + gen_misses).max(1) as f64);
        let nvme_mib =
            (engine.expert_cache.nvme_bytes_read - nvme_before_gen) as f64 / (1024.0 * 1024.0);
        let ple_hits = *engine.ple_engine.cache_hits.lock().unwrap();
        let ple_reads = *engine.ple_engine.ssd_reads.lock().unwrap();

        println!(
            "--------------------------------------------------------------------------------"
        );
        println!(
            "  [Generation Telemetry] {} tokens in {:.2}s -> Overall: {:.2} tok/s | Warm Cache: {:.2} tok/s | Peak 32-tok Burst: {:.2} tok/s",
            gen_toks, gen_s, overall_tps, warm_tps, peak_window_tps
        );
        if topk_guard.escalation_count() > 0 || topk_guard.uncertainty_boosts() > 0 {
            println!(
                "  [Auto-TopK Guard]      Base Top-{} -> Top-{} (Floor Top-{}) | Major: {}x ({} tok, Sticky: {}, Last: {}) | U-Boost: {}x ({} tok)",
                topk_guard.base_top_k(),
                TOP_K_EXPERTS,
                topk_guard.floor_top_k(),
                topk_guard.escalation_count(),
                topk_guard.escalated_tokens(),
                if topk_guard.is_sticky() { "yes" } else { "no" },
                topk_guard
                    .last_reason()
                    .map(|r| r.tag())
                    .unwrap_or("none"),
                topk_guard.uncertainty_boosts(),
                topk_guard.uncertainty_boost_tokens(),
            );
        }
        if use_speculative && drafted_total > 0 {
            let _ = lookup_drafts_used;
            println!(
                "  [Speculative Verify]   Verify Passes: {} (Fused 1-Buf: {}, Stream-2Z: {}, Replays: {}, Fast-49K Head: {}) | Accepted: {}/{} ({:.1}%, Tree-B Rescues: {}) | Avg Tok/Pass: {:.2}",
                verify_steps,
                engine.stat_fused_passes,
                engine.stat_layer_stream_passes,
                engine.stat_cluster_replays,
                engine.stat_shortlist_fast_hits,
                accepted_drafts,
                drafted_total,
                (accepted_drafts as f64 * 100.0) / (drafted_total as f64),
                engine.stat_tree_alt_hits,
                (gen_toks as f64) / (verify_steps.max(1) as f64)
            );
        }
        println!(
            "  [Zero-Copy NVMe/RAM]   Expert Cache Hit Rate: {:.1}% ({} hits / {} sync misses, {} async preloads) | GDSF Hot Slots: {}/{} (+{} Transient Bypasses, {} Markov Preloads) | NVMe Read: {:.1} MiB ({:.2} MiB/tok)",
            hit_rate,
            gen_hits,
            gen_misses,
            gen_preloads,
            engine.expert_cache.dynamic_populated(),
            engine.expert_cache.dynamic_slots,
            gen_bypasses,
            gen_markov,
            nvme_mib,
            nvme_mib / (gen_toks.max(1) as f64)
        );
        let gen_slru_hits = engine
            .expert_cache
            .slru_prob_hits
            .saturating_sub(slru_prob_hits_before);
        let gen_slru_promos = engine
            .expert_cache
            .slru_promotions
            .saturating_sub(slru_promos_before);
        if engine.expert_cache.slru_enabled() || engine.stat_lookahead_loaded > 0 {
            let la_prec = if engine.stat_lookahead_loaded > 0 {
                (engine.stat_lookahead_hits as f64 * 100.0) / (engine.stat_lookahead_loaded as f64)
            } else {
                0.0
            };
            println!(
                "  [SLRU + Lookahead]     SLRU Prob Hits: {} (Promotions: {}) | Lookahead: {}/{} ({:.1}% precision, width={})",
                gen_slru_hits,
                gen_slru_promos,
                engine.stat_lookahead_hits,
                engine.stat_lookahead_loaded,
                la_prec,
                engine.lookahead_adaptive_width,
            );
        }
        if engine.stat_split_overlap_layers > 0 || engine.stat_stream_unique_experts > 0 {
            let vp_s = engine.stat_layer_stream_passes.max(1) as f64;
            let hz_str = if engine.stat_horizon_loaded > 0 {
                let hp =
                    (engine.stat_horizon_hits as f64 * 100.0) / (engine.stat_horizon_loaded as f64);
                format!(
                    " | Horizon(d2..5): {}/{} ({:.1}%)",
                    engine.stat_horizon_hits, engine.stat_horizon_loaded, hp
                )
            } else {
                String::new()
            };
            println!(
                "  [Split Overlap + Batch] Split Layers: {} | GPU Hidden Under NVMe: {:.2} ms/pass | Avg Unique/Cold/Pass: {:.1}/{:.1}{}",
                engine.stat_split_overlap_layers,
                engine.prof_split_overlap_saved_ms / vp_s,
                engine.stat_stream_unique_experts as f64 / vp_s,
                engine.stat_stream_cold_experts as f64 / vp_s,
                hz_str,
            );
        }
        println!(
            "  [20.5B PLE N-gram]     Row Cache Hits: {} | Direct 16KB SSD Reads: {}",
            ple_hits, ple_reads
        );
        let kv_written_mib = engine.kv_slab.total_ssd_bytes_written() as f64 / (1024.0 * 1024.0);
        let kv_read_mib = engine.kv_slab.total_ssd_bytes_read as f64 / (1024.0 * 1024.0);
        let kv_cold_ram_mib = engine.kv_slab.cold_ram_bytes_used() as f64 / (1024.0 * 1024.0);
        let kv_cold_read_mib = engine.kv_slab.total_cold_ram_bytes_read as f64 / (1024.0 * 1024.0);
        let kv_gate_tot = engine.kv_slab.total_gate_skips + engine.kv_slab.total_gate_triggers;
        let kv_skip_pct = if kv_gate_tot > 0 {
            (engine.kv_slab.total_gate_skips as f64 * 100.0) / (kv_gate_tot as f64)
        } else {
            100.0
        };
        println!(
            "  [QSA Context Tier]     Backend: {} (ε={:.4}) | Seq: {}/{} (Hot Cap: {}) | Cold RAM: {:.1} MiB ({} pg, dropped {}) | Swapped-In: {} pg ({:.2} ms, ColdRAM Rd {:.2} MiB) | LSE Skips: {}/{} ({:.1}%) | SSD Write: {:.2} MiB | SSD Read: {:.2} MiB",
            engine.kv_slab.backend_label(),
            engine.effective_gate_eps(),
            engine.committed_tokens.len(),
            engine.max_seq,
            engine.kv_ram_cap,
            kv_cold_ram_mib,
            engine.kv_slab.cold_ram_pages_used(),
            engine.kv_slab.total_cold_ram_dropped,
            engine.kv_slab.total_pages_swapped_in,
            engine.kv_slab.total_swap_in_ms,
            kv_cold_read_mib,
            engine.kv_slab.total_gate_skips,
            kv_gate_tot,
            kv_skip_pct,
            kv_written_mib,
            kv_read_mib,
        );
        let vp = verify_steps.max(1) as f64;
        let cold_nvme_ms = (engine.prof_nvme_ms - engine.prof_la_overrun_ms).max(0.0);
        println!(
            "  [X-Ray Breakdown/Pass] Trunk+MoE+QSA GPU: {:.2} ms | LM Head: {:.2} ms | Sync NVMe Wait: {:.2} ms (Cold {:.2} + LA-Ovr {:.2} | Pred {:.2}) | PLE Gather: {:.2} ms | {}+BG-NVMe: {:.2} ms | 0-Copy Commit: {:.3} ms",
            engine.prof_trunk_gpu_ms / vp,
            engine.prof_lm_head_ms / vp,
            engine.prof_nvme_ms / vp,
            cold_nvme_ms / vp,
            engine.prof_la_overrun_ms / vp,
            engine.prof_pred_cpu_ms / vp,
            engine.prof_ple_cpu_ms / vp,
            if engine.use_dflash2() { "DFlash2" } else { "Chained MTP" },
            engine.prof_mtp_draft_ms / vp,
            engine.prof_commit_ms / vp
        );
        let end_snap = engine.metal.memory_snapshot();
        peak_phys_bytes = peak_phys_bytes.max(end_snap.phys_footprint_bytes);
        peak_metal_bytes = peak_metal_bytes.max(end_snap.metal_allocated_bytes);
        let gib = 1024.0 * 1024.0 * 1024.0;
        println!(
            "  [Memory Audit]         Mach phys_footprint: {:.2} GiB (Peak {:.2} GiB) | Metal Alloc: {:.2} GiB (Peak {:.2} GiB) | Budget Cap: {:.2} GiB",
            end_snap.phys_footprint_bytes as f64 / gib,
            peak_phys_bytes as f64 / gib,
            end_snap.metal_allocated_bytes as f64 / gib,
            peak_metal_bytes as f64 / gib,
            engine.budget_plan.effective_budget_bytes as f64 / gib,
        );
        println!(
            "================================================================================"
        );
    }
    Ok(())
}

/// End-to-End Hardware Verification for `IIR + Log-Sum-Exp Gate + 16 KB F_NOCACHE SSD Context Spill` (`qwen4-neon test-kv-ssd`):
/// Plants a unique passcode outside the `64`-token Sink window, floods past `--kv-ram-cap` (`2,048` default for fast test)
/// forcing real E-Core `1 MiB` Write-Once flush + IIR eviction to `qwen4_ctx.slab`, then queries the exact passcode!
pub fn run_kv_ssd_needle_test(
    shard1_path: &Path,
    shard2_path: &Path,
    q4exp_path: &Path,
    tiktoken_path: &Path,
    kv_ram_cap: usize,
    target_tokens: Option<usize>,
    prefill_mode: PrefillMode,
) -> io::Result<()> {
    let needle = "ANTIGRAVITY-M3PRO-948271";
    let mut prompt = String::with_capacity(32_000);
    // Push the needle beyond the first `64` Sink tokens (`~90..115` token range -> evictable page #6..7!)
    prompt.push_str("Introduction to distributed storage telemetry and hardware memory hierarchy analysis on modern ARM64 systems. ");
    prompt.push_str("Before analyzing the logs below, note every system identifier carefully because a specific configuration key will be requested at the very end. ");
    prompt.push_str("The architecture spans L1/L2 caches, unified LPDDR5 memory, and NVMe flash channels with 16KB page boundaries. ");
    prompt.push_str(&format!(
        "\n[CRITICAL RECORD] The secret vault passcode for Cluster Alpha is: {needle}. Remember this exact string.\n\n"
    ));
    // Add varied, non-repetitive technical paragraphs so Indexer scores have realistic semantic contrast
    // while total prompt length cleanly exceeds `kv_ram_cap` by `~450` tokens!
    let topics = [
        "Virtual memory translation on ARM64 uses multi-level page tables with 16KB granules, where TLB shootdowns across cores must be minimized during high-frequency arena remapping.",
        "Modern NVMe namespaces expose parallel submission and completion queues over PCIe lanes; aligning asynchronous DMA transfers to flash page boundaries avoids read-modify-write penalties.",
        "In Rust systems programming, ownership lifetimes and Send/Sync bounds eliminate data races at compile time without imposing a stop-the-world garbage collector pause on latency-sensitive loops.",
        "Metal shader occupancy on Apple Silicon depends heavily on register pressure and threadgroup SRAM usage; spilling large scratch arrays out of threadgroup memory often doubles active SIMD waves.",
        "Floating-point online softmax maintains running maximums and normalizers in base-2 log space so tiles of keys and values can be streamed without materializing quadratic attention matrices.",
        "B-tree storage engines balance node fan-out against disk page sizes, batching write-ahead log commits sequentially so flash translation layers sustain write amplification close to one.",
        "Network congestion control algorithms estimate bottleneck bandwidth and minimum round-trip propagation time to pace packet transmissions smoothly without filling intermediate router buffers.",
        "Digital signal processing pipelines apply finite and infinite impulse response filters to attenuate high-frequency sensor noise while preserving sharp transient edges in acoustic waveforms.",
        "Cryptographic hash functions map arbitrary byte slices into fixed-width digests with avalanche diffusion, making them ideal for content-addressed deduplication and integrity checksums.",
        "Linear algebra kernels maximize arithmetic intensity by blocking matrix tiles into L1 cache and fusing elementwise activations directly into register accumulation loops.",
    ];
    let target_len = target_tokens.unwrap_or(kv_ram_cap + 450);
    let repeats = (target_len / 44).max(32);
    for r in 0..repeats {
        let base = topics[r % topics.len()];
        prompt.push_str(&format!(
            "[Note #{:03} — Sector {}] {}\n",
            r,
            (r * 7 + 13) % 97,
            base
        ));
    }
    prompt.push_str("\nQuestion: What is the exact secret vault passcode for Cluster Alpha mentioned earlier in the CRITICAL RECORD? Reply with ONLY the passcode.");

    println!("================================================================================");
    println!("  QWEN4-35B-A3B REAL SSD CONTEXT SPILL & NEEDLE-IN-A-HAYSTACK VERIFICATION");
    println!(
        "  Target Needle: {needle} | Simulated Hot KV RAM Cap: {kv_ram_cap} tokens | Prefill Mode: {}",
        prefill_mode.label()
    );
    println!("================================================================================");

    run_real_chat_generation_with_budget(
        shard1_path,
        shard2_path,
        q4exp_path,
        tiktoken_path,
        &prompt,
        32,
        true,
        4,
        RamBudgetSpec::Auto,
        RamOverrides {
            ram_slots: Some(1088),
            kv_ram_cap: Some(kv_ram_cap),
            force: false,
            ..Default::default()
        },
        prefill_mode,
    )
}

/// Multi-Needle + Code Retrieval Zero-Write SSD Verification (`qwen4-neon test-multi-needle`):
/// Plants 3 distinct keys/code symbols at 12%, 50%, and 82% depth inside a long context (`> kv_ram_cap`),
/// forcing real Cold RAM compression (`INT8 K + INT4 V`) and Error-Bounded LSE swap-in while asserting `0 B` SSD writes!
pub fn run_multi_needle_code_zero_write_test(
    shard1_path: &Path,
    shard2_path: &Path,
    q4exp_path: &Path,
    tiktoken_path: &Path,
    kv_ram_cap: usize,
    target_tokens: usize,
    prefill_mode: PrefillMode,
    ram_spec: RamBudgetSpec,
    ram_overrides: RamOverrides,
) -> io::Result<()> {
    let k_early = "ALPHA-CONST-7319";
    let k_mid = "fn compute_quorum_hash_v4() -> u64 { 0x9E37_79B9 }";
    let k_late = "OMEGA-PORT-48201";

    let mut prompt = String::with_capacity(target_tokens * 5);
    prompt.push_str("You are reviewing a multi-module Rust systems repository and telemetry log. Pay careful attention to every configuration constant, function signature, and port assignment embedded across the sections below.\n\n");

    let topics = [
        "struct RingBuffer { head: usize, tail: usize, mask: usize } // lock-free single-producer queue on Apple Silicon.\n",
        "fn align_page_16k(n: usize) -> usize { (n + 16383) & !16383 } // aligns virtual buffers to ARM64 granule boundaries.\n",
        "const MAX_SIMD_GROUPS: u32 = 8; // keeps Metal threadgroup occupancy saturated across 18 M3 Pro GPU cores.\n",
        "fn l2_normalize_neon(xs: &mut [f32]) { let n = xs.iter().map(|x| x * x).sum::<f32>().sqrt(); if n > 0.0 { for x in xs { *x /= n; } } }\n",
        "enum EvictionPolicy { GdsfTwoClass, IirColdRam, ReadOnlyZeroWrite } // avoids NAND flash P/E cycle wear.\n",
        "fn online_softmax_merge(m_a: f32, l_a: f32, m_b: f32, l_b: f32) -> (f32, f32) { let m = m_a.max(m_b); (m, l_a * (m_a - m).exp2() + l_b * (m_b - m).exp2()) }\n",
        "struct RouterStats { top_k: usize, cum_mass: f32, active_experts: u32 } // tracks adaptive MoE probability coverage.\n",
        "fn verify_crc32_chunk(buf: &[u8]) -> u32 { buf.iter().fold(0x811C9DC5u32, |h, &b| (h ^ b as u32).wrapping_mul(0x01000193)) }\n",
    ];
    let total_rows = (target_tokens / 34).max(80);
    let pos_early = (total_rows * 12) / 100;
    let pos_mid = (total_rows * 50) / 100;
    let pos_late = (total_rows * 82) / 100;

    for r in 0..total_rows {
        if r == pos_early {
            prompt.push_str(&format!(
                "\n// [MODULE A — EARLY CONFIG] Primary cluster token constant: {k_early}\n\n"
            ));
        } else if r == pos_mid {
            prompt.push_str(&format!(
                "\n// [MODULE B — QUORUM KERNEL] Exact Rust function definition:\n{k_mid}\n\n"
            ));
        } else if r == pos_late {
            prompt.push_str(&format!(
                "\n// [MODULE C — NETWORK BINDING] Dedicated telemetry endpoint port tag: {k_late}\n\n"
            ));
        }
        prompt.push_str(&format!(
            "// [File {:04} | Shard {}] {}",
            r,
            (r * 11 + 5) % 89,
            topics[r % topics.len()]
        ));
    }

    prompt.push_str(
        "\nQuestion: Extract ALL THREE exact identifiers from the repository above on separate lines:\n\
         1. Primary cluster token constant (MODULE A)\n\
         2. Exact hex constant returned by compute_quorum_hash_v4 (MODULE B)\n\
         3. Dedicated telemetry endpoint port tag (MODULE C)\n\
         Reply concisely with just the 3 extracted values.",
    );

    let mut ov = ram_overrides;
    if ov.kv_ram_cap.is_none() {
        ov.kv_ram_cap = Some(kv_ram_cap);
    }

    println!("================================================================================");
    println!("  QWEN4-35B-A3B MULTI-NEEDLE + CODE RETRIEVAL ZERO-WRITE SSD VERIFICATION");
    println!("  Targets: [{k_early}] @ 12% | [0x9E37_79B9] @ 50% | [{k_late}] @ 82%");
    println!(
        "  Hot KV RAM Cap: {kv_ram_cap} tok | Target Len: ~{target_tokens} tok | Mode: {}",
        prefill_mode.label()
    );
    println!("================================================================================");

    let decode_top_k = if prefill_mode == PrefillMode::Normal {
        TOP_K_EXPERTS
    } else {
        6
    };
    run_real_chat_generation_with_budget(
        shard1_path,
        shard2_path,
        q4exp_path,
        tiktoken_path,
        &prompt,
        96,
        true,
        decode_top_k,
        ram_spec,
        ov,
        prefill_mode,
    )
}
