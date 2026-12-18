//! Zero-Replay Layer-Pipelined Speculative Decode (`Zone 2` Ping-Pong + 1-Layer Lookahead).
//!
//! Eliminates multi-layer Cluster Replays when `Zone 1` is cold, tight, or disabled
//! (`--layer-scratch-only`):
//! 1. Mirrors `qwen4_gpu_router_invert`'s exact Top-8 Softmax & Wiener-MMSE ε-KL stopping rule
//!    on CPU (`< 10 µs`, zero heap allocations) to identify the minimal cold expert set needed
//!    for Layer `il`.
//! 2. Streams ONLY those cold experts into `Zone 2 Bank[il & 1]` (`F_NOCACHE`, ascending LBA,
//!    never evicting `Zone 1` hot experts!), reusing any experts already preloaded by 1-Layer
//!    Lookahead during Layer `il - 1`.
//! 3. Launches async Metal GPU `[UniqueMoE(il, check_miss=0) + Step 1(il + 1)]` overlapped 100%
//!    with 1-Layer Lookahead (`W_router[il + 1] * h_snap` + `MarkovSubspacePreloader`) preloading
//!    Layer `il + 1`'s predicted cold experts into `Zone 2 Bank[(il + 1) & 1]`.
//! 4. Organically promotes repeatedly-firing heavy-hitter experts from `Zone 2` into `Zone 1`
//!    via in-RAM `memcpy` (`0` extra SSD reads), enabling the adaptive telemetry controller to
//!    unlock 40-Layer Single-Command-Buffer Fusion automatically once `Zone 1` warms up.

use std::sync::atomic::{fence, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

use crate::metal_backend::UniqueMoeTaskLayout;
use crate::quant_neon::{gemv_quant_neon, quantize_row_q8, ActQ8Block};

use super::config::{
    HeadEvalMode, HC_STREAMS, HIDDEN_SIZE, INTER_SIZE, MAX_BATCH, NUM_EXPERTS, NUM_TRUNK_LAYERS,
    TOP_K_EXPERTS,
};
use super::expert_predictor::MAX_PREDICTOR_HORIZON;
use super::layout::{DECODE_ACT_LAYOUT, MAX_UNIQUE_MOE_TASKS};
use super::scheduler::TreeRingSchedule;
use super::Qwen4RealEngine;

/// Sharply recency-weighted 5-hop trajectory ensemble (`d = 1..=5`, i.e., `L-1 .. L-5`):
/// Each arriving layer carries `~64-78%` of the cumulative normalized weight so fresh, sharp `d=1`
/// Platt-calibrated predictions are NEVER diluted below gate thresholds by noisy `d=4..5` priors!
const HOP_ENSEMBLE_WEIGHTS: [f32; MAX_PREDICTOR_HORIZON] = [0.78, 0.14, 0.05, 0.02, 0.01];

#[derive(Clone, Copy)]
struct AsyncBgTune {
    d1_gate: f32,
    hz_gate: f32,
    max_d1: usize,
    max_hz: usize,
    disable: bool,
}

fn async_bg_tune() -> AsyncBgTune {
    static CELL: OnceLock<AsyncBgTune> = OnceLock::new();
    *CELL.get_or_init(|| AsyncBgTune {
        d1_gate: std::env::var("QWEN4_BG_D1_GATE")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .map(|v| v.clamp(0.0, 0.99))
            .unwrap_or(0.58),
        hz_gate: std::env::var("QWEN4_BG_HZ_GATE")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .map(|v| v.clamp(0.0, 0.99))
            .unwrap_or(0.70),
        max_d1: std::env::var("QWEN4_BG_MAX_D1")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|v| v.clamp(0, 6))
            .unwrap_or(4),
        max_hz: std::env::var("QWEN4_BG_MAX_HZ")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|v| v.clamp(0, 4))
            .unwrap_or(3),
        disable: std::env::var("QWEN4_BG_DISABLE")
            .map(|v| v == "1")
            .unwrap_or(false),
    })
}

#[inline]
fn layer_jacobian_kappa_sq_cpu(layer_idx: usize) -> f32 {
    if !(4..36).contains(&layer_idx) {
        1.80f32
    } else if !(8..32).contains(&layer_idx) {
        1.25f32
    } else {
        0.62f32
    }
}

/// Stack-only output counts from [`select_layer_cold_experts_cpu`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct LayerColdSelectResult {
    pub n_cold: usize,
    pub n_act: usize,
    pub n_promote: usize,
}

/// Zero-allocation stack-resident split of a layer's active `UniqueMoeTaskLayout` entries into
/// disjoint **Wave A (Resident)** and **Wave B (Cold NVMe)** task lists for Intra-Layer Overlap.
pub(super) struct LayerSplitTasks {
    pub res_tasks: [UniqueMoeTaskLayout; MAX_UNIQUE_MOE_TASKS],
    pub n_res: usize,
    pub cold_tasks: [UniqueMoeTaskLayout; MAX_UNIQUE_MOE_TASKS],
    pub cold_eids: [usize; MAX_UNIQUE_MOE_TASKS],
    pub n_cold_tasks: usize,
}

impl LayerSplitTasks {
    pub const fn new() -> Self {
        let zero = UniqueMoeTaskLayout {
            tok_weights_lo: [0.0; 4],
            tok_weights_hi: [0.0; 4],
            slot_byte_offset: 0,
            active_mask: 0,
            pad0: 0,
        };
        Self {
            res_tasks: [zero; MAX_UNIQUE_MOE_TASKS],
            n_res: 0,
            cold_tasks: [zero; MAX_UNIQUE_MOE_TASKS],
            cold_eids: [0; MAX_UNIQUE_MOE_TASKS],
            n_cold_tasks: 0,
        }
    }
}

/// Exact CPU mirror of `qwen4_gpu_router_invert` (`shaders/verify/moe_decode.metal`) selecting:
/// - `needed_cold_out`: minimal set of currently non-resident cold experts required to satisfy
///   `min_gate_mass` / Wiener-MMSE ε-KL stopping rule (`0` replays when loaded!).
/// - `active_all_out`: all active high-mass (`p >= 0.18`) experts at Layer `il` (feeds Markov).
/// - `promote_out`: experts prioritized by descending cumulative batch gate mass for `Zone 2 -> Zone 1`
///   in-RAM promotion (covers shared multi-token / rank-2..8 experts in exact Top-8!).
/// - `resident_used_words`: `[u32; 8]` bitmap of ALL already-resident executed experts for GDSF updates.
/// - `high_mass_words`: `[u32; 8]` bitmap of `p >= 0.18` experts for this layer.
/// - `split_out`: optional disjoint `(Wave A Resident, Wave B Cold)` `UniqueMoeTaskLayout` lists with
///   exact final Wiener-MMSE `alpha_mmse` matching single-pass GPU execution bit-for-bit.
///
/// Uses fixed stack arrays ONLY (zero heap allocations in hot path).
#[allow(clippy::too_many_arguments)]
pub(super) fn select_layer_cold_experts_cpu(
    router_logits: &[f32],
    layer_tbl: &[u64],
    layer_idx: usize,
    n_batch: usize,
    mandatory_k: usize,
    min_gate_mass: f32,
    is_spec_draft: bool,
    warm_fill_all: bool,
    needed_cold_out: &mut [usize; NUM_EXPERTS],
    active_all_out: &mut [usize; NUM_EXPERTS],
    promote_out: &mut [usize; NUM_EXPERTS],
    resident_used_words: &mut [u32; 8],
    high_mass_words: &mut [u32; 8],
    split_out: Option<&mut LayerSplitTasks>,
) -> LayerColdSelectResult {
    let mut cold_seen = [false; NUM_EXPERTS];
    let mut act_seen = [false; NUM_EXPERTS];
    let mut batch_mass = [0.0f32; NUM_EXPERTS];
    let mut batch_hits = [0u8; NUM_EXPERTS];
    let mut n_cold = 0usize;
    let mut n_act = 0usize;
    *resident_used_words = [0u32; 8];
    *high_mass_words = [0u32; 8];

    let eff_batch = n_batch.min(MAX_BATCH);
    let exact_top8 = min_gate_mass >= 0.99f32;
    let strict_mode = min_gate_mass > 0.5f32;
    let kappa_sq = layer_jacobian_kappa_sq_cpu(layer_idx);
    const RHO: f32 = 0.14f32;

    let mut tok_top_eid = [[0usize; TOP_K_EXPERTS]; MAX_BATCH];
    let mut tok_probs = [[0.0f32; TOP_K_EXPERTS]; MAX_BATCH];
    let mut tok_in_ram = [[false; TOP_K_EXPERTS]; MAX_BATCH];
    let mut tok_eff_mand_k = [mandatory_k; MAX_BATCH];
    let mut tok_min_tail_p = [0.0f32; MAX_BATCH];

    for tok in 0..eff_batch {
        let row = &router_logits[tok * NUM_EXPERTS..(tok + 1) * NUM_EXPERTS];
        let mut top_eid = [0usize; TOP_K_EXPERTS];
        let mut top_val = [f32::NEG_INFINITY; TOP_K_EXPERTS];
        for (eid, &v) in row.iter().enumerate() {
            if v > top_val[TOP_K_EXPERTS - 1] {
                let mut p = TOP_K_EXPERTS - 1;
                while p > 0 && v > top_val[p - 1] {
                    top_val[p] = top_val[p - 1];
                    top_eid[p] = top_eid[p - 1];
                    p -= 1;
                }
                top_val[p] = v;
                top_eid[p] = eid;
            }
        }
        let max_l = top_val[0];
        let mut probs = [0.0f32; TOP_K_EXPERTS];
        let mut sum = 0.0f32;
        for i in 0..TOP_K_EXPERTS {
            probs[i] = (top_val[i] - max_l).exp();
            sum += probs[i];
        }
        let inv = 1.0f32 / sum.max(1e-20f32);
        for p in &mut probs {
            *p *= inv;
        }

        let relax_deep_tok = is_spec_draft && !strict_mode && tok >= 4;
        let min_tail_p = if exact_top8 {
            0.0f32
        } else if relax_deep_tok {
            0.038f32
        } else {
            0.012f32
        };
        let eff_mand_k = if relax_deep_tok {
            mandatory_k.min(3)
        } else {
            mandatory_k
        };

        let mut in_ram = [false; TOP_K_EXPERTS];
        let mut kept_mass = 0.0f32;
        let mut missed_sq = 0.0f32;
        let mut kept_cnt = 0usize;
        let mut missed_mandatory = 0usize;

        for i in 0..TOP_K_EXPERTS {
            let eid = top_eid[i];
            let res = layer_tbl[eid] != u64::MAX;
            in_ram[i] = res;
            let active_rank = exact_top8 || i < eff_mand_k || probs[i] >= min_tail_p;
            if active_rank {
                batch_mass[eid] += probs[i];
                batch_hits[eid] = batch_hits[eid].saturating_add(1);
            }
            if probs[i] >= 0.18f32 {
                high_mass_words[eid >> 5] |= 1u32 << (eid & 31);
                if !act_seen[eid] {
                    act_seen[eid] = true;
                    active_all_out[n_act] = eid;
                    n_act += 1;
                }
            }
            if res && active_rank {
                kept_mass += probs[i];
                kept_cnt += 1;
                resident_used_words[eid >> 5] |= 1u32 << (eid & 31);
            } else {
                missed_sq += probs[i] * probs[i];
                if !res && i < eff_mand_k {
                    missed_mandatory += 1;
                }
            }
        }

        tok_top_eid[tok] = top_eid;
        tok_probs[tok] = probs;
        tok_in_ram[tok] = in_ram;
        tok_eff_mand_k[tok] = eff_mand_k;
        tok_min_tail_p[tok] = min_tail_p;

        let one_minus_m = 1.0f32 - kept_mass;
        let delta_sq = (1.0f32 - RHO) * missed_sq + RHO * (one_minus_m * one_minus_m);
        let e_kl = kappa_sq * delta_sq;

        let tau_sync = if mandatory_k >= 6 {
            if !is_spec_draft || tok == 0 {
                0.115f32
            } else if tok < 4 {
                0.280f32
            } else {
                0.440f32
            }
        } else if !is_spec_draft || tok == 0 {
            0.160f32
        } else if tok < 4 {
            0.360f32
        } else {
            0.520f32
        };

        let need_load = if exact_top8 {
            missed_mandatory > 0
        } else if strict_mode {
            missed_mandatory > 0 && kept_mass < min_gate_mass
        } else {
            (missed_mandatory > 0 && e_kl > tau_sync) || (kept_cnt == 0 && missed_mandatory > 0)
        };

        if need_load {
            let mut sim_mass = kept_mass;
            let mut sim_missed_sq = missed_sq;
            let lim_k = if strict_mode {
                TOP_K_EXPERTS
            } else {
                eff_mand_k
            };
            for i in 0..lim_k {
                if !in_ram[i] {
                    let eid = top_eid[i];
                    if !cold_seen[eid] {
                        cold_seen[eid] = true;
                        needed_cold_out[n_cold] = eid;
                        n_cold += 1;
                    }
                    sim_mass += probs[i];
                    sim_missed_sq = (sim_missed_sq - probs[i] * probs[i]).max(0.0f32);
                    let om = (1.0f32 - sim_mass).max(0.0f32);
                    let sim_kl = kappa_sq * ((1.0f32 - RHO) * sim_missed_sq + RHO * om * om);
                    if !strict_mode && sim_kl <= 0.80f32 * tau_sync {
                        break;
                    }
                }
            }
        }
    }

    if let Some(split) = split_out {
        split.n_res = 0;
        split.n_cold_tasks = 0;
        let mut eid_to_res = [u8::MAX; NUM_EXPERTS];
        let mut eid_to_cold = [u8::MAX; NUM_EXPERTS];

        for tok in 0..eff_batch {
            let top_eid = &tok_top_eid[tok];
            let probs = &tok_probs[tok];
            let was_res = &tok_in_ram[tok];
            let eff_mand_k = tok_eff_mand_k[tok];
            let min_tail_p = tok_min_tail_p[tok];

            let mut final_active = [false; TOP_K_EXPERTS];
            let mut kept_cnt = 0usize;
            let mut kept_mass = 0.0f32;
            let mut kept_sq = 0.0f32;
            for i in 0..TOP_K_EXPERTS {
                let eid = top_eid[i];
                let now_in_ram = was_res[i] || cold_seen[eid];
                if now_in_ram && (exact_top8 || i < eff_mand_k || probs[i] >= min_tail_p) {
                    final_active[i] = true;
                    kept_cnt += 1;
                    kept_mass += probs[i];
                    kept_sq += probs[i] * probs[i];
                }
            }
            if kept_cnt == 0 {
                continue;
            }
            let alpha_mmse = if kept_cnt < TOP_K_EXPERTS {
                const LAMBDA_RIDGE: f32 = 0.018f32;
                let om = (1.0f32 - kept_mass).max(0.0f32);
                let num = (1.0f32 - RHO) * kept_sq + RHO * kept_mass;
                let den = (1.0f32 - RHO) * kept_sq
                    + RHO * (kept_mass * kept_mass)
                    + LAMBDA_RIDGE * (om * om);
                (num / den.max(1e-12f32)).min(2.15f32)
            } else {
                1.0f32
            };

            let bit = 1u32 << tok;
            for i in 0..TOP_K_EXPERTS {
                if !final_active[i] {
                    continue;
                }
                let eid = top_eid[i];
                let w = probs[i] * alpha_mmse;
                if was_res[i] {
                    let idx = if eid_to_res[eid] != u8::MAX {
                        eid_to_res[eid] as usize
                    } else if split.n_res < MAX_UNIQUE_MOE_TASKS {
                        let k = split.n_res;
                        split.n_res += 1;
                        eid_to_res[eid] = k as u8;
                        split.res_tasks[k] = UniqueMoeTaskLayout {
                            tok_weights_lo: [0.0; 4],
                            tok_weights_hi: [0.0; 4],
                            slot_byte_offset: layer_tbl[eid],
                            active_mask: 0,
                            pad0: eid as u32,
                        };
                        k
                    } else {
                        continue;
                    };
                    split.res_tasks[idx].active_mask |= bit;
                    if tok < 4 {
                        split.res_tasks[idx].tok_weights_lo[tok] = w;
                    } else {
                        split.res_tasks[idx].tok_weights_hi[tok - 4] = w;
                    }
                } else {
                    let idx = if eid_to_cold[eid] != u8::MAX {
                        eid_to_cold[eid] as usize
                    } else if split.n_cold_tasks < MAX_UNIQUE_MOE_TASKS {
                        let k = split.n_cold_tasks;
                        split.n_cold_tasks += 1;
                        eid_to_cold[eid] = k as u8;
                        split.cold_eids[k] = eid;
                        split.cold_tasks[k] = UniqueMoeTaskLayout {
                            tok_weights_lo: [0.0; 4],
                            tok_weights_hi: [0.0; 4],
                            slot_byte_offset: u64::MAX,
                            active_mask: 0,
                            pad0: eid as u32,
                        };
                        k
                    } else {
                        continue;
                    };
                    split.cold_tasks[idx].active_mask |= bit;
                    if tok < 4 {
                        split.cold_tasks[idx].tok_weights_lo[tok] = w;
                    } else {
                        split.cold_tasks[idx].tok_weights_hi[tok - 4] = w;
                    }
                }
            }
        }
    }

    let mut n_promote = 0usize;
    if exact_top8 {
        for eid in 0..NUM_EXPERTS {
            let hits = batch_hits[eid];
            if hits == 0 {
                continue;
            }
            if warm_fill_all || hits >= 2 || batch_mass[eid] >= 0.12f32 {
                // Insertion sort by descending cumulative batch gate mass (stack-only, <= ~48 items).
                let mass = batch_mass[eid];
                let mut pos = n_promote;
                while pos > 0 && mass > batch_mass[promote_out[pos - 1]] {
                    promote_out[pos] = promote_out[pos - 1];
                    pos -= 1;
                }
                promote_out[pos] = eid;
                n_promote += 1;
            }
        }
    } else {
        promote_out[..n_act].copy_from_slice(&active_all_out[..n_act]);
        n_promote = n_act;
    }

    LayerColdSelectResult {
        n_cold,
        n_act,
        n_promote,
    }
}

impl Qwen4RealEngine {
    /// Writes a pre-built `UniqueMoeTaskLayout` list + `MTLDispatchThreadgroupsIndirectArguments`
    /// straight into `DECODE_ACT_LAYOUT` (`0` heap allocs, `0` GPU router-invert overhead!).
    #[inline]
    fn write_unique_moe_tasks_to_arena(&mut self, tasks: &[UniqueMoeTaskLayout]) {
        let l = &DECODE_ACT_LAYOUT;
        let cnt = tasks.len().min(MAX_UNIQUE_MOE_TASKS);
        l.unique_moe_tasks.mut_slice(&mut self.act_arena)[..cnt].copy_from_slice(&tasks[..cnt]);
        let cnt_buf = l.unique_moe_count.mut_slice(&mut self.act_arena);
        cnt_buf[0] = cnt as u32;
        cnt_buf[4] = INTER_SIZE.div_ceil(4) as u32;
        cnt_buf[5] = cnt as u32;
        cnt_buf[6] = 1u32;
        fence(Ordering::Release);
    }

    /// Zero-Replay Layer-Pipelined Decode Pass using `Zone 2` Ping-Pong + Intra-Layer Split Overlap + Lookahead.
    /// Returns the total number of cold experts streamed from NVMe during this 40-layer pass.
    pub(super) fn forward_verify_layer_stream_metal(
        &mut self,
        batch_tokens: &[u32],
        verify_top_k: usize,
        sched: TreeRingSchedule,
        head_mode: HeadEvalMode,
    ) -> usize {
        self.flush_pending_dflash2_inject();
        let misses_at_entry = self.expert_cache.cache_misses;
        let l = &DECODE_ACT_LAYOUT;
        let n_batch = batch_tokens.len();
        assert!((1..=MAX_BATCH).contains(&n_batch));
        let start_pos = self.committed_tokens.len();
        self.ensure_context_capacity(start_pos + n_batch);
        self.kv_slab.ensure_write_pages_resident(
            &self.metal,
            &mut self.context_arena,
            self.qsa_kv_base,
            self.qsa_iir_base,
            self.qsa_page_table_base,
            self.qsa_cold_pt_base,
            start_pos,
            n_batch,
        );
        let init_update_iir = start_pos >= (self.kv_ram_cap / 2).min(2048);
        let mandatory_k = verify_top_k.clamp(1, TOP_K_EXPERTS);
        let min_gate_mass = if mandatory_k >= 8 { 1.0f32 } else { 0.25f32 };
        let exact_top8 = min_gate_mass >= 0.99f32;
        let is_spec_draft = head_mode == HeadEvalMode::ShortlistStage1 || sched.is_tree;

        for &tok in batch_tokens {
            self.enroll_context_token_in_shortlist(tok);
        }
        self.prefetch_ple_embeddings_cpu(batch_tokens, sched);
        Self::write_pos_thw_window_from_mm(
            self.active_mm.as_ref(),
            &mut self.act_arena,
            l.pos_thw,
            start_pos,
            n_batch,
        );
        for (t, &tok) in batch_tokens.iter().enumerate() {
            let emb = self.fetch_token_or_visual_embedding(tok, start_pos + t);
            let dst = l.res_hc.row_mut_slice(&mut self.act_arena, t);
            for s in 0..HC_STREAMS {
                dst[s * HIDDEN_SIZE..(s + 1) * HIDDEN_SIZE].copy_from_slice(&emb);
            }
        }

        self.run_layer_stream_40l_core(
            n_batch,
            start_pos,
            init_update_iir,
            mandatory_k,
            min_gate_mass,
            exact_top8,
            is_spec_draft,
            sched,
            head_mode,
            misses_at_entry,
        )
    }

    /// Shared 40-layer zero-replay split-overlap GPU+NVMe decode core used by BOTH
    /// single-sequence speculative verify AND multi-sequence Continuous Batching (`M = 1..=8`).
    /// Caller must have populated `l.res_hc`, `l.ple_emb`, `l.pos_thw` (and `l.qsa_sel_idx/cnt` in CB mode).
    pub(super) fn run_layer_stream_40l_core(
        &mut self,
        n_batch: usize,
        start_pos: usize,
        init_update_iir: bool,
        mandatory_k: usize,
        min_gate_mass: f32,
        exact_top8: bool,
        is_spec_draft: bool,
        sched: TreeRingSchedule,
        head_mode: HeadEvalMode,
        misses_at_entry: u64,
    ) -> usize {
        let l = &DECODE_ACT_LAYOUT;
        self.clear_cluster_miss_info();
        self.expert_cache.release_all_scratch_banks();
        let bg_tune = async_bg_tune();
        let use_async_bg = exact_top8
            && !self.expert_cache.layer_scratch_only
            && self.expert_cache.slru_enabled()
            && !bg_tune.disable
            && !self.swap_watchdog.prefetch_throttled();
        if use_async_bg {
            self.expert_cache.set_async_cur_layer(0);
            self.expert_cache.set_async_urgent(false);
        }

        // Layer 0 Step 1 (no expert dependency -> < 0.7 ms GPU!).
        let t_l0 = Instant::now();
        self.metal.begin_batch();
        self.encode_decode_layer_step1(
            0,
            start_pos,
            n_batch,
            false,
            sched,
            init_update_iir,
            false,
            false,
            true,
        );
        self.prof_trunk_gpu_ms += self.metal.commit_and_wait();
        let _ = t_l0;

        // Stack-resident working arrays (`0` heap allocations across all 40 layers!).
        let mut needed_cold = [0usize; NUM_EXPERTS];
        let mut active_all = [0usize; NUM_EXPERTS];
        let mut promote_cands = [0usize; NUM_EXPERTS];
        let mut res_used_words = [0u32; 8];
        let mut hm_words = [0u32; 8];
        let mut resident_used_all = [0u32; NUM_TRUNK_LAYERS * 8];
        let mut high_mass_all = [0u32; NUM_TRUNK_LAYERS * 8];
        let mut h_snap_batch = [[0.0f32; HIDDEN_SIZE]; MAX_BATCH];
        let mut x_q8_snap = [ActQ8Block {
            qs: [0; 32],
            d: 0.0,
            sum_q: 0,
        }; HIDDEN_SIZE / 32];
        let mut next_logits = [0.0f32; NUM_EXPERTS];
        let mut pred_scores = [0.0f32; NUM_EXPERTS];
        let mut cur_horizon_probs = [[0.0f32; NUM_EXPERTS]; MAX_PREDICTOR_HORIZON];
        let mut horizon_accum = [[0.0f32; NUM_EXPERTS]; NUM_TRUNK_LAYERS];
        let mut horizon_wsum = [0.0f32; NUM_TRUNK_LAYERS];
        let mut horizon_prefetched = [[0u32; 8]; NUM_TRUNK_LAYERS];
        let mut bg_d1_prefetched = [[0u32; 8]; NUM_TRUNK_LAYERS];
        let mut lookahead_buf = [0usize; 16];
        let mut lookahead_merged = [0usize; 16];
        let mut split_tasks = LayerSplitTasks::new();
        let mut total_sync_nvme_loaded = 0usize;
        let mut prev_layer_had_lookahead = false;

        for il in 0..NUM_TRUNK_LAYERS {
            let cur_ping = il & 1;
            let next_ping = (il + 1) & 1;
            let cur_pinned = self.expert_cache.is_layer_pinned(il);
            let zone1_warming = !self.expert_cache.layer_scratch_only
                && self.expert_cache.dynamic_populated() + 64 < self.expert_cache.dynamic_slots;

            if use_async_bg {
                // Cancel any unstarted stale queued jobs for `layer <= il` (`0` wasted SSD I/O!) and
                // harvest ALL completed background `d=1..5` preloads straight into `Zone 1` BEFORE
                // `select_layer_cold_experts_cpu` so they execute in Wave A GPU with `0 ms` NVMe wait!
                self.expert_cache.set_async_cur_layer(il);
                self.expert_cache
                    .cancel_pending_async_up_to(il, |tl, e, is_d1| {
                        if tl < NUM_TRUNK_LAYERS && e < NUM_EXPERTS {
                            if is_d1 {
                                self.stat_lookahead_loaded += 1;
                                bg_d1_prefetched[tl][e >> 5] |= 1u32 << (e & 31);
                            } else {
                                self.stat_horizon_loaded += 1;
                                horizon_prefetched[tl][e >> 5] |= 1u32 << (e & 31);
                            }
                        }
                    });
            }

            // 1) Exact CPU mirror of `qwen4_gpu_router_invert` (`< 8 µs`, 0 heap allocs!),
            //    also building disjoint `(Wave A Resident, Wave B Cold)` tasks for Intra-Layer Split Overlap!
            let sel = {
                let r_logits = self
                    .act_arena
                    .f32_slice_at(l.router_logits.offset() as usize, n_batch * NUM_EXPERTS);
                super::route_trace::record(il, n_batch, r_logits);
                let full_tbl = self
                    .expert_cache
                    .offset_table_arena
                    .u64_slice_at(0, (NUM_TRUNK_LAYERS + 1) * NUM_EXPERTS);
                let layer_tbl = &full_tbl[il * NUM_EXPERTS..(il + 1) * NUM_EXPERTS];
                select_layer_cold_experts_cpu(
                    r_logits,
                    layer_tbl,
                    il,
                    n_batch,
                    if cur_pinned {
                        TOP_K_EXPERTS
                    } else {
                        mandatory_k
                    },
                    min_gate_mass,
                    is_spec_draft,
                    exact_top8 && zone1_warming,
                    &mut needed_cold,
                    &mut active_all,
                    &mut promote_cands,
                    &mut res_used_words,
                    &mut hm_words,
                    Some(&mut split_tasks),
                )
            };
            let n_cold = sel.n_cold;
            let n_act = sel.n_act;
            self.stat_stream_unique_experts +=
                (split_tasks.n_res + split_tasks.n_cold_tasks) as u64;
            self.stat_stream_cold_experts += split_tasks.n_cold_tasks as u64;
            // Count exact Lookahead (`d=1`) & Horizon (`d=2..5`) hits at Layer `il`!
            if use_async_bg {
                if !cur_pinned {
                    for (w_idx, &word) in res_used_words.iter().enumerate() {
                        let d1_hit = word & bg_d1_prefetched[il][w_idx];
                        if d1_hit != 0 {
                            self.stat_lookahead_hits += d1_hit.count_ones() as u64;
                            bg_d1_prefetched[il][w_idx] &= !d1_hit;
                        }
                        let hz_hit = word & horizon_prefetched[il][w_idx];
                        if hz_hit != 0 {
                            self.stat_horizon_hits += hz_hit.count_ones() as u64;
                            horizon_prefetched[il][w_idx] &= !hz_hit;
                        }
                    }
                }
            } else {
                // Exclude transient `Zone 2` lookahead bindings from persistent `Zone 1` hit telemetry & GDSF updates,
                // while counting every executed `Zone 2` lookahead expert as an exact Lookahead Hit!
                if prev_layer_had_lookahead && !cur_pinned {
                    for (w_idx, word) in res_used_words.iter_mut().enumerate() {
                        let mut bits = *word;
                        while bits != 0 {
                            let b = bits.trailing_zeros() as usize;
                            bits &= bits - 1;
                            let eid = w_idx * 32 + b;
                            if !self.expert_cache.is_in_zone1_or_pinned(il, eid) {
                                *word &= !(1u32 << b);
                                self.stat_lookahead_hits += 1;
                            }
                        }
                    }
                }
                // Count exact `list 5` Horizon (`d=2..5` into `Zone 1` Probationary) hits at Layer `il`!
                if !cur_pinned {
                    for (w_idx, &word) in res_used_words.iter().enumerate() {
                        let hz_hit = word & horizon_prefetched[il][w_idx];
                        if hz_hit != 0 {
                            self.stat_horizon_hits += hz_hit.count_ones() as u64;
                            horizon_prefetched[il][w_idx] &= !hz_hit;
                        }
                    }
                }
            }
            resident_used_all[il * 8..(il + 1) * 8].copy_from_slice(&res_used_words);
            high_mass_all[il * 8..(il + 1) * 8].copy_from_slice(&hm_words);

            let use_split_overlap = self.split_moe_overlap
                && !cur_pinned
                && n_cold > 0
                && split_tasks.n_res > 0
                && split_tasks.n_cold_tasks > 0;

            let mut n_valid_cold_tasks = 0usize;
            if use_split_overlap {
                // 2A) INTRA-LAYER SPLIT OVERLAP (Wave A):
                //     Launch GPU immediately on ALL Resident Experts (~70%, reading `Zone 1` + Lookahead
                //     slots `[0..start_slot)` of `Bank[cur_ping]`) while CPU concurrently `pread`s Missing
                //     Cold Experts into strictly disjoint slots `[start_slot..start_slot+to_load)`!
                self.write_unique_moe_tasks_to_arena(&split_tasks.res_tasks[..split_tasks.n_res]);
                let t_wa = Instant::now();
                self.metal.begin_batch();
                self.encode_decode_layer_moe_exec_prebuilt(il, n_batch, false);
                self.metal.submit_async();

                let t_nv = Instant::now();
                let (loaded, overflow, need_wait_bg) = if use_async_bg {
                    // Pause new speculative pops so Wave A's urgent `pread`s own 100% of NVMe queue depth,
                    // deduplicating any `(il, e)` already actively mid-`pread` in background workers!
                    self.expert_cache.set_async_urgent(true);
                    let mut urgent_cold = [0usize; NUM_EXPERTS];
                    let mut n_urgent = 0usize;
                    let mut wait_bg = false;
                    for &e in &needed_cold[..n_cold] {
                        if self.expert_cache.is_resident(il, e) {
                            continue;
                        }
                        if self.expert_cache.is_bg_inflight(il, e) {
                            wait_bg = true;
                        } else {
                            urgent_cold[n_urgent] = e;
                            n_urgent += 1;
                        }
                    }
                    let (ld, _hits, ov) = if n_urgent > 0 {
                        self.expert_cache.load_layer_active_into_scratch_bank(
                            il,
                            &urgent_cold[..n_urgent],
                            cur_ping,
                            false,
                        )
                    } else {
                        (0, 0, 0)
                    };
                    if wait_bg {
                        self.expert_cache
                            .wait_active_async_layer(il, |tl, e, is_d1| {
                                if tl < NUM_TRUNK_LAYERS && e < NUM_EXPERTS {
                                    if is_d1 {
                                        self.stat_lookahead_loaded += 1;
                                        bg_d1_prefetched[tl][e >> 5] |= 1u32 << (e & 31);
                                    } else {
                                        self.stat_horizon_loaded += 1;
                                        horizon_prefetched[tl][e >> 5] |= 1u32 << (e & 31);
                                    }
                                }
                            });
                        for &e in &needed_cold[..n_cold] {
                            let w_idx = e >> 5;
                            let bit = 1u32 << (e & 31);
                            if (bg_d1_prefetched[il][w_idx] & bit) != 0 {
                                self.stat_lookahead_hits += 1;
                                bg_d1_prefetched[il][w_idx] &= !bit;
                                resident_used_all[il * 8 + w_idx] |= bit;
                            }
                            if (horizon_prefetched[il][w_idx] & bit) != 0 {
                                self.stat_horizon_hits += 1;
                                horizon_prefetched[il][w_idx] &= !bit;
                                resident_used_all[il * 8 + w_idx] |= bit;
                            }
                        }
                    }
                    // Immediately resume background speculative workers to overlap with any remaining Wave A GPU tail!
                    self.expert_cache.set_async_urgent(false);
                    (ld, ov, wait_bg)
                } else {
                    let (ld, _hits, ov) = self.expert_cache.load_layer_active_into_scratch_bank(
                        il,
                        &needed_cold[..n_cold],
                        cur_ping,
                        false,
                    );
                    (ld, ov, false)
                };
                let nvme_a_ms = t_nv.elapsed().as_secs_f64() * 1000.0;
                total_sync_nvme_loaded += loaded;

                // Wait for Wave A GPU BEFORE touching `Zone 1` for any rare `overflow > 0` (`0` GPU race!).
                let gpu_a_ms = self.metal.wait_inflight();
                let wa_wall_ms = t_wa.elapsed().as_secs_f64() * 1000.0;
                self.prof_trunk_gpu_ms += gpu_a_ms;
                self.prof_nvme_ms += (wa_wall_ms - gpu_a_ms).max(0.0);
                self.prof_split_overlap_saved_ms += gpu_a_ms.min(nvme_a_ms);
                self.stat_split_overlap_layers += 1;

                let any_still_cold = overflow > 0
                    || (need_wait_bg
                        && needed_cold[..n_cold]
                            .iter()
                            .any(|&e| !self.expert_cache.is_resident(il, e)));
                if any_still_cold && !self.expert_cache.layer_scratch_only {
                    let t_ov = Instant::now();
                    let mut ov_reqs: Vec<(usize, usize)> = Vec::with_capacity(overflow.max(4));
                    for &e in &needed_cold[..n_cold] {
                        if !self.expert_cache.is_resident(il, e) {
                            ov_reqs.push((il, e));
                        }
                    }
                    if !ov_reqs.is_empty() {
                        let extra = self.expert_cache.load_experts_combined_sweep(
                            &ov_reqs,
                            &[],
                            il >> 2,
                            99,
                        );
                        total_sync_nvme_loaded += extra;
                    }
                    self.prof_nvme_ms += t_ov.elapsed().as_secs_f64() * 1000.0;
                }

                // Patch Wave B cold task offsets directly from updated `offset_table_arena`.
                let full_tbl = self
                    .expert_cache
                    .offset_table_arena
                    .u64_slice_at(0, (NUM_TRUNK_LAYERS + 1) * NUM_EXPERTS);
                let layer_tbl = &full_tbl[il * NUM_EXPERTS..(il + 1) * NUM_EXPERTS];
                for ci in 0..split_tasks.n_cold_tasks {
                    let eid = split_tasks.cold_eids[ci];
                    let off = layer_tbl[eid];
                    if off != u64::MAX {
                        let mut task = split_tasks.cold_tasks[ci];
                        task.slot_byte_offset = off;
                        split_tasks.cold_tasks[n_valid_cold_tasks] = task;
                        n_valid_cold_tasks += 1;
                    }
                }
                if n_valid_cold_tasks > 0 {
                    self.write_unique_moe_tasks_to_arena(
                        &split_tasks.cold_tasks[..n_valid_cold_tasks],
                    );
                }
            } else if !cur_pinned && n_cold > 0 {
                // Single-CB legacy path (`--no-split-overlap` or `n_res == 0`): load cold misses first.
                let t_nv = Instant::now();
                let (loaded, overflow, need_wait_bg) = if use_async_bg {
                    self.expert_cache.set_async_urgent(true);
                    let mut urgent_cold = [0usize; NUM_EXPERTS];
                    let mut n_urgent = 0usize;
                    let mut wait_bg = false;
                    for &e in &needed_cold[..n_cold] {
                        if self.expert_cache.is_resident(il, e) {
                            continue;
                        }
                        if self.expert_cache.is_bg_inflight(il, e) {
                            wait_bg = true;
                        } else {
                            urgent_cold[n_urgent] = e;
                            n_urgent += 1;
                        }
                    }
                    let (ld, _hits, ov) = if n_urgent > 0 {
                        self.expert_cache.load_layer_active_into_scratch_bank(
                            il,
                            &urgent_cold[..n_urgent],
                            cur_ping,
                            false,
                        )
                    } else {
                        (0, 0, 0)
                    };
                    if wait_bg {
                        self.expert_cache
                            .wait_active_async_layer(il, |tl, e, is_d1| {
                                if tl < NUM_TRUNK_LAYERS && e < NUM_EXPERTS {
                                    if is_d1 {
                                        self.stat_lookahead_loaded += 1;
                                        bg_d1_prefetched[tl][e >> 5] |= 1u32 << (e & 31);
                                    } else {
                                        self.stat_horizon_loaded += 1;
                                        horizon_prefetched[tl][e >> 5] |= 1u32 << (e & 31);
                                    }
                                }
                            });
                        for &e in &needed_cold[..n_cold] {
                            let w_idx = e >> 5;
                            let bit = 1u32 << (e & 31);
                            if (bg_d1_prefetched[il][w_idx] & bit) != 0 {
                                self.stat_lookahead_hits += 1;
                                bg_d1_prefetched[il][w_idx] &= !bit;
                                resident_used_all[il * 8 + w_idx] |= bit;
                            }
                            if (horizon_prefetched[il][w_idx] & bit) != 0 {
                                self.stat_horizon_hits += 1;
                                horizon_prefetched[il][w_idx] &= !bit;
                                resident_used_all[il * 8 + w_idx] |= bit;
                            }
                        }
                    }
                    self.expert_cache.set_async_urgent(false);
                    (ld, ov, wait_bg)
                } else {
                    let (ld, _hits, ov) = self.expert_cache.load_layer_active_into_scratch_bank(
                        il,
                        &needed_cold[..n_cold],
                        cur_ping,
                        false,
                    );
                    (ld, ov, false)
                };
                total_sync_nvme_loaded += loaded;
                let any_still_cold = overflow > 0
                    || (need_wait_bg
                        && needed_cold[..n_cold]
                            .iter()
                            .any(|&e| !self.expert_cache.is_resident(il, e)));
                if any_still_cold && !self.expert_cache.layer_scratch_only {
                    let mut ov_reqs: Vec<(usize, usize)> = Vec::with_capacity(overflow.max(4));
                    for &e in &needed_cold[..n_cold] {
                        if !self.expert_cache.is_resident(il, e) {
                            ov_reqs.push((il, e));
                        }
                    }
                    if !ov_reqs.is_empty() {
                        let extra = self.expert_cache.load_experts_combined_sweep(
                            &ov_reqs,
                            &[],
                            il >> 2,
                            99,
                        );
                        total_sync_nvme_loaded += extra;
                    }
                }
                self.prof_nvme_ms += t_nv.elapsed().as_secs_f64() * 1000.0;
            }

            // Snapshot ALL active batch rows of `cur_2048` (`<= 64 KiB`, `< 3 µs`) BEFORE async GPU overwrites `cur_2048`!
            // In `exact_top8`, always engage Full-Batch Adaptive Lookahead to maximize NVMe overlap inside GPU compute!
            let do_lookahead = il + 1 < NUM_TRUNK_LAYERS
                && !self.expert_cache.is_layer_pinned(il + 1)
                && (use_async_bg || self.expert_cache.scratch_slots_for_layer(il + 1) >= 8)
                && (exact_top8
                    || self.expert_cache.layer_scratch_only
                    || self.expert_cache.dynamic_populated() < 400);
            let n_snap = if exact_top8 {
                n_batch.min(MAX_BATCH)
            } else {
                1
            };
            if do_lookahead {
                for (s_idx, dst_row) in h_snap_batch.iter_mut().enumerate().take(n_snap) {
                    dst_row.copy_from_slice(l.cur_2048.row_slice(&self.act_arena, s_idx));
                }
            }

            // 3) Launch Async GPU Command Buffer (Wave B in Split mode, or full layer in Single-CB mode):
            let t_step = Instant::now();
            self.metal.begin_batch();
            if use_split_overlap {
                if n_valid_cold_tasks > 0 {
                    self.encode_decode_layer_moe_exec_prebuilt(il, n_batch, il == 0);
                } else if il == 0 {
                    self.metal.encode_hc_combine_snap_norm(
                        &self.core_arena,
                        &self.act_arena,
                        &crate::metal_backend::HcCombineSnapNormParams {
                            res_hc_byte_offset: l.res_hc.offset(),
                            sub_out_byte_offset: l.ffn_out.offset(),
                            inject_byte_offset: l.hc_inject.offset(),
                            snap_dst_byte_offset: 0,
                            xn_out_byte_offset: 0,
                            flags: 1,
                            w_norm_core_offset: 0,
                            n_batch: n_batch as u32,
                            pad0: 0,
                        },
                    );
                }
            } else {
                let check_miss_flag = if is_spec_draft { 2u32 } else { 0u32 };
                self.encode_decode_layer_moe_only(
                    il,
                    n_batch,
                    mandatory_k,
                    min_gate_mass,
                    false,
                    check_miss_flag,
                );
            }
            if il + 1 < NUM_TRUNK_LAYERS {
                self.encode_decode_layer_step1(
                    il + 1,
                    start_pos,
                    n_batch,
                    false,
                    sched,
                    init_update_iir,
                    false,
                    il + 1 >= 2,
                    true,
                );
            } else {
                self.encode_trunk_head_and_argmax(n_batch, false, head_mode, true);
            }
            self.metal.submit_async();

            // 4) OVERLAPPED Full-Batch Adaptive Lookahead (`list 5` 5-Hop Rolling Trajectory Ensemble):
            //    - When a trained `.q4pred` predictor is loaded, predicts ALL `1..=5` future layers
            //      (`il+1 .. il+5`) in ONE shared-bottleneck NEON pass and folds them into the rolling
            //      5-hop trajectory ensemble (`horizon_accum`), then:
            //      (A) Prefetches top `d=1` (`il+1`) cold experts (`score >= 0.52`) into `Zone 2 Bank[next_ping]`.
            //      (B) Uses remaining Wave-B NVMe budget (`<= 3` slots) to prefetch highest-confidence
            //          `d=2..5` (`il+2 .. il+5`, `score >= 0.62`) directly into `Zone 1` SLRU `Probationary`
            //          with strict zero-race protection on `cur_gpu_layer = il` & `[il+1 .. il+5]`!
            //    - Otherwise falls back cleanly to Full-Batch `W_router[il+1]` + Markov transition blend.
            let mut next_had_lookahead = false;
            if do_lookahead {
                let nl = il + 1;
                let has_list5_pred = self
                    .expert_predictor
                    .as_ref()
                    .map(|p| p.horizon >= 5)
                    .unwrap_or(false);
                let max_la = if use_async_bg {
                    bg_tune.max_d1.clamp(1, 6)
                } else if exact_top8 {
                    self.lookahead_adaptive_width.clamp(2, 6)
                } else {
                    2usize
                };
                let mut n_merged = 0usize;
                let mut min_score_gate = 0.0f32;
                let mut pred_hops = 0usize;

                let t_pred = Instant::now();
                if let Some(ref pred) = self.expert_predictor {
                    if il < pred.layers.len() {
                        pred_hops = pred.predict_batch_horizon_probs_into(
                            il,
                            &h_snap_batch[..n_snap],
                            &mut x_q8_snap,
                            &mut cur_horizon_probs,
                        );
                        for h in 0..pred_hops {
                            let tl = il + 1 + h;
                            if tl >= NUM_TRUNK_LAYERS {
                                break;
                            }
                            let w = HOP_ENSEMBLE_WEIGHTS[h];
                            horizon_wsum[tl] += w;
                            let acc = &mut horizon_accum[tl];
                            let src = &cur_horizon_probs[h];
                            for e in 0..NUM_EXPERTS {
                                acc[e] += w * src[e];
                            }
                        }
                        let inv_w = if horizon_wsum[nl] > 1e-6 {
                            1.0f32 / horizon_wsum[nl]
                        } else {
                            0.0f32
                        };
                        for e in 0..NUM_EXPERTS {
                            if self.expert_cache.is_resident(nl, e)
                                || (use_async_bg && self.expert_cache.is_bg_inflight(nl, e))
                            {
                                pred_scores[e] = 0.0;
                            } else {
                                pred_scores[e] = horizon_accum[nl][e] * inv_w;
                            }
                        }
                        // Calibrated 5-hop trajectory confidence gate for `d = 1` (`il + 1`).
                        min_score_gate = if exact_top8 {
                            if has_list5_pred {
                                if use_async_bg {
                                    bg_tune.d1_gate
                                } else {
                                    0.58f32
                                }
                            } else {
                                0.52f32
                            }
                        } else {
                            0.60f32
                        };
                    } else {
                        pred_scores.fill(0.0f32);
                    }
                } else {
                    let rt = self.layers[nl].router_inp;
                    let w_bytes = self.core_arena.slice_at(rt.offset as usize, rt.byte_len);
                    pred_scores.fill(0.0f32);
                    for snap in &h_snap_batch[..n_snap] {
                        quantize_row_q8(snap, &mut x_q8_snap);
                        gemv_quant_neon(
                            rt.ggml_type,
                            w_bytes,
                            HIDDEN_SIZE,
                            NUM_EXPERTS,
                            snap,
                            &x_q8_snap,
                            &mut next_logits,
                        );
                        let mut top_e = [0usize; TOP_K_EXPERTS];
                        let mut top_v = [f32::NEG_INFINITY; TOP_K_EXPERTS];
                        for (e, &v) in next_logits.iter().enumerate() {
                            if v > top_v[TOP_K_EXPERTS - 1] {
                                let mut p = TOP_K_EXPERTS - 1;
                                while p > 0 && v > top_v[p - 1] {
                                    top_v[p] = top_v[p - 1];
                                    top_e[p] = top_e[p - 1];
                                    p -= 1;
                                }
                                top_v[p] = v;
                                top_e[p] = e;
                            }
                        }
                        let max_l = top_v[0];
                        let mut sum = 0.0f32;
                        let mut exps = [0.0f32; TOP_K_EXPERTS];
                        for k in 0..TOP_K_EXPERTS {
                            exps[k] = (top_v[k] - max_l).exp();
                            sum += exps[k];
                        }
                        let inv = 1.0f32 / sum.max(1e-20f32);
                        for k in 0..TOP_K_EXPERTS {
                            let e = top_e[k];
                            if !self.expert_cache.is_resident(nl, e)
                                && !(use_async_bg && self.expert_cache.is_bg_inflight(nl, e))
                            {
                                pred_scores[e] += exps[k] * inv;
                            }
                        }
                    }
                    // Blend Markov transition history (`online_d1` + `geo_d1`) as a tie-breaker / cold-tail boost.
                    if n_act > 0 {
                        let n_mk = self.markov_preloader.predict_next_layer_cold_into(
                            il,
                            &active_all[..n_act],
                            &self.expert_cache,
                            &mut lookahead_buf[..8],
                        );
                        for (rank_i, &e) in lookahead_buf[..n_mk].iter().enumerate() {
                            if e < NUM_EXPERTS
                                && !self.expert_cache.is_resident(nl, e)
                                && !(use_async_bg && self.expert_cache.is_bg_inflight(nl, e))
                            {
                                pred_scores[e] += 0.06f32 / ((rank_i + 1) as f32);
                            }
                        }
                    }
                }
                self.prof_pred_cpu_ms += t_pred.elapsed().as_secs_f64() * 1000.0;
                let mut best_e = [usize::MAX; 8];
                let mut best_v = [min_score_gate; 8];
                for (e, &sc) in pred_scores.iter().enumerate() {
                    if sc > best_v[max_la - 1] {
                        let mut p = max_la - 1;
                        while p > 0 && sc > best_v[p - 1] {
                            best_v[p] = best_v[p - 1];
                            best_e[p] = best_e[p - 1];
                            p -= 1;
                        }
                        best_v[p] = sc;
                        best_e[p] = e;
                    }
                }
                for &e in &best_e[..max_la] {
                    if e < NUM_EXPERTS && n_merged < max_la {
                        lookahead_merged[n_merged] = e;
                        n_merged += 1;
                    }
                }

                // Collect Tier B (`list 5` horizon `d = 2..=5` -> `Zone 1` SLRU `Probationary`) candidates.
                let mut hz_reqs = [(0usize, 0usize); 4];
                let mut n_hz_req = 0usize;
                let hz_end = (il + pred_hops).min(NUM_TRUNK_LAYERS - 1);
                if pred_hops >= 2 && exact_top8 && !self.expert_cache.layer_scratch_only {
                    let rem_la = if use_async_bg {
                        bg_tune.max_hz
                    } else {
                        max_la.saturating_sub(n_merged).min(2)
                    };
                    if rem_la > 0 {
                        let mut hz_best_le = [(usize::MAX, usize::MAX); 4];
                        let hz_gate = if has_list5_pred {
                            if use_async_bg {
                                bg_tune.hz_gate
                            } else {
                                0.74f32
                            }
                        } else {
                            0.62f32
                        };
                        let mut hz_best_sc = [hz_gate; 4];
                        for tl in (il + 2)..=hz_end {
                            if self.expert_cache.is_layer_pinned(tl) || horizon_wsum[tl] <= 1e-6 {
                                continue;
                            }
                            let inv_wt = 1.0f32 / horizon_wsum[tl];
                            for e in 0..NUM_EXPERTS {
                                let sc = horizon_accum[tl][e] * inv_wt;
                                if sc <= hz_best_sc[rem_la - 1] {
                                    continue;
                                }
                                if self.expert_cache.is_resident(tl, e)
                                    || (use_async_bg && self.expert_cache.is_bg_inflight(tl, e))
                                {
                                    continue;
                                }
                                let mut p = rem_la - 1;
                                while p > 0 && sc > hz_best_sc[p - 1] {
                                    hz_best_sc[p] = hz_best_sc[p - 1];
                                    hz_best_le[p] = hz_best_le[p - 1];
                                    p -= 1;
                                }
                                hz_best_sc[p] = sc;
                                hz_best_le[p] = (tl, e);
                            }
                        }
                        for &(tl, e) in &hz_best_le[..rem_la] {
                            if tl < NUM_TRUNK_LAYERS && e < NUM_EXPERTS {
                                hz_reqs[n_hz_req] = (tl, e);
                                n_hz_req += 1;
                            }
                        }
                    }
                }

                if use_async_bg {
                    // NON-BLOCKING ASYNC ENQUEUE (`< 4 µs`, **0.00 ms GPU overrun**!):
                    // Hands `d = 1` + `d = 2..5` cold experts to `AsyncPrefetchEngine`'s 4 background
                    // `F_NOCACHE` threads writing directly into `BgInflight`-pinned `Zone 1` slots.
                    if n_merged > 0 || n_hz_req > 0 {
                        let mut bg_reqs = [(0usize, 0usize, false); 8];
                        let mut n_bg = 0usize;
                        for &e in &lookahead_merged[..n_merged] {
                            if n_bg < 8 {
                                bg_reqs[n_bg] = (nl, e, true);
                                n_bg += 1;
                            }
                        }
                        for &(tl, e) in &hz_reqs[..n_hz_req] {
                            if n_bg < 8 {
                                bg_reqs[n_bg] = (tl, e, false);
                                n_bg += 1;
                            }
                        }
                        let _ = self.expert_cache.enqueue_async_prefetch_nonblocking(
                            Some(il),
                            hz_end.max(nl),
                            &bg_reqs[..n_bg],
                        );
                    }
                } else if n_merged > 0 || n_hz_req > 0 {
                    let mut hz_loaded = [(0usize, 0usize); 4];
                    let (d1_loaded, n_got) = self.expert_cache.load_lookahead_and_horizon_fused(
                        il,
                        nl,
                        next_ping,
                        &lookahead_merged[..n_merged],
                        hz_end,
                        &hz_reqs[..n_hz_req],
                        &mut hz_loaded[..n_hz_req.max(1)],
                    );
                    self.stat_lookahead_loaded += d1_loaded as u64;
                    next_had_lookahead = d1_loaded > 0;
                    if n_got > 0 {
                        self.stat_horizon_loaded += n_got as u64;
                        for &(tl, e) in &hz_loaded[..n_got] {
                            horizon_prefetched[tl][e >> 5] |= 1u32 << (e & 31);
                        }
                    }
                }
            }
            prev_layer_had_lookahead = next_had_lookahead;

            // 5) Wait for GPU `[UniqueMoE(il) + Step 1(il + 1)]`, adapt lookahead width, promote to `Zone 1`, release `Bank[cur_ping]`!
            let gpu_ms = self.metal.wait_inflight();
            let wall_ms = t_step.elapsed().as_secs_f64() * 1000.0;
            let overrun_ms = (wall_ms - gpu_ms).max(0.0);
            self.prof_trunk_gpu_ms += gpu_ms;
            self.prof_nvme_ms += overrun_ms;
            self.prof_la_overrun_ms += overrun_ms;
            if exact_top8 && next_had_lookahead {
                self.lookahead_overrun_ema_ms =
                    0.90 * self.lookahead_overrun_ema_ms + 0.10 * overrun_ms;
            }

            if !cur_pinned {
                // Promote newly fetched heavy-hitter experts from `Zone 2` -> `Zone 1` via in-RAM `memcpy` (`0` SSD reads!).
                if exact_top8 {
                    let max_prom = if zone1_warming { 12usize } else { 6usize };
                    let mut n_filt = 0usize;
                    for idx in 0..sel.n_promote {
                        let e = promote_cands[idx];
                        if !self.expert_cache.is_in_zone1_or_pinned(il, e) {
                            promote_cands[n_filt] = e;
                            n_filt += 1;
                            if n_filt >= max_prom {
                                break;
                            }
                        }
                    }
                    if n_filt > 0 {
                        let _ = self.expert_cache.promote_scratch_heavy_hitters(
                            il,
                            cur_ping,
                            Some(&promote_cands[..n_filt]),
                            0.12,
                            max_prom,
                        );
                    }
                } else {
                    let _ = self.expert_cache.promote_scratch_heavy_hitters(
                        il,
                        cur_ping,
                        Some(&active_all[..n_act]),
                        0.18,
                        8,
                    );
                }
                self.expert_cache
                    .release_scratch_bank_for_layer(il, cur_ping);
            }
        }

        // Cancel any unstarted trailing jobs from this pass (active kernel reads finish harmlessly).
        if use_async_bg {
            self.expert_cache
                .cancel_pending_async_up_to(NUM_TRUNK_LAYERS, |_, _, _| {});
            self.expert_cache.set_async_urgent(false);
        }
        // Release any lingering lookahead bindings cleanly so `offset_table_arena` contains ONLY persistent `Zone 1` + Pinned!
        self.expert_cache.release_all_scratch_banks();
        // Update `Zone 1` GDSF scores & honest hit counts across ALL 40 layers from ALL resident executed experts!
        self.expert_cache.record_gpu_used_bitmap(
            &resident_used_all,
            &high_mass_all,
            NUM_TRUNK_LAYERS,
        );
        self.last_high_mass_bitmap = high_mass_all;
        self.markov_preloader
            .observe_high_mass(&high_mass_all, NUM_TRUNK_LAYERS);
        self.stat_layer_stream_passes += 1;
        if exact_top8 {
            if self.lookahead_overrun_ema_ms < 0.25 && self.lookahead_adaptive_width < 6 {
                self.lookahead_adaptive_width += 1;
            } else if self.lookahead_overrun_ema_ms > 0.65 && self.lookahead_adaptive_width > 2 {
                self.lookahead_adaptive_width -= 1;
            }
        }
        self.last_verify_sync_misses = self
            .expert_cache
            .cache_misses
            .saturating_sub(misses_at_entry) as usize;
        total_sync_nvme_loaded
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_select_layer_cold_experts_exact_top8_and_wiener_mmse() {
        let mut logits = vec![-10.0f32; 2 * NUM_EXPERTS];
        // Token 0: top-8 are experts 10..18; Token 1: top-8 are experts 14..22
        for k in 0..8 {
            logits[10 + k] = 10.0 - (k as f32) * 0.6;
            logits[NUM_EXPERTS + 14 + k] = 10.0 - (k as f32) * 0.6;
        }
        let mut tbl = vec![u64::MAX; NUM_EXPERTS];
        // Make experts 10, 11, 14, 15 resident
        tbl[10] = 0;
        tbl[11] = 16384;
        tbl[14] = 32768;
        tbl[15] = 49152;

        let mut cold = [0usize; NUM_EXPERTS];
        let mut active = [0usize; NUM_EXPERTS];
        let mut promote = [0usize; NUM_EXPERTS];
        let mut res_used = [0u32; 8];
        let mut hm = [0u32; 8];

        // Exact Top-8 (`min_gate_mass = 1.0`): MUST select ALL 8 cold experts in `{12,13,16,17,18,19,20,21}`
        // and record all 4 resident experts `{10,11,14,15}` in `res_used`!
        let mut split = LayerSplitTasks::new();
        let sel = select_layer_cold_experts_cpu(
            &logits,
            &tbl,
            0,
            2,
            8,
            1.0,
            false,
            false,
            &mut cold,
            &mut active,
            &mut promote,
            &mut res_used,
            &mut hm,
            Some(&mut split),
        );
        let mut got: Vec<usize> = cold[..sel.n_cold].to_vec();
        got.sort_unstable();
        assert_eq!(got, vec![12, 13, 16, 17, 18, 19, 20, 21]);
        assert_eq!(res_used[0], (1 << 10) | (1 << 11) | (1 << 14) | (1 << 15));
        assert_eq!(split.n_res, 4);
        assert_eq!(split.n_cold_tasks, 8);
        // Shared multi-token cold experts 16 & 17 must be included in `promote`!
        assert!(promote[..sel.n_promote].contains(&16));
        assert!(promote[..sel.n_promote].contains(&17));
        // Verify disjointness & exact probability sum (= 1.0 per token) across Wave A + Wave B!
        let mut tok_sum = [0.0f32; 2];
        for r in &split.res_tasks[..split.n_res] {
            let eid = r.pad0 as usize;
            assert!(!split.cold_eids[..split.n_cold_tasks].contains(&eid));
            assert_eq!(r.slot_byte_offset, tbl[eid]);
            if (r.active_mask & 1) != 0 {
                tok_sum[0] += r.tok_weights_lo[0];
            }
            if (r.active_mask & 2) != 0 {
                tok_sum[1] += r.tok_weights_lo[1];
            }
        }
        for c in &split.cold_tasks[..split.n_cold_tasks] {
            if (c.active_mask & 1) != 0 {
                tok_sum[0] += c.tok_weights_lo[0];
            }
            if (c.active_mask & 2) != 0 {
                tok_sum[1] += c.tok_weights_lo[1];
            }
        }
        assert!((tok_sum[0] - 1.0).abs() < 1e-5, "tok 0 sum={}", tok_sum[0]);
        assert!((tok_sum[1] - 1.0).abs() < 1e-5, "tok 1 sum={}", tok_sum[1]);

        // Wiener-MMSE Top-4 (`min_gate_mass = 0.25`):
        // (a) Interior layer with Top-2 already resident satisfies `e_kl <= tau_sync` -> `0` cold loads!
        let sel_int = select_layer_cold_experts_cpu(
            &logits,
            &tbl,
            20, // interior layer kappa_sq = 0.62
            2,
            4,
            0.25,
            true,
            false,
            &mut cold,
            &mut active,
            &mut promote,
            &mut res_used,
            &mut hm,
            Some(&mut split),
        );
        assert_eq!(sel_int.n_cold, 0);
        assert_eq!(split.n_cold_tasks, 0);
        assert!(split.n_res > 0);

        // (b) Boundary layer with Top-1 cold triggers minimal-prefix load (`1 <= n < 8`)!
        tbl[10] = u64::MAX;
        tbl[14] = u64::MAX;
        let sel_bnd = select_layer_cold_experts_cpu(
            &logits,
            &tbl,
            0, // boundary layer kappa_sq = 1.80
            2,
            4,
            0.25,
            true,
            false,
            &mut cold,
            &mut active,
            &mut promote,
            &mut res_used,
            &mut hm,
            Some(&mut split),
        );
        assert!((1..8).contains(&sel_bnd.n_cold));
        assert_eq!(split.n_cold_tasks, sel_bnd.n_cold);
    }
}
