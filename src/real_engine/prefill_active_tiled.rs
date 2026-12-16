//! `CompactActiveTiled` Zero-Staging Macro-Prefill reusing `Zone 2` Ping-Pong `LayerScratchRing`.
//!
//! Eliminates the `545–1,090 MiB` dedicated expert staging buffers of legacy `SingleBuffered` /
//! `DoubleBuffered` Macro-Prefill while preserving 100% exact Top-8 parity (`cos >= 0.99999`):
//! - Reuses `Zone 1` hot-slab & pinned experts directly in-place (`0` NVMe reads, `0` copies).
//! - Streams ONLY active cold experts (`U_cold`) in LBA-sorted waves of `<= scratch_bank_slots`
//!   into `Zone 2 Bank 0 / Bank 1` overlapped 100% with Metal `encode_macro_moe` execution.
//! - Promotes Question-Tail heavy-hitter experts from `Zone 2` into `Zone 1` via in-RAM `memcpy`
//!   (`0` extra SSD reads) on the final prompt chunk so Decode starts already warm.

use std::time::Instant;

use crate::metal_backend::{
    HcCombineSnapNormParams, MacroMoeParams, PrefillMoeExpertDesc, PrefillMoePair, SharedMetalArena,
};
use crate::quant_neon::neon_parallel_for;

use super::config::{
    PrefillMode, HIDDEN_SIZE, INTER_SIZE, NUM_EXPERTS, NUM_TRUNK_LAYERS, TOP_K_EXPERTS,
};
use super::layout::{MacroActLayout, MacroMoePassDesc, MacroStageProf, MAX_MOE_PASSES};
use super::Qwen4RealEngine;

/// Per-layer routing summary built on P-cores from `macro_act.router_logits`.
pub(super) struct ActiveTiledRouting {
    pub tok_top8: Vec<[(u16, f32); TOP_K_EXPERTS]>,
    pub exp_cnt: [u32; NUM_EXPERTS],
    pub hot_exps: Vec<(usize, u32)>,
}

/// Computes Top-K Softmax (`Normal` exact Top-8 / `Turbo` cumulative-mass body) and tail-weighted
/// hotness scores for every expert active in the current prefill batch.
pub(super) fn compute_active_tiled_routing(
    macro_act: &SharedMetalArena,
    ml: &MacroActLayout,
    n_batch: usize,
    start_pos: usize,
    expected_final_total_len: usize,
    prefill_mode: PrefillMode,
) -> ActiveTiledRouting {
    let logits_base = (macro_act.as_ptr() as usize) + (ml.router_logits.offset() as usize);
    let mut tok_top8: Vec<[(u16, f32); TOP_K_EXPERTS]> =
        vec![[(u16::MAX, 0.0f32); TOP_K_EXPERTS]; n_batch];
    let out_addr = tok_top8.as_mut_ptr() as usize;

    let adaptive_body = prefill_mode.is_turbo_gpu() && expected_final_total_len > 1024;
    let forced_body_k: Option<usize> = if adaptive_body {
        std::env::var("QWEN4_TURBO_BODY_K")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|v| v.clamp(2, TOP_K_EXPERTS))
    } else {
        None
    };
    let target_mass: f32 = std::env::var("QWEN4_ADAPTIVE_MASS")
        .ok()
        .and_then(|s| s.parse::<f32>().ok())
        .unwrap_or(0.86f32)
        .clamp(0.50f32, 0.999f32);

    neon_parallel_for(n_batch, |tok| {
        // SAFETY: `router_logits` holds `n_batch * NUM_EXPERTS` contiguous `f32` values in `macro_act`.
        let row = unsafe {
            core::slice::from_raw_parts(
                (logits_base as *const f32).add(tok * NUM_EXPERTS),
                NUM_EXPERTS,
            )
        };
        let gpos = start_pos + tok;
        let is_adaptive_interior =
            adaptive_body && gpos >= 128 && gpos + 256 < expected_final_total_len;

        let k_scan = if let Some(fk) = forced_body_k {
            if is_adaptive_interior {
                fk
            } else {
                TOP_K_EXPERTS
            }
        } else {
            TOP_K_EXPERTS
        };
        let mut best = [(u16::MAX, f32::NEG_INFINITY); TOP_K_EXPERTS];
        for (eid, &v) in row.iter().enumerate() {
            if v > best[k_scan - 1].1 {
                let mut p = k_scan - 1;
                while p > 0 && v > best[p - 1].1 {
                    best[p] = best[p - 1];
                    p -= 1;
                }
                best[p] = (eid as u16, v);
            }
        }
        let max_v = best[0].1;
        let mut sum = 0.0f32;
        for item in &mut best[..k_scan] {
            item.1 = (item.1 - max_v).exp();
            sum += item.1;
        }
        let inv = 1.0f32 / sum.max(1e-20f32);
        for item in &mut best[..k_scan] {
            item.1 *= inv;
        }

        let mut k_keep = k_scan;
        if is_adaptive_interior && forced_body_k.is_none() {
            let mut cum = 0.0f32;
            let mut chosen = TOP_K_EXPERTS;
            for (idx, item) in best.iter().enumerate() {
                cum += item.1;
                if idx + 1 >= 3 && cum >= target_mass {
                    chosen = idx + 1;
                    break;
                }
            }
            k_keep = chosen;
            if k_keep < TOP_K_EXPERTS {
                let renorm = 1.0f32 / cum.max(1e-20f32);
                for item in &mut best[..k_keep] {
                    item.1 *= renorm;
                }
            }
        }
        for item in &mut best[k_keep..] {
            *item = (u16::MAX, 0.0f32);
        }
        // SAFETY: Each `tok` writes to its exclusive slot in `tok_top8`.
        unsafe {
            *(out_addr as *mut [(u16, f32); TOP_K_EXPERTS]).add(tok) = best;
        }
    });

    let mut exp_cnt = [0u32; NUM_EXPERTS];
    let mut warm_score = [0u32; NUM_EXPERTS];
    for (tok, row) in tok_top8.iter().enumerate() {
        let gpos = start_pos + tok;
        let pos_mult: f32 = if gpos + 256 >= expected_final_total_len {
            1600.0f32
        } else if gpos + 512 >= expected_final_total_len {
            400.0f32
        } else if gpos < 64 {
            300.0f32
        } else {
            100.0f32
        };
        for &(eid, gw) in row {
            if eid != u16::MAX {
                let eu = eid as usize;
                exp_cnt[eu] += 1;
                warm_score[eu] = warm_score[eu].saturating_add((gw * pos_mult).max(1.0) as u32);
            }
        }
    }

    let mut hot_exps: Vec<(usize, u32)> = Vec::with_capacity(NUM_EXPERTS);
    for (eid, &cnt) in exp_cnt.iter().enumerate() {
        if cnt > 0 {
            hot_exps.push((eid, warm_score[eid]));
        }
    }
    hot_exps.sort_unstable_by_key(|b| std::cmp::Reverse(b.1));

    ActiveTiledRouting {
        tok_top8,
        exp_cnt,
        hot_exps,
    }
}

/// Builds balanced `<=128`-token CSR work-tiles for an arbitrary subset of experts `subset_exps`
/// using each expert's exact `slot_byte_offset` inside the Unified 2-Zone `SharedMetalArena`!
fn build_subset_csr_passes(
    macro_act: &mut SharedMetalArena,
    ml: &MacroActLayout,
    n_batch: usize,
    tok_top8: &[[(u16, f32); TOP_K_EXPERTS]],
    exp_cnt: &[u32; NUM_EXPERTS],
    subset_exps: &[(usize, u64)], // (eid, byte_offset_in_arena)
) -> Vec<MacroMoePassDesc> {
    if subset_exps.is_empty() {
        return Vec::new();
    }
    let mut in_subset = [false; NUM_EXPERTS];
    let mut exp_off = [u64::MAX; NUM_EXPERTS];
    let mut lpt: Vec<(usize, u32)> = Vec::with_capacity(subset_exps.len());
    let mut total_pairs = 0usize;
    for &(eid, off) in subset_exps {
        let c = exp_cnt[eid];
        if c > 0 && off != u64::MAX && !in_subset[eid] {
            in_subset[eid] = true;
            exp_off[eid] = off;
            lpt.push((eid, c));
            total_pairs += c as usize;
        }
    }
    if total_pairs == 0 {
        return Vec::new();
    }
    lpt.sort_unstable_by_key(|b| std::cmp::Reverse(b.1));

    let min_passes = total_pairs.div_ceil(ml.moe_pass_cap).max(1);
    let mut n_passes = min_passes.min(ml.n_moe_passes_cap);
    let mut exp_pass = [0u8; NUM_EXPERTS];
    let mut pass_loads = [0usize; MAX_MOE_PASSES];
    for &(eid, c) in &lpt {
        let cu = c as usize;
        let mut chosen: Option<usize> = None;
        let mut best_load = usize::MAX;
        for (p, &load) in pass_loads.iter().enumerate().take(n_passes) {
            if load + cu <= ml.moe_pass_cap && load < best_load {
                best_load = load;
                chosen = Some(p);
            }
        }
        let p_idx = match chosen {
            Some(p) => p,
            None => {
                assert!(
                    n_passes < ml.n_moe_passes_cap,
                    "CompactActiveTiled MoE pass overflow (pairs={total_pairs}, cap={})",
                    ml.moe_pass_cap
                );
                let p = n_passes;
                n_passes += 1;
                p
            }
        };
        pass_loads[p_idx] += cu;
        exp_pass[eid] = p_idx as u8;
    }

    let mut exp_cursor = [0u32; NUM_EXPERTS];
    let mut pass_cursors = [0u32; MAX_MOE_PASSES];
    let mut pass_descs: [Vec<PrefillMoeExpertDesc>; MAX_MOE_PASSES] =
        std::array::from_fn(|_| Vec::new());

    for &(eid, c) in &lpt {
        let p = exp_pass[eid] as usize;
        let base_pair = pass_cursors[p];
        exp_cursor[eid] = base_pair;
        pass_cursors[p] += c;

        let slot_off = exp_off[eid];
        let cu = c as usize;
        if cu <= 128 {
            pass_descs[p].push(PrefillMoeExpertDesc {
                slot_byte_offset: slot_off,
                pair_offset: base_pair,
                pair_count: c,
            });
        } else {
            let n_tiles = cu.div_ceil(128);
            let base_sz = cu / n_tiles;
            let rem = cu % n_tiles;
            let mut cur_off = base_pair;
            for t in 0..n_tiles {
                let tc = (base_sz + usize::from(t < rem)) as u32;
                pass_descs[p].push(PrefillMoeExpertDesc {
                    slot_byte_offset: slot_off,
                    pair_offset: cur_off,
                    pair_count: tc,
                });
                cur_off += tc;
            }
        }
    }

    let desc_stride_bytes =
        (ml.descs_per_pass_cap * core::mem::size_of::<PrefillMoeExpertDesc>()) as u32;
    let pairs_stride_bytes = (ml.moe_pass_cap * core::mem::size_of::<PrefillMoePair>()) as u32;
    let tok_idx_stride_bytes = (ml.max_batch * TOP_K_EXPERTS * core::mem::size_of::<i32>()) as u32;

    let mut out_passes = Vec::with_capacity(n_passes);
    let mut pairs_ptrs = [core::ptr::null_mut::<PrefillMoePair>(); MAX_MOE_PASSES];
    let mut tok_idx_ptrs = [core::ptr::null_mut::<i32>(); MAX_MOE_PASSES];

    for p in 0..n_passes {
        if pass_descs[p].is_empty() {
            continue;
        }
        pass_descs[p].sort_unstable_by_key(|b| std::cmp::Reverse(b.pair_count));
        let n_tiles = pass_descs[p].len();
        assert!(n_tiles <= ml.descs_per_pass_cap);

        let descs_off = ml.moe_descs.offset() + (p as u32) * desc_stride_bytes;
        let pairs_off = ml.moe_pairs.offset() + (p as u32) * pairs_stride_bytes;
        let tok_idx_off = ml.tok_pair_idx.offset() + (p as u32) * tok_idx_stride_bytes;

        // SAFETY: `macro_act` is exclusively held by CPU after `wait_inflight()`, and all offsets
        // were allocated inside `MacroActLayout::build` with strict bounds.
        unsafe {
            let dst_descs = core::slice::from_raw_parts_mut(
                macro_act.as_mut_ptr().add(descs_off as usize) as *mut PrefillMoeExpertDesc,
                n_tiles,
            );
            dst_descs.copy_from_slice(&pass_descs[p]);

            let ti_ptr = macro_act.as_mut_ptr().add(tok_idx_off as usize) as *mut i32;
            core::ptr::write_bytes(ti_ptr, 0xFF, n_batch * TOP_K_EXPERTS);
            tok_idx_ptrs[p] = ti_ptr;
            pairs_ptrs[p] = macro_act.as_mut_ptr().add(pairs_off as usize) as *mut PrefillMoePair;
        }

        out_passes.push(MacroMoePassDesc {
            descs_byte_offset: descs_off,
            pairs_byte_offset: pairs_off,
            tok_pair_idx_byte_offset: tok_idx_off,
            num_work_tiles: n_tiles as u32,
        });
    }

    for (tok, row) in tok_top8.iter().enumerate() {
        for (k, &(eid, w)) in row.iter().enumerate() {
            if eid == u16::MAX || !in_subset[eid as usize] {
                continue;
            }
            let p = exp_pass[eid as usize] as usize;
            let p_off = exp_cursor[eid as usize];
            exp_cursor[eid as usize] = p_off + 1;
            // SAFETY: `p_off < pass_loads[p] <= ml.moe_pass_cap` and `tok * TOP_K_EXPERTS + k` is in-bounds.
            unsafe {
                *pairs_ptrs[p].add(p_off as usize) = PrefillMoePair {
                    tok_idx: tok as u32,
                    weight: w,
                };
                *tok_idx_ptrs[p].add(tok * TOP_K_EXPERTS + k) = p_off as i32;
            }
        }
    }

    out_passes
}

impl Qwen4RealEngine {
    /// Executes Layer `il`'s MoE + Layer `il + 1` Step 1 (or Final Combine) using Unified 2-Zone
    /// `CompactActiveTiled` Ping-Pong (`0 MiB` extra expert staging, overlapped NVMe ↔ GPU!).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn execute_active_tiled_layer_and_next_step1(
        &mut self,
        il: usize,
        macro_act: &mut SharedMetalArena,
        ml: &MacroActLayout,
        n_batch: usize,
        start_pos: usize,
        expected_final_total_len: usize,
        init_update_iir: bool,
        need_final_logits: bool,
        is_last_chunk: bool,
        turbo_fp16_moe: bool,
        dflash_extract: Option<(&SharedMetalArena, usize)>,
        mut prof: Option<&mut MacroStageProf>,
    ) {
        let t_layer = Instant::now();
        let t_csr = Instant::now();
        let routing = compute_active_tiled_routing(
            macro_act,
            ml,
            n_batch,
            start_pos,
            expected_final_total_len,
            self.prefill_mode,
        );
        if let Some(p) = prof.as_deref_mut() {
            p.cpu_csr_ms += t_csr.elapsed().as_secs_f64() * 1000.0;
        }
        if let Some(tc) = self.trace_collector.as_mut() {
            let cur_half_u16 =
                macro_act.u16_slice_at(ml.cur_half.offset() as usize, n_batch * HIDDEN_SIZE);
            tc.record_layer_from_f16(il, cur_half_u16, &routing.tok_top8);
        }
        if is_last_chunk {
            self.markov_preloader
                .seed_prompt_answer_profile(il, &routing.hot_exps);
        }

        // Partition active experts into already-resident (`Zone 1` / Pinned) vs cold SSD (`U_cold`).
        let mut resident_exps: Vec<(usize, u64)> = Vec::with_capacity(NUM_EXPERTS);
        let mut cold_exps: Vec<usize> = Vec::with_capacity(NUM_EXPERTS);
        for (eid, &cnt) in routing.exp_cnt.iter().enumerate() {
            if cnt == 0 {
                continue;
            }
            if self.expert_cache.is_in_zone1_or_pinned(il, eid) {
                let off = self.expert_cache.offset_of(il, eid);
                resident_exps.push((eid, off));
                self.expert_cache.cache_hits += 1;
            } else {
                cold_exps.push(eid);
            }
        }
        // `cold_exps` is already sorted ascending by `eid` (= ascending NVMe LBA!).
        let lmeta = self.expert_cache.hdr.layers[il];
        let moe_flags = 1u32 | if turbo_fp16_moe { 2u32 } else { 0u32 };
        let bank_cap = self.expert_cache.scratch_slots_for_layer(il).max(1);
        let warm_admit_n = if is_last_chunk {
            self.expert_cache.recommended_warm_seed_for_layer(il)
        } else {
            0
        };
        let promote_ids: Vec<usize> = if warm_admit_n > 0 {
            routing
                .hot_exps
                .iter()
                .take(warm_admit_n)
                .map(|&(eid, _)| eid)
                .collect()
        } else {
            Vec::new()
        };

        let encode_tail_after_moe =
            |engine: &Qwen4RealEngine,
             act: &SharedMetalArena,
             prof_opt: Option<&mut MacroStageProf>| {
                if il == 0 {
                    engine.metal.encode_hc_combine_snap_norm(
                        &engine.core_arena,
                        act,
                        &HcCombineSnapNormParams {
                            res_hc_byte_offset: ml.res_hc.offset(),
                            sub_out_byte_offset: ml.ffn_out.offset(),
                            inject_byte_offset: ml.hc_inject.offset(),
                            snap_dst_byte_offset: 0,
                            xn_out_byte_offset: 0,
                            flags: 1,
                            w_norm_core_offset: 0,
                            n_batch: n_batch as u32,
                            pad0: 0,
                        },
                    );
                }
                if il + 1 < NUM_TRUNK_LAYERS {
                    engine.encode_macro_layer_step1(
                        act,
                        ml,
                        il + 1,
                        start_pos,
                        n_batch,
                        init_update_iir,
                        il + 1 >= 2,
                        need_final_logits,
                        expected_final_total_len,
                        dflash_extract,
                        prof_opt,
                    );
                } else {
                    engine.metal.encode_hc_combine_snap_norm(
                        &engine.core_arena,
                        act,
                        &HcCombineSnapNormParams {
                            res_hc_byte_offset: ml.res_hc.offset(),
                            sub_out_byte_offset: ml.ffn_out.offset(),
                            inject_byte_offset: ml.hc_inject.offset(),
                            snap_dst_byte_offset: 0,
                            xn_out_byte_offset: 0,
                            flags: 1,
                            w_norm_core_offset: 0,
                            n_batch: n_batch as u32,
                            pad0: 0,
                        },
                    );
                }
            };

        let mut total_gpu_ms = 0.0f64;

        if cold_exps.is_empty() {
            let passes = build_subset_csr_passes(
                macro_act,
                ml,
                n_batch,
                &routing.tok_top8,
                &routing.exp_cnt,
                &resident_exps,
            );
            self.metal.begin_batch();
            let expert_arena = self.expert_cache.arena_for_layer(il);
            for mp in &passes {
                self.metal.encode_macro_moe(
                    expert_arena,
                    macro_act,
                    &MacroMoeParams {
                        x_byte_offset: ml.cur_half.offset(),
                        inter_half_byte_offset: ml.moe_inter_half.offset(),
                        pair_out_half_byte_offset: ml.moe_pair_out_half.offset(),
                        y_byte_offset: ml.ffn_out.offset(),
                        descs_byte_offset: mp.descs_byte_offset,
                        pairs_byte_offset: mp.pairs_byte_offset,
                        tok_pair_idx_byte_offset: mp.tok_pair_idx_byte_offset,
                        num_active_experts: mp.num_work_tiles,
                        hidden_size: HIDDEN_SIZE as u32,
                        inter_size: INTER_SIZE as u32,
                        gate_bytes: lmeta.gate_bytes,
                        up_bytes: lmeta.up_bytes,
                        down_bytes: lmeta.down_bytes,
                        gate_type: lmeta.gate_type,
                        up_type: lmeta.up_type,
                        down_type: lmeta.down_type,
                        n_batch: n_batch as u32,
                        flags: moe_flags,
                    },
                );
            }
            encode_tail_after_moe(self, macro_act, prof.as_deref_mut());
            total_gpu_ms += self.metal.commit_and_wait();
        } else {
            let waves: Vec<&[usize]> = cold_exps.chunks(bank_cap).collect();
            let n_waves = waves.len();
            let mut promoted_so_far = 0usize;

            // Wave 0: Load into Zone 2 Bank 0, then execute (Zone 1 resident + Bank 0) on GPU async!
            let t_nv0 = Instant::now();
            let _ = self
                .expert_cache
                .load_layer_active_into_scratch_bank(il, waves[0], 0, true);
            if let Some(p) = prof.as_deref_mut() {
                p.nvme_raw_ms += t_nv0.elapsed().as_secs_f64() * 1000.0;
            }

            let mut wave0_subset: Vec<(usize, u64)> =
                Vec::with_capacity(resident_exps.len() + waves[0].len());
            wave0_subset.extend_from_slice(&resident_exps);
            for &eid in waves[0] {
                wave0_subset.push((eid, self.expert_cache.offset_of(il, eid)));
            }
            let passes0 = build_subset_csr_passes(
                macro_act,
                ml,
                n_batch,
                &routing.tok_top8,
                &routing.exp_cnt,
                &wave0_subset,
            );
            self.metal.begin_batch();
            let expert_arena = self.expert_cache.arena_for_layer(il);
            for mp in &passes0 {
                self.metal.encode_macro_moe(
                    expert_arena,
                    macro_act,
                    &MacroMoeParams {
                        x_byte_offset: ml.cur_half.offset(),
                        inter_half_byte_offset: ml.moe_inter_half.offset(),
                        pair_out_half_byte_offset: ml.moe_pair_out_half.offset(),
                        y_byte_offset: ml.ffn_out.offset(),
                        descs_byte_offset: mp.descs_byte_offset,
                        pairs_byte_offset: mp.pairs_byte_offset,
                        tok_pair_idx_byte_offset: mp.tok_pair_idx_byte_offset,
                        num_active_experts: mp.num_work_tiles,
                        hidden_size: HIDDEN_SIZE as u32,
                        inter_size: INTER_SIZE as u32,
                        gate_bytes: lmeta.gate_bytes,
                        up_bytes: lmeta.up_bytes,
                        down_bytes: lmeta.down_bytes,
                        gate_type: lmeta.gate_type,
                        up_type: lmeta.up_type,
                        down_type: lmeta.down_type,
                        n_batch: n_batch as u32,
                        flags: moe_flags,
                    },
                );
            }
            if n_waves == 1 {
                encode_tail_after_moe(self, macro_act, prof.as_deref_mut());
            }
            self.metal.submit_async();

            // Waves 1..n_waves: Double-Buffered Ping-Pong NVMe preload into opposite Zone 2 bank!
            for (w_idx, wave) in waves.iter().enumerate().skip(1) {
                let cur_ping = w_idx & 1;
                let prev_ping = (w_idx - 1) & 1;

                // Overlapped CPU NVMe `pread(F_NOCACHE)` into `cur_ping` while GPU reads `prev_ping`!
                let t_nv = Instant::now();
                let _ = self
                    .expert_cache
                    .load_layer_active_into_scratch_bank(il, wave, cur_ping, true);
                if let Some(p) = prof.as_deref_mut() {
                    p.nvme_raw_ms += t_nv.elapsed().as_secs_f64() * 1000.0;
                }

                // Wait for previous wave GPU completion before promoting/releasing `prev_ping` or mutating `macro_act`.
                total_gpu_ms += self.metal.wait_inflight();
                if warm_admit_n > promoted_so_far {
                    let t_ws = Instant::now();
                    promoted_so_far += self.expert_cache.promote_scratch_heavy_hitters(
                        il,
                        prev_ping,
                        Some(&promote_ids),
                        0.0,
                        warm_admit_n - promoted_so_far,
                    );
                    if let Some(p) = prof.as_deref_mut() {
                        p.cpu_warm_seed_ms += t_ws.elapsed().as_secs_f64() * 1000.0;
                    }
                }
                self.expert_cache
                    .release_scratch_bank_for_layer(il, prev_ping);

                let mut wave_subset: Vec<(usize, u64)> = Vec::with_capacity(wave.len());
                for &eid in *wave {
                    wave_subset.push((eid, self.expert_cache.offset_of(il, eid)));
                }
                let passes_w = build_subset_csr_passes(
                    macro_act,
                    ml,
                    n_batch,
                    &routing.tok_top8,
                    &routing.exp_cnt,
                    &wave_subset,
                );
                self.metal.begin_batch();
                let expert_arena = self.expert_cache.arena_for_layer(il);
                for mp in &passes_w {
                    self.metal.encode_macro_moe(
                        expert_arena,
                        macro_act,
                        &MacroMoeParams {
                            x_byte_offset: ml.cur_half.offset(),
                            inter_half_byte_offset: ml.moe_inter_half.offset(),
                            pair_out_half_byte_offset: ml.moe_pair_out_half.offset(),
                            y_byte_offset: ml.ffn_out.offset(),
                            descs_byte_offset: mp.descs_byte_offset,
                            pairs_byte_offset: mp.pairs_byte_offset,
                            tok_pair_idx_byte_offset: mp.tok_pair_idx_byte_offset,
                            num_active_experts: mp.num_work_tiles,
                            hidden_size: HIDDEN_SIZE as u32,
                            inter_size: INTER_SIZE as u32,
                            gate_bytes: lmeta.gate_bytes,
                            up_bytes: lmeta.up_bytes,
                            down_bytes: lmeta.down_bytes,
                            gate_type: lmeta.gate_type,
                            up_type: lmeta.up_type,
                            down_type: lmeta.down_type,
                            n_batch: n_batch as u32,
                            flags: moe_flags,
                        },
                    );
                }
                if w_idx + 1 == n_waves {
                    encode_tail_after_moe(self, macro_act, prof.as_deref_mut());
                }
                self.metal.submit_async();
            }

            total_gpu_ms += self.metal.wait_inflight();
            let last_ping = (n_waves - 1) & 1;
            if warm_admit_n > promoted_so_far {
                let t_ws = Instant::now();
                let _ = self.expert_cache.promote_scratch_heavy_hitters(
                    il,
                    last_ping,
                    Some(&promote_ids),
                    0.0,
                    warm_admit_n - promoted_so_far,
                );
                if let Some(p) = prof.as_deref_mut() {
                    p.cpu_warm_seed_ms += t_ws.elapsed().as_secs_f64() * 1000.0;
                }
            }
            self.expert_cache
                .release_scratch_bank_for_layer(il, last_ping);
        }

        let wall_ms = t_layer.elapsed().as_secs_f64() * 1000.0;
        self.prof_trunk_gpu_ms += total_gpu_ms;
        self.prof_nvme_ms += (wall_ms - total_gpu_ms).max(0.0);
    }
}
