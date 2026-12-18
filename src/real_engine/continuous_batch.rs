//! Zero-Extra-RAM Multi-Sequence Continuous Batching (`B = 1..=8` Concurrent Sequences on 1 GPU Worker).
//!
//! Architecture:
//! - **1 GPU worker** streams dense core weights (`Q8_0`/`Q6_K`) sequentially from Unified Memory **ONCE**
//!   per step while the Apple Silicon GPU expands across `B = 2..=8` concurrent requests in parallel via
//!   `qwen4_qgemm_tile_m8_r8_fp32` / `qwen4_qgemm_tile_m8_r16_fp32` (`2.8x–5.3x` faster than scalar `batch_k8`),
//!   coalesced Unique-Expert MoE, and 1-sweep Full-248K LM Head.
//! - **GDN (`s_ring`), GDN Conv1D (`conv_ring`), and PLE Dilated Conv (`ple_ring`)**: reuses the already-allocated
//!   `RING_SLOTS = 9` slots (`0..7` for up to 8 live requests) with in-place Metal sentinel modes
//!   `0xFFFF_FFFC` (single-slot prefill) and `0xFFFF_FFFD` (multi-sequence decode) -> **`0 B` extra RAM**.
//! - **QSA Paged KV (`10` trunk QSA layers)**: dynamically allocates 16-token physical pages from the existing
//!   `0..kv_slab.hot_ram_pages` pool (`0 B` extra RAM). CPU writes each active token's `(rope_pos, phys_tok)`
//!   into `l.pos_thw` and its physical attention list into persistent `mtp_short_logits` (`256 KiB`, untouched
//!   across layers `0..39`), bypassing all 10 QSA Lightning Indexer passes in dense-window mode!

use std::time::Instant;

use crate::fa4_neon::Int8Group64Head256;
use crate::io_cache::{KV_NUM_TRUNK_QSA, KV_PAGE_TOKENS};
use crate::metal_backend::{ArgmaxResultSlot, FullArgmaxParams, HcCombineSnapNormParams};

use super::config::{
    HeadEvalMode, GDN_CONV_SLOT_BYTES, GDN_STATE_SLOT_BYTES, HC_STREAMS, HIDDEN_SIZE, MAX_BATCH,
    NUM_TRUNK_LAYERS, PLE_CONV_SLOT_BYTES, QSA_KV_HEADS, TOP_K_EXPERTS, VOCAB_SIZE,
};
use super::layout::{
    ACT_ARENA_SCORES_BASE, DECODE_ACT_LAYOUT, PREFILL_ACT_LAYOUT, QSA_MAX_SEL_STRIDE,
};
use super::scheduler::TreeRingSchedule;
use super::Qwen4RealEngine;

/// Hard upper ceiling of concurrent Continuous Batching sequences (`8` on <=20G, `16` on 24–64G, `32` on 80G+).
pub const CB_MAX_SLOTS: usize = 32;

/// Per-token execution descriptor inside a Continuous Batching step (`1..=8` tokens).
#[derive(Clone, Copy, Debug)]
pub struct CbTokenSpec {
    pub token_id: u32,
    pub ring_slot: u8,
    pub rope_pos: u32,
    pub phys_tok: u32,
    pub prev_tok_m2: u32,
    pub prev_tok_m1: u32,
}

/// Zero-overhead dynamic physical KV page allocator over the existing `0..hot_ram_pages` pool.
#[derive(Debug, Clone)]
pub struct CbKvPagePool {
    total_pages: usize,
    free_pages: Vec<u16>,
}

impl CbKvPagePool {
    pub fn new(hot_ram_pages: usize) -> Self {
        let mut free_pages = Vec::with_capacity(hot_ram_pages);
        // Push in reverse so low-index pages are allocated first (matches single-seq identity layout!).
        for pg in (0..hot_ram_pages).rev() {
            free_pages.push(pg as u16);
        }
        Self {
            total_pages: hot_ram_pages,
            free_pages,
        }
    }

    #[inline]
    pub fn total_pages(&self) -> usize {
        self.total_pages
    }

    #[inline]
    pub fn free_count(&self) -> usize {
        self.free_pages.len()
    }

    /// Claims the exact contiguous prefix `0..n_pages` already populated by a single-user sequence
    /// being promoted zero-copy into Continuous Batching!
    pub fn claim_contiguous_prefix(&mut self, n_pages: usize) -> Option<Vec<u16>> {
        if n_pages > self.total_pages {
            return None;
        }
        let mut owned = Vec::with_capacity(n_pages);
        for pg in 0..n_pages {
            let p16 = pg as u16;
            if let Some(pos) = self.free_pages.iter().position(|&x| x == p16) {
                self.free_pages.swap_remove(pos);
                owned.push(p16);
            } else {
                // Roll back on conflict
                for r in owned {
                    self.free_pages.push(r);
                }
                return None;
            }
        }
        Some(owned)
    }

    pub fn alloc_one(&mut self) -> Option<u16> {
        self.free_pages.pop()
    }

    pub fn alloc_pages(&mut self, count: usize) -> Option<Vec<u16>> {
        if self.free_pages.len() < count {
            return None;
        }
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            out.push(self.free_pages.pop().unwrap());
        }
        Some(out)
    }

    pub fn free_pages(&mut self, pages: &mut Vec<u16>) {
        self.free_pages.extend(pages.drain(..));
    }

    /// Maps logical sequence token position `seq_pos` to its physical KV token index using `owned_pages`.
    #[inline]
    pub fn phys_tok_at(owned_pages: &[u16], seq_pos: usize) -> u32 {
        let pg = owned_pages[seq_pos / KV_PAGE_TOKENS] as u32;
        (pg << 4) | ((seq_pos & (KV_PAGE_TOKENS - 1)) as u32)
    }

    /// Appends all physical KV token indices for `[0 ..= seq_pos]` into `out`.
    pub fn fill_visible_phys(owned_pages: &[u16], seq_pos: usize, out: &mut Vec<i32>) {
        out.clear();
        let count = (seq_pos + 1).min(QSA_MAX_SEL_STRIDE);
        out.reserve(count);
        for pos in 0..count {
            out.push(Self::phys_tok_at(owned_pages, pos) as i32);
        }
    }
}

impl Qwen4RealEngine {
    /// Zeroes ONLY a single GDN/Conv/PLE ring slot (`0..self.ring_slots`, `33.1 MiB`, `< 0.5 ms`),
    /// preserving all other active Continuous Batching sequence slots completely untouched!
    pub fn zero_ring_slot(&mut self, slot: usize) {
        assert!(slot < self.ring_slots);
        for g in 0..30 {
            let (s_off, c_off) = self.gdn_ring_offsets(g);
            self.context_arena
                .mut_slice_at(s_off + slot * GDN_STATE_SLOT_BYTES, GDN_STATE_SLOT_BYTES)
                .fill(0);
            self.context_arena
                .mut_slice_at(c_off + slot * GDN_CONV_SLOT_BYTES, GDN_CONV_SLOT_BYTES)
                .fill(0);
        }
        let ple_off = self.ple_ring_base + slot * PLE_CONV_SLOT_BYTES;
        self.context_arena
            .mut_slice_at(ple_off, PLE_CONV_SLOT_BYTES)
            .fill(0);
    }

    /// Copies a full GDN/Conv/PLE ring slot (`33.1 MiB`, `< 0.4 ms` RAM-to-RAM) from `src_slot`
    /// into `dst_slot` so Continuous Batching requests sharing a system prompt prefill it ONCE!
    pub fn copy_ring_slot(&mut self, src_slot: usize, dst_slot: usize) {
        assert!(src_slot < self.ring_slots && dst_slot < self.ring_slots);
        if src_slot == dst_slot {
            return;
        }
        let base_ptr = self.context_arena.as_mut_ptr();
        for g in 0..30 {
            let (s_off, c_off) = self.gdn_ring_offsets(g);
            unsafe {
                core::ptr::copy_nonoverlapping(
                    base_ptr.add(s_off + src_slot * GDN_STATE_SLOT_BYTES),
                    base_ptr.add(s_off + dst_slot * GDN_STATE_SLOT_BYTES),
                    GDN_STATE_SLOT_BYTES,
                );
                core::ptr::copy_nonoverlapping(
                    base_ptr.add(c_off + src_slot * GDN_CONV_SLOT_BYTES),
                    base_ptr.add(c_off + dst_slot * GDN_CONV_SLOT_BYTES),
                    GDN_CONV_SLOT_BYTES,
                );
            }
        }
        let ple_src = self.ple_ring_base + src_slot * PLE_CONV_SLOT_BYTES;
        let ple_dst = self.ple_ring_base + dst_slot * PLE_CONV_SLOT_BYTES;
        unsafe {
            core::ptr::copy_nonoverlapping(
                base_ptr.add(ple_src),
                base_ptr.add(ple_dst),
                PLE_CONV_SLOT_BYTES,
            );
        }
    }

    /// Copies the first `n_tokens` of QSA INT8 K/V cache across all 10 trunk QSA layers from
    /// `src_pages` into disjoint `dst_pages` (`< 0.05 ms` for typical system prompts).
    pub fn copy_kv_prefix_tokens(&mut self, src_pages: &[u16], dst_pages: &[u16], n_tokens: usize) {
        if n_tokens == 0 {
            return;
        }
        let full_pages = n_tokens / KV_PAGE_TOKENS;
        let tail_toks = n_tokens % KV_PAGE_TOKENS;
        let req_pages = full_pages + usize::from(tail_toks > 0);
        assert!(src_pages.len() >= req_pages && dst_pages.len() >= req_pages);

        let cell_bytes = QSA_KV_HEADS * core::mem::size_of::<Int8Group64Head256>();
        let page_bytes = KV_PAGE_TOKENS * cell_bytes;
        let base_ptr = self.context_arena.as_mut_ptr();

        for qsa_idx in 0..KV_NUM_TRUNK_QSA {
            let (k_off, v_off, _, _, _, _) = self.qsa_context_offsets(qsa_idx);
            for pi in 0..req_pages {
                let spg = src_pages[pi] as usize;
                let dpg = dst_pages[pi] as usize;
                if spg == dpg {
                    continue;
                }
                let copy_bytes = if pi < full_pages {
                    page_bytes
                } else {
                    tail_toks * cell_bytes
                };
                let src_rel = spg * page_bytes;
                let dst_rel = dpg * page_bytes;
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        base_ptr.add(k_off + src_rel),
                        base_ptr.add(k_off + dst_rel),
                        copy_bytes,
                    );
                    core::ptr::copy_nonoverlapping(
                        base_ptr.add(v_off + src_rel),
                        base_ptr.add(v_off + dst_rel),
                        copy_bytes,
                    );
                }
            }
        }
    }

    /// Executes 1 full 40-layer (+ optional Full-248K LM Head) Continuous Batching Metal GPU step
    /// (`n_batch = 1..=self.cb_max_slots <= 32`):
    /// - `n_batch <= 8`: runs `DECODE_ACT_LAYOUT` + `tile_m8_fp32` + `UniqueMoE` Split-Overlap (`0 B` extra RAM).
    /// - `n_batch = 9..=32`: runs `PREFILL_ACT_LAYOUT` + `tile_m16` (`9..=16`) / `steel32x64` (`17..=32`) +
    ///   `PrefillMoeB64` (`simdgroup_matrix 8x8`, 1-CB 40L on All-Resident 36–192G Macs, Split-Phase NVMe overlap on
    ///   partial-resident Macs) + `fa4_qsa_gqa8` (`n_batch >= 16`) + 1-sweep Full-248K LM Head!
    ///
    /// Returns the number of cold experts streamed from NVMe during this pass.
    pub fn forward_cb_step_metal(
        &mut self,
        specs: &[CbTokenSpec],
        kv_vis_phys: &[&[i32]],
        is_inplace_prefill: bool,
        verify_top_k: usize,
        head_mode: HeadEvalMode,
    ) -> usize {
        let n_batch = specs.len();
        let max_allowed = self.cb_max_slots.max(MAX_BATCH).min(CB_MAX_SLOTS);
        assert!(
            (1..=max_allowed).contains(&n_batch),
            "CB batch size {n_batch} exceeds engine cb_max_slots ({max_allowed})"
        );
        assert_eq!(kv_vis_phys.len(), n_batch);
        self.flush_pending_dflash2_inject();

        if n_batch > MAX_BATCH {
            return self.forward_cb_b64_40l_core(
                specs,
                kv_vis_phys,
                is_inplace_prefill,
                verify_top_k,
                head_mode,
            );
        }

        let misses_at_entry = self.expert_cache.cache_misses;
        let l = &DECODE_ACT_LAYOUT;
        let mandatory_k = verify_top_k.clamp(1, TOP_K_EXPERTS);
        let min_gate_mass = if mandatory_k >= 8 { 1.0f32 } else { 0.25f32 };
        let exact_top8 = min_gate_mass >= 0.99f32;

        // 1) Write per-token `(rope_pos, phys_tok, ring_slot, 0)` into persistent `l.pos_thw`.
        {
            let meta_dst = self
                .act_arena
                .u32_mut_slice_at(l.pos_thw.offset() as usize, n_batch * 4);
            for (t, sp) in specs.iter().enumerate() {
                meta_dst[t * 4] = sp.rope_pos;
                meta_dst[t * 4 + 1] = sp.phys_tok;
                meta_dst[t * 4 + 2] = sp.ring_slot as u32;
                meta_dst[t * 4 + 3] = 0;
            }
        }

        // 2) Write per-token physical KV selection lists ONCE into persistent `l.mtp_short_logits`
        //    (`+0`: `cnt[8]`, `+256`: `idx[8, QSA_MAX_SEL_STRIDE]`) — shared across all 10 QSA layers!
        {
            let cnt_off = l.mtp_short_logits.offset() as usize;
            let idx_off = cnt_off + 256;
            let cnt_slice = self.act_arena.u32_mut_slice_at(cnt_off, n_batch);
            for (t, vis) in kv_vis_phys.iter().enumerate() {
                let len = vis.len().min(QSA_MAX_SEL_STRIDE);
                cnt_slice[t] = len as u32;
            }
            let idx_slice = self
                .act_arena
                .i32_mut_slice_at(idx_off, n_batch * QSA_MAX_SEL_STRIDE);
            for (t, vis) in kv_vis_phys.iter().enumerate() {
                let len = vis.len().min(QSA_MAX_SEL_STRIDE);
                let row = &mut idx_slice[t * QSA_MAX_SEL_STRIDE..t * QSA_MAX_SEL_STRIDE + len];
                row.copy_from_slice(&vis[..len]);
            }
        }

        // 3) Gather exact per-token PLE trigrams `(prev_m2, prev_m1, tok)` & token embeddings!
        let tp = Instant::now();
        let mut trigrams = Vec::with_capacity(n_batch);
        for sp in specs {
            self.enroll_context_token_in_shortlist(sp.token_id);
            trigrams.push((sp.prev_tok_m2, sp.prev_tok_m1, sp.token_id));
        }
        let ple_embs = self.ple_engine.gather_batch_2048(&trigrams);
        for (t, emb) in ple_embs.iter().enumerate() {
            l.ple_emb
                .row_mut_slice(&mut self.act_arena, t)
                .copy_from_slice(emb);
        }
        self.prof_ple_cpu_ms += tp.elapsed().as_secs_f64() * 1000.0;

        for (t, sp) in specs.iter().enumerate() {
            let emb = self.fetch_token_embedding(sp.token_id);
            let dst = l.res_hc.row_mut_slice(&mut self.act_arena, t);
            for s in 0..HC_STREAMS {
                dst[s * HIDDEN_SIZE..(s + 1) * HIDDEN_SIZE].copy_from_slice(&emb);
            }
        }

        // 4) Build Continuous Batching schedule (`0xFFFF_FFFC` single-slot prefill or `0xFFFF_FFFB` pointer multi-seq
        //    supporting arbitrary `ring_slot` up to 32 without 4-bit truncation!).
        let sched = if is_inplace_prefill {
            TreeRingSchedule::cb_prefill_inplace(specs[0].ring_slot as usize)
        } else {
            TreeRingSchedule::cb_multi_seq_ptr(l.pos_thw.offset())
        };

        self.last_cb_logits_offset = l.logits_out.offset() as usize;
        self.last_cb_argmax_offset = l.verify_argmax.offset() as usize;

        // 5) Run 40-layer Layer-Pipelined GPU+NVMe Core (or single-CB on all-resident 36GB+ Macs).
        if self.expert_cache.scratch.total_bytes() > 0 {
            self.run_layer_stream_40l_core(
                n_batch,
                0,
                false,
                mandatory_k,
                min_gate_mass,
                exact_top8,
                false,
                sched,
                head_mode,
                misses_at_entry,
            )
        } else {
            self.clear_cluster_miss_info();
            self.metal.begin_batch();
            for il in 0..NUM_TRUNK_LAYERS {
                self.encode_decode_layer_step1(
                    il,
                    0,
                    n_batch,
                    false,
                    sched,
                    false,
                    false,
                    il >= 2,
                    true,
                );
                self.encode_decode_layer_moe_only(
                    il,
                    n_batch,
                    mandatory_k,
                    min_gate_mass,
                    false,
                    0,
                );
            }
            self.encode_trunk_head_and_argmax(n_batch, false, head_mode, true);
            self.prof_trunk_gpu_ms += self.metal.commit_and_wait();
            0
        }
    }

    /// High-Batch (`M = 9..=32`) Continuous Batching 40-layer + Full-248K LM Head path using
    /// `PREFILL_ACT_LAYOUT` (`b = 64`), hardware `tile_m16` (`M=9..=16`) / `steel32x64` (`M=17..=32`),
    /// 1-Pass CSR `PrefillMoeB64` (`simdgroup_matrix 8x8`), and `fa4_qsa_gqa8` (`M >= 16`)!
    /// - On All-Resident `36–192 GiB` Macs: runs ALL 40 layers + LM Head in **1 SINGLE Command Buffer**!
    /// - On Partial-Resident `18–32 GiB` Macs: uses Split-Phase Async Resident || Cold NVMe Overlap (`0` replays)!
    fn forward_cb_b64_40l_core(
        &mut self,
        specs: &[CbTokenSpec],
        kv_vis_phys: &[&[i32]],
        is_inplace_prefill: bool,
        verify_top_k: usize,
        head_mode: HeadEvalMode,
    ) -> usize {
        self.expert_cache.quiesce_async_prefetch();
        self.expert_cache.release_all_scratch_banks();
        let misses_at_entry = self.expert_cache.cache_misses;
        let l = &PREFILL_ACT_LAYOUT;
        let n_batch = specs.len();
        let nb = n_batch as u32;
        let mandatory_k = verify_top_k.clamp(1, TOP_K_EXPERTS);
        let min_gate_mass = if mandatory_k >= 8 { 1.0f32 } else { 0.25f32 };

        // 1) Write `(rope_pos, phys_tok, ring_slot, 0)` into persistent `PREFILL_ACT_LAYOUT.pos_thw`.
        {
            let meta_dst = self
                .act_arena
                .u32_mut_slice_at(l.pos_thw.offset() as usize, n_batch * 4);
            for (t, sp) in specs.iter().enumerate() {
                meta_dst[t * 4] = sp.rope_pos;
                meta_dst[t * 4 + 1] = sp.phys_tok;
                meta_dst[t * 4 + 2] = sp.ring_slot as u32;
                meta_dst[t * 4 + 3] = 0;
            }
        }

        // 2) Write per-token physical KV selection lists ONCE into persistent `PREFILL_ACT_LAYOUT.h_nextn_snaps`
        //    (`2.0 MiB` >= `525 KiB` needed for `32 x 4096 i32`, untouched across all 40 layers + LM Head!).
        {
            let cnt_off = l.h_nextn_snaps.offset() as usize;
            let idx_off = cnt_off + 256;
            let cnt_slice = self.act_arena.u32_mut_slice_at(cnt_off, n_batch);
            for (t, vis) in kv_vis_phys.iter().enumerate() {
                cnt_slice[t] = vis.len().min(QSA_MAX_SEL_STRIDE) as u32;
            }
            let idx_slice = self
                .act_arena
                .i32_mut_slice_at(idx_off, n_batch * QSA_MAX_SEL_STRIDE);
            for (t, vis) in kv_vis_phys.iter().enumerate() {
                let len = vis.len().min(QSA_MAX_SEL_STRIDE);
                let row = &mut idx_slice[t * QSA_MAX_SEL_STRIDE..t * QSA_MAX_SEL_STRIDE + len];
                row.copy_from_slice(&vis[..len]);
            }
        }

        // 3) Gather exact per-token PLE trigrams & token embeddings into `PREFILL_ACT_LAYOUT`.
        let tp = Instant::now();
        let mut trigrams = Vec::with_capacity(n_batch);
        for sp in specs {
            self.enroll_context_token_in_shortlist(sp.token_id);
            trigrams.push((sp.prev_tok_m2, sp.prev_tok_m1, sp.token_id));
        }
        let ple_embs = self.ple_engine.gather_batch_2048(&trigrams);
        for (t, emb) in ple_embs.iter().enumerate() {
            l.ple_emb
                .row_mut_slice(&mut self.act_arena, t)
                .copy_from_slice(emb);
        }
        self.prof_ple_cpu_ms += tp.elapsed().as_secs_f64() * 1000.0;

        for (t, sp) in specs.iter().enumerate() {
            let emb = self.fetch_token_embedding(sp.token_id);
            let dst = l.res_hc.row_mut_slice(&mut self.act_arena, t);
            for s in 0..HC_STREAMS {
                dst[s * HIDDEN_SIZE..(s + 1) * HIDDEN_SIZE].copy_from_slice(&emb);
            }
        }

        let sched = if is_inplace_prefill {
            TreeRingSchedule::cb_prefill_inplace(specs[0].ring_slot as usize)
        } else {
            TreeRingSchedule::cb_multi_seq_ptr(l.pos_thw.offset())
        };

        self.clear_cluster_miss_info();
        let mut t_gpu = Instant::now();
        self.metal.begin_batch();

        for il in 0..NUM_TRUNK_LAYERS {
            let is_pinned = self.expert_cache.is_layer_pinned(il);
            let eff_k = if is_pinned {
                TOP_K_EXPERTS
            } else {
                mandatory_k
            };
            let has_prev = il >= 2;

            self.encode_prefill_layer_step1_b64(
                il,
                0,
                n_batch,
                eff_k,
                min_gate_mass,
                sched,
                false,
                false,
                has_prev,
                false,
                !is_pinned,
            );

            if is_pinned {
                self.encode_prefill_layer_moe_b64(il, n_batch, eff_k, min_gate_mass, None, true);
                continue;
            }

            self.metal.commit_and_wait();
            self.prof_trunk_gpu_ms += t_gpu.elapsed().as_secs_f64() * 1000.0;

            let res_counts = l.unique_moe_count.slice(&self.act_arena);
            let n_res_exps = (res_counts[0] + res_counts[1]) as u64;
            let has_resident = n_res_exps > 0;

            let mut reqs = Vec::new();
            let mut cold_mask = [0u32; 8];
            {
                let mi = &mut l.cluster_miss_info.mut_slice(&mut self.act_arena)[0];
                for word_i in 0..8 {
                    let mut bits = mi.missing_bitmap[il * 8 + word_i];
                    cold_mask[word_i] = bits;
                    while bits != 0 {
                        let b = bits.trailing_zeros() as usize;
                        reqs.push((il, word_i * 32 + b));
                        bits &= bits - 1;
                    }
                    mi.missing_bitmap[il * 8 + word_i] = 0;
                }
                mi.first_miss_layer = u32::MAX;
            }
            self.stat_stream_unique_experts += n_res_exps + reqs.len() as u64;
            self.stat_stream_cold_experts += reqs.len() as u64;

            if !reqs.is_empty() {
                let t_ov = Instant::now();
                if has_resident {
                    self.metal.begin_batch();
                    self.encode_prefill_layer_moe_b64(
                        il,
                        n_batch,
                        eff_k,
                        min_gate_mass,
                        None,
                        false,
                    );
                    self.metal.submit_async();
                }
                let _ = self
                    .expert_cache
                    .load_experts_combined_sweep(&reqs, &[], il >> 2, 99);
                if has_resident {
                    self.metal.wait_inflight();
                }
                self.prof_nvme_ms += t_ov.elapsed().as_secs_f64() * 1000.0;

                t_gpu = Instant::now();
                self.metal.begin_batch();
                self.encode_prefill_layer_moe_b64(
                    il,
                    n_batch,
                    eff_k,
                    min_gate_mass,
                    Some(cold_mask),
                    true,
                );
            } else {
                t_gpu = Instant::now();
                self.metal.begin_batch();
                self.encode_prefill_layer_moe_b64(il, n_batch, eff_k, min_gate_mass, None, true);
            }
        }

        // Finalize Layer 39 combine + optional Output HC + 1-sweep Full-248K LM Head (`tile_m16`/`steel32x64`) + Argmax!
        let need_logits = head_mode != HeadEvalMode::SkipLogits;
        self.metal.encode_hc_combine_snap_norm(
            &self.core_arena,
            &self.act_arena,
            &HcCombineSnapNormParams {
                res_hc_byte_offset: l.res_hc.offset(),
                sub_out_byte_offset: l.ffn_out.offset(),
                inject_byte_offset: l.hc_inject.offset(),
                snap_dst_byte_offset: 0, // Do NOT clobber `h_nextn_snaps`!
                xn_out_byte_offset: l.hc_xn.offset(),
                flags: 1 | ((need_logits as u32) << 2),
                w_norm_core_offset: self.output_hc.norm.offset,
                n_batch: nb,
                pad0: 0,
            },
        );
        let cb_logits_off = ACT_ARENA_SCORES_BASE;
        if need_logits {
            self.last_head_used_shortlist = false;
            self.encode_hc_down_up_collapse_fused_in(l, &self.output_hc, l.cur_2048.offset(), nb);
            assert!(
                cb_logits_off + n_batch * VOCAB_SIZE * 4 <= self.act_arena.len(),
                "act_arena ({}) too small for CB {}x Full-248K logits",
                self.act_arena.len(),
                n_batch
            );
            self.encode_core_qgemm(
                self.output_weight.offset,
                self.output_weight.ggml_type,
                l.cur_2048.offset(),
                cb_logits_off as u32,
                HIDDEN_SIZE,
                VOCAB_SIZE,
                nb,
                0,
                1.0,
            );
            self.metal.encode_full_argmax(
                &self.act_arena,
                &FullArgmaxParams {
                    logits_byte_offset: cb_logits_off as u32,
                    out_slots_byte_offset: l.verify_argmax.offset(),
                    vocab_size: VOCAB_SIZE as u32,
                    n_batch: nb,
                    is_full_vocab: 1,
                    logits_row_stride: VOCAB_SIZE as u32,
                },
            );
        }
        self.metal.commit_and_wait();
        self.prof_trunk_gpu_ms += t_gpu.elapsed().as_secs_f64() * 1000.0;

        let _ = self.read_and_touch_miss_info(0..NUM_TRUNK_LAYERS);
        self.last_cb_logits_offset = cb_logits_off;
        self.last_cb_argmax_offset = l.verify_argmax.offset() as usize;
        (self.expert_cache.cache_misses - misses_at_entry) as usize
    }

    #[inline]
    fn read_cb_argmax_slot(&self, slot: usize) -> ArgmaxResultSlot {
        let off = self.last_cb_argmax_offset + slot * core::mem::size_of::<ArgmaxResultSlot>();
        unsafe { *(self.act_arena.as_ptr().add(off) as *const ArgmaxResultSlot) }
    }

    /// Returns greedy argmax token ID from the most recent `forward_cb_step_metal` pass (works for `M = 1..=32`).
    #[inline]
    pub fn cb_slot_argmax(&self, slot: usize) -> u32 {
        let res = self.read_cb_argmax_slot(slot);
        if res.is_full_vocab == 0 {
            self.shortlist.ids_vec[res.token_id as usize]
        } else {
            res.token_id
        }
    }

    /// Returns exact logit value for `(slot, tok_id)` from the most recent `forward_cb_step_metal` pass.
    #[inline]
    pub fn cb_slot_logit(&self, slot: usize, tok_id: u32) -> f32 {
        let row_off = self.last_cb_logits_offset + slot * VOCAB_SIZE * 4;
        self.act_arena.f32_slice_at(row_off, VOCAB_SIZE)[tok_id as usize]
    }

    /// Samples next token for slot `slot` after `forward_cb_step_metal` (`M = 1..=32`, Full-248K logits)
    /// using identical temperature / Top-K=40 / Top-P=0.90 / repetition penalty semantics as single-seq decode.
    pub fn sample_cb_slot_with_controls(
        &self,
        slot: usize,
        recent_tokens: &[u32],
        temperature: f32,
        rep_penalty: f32,
        rng_state: &mut u64,
    ) -> u32 {
        let slot_res = self.read_cb_argmax_slot(slot);
        let greedy_id = if slot_res.is_full_vocab == 0 {
            self.shortlist.ids_vec[slot_res.token_id as usize]
        } else {
            slot_res.token_id
        };
        let use_temp = temperature > 1e-4;
        let use_rep = rep_penalty > 1.001 && !recent_tokens.is_empty();
        if !use_temp && !use_rep {
            return greedy_id;
        }
        let window_start = recent_tokens.len().saturating_sub(128);
        let window = &recent_tokens[window_start..];
        if !use_temp && !window.contains(&greedy_id) {
            return greedy_id;
        }
        let row_off = self.last_cb_logits_offset + slot * VOCAB_SIZE * 4;
        let logits = self.act_arena.f32_slice_at(row_off, VOCAB_SIZE);

        let mut recent_uniq: [u32; 128] = [0; 128];
        let mut recent_len = 0usize;
        if use_rep {
            for &t in window {
                if !recent_uniq[..recent_len].contains(&t) {
                    recent_uniq[recent_len] = t;
                    recent_len += 1;
                }
            }
        }
        if !use_temp {
            let mut best_v = f32::NEG_INFINITY;
            let mut best_id = greedy_id;
            for (i, &raw_v) in logits.iter().enumerate() {
                if raw_v <= best_v && (raw_v >= 0.0 || raw_v * rep_penalty <= best_v) {
                    continue;
                }
                let tid = i as u32;
                let v = if recent_uniq[..recent_len].contains(&tid) {
                    if raw_v > 0.0 {
                        raw_v / rep_penalty
                    } else {
                        raw_v * rep_penalty
                    }
                } else {
                    raw_v
                };
                if v > best_v {
                    best_v = v;
                    best_id = tid;
                }
            }
            return best_id;
        }

        const TOP_K: usize = 40;
        let max_v = slot_res.max_logit;
        let cutoff = max_v - (12.0f32 * temperature).max(8.0f32);
        let mut cands: Vec<(u32, f32)> = Vec::with_capacity(128);
        for (i, &raw_v) in logits.iter().enumerate() {
            if raw_v < cutoff {
                continue;
            }
            let tid = i as u32;
            let v = if use_rep && recent_uniq[..recent_len].contains(&tid) {
                if raw_v > 0.0 {
                    raw_v / rep_penalty
                } else {
                    raw_v * rep_penalty
                }
            } else {
                raw_v
            };
            cands.push((tid, v));
        }
        if cands.is_empty() {
            return greedy_id;
        }
        cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        cands.truncate(TOP_K);

        let top_l = cands[0].1;
        let inv_t = 1.0f32 / temperature.max(1e-4);
        let mut probs: [f32; TOP_K] = [0.0; TOP_K];
        let mut sum_p = 0.0f32;
        for (i, &(_, v)) in cands.iter().enumerate() {
            let p = ((v - top_l) * inv_t).exp();
            probs[i] = p;
            sum_p += p;
        }
        if sum_p <= 0.0 || !sum_p.is_finite() {
            return cands[0].0;
        }
        let inv_sum = 1.0f32 / sum_p;
        let mut cum = 0.0f32;
        let mut keep = cands.len();
        for i in 0..cands.len() {
            probs[i] *= inv_sum;
            cum += probs[i];
            if cum >= 0.90f32 {
                keep = i + 1;
                break;
            }
        }
        let renorm: f32 = probs[..keep].iter().sum();

        let mut x = *rng_state;
        if x == 0 {
            x = 0x9E37_79B9_7F4A_7C15;
        }
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        *rng_state = x;
        let u = ((x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32) / ((1u32 << 24) as f32);
        let target = u * renorm;
        let mut acc = 0.0f32;
        for i in 0..keep {
            acc += probs[i];
            if acc >= target {
                return cands[i].0;
            }
        }
        cands[keep - 1].0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory_budget::{DrafterMode, RamBudgetSpec, RamOverrides};
    use std::path::Path;

    #[test]
    fn test_cb_kv_page_pool_alloc_claim_free() {
        let mut pool = CbKvPagePool::new(16);
        assert_eq!(pool.free_count(), 16);
        let p0 = pool.claim_contiguous_prefix(3).expect("claim 0..3");
        assert_eq!(p0, vec![0, 1, 2]);
        assert_eq!(pool.free_count(), 13);
        let mut p1 = pool.alloc_pages(4).expect("alloc 4");
        assert_eq!(p1.len(), 4);
        for &pg in &p1 {
            assert!(!p0.contains(&pg));
        }
        pool.free_pages(&mut p1);
        assert!(p1.is_empty());
        assert_eq!(pool.free_count(), 13);
    }

    static CB_REAL_ENGINE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn test_continuous_batch_exact_parity_vs_single_seq() {
        let _guard = CB_REAL_ENGINE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let shard1 = Path::new("models/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf");
        let shard2 = Path::new("models/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00002-of-00002.gguf");
        let q4exp = Path::new("models/Qwen4-35B-A3B-GSQ-RCO-Q3_K.q4exp");
        let tok_path = Path::new("models/tokenizer/tiktoken.model");
        if !shard1.is_file() || !q4exp.is_file() || !tok_path.is_file() {
            eprintln!("[SKIP] test_continuous_batch_exact_parity_vs_single_seq: real model files absent");
            return;
        }

        let mut overrides = RamOverrides::default();
        overrides.verify_top_k = 8;
        overrides.drafter_mode = DrafterMode::Mtp;
        let mut engine = Qwen4RealEngine::load_with_budget(
            shard1,
            shard2,
            q4exp,
            tok_path,
            RamBudgetSpec::Auto,
            overrides,
        )
        .expect("load Qwen4RealEngine");

        // 3 completely distinct prompts with DIFFERENT lengths (7, 11, 5 tokens)!
        let prompts: [Vec<u32>; 3] = [
            engine.tokenizer.encode_ordinary("The capital of France is"),
            engine
                .tokenizer
                .encode_ordinary("fn binary_search(arr: &[i32], target: i32) -> Option<usize>"),
            engine.tokenizer.encode_ordinary("2 + 2 equals"),
        ];
        const DECODE_STEPS: usize = 4;

        // 1) Reference: run each sequence ALONE via existing single-sequence exact Top-8 decode!
        let mut ref_tokens: [Vec<u32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut ref_top_logits: [Vec<f32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for (si, prompt) in prompts.iter().enumerate() {
            engine.reset_state();
            // Prefill prompt via exact decode step (chunked <= 8)
            let mut pos = 0usize;
            while pos < prompt.len() {
                let end = (pos + MAX_BATCH).min(prompt.len());
                let is_last = end == prompt.len();
                let mode = if is_last {
                    HeadEvalMode::Full248K
                } else {
                    HeadEvalMode::SkipLogits
                };
                engine.forward_verify_batch_metal_with_mode(
                    &prompt[pos..end],
                    8,
                    TreeRingSchedule::linear(),
                    mode,
                );
                engine.commit_accepted_tokens(&prompt[pos..end], end - pos);
                pos = end;
            }
            let last_idx = (prompt.len() - 1) % MAX_BATCH;
            let mut tok = engine.verify_slot_argmax(last_idx, (prompt.len() - 1) % MAX_BATCH + 1);
            let mut top_l = DECODE_ACT_LAYOUT
                .logits_out
                .row_slice(&engine.act_arena, last_idx)[tok as usize];
            ref_tokens[si].push(tok);
            ref_top_logits[si].push(top_l);

            for _ in 1..DECODE_STEPS {
                engine.forward_verify_batch_metal_with_mode(
                    &[tok],
                    8,
                    TreeRingSchedule::linear(),
                    HeadEvalMode::Full248K,
                );
                engine.commit_accepted_tokens(&[tok], 1);
                tok = engine.verify_slot_argmax(0, 1);
                top_l = DECODE_ACT_LAYOUT.logits_out.row_slice(&engine.act_arena, 0)[tok as usize];
                ref_tokens[si].push(tok);
                ref_top_logits[si].push(top_l);
            }
        }

        // 2) Continuous Batching: prefill all 3 sequences into ring slots 0, 1, 2 + disjoint KV pages,
        //    then run `DECODE_STEPS - 1` steps of M=3 batched multi-sequence decode!
        engine.reset_state();
        let mut kv_pool = CbKvPagePool::new(engine.kv_slab.hot_ram_pages);
        let mut owned_pages: [Vec<u16>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut seq_tokens: [Vec<u32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut cb_tokens: [Vec<u32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut cb_top_logits: [Vec<f32>; 3] = [Vec::new(), Vec::new(), Vec::new()];

        for (si, prompt) in prompts.iter().enumerate() {
            engine.zero_ring_slot(si);
            let need_pg = (prompt.len() + DECODE_STEPS + KV_PAGE_TOKENS) / KV_PAGE_TOKENS;
            owned_pages[si] = kv_pool.alloc_pages(need_pg).expect("alloc KV pages");

            let mut pos = 0usize;
            while pos < prompt.len() {
                let end = (pos + MAX_BATCH).min(prompt.len());
                let chunk_len = end - pos;
                let is_last = end == prompt.len();
                let mut specs = Vec::with_capacity(chunk_len);
                let mut vis_vecs: Vec<Vec<i32>> = Vec::with_capacity(chunk_len);
                for j in 0..chunk_len {
                    let p = pos + j;
                    let tok = prompt[p];
                    let m1 = if p >= 1 { prompt[p - 1] } else { u32::MAX };
                    let m2 = if p >= 2 { prompt[p - 2] } else { u32::MAX };
                    let phys = CbKvPagePool::phys_tok_at(&owned_pages[si], p);
                    specs.push(CbTokenSpec {
                        token_id: tok,
                        ring_slot: si as u8,
                        rope_pos: p as u32,
                        phys_tok: phys,
                        prev_tok_m2: m2,
                        prev_tok_m1: m1,
                    });
                    let mut v = Vec::new();
                    CbKvPagePool::fill_visible_phys(&owned_pages[si], p, &mut v);
                    vis_vecs.push(v);
                }
                let vis_refs: Vec<&[i32]> = vis_vecs.iter().map(|v| v.as_slice()).collect();
                engine.forward_cb_step_metal(
                    &specs,
                    &vis_refs,
                    true,
                    8,
                    if is_last {
                        HeadEvalMode::Full248K
                    } else {
                        HeadEvalMode::SkipLogits
                    },
                );
                pos = end;
            }
            seq_tokens[si].extend_from_slice(prompt);
            let last_idx = (prompt.len() - 1) % MAX_BATCH;
            let tok = engine.verify_slot_argmax(last_idx, last_idx + 1);
            let top_l = DECODE_ACT_LAYOUT
                .logits_out
                .row_slice(&engine.act_arena, last_idx)[tok as usize];
            cb_tokens[si].push(tok);
            cb_top_logits[si].push(top_l);
        }

        // Batched M=3 multi-sequence decode steps!
        for step in 1..DECODE_STEPS {
            let mut specs = Vec::with_capacity(3);
            let mut vis_vecs: Vec<Vec<i32>> = Vec::with_capacity(3);
            for si in 0..3 {
                let tok = *cb_tokens[si].last().unwrap();
                let p = seq_tokens[si].len();
                let m1 = *seq_tokens[si].last().unwrap_or(&u32::MAX);
                let m2 = if p >= 2 {
                    seq_tokens[si][p - 2]
                } else {
                    u32::MAX
                };
                let phys = CbKvPagePool::phys_tok_at(&owned_pages[si], p);
                specs.push(CbTokenSpec {
                    token_id: tok,
                    ring_slot: si as u8,
                    rope_pos: p as u32,
                    phys_tok: phys,
                    prev_tok_m2: m2,
                    prev_tok_m1: m1,
                });
                let mut v = Vec::new();
                CbKvPagePool::fill_visible_phys(&owned_pages[si], p, &mut v);
                vis_vecs.push(v);
                seq_tokens[si].push(tok);
            }
            let vis_refs: Vec<&[i32]> = vis_vecs.iter().map(|v| v.as_slice()).collect();
            engine.forward_cb_step_metal(&specs, &vis_refs, false, 8, HeadEvalMode::Full248K);

            for si in 0..3 {
                let tok = engine.verify_slot_argmax(si, 3);
                let top_l = DECODE_ACT_LAYOUT
                    .logits_out
                    .row_slice(&engine.act_arena, si)[tok as usize];
                cb_tokens[si].push(tok);
                cb_top_logits[si].push(top_l);
                let _ = step;
            }
        }

        // 3) Verify 100% Exact Top-1 Match & Logit Parity across ALL 3 sequences x 4 steps!
        for si in 0..3 {
            let mut max_l_err = 0.0f32;
            for step in 0..DECODE_STEPS {
                let err = (ref_top_logits[si][step] - cb_top_logits[si][step]).abs();
                max_l_err = max_l_err.max(err);
                assert_eq!(
                    cb_tokens[si][step], ref_tokens[si][step],
                    "CB Seq {si} step {step} token mismatch: cb={} vs ref={} (cb_logit={:.4}, ref_logit={:.4})",
                    cb_tokens[si][step], ref_tokens[si][step], cb_top_logits[si][step], ref_top_logits[si][step]
                );
            }
            eprintln!(
                "[CB EXACT PARITY] Seq #{si} ({} prompt tok): {DECODE_STEPS}/{DECODE_STEPS} Top-1 EXACT MATCH! max_top_logit_err={max_l_err:.6}",
                prompts[si].len()
            );
            assert!(
                max_l_err < 0.05,
                "CB Seq {si} logit drift too large: {max_l_err:.6}"
            );
        }

        // 4) Also verify Shared-Prefix Zero-Copy Fork (`copy_ring_slot` + `copy_kv_prefix_tokens`) exactness!
        let sys = "SYSTEM: You are a senior Rust/Metal GPU systems engineer. Answer concisely.\nUSER: ";
        let p_a = engine
            .tokenizer
            .encode_ordinary(&format!("{sys}Write binary search in Rust."));
        let p_b = engine
            .tokenizer
            .encode_ordinary(&format!("{sys}Explain Metal threadgroup memory."));
        let shared_len = p_a
            .iter()
            .zip(p_b.iter())
            .take_while(|(a, b)| a == b)
            .count()
            .min(p_a.len() - 1)
            .min(p_b.len() - 1);
        assert!(shared_len >= 12);

        // Reference B alone from scratch
        engine.reset_state();
        let mut pos = 0usize;
        while pos < p_b.len() {
            let end = (pos + MAX_BATCH).min(p_b.len());
            let is_last = end == p_b.len();
            engine.forward_verify_batch_metal_with_mode(
                &p_b[pos..end],
                8,
                TreeRingSchedule::linear(),
                if is_last {
                    HeadEvalMode::Full248K
                } else {
                    HeadEvalMode::SkipLogits
                },
            );
            engine.commit_accepted_tokens(&p_b[pos..end], end - pos);
            pos = end;
        }
        let ref_last = (p_b.len() - 1) % MAX_BATCH;
        let ref_tok_b = engine.verify_slot_argmax(ref_last, ref_last + 1);
        let ref_logit_b =
            DECODE_ACT_LAYOUT.logits_out.row_slice(&engine.act_arena, ref_last)[ref_tok_b as usize];

        // Forked B: prefill shared prefix in slot 0, fork to slot 1 + disjoint KV pages, prefill suffix of B!
        engine.reset_state();
        let mut fork_pool = CbKvPagePool::new(engine.kv_slab.hot_ram_pages);
        let pg_a = fork_pool.alloc_pages(p_a.len().div_ceil(KV_PAGE_TOKENS)).unwrap();
        let pg_b = fork_pool.alloc_pages(p_b.len().div_ceil(KV_PAGE_TOKENS)).unwrap();
        engine.zero_ring_slot(0);
        let mut pos = 0usize;
        while pos < shared_len {
            let end = (pos + MAX_BATCH).min(shared_len);
            let mut specs = Vec::new();
            let mut vis = Vec::new();
            for p in pos..end {
                specs.push(CbTokenSpec {
                    token_id: p_a[p],
                    ring_slot: 0,
                    rope_pos: p as u32,
                    phys_tok: CbKvPagePool::phys_tok_at(&pg_a, p),
                    prev_tok_m2: if p >= 2 { p_a[p - 2] } else { u32::MAX },
                    prev_tok_m1: if p >= 1 { p_a[p - 1] } else { u32::MAX },
                });
                let mut v = Vec::new();
                CbKvPagePool::fill_visible_phys(&pg_a, p, &mut v);
                vis.push(v);
            }
            let vrefs: Vec<&[i32]> = vis.iter().map(|v| v.as_slice()).collect();
            engine.forward_cb_step_metal(&specs, &vrefs, true, 8, HeadEvalMode::SkipLogits);
            pos = end;
        }
        engine.copy_ring_slot(0, 1);
        engine.copy_kv_prefix_tokens(&pg_a, &pg_b, shared_len);
        let mut pos = shared_len;
        let mut last_chunk_len = 0usize;
        while pos < p_b.len() {
            let end = (pos + MAX_BATCH).min(p_b.len());
            let is_last = end == p_b.len();
            last_chunk_len = end - pos;
            let mut specs = Vec::new();
            let mut vis = Vec::new();
            for p in pos..end {
                specs.push(CbTokenSpec {
                    token_id: p_b[p],
                    ring_slot: 1,
                    rope_pos: p as u32,
                    phys_tok: CbKvPagePool::phys_tok_at(&pg_b, p),
                    prev_tok_m2: if p >= 2 { p_b[p - 2] } else { u32::MAX },
                    prev_tok_m1: if p >= 1 { p_b[p - 1] } else { u32::MAX },
                });
                let mut v = Vec::new();
                CbKvPagePool::fill_visible_phys(&pg_b, p, &mut v);
                vis.push(v);
            }
            let vrefs: Vec<&[i32]> = vis.iter().map(|v| v.as_slice()).collect();
            engine.forward_cb_step_metal(
                &specs,
                &vrefs,
                true,
                8,
                if is_last {
                    HeadEvalMode::Full248K
                } else {
                    HeadEvalMode::SkipLogits
                },
            );
            pos = end;
        }
        let fork_tok_b = engine.verify_slot_argmax(last_chunk_len - 1, last_chunk_len);
        let fork_logit_b = DECODE_ACT_LAYOUT
            .logits_out
            .row_slice(&engine.act_arena, last_chunk_len - 1)[fork_tok_b as usize];
        let fork_err = (ref_logit_b - fork_logit_b).abs();
        eprintln!(
            "[CB SHARED-PREFIX FORK PARITY] shared={shared_len}/{} tok: ref_tok={ref_tok_b} fork_tok={fork_tok_b} logit_err={fork_err:.6}",
            p_b.len()
        );
        assert_eq!(fork_tok_b, ref_tok_b);
        assert!(fork_err < 0.05, "CB fork logit drift too large: {fork_err:.6}");
    }

    #[test]
    fn test_continuous_batch_high_tier_m12_and_m17_exact_parity() {
        let _guard = CB_REAL_ENGINE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let shard1 = Path::new("models/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf");
        let shard2 = Path::new("models/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00002-of-00002.gguf");
        let q4exp = Path::new("models/Qwen4-35B-A3B-GSQ-RCO-Q3_K.q4exp");
        let tok_path = Path::new("models/tokenizer/tiktoken.model");
        if !shard1.is_file() || !q4exp.is_file() || !tok_path.is_file() {
            eprintln!("[SKIP] test_continuous_batch_high_tier_m12_and_m17_exact_parity: real model files absent");
            return;
        }

        // Load with explicit `cb_max_slots = Some(17)` -> allocates `ring_slots = 18` + `17`-row LM Head tail!
        // Exercises BOTH `M = 12` (`tile_m16` `simdgroup_half8x8`) AND `M = 17` (`steel32x64` + `fa4_qsa_gqa8` + `ring_slot = 16`!)
        let mut overrides = RamOverrides::default();
        overrides.verify_top_k = 8;
        overrides.drafter_mode = DrafterMode::Mtp;
        overrides.cb_max_slots = Some(17);
        let mut engine = Qwen4RealEngine::load_with_budget(
            shard1,
            shard2,
            q4exp,
            tok_path,
            RamBudgetSpec::Auto,
            overrides,
        )
        .expect("load Qwen4RealEngine (17-slot CB)");
        assert_eq!(engine.cb_max_slots, 17);
        assert_eq!(engine.ring_slots, 18);

        let base_prompts = [
            "The capital of France is",
            "fn binary_search(arr: &[i32], target: i32) -> Option<usize>",
            "2 + 2 equals",
            "Rust ownership rules guarantee memory safety because",
        ];
        // Build 17 sequences cycling the 4 distinct prompts (placed in ring slots 0..17, including slot 16 >= 16!).
        let prompts: Vec<Vec<u32>> = (0..17)
            .map(|i| engine.tokenizer.encode_ordinary(base_prompts[i % base_prompts.len()]))
            .collect();

        // 1) Reference single-sequence exact Top-8 for the 4 unique prompts (prefill + 2 decode steps).
        let mut ref_toks: Vec<[u32; 3]> = Vec::new();
        let mut ref_logits: Vec<[f32; 3]> = Vec::new();
        for p in &prompts[..4] {
            engine.reset_state();
            let mut pos = 0usize;
            while pos < p.len() {
                let end = (pos + MAX_BATCH).min(p.len());
                let is_last = end == p.len();
                engine.forward_verify_batch_metal_with_mode(
                    &p[pos..end],
                    8,
                    TreeRingSchedule::linear(),
                    if is_last { HeadEvalMode::Full248K } else { HeadEvalMode::SkipLogits },
                );
                engine.commit_accepted_tokens(&p[pos..end], end - pos);
                pos = end;
            }
            let last_idx = (p.len() - 1) % MAX_BATCH;
            let t0 = engine.verify_slot_argmax(last_idx, last_idx + 1);
            let l0 = DECODE_ACT_LAYOUT.logits_out.row_slice(&engine.act_arena, last_idx)[t0 as usize];

            engine.forward_verify_batch_metal_with_mode(&[t0], 8, TreeRingSchedule::linear(), HeadEvalMode::Full248K);
            engine.commit_accepted_tokens(&[t0], 1);
            let t1 = engine.verify_slot_argmax(0, 1);
            let l1 = DECODE_ACT_LAYOUT.logits_out.row_slice(&engine.act_arena, 0)[t1 as usize];

            engine.forward_verify_batch_metal_with_mode(&[t1], 8, TreeRingSchedule::linear(), HeadEvalMode::Full248K);
            engine.commit_accepted_tokens(&[t1], 1);
            let t2 = engine.verify_slot_argmax(0, 1);
            let l2 = DECODE_ACT_LAYOUT.logits_out.row_slice(&engine.act_arena, 0)[t2 as usize];

            ref_toks.push([t0, t1, t2]);
            ref_logits.push([l0, l1, l2]);
        }

        // 2) Prefill all 17 sequences into ring slots 0..17 (`slot 16` tests `>= 16` pointer addressing!)
        engine.reset_state();
        let mut kv_pool = CbKvPagePool::new(engine.kv_slab.hot_ram_pages);
        let mut owned_pages: Vec<Vec<u16>> = Vec::with_capacity(17);
        let mut seq_tokens: Vec<Vec<u32>> = Vec::with_capacity(17);
        let mut next_toks: Vec<u32> = Vec::with_capacity(17);

        for si in 0..17 {
            engine.zero_ring_slot(si);
            let p = &prompts[si];
            let need_pg = (p.len() + 4).div_ceil(KV_PAGE_TOKENS);
            let pgs = kv_pool.alloc_pages(need_pg).expect("alloc KV pages");
            let mut pos = 0usize;
            let mut last_len = 0usize;
            while pos < p.len() {
                let end = (pos + MAX_BATCH).min(p.len());
                let is_last = end == p.len();
                last_len = end - pos;
                let mut specs = Vec::with_capacity(last_len);
                let mut vis = Vec::with_capacity(last_len);
                for q in pos..end {
                    specs.push(CbTokenSpec {
                        token_id: p[q],
                        ring_slot: si as u8,
                        rope_pos: q as u32,
                        phys_tok: CbKvPagePool::phys_tok_at(&pgs, q),
                        prev_tok_m2: if q >= 2 { p[q - 2] } else { u32::MAX },
                        prev_tok_m1: if q >= 1 { p[q - 1] } else { u32::MAX },
                    });
                    let mut v = Vec::new();
                    CbKvPagePool::fill_visible_phys(&pgs, q, &mut v);
                    vis.push(v);
                }
                let vrefs: Vec<&[i32]> = vis.iter().map(|v| v.as_slice()).collect();
                engine.forward_cb_step_metal(
                    &specs,
                    &vrefs,
                    true,
                    8,
                    if is_last { HeadEvalMode::Full248K } else { HeadEvalMode::SkipLogits },
                );
                pos = end;
            }
            let t0 = engine.cb_slot_argmax(last_len - 1);
            assert_eq!(t0, ref_toks[si % 4][0], "prefill slot {si} mismatch");
            owned_pages.push(pgs);
            seq_tokens.push(p.clone());
            next_toks.push(t0);
        }

        // 3) Step 1: Run `M = 17` (`steel32x64` + `fa4_qsa_gqa8` + `PrefillMoeB64` + 1-sweep 17x Full-248K LM Head!)
        {
            let mut specs = Vec::with_capacity(17);
            let mut vis = Vec::with_capacity(17);
            for si in 0..17 {
                let p = seq_tokens[si].len();
                let tok = next_toks[si];
                specs.push(CbTokenSpec {
                    token_id: tok,
                    ring_slot: si as u8,
                    rope_pos: p as u32,
                    phys_tok: CbKvPagePool::phys_tok_at(&owned_pages[si], p),
                    prev_tok_m2: if p >= 2 { seq_tokens[si][p - 2] } else { u32::MAX },
                    prev_tok_m1: if p >= 1 { seq_tokens[si][p - 1] } else { u32::MAX },
                });
                let mut v = Vec::new();
                CbKvPagePool::fill_visible_phys(&owned_pages[si], p, &mut v);
                vis.push(v);
                seq_tokens[si].push(tok);
            }
            let vrefs: Vec<&[i32]> = vis.iter().map(|v| v.as_slice()).collect();
            engine.forward_cb_step_metal(&specs, &vrefs, false, 8, HeadEvalMode::Full248K);

            let mut max_err_17 = 0.0f32;
            for si in 0..17 {
                let t1 = engine.cb_slot_argmax(si);
                let l1 = engine.cb_slot_logit(si, t1);
                let err = (l1 - ref_logits[si % 4][1]).abs();
                max_err_17 = max_err_17.max(err);
                assert_eq!(
                    t1,
                    ref_toks[si % 4][1],
                    "CB M=17 slot {si} step 1 mismatch: got {t1} ({l1:.3}) vs ref {} ({:.3})",
                    ref_toks[si % 4][1],
                    ref_logits[si % 4][1]
                );
                next_toks[si] = t1;
            }
            eprintln!("[CB HIGH-TIER M=17 (steel32x64 + fa4_gqa8)] 17/17 Top-1 EXACT MATCH! max_top_logit_err={max_err_17:.6}");
            assert!(max_err_17 < 0.10, "CB M=17 logit drift too large: {max_err_17:.6}");
        }

        // 4) Step 2: Run `M = 12` (`tile_m16` `simdgroup_half8x8` + `PrefillMoeB64` on slots 5..17, testing high slot IDs!)
        {
            let active_slots: Vec<usize> = (5..17).collect();
            let mut specs = Vec::with_capacity(12);
            let mut vis = Vec::with_capacity(12);
            for &si in &active_slots {
                let p = seq_tokens[si].len();
                let tok = next_toks[si];
                specs.push(CbTokenSpec {
                    token_id: tok,
                    ring_slot: si as u8,
                    rope_pos: p as u32,
                    phys_tok: CbKvPagePool::phys_tok_at(&owned_pages[si], p),
                    prev_tok_m2: if p >= 2 { seq_tokens[si][p - 2] } else { u32::MAX },
                    prev_tok_m1: if p >= 1 { seq_tokens[si][p - 1] } else { u32::MAX },
                });
                let mut v = Vec::new();
                CbKvPagePool::fill_visible_phys(&owned_pages[si], p, &mut v);
                vis.push(v);
                seq_tokens[si].push(tok);
            }
            let vrefs: Vec<&[i32]> = vis.iter().map(|v| v.as_slice()).collect();
            engine.forward_cb_step_metal(&specs, &vrefs, false, 8, HeadEvalMode::Full248K);

            let mut max_err_12 = 0.0f32;
            for (slot_t, &si) in active_slots.iter().enumerate() {
                let t2 = engine.cb_slot_argmax(slot_t);
                let l2 = engine.cb_slot_logit(slot_t, t2);
                let err = (l2 - ref_logits[si % 4][2]).abs();
                max_err_12 = max_err_12.max(err);
                assert_eq!(
                    t2,
                    ref_toks[si % 4][2],
                    "CB M=12 slot {si} (batch idx {slot_t}) step 2 mismatch: got {t2} ({l2:.3}) vs ref {} ({:.3})",
                    ref_toks[si % 4][2],
                    ref_logits[si % 4][2]
                );
            }
            eprintln!("[CB HIGH-TIER M=12 (tile_m16 + slots 5..17)] 12/12 Top-1 EXACT MATCH! max_top_logit_err={max_err_12:.6}");
            // 2 chained 40-layer FP16 `simdgroup_half8x8` steps (`80` layers vs FP32 single-seq ref): ~0.16 on logit ~22 (< 0.8%).
            assert!(max_err_12 < 0.25, "CB M=12 logit drift too large: {max_err_12:.6}");
        }
    }
}
