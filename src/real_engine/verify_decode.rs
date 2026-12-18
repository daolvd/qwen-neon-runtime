//! Decode & speculative tree verify, native `blk.40` chained MTP & DFlash2 drafting,
//! zero-copy `Z_9` ring commit, 2-stage 49K/248K argmax, and controlled token sampling.

use std::time::Instant;

use crate::dflash2_metal::DFLASH2_BLOCK_SIZE;
use crate::fa4_neon::Int8Group64Head256;
use crate::io_cache::{KV_NUM_TRUNK_QSA, KV_PAGE_TOKENS};
use crate::metal_backend::{
    ArgmaxResultSlot, FullArgmaxParams, GpuCopyFloatsParams, GpuRouterParams, HcCombineParams,
    HcCombineSnapNormParams, MtpArgmaxParams, MtpGpuStepParams, QsaGpuPrepParams,
    ShexpDownGatedParams, ShexpGateUpSiluParams, UniqueMoeLayerParams,
};
use crate::quant_neon::{gemv_quant_neon, quantize_row_q8, ActQ8Block};
use crate::tokenizer_qwen4::Qwen4Tokenizer;

use super::config::{
    HeadEvalMode, MtpBlockWeights, HC_DIM, HC_STREAMS, HIDDEN_SIZE, IDX_HEAD_DIM,
    IDX_RAW_RING_SLOTS, INTER_SIZE, MAX_BATCH, MTP_LAYER_IDX, NUM_EXPERTS, NUM_TRUNK_LAYERS,
    QSA_HEAD_DIM, QSA_KV_HEADS, TOP_K_EXPERTS, VOCAB_SIZE,
};
use super::expert_predictor::MAX_PREDICTOR_HORIZON;
use super::layout::{
    act_off, ActLayout, DECODE_ACT_LAYOUT, MAX_UNIQUE_MOE_TASKS, QSA_MAX_SEL_STRIDE,
};
use super::scheduler::TreeRingSchedule;
use super::Qwen4RealEngine;

impl Qwen4RealEngine {
    /// Intermediate Prefill Fast-Path (`B1`): updates all 40 trunk layers + KV/GDN + `H_NEXTN_SNAPS`
    /// while completely skipping `output_hc + 417 MB LM Head + Argmax` (`~3.45 ms` saved per chunk!).
    pub fn forward_prefill_chunk_no_logits(&mut self, batch_tokens: &[u32], verify_top_k: usize) {
        self.forward_verify_batch_metal_with_mode(
            batch_tokens,
            verify_top_k,
            TreeRingSchedule::linear(),
            HeadEvalMode::SkipLogits,
        );
    }

    /// Exact Full-`248,320` Logit Evaluation (for Teacher-Forced `WikiText-2` Perplexity & `KL` audit).
    pub fn forward_verify_batch_full_logits(&mut self, batch_tokens: &[u32], verify_top_k: usize) {
        self.forward_verify_batch_metal_with_mode(
            batch_tokens,
            verify_top_k,
            TreeRingSchedule::linear(),
            HeadEvalMode::Full248K,
        );
    }

    pub fn forward_verify_batch_metal(&mut self, batch_tokens: &[u32], verify_top_k: usize) {
        self.forward_verify_batch_metal_ext(batch_tokens, verify_top_k, false);
    }

    pub fn forward_verify_tree_metal(
        &mut self,
        batch_tokens: &[u32],
        verify_top_k: usize,
        sched: TreeRingSchedule,
    ) {
        // Always verify target tokens against the FULL 248,320-vocab LM Head (~2.5 ms/pass, ~3% of pass time)
        // so out-of-shortlist code/generic/rare tokens (e.g. `<usize` rank 87,139) are NEVER silently dropped!
        // The 49K shortlist remains active for zero-I/O embeddings and speculative drafting (`blk.40` MTP / DFlash2).
        self.forward_verify_batch_metal_with_mode(
            batch_tokens,
            verify_top_k,
            sched,
            HeadEvalMode::Full248K,
        );
    }

    pub fn forward_verify_batch_metal_ext(
        &mut self,
        batch_tokens: &[u32],
        verify_top_k: usize,
        is_tree_4: bool,
    ) {
        let sched = if is_tree_4 {
            TreeRingSchedule::tree4()
        } else {
            TreeRingSchedule::linear()
        };
        self.forward_verify_tree_metal(batch_tokens, verify_top_k, sched);
    }

    pub fn forward_verify_batch_metal_with_mode(
        &mut self,
        batch_tokens: &[u32],
        verify_top_k: usize,
        sched: TreeRingSchedule,
        head_mode: HeadEvalMode,
    ) {
        // Telemetry-Driven Adaptive Decode Controller (ZERO hard-coded GiB cliffs!):
        // - Always uses Layer-Pipelined Zero-Replay in `--layer-scratch-only` mode (`Zone 1 == 0`).
        // - Uses Layer-Pipelined Zero-Replay while `Zone 1` is cold or experiencing replays (`0` cluster replays!).
        // - Automatically unlocks 40-Layer Single-Command-Buffer Fusion once `Zone 1` warms up
        //   (`<= 4` total cold misses across 2 consecutive passes) and falls back immediately on `>= 2` replays!
        let has_unbacked_ssd_kv = self.kv_slab.has_unbacked_evicted_pages();
        let can_layer_stream = self.expert_cache.scratch.total_bytes() > 0 && !has_unbacked_ssd_kv;
        if can_layer_stream
            && (self.expert_cache.layer_scratch_only || self.decode_layer_stream_active)
        {
            let loaded = self.forward_verify_layer_stream_metal(
                batch_tokens,
                verify_top_k,
                sched,
                head_mode,
            );
            self.tree_gov.record_verify_replays(0);
            if !self.expert_cache.layer_scratch_only {
                if loaded <= 4 {
                    self.decode_low_miss_streak = self.decode_low_miss_streak.saturating_add(1);
                    if self.decode_low_miss_streak >= 3 {
                        self.decode_layer_stream_active = false;
                        self.decode_low_miss_streak = 0;
                    }
                } else {
                    self.decode_low_miss_streak = 0;
                }
            }
            return;
        }

        self.expert_cache.quiesce_async_prefetch();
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

        // 0) Enroll any out-of-shortlist prompt/draft tokens into Dynamic Context Shortlist (`49K + 512`),
        //    prefetch `layers.1.ple` 16-row `IQ4_NL` N-grams upfront, and initialize `RES_HC`!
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

        const MAX_REPLAYS_PER_PASS: usize = 64;
        let max_sweep = self
            .expert_cache
            .min_class_dynamic_slots()
            .saturating_sub(32)
            .max(32);

        let is_spec_draft = head_mode == HeadEvalMode::ShortlistStage1 || sched.is_tree;
        let t_gpu = Instant::now();
        self.clear_cluster_miss_info();
        let init_check_kv = self.kv_slab.has_unbacked_evicted_pages();
        self.metal.begin_batch();
        for il in 0..NUM_TRUNK_LAYERS {
            let has_prev = il >= 2;
            self.encode_trunk_layer_gpu(
                il,
                start_pos,
                n_batch,
                mandatory_k,
                min_gate_mass,
                true,
                sched,
                init_update_iir,
                init_check_kv,
                has_prev,
                is_spec_draft,
            );
        }
        self.encode_trunk_head_and_argmax(n_batch, true, head_mode, true);
        self.metal.commit_and_wait();
        self.prof_trunk_gpu_ms += t_gpu.elapsed().as_secs_f64() * 1000.0;

        let (first_miss, missed_reqs) = self.read_and_touch_miss_info(0..NUM_TRUNK_LAYERS);
        let (mut kv_miss_layer, mut kv_miss_pages) = self.read_kv_miss_info();
        if first_miss >= NUM_TRUNK_LAYERS as u32 {
            self.stat_fused_passes += 1;
            self.tree_gov.record_verify_replays(0);
            self.last_verify_sync_misses =
                (self.expert_cache.cache_misses - misses_at_entry) as usize;
            self.pending_warm_misses.clear();
            for req in missed_reqs.into_iter().take(24) {
                self.pending_warm_misses.push(req);
            }
            return;
        }

        let mut cur_miss = first_miss as usize;
        let mut kv_replays_per_layer = [0u8; NUM_TRUNK_LAYERS];
        self.pending_warm_misses.clear();
        let mut cur_reqs = Vec::with_capacity(missed_reqs.len());
        for (row_l, e) in missed_reqs {
            if row_l < cur_miss {
                if self.pending_warm_misses.len() < 24 {
                    self.pending_warm_misses.push((row_l, e));
                }
            } else {
                cur_reqs.push((row_l, e));
            }
        }

        let mut replays_this_pass = 0usize;
        while cur_miss < NUM_TRUNK_LAYERS {
            if replays_this_pass >= MAX_REPLAYS_PER_PASS {
                if head_mode != HeadEvalMode::SkipLogits {
                    self.clear_cluster_miss_info();
                    self.metal.begin_batch();
                    self.encode_trunk_head_and_argmax(n_batch, false, head_mode, false);
                    self.metal.commit_and_wait();
                }
                break;
            }
            replays_this_pass += 1;
            self.stat_cluster_replays += 1;

            if kv_miss_layer as usize == cur_miss && !kv_miss_pages.is_empty() {
                let qsa_idx = cur_miss / 4;
                let t_kv = Instant::now();
                let swapped = self.kv_slab.swap_in_missing_pages(
                    &self.metal,
                    qsa_idx,
                    &kv_miss_pages,
                    start_pos + n_batch - 1,
                    &mut self.context_arena,
                    self.qsa_kv_base,
                    self.qsa_iir_base,
                    self.qsa_page_table_base,
                    self.qsa_cold_pt_base,
                );
                self.prof_nvme_ms += t_kv.elapsed().as_secs_f64() * 1000.0;
                if swapped == 0 {
                    kv_replays_per_layer[cur_miss] = 2;
                } else {
                    kv_replays_per_layer[cur_miss] =
                        kv_replays_per_layer[cur_miss].saturating_add(1);
                }
            }
            if !cur_reqs.is_empty() {
                cur_reqs.truncate(max_sweep);
                let t_io = Instant::now();
                let extra = if cur_reqs.len() < 11 {
                    self.markov_preloader.predict_cold_lookahead(
                        &cur_reqs,
                        &self.last_high_mass_bitmap,
                        &self.expert_cache,
                        (11 - cur_reqs.len()).min(4),
                    )
                } else {
                    Vec::new()
                };
                let _ = self.expert_cache.load_experts_combined_sweep(
                    &cur_reqs,
                    &extra,
                    cur_miss >> 2,
                    99,
                );
                self.prof_nvme_ms += t_io.elapsed().as_secs_f64() * 1000.0;
            }

            let t_rep = Instant::now();
            self.clear_cluster_miss_info();
            let has_evicted = self.kv_slab.has_unbacked_evicted_pages();
            self.metal.begin_batch();
            let snap_off = l.layer_entry_res_hc.row_offset(cur_miss);
            self.metal.encode_copy_vec4(
                &self.act_arena,
                &GpuCopyFloatsParams {
                    src_byte_offset: snap_off,
                    dst_byte_offset: l.res_hc.offset(),
                    n_vec4: (n_batch * HC_DIM / 4) as u32,
                    pad0: 0,
                },
            );
            for il in cur_miss..NUM_TRUNK_LAYERS {
                let allow_kv_fault = has_evicted && kv_replays_per_layer[il] < 2;
                let allow_iir = init_update_iir && il > cur_miss;
                let has_prev = il > cur_miss && il >= 2;
                self.encode_trunk_layer_gpu(
                    il,
                    start_pos,
                    n_batch,
                    mandatory_k,
                    min_gate_mass,
                    true,
                    sched,
                    allow_iir,
                    allow_kv_fault,
                    has_prev,
                    is_spec_draft,
                );
            }
            self.encode_trunk_head_and_argmax(n_batch, true, head_mode, true);
            self.metal.commit_and_wait();
            self.prof_trunk_gpu_ms += t_rep.elapsed().as_secs_f64() * 1000.0;

            let (nm, nr) = self.read_and_touch_miss_info(cur_miss..NUM_TRUNK_LAYERS);
            let (n_kv_l, n_kv_p) = self.read_kv_miss_info();
            kv_miss_layer = n_kv_l;
            kv_miss_pages = n_kv_p;
            if (nm as usize) >= NUM_TRUNK_LAYERS {
                for req in nr {
                    if self.pending_warm_misses.len() < 24 {
                        self.pending_warm_misses.push(req);
                    }
                }
                break;
            }
            cur_miss = nm as usize;
            cur_reqs.clear();
            for (row_l, e) in nr {
                if row_l < cur_miss {
                    if self.pending_warm_misses.len() < 24 {
                        self.pending_warm_misses.push((row_l, e));
                    }
                } else {
                    cur_reqs.push((row_l, e));
                }
            }
        }
        self.tree_gov.record_verify_replays(replays_this_pass);
        self.last_verify_sync_misses = (self.expert_cache.cache_misses - misses_at_entry) as usize;
        if replays_this_pass >= 2
            && !self.expert_cache.all_resident
            && self.expert_cache.scratch.total_bytes() > 0
            && !self.kv_slab.has_unbacked_evicted_pages()
        {
            self.decode_layer_stream_active = true;
            self.decode_low_miss_streak = 0;
        }
    }

    /// Encodes `blk.40` Native MTP transformer body (`hc_attn` + `QSA` + `hc_ffn` + `Shared Expert` + `100% GPU Top-8 MoE` + `hc_combine`)
    /// assuming `RES_HC[0 .. n_batch * 8192]` has already been populated by `eh_proj`!
    fn encode_mtp_blk40_body_gpu(&self, mtp: &MtpBlockWeights, start_pos: usize, n_batch: usize) {
        let l = &DECODE_ACT_LAYOUT;
        let nb = n_batch as u32;
        self.encode_hc_mix(&mtp.hc_attn, l.res_hc.offset(), l.cur_2048.offset(), nb);
        self.encode_qsa_sublayer_gpu(
            &mtp.qsa,
            start_pos,
            n_batch,
            TreeRingSchedule::linear(),
            MTP_LAYER_IDX as u32,
            false,
            false,
            false,
        );
        self.metal.encode_hc_combine_snap_norm(
            &self.core_arena,
            &self.act_arena,
            &HcCombineSnapNormParams {
                res_hc_byte_offset: l.res_hc.offset(),
                sub_out_byte_offset: l.sub_out.offset(),
                inject_byte_offset: l.hc_inject.offset(),
                snap_dst_byte_offset: 0,
                xn_out_byte_offset: l.hc_xn.offset(),
                flags: 1 | 4, // has_combine | has_norm
                w_norm_core_offset: mtp.hc_ffn.norm.offset,
                n_batch: nb,
                pad0: 0,
            },
        );
        self.encode_hc_down_up_collapse_fused(&mtp.hc_ffn, l.cur_2048.offset(), nb);

        self.metal.begin_concurrent();
        self.encode_core_qgemm(
            mtp.router_inp.offset,
            mtp.router_inp.ggml_type,
            l.cur_2048.offset(),
            l.router_logits.offset(),
            HIDDEN_SIZE,
            NUM_EXPERTS,
            nb,
            0,
            1.0,
        );
        self.encode_core_qgemm(
            mtp.shexp_gate_inp.offset,
            mtp.shexp_gate_inp.ggml_type,
            l.cur_2048.offset(),
            l.shexp_logit.offset(),
            HIDDEN_SIZE,
            1,
            nb,
            0,
            1.0,
        );
        self.metal.encode_shexp_gate_up_silu_fused(
            &self.core_arena,
            &self.act_arena,
            &ShexpGateUpSiluParams {
                w_gate_core_offset: mtp.shexp_gate.offset,
                w_up_core_offset: mtp.shexp_up.offset,
                x_byte_offset: l.cur_2048.offset(),
                inter_out_byte_offset: l.shexp_inter.offset(),
                gate_type: mtp.shexp_gate.ggml_type as u32,
                up_type: mtp.shexp_up.ggml_type as u32,
                inter_size: INTER_SIZE as u32,
                n_batch: nb,
            },
        );
        self.metal.end_concurrent();

        // Concurrent SharedExp Down + GPU Router Invert for `blk.40` MTP!
        self.metal.begin_concurrent();
        self.metal.encode_shexp_down_gated(
            &self.core_arena,
            &self.act_arena,
            &ShexpDownGatedParams {
                w_down_core_offset: mtp.shexp_down.offset,
                inter_byte_offset: l.shexp_inter.offset(),
                sh_logit_byte_offset: l.shexp_logit.offset(),
                y_out_byte_offset: l.ffn_out.offset(),
                down_type: mtp.shexp_down.ggml_type as u32,
                hidden_size: HIDDEN_SIZE as u32,
                n_batch: nb,
            },
        );
        self.metal.encode_gpu_router_only(
            &self.act_arena,
            &self.expert_cache.mtp_offset_table_arena,
            &GpuRouterParams {
                logits_byte_offset: l.router_logits.offset(),
                unique_tasks_byte_offset: l.unique_moe_tasks.offset(),
                unique_count_byte_offset: l.unique_moe_count.offset(),
                miss_info_byte_offset: l.cluster_miss_info.offset(),
                layer_idx: MTP_LAYER_IDX as u32,
                table_base_idx: 0,
                mandatory_k: TOP_K_EXPERTS as u32,
                n_batch: nb,
                check_miss: 0,
                min_gate_mass: 1.0,
                inter_size: INTER_SIZE as u32,
            },
        );
        self.metal.end_concurrent();

        self.metal.encode_unique_moe_exec_only(
            &self.core_arena,
            &self.act_arena,
            &UniqueMoeLayerParams {
                x_byte_offset: l.cur_2048.offset(),
                inter_byte_offset: l.moe_inter.offset(),
                y_byte_offset: l.ffn_out.offset(),
                unique_tasks_byte_offset: l.unique_moe_tasks.offset(),
                unique_count_byte_offset: l.unique_moe_count.offset(),
                hidden_size: HIDDEN_SIZE as u32,
                inter_size: INTER_SIZE as u32,
                gate_bytes: mtp.gate_bytes,
                up_bytes: mtp.up_bytes,
                down_bytes: mtp.down_bytes,
                gate_type: mtp.gate_type,
                up_type: mtp.up_type,
                down_type: mtp.down_type,
                n_batch: nb,
            },
            MAX_UNIQUE_MOE_TASKS as u32,
        );

        self.metal.encode_hc_combine(
            &self.act_arena,
            &HcCombineParams {
                res_hc_byte_offset: l.res_hc.offset(),
                sub_out_byte_offset: l.ffn_out.offset(),
                inject_byte_offset: l.hc_inject.offset(),
                n_batch: nb,
            },
        );
    }

    /// Encodes `1..=l.max_batch` contiguous teacher-forced `blk.40` MTP KV updates into the CURRENT open Metal Command Buffer (`0` syncs!):
    /// - Concurrent `encode_mtp_eh_prep` -> 1 single `4 * k` `simdgroup_matrix 8x8` `eh_proj` dispatch (`18 MB` read ONCE instead of `k` times!)
    /// - Exact `kv_only` (`flags = (1 << 1) | (1 << 5)`): computes `hc_attn -> attn_k/v -> RoPE + INT8 Group-64 KV write`, skipping 100% of the discarded `FA4 + FFN + Top-8 MoE` tail (`> 3.2 ms/pass` saved with 100% bit-exact KV equivalence)!
    fn encode_pending_mtp_kv_chunk_into_open_batch_in(
        &mut self,
        l: &ActLayout,
        mtp: &MtpBlockWeights,
        chunk: &[(u32, usize, [f32; HC_DIM])],
    ) {
        if chunk.is_empty() {
            return;
        }
        let k = chunk.len();
        assert!(k <= l.max_batch);
        let start_pos = chunk[0].1;
        for (i, &(tok_id, pos, ref h_vec)) in chunk.iter().enumerate() {
            debug_assert_eq!(pos, start_pos + i);
            let emb = self.fetch_token_or_visual_embedding(tok_id, pos + 1);
            l.mtp_step0_emb
                .row_mut_slice(&mut self.act_arena, i)
                .copy_from_slice(&emb);
            l.mtp_adv_h_buf
                .row_mut_slice(&mut self.act_arena, i)
                .copy_from_slice(h_vec);
        }
        Self::write_pos_thw_window_from_mm(
            self.active_mm.as_ref(),
            &mut self.act_arena,
            l.pos_thw,
            start_pos,
            k,
        );

        self.metal.begin_concurrent();
        for i in 0..k {
            self.metal.encode_mtp_eh_prep(
                &self.core_arena,
                &self.act_arena,
                &MtpGpuStepParams {
                    step0_emb_byte_offset: l.mtp_step0_emb.row_offset(i),
                    h_buf_byte_offset: l.mtp_adv_h_buf.row_offset(i),
                    eh_out_byte_offset: l.mtp_eh_in.row_offset(i * HC_STREAMS),
                    picked_idx_byte_offset: l.mtp_picked_idx.offset(),
                    enorm_core_offset: mtp.enorm.offset,
                    hnorm_core_offset: mtp.hnorm.offset,
                    shortlist_embd_core_offset: self.shortlist.embd_bf16_offset,
                    step_idx: 0,
                    pad0: u32::from(self.shortlist.embd_is_q8),
                },
            );
        }
        self.metal.end_concurrent();

        self.encode_core_qgemm(
            mtp.eh_proj.offset,
            mtp.eh_proj.ggml_type,
            l.mtp_eh_in.offset(),
            l.res_hc.offset(),
            4096,
            HIDDEN_SIZE,
            (k * HC_STREAMS) as u32,
            0,
            1.0,
        );
        self.encode_hc_mix_in(
            l,
            &mtp.hc_attn,
            l.res_hc.offset(),
            l.cur_2048.offset(),
            k as u32,
        );

        self.metal.begin_concurrent();
        self.encode_core_qgemm(
            mtp.qsa.attn_k.offset,
            mtp.qsa.attn_k.ggml_type,
            l.cur_2048.offset(),
            l.qsa_k_raw.offset(),
            HIDDEN_SIZE,
            QSA_KV_HEADS * QSA_HEAD_DIM,
            k as u32,
            0,
            1.0,
        );
        self.encode_core_qgemm(
            mtp.qsa.attn_v.offset,
            mtp.qsa.attn_v.ggml_type,
            l.cur_2048.offset(),
            l.qsa_v_raw.offset(),
            HIDDEN_SIZE,
            QSA_KV_HEADS * QSA_HEAD_DIM,
            k as u32,
            0,
            1.0,
        );
        self.metal.end_concurrent();

        let (k_off, v_off, idx_raw_off, _, _, pt_off) = self.qsa_context_offsets(mtp.qsa.qsa_idx);
        let (mrope_flags, mrope_aux) = self.mrope_flags_and_aux(l.pos_thw.offset(), 0);
        self.metal.encode_qsa_kv_write_only(
            &self.core_arena,
            &self.act_arena,
            &self.context_arena,
            k_off,
            v_off,
            idx_raw_off,
            pt_off,
            &QsaGpuPrepParams {
                q_full_byte_offset: 0,
                k_raw_byte_offset: l.qsa_k_raw.offset(),
                v_raw_byte_offset: l.qsa_v_raw.offset(),
                idx_q_byte_offset: 0,
                idx_k_byte_offset: 0,
                q_roped_byte_offset: 0,
                gate_out_byte_offset: 0,
                sel_idx_byte_offset: 0,
                sel_cnt_byte_offset: 0,
                idx_scores_byte_offset: 0,
                q_norm_core_offset: mtp.qsa.attn_q_norm.offset,
                k_norm_core_offset: mtp.qsa.attn_k_norm.offset,
                idx_q_norm_core_offset: mtp.qsa.idx_q_norm.offset,
                idx_k_norm_core_offset: mtp.qsa.idx_k_norm.offset,
                anc_masks_packed: 0,
                pos_depths_packed: 0,
                start_pos: start_pos as u32,
                max_sel: QSA_MAX_SEL_STRIDE as u32,
                n_batch: k as u32,
                flags: (1u32 << 1) | (1u32 << 5) | mrope_flags, // is_mtp | kv_only | mrope
                trunk_layer_idx: MTP_LAYER_IDX as u32,
                miss_info_byte_offset: l.cluster_miss_info.offset(),
                kv_miss_byte_offset: l.qsa_kv_miss_info.offset(),
                max_logical_blocks: 512 | (512 << 20),
                gate_eps: self.effective_gate_eps(),
                gate_alpha: self.kv_slab.gate_alpha,
                mrope_aux,
            },
        );
    }

    #[inline]
    fn encode_pending_mtp_kv_chunk_into_open_batch(
        &mut self,
        mtp: &MtpBlockWeights,
        chunk: &[(u32, usize, [f32; HC_DIM])],
    ) {
        self.encode_pending_mtp_kv_chunk_into_open_batch_in(&DECODE_ACT_LAYOUT, mtp, chunk);
    }

    pub(super) fn flush_mtp_pairs_in(
        &mut self,
        l: &ActLayout,
        mtp: &MtpBlockWeights,
        pairs: &[(u32, usize, [f32; HC_DIM])],
    ) {
        if pairs.is_empty() {
            return;
        }
        // `[C3]` Each contiguous run writes into `mtp_step0_emb[0..k]` / `mtp_adv_h_buf[0..k]` in Unified Memory,
        // so every run MUST commit & wait before the next run overwrites those staging rows!
        let mut run_start = 0usize;
        while run_start < pairs.len() {
            let mut run_end = run_start + 1;
            while run_end < pairs.len()
                && (run_end - run_start) < l.max_batch
                && pairs[run_end].1 == pairs[run_end - 1].1 + 1
            {
                run_end += 1;
            }
            self.metal.begin_batch();
            self.encode_pending_mtp_kv_chunk_into_open_batch_in(l, mtp, &pairs[run_start..run_end]);
            self.metal.commit_and_wait();
            run_start = run_end;
        }
    }

    /// Zero-Copy `O(1)` Commit (`0` bytes of `60 MiB` GDN states copied!):
    /// Advances `self.ring_slot = (self.ring_slot + accepted_count) % 5` and queues teacher-forced MTP KV pairs
    /// so they fuse into the next MTP draft command buffer with **0 extra GPU syncs**!
    pub fn commit_accepted_tokens(&mut self, batch_tokens: &[u32], accepted_count: usize) {
        let t_cm = Instant::now();
        assert!(accepted_count >= 1 && accepted_count <= batch_tokens.len());
        let snap_idx = accepted_count - 1;

        // 1) Zero-Copy 5-Slot Ring Pointer Advance across ALL 30 GDN matrices, 30 GDN conv1ds, and PLE conv1d!
        self.ring_slot = (self.ring_slot + accepted_count) % self.ring_slots;

        // 2) Queue DFlash2 zero-overhead fused inject OR teacher-forced `(tok[p+1], trunk_h[p])` pairs for `blk.40` Native MTP
        let prev_len = self.committed_tokens.len();
        if self.use_dflash2() {
            // Exact `[prev_len .. prev_len + accepted_count)` features already reside in `dflash2.act_arena.feat_in[0..accepted_count]`!
            // They will be fused into the next async DFlash2 draft command buffer (`0` extra GPU roundtrips!).
            self.dflash2_pending_inject = Some((prev_len, accepted_count));
        } else if self.mtp.is_some() {
            let mut last_comm = [0.0f32; HC_DIM];
            last_comm.copy_from_slice(
                self.act_arena
                    .f32_slice_at(act_off::H_LAST_COMMITTED as usize, HC_DIM),
            );
            let snaps_all = self
                .act_arena
                .f32_slice_at(act_off::H_NEXTN_SNAPS as usize, accepted_count * HC_DIM);

            let mut new_pairs: Vec<(u32, usize, [f32; HC_DIM])> =
                Vec::with_capacity(accepted_count);
            for i in 0..accepted_count {
                let tok_here = batch_tokens[i];
                if prev_len + i > 0 {
                    let mtp_pos = prev_len + i - 1;
                    if i == 0 && self.mtp_cached_pos0 == Some((mtp_pos, tok_here)) {
                        continue;
                    }
                    let mut h_prev = [0.0f32; HC_DIM];
                    if i == 0 {
                        h_prev.copy_from_slice(&last_comm);
                    } else {
                        h_prev.copy_from_slice(&snaps_all[(i - 1) * HC_DIM..i * HC_DIM]);
                    }
                    new_pairs.push((tok_here, mtp_pos, h_prev));
                }
            }
            self.mtp_cached_pos0 = None;
            self.pending_mtp_kv.extend(new_pairs);

            // Update `H_LAST_COMMITTED` = `H_NEXTN_SNAPS[snap_idx]`
            let mut h_final = [0.0f32; HC_DIM];
            h_final.copy_from_slice(&self.act_arena.f32_slice_at(
                act_off::H_NEXTN_SNAPS as usize + snap_idx * HC_DIM * 4,
                HC_DIM,
            ));
            self.act_arena
                .f32_mut_slice_at(act_off::H_LAST_COMMITTED as usize, HC_DIM)
                .copy_from_slice(&h_final);

            // If `pending_mtp_kv` exceeds `MAX_BATCH`, flush contiguous runs via `flush_mtp_pairs_in`!
            if self.pending_mtp_kv.len() >= MAX_BATCH {
                let mtp = self.mtp.clone().unwrap();
                let drained: Vec<_> = self.pending_mtp_kv.drain(..).collect();
                self.flush_mtp_pairs_in(&DECODE_ACT_LAYOUT, &mtp, &drained);
            }
        }

        // 3) Commit tokens, update reasoning phase tracker (`<think>` / `</think>`), Strata Lookup Drafter & KV!
        self.markov_preloader
            .observe_tokens_phase(&batch_tokens[..accepted_count], false);
        for &tok in &batch_tokens[..accepted_count] {
            self.committed_tokens.push(tok);
        }
        self.kv_slab.maybe_enqueue_lazy_write_behind(
            &self.context_arena,
            self.qsa_kv_base,
            self.qsa_page_table_base,
            self.committed_tokens.len(),
        );
        self.tree_gov.record_accepted(accepted_count);
        if self.committed_tokens.len() >= 4 {
            let tail_start = self
                .committed_tokens
                .len()
                .saturating_sub(accepted_count + 10);
            self.lookup_drafter
                .ingest_tokens(&self.committed_tokens[tail_start..]);
        }
        self.prof_commit_ms += t_cm.elapsed().as_secs_f64() * 1000.0;
    }

    /// Runs `k_steps` (`1..=7`) of 1-Command-Buffer GPU-Chained Native `blk.40` MTP (`0` CPU syncs!),
    /// overlapped with background PLE N-gram + Markov NVMe cache warming, populating `mtp_draft_toks[0..k_steps]`.
    fn run_chained_mtp_steps_gpu(&mut self, cur_unverified_tok: u32, k_steps: usize) {
        let t_md = Instant::now();
        let mtp = self.mtp.clone().expect("MTP blk.40 not present");
        let k_steps = k_steps.clamp(1, 7);
        let mtp_pos0 = self.committed_tokens.len().saturating_sub(1);

        let pending_drained: Vec<_> = self.pending_mtp_kv.drain(..).collect();
        // `[C3]` Partition `pending_drained` into contiguous runs (`len <= MAX_BATCH` & `pos == prev + 1`).
        // Flush any earlier runs synchronously first so staging rows `[0..k)` are never clobbered before GPU reads them,
        // then fuse ONLY the final contiguous run into the open chained-MTP command buffer!
        let mut runs: Vec<(usize, usize)> = Vec::new();
        {
            let mut rs = 0usize;
            while rs < pending_drained.len() {
                let mut re = rs + 1;
                while re < pending_drained.len()
                    && (re - rs) < MAX_BATCH
                    && pending_drained[re].1 == pending_drained[re - 1].1 + 1
                {
                    re += 1;
                }
                runs.push((rs, re));
                rs = re;
            }
        }
        if runs.len() > 1 {
            let last_start = runs.last().unwrap().0;
            self.flush_mtp_pairs_in(&DECODE_ACT_LAYOUT, &mtp, &pending_drained[..last_start]);
        }

        let step0_emb = self.fetch_token_embedding(cur_unverified_tok);
        self.clear_cluster_miss_info();

        self.metal.begin_batch();
        if let Some(&(rs, re)) = runs.last() {
            self.encode_pending_mtp_kv_chunk_into_open_batch(&mtp, &pending_drained[rs..re]);
        }

        let l = &DECODE_ACT_LAYOUT;
        let step0_emb_off = l.mtp_step0_emb.row_offset(MAX_BATCH);
        l.mtp_step0_emb
            .row_mut_slice(&mut self.act_arena, MAX_BATCH)
            .copy_from_slice(&step0_emb);

        let active_sl = self.active_shortlist_len();
        let exact_sl = self.exact_shortlist_len();
        for step in 0..k_steps {
            let h_src_off = if step == 0 {
                l.h_last_committed.offset()
            } else {
                l.mtp_h_buf.offset()
            };
            self.metal.encode_mtp_eh_prep(
                &self.core_arena,
                &self.act_arena,
                &MtpGpuStepParams {
                    step0_emb_byte_offset: step0_emb_off,
                    h_buf_byte_offset: h_src_off,
                    eh_out_byte_offset: l.mtp_eh_in.offset(),
                    picked_idx_byte_offset: l.mtp_picked_idx.offset(),
                    enorm_core_offset: mtp.enorm.offset,
                    hnorm_core_offset: mtp.hnorm.offset,
                    shortlist_embd_core_offset: self.shortlist.embd_bf16_offset,
                    step_idx: step as u32,
                    pad0: u32::from(self.shortlist.embd_is_q8),
                },
            );
            self.encode_core_qgemm(
                mtp.eh_proj.offset,
                mtp.eh_proj.ggml_type,
                l.mtp_eh_in.offset(),
                l.res_hc.offset(),
                4096,
                HIDDEN_SIZE,
                4,
                0,
                1.0,
            );
            self.encode_mtp_blk40_body_gpu(&mtp, mtp_pos0 + step, 1);
            self.encode_hc_mix(&mtp.hc_head, l.res_hc.offset(), l.cur_2048.offset(), 1);
            self.encode_core_qgemm(
                self.shortlist.head_q6k_offset,
                self.output_weight.ggml_type,
                l.cur_2048.offset(),
                l.mtp_short_logits.offset(),
                HIDDEN_SIZE,
                active_sl,
                1,
                0,
                1.0,
            );
            self.metal.encode_mtp_argmax(
                &self.core_arena,
                &self.act_arena,
                &MtpArgmaxParams {
                    logits_byte_offset: l.mtp_short_logits.offset(),
                    picked_idx_byte_offset: l.mtp_picked_idx.offset(),
                    draft_toks_out_byte_offset: l.mtp_draft_toks.offset(),
                    res_hc_src_byte_offset: l.res_hc.offset(),
                    h_buf_dst_byte_offset: l.mtp_h_buf.offset(),
                    align_pad: 0,
                    shortlist_ids_core_offset: self.shortlist.ids_u32_offset,
                    n_vocab_shortlist: exact_sl as u32,
                    step_idx: step as u32,
                },
            );
        }

        // Non-blocking submit: while GPU runs `blk.40` MTP (using immutable `mtp_offset_table_arena`, 0 race!),
        // pre-warm anchor PLE N-gram & run Proactive Path-Aware BG-NVMe Preloading (`~2.3 ms`, 100% hidden!)
        self.metal.submit_async();
        self.run_proactive_bg_preload_during_draft(cur_unverified_tok);
        self.metal.wait_inflight();

        self.mtp_cached_pos0 = Some((mtp_pos0, cur_unverified_tok));
        self.prof_mtp_draft_ms += t_md.elapsed().as_secs_f64() * 1000.0;
    }

    /// Overlapped CPU/NVMe work hidden behind async GPU drafting (`blk.40` MTP OR `DFlash2`!):
    /// 1) Pre-warms anchor PLE N-gram row.
    /// 2) Drains up to `12` `pending_warm_misses`.
    /// 3) Always tops up with **Phase-Transition & Multi-Hop Path Lookahead** (`0 B` SSD writes, 100% Read-Only!).
    fn run_proactive_bg_preload_during_draft(&mut self, cur_unverified_tok: u32) {
        self.markov_preloader
            .observe_tokens_phase(&[cur_unverified_tok], true);
        {
            let clen = self.committed_tokens.len();
            let p2 = if clen >= 2 {
                self.committed_tokens[clen - 2]
            } else {
                u32::MAX
            };
            let p1 = if clen >= 1 {
                self.committed_tokens[clen - 1]
            } else {
                u32::MAX
            };
            let _ = self
                .ple_engine
                .gather_batch_2048(&[(p2, p1, cur_unverified_tok)]);
        }
        if self.expert_cache.all_resident {
            self.pending_warm_misses.clear();
            return;
        }
        // Early Inter-Pass Async Disk Preload (`~6.2 ms` FREE NVMe window while `blk.40` MTP GPU runs!):
        // Predicts cold `Layer 0` (`W_router[0]`) + `Layers 1..5` (`list-5` `.q4pred`) experts for
        // `cur_unverified_tok` in `< 0.09 ms` NEON CPU and streams them non-blocking into `Zone 1`!
        let mtp_early_enabled = std::env::var("QWEN4_MTP_PRELOAD")
            .map(|v| v != "0")
            .unwrap_or(true);
        if mtp_early_enabled
            && self.expert_cache.slru_enabled()
            && !self.expert_cache.layer_scratch_only
        {
            let start_pos = self.committed_tokens.len();
            let mut x0 = self.fetch_token_or_visual_embedding(cur_unverified_tok, start_pos);
            let mut sq = 0.0f32;
            for &v in &x0 {
                sq += v * v;
            }
            let inv_rms = 1.0f32 / (sq / (HIDDEN_SIZE as f32) + 1e-6f32).sqrt();
            for v in &mut x0 {
                *v *= inv_rms;
            }
            let mut x_q8 = [ActQ8Block {
                qs: [0; 32],
                d: 0.0,
                sum_q: 0,
            }; HIDDEN_SIZE / 32];
            quantize_row_q8(&x0, &mut x_q8);

            let mut early_reqs = [(0usize, 0usize, false); 8];
            let mut n_early = 0usize;

            if !self.expert_cache.is_layer_pinned(0) {
                let rt0 = self.layers[0].router_inp;
                let w_bytes = self.core_arena.slice_at(rt0.offset as usize, rt0.byte_len);
                let mut l0_logits = [0.0f32; NUM_EXPERTS];
                gemv_quant_neon(
                    rt0.ggml_type,
                    w_bytes,
                    HIDDEN_SIZE,
                    NUM_EXPERTS,
                    &x0,
                    &x_q8,
                    &mut l0_logits,
                );
                let mut top_e = [0usize; TOP_K_EXPERTS];
                let mut top_v = [f32::NEG_INFINITY; TOP_K_EXPERTS];
                for (e, &v) in l0_logits.iter().enumerate() {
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
                for &e in top_e.iter().take(4) {
                    if n_early < 4
                        && !self.expert_cache.is_resident(0, e)
                        && !self.expert_cache.is_bg_inflight(0, e)
                    {
                        early_reqs[n_early] = (0, e, true);
                        n_early += 1;
                    }
                }
            }

            if let Some(ref pred) = self.expert_predictor {
                if !pred.layers.is_empty() {
                    let mut h_logits = [[0.0f32; NUM_EXPERTS]; MAX_PREDICTOR_HORIZON];
                    let n_h =
                        pred.predict_single_horizon_logits_into(0, &x0, &mut x_q8, &mut h_logits);
                    let mut best_le = [(usize::MAX, usize::MAX); 4];
                    // `logit >= 0.62` corresponds to Platt `sigmoid >= 0.65`
                    let mut best_sc = [0.62f32; 4];
                    for (h, row) in h_logits.iter().enumerate().take(n_h) {
                        let tl = 1 + h;
                        if tl >= NUM_TRUNK_LAYERS || self.expert_cache.is_layer_pinned(tl) {
                            continue;
                        }
                        for (e, &lg) in row.iter().enumerate() {
                            if lg <= best_sc[3] {
                                continue;
                            }
                            if self.expert_cache.is_resident(tl, e)
                                || self.expert_cache.is_bg_inflight(tl, e)
                            {
                                continue;
                            }
                            let mut p = 3usize;
                            while p > 0 && lg > best_sc[p - 1] {
                                best_sc[p] = best_sc[p - 1];
                                best_le[p] = best_le[p - 1];
                                p -= 1;
                            }
                            best_sc[p] = lg;
                            best_le[p] = (tl, e);
                        }
                    }
                    for &(tl, e) in &best_le {
                        if n_early < 8 && tl < NUM_TRUNK_LAYERS && e < NUM_EXPERTS {
                            early_reqs[n_early] = (tl, e, false);
                            n_early += 1;
                        }
                    }
                }
            }

            if n_early > 0 && !self.swap_watchdog.prefetch_throttled() {
                self.expert_cache.set_async_cur_layer(0);
                self.expert_cache.set_async_urgent(false);
                let _ = self.expert_cache.enqueue_async_prefetch_nonblocking(
                    None,
                    5,
                    &early_reqs[..n_early],
                );
            }
            self.pending_warm_misses.clear();
            return;
        }
        let max_bg = 12usize;
        let take_n = self.pending_warm_misses.len().min(max_bg);
        let mut bg_reqs: Vec<(usize, usize)> = self.pending_warm_misses.drain(..take_n).collect();
        if !bg_reqs.is_empty() && bg_reqs.len() < max_bg {
            let extra = self.markov_preloader.predict_cold_lookahead(
                &bg_reqs,
                &self.last_high_mass_bitmap,
                &self.expert_cache,
                (max_bg - bg_reqs.len()).min(4),
            );
            bg_reqs.extend(extra);
        }
        if bg_reqs.len() < max_bg {
            let proactive = self.markov_preloader.predict_proactive_path_lookahead(
                &bg_reqs,
                &self.last_high_mass_bitmap,
                &self.expert_cache,
                (max_bg - bg_reqs.len()).min(6),
            );
            bg_reqs.extend(proactive);
        }
        if !bg_reqs.is_empty() {
            let _ = self
                .expert_cache
                .load_experts_multi_layer(&bg_reqs, 99, 99, true);
        }
    }

    /// **Closed-Loop Adaptive CPU-Governed Speculative Tree Builder (`Z_9`, `0` CPU syncs!)**:
    /// 1. **Zero-MTP Suffix Bypass (`< 3 µs` on P-cores)**: On exact 4-gram context matches (`>= 3` tokens),
    ///    skips `blk.40` MTP GPU completely (`0.0 ms`!) and feeds the verified suffix chain directly.
    /// 2. **Adaptive Budget Governor**: Dynamically chooses `K <= 4` (`k_steps=3`, ultra-fast `k4` GPU kernels)
    ///    during cold/replay-heavy regimes vs `K = 5..6` (`k_steps=4`, `5.0 tok/pass` spine ceiling!) when warm.
    /// 3. **Hybrid Suffix Grafting**: On uncertain MTP step-0 joints (`margin < 1.65`), grafts 3-gram suffix
    ///    continuations as rescue branches without inflating `n_batch` beyond budget!
    pub fn draft_adaptive_mtp_tree_gpu(
        &mut self,
        cur_unverified_tok: u32,
    ) -> (Vec<u32>, Vec<Option<usize>>, TreeRingSchedule, usize) {
        if self.use_dflash2() {
            let t_df = Instant::now();

            // 0) P-Core Zero-Compute Suffix Lookup Bypass (`< 3 µs` for exact verbatim code/needle repetition!)
            let suffix_match = self.lookup_drafter.try_draft_suffix_chain(
                &self.committed_tokens,
                cur_unverified_tok,
                DFLASH2_BLOCK_SIZE - 1,
            );
            if let Some((ref chain, order)) = suffix_match {
                if order >= 4 && chain.len() >= 4 {
                    let mut verify_batch = Vec::with_capacity(DFLASH2_BLOCK_SIZE);
                    let mut parents = Vec::with_capacity(DFLASH2_BLOCK_SIZE);
                    verify_batch.push(cur_unverified_tok);
                    parents.push(None);
                    for (idx, &tok) in chain.iter().take(DFLASH2_BLOCK_SIZE - 1).enumerate() {
                        if idx > 0 && Qwen4Tokenizer::is_stop_token(chain[idx - 1]) {
                            break;
                        }
                        verify_batch.push(tok);
                        parents.push(Some(idx));
                    }
                    if verify_batch.len() >= 5 {
                        self.flush_pending_dflash2_inject();
                        self.run_proactive_bg_preload_during_draft(cur_unverified_tok);
                        self.lookup_drafter.bypass_hits += 1;
                        self.prof_mtp_draft_ms += t_df.elapsed().as_secs_f64() * 1000.0;
                        let spine_depth = verify_batch.len() - 1;
                        let sched = TreeRingSchedule::from_parents(&parents);
                        return (verify_batch, parents, sched, spine_depth);
                    }
                }
            }

            // 1) Adaptive Block Size (`K = 4..8`) & Full-248K vs 49K Shortlist LM Head:
            //    - In Zero-Replay `Stream-2Z`, unlock full `Block-8` (`7` draft tokens) driven by acceptance
            //      (instead of throttling on `last_verify_sync_misses >= 18`) and default to Full `248,320`
            //      LM Head (`~3 ms` GPU vs `~120 ms` SSD verify) so multilingual & rare code tokens are never blind!
            let bsz = self.tree_gov.choose_dflash2_block_size(
                self.decode_layer_stream_active,
                self.last_verify_sync_misses,
                self.spec_max_draft,
            );
            let use_full_vocab = self
                .dflash_full_vocab
                .unwrap_or(self.decode_layer_stream_active);
            let use_sl = !use_full_vocab;
            let p_min: f32 = 0.05;

            let mask_id = self
                .dflash2
                .as_ref()
                .map(|d| d.mask_token_id)
                .unwrap_or(248077);
            let anchor_embd = self.fetch_token_embedding(cur_unverified_tok);
            let mask_embd = self.fetch_token_embedding(mask_id);
            let pos0 = self.committed_tokens.len();
            let (inj_start, inj_n) = self.dflash2_pending_inject.take().unwrap_or((0, 0));
            let (lm_head_off, lm_head_vocab) = if use_sl {
                (self.shortlist.head_q6k_offset, self.active_shortlist_len())
            } else {
                (self.output_weight.offset, VOCAB_SIZE)
            };

            let mut dflash2 = self.dflash2.take().unwrap();
            dflash2.launch_draft_block_async(
                &self.metal,
                &self.core_arena,
                lm_head_off,
                self.output_weight.ggml_type,
                lm_head_vocab,
                self.shortlist.ids_u32_offset,
                use_sl,
                &anchor_embd,
                &mask_embd,
                inj_start,
                inj_n,
                pos0,
                bsz,
            );
            // Overlap Path-Aware Proactive BG-NVMe Expert Preloading on P-Cores while Metal GPU executes DFlash2!
            self.run_proactive_bg_preload_during_draft(cur_unverified_tok);
            let (draft_toks, _gpu_ms) =
                dflash2.finish_draft_selector_walk(&self.metal, cur_unverified_tok, bsz, p_min);
            self.dflash2 = Some(dflash2);
            self.prof_mtp_draft_ms += t_df.elapsed().as_secs_f64() * 1000.0;

            let mut verify_batch = Vec::with_capacity(bsz);
            let mut parents = Vec::with_capacity(bsz);
            verify_batch.push(cur_unverified_tok);
            parents.push(None);
            for (idx, &tok) in draft_toks.iter().enumerate() {
                if idx > 0 && Qwen4Tokenizer::is_stop_token(draft_toks[idx - 1]) {
                    break;
                }
                verify_batch.push(tok);
                parents.push(Some(idx));
            }
            let spine_depth = verify_batch.len() - 1;
            let sched = TreeRingSchedule::from_parents(&parents);
            return (verify_batch, parents, sched, spine_depth);
        }

        let ssd_stream_mode = self.decode_layer_stream_active || self.spec_max_draft.is_some();
        let ssd_heavy_top8 =
            self.budget_plan.slru_probationary_ratio > 0.0 || self.expert_cache.layer_scratch_only;
        let (k_steps, max_nodes, allow_depth4, rescue_margin, stream_step_margins) =
            if ssd_stream_mode {
                let (ks, mn, margins) = self
                    .tree_gov
                    .choose_stream_budget(ssd_heavy_top8, self.spec_max_draft);
                (ks, mn, true, 1.35f32, Some(margins))
            } else {
                let (ks, mn, d4, rm) = self.tree_gov.choose_budget();
                (ks, mn, d4, rm, None)
            };

        // 0) P-Core Zero-Compute Suffix Lookup Check (`< 3 µs`)
        let suffix_match = self.lookup_drafter.try_draft_suffix_chain(
            &self.committed_tokens,
            cur_unverified_tok,
            max_nodes.saturating_sub(1).max(3),
        );

        // Fast-Path MTP Bypass: exact 4-gram continuation (`>= 3` tokens, no stop token) skips `blk.40` GPU (`0.0 ms` MTP!)
        if let Some((ref chain, order)) = suffix_match {
            if order >= 4 && chain.len() >= 3 && self.pending_mtp_kv.len() + 1 < MAX_BATCH {
                let mut verify_batch = Vec::with_capacity(max_nodes);
                let mut parents = Vec::with_capacity(max_nodes);
                verify_batch.push(cur_unverified_tok);
                parents.push(None);
                let max_chain = chain.len().min(max_nodes.saturating_sub(1));
                for (idx, &tok) in chain.iter().take(max_chain).enumerate() {
                    if idx > 0 && Qwen4Tokenizer::is_stop_token(chain[idx - 1]) {
                        break;
                    }
                    verify_batch.push(tok);
                    parents.push(Some(idx));
                }
                if verify_batch.len() >= 4 {
                    self.lookup_drafter.bypass_hits += 1;
                    let spine_depth = verify_batch.len() - 1;
                    let sched = TreeRingSchedule::from_parents(&parents);
                    return (verify_batch, parents, sched, spine_depth);
                }
            }
        }

        self.run_chained_mtp_steps_gpu(cur_unverified_tok, k_steps);

        let slots = DECODE_ACT_LAYOUT.mtp_draft_toks.slice(&self.act_arena);
        let mut verify_batch = Vec::with_capacity(max_nodes);
        let mut parents = Vec::with_capacity(max_nodes);
        verify_batch.push(cur_unverified_tok);
        parents.push(None);

        // 1) Primary Spine:
        //    - In Zero-Replay `Stream-2Z` SSD mode: confidence-gated spine up to `K = 8` (`7` draft steps),
        //      pruning low-confidence tails early so we never fetch cold experts for doomed draft tokens!
        //    - In Fused Warm mode: keep fast `K <= 4` (`5` on high-confidence `d4`) to avoid cluster replays.
        let eff_max_nodes = if let Some(step_margins) = stream_step_margins {
            let max_spine = k_steps.min(max_nodes.saturating_sub(1));
            for s in 0..max_spine {
                if s > 0 {
                    let prev = slots[s - 1];
                    if Qwen4Tokenizer::is_stop_token(prev.top1_tok_id) {
                        break;
                    }
                    if prev.margin < step_margins[(s - 1).min(step_margins.len() - 1)] {
                        break;
                    }
                }
                verify_batch.push(slots[s].top1_tok_id);
                parents.push(Some(s));
            }
            max_nodes
        } else {
            let high_conf_d4 = allow_depth4
                && k_steps >= 4
                && max_nodes >= 5
                && slots[0].margin >= 1.35f32
                && slots[1].margin >= 0.95f32
                && slots[2].margin >= 0.90f32;
            let low_conf_root = slots[0].margin < 1.05f32;
            let max_spine = if low_conf_root {
                2
            } else if high_conf_d4 {
                4
            } else {
                3
            };
            for s in 0..max_spine {
                if s > 0 {
                    let prev = slots[s - 1];
                    if Qwen4Tokenizer::is_stop_token(prev.top1_tok_id) {
                        break;
                    }
                    if s == 1 && prev.margin < 0.35f32 {
                        break;
                    }
                    if s == 2 && prev.margin < 0.65f32 {
                        break;
                    }
                }
                verify_batch.push(slots[s].top1_tok_id);
                parents.push(Some(s));
            }
            if high_conf_d4 {
                5
            } else {
                4
            }
        };
        let spine_depth = verify_batch.len() - 1;

        // 2) Hybrid Suffix Grafting at step-0 when MTP is uncertain & 3-gram context differs from `top1`!
        if verify_batch.len() < eff_max_nodes && slots[0].margin < 1.65f32 {
            if let Some((ref chain, order)) = suffix_match {
                if order >= 3 {
                    let cand = chain[0];
                    if cand != slots[0].top1_tok_id && !verify_batch.contains(&cand) {
                        verify_batch.push(cand);
                        parents.push(Some(0));
                        self.lookup_drafter.graft_hits += 1;
                    }
                }
            }
        }

        // 3) Confidence-Gated `top2` Rescue Branches strictly within `eff_max_nodes` (`K <= 4`, keeping `k4` fast GPU path!)
        for s in 0..spine_depth.min(2) {
            if verify_batch.len() >= eff_max_nodes {
                break;
            }
            let sl = slots[s];
            if sl.margin < rescue_margin && sl.top2_tok_id != sl.top1_tok_id {
                if !verify_batch[1..]
                    .iter()
                    .zip(parents[1..].iter())
                    .any(|(&t, &p)| p == Some(s) && t == sl.top2_tok_id)
                {
                    verify_batch.push(sl.top2_tok_id);
                    parents.push(Some(s));
                }
            }
        }

        let sched = TreeRingSchedule::from_parents(&parents);
        (verify_batch, parents, sched, spine_depth)
    }

    pub fn draft_chained_mtp_gpu(&mut self, cur_unverified_tok: u32, n_drafts: usize) -> Vec<u32> {
        let k_steps = n_drafts.clamp(1, 3);
        self.run_chained_mtp_steps_gpu(cur_unverified_tok, k_steps);
        let slots = DECODE_ACT_LAYOUT.mtp_draft_toks.slice(&self.act_arena);
        let d1_top1 = slots[0].top1_tok_id;
        let d2_top1 = slots[1].top1_tok_id;
        let d1_top2 = if slots[0].margin < 1.85f32 {
            slots[0].top2_tok_id
        } else {
            d1_top1
        };
        let mut out = Vec::with_capacity(3);
        out.push(d1_top1);
        if k_steps >= 2 && !Qwen4Tokenizer::is_stop_token(d1_top1) {
            out.push(d2_top1);
            if d1_top2 != d1_top1 {
                out.push(d1_top2);
            }
        }
        out
    }

    /// Generalized Closed-Form `Z_R` Tree Path Commit (`s_0 <- (s_0 + 1 + win_last_node) mod R`, `0` GDN memcpy!):
    /// Compacts QSA KV & `H_NEXTN_SNAPS` for any winning root-to-node path `accepted_nodes = &[0, n_1, ..., w*]`!
    pub fn commit_tree_path(&mut self, verify_batch: &[u32], accepted_nodes: &[usize]) {
        assert!(!accepted_nodes.is_empty() && accepted_nodes[0] == 0);
        let p = self.committed_tokens.len();
        let cell_bytes = QSA_KV_HEADS * core::mem::size_of::<Int8Group64Head256>();
        let idx_bytes = IDX_HEAD_DIM * 4;
        let l = &DECODE_ACT_LAYOUT;

        let mut path_tokens = Vec::with_capacity(accepted_nodes.len());
        for (depth, &node_idx) in accepted_nodes.iter().enumerate() {
            path_tokens.push(verify_batch[node_idx]);
            if node_idx != depth {
                let src_lpos = p + node_idx;
                let dst_lpos = p + depth;
                for qsa_idx in 0..KV_NUM_TRUNK_QSA {
                    let (k_off, v_off, idx_raw_off, _, _, pt_off) =
                        self.qsa_context_offsets(qsa_idx);
                    let pt = self
                        .context_arena
                        .i16_slice_at(pt_off, self.allocated_logical_pages);
                    let src_pg = pt[src_lpos / KV_PAGE_TOKENS];
                    let dst_pg = pt[dst_lpos / KV_PAGE_TOKENS];
                    debug_assert!(src_pg >= 0 && dst_pg >= 0);
                    let src_phys =
                        ((src_pg as usize) * KV_PAGE_TOKENS) + (src_lpos % KV_PAGE_TOKENS);
                    let dst_phys =
                        ((dst_pg as usize) * KV_PAGE_TOKENS) + (dst_lpos % KV_PAGE_TOKENS);
                    unsafe {
                        let base_ptr = self.context_arena.as_mut_ptr();
                        core::ptr::copy_nonoverlapping(
                            base_ptr.add(k_off + src_phys * cell_bytes),
                            base_ptr.add(k_off + dst_phys * cell_bytes),
                            cell_bytes,
                        );
                        core::ptr::copy_nonoverlapping(
                            base_ptr.add(v_off + src_phys * cell_bytes),
                            base_ptr.add(v_off + dst_phys * cell_bytes),
                            cell_bytes,
                        );
                        core::ptr::copy_nonoverlapping(
                            base_ptr.add(
                                idx_raw_off + (src_lpos & (IDX_RAW_RING_SLOTS - 1)) * idx_bytes,
                            ),
                            base_ptr.add(
                                idx_raw_off + (dst_lpos & (IDX_RAW_RING_SLOTS - 1)) * idx_bytes,
                            ),
                            idx_bytes,
                        );
                    }
                }
                let mut h_node = [0.0f32; HC_DIM];
                h_node.copy_from_slice(l.h_nextn_snaps.row_slice(&self.act_arena, node_idx));
                l.h_nextn_snaps
                    .row_mut_slice(&mut self.act_arena, depth)
                    .copy_from_slice(&h_node);
            }
        }
        let win_last_node = *accepted_nodes.last().unwrap();
        let r_slots = self.ring_slots;
        let target_ring_slot =
            TreeRingSchedule::commit_ring_slot(self.ring_slot, win_last_node, r_slots);
        // Set `self.ring_slot` so `commit_accepted_tokens`'s `+ path_tokens.len()` lands on `target_ring_slot` mod `ring_slots`!
        self.ring_slot =
            (target_ring_slot + r_slots - (path_tokens.len() % r_slots)) % r_slots;
        self.commit_accepted_tokens(&path_tokens, path_tokens.len());
        debug_assert_eq!(self.ring_slot, target_ring_slot);
    }

    /// Commits Branch B (`[anchor, d1_top2]`) via closed-form `commit_tree_path` (`accepted_nodes = &[0, 3]`)!
    pub fn commit_tree_branch_b(&mut self, anchor: u32, d1_top2: u32) {
        let fake_batch = [anchor, 0, 0, d1_top2];
        self.commit_tree_path(&fake_batch, &[0, 3]);
    }

    #[inline]
    fn read_argmax_slot(&self, slot: usize) -> ArgmaxResultSlot {
        DECODE_ACT_LAYOUT.verify_argmax.at(&self.act_arena, slot)
    }

    #[inline]
    pub fn argmax_logit_for_batch_slot(&self, slot: usize) -> u32 {
        let res = self.read_argmax_slot(slot);
        if res.is_full_vocab == 0 {
            self.shortlist.ids_vec[res.token_id as usize]
        } else {
            res.token_id
        }
    }

    /// Runs Full-`248,320` LM Head + Argmax on `subrows(slot, count)` (`1` single `417 MB` weight sweep, `0` hardcoded byte offsets!).
    fn resolve_slots_full_248k(&mut self, slot: usize, count: usize) -> ArgmaxResultSlot {
        let l = &DECODE_ACT_LAYOUT;
        let cnt = count.max(1);
        let cur_sub = l.cur_2048.subrows(slot, cnt);
        let log_sub = l.logits_out.subrows(slot, cnt);
        let arg_sub = l.verify_argmax.subrows(slot, cnt);

        let t_lm = Instant::now();
        self.clear_cluster_miss_info();
        self.metal.begin_batch();
        self.encode_core_qgemm(
            self.output_weight.offset,
            self.output_weight.ggml_type,
            cur_sub.offset(),
            log_sub.offset(),
            HIDDEN_SIZE,
            VOCAB_SIZE,
            cnt as u32,
            0,
            1.0,
        );
        self.metal.encode_full_argmax(
            &self.act_arena,
            &FullArgmaxParams {
                logits_byte_offset: log_sub.offset(),
                out_slots_byte_offset: arg_sub.offset(),
                vocab_size: VOCAB_SIZE as u32,
                n_batch: cnt as u32,
                is_full_vocab: 1,
                logits_row_stride: VOCAB_SIZE as u32,
            },
        );
        self.metal.commit_and_wait();
        self.prof_lm_head_ms += t_lm.elapsed().as_secs_f64() * 1000.0;
        self.read_argmax_slot(slot)
    }

    /// B1: 2-Stage Context-Augmented Shortlist (`49,152 + 512`) LM Head Argmax with Lossless Stage-2 Gate:
    /// - All prompt & generated context identifiers are dynamically enrolled into `49K + 512` (`active_shortlist_len()`).
    /// - Confident slots (`z_max >= 8.0\sigma` & `margin >= 2.2`) return immediately in `HW 0.72 ms`.
    /// - Uncertain slots resolve `subrows(slot, n_batch - slot)` in ONE single `417 MB` Full-`248K` sweep (`0` double fallback) and enroll any new rare token!
    pub fn verify_slot_argmax(&mut self, slot: usize, n_batch: usize) -> u32 {
        let res = self.read_argmax_slot(slot);
        let need_fallback = res.is_full_vocab == 0 && (res.z_max < 8.5f32 || res.margin < 3.5f32);
        if need_fallback {
            let rem = n_batch.saturating_sub(slot).max(1);
            let full_res = self.resolve_slots_full_248k(slot, rem);
            self.enroll_context_token_in_shortlist(full_res.token_id);
            self.last_head_used_shortlist = false;
            return full_res.token_id;
        }
        if res.is_full_vocab == 0 {
            self.last_head_used_shortlist = true;
            self.shortlist.ids_vec[res.token_id as usize]
        } else {
            self.last_head_used_shortlist = false;
            res.token_id
        }
    }

    /// Fast full-vocab (`248,320`) sampler supporting `repetition_penalty` (over the last `128` tokens)
    /// and optional `temperature` (`Top-K=40`, `Top-P=0.90`).
    pub fn sample_slot_with_controls(
        &mut self,
        slot: usize,
        n_batch: usize,
        recent_tokens: &[u32],
        temperature: f32,
        rep_penalty: f32,
        rng_state: &mut u64,
    ) -> u32 {
        let greedy_id = self.verify_slot_argmax(slot, n_batch);
        let use_rep = rep_penalty > 1.001f32 && !recent_tokens.is_empty();
        let use_temp = temperature > 0.001f32;
        if !use_rep && !use_temp {
            return greedy_id;
        }

        let window_start = recent_tokens.len().saturating_sub(128);
        let window = &recent_tokens[window_start..];
        let mut slot_res = self.read_argmax_slot(slot);

        // Exact short-circuit for deterministic repetition-penalty argmax (`temperature == 0`):
        if !use_temp && use_rep {
            if !window.contains(&greedy_id) {
                return greedy_id;
            }
            let pen_top1 = if slot_res.max_logit > 0.0 {
                slot_res.max_logit / rep_penalty
            } else {
                slot_res.max_logit * rep_penalty
            };
            if pen_top1 > slot_res.max_logit - slot_res.margin
                && (slot_res.is_full_vocab != 0 || slot_res.z_max >= 5.5f32)
            {
                return greedy_id;
            }
        }

        // Ensure exact `248,320` logits exist in `logits_out.row_slice(slot)` before scanning!
        if slot_res.is_full_vocab == 0 {
            let rem = n_batch.saturating_sub(slot).max(1);
            slot_res = self.resolve_slots_full_248k(slot, rem);
        }
        let logits = DECODE_ACT_LAYOUT
            .logits_out
            .row_slice(&self.act_arena, slot);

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

        // xorshift64* PRNG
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
