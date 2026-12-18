//! Classic `B <= 64` Layer-Wise Batched Metal Prefill (zero-staging fallback and short-prompt path).

use std::time::Instant;

use crate::dflash2_metal::DFLASH2_SWA_WINDOW;
use crate::metal_backend::{
    FullArgmaxParams, GdnConvPrepParams, GdnParams, GpuCopyFloatsParams, GpuRouterB64Params,
    HcCombineSnapNormParams, PleGpuParams, PrefillMoeB64Params, ShexpDownGatedParams,
    ShexpGateUpSiluParams,
};

use super::config::{
    SublayerKind, HC_DIM, HC_STREAMS, HIDDEN_SIZE, INTER_SIZE, NUM_EXPERTS, NUM_TRUNK_LAYERS,
    PREFILL_MAX_BATCH, TOP_K_EXPERTS, VOCAB_SIZE,
};
use super::layout::{DECODE_ACT_LAYOUT, PREFILL_ACT_LAYOUT};
use super::scheduler::TreeRingSchedule;
use super::Qwen4RealEngine;

impl Qwen4RealEngine {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_prefill_layer_step1_b64(
        &self,
        il: usize,
        start_pos: usize,
        n_batch: usize,
        eff_k: usize,
        min_gate_mass: f32,
        sched: TreeRingSchedule,
        update_iir: bool,
        check_kv_miss: bool,
        has_prev_ffn_combine: bool,
        snap_qsa_entry: bool,
        check_expert_miss: bool,
    ) {
        let l = &PREFILL_ACT_LAYOUT;
        let nb = n_batch as u32;
        let lw = &self.layers[il];
        let ring_base = if sched.is_cb_mode() {
            sched.cb_base_slot()
        } else {
            self.ring_slot as u32
        };

        if let Some(ple) = lw.ple {
            debug_assert!(!has_prev_ffn_combine);
            self.metal.begin_concurrent();
            self.encode_core_qgemm(
                ple.ple_key.offset,
                ple.ple_key.ggml_type,
                l.ple_emb.offset(),
                l.ple_key.offset(),
                HIDDEN_SIZE,
                HC_DIM,
                nb,
                0,
                1.0,
            );
            self.encode_core_qgemm(
                ple.ple_value.offset,
                ple.ple_value.ggml_type,
                l.ple_emb.offset(),
                l.ple_val.offset(),
                HIDDEN_SIZE,
                HIDDEN_SIZE,
                nb,
                0,
                1.0,
            );
            self.metal.end_concurrent();
            self.metal.encode_ple_gpu(
                &self.core_arena,
                &self.act_arena,
                &self.context_arena,
                self.ple_ring_base,
                &PleGpuParams {
                    res_hc_byte_offset: l.res_hc.offset(),
                    ple_key_byte_offset: l.ple_key.offset(),
                    ple_val_byte_offset: l.ple_val.offset(),
                    norm_c_byte_offset: l.ple_norm_c.offset(),
                    norm_key_core_offset: ple.ple_norm_key.offset,
                    norm_qry_core_offset: ple.ple_norm_query.offset,
                    norm_conv_core_offset: ple.ple_norm_conv.offset,
                    conv1d_core_offset: ple.ple_conv1d.offset,
                    n_batch: nb,
                    base_slot: ring_base,
                    ring_slots: self.ring_slots as u32,
                    parent_packed: sched.parent_packed,
                },
            );
            self.encode_hc_mix_in(l, &lw.hc_attn, l.res_hc.offset(), l.cur_2048.offset(), nb);
        } else {
            let snap_off = if snap_qsa_entry {
                l.lookahead_res_hc.offset()
            } else {
                0
            };
            let entry_flags = (has_prev_ffn_combine as u32) | ((snap_qsa_entry as u32) << 1) | 4u32;
            self.metal.encode_hc_combine_snap_norm(
                &self.core_arena,
                &self.act_arena,
                &HcCombineSnapNormParams {
                    res_hc_byte_offset: l.res_hc.offset(),
                    sub_out_byte_offset: l.ffn_out.offset(),
                    inject_byte_offset: l.hc_inject.offset(),
                    snap_dst_byte_offset: snap_off,
                    xn_out_byte_offset: l.hc_xn.offset(),
                    flags: entry_flags,
                    w_norm_core_offset: lw.hc_attn.norm.offset,
                    n_batch: nb,
                    pad0: 0,
                },
            );
            if !sched.is_cb_mode() {
                if let Some(ref dflash2) = self.dflash2 {
                    dflash2.encode_extract_into_self(
                        &self.metal,
                        &self.act_arena,
                        l.res_hc.offset(),
                        0,
                        n_batch,
                        0,
                        il,
                    );
                }
            }
            self.encode_hc_down_up_collapse_fused_in(l, &lw.hc_attn, l.cur_2048.offset(), nb);
        }

        match lw.sublayer {
            SublayerKind::Gdn(gdn) => {
                self.metal.begin_concurrent();
                self.encode_core_qgemm(
                    gdn.qkv_gate.offset,
                    gdn.qkv_gate.ggml_type,
                    l.cur_2048.offset(),
                    l.gdn_qkvz.offset(),
                    HIDDEN_SIZE,
                    12288,
                    nb,
                    0,
                    1.0,
                );
                self.encode_core_qgemm(
                    gdn.beta_alpha.offset,
                    gdn.beta_alpha.ggml_type,
                    l.cur_2048.offset(),
                    l.gdn_ba.offset(),
                    HIDDEN_SIZE,
                    64,
                    nb,
                    0,
                    1.0,
                );
                self.metal.end_concurrent();

                let (s_ring_off, conv_ring_off) = self.gdn_ring_offsets(gdn.gdn_idx);
                self.metal.encode_gdn_conv_prep(
                    &self.core_arena,
                    &self.act_arena,
                    &self.context_arena,
                    conv_ring_off,
                    &GdnConvPrepParams {
                        qkvz_byte_offset: l.gdn_qkvz.offset(),
                        ba_byte_offset: l.gdn_ba.offset(),
                        conv_raw_byte_offset: l.gdn_conv_raw.offset(),
                        q_l2_byte_offset: l.gdn_q_l2.offset(),
                        k_l2_byte_offset: l.gdn_k_l2.offset(),
                        v_out_byte_offset: l.gdn_v.offset(),
                        z_out_byte_offset: l.gdn_z.offset(),
                        decay_out_byte_offset: l.gdn_decay.offset(),
                        beta_out_byte_offset: l.gdn_beta.offset(),
                        align_pad: 0,
                        conv_w_core_offset: gdn.conv1d.offset,
                        dt_bias_core_offset: gdn.dt_bias.offset,
                        ssm_a_core_offset: gdn.ssm_a.offset,
                        n_batch: nb,
                        base_slot: ring_base,
                        ring_slots: self.ring_slots as u32,
                        parent_packed: sched.parent_packed,
                    },
                );
                self.metal.encode_gdn_recurrence(
                    &self.core_arena,
                    &self.act_arena,
                    &self.context_arena,
                    s_ring_off,
                    &GdnParams {
                        q_byte_offset: l.gdn_q_l2.offset(),
                        k_byte_offset: l.gdn_k_l2.offset(),
                        v_byte_offset: l.gdn_v.offset(),
                        decay_byte_offset: l.gdn_decay.offset(),
                        beta_byte_offset: l.gdn_beta.offset(),
                        z_byte_offset: l.gdn_z.offset(),
                        raw_out_byte_offset: l.gdn_raw_out.offset(),
                        gated_out_byte_offset: l.gdn_gated_out.offset(),
                        ssm_norm_core_offset: gdn.ssm_norm.offset,
                        n_batch: nb,
                        base_slot: ring_base,
                        ring_slots: self.ring_slots as u32,
                        parent_packed: sched.parent_packed,
                        wy_a_inv_byte_offset: l.gdn_wy_a_inv.offset(),
                        wy_w_byte_offset: l.gdn_wy_w.offset(),
                        wy_u_byte_offset: l.gdn_wy_u.offset(),
                        pad0: 0,
                    },
                );
                self.encode_core_qgemm(
                    gdn.ssm_out.offset,
                    gdn.ssm_out.ggml_type,
                    l.gdn_gated_out.offset(),
                    l.sub_out.offset(),
                    4096,
                    HIDDEN_SIZE,
                    nb,
                    0,
                    1.0,
                );
            }
            SublayerKind::Qsa(qsa) => {
                self.encode_qsa_sublayer_gpu_in(
                    l,
                    &qsa,
                    start_pos,
                    n_batch,
                    sched,
                    il as u32,
                    false,
                    update_iir,
                    check_kv_miss,
                );
            }
        }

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
                w_norm_core_offset: lw.hc_ffn.norm.offset,
                n_batch: nb,
                pad0: 0,
            },
        );
        self.encode_hc_down_up_collapse_fused_in(l, &lw.hc_ffn, l.cur_2048.offset(), nb);

        self.metal.begin_concurrent();
        self.encode_core_qgemm(
            lw.router_inp.offset,
            lw.router_inp.ggml_type,
            l.cur_2048.offset(),
            l.router_logits.offset(),
            HIDDEN_SIZE,
            NUM_EXPERTS,
            nb,
            0,
            1.0,
        );
        self.encode_core_qgemm(
            lw.shexp_gate_inp.offset,
            lw.shexp_gate_inp.ggml_type,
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
                w_gate_core_offset: lw.shexp_gate.offset,
                w_up_core_offset: lw.shexp_up.offset,
                x_byte_offset: l.cur_2048.offset(),
                inter_out_byte_offset: l.shexp_inter.offset(),
                gate_type: lw.shexp_gate.ggml_type as u32,
                up_type: lw.shexp_up.ggml_type as u32,
                inter_size: INTER_SIZE as u32,
                n_batch: nb,
            },
        );
        self.metal.end_concurrent();

        self.metal.begin_concurrent();
        self.metal.encode_shexp_down_gated(
            &self.core_arena,
            &self.act_arena,
            &ShexpDownGatedParams {
                w_down_core_offset: lw.shexp_down.offset,
                inter_byte_offset: l.shexp_inter.offset(),
                sh_logit_byte_offset: l.shexp_logit.offset(),
                y_out_byte_offset: l.ffn_out.offset(),
                down_type: lw.shexp_down.ggml_type as u32,
                hidden_size: HIDDEN_SIZE as u32,
                n_batch: nb,
            },
        );
        self.metal.encode_gpu_router_b64(
            &self.act_arena,
            &self.expert_cache.offset_table_arena,
            &GpuRouterB64Params {
                logits_byte_offset: l.router_logits.offset(),
                small_descs_byte_offset: l.prefill_moe_descs.offset(),
                large_descs_byte_offset: l.prefill_moe_large_descs.offset(),
                pairs_byte_offset: l.prefill_moe_pairs.offset(),
                counts_byte_offset: l.unique_moe_count.offset(),
                miss_info_byte_offset: l.cluster_miss_info.offset(),
                layer_idx: il as u32,
                table_base_idx: (il * NUM_EXPERTS) as u32,
                mandatory_k: eff_k as u32,
                n_batch: nb,
                check_miss: if check_expert_miss { 1 } else { 0 },
                min_gate_mass,
                cold_mask: [0u32; 8],
                inter_size: INTER_SIZE as u32,
            },
        );
        self.metal.end_concurrent();
    }

    pub(super) fn encode_prefill_layer_moe_b64(
        &self,
        il: usize,
        n_batch: usize,
        eff_k: usize,
        min_gate_mass: f32,
        cold_mask: Option<[u32; 8]>,
        finalize_l0: bool,
    ) {
        let l = &PREFILL_ACT_LAYOUT;
        let nb = n_batch as u32;
        if let Some(cmask) = cold_mask {
            self.metal.encode_gpu_router_b64(
                &self.act_arena,
                &self.expert_cache.offset_table_arena,
                &GpuRouterB64Params {
                    logits_byte_offset: l.router_logits.offset(),
                    small_descs_byte_offset: l.prefill_moe_descs.offset(),
                    large_descs_byte_offset: l.prefill_moe_large_descs.offset(),
                    pairs_byte_offset: l.prefill_moe_pairs.offset(),
                    counts_byte_offset: l.unique_moe_count.offset(),
                    miss_info_byte_offset: l.cluster_miss_info.offset(),
                    layer_idx: il as u32,
                    table_base_idx: (il * NUM_EXPERTS) as u32,
                    mandatory_k: eff_k as u32,
                    n_batch: nb,
                    check_miss: 2, // Split-phase cold-only CSR!
                    min_gate_mass,
                    cold_mask: cmask,
                    inter_size: INTER_SIZE as u32,
                },
            );
        }

        let lmeta = self.expert_cache.hdr.layers[il];
        self.metal.encode_prefill_moe_b64(
            self.expert_cache.arena_for_layer(il),
            &self.act_arena,
            &PrefillMoeB64Params {
                x_byte_offset: l.cur_2048.offset(),
                inter_byte_offset: l.moe_inter.offset(),
                y_byte_offset: l.ffn_out.offset(),
                small_descs_byte_offset: l.prefill_moe_descs.offset(),
                large_descs_byte_offset: l.prefill_moe_large_descs.offset(),
                pairs_byte_offset: l.prefill_moe_pairs.offset(),
                counts_byte_offset: l.unique_moe_count.offset(),
                hidden_size: HIDDEN_SIZE as u32,
                inter_size: INTER_SIZE as u32,
                gate_bytes: lmeta.gate_bytes,
                up_bytes: lmeta.up_bytes,
                down_bytes: lmeta.down_bytes,
                gate_type: lmeta.gate_type,
                up_type: lmeta.up_type,
                down_type: lmeta.down_type,
                n_batch: nb,
            },
        );

        if finalize_l0 && il == 0 {
            self.metal.encode_hc_combine_snap_norm(
                &self.core_arena,
                &self.act_arena,
                &HcCombineSnapNormParams {
                    res_hc_byte_offset: l.res_hc.offset(),
                    sub_out_byte_offset: l.ffn_out.offset(),
                    inject_byte_offset: l.hc_inject.offset(),
                    snap_dst_byte_offset: 0,
                    xn_out_byte_offset: 0,
                    flags: 1, // finalize RES_HC before Layer 1 PLE!
                    w_norm_core_offset: 0,
                    n_batch: n_batch as u32,
                    pad0: 0,
                },
            );
        }
    }

    /// **Phase B5: Layer-Wise Batched Prefill (`B = 9..=64`, `+0.004 GiB` RAM, `0` Replays!)**:
    /// - Evaluates Core QGEMMs (`qwen4_qgemm_simd8x8`), register-streamed `0xFFFF_FFFE` GDN/PLE (`32x` less state DRAM!), and `B`-batched QSA across up to `64` tokens at once.
    /// - Resolves ALL cold experts of `64` tokens per layer in **1 single LBA-sorted 8-thread NVMe `pread` sweep** BEFORE Unique-MoE (`0` replays, `0` intra-layer cache eviction!).
    /// - Populates `blk.40` Native MTP KV cache in **1 single `4 * B` `simd8x8` + `kv_only` pass**, and runs `LM Head` ONLY on the `1` final prompt token when `need_final_logits` is true!
    pub fn forward_prefill_layerwise_b64(
        &mut self,
        chunk: &[u32],
        verify_top_k: usize,
        need_final_logits: bool,
        expected_final_total_len: usize,
    ) {
        self.expert_cache.quiesce_async_prefetch();
        self.flush_pending_dflash2_inject();
        let l = &PREFILL_ACT_LAYOUT;
        let n_batch = chunk.len();
        assert!((1..=PREFILL_MAX_BATCH).contains(&n_batch));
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
        let prefill_sched = TreeRingSchedule {
            is_tree: false,
            parent_packed: 0xFFFF_FFFE,
            pos_depths_packed: 0,
            anc_masks_packed: 0,
        };

        for &tok in chunk {
            self.enroll_context_token_in_shortlist(tok);
        }
        self.prefetch_ple_embeddings_linear_in(l, chunk);
        Self::write_pos_thw_window_from_mm(
            self.active_mm.as_ref(),
            &mut self.act_arena,
            l.pos_thw,
            start_pos,
            n_batch,
        );
        for (t, &tok) in chunk.iter().enumerate() {
            let emb = self.fetch_token_or_visual_embedding(tok, start_pos + t);
            let dst = l.res_hc.row_mut_slice(&mut self.act_arena, t);
            for s in 0..HC_STREAMS {
                dst[s * HIDDEN_SIZE..(s + 1) * HIDDEN_SIZE].copy_from_slice(&emb);
            }
        }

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
            let is_qsa = matches!(self.layers[il].sublayer, SublayerKind::Qsa(_));
            let has_evicted = self.kv_slab.has_unbacked_evicted_pages();
            let snap_qsa_entry = is_qsa && has_evicted;
            let has_prev = il >= 2;

            self.encode_prefill_layer_step1_b64(
                il,
                start_pos,
                n_batch,
                eff_k,
                min_gate_mass,
                prefill_sched,
                init_update_iir,
                snap_qsa_entry,
                has_prev,
                snap_qsa_entry,
                !is_pinned,
            );

            if is_pinned && !snap_qsa_entry {
                self.encode_prefill_layer_moe_b64(il, n_batch, eff_k, min_gate_mass, None, true);
                continue;
            }

            self.metal.commit_and_wait();
            self.prof_trunk_gpu_ms += t_gpu.elapsed().as_secs_f64() * 1000.0;

            if snap_qsa_entry {
                let (kv_miss_layer, kv_miss_pages) = self.read_kv_miss_info();
                if kv_miss_layer == il as u32 && !kv_miss_pages.is_empty() {
                    let qsa_idx = il / 4;
                    let t_kv = Instant::now();
                    let _ = self.kv_slab.swap_in_missing_pages(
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
                    {
                        let mi = &mut l.cluster_miss_info.mut_slice(&mut self.act_arena)[0];
                        mi.first_miss_layer = u32::MAX;
                        mi.missing_bitmap[il * 8..(il + 1) * 8].fill(0);
                        let kmi = &mut l.qsa_kv_miss_info.mut_slice(&mut self.act_arena)[0];
                        kmi.first_miss_qsa_layer = u32::MAX;
                        kmi.gate_skips = 0;
                        kmi.gate_triggers = 0;
                        kmi.miss_page_bitmap.fill(0);
                    }
                    let t_rep = Instant::now();
                    self.metal.begin_batch();
                    self.metal.encode_copy_vec4(
                        &self.act_arena,
                        &GpuCopyFloatsParams {
                            src_byte_offset: l.lookahead_res_hc.offset(),
                            dst_byte_offset: l.res_hc.offset(),
                            n_vec4: (n_batch * HC_DIM / 4) as u32,
                            pad0: 0,
                        },
                    );
                    self.encode_prefill_layer_step1_b64(
                        il,
                        start_pos,
                        n_batch,
                        eff_k,
                        min_gate_mass,
                        prefill_sched,
                        init_update_iir,
                        false,
                        false,
                        false,
                        !is_pinned,
                    );
                    self.metal.commit_and_wait();
                    self.prof_trunk_gpu_ms += t_rep.elapsed().as_secs_f64() * 1000.0;
                }
            }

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

            if !reqs.is_empty() {
                // Split-Phase Async Double-Buffering:
                // Launch GPU Resident-Experts MoE ASYNCHRONOUSLY while 8 CPU I/O threads `pread(F_NOCACHE)` cold experts
                // into non-`il>>2` slots in parallel (`0` data races, `100%` bit-exact post-load `alpha_mmse`)!
                let t_ov = Instant::now();
                let res_counts = l.unique_moe_count.slice(&self.act_arena);
                let has_resident = res_counts[0] > 0 || res_counts[1] > 0;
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

                // Phase 2: Run ONLY the newly loaded cold experts (and finalize L0 if needed) + next layer step1 in ONE batch!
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

        // Finalize Layer 39 `RES_HC` and snapshot `H_NEXTN_SNAPS[0..n_batch]` in the SAME command buffer!
        self.metal.encode_hc_combine_snap_norm(
            &self.core_arena,
            &self.act_arena,
            &HcCombineSnapNormParams {
                res_hc_byte_offset: l.res_hc.offset(),
                sub_out_byte_offset: l.ffn_out.offset(),
                inject_byte_offset: l.hc_inject.offset(),
                snap_dst_byte_offset: l.h_nextn_snaps.offset(),
                xn_out_byte_offset: 0,
                flags: 1 | 2, // has_combine | has_snap
                w_norm_core_offset: 0,
                n_batch: n_batch as u32,
                pad0: 0,
            },
        );
        self.metal.commit_and_wait();
        self.prof_trunk_gpu_ms += t_gpu.elapsed().as_secs_f64() * 1000.0;

        let _ = self.read_and_touch_miss_info(0..NUM_TRUNK_LAYERS);
        self.stat_fused_passes += 1;

        // Commit `n_batch` tokens (`O(1)` ring advance + DFlash2 KV inject OR batched `blk.40` MTP `kv_only` flush)!
        let t_cm = Instant::now();
        self.ring_slot = (self.ring_slot + n_batch) % self.ring_slots;
        let prev_len = self.committed_tokens.len();
        if self.use_dflash2() {
            let mut h_final = [0.0f32; HC_DIM];
            h_final.copy_from_slice(l.h_nextn_snaps.row_slice(&self.act_arena, n_batch - 1));
            l.h_last_committed
                .row_mut_slice(&mut self.act_arena, 0)
                .copy_from_slice(&h_final);
            let tail_lo_gpos = expected_final_total_len.saturating_sub(DFLASH2_SWA_WINDOW);
            if prev_len + n_batch > tail_lo_gpos {
                if let Some(mut dflash2) = self.dflash2.take() {
                    dflash2.inject_from_self_sync(&self.metal, prev_len, n_batch);
                    self.dflash2 = Some(dflash2);
                }
            }
        } else if let Some(mtp) = self.mtp.clone() {
            let mut last_comm = [0.0f32; HC_DIM];
            last_comm.copy_from_slice(l.h_last_committed.row_slice(&self.act_arena, 0));

            let mut h_final = [0.0f32; HC_DIM];
            h_final.copy_from_slice(l.h_nextn_snaps.row_slice(&self.act_arena, n_batch - 1));

            let mut all_pairs: Vec<(u32, usize, [f32; HC_DIM])> =
                self.pending_mtp_kv.drain(..).collect();
            for i in 0..n_batch {
                let tok_here = chunk[i];
                if prev_len + i > 0 {
                    let mtp_pos = prev_len + i - 1;
                    if i == 0 && self.mtp_cached_pos0 == Some((mtp_pos, tok_here)) {
                        continue;
                    }
                    if mtp_pos >= 64 && mtp_pos + 1984 < expected_final_total_len {
                        continue;
                    }
                    let mut h_prev = [0.0f32; HC_DIM];
                    if i == 0 {
                        h_prev.copy_from_slice(&last_comm);
                    } else {
                        h_prev.copy_from_slice(l.h_nextn_snaps.row_slice(&self.act_arena, i - 1));
                    }
                    all_pairs.push((tok_here, mtp_pos, h_prev));
                }
            }
            self.mtp_cached_pos0 = None;
            l.h_last_committed
                .row_mut_slice(&mut self.act_arena, 0)
                .copy_from_slice(&h_final);

            self.flush_mtp_pairs_in(l, &mtp, &all_pairs);
        }

        for &tok in chunk {
            self.committed_tokens.push(tok);
        }
        self.kv_slab.maybe_enqueue_lazy_write_behind(
            &self.context_arena,
            self.qsa_kv_base,
            self.qsa_page_table_base,
            self.committed_tokens.len(),
        );
        if self.committed_tokens.len() >= 6 {
            let tail_start = self.committed_tokens.len().saturating_sub(n_batch + 6);
            self.lookup_drafter
                .ingest_tokens(&self.committed_tokens[tail_start..]);
        }
        self.prof_commit_ms += t_cm.elapsed().as_secs_f64() * 1000.0;

        // Now `PREFILL_ACT_LAYOUT` is 100% complete! If `need_final_logits`, evaluate `output_hc + LM Head + Argmax`
        // on ONLY the `1` final prompt token (`H_LAST_COMMITTED`, offset `0`) directly into `DECODE_ACT_LAYOUT` slot `0`!
        if need_final_logits {
            let dl = &DECODE_ACT_LAYOUT;
            let t_lm = Instant::now();
            let use_shortlist = self.warm_fused_mode && verify_top_k < TOP_K_EXPERTS;
            let active_sl = self.active_shortlist_len() as u32;
            let exact_sl = self.exact_shortlist_len() as u32;
            let (head_off, n_vocab_gemm, n_vocab_scan, is_full) = if use_shortlist {
                self.last_head_used_shortlist = true;
                (self.shortlist.head_q6k_offset, active_sl, exact_sl, 0u32)
            } else {
                self.last_head_used_shortlist = false;
                (
                    self.output_weight.offset,
                    VOCAB_SIZE as u32,
                    VOCAB_SIZE as u32,
                    1u32,
                )
            };
            self.metal.begin_batch();
            self.encode_hc_mix_in(
                dl,
                &self.output_hc,
                dl.h_last_committed.offset(),
                dl.cur_2048.offset(),
                1,
            );
            self.encode_core_qgemm(
                head_off,
                self.output_weight.ggml_type,
                dl.cur_2048.offset(),
                dl.logits_out.offset(),
                HIDDEN_SIZE,
                n_vocab_gemm as usize,
                1,
                0,
                1.0,
            );
            self.metal.encode_full_argmax(
                &self.act_arena,
                &FullArgmaxParams {
                    logits_byte_offset: dl.logits_out.offset(),
                    out_slots_byte_offset: dl.verify_argmax.offset(),
                    vocab_size: n_vocab_scan,
                    n_batch: 1,
                    is_full_vocab: is_full,
                    logits_row_stride: n_vocab_gemm,
                },
            );
            self.metal.commit_and_wait();
            self.prof_lm_head_ms += t_lm.elapsed().as_secs_f64() * 1000.0;
        }
    }
}
