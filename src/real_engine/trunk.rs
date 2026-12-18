//! Shared Metal GPU layer & sublayer encoders (`QGEMM`, `HC`, `PLE`, `GDN`, `QSA`, `MoE`, `LM Head`)
//! and GPU miss-info / KV-miss telemetry readers.

use std::time::Instant;

use crate::fa4_neon::LOG2_E;
use crate::gguf::GgmlType;
use crate::io_cache::KV_NUM_TRUNK_QSA;
use crate::metal_backend::{
    ClusterMissInfo, Fa4QsaParams, FullArgmaxParams, GdnConvPrepParams, GdnParams, GpuRouterParams,
    HcCombineSnapNormParams, HcDownSiluSplitParams, HcUpCollapseParams, KvMissInfo, PleGpuParams,
    QGemmParams, QsaGpuPrepParams, SharedMetalArena, ShexpDownGatedParams, ShexpGateUpSiluParams,
    UniqueMoeLayerParams,
};

use super::config::{
    HcWeights, HeadEvalMode, QsaLayerWeights, SublayerKind, HC_DIM, HIDDEN_SIZE, IDX_HEAD_DIM,
    IDX_Q_HEADS, INTER_SIZE, NUM_EXPERTS, NUM_TRUNK_LAYERS, QSA_HEAD_DIM, QSA_KV_HEADS,
    QSA_Q_HEADS, TOP_K_EXPERTS, VOCAB_SIZE,
};
use super::layout::{
    act_off, ActLayout, DECODE_ACT_LAYOUT, MAX_UNIQUE_MOE_TASKS, QSA_MAX_SEL_STRIDE,
};
use super::scheduler::TreeRingSchedule;
use super::Qwen4RealEngine;

impl Qwen4RealEngine {
    #[inline]
    pub(super) fn encode_core_qgemm_on(
        &self,
        act: &SharedMetalArena,
        w_offset: u64,
        ggml_type: GgmlType,
        x_off: u32,
        y_off: u32,
        n_in: usize,
        n_out: usize,
        n_batch: u32,
        accumulate: u32,
        alpha: f32,
    ) {
        self.metal.encode_qgemm(
            &self.core_arena,
            act,
            &QGemmParams {
                w_byte_offset: w_offset,
                x_byte_offset: x_off,
                y_byte_offset: y_off,
                ggml_type: ggml_type as u32,
                n_in: n_in as u32,
                n_out: n_out as u32,
                n_batch,
                accumulate,
                alpha,
                miss_info_byte_offset: DECODE_ACT_LAYOUT.cluster_miss_info.offset(),
                pad0: 0,
            },
        );
    }

    #[inline]
    pub(super) fn encode_core_qgemm(
        &self,
        w_offset: u64,
        ggml_type: GgmlType,
        x_off: u32,
        y_off: u32,
        n_in: usize,
        n_out: usize,
        n_batch: u32,
        accumulate: u32,
        alpha: f32,
    ) {
        self.encode_core_qgemm_on(
            &self.act_arena,
            w_offset,
            ggml_type,
            x_off,
            y_off,
            n_in,
            n_out,
            n_batch,
            accumulate,
            alpha,
        );
    }

    #[inline]
    pub(super) fn encode_hc_down_up_collapse_fused_in(
        &self,
        l: &ActLayout,
        hc: &HcWeights,
        mixed_out_off: u32,
        n_batch: u32,
    ) {
        let (w_down_off, down_ty, has_inject) = if let Some(di) = hc.down_inject {
            (di.offset, di.ggml_type as u32, 1u32)
        } else {
            let down = hc
                .down_only
                .expect("HC missing both down_inject and down_only");
            (down.offset, down.ggml_type as u32, 0u32)
        };
        self.metal.encode_hc_down_silu_split(
            &self.core_arena,
            &self.act_arena,
            &HcDownSiluSplitParams {
                w_down_core_offset: w_down_off,
                xn_byte_offset: l.hc_xn.offset(),
                lo_silu_byte_offset: l.hc_lo_silu.offset(),
                inject_byte_offset: l.hc_inject.offset(),
                ggml_type: down_ty,
                has_inject,
                n_batch,
            },
        );
        self.metal.encode_hc_up_collapse(
            &self.core_arena,
            &self.act_arena,
            &HcUpCollapseParams {
                w_up_core_offset: hc.up.offset,
                lo_silu_byte_offset: l.hc_lo_silu.offset(),
                xn_byte_offset: l.hc_xn.offset(),
                mixed_out_byte_offset: mixed_out_off,
                ggml_type: hc.up.ggml_type as u32,
                n_batch,
                pad0: 0,
            },
        );
    }

    #[inline]
    pub(super) fn encode_hc_down_up_collapse_fused(
        &self,
        hc: &HcWeights,
        mixed_out_off: u32,
        n_batch: u32,
    ) {
        self.encode_hc_down_up_collapse_fused_in(&DECODE_ACT_LAYOUT, hc, mixed_out_off, n_batch);
    }

    #[inline]
    pub(super) fn encode_hc_mix_in(
        &self,
        l: &ActLayout,
        hc: &HcWeights,
        res_hc_off: u32,
        mixed_out_off: u32,
        n_batch: u32,
    ) {
        self.metal.encode_hc_combine_snap_norm(
            &self.core_arena,
            &self.act_arena,
            &HcCombineSnapNormParams {
                res_hc_byte_offset: res_hc_off,
                sub_out_byte_offset: 0,
                inject_byte_offset: 0,
                snap_dst_byte_offset: 0,
                xn_out_byte_offset: l.hc_xn.offset(),
                flags: 4, // has_norm only
                w_norm_core_offset: hc.norm.offset,
                n_batch,
                pad0: 0,
            },
        );
        self.encode_hc_down_up_collapse_fused_in(l, hc, mixed_out_off, n_batch);
    }

    pub(super) fn encode_hc_mix(
        &self,
        hc: &HcWeights,
        res_hc_off: u32,
        mixed_out_off: u32,
        n_batch: u32,
    ) {
        self.encode_hc_mix_in(&DECODE_ACT_LAYOUT, hc, res_hc_off, mixed_out_off, n_batch);
    }

    /// Prefetches `layers.1.ple` 16-row `IQ4_NL` N-gram embeddings for linear sequence `batch_tokens` into `l.ple_emb`!
    pub(super) fn prefetch_ple_embeddings_linear_in(
        &mut self,
        l: &ActLayout,
        batch_tokens: &[u32],
    ) {
        let tp = Instant::now();
        let k = batch_tokens.len();
        let base_pos = self.committed_tokens.len();
        let comm = &self.committed_tokens;
        let tok_at = |offset_from_base: isize| -> u32 {
            if offset_from_base >= 0 {
                batch_tokens[offset_from_base as usize]
            } else {
                let back = (-offset_from_base) as usize;
                if base_pos >= back {
                    comm[base_pos - back]
                } else {
                    u32::MAX
                }
            }
        };
        let mut trigrams = Vec::with_capacity(k);
        for t in 0..k {
            let ti = t as isize;
            trigrams.push((tok_at(ti - 2), tok_at(ti - 1), batch_tokens[t]));
        }
        let embs = self.ple_engine.gather_batch_2048(&trigrams);
        for t in 0..k {
            l.ple_emb
                .row_mut_slice(&mut self.act_arena, t)
                .copy_from_slice(&embs[t]);
        }
        self.prof_ple_cpu_ms += tp.elapsed().as_secs_f64() * 1000.0;
    }

    /// Prefetches `layers.1.ple` 16-row `IQ4_NL` N-gram embeddings into `PLE_EMB` BEFORE Layer 0 launches (`0` mid-pipeline GPU stalls!).
    /// Generalized via `TreeRingSchedule::parent_of(t)` (`0` hardcoded `t == 3`!).
    pub(super) fn prefetch_ple_embeddings_cpu(
        &mut self,
        batch_tokens: &[u32],
        sched: TreeRingSchedule,
    ) {
        let tp = Instant::now();
        let k = batch_tokens.len();
        let base_pos = self.committed_tokens.len();
        let comm = &self.committed_tokens;
        let comm_at = |idx_back: usize| -> u32 {
            if base_pos >= idx_back {
                comm[base_pos - idx_back]
            } else {
                u32::MAX
            }
        };
        let mut trigrams = Vec::with_capacity(k);
        for t in 0..k {
            let tok_0 = batch_tokens[t];
            let (tok_m2, tok_m1) = match sched.parent_of(t) {
                None => (comm_at(2), comm_at(1)),
                Some(p1) => {
                    let tok_p1 = batch_tokens[p1];
                    let tok_p2 = match sched.parent_of(p1) {
                        None => comm_at(1),
                        Some(p2) => batch_tokens[p2],
                    };
                    (tok_p2, tok_p1)
                }
            };
            trigrams.push((tok_m2, tok_m1, tok_0));
        }
        let embs = self.ple_engine.gather_batch_2048(&trigrams);
        for t in 0..k {
            DECODE_ACT_LAYOUT
                .ple_emb
                .row_mut_slice(&mut self.act_arena, t)
                .copy_from_slice(&embs[t]);
        }
        self.prof_ple_cpu_ms += tp.elapsed().as_secs_f64() * 1000.0;
    }

    /// Encodes 100% GPU QSA sublayer (`attn_q/k/v` + `indexer q/k` + `simd_shuffle_xor` IMRoPE-64 + Paged `INT8` KV write + 128K FP16 Indexer + IIR + LSE Gate + FA4 + `attn_output`) with ZERO CPU syncs!
    pub(super) fn encode_qsa_sublayer_gpu_in(
        &self,
        l: &ActLayout,
        qsa: &QsaLayerWeights,
        start_pos: usize,
        n_batch: usize,
        sched: TreeRingSchedule,
        trunk_layer_idx: u32,
        check_miss: bool,
        update_iir: bool,
        check_kv_miss: bool,
    ) {
        let nb = n_batch as u32;
        let is_cb = sched.is_cb_mode();
        if !is_cb {
            assert!(
                start_pos + n_batch <= self.max_seq,
                "Context length ({}) exceeded max_seq ({})",
                start_pos + n_batch,
                self.max_seq
            );
        }
        self.metal.begin_concurrent();
        self.encode_core_qgemm(
            qsa.attn_q.offset,
            qsa.attn_q.ggml_type,
            l.cur_2048.offset(),
            l.qsa_q_full.offset(),
            HIDDEN_SIZE,
            QSA_Q_HEADS * QSA_HEAD_DIM * 2,
            nb,
            2,
            1.0,
        );
        self.encode_core_qgemm(
            qsa.attn_k.offset,
            qsa.attn_k.ggml_type,
            l.cur_2048.offset(),
            l.qsa_k_raw.offset(),
            HIDDEN_SIZE,
            QSA_KV_HEADS * QSA_HEAD_DIM,
            nb,
            2,
            1.0,
        );
        self.encode_core_qgemm(
            qsa.attn_v.offset,
            qsa.attn_v.ggml_type,
            l.cur_2048.offset(),
            l.qsa_v_raw.offset(),
            HIDDEN_SIZE,
            QSA_KV_HEADS * QSA_HEAD_DIM,
            nb,
            2,
            1.0,
        );
        if !is_cb {
            self.encode_core_qgemm(
                qsa.idx_q_proj.offset,
                qsa.idx_q_proj.ggml_type,
                l.cur_2048.offset(),
                l.qsa_idx_q.offset(),
                HIDDEN_SIZE,
                IDX_Q_HEADS * IDX_HEAD_DIM,
                nb,
                2,
                1.0,
            );
            self.encode_core_qgemm(
                qsa.idx_k_proj.offset,
                qsa.idx_k_proj.ggml_type,
                l.cur_2048.offset(),
                l.qsa_idx_k.offset(),
                HIDDEN_SIZE,
                IDX_HEAD_DIM,
                nb,
                2,
                1.0,
            );
        }
        self.metal.end_concurrent();

        let (k_off, v_off, idx_raw_off, idx_pool_off, iir_off, pt_off) =
            self.qsa_context_offsets(qsa.qsa_idx);
        let cold_pt_off = self.qsa_cold_pt_offset(qsa.qsa_idx);
        let is_mtp = qsa.qsa_idx >= KV_NUM_TRUNK_QSA;
        let max_sel = QSA_MAX_SEL_STRIDE as u32;
        let (flags, mrope_aux) = if is_cb {
            // Bit 6 (64): Continuous Batching direct-phys KV mode; `mrope_aux` points to `uint4[8]` `(rope_pos, phys_tok, 0, 0)` in `l.pos_thw`!
            (64u32 | ((check_miss as u32) << 2), l.pos_thw.offset())
        } else {
            let (mrope_flags, aux) = self.mrope_flags_and_aux(l.pos_thw.offset(), 0);
            let f = (sched.is_tree as u32)
                | ((is_mtp as u32) << 1)
                | ((check_miss as u32) << 2)
                | ((update_iir as u32) << 3)
                | ((check_kv_miss as u32) << 4)
                | mrope_flags;
            (f, aux)
        };

        self.metal.encode_qsa_gpu_prep(
            &self.core_arena,
            &self.act_arena,
            &self.context_arena,
            k_off,
            v_off,
            idx_raw_off,
            idx_pool_off,
            iir_off,
            pt_off,
            cold_pt_off,
            &QsaGpuPrepParams {
                q_full_byte_offset: l.qsa_q_full.offset(),
                k_raw_byte_offset: l.qsa_k_raw.offset(),
                v_raw_byte_offset: l.qsa_v_raw.offset(),
                idx_q_byte_offset: l.qsa_idx_q.offset(),
                idx_k_byte_offset: l.qsa_idx_k.offset(),
                q_roped_byte_offset: l.qsa_q_roped.offset(),
                gate_out_byte_offset: l.qsa_gate.offset(),
                sel_idx_byte_offset: l.qsa_sel_idx.offset(),
                sel_cnt_byte_offset: l.qsa_sel_cnt.offset(),
                idx_scores_byte_offset: l.qsa_idx_scores.offset(),
                q_norm_core_offset: qsa.attn_q_norm.offset,
                k_norm_core_offset: qsa.attn_k_norm.offset,
                idx_q_norm_core_offset: qsa.idx_q_norm.offset,
                idx_k_norm_core_offset: qsa.idx_k_norm.offset,
                anc_masks_packed: sched.anc_masks_packed,
                pos_depths_packed: sched.pos_depths_packed,
                start_pos: start_pos as u32,
                max_sel,
                n_batch: nb,
                flags,
                trunk_layer_idx,
                miss_info_byte_offset: l.cluster_miss_info.offset(),
                kv_miss_byte_offset: l.qsa_kv_miss_info.offset(),
                max_logical_blocks: if is_mtp {
                    512 | (512 << 20)
                } else {
                    let top_k_blk: u32 = if self.kv_ram_cap >= 4096 {
                        512
                    } else {
                        ((self.kv_ram_cap / 8).clamp(64, 512)) as u32
                    };
                    (self.allocated_logical_blocks as u32) | (top_k_blk << 20)
                },
                gate_eps: self.effective_gate_eps(),
                gate_alpha: self.kv_slab.gate_alpha,
                mrope_aux,
            },
        );

        let (fa4_sel_idx_off, fa4_sel_cnt_off) = if is_cb {
            // Persistent CB selection list untouched across layers `0..39`:
            // - `DECODE_ACT_LAYOUT` (`M<=8`): `mtp_short_logits` (`256 KiB` > `131 KiB`)
            // - `PREFILL_ACT_LAYOUT` (`M=9..32`): `h_nextn_snaps` (`2.0 MiB` > `525 KiB`)
            let base = if l.max_batch > super::config::MAX_BATCH {
                l.h_nextn_snaps.offset()
            } else {
                l.mtp_short_logits.offset()
            };
            (base + 256, base)
        } else {
            (l.qsa_sel_idx.offset(), l.qsa_sel_cnt.offset())
        };
        self.metal.encode_fa4_qsa(
            &self.act_arena,
            &self.context_arena,
            self.kv_slab.cold_kv_arena(),
            k_off,
            v_off,
            &Fa4QsaParams {
                q_byte_offset: l.qsa_q_roped.offset(),
                gate_byte_offset: l.qsa_gate.offset(),
                sel_idx_byte_offset: fa4_sel_idx_off,
                sel_cnt_byte_offset: fa4_sel_cnt_off,
                out_byte_offset: l.qsa_gated_out.offset(),
                max_sel,
                n_batch: nb,
                kq_scale_log2: (1.0f32 / (QSA_HEAD_DIM as f32).sqrt()) * LOG2_E,
            },
        );

        self.encode_core_qgemm(
            qsa.attn_output.offset,
            qsa.attn_output.ggml_type,
            l.qsa_gated_out.offset(),
            l.sub_out.offset(),
            QSA_Q_HEADS * QSA_HEAD_DIM,
            HIDDEN_SIZE,
            nb,
            2,
            1.0,
        );
    }

    #[inline]
    pub(super) fn encode_qsa_sublayer_gpu(
        &self,
        qsa: &QsaLayerWeights,
        start_pos: usize,
        n_batch: usize,
        sched: TreeRingSchedule,
        trunk_layer_idx: u32,
        check_miss: bool,
        update_iir: bool,
        check_kv_miss: bool,
    ) {
        self.encode_qsa_sublayer_gpu_in(
            &DECODE_ACT_LAYOUT,
            qsa,
            start_pos,
            n_batch,
            sched,
            trunk_layer_idx,
            check_miss,
            update_iir,
            check_kv_miss,
        );
    }

    /// Encodes Step 1 of Decode trunk layer `il` (`[PLE] + HC_Attn + GDN/QSA + HC_FFN + Router + Shexp_GateUp + Shexp_Down`)
    /// with ZERO dependency on `expert_cache.arenas` (reads only pinned `core_arena`!).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_decode_layer_step1(
        &self,
        il: usize,
        start_pos: usize,
        n_batch: usize,
        save_entry_snapshot: bool,
        sched: TreeRingSchedule,
        update_iir: bool,
        check_kv_miss: bool,
        has_prev_ffn_combine: bool,
        run_shexp_down: bool,
    ) {
        let l = &DECODE_ACT_LAYOUT;
        let nb = n_batch as u32;
        let lw = &self.layers[il];
        let ring_base = if sched.is_cb_mode() {
            sched.cb_base_slot()
        } else {
            self.ring_slot as u32
        };

        // 1) Fused Layer Entry `[optional prev FFN combine] + [optional LAYER_ENTRY_RES_HC[il] snap] + hc_attn.norm` + `hc_attn down/up/collapse`!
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
            self.encode_hc_mix(&lw.hc_attn, l.res_hc.offset(), l.cur_2048.offset(), nb);
        } else {
            let do_snap = save_entry_snapshot && (il == 0 || has_prev_ffn_combine);
            let snap_off = if do_snap {
                l.layer_entry_res_hc.row_offset(il)
            } else {
                0
            };
            let entry_flags = (has_prev_ffn_combine as u32) | ((do_snap as u32) << 1) | 4u32;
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
            self.encode_hc_down_up_collapse_fused(&lw.hc_attn, l.cur_2048.offset(), nb);
        }

        // 2) `GDN` (`Z_R FP16 Ring`) or `QSA` (`INT8 Group-64 + GPU Indexer`) -> `SUB_OUT`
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
                    2,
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
                    2,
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
                        wy_a_inv_byte_offset: 0,
                        wy_w_byte_offset: 0,
                        wy_u_byte_offset: 0,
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
                    2,
                    1.0,
                );
            }
            SublayerKind::Qsa(qsa) => {
                self.encode_qsa_sublayer_gpu(
                    &qsa,
                    start_pos,
                    n_batch,
                    sched,
                    il as u32,
                    true,
                    update_iir,
                    check_kv_miss,
                );
            }
        }

        // 3) Fused Mid-Layer `[hc_attn combine + hc_ffn.norm]` + `hc_ffn down/up/collapse` -> `CUR_2048`!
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
        self.encode_hc_down_up_collapse_fused(&lw.hc_ffn, l.cur_2048.offset(), nb);

        // 4) Concurrent Router + Shared Expert Gate/Up/SiLU!
        self.metal.begin_concurrent();
        self.encode_core_qgemm(
            lw.router_inp.offset,
            lw.router_inp.ggml_type,
            l.cur_2048.offset(),
            l.router_logits.offset(),
            HIDDEN_SIZE,
            NUM_EXPERTS,
            nb,
            2,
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
            2,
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

        if run_shexp_down {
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
        }
    }

    /// Encodes Step 2 of Decode trunk layer `il`: GPU Router Invert (`check_miss = 0` for Zero-Replay
    /// Layer-Pipelined Decode!) + Unique-Expert MoE execution + Layer-0 HC combine.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_decode_layer_moe_only(
        &self,
        il: usize,
        n_batch: usize,
        mandatory_k: usize,
        min_gate_mass: f32,
        save_entry_snapshot: bool,
        check_miss_flag: u32,
    ) {
        let l = &DECODE_ACT_LAYOUT;
        let nb = n_batch as u32;
        let is_pinned = self.expert_cache.is_layer_pinned(il);
        let eff_k = if is_pinned {
            TOP_K_EXPERTS
        } else {
            mandatory_k
        };
        let lmeta = self.expert_cache.hdr.layers[il];

        self.metal.encode_gpu_router_only(
            &self.act_arena,
            &self.expert_cache.offset_table_arena,
            &GpuRouterParams {
                logits_byte_offset: l.router_logits.offset(),
                unique_tasks_byte_offset: l.unique_moe_tasks.offset(),
                unique_count_byte_offset: l.unique_moe_count.offset(),
                miss_info_byte_offset: l.cluster_miss_info.offset(),
                layer_idx: il as u32,
                table_base_idx: (il * NUM_EXPERTS) as u32,
                mandatory_k: eff_k as u32,
                n_batch: nb,
                check_miss: check_miss_flag,
                min_gate_mass,
                inter_size: INTER_SIZE as u32,
            },
        );
        self.metal.encode_unique_moe_exec_only(
            self.expert_cache.arena_for_layer(il),
            &self.act_arena,
            &UniqueMoeLayerParams {
                x_byte_offset: l.cur_2048.offset(),
                inter_byte_offset: l.moe_inter.offset(),
                y_byte_offset: l.ffn_out.offset(),
                unique_tasks_byte_offset: l.unique_moe_tasks.offset(),
                unique_count_byte_offset: l.unique_moe_count.offset(),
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
            MAX_UNIQUE_MOE_TASKS as u32,
        );
        if il == 0 {
            let l1_snap = if save_entry_snapshot {
                l.layer_entry_res_hc.row_offset(1)
            } else {
                0
            };
            self.metal.encode_hc_combine_snap_norm(
                &self.core_arena,
                &self.act_arena,
                &HcCombineSnapNormParams {
                    res_hc_byte_offset: l.res_hc.offset(),
                    sub_out_byte_offset: l.ffn_out.offset(),
                    inject_byte_offset: l.hc_inject.offset(),
                    snap_dst_byte_offset: l1_snap,
                    xn_out_byte_offset: 0,
                    flags: 1 | ((save_entry_snapshot as u32) << 1),
                    w_norm_core_offset: 0,
                    n_batch: nb,
                    pad0: 0,
                },
            );
        }
    }

    /// Encodes ONLY `UniqueMoE` execution reading pre-populated `unique_moe_tasks` / `unique_moe_count`
    /// from `act_arena` (skips `qwen4_gpu_router_invert`!), optionally followed by Layer-0 `hc_combine`.
    /// Used by Intra-Layer Split Resident || Missing Overlap (`Wave A` resident pass & `Wave B` cold pass).
    pub(super) fn encode_decode_layer_moe_exec_prebuilt(
        &self,
        il: usize,
        n_batch: usize,
        run_l0_hc_combine: bool,
    ) {
        let l = &DECODE_ACT_LAYOUT;
        let nb = n_batch as u32;
        let lmeta = self.expert_cache.hdr.layers[il];

        self.metal.encode_unique_moe_exec_only(
            self.expert_cache.arena_for_layer(il),
            &self.act_arena,
            &UniqueMoeLayerParams {
                x_byte_offset: l.cur_2048.offset(),
                inter_byte_offset: l.moe_inter.offset(),
                y_byte_offset: l.ffn_out.offset(),
                unique_tasks_byte_offset: l.unique_moe_tasks.offset(),
                unique_count_byte_offset: l.unique_moe_count.offset(),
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
            MAX_UNIQUE_MOE_TASKS as u32,
        );
        if run_l0_hc_combine && il == 0 {
            self.metal.encode_hc_combine_snap_norm(
                &self.core_arena,
                &self.act_arena,
                &HcCombineSnapNormParams {
                    res_hc_byte_offset: l.res_hc.offset(),
                    sub_out_byte_offset: l.ffn_out.offset(),
                    inject_byte_offset: l.hc_inject.offset(),
                    snap_dst_byte_offset: 0,
                    xn_out_byte_offset: 0,
                    flags: 1,
                    w_norm_core_offset: 0,
                    n_batch: nb,
                    pad0: 0,
                },
            );
        }
    }

    /// Encodes one full trunk layer `il` (`0..40`) 100% on Metal GPU with Phase B2 Mega-Fusion (`-360` GPU barriers, `0` `HC_GATE` DRAM)!
    pub(super) fn encode_trunk_layer_gpu(
        &self,
        il: usize,
        start_pos: usize,
        n_batch: usize,
        mandatory_k: usize,
        min_gate_mass: f32,
        save_entry_snapshot: bool,
        sched: TreeRingSchedule,
        update_iir: bool,
        check_kv_miss: bool,
        has_prev_ffn_combine: bool,
        is_spec_draft: bool,
    ) {
        self.encode_decode_layer_step1(
            il,
            start_pos,
            n_batch,
            save_entry_snapshot,
            sched,
            update_iir,
            check_kv_miss,
            has_prev_ffn_combine,
            false,
        );
        let l = &DECODE_ACT_LAYOUT;
        let nb = n_batch as u32;
        let lw = &self.layers[il];
        let is_pinned = self.expert_cache.is_layer_pinned(il);
        let eff_k = if is_pinned {
            TOP_K_EXPERTS
        } else {
            mandatory_k
        };
        let lmeta = self.expert_cache.hdr.layers[il];

        // Wave 2: Run `qwen4_shexp_down_gated` CONCURRENTLY with `qwen4_gpu_router_invert` (`0` 1-TG router idle stall!)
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
        self.metal.encode_gpu_router_only(
            &self.act_arena,
            &self.expert_cache.offset_table_arena,
            &GpuRouterParams {
                logits_byte_offset: l.router_logits.offset(),
                unique_tasks_byte_offset: l.unique_moe_tasks.offset(),
                unique_count_byte_offset: l.unique_moe_count.offset(),
                miss_info_byte_offset: l.cluster_miss_info.offset(),
                layer_idx: il as u32,
                table_base_idx: (il * NUM_EXPERTS) as u32,
                mandatory_k: eff_k as u32,
                n_batch: nb,
                check_miss: (if is_pinned { 0u32 } else { 1u32 })
                    | (if is_spec_draft { 2u32 } else { 0u32 }),
                min_gate_mass,
                inter_size: INTER_SIZE as u32,
            },
        );
        self.metal.end_concurrent();

        // Wave 3 & 4: Execute Unique-Expert Gate+Up+SiLU & Down+Accumulate into `FFN_OUT`
        self.metal.encode_unique_moe_exec_only(
            self.expert_cache.arena_for_layer(il),
            &self.act_arena,
            &UniqueMoeLayerParams {
                x_byte_offset: l.cur_2048.offset(),
                inter_byte_offset: l.moe_inter.offset(),
                y_byte_offset: l.ffn_out.offset(),
                unique_tasks_byte_offset: l.unique_moe_tasks.offset(),
                unique_count_byte_offset: l.unique_moe_count.offset(),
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
            MAX_UNIQUE_MOE_TASKS as u32,
        );

        if il == 0 {
            let l1_snap = if save_entry_snapshot {
                l.layer_entry_res_hc.row_offset(1)
            } else {
                0
            };
            self.metal.encode_hc_combine_snap_norm(
                &self.core_arena,
                &self.act_arena,
                &HcCombineSnapNormParams {
                    res_hc_byte_offset: l.res_hc.offset(),
                    sub_out_byte_offset: l.ffn_out.offset(),
                    inject_byte_offset: l.hc_inject.offset(),
                    snap_dst_byte_offset: l1_snap,
                    xn_out_byte_offset: 0,
                    flags: 1 | ((save_entry_snapshot as u32) << 1),
                    w_norm_core_offset: 0,
                    n_batch: nb,
                    pad0: 0,
                },
            );
        }
    }

    pub(super) fn encode_trunk_head_and_argmax(
        &mut self,
        n_batch: usize,
        skip_on_miss: bool,
        mode: HeadEvalMode,
        has_pending_ffn_combine: bool,
    ) {
        let l = &DECODE_ACT_LAYOUT;
        let nb = n_batch as u32;
        let need_logits = mode != HeadEvalMode::SkipLogits;
        // Fuse `[Layer 39 FFN combine] + [RES_HC -> H_NEXTN_SNAPS] + [optional output_hc.norm]` into ONE single dispatch!
        let flags = (has_pending_ffn_combine as u32) | 2u32 | ((need_logits as u32) << 2);
        self.metal.encode_hc_combine_snap_norm(
            &self.core_arena,
            &self.act_arena,
            &HcCombineSnapNormParams {
                res_hc_byte_offset: l.res_hc.offset(),
                sub_out_byte_offset: l.ffn_out.offset(),
                inject_byte_offset: l.hc_inject.offset(),
                snap_dst_byte_offset: l.h_nextn_snaps.offset(),
                xn_out_byte_offset: l.hc_xn.offset(),
                flags,
                w_norm_core_offset: self.output_hc.norm.offset,
                n_batch: nb,
                pad0: 0,
            },
        );
        if !need_logits {
            return;
        }
        self.encode_hc_down_up_collapse_fused(&self.output_hc, l.cur_2048.offset(), nb);
        let active_sl = self.active_shortlist_len() as u32;
        let exact_sl = self.exact_shortlist_len() as u32;
        let (head_off, n_vocab_gemm, n_vocab_scan, is_full) = match mode {
            HeadEvalMode::ShortlistStage1 => {
                self.last_head_used_shortlist = true;
                (self.shortlist.head_q6k_offset, active_sl, exact_sl, 0u32)
            }
            HeadEvalMode::Full248K => {
                self.last_head_used_shortlist = false;
                (
                    self.output_weight.offset,
                    VOCAB_SIZE as u32,
                    VOCAB_SIZE as u32,
                    1u32,
                )
            }
            HeadEvalMode::SkipLogits => unreachable!(),
        };
        self.encode_core_qgemm(
            head_off,
            self.output_weight.ggml_type,
            l.cur_2048.offset(),
            l.logits_out.offset(),
            HIDDEN_SIZE,
            n_vocab_gemm as usize,
            nb,
            if skip_on_miss { 2 } else { 0 },
            1.0,
        );
        self.metal.encode_full_argmax(
            &self.act_arena,
            &FullArgmaxParams {
                logits_byte_offset: l.logits_out.offset(),
                out_slots_byte_offset: l.verify_argmax.offset(),
                vocab_size: n_vocab_scan,
                n_batch: nb,
                is_full_vocab: is_full,
                logits_row_stride: n_vocab_gemm,
            },
        );
    }

    #[inline]
    pub fn clear_cluster_miss_info(&mut self) {
        let ptr = unsafe {
            self.act_arena
                .as_mut_ptr()
                .add(act_off::CLUSTER_MISS_INFO as usize) as *mut ClusterMissInfo
        };
        let kptr = unsafe {
            self.act_arena
                .as_mut_ptr()
                .add(act_off::QSA_KV_MISS_INFO as usize) as *mut KvMissInfo
        };
        unsafe {
            (*ptr).first_miss_layer = u32::MAX;
            (*ptr).missing_bitmap.fill(0);
            (*ptr).used_bitmap.fill(0);
            (*ptr).high_mass_bitmap.fill(0);
            (*kptr).first_miss_qsa_layer = u32::MAX;
            (*kptr).gate_skips = 0;
            (*kptr).gate_triggers = 0;
            (*kptr).miss_page_bitmap.fill(0);
        }
    }

    #[inline]
    pub(super) fn read_kv_miss_info(&mut self) -> (u32, Vec<usize>) {
        let kinfo = unsafe {
            *(self
                .act_arena
                .as_ptr()
                .add(act_off::QSA_KV_MISS_INFO as usize) as *const KvMissInfo)
        };
        self.kv_slab.total_gate_skips += kinfo.gate_skips as u64;
        self.kv_slab.total_gate_triggers += kinfo.gate_triggers as u64;
        let first_qsa = kinfo.first_miss_qsa_layer;
        if first_qsa >= NUM_TRUNK_LAYERS as u32 {
            return (u32::MAX, Vec::new());
        }
        let mut pages = Vec::new();
        for (wi, &word) in kinfo.miss_page_bitmap.iter().enumerate() {
            let mut bits = word;
            while bits != 0 {
                let b = bits.trailing_zeros() as usize;
                pages.push(wi * 32 + b);
                bits &= bits - 1;
            }
        }
        (first_qsa, pages)
    }

    #[inline]
    pub(super) fn read_and_touch_miss_info(
        &mut self,
        layer_range: core::ops::Range<usize>,
    ) -> (u32, Vec<(usize, usize)>) {
        let info = unsafe {
            *(self
                .act_arena
                .as_ptr()
                .add(act_off::CLUSTER_MISS_INFO as usize) as *const ClusterMissInfo)
        };
        let first_miss = info.first_miss_layer;
        // Always update Lagrange-GDSF utility scores & `last_high_mass_bitmap` on all layers that executed!
        let valid_end = (first_miss as usize).min(layer_range.end);
        let hm_end = if (first_miss as usize) >= layer_range.start
            && (first_miss as usize) < layer_range.end
        {
            (first_miss as usize) + 1
        } else {
            valid_end
        };
        if hm_end > layer_range.start {
            for il in layer_range.start..hm_end {
                self.last_high_mass_bitmap[il * 8..(il + 1) * 8]
                    .copy_from_slice(&info.high_mass_bitmap[il * 8..(il + 1) * 8]);
            }
        }
        if valid_end > layer_range.start {
            let mut slice_used = [0u32; 40 * 8];
            for il in layer_range.start..valid_end {
                slice_used[il * 8..(il + 1) * 8]
                    .copy_from_slice(&info.used_bitmap[il * 8..(il + 1) * 8]);
            }
            self.expert_cache.record_gpu_used_bitmap(
                &slice_used,
                &self.last_high_mass_bitmap,
                valid_end,
            );
            if valid_end == NUM_TRUNK_LAYERS {
                self.markov_preloader
                    .observe_high_mass(&self.last_high_mass_bitmap, valid_end);
            }
        }
        let mut reqs = Vec::new();
        for il in layer_range {
            for word_i in 0..8 {
                let mut bits = info.missing_bitmap[il * 8 + word_i];
                while bits != 0 {
                    let b = bits.trailing_zeros() as usize;
                    reqs.push((il, word_i * 32 + b));
                    bits &= bits - 1;
                }
            }
        }
        (first_miss, reqs)
    }
}
