#![allow(clippy::needless_range_loop, dead_code)]

use crate::fa4_neon::{flash_attention4_qsa_int8_gqa_neon, Fa4Stats, Int8Group64Head256};
use crate::gguf::GgmlType;
use crate::io_cache::AsymmetricExpertCache;
use crate::quant_neon::{
    axpy_f32_neon, dot_f32_neon, gemm_batch_quant_parallel_neon, gemv_quant_neon, quantize_row_q8,
    rmsnorm_f32_neon, softmax_inplace, ActQ8Block,
};

pub const HIDDEN_SIZE: usize = 2048;
pub const HC_STREAMS: usize = 4;
pub const HC_WIDTH: usize = HIDDEN_SIZE * HC_STREAMS; // 8192
pub const HC_LOWRANK: usize = 256;

pub const GDN_KEY_HEADS: usize = 16;
pub const GDN_VAL_HEADS: usize = 32;
pub const GDN_HEAD_DIM: usize = 128;
pub const GDN_CONV_KERNEL: usize = 4;
pub const GDN_CONV_CHANNELS: usize = (GDN_KEY_HEADS * 2 + GDN_VAL_HEADS) * GDN_HEAD_DIM; // 2048 + 2048 + 4096 = 8192
pub const GDN_RING_SLOTS: usize = 5; // 1 committed anchor + 4 candidate Verify tokens -> O(1) zero-copy rollback!

pub const QSA_Q_HEADS: usize = 16;
pub const QSA_KV_HEADS: usize = 2;
pub const QSA_HEAD_DIM: usize = 256;
pub const QSA_ROPE_DIM: usize = 64; // partial_rotary_factor = 0.25 * 256 = 64
pub const QSA_BLOCK_SIZE: usize = 4;

/// `4-Stream Low-Rank Hyper-Connection` (`hc_count = 4, hc_lowrank = 256`, `dims=[8192, 260]` & `[256, 8192]`).
pub struct HyperConnectionWeights {
    pub norm_w: Vec<f32>,        // [8192]
    pub down_inject_q8: Vec<u8>, // Q8_0 [260 rows x 8192 cols] (256 low-rank + 4 stream mix weights)
    pub up_q8: Vec<u8>,          // Q8_0 [8192 rows x 256 cols]
}

impl HyperConnectionWeights {
    /// Batched Multi-Core NEON `4-Stream Hyper-Connection` Input Mixer across `1..=4` tokens in ONE weight sweep!
    pub fn prepare_sublayer_batch(
        &self,
        hc_batch: &[[f32; HC_WIDTH]],
        sublayer_in: &mut [[f32; HIDDEN_SIZE]],
        lowrank_out: &mut [[f32; HC_LOWRANK]],
    ) {
        let k = hc_batch.len();
        let mut normed_all = vec![[0.0f32; HC_WIDTH]; k];
        let mut q8_all = vec![
            [ActQ8Block {
                qs: [0; 32],
                d: 0.0,
                sum_q: 0
            }; HC_WIDTH / 32];
            k
        ];
        for s in 0..k {
            rmsnorm_f32_neon(&mut normed_all[s], &hc_batch[s], &self.norm_w, 1e-6);
            quantize_row_q8(&normed_all[s], &mut q8_all[s]);
        }
        let nf_refs: Vec<&[f32]> = normed_all.iter().map(|r| &r[..]).collect();
        let nq_refs: Vec<&[ActQ8Block]> = q8_all.iter().map(|r| &r[..]).collect();
        let stride = HC_LOWRANK + HC_STREAMS;
        let mut proj_flat = vec![0.0f32; k * stride];
        gemm_batch_quant_parallel_neon(
            GgmlType::Q8_0,
            &self.down_inject_q8,
            HC_WIDTH,
            stride,
            &nf_refs,
            &nq_refs,
            &mut proj_flat,
            6,
        );

        for s in 0..k {
            let p = &proj_flat[s * stride..(s + 1) * stride];
            lowrank_out[s].copy_from_slice(&p[0..HC_LOWRANK]);
            let mut alpha = [
                p[HC_LOWRANK],
                p[HC_LOWRANK + 1],
                p[HC_LOWRANK + 2],
                p[HC_LOWRANK + 3],
            ];
            softmax_inplace(&mut alpha);
            sublayer_in[s].fill(0.0);
            for st in 0..HC_STREAMS {
                axpy_f32_neon(
                    &mut sublayer_in[s],
                    alpha[st],
                    &hc_batch[s][st * HIDDEN_SIZE..(st + 1) * HIDDEN_SIZE],
                );
            }
        }
    }

    /// Batched Multi-Core NEON `4-Stream Hyper-Connection` Output Injector across `1..=4` tokens in ONE weight sweep!
    pub fn inject_sublayer_batch(
        &self,
        hc_batch: &mut [[f32; HC_WIDTH]],
        sublayer_out: &[[f32; HIDDEN_SIZE]],
        lowrank_in: &[[f32; HC_LOWRANK]],
    ) {
        let k = hc_batch.len();
        let mut lr_q8 = vec![
            [ActQ8Block {
                qs: [0; 32],
                d: 0.0,
                sum_q: 0
            }; HC_LOWRANK / 32];
            k
        ];
        for s in 0..k {
            quantize_row_q8(&lowrank_in[s], &mut lr_q8[s]);
        }
        let lf_refs: Vec<&[f32]> = lowrank_in.iter().map(|r| &r[..]).collect();
        let lq_refs: Vec<&[ActQ8Block]> = lr_q8.iter().map(|r| &r[..]).collect();
        let mut cross_flat = vec![0.0f32; k * HC_WIDTH];
        gemm_batch_quant_parallel_neon(
            GgmlType::Q8_0,
            &self.up_q8,
            HC_LOWRANK,
            HC_WIDTH,
            &lf_refs,
            &lq_refs,
            &mut cross_flat,
            6,
        );

        for s in 0..k {
            axpy_f32_neon(
                &mut hc_batch[s],
                0.25,
                &cross_flat[s * HC_WIDTH..(s + 1) * HC_WIDTH],
            );
            for st in 0..HC_STREAMS {
                let dst = &mut hc_batch[s][st * HIDDEN_SIZE..(st + 1) * HIDDEN_SIZE];
                axpy_f32_neon(dst, 0.25, &sublayer_out[s]);
            }
        }
    }
}

/// One slot of a `Gated DeltaNet` layer's state: BOTH recurrent matrix `S` (`32 × 128 × 128` `FP32`)
/// AND causal `Short Conv1d (k=4)` history (`3 × 8192` `FP32`)!
#[derive(Clone)]
pub struct GdnSlotState {
    /// Layout: `[head: 0..32][v_idx: 0..128][k_idx: 0..128]` contiguous for 128-wide NEON dot/FMA!
    pub s_mat: Vec<f32>,
    /// Last `GDN_CONV_KERNEL - 1 = 3` pre-conv vectors of `[Q(2048) | K(2048) | V(4096)]` (`3 × 8192`).
    pub conv_hist: Vec<f32>,
}

impl GdnSlotState {
    pub fn new_zero() -> Self {
        Self {
            s_mat: vec![0.0f32; GDN_VAL_HEADS * GDN_HEAD_DIM * GDN_HEAD_DIM],
            conv_hist: vec![0.0f32; (GDN_CONV_KERNEL - 1) * GDN_CONV_CHANNELS],
        }
    }
}

/// `5-Slot Zero-Copy Ring Buffer` across all 30 `Gated DeltaNet` layers + `layers.1.ple` short-conv history!
/// - `anchor_slot` points to the last verified committed state.
/// - During `K = 4` Verify, candidate states `0..4` are written into the other 4 slots in parallel.
/// - Upon Rejection Sampling accepting `m` tokens (`m in 1..=4`), `commit(target_slot)` swaps `anchor_slot` in `O(1)` (`0 ns`, `0 byte copy`)!
pub struct FiveSlotGdnArena {
    pub num_gdn_layers: usize,
    pub anchor_slot: usize,
    /// `[gdn_layer_idx][slot: 0..5]`
    pub layers: Vec<[GdnSlotState; GDN_RING_SLOTS]>,
    /// `layers.1.ple` causal `conv1d (k=4)` history per slot: `[slot: 0..5][3 * 2048]`
    pub ple_conv_hist: [Vec<f32>; GDN_RING_SLOTS],
}

impl FiveSlotGdnArena {
    pub fn new(num_gdn_layers: usize) -> Self {
        let mut layers = Vec::with_capacity(num_gdn_layers);
        for _ in 0..num_gdn_layers {
            layers.push(std::array::from_fn(|_| GdnSlotState::new_zero()));
        }
        let ple_conv_hist = std::array::from_fn(|_| vec![0.0f32; 3 * HIDDEN_SIZE]);
        Self {
            num_gdn_layers,
            anchor_slot: 0,
            layers,
            ple_conv_hist,
        }
    }

    /// Returns the 4 free working slot indices distinct from `anchor_slot`.
    #[inline]
    pub fn candidate_slots(&self) -> [usize; 4] {
        let mut out = [0usize; 4];
        let mut idx = 0;
        for s in 0..GDN_RING_SLOTS {
            if s != self.anchor_slot {
                out[idx] = s;
                idx += 1;
            }
        }
        out
    }

    /// Zero-copy `O(1)` state commit / rollback!
    #[inline]
    pub fn commit_slot(&mut self, winning_slot: usize) {
        assert!(winning_slot < GDN_RING_SLOTS);
        self.anchor_slot = winning_slot;
    }

    /// **Strata-Inspired Message-Boundary Recurrent State Snapshot** (`MESSAGE_BOUNDARY_CACHE.md`):
    /// Saves the exact committed 30-layer GDN `S_t` + `Conv1d` + `PLE Conv` state at turn boundaries
    /// so multi-turn edits/regenerations never re-prefill the 30 linear-attention layers from token 0!
    pub fn snapshot_turn_boundary(&self) -> (Vec<GdnSlotState>, Vec<f32>) {
        let gdn_snap = self
            .layers
            .iter()
            .map(|s| s[self.anchor_slot].clone())
            .collect();
        let ple_snap = self.ple_conv_hist[self.anchor_slot].clone();
        (gdn_snap, ple_snap)
    }

    pub fn restore_turn_boundary(&mut self, snap: &(Vec<GdnSlotState>, Vec<f32>)) {
        for (l, slot_arr) in self.layers.iter_mut().enumerate() {
            slot_arr[self.anchor_slot] = snap.0[l].clone();
        }
        self.ple_conv_hist[self.anchor_slot].copy_from_slice(&snap.1);
    }

    pub fn ram_bytes(&self) -> usize {
        self.num_gdn_layers
            * GDN_RING_SLOTS
            * (GDN_VAL_HEADS * GDN_HEAD_DIM * GDN_HEAD_DIM + 3 * GDN_CONV_CHANNELS)
            * 4
            + GDN_RING_SLOTS * 3 * HIDDEN_SIZE * 4
    }
}

pub struct GatedDeltaNetWeights {
    pub qkvz_type: GgmlType,
    pub qkvz_w: Vec<u8>, // [12288 rows x 2048 cols] -> Q(2048), K(2048), V(4096), Z_gate(4096)
    pub beta_alpha_w: Vec<u8>, // BF16 [64 rows x 2048 cols] -> 32 beta + 32 alpha decay gates
    pub conv1d_w: Vec<f32>, // [8192 x 4] depthwise causal conv1d
    pub ssm_a: Vec<f32>, // [32]
    pub ssm_dt_bias: Vec<f32>, // [32]
    pub ssm_norm_w: Vec<f32>, // [128] per-head RMSNorm
    pub out_type: GgmlType,
    pub out_w: Vec<u8>, // [2048 rows x 4096 cols]
}

impl GatedDeltaNetWeights {
    /// Factored $O(2 d^2)$ ARM64 NEON Chunkwise Verify Step (`1..=4` tokens):
    /// Reads `slots[anchor_slot]`, writes each step's exact recurrent state `S_t` + `Conv1d` history
    /// into `cand_slots[t]` (`t = 0..batch_k`), and outputs `[batch_k][2048]`.
    pub fn forward_chunk_verify_neon(
        &self,
        slots: &mut [GdnSlotState; GDN_RING_SLOTS],
        anchor_slot: usize,
        cand_slots: &[usize],
        x_batch: &[[f32; HIDDEN_SIZE]],
        out_batch: &mut [[f32; HIDDEN_SIZE]],
    ) {
        let k_len = x_batch.len();
        assert!(k_len >= 1 && k_len <= 4);

        // 1) Batched Multi-Core NEON QKVZ [2048 -> 12288] across all `k_len` tokens in ONE weight read!
        let mut x_q8_all = vec![
            [ActQ8Block {
                qs: [0; 32],
                d: 0.0,
                sum_q: 0
            }; HIDDEN_SIZE / 32];
            k_len
        ];
        for step in 0..k_len {
            quantize_row_q8(&x_batch[step], &mut x_q8_all[step]);
        }
        let x_f32_refs: Vec<&[f32]> = x_batch.iter().map(|r| &r[..]).collect();
        let x_q8_refs: Vec<&[ActQ8Block]> = x_q8_all.iter().map(|r| &r[..]).collect();

        let mut qkvz_batch = vec![0.0f32; k_len * 12_288];
        gemm_batch_quant_parallel_neon(
            self.qkvz_type,
            &self.qkvz_w,
            HIDDEN_SIZE,
            12_288,
            &x_f32_refs,
            &x_q8_refs,
            &mut qkvz_batch,
            8,
        );

        let mut prev_slot = anchor_slot;
        let mut ba_logits = [0.0f32; 64];
        let mut conv_out = vec![0.0f32; GDN_CONV_CHANNELS];
        let mut y_heads_batch = vec![[0.0f32; GDN_VAL_HEADS * GDN_HEAD_DIM]; k_len];

        for step in 0..k_len {
            let dst_slot = cand_slots[step];
            // Zero-allocation in-place slot copy via `split_at_mut` (`0` heap malloc/free!)
            if dst_slot != prev_slot {
                if prev_slot < dst_slot {
                    let (left, right) = slots.split_at_mut(dst_slot);
                    right[0].s_mat.copy_from_slice(&left[prev_slot].s_mat);
                    right[0]
                        .conv_hist
                        .copy_from_slice(&left[prev_slot].conv_hist);
                } else {
                    let (left, right) = slots.split_at_mut(prev_slot);
                    left[dst_slot].s_mat.copy_from_slice(&right[0].s_mat);
                    left[dst_slot]
                        .conv_hist
                        .copy_from_slice(&right[0].conv_hist);
                }
            }

            let qkvz = &qkvz_batch[step * 12_288..(step + 1) * 12_288];
            gemv_quant_neon(
                GgmlType::BF16,
                &self.beta_alpha_w,
                HIDDEN_SIZE,
                64,
                &x_batch[step],
                &x_q8_all[step],
                &mut ba_logits,
            );

            // 2) Causal Depthwise Short Conv1d (kernel=4) + Fast FA4 Base-2 SiLU + Ring History Update
            let st = &mut slots[dst_slot];
            for ch in 0..GDN_CONV_CHANNELS {
                let h0 = st.conv_hist[ch];
                let h1 = st.conv_hist[GDN_CONV_CHANNELS + ch];
                let h2 = st.conv_hist[2 * GDN_CONV_CHANNELS + ch];
                let cur = qkvz[ch];
                let w_base = ch * 4;
                let c = (h0 * self.conv1d_w[w_base]
                    + h1 * self.conv1d_w[w_base + 1]
                    + h2 * self.conv1d_w[w_base + 2]
                    + cur * self.conv1d_w[w_base + 3])
                    .clamp(-30.0, 30.0);
                conv_out[ch] =
                    c / (1.0 + crate::fa4_neon::fa4_exp2_scalar(-c * crate::fa4_neon::LOG2_E));
            }
            st.conv_hist
                .copy_within(GDN_CONV_CHANNELS..3 * GDN_CONV_CHANNELS, 0);
            st.conv_hist[2 * GDN_CONV_CHANNELS..3 * GDN_CONV_CHANNELS]
                .copy_from_slice(&qkvz[0..GDN_CONV_CHANNELS]);

            // 3) Parallel Factored O(2*d^2) NEON Rank-1 Gated Delta Rule across 32 Value Heads (8 workers x 4 heads!)
            let q_all = &conv_out[0..2048];
            let k_all = &conv_out[2048..4096];
            let v_all = &conv_out[4096..8192];
            let z_all = &qkvz[8192..12288];

            let s_base_ptr = st.s_mat.as_mut_ptr() as usize;
            let y_base_ptr = y_heads_batch[step].as_mut_ptr() as usize;
            let ssm_a_ref = &self.ssm_a;
            let ssm_dt_ref = &self.ssm_dt_bias;
            let ssm_norm_ref = &self.ssm_norm_w;

            crate::quant_neon::neon_parallel_for(8, |grp| {
                let vh_start = grp * 4;
                for vh in vh_start..(vh_start + 4) {
                    let kh = vh / 2;
                    let q_raw = &q_all[kh * GDN_HEAD_DIM..(kh + 1) * GDN_HEAD_DIM];
                    let k_raw = &k_all[kh * GDN_HEAD_DIM..(kh + 1) * GDN_HEAD_DIM];
                    let v_h = &v_all[vh * GDN_HEAD_DIM..(vh + 1) * GDN_HEAD_DIM];
                    let z_h = &z_all[vh * GDN_HEAD_DIM..(vh + 1) * GDN_HEAD_DIM];

                    let q_inv = 1.0 / (dot_f32_neon(q_raw, q_raw) + 1e-6).sqrt();
                    let k_inv = 1.0 / (dot_f32_neon(k_raw, k_raw) + 1e-6).sqrt();
                    let mut q_h = [0.0f32; GDN_HEAD_DIM];
                    let mut k_h = [0.0f32; GDN_HEAD_DIM];
                    for d in 0..GDN_HEAD_DIM {
                        q_h[d] = q_raw[d] * q_inv;
                        k_h[d] = k_raw[d] * k_inv;
                    }

                    let b_arg = ba_logits[vh].clamp(-30.0, 30.0);
                    let beta = 1.0 / (1.0 + (-b_arg).exp());
                    let dt_arg = ba_logits[32 + vh] + ssm_dt_ref[vh];
                    let softplus_dt = if dt_arg > 20.0 {
                        dt_arg
                    } else if dt_arg < -20.0 {
                        dt_arg.exp()
                    } else {
                        (1.0 + dt_arg.exp()).ln()
                    };
                    let alpha = (ssm_a_ref[vh] * softplus_dt).exp().clamp(0.0, 1.0);

                    let s_head = unsafe {
                        core::slice::from_raw_parts_mut(
                            (s_base_ptr as *mut f32).add(vh * 16384),
                            16384,
                        )
                    };
                    let mut raw_out = [0.0f32; GDN_HEAD_DIM];

                    for vi in 0..GDN_HEAD_DIM {
                        let s_row = &mut s_head[vi * GDN_HEAD_DIM..(vi + 1) * GDN_HEAD_DIM];
                        let u_i = dot_f32_neon(s_row, &k_h);
                        let delta_i = beta * (v_h[vi] - alpha * u_i);
                        // Single-pass fused NEON FMA: update `S_row` AND accumulate `dot(S_row, q_h)` in registers!
                        #[cfg(target_arch = "aarch64")]
                        unsafe {
                            use core::arch::aarch64::*;
                            let valpha = vdupq_n_f32(alpha);
                            let vdelta = vdupq_n_f32(delta_i);
                            let mut qacc0 = vdupq_n_f32(0.0);
                            let mut qacc1 = vdupq_n_f32(0.0);
                            let sp = s_row.as_mut_ptr();
                            let kp = k_h.as_ptr();
                            let qp = q_h.as_ptr();
                            for ki in (0..GDN_HEAD_DIM).step_by(8) {
                                let s0 = vfmaq_f32(
                                    vmulq_f32(vld1q_f32(sp.add(ki)), valpha),
                                    vld1q_f32(kp.add(ki)),
                                    vdelta,
                                );
                                let s1 = vfmaq_f32(
                                    vmulq_f32(vld1q_f32(sp.add(ki + 4)), valpha),
                                    vld1q_f32(kp.add(ki + 4)),
                                    vdelta,
                                );
                                vst1q_f32(sp.add(ki), s0);
                                vst1q_f32(sp.add(ki + 4), s1);
                                qacc0 = vfmaq_f32(qacc0, s0, vld1q_f32(qp.add(ki)));
                                qacc1 = vfmaq_f32(qacc1, s1, vld1q_f32(qp.add(ki + 4)));
                            }
                            raw_out[vi] = vaddvq_f32(vaddq_f32(qacc0, qacc1));
                        }
                    }

                    let mut normed_h = [0.0f32; GDN_HEAD_DIM];
                    rmsnorm_f32_neon(&mut normed_h, &raw_out, ssm_norm_ref, 1e-6);
                    let dst_y = unsafe {
                        core::slice::from_raw_parts_mut(
                            (y_base_ptr as *mut f32).add(vh * GDN_HEAD_DIM),
                            GDN_HEAD_DIM,
                        )
                    };
                    for d in 0..GDN_HEAD_DIM {
                        let z_arg = z_h[d].clamp(-30.0, 30.0);
                        let sig_z = 1.0 / (1.0 + (-z_arg).exp());
                        dst_y[d] = normed_h[d] * sig_z;
                    }
                }
            });
            prev_slot = dst_slot;
        }

        // 4) Batched Multi-Core Output Projection [4096 -> 2048] across all `k_len` tokens in ONE weight read!
        let mut y_q8_all = vec![
            [ActQ8Block {
                qs: [0; 32],
                d: 0.0,
                sum_q: 0
            }; 4096 / 32];
            k_len
        ];
        for step in 0..k_len {
            quantize_row_q8(&y_heads_batch[step], &mut y_q8_all[step]);
        }
        let y_f32_refs: Vec<&[f32]> = y_heads_batch.iter().map(|r| &r[..]).collect();
        let y_q8_refs: Vec<&[ActQ8Block]> = y_q8_all.iter().map(|r| &r[..]).collect();
        let mut out_flat = vec![0.0f32; k_len * HIDDEN_SIZE];
        gemm_batch_quant_parallel_neon(
            self.out_type,
            &self.out_w,
            4096,
            HIDDEN_SIZE,
            &y_f32_refs,
            &y_q8_refs,
            &mut out_flat,
            8,
        );
        for step in 0..k_len {
            out_batch[step]
                .copy_from_slice(&out_flat[step * HIDDEN_SIZE..(step + 1) * HIDDEN_SIZE]);
        }
    }
}

/// `Qwen Sparse Attention (QSA)` KV Cache using **Strata's `INT8 Group-64` layout (`10,560 B/tok` @ 10 layers)**
/// + Block-4 Indexer + `O(1)` pointer rollback + **FlashAttention-4 NEON**!
pub struct QsaKvCache {
    pub committed_len: usize,
    pub max_tokens: usize,
    /// `[pos * 2 + kv_head]` quantized to `Int8Group64Head256` (`272` bytes/head vs `1024` bytes FP32!)
    pub k_cache: Vec<Int8Group64Head256>,
    pub v_cache: Vec<Int8Group64Head256>,
    /// Block-4 compressed indexer key `[block_idx][128]`
    pub block_index_k: Vec<[f32; 128]>,
    pub fa4_stats: Fa4Stats,
}

impl QsaKvCache {
    pub fn new(max_tokens: usize) -> Self {
        Self {
            committed_len: 0,
            max_tokens,
            k_cache: vec![Int8Group64Head256::zero(); max_tokens * QSA_KV_HEADS],
            v_cache: vec![Int8Group64Head256::zero(); max_tokens * QSA_KV_HEADS],
            block_index_k: Vec::with_capacity(max_tokens / QSA_BLOCK_SIZE + 4),
            fa4_stats: Fa4Stats::default(),
        }
    }

    /// Zero-copy `O(1)` rollback/commit for Speculative Decoding!
    #[inline]
    pub fn commit_accepted(&mut self, accepted_count: usize) {
        self.committed_len = (self.committed_len + accepted_count).min(self.max_tokens);
        self.block_index_k
            .truncate((self.committed_len + QSA_BLOCK_SIZE - 1) / QSA_BLOCK_SIZE);
    }
}

pub struct QsaLayerWeights {
    pub q_type: GgmlType,
    pub q_w: Vec<u8>, // [8192 rows x 2048 cols] -> 4096 Q + 4096 Sigmoid Output Gate
    pub k_w: Vec<u8>, // BF16 [512 rows x 2048 cols]
    pub v_w: Vec<u8>, // BF16 [512 rows x 2048 cols]
    pub q_norm_w: Vec<f32>, // [256]
    pub k_norm_w: Vec<f32>, // [256]
    pub idx_q_w: Vec<u8>, // BF16 [512 rows x 2048 cols] (4 indexer heads x 128)
    pub idx_k_w: Vec<u8>, // BF16 [128 rows x 2048 cols] (1 indexer head x 128)
    pub out_type: GgmlType,
    pub out_w: Vec<u8>, // [2048 rows x 4096 cols]
    pub indexer_budget_tokens: usize,
}

impl QsaLayerWeights {
    fn apply_partial_rope_64(vec256: &mut [f32], pos: usize) {
        let theta_base = 10_000_000.0f32;
        for pair in 0..(QSA_ROPE_DIM / 2) {
            let freq = (pos as f32) / theta_base.powf((2 * pair) as f32 / (QSA_ROPE_DIM as f32));
            let (sin_f, cos_f) = freq.sin_cos();
            let x0 = vec256[2 * pair];
            let x1 = vec256[2 * pair + 1];
            vec256[2 * pair] = x0 * cos_f - x1 * sin_f;
            vec256[2 * pair + 1] = x0 * sin_f + x1 * cos_f;
        }
    }

    /// Runs QSA with Block-4 Sparse Indexer + **FlashAttention-4 (`sdot.4s` INT8-Group64 + Base-2 FMA Horner `exp2` + Conditional Rescaling)**!
    pub fn forward_sparse_verify_neon(
        &self,
        kv: &mut QsaKvCache,
        x_batch: &[[f32; HIDDEN_SIZE]],
        out_batch: &mut [[f32; HIDDEN_SIZE]],
        share_sparse_index: bool,
    ) {
        let k_len = x_batch.len();
        let base_pos = kv.committed_len;

        let mut x_q8_all = vec![
            [ActQ8Block {
                qs: [0; 32],
                d: 0.0,
                sum_q: 0
            }; HIDDEN_SIZE / 32];
            k_len
        ];
        for step in 0..k_len {
            quantize_row_q8(&x_batch[step], &mut x_q8_all[step]);
        }
        let x_f32_refs: Vec<&[f32]> = x_batch.iter().map(|r| &r[..]).collect();
        let x_q8_refs: Vec<&[ActQ8Block]> = x_q8_all.iter().map(|r| &r[..]).collect();

        let mut q_gate_flat = vec![0.0f32; k_len * 8192];
        gemm_batch_quant_parallel_neon(
            self.q_type,
            &self.q_w,
            HIDDEN_SIZE,
            8192,
            &x_f32_refs,
            &x_q8_refs,
            &mut q_gate_flat,
            8,
        );
        let mut shared_top_blocks: Vec<usize> = Vec::new();

        // Step 1: Quantize candidate K, V into Strata `INT8 Group-64` slots `base_pos .. base_pos + k_len`
        for step in 0..k_len {
            let pos = (base_pos + step).min(kv.max_tokens - 1);
            let mut k_proj = [0.0f32; 512];
            let mut v_proj = [0.0f32; 512];
            gemv_quant_neon(
                GgmlType::BF16,
                &self.k_w,
                HIDDEN_SIZE,
                512,
                &x_batch[step],
                &x_q8_all[step],
                &mut k_proj,
            );
            gemv_quant_neon(
                GgmlType::BF16,
                &self.v_w,
                HIDDEN_SIZE,
                512,
                &x_batch[step],
                &x_q8_all[step],
                &mut v_proj,
            );

            for h in 0..QSA_KV_HEADS {
                let mut kh_norm = [0.0f32; QSA_HEAD_DIM];
                rmsnorm_f32_neon(
                    &mut kh_norm,
                    &k_proj[h * QSA_HEAD_DIM..(h + 1) * QSA_HEAD_DIM],
                    &self.k_norm_w,
                    1e-6,
                );
                Self::apply_partial_rope_64(&mut kh_norm, pos);
                kv.k_cache[pos * QSA_KV_HEADS + h] =
                    Int8Group64Head256::quantize_from_f32(&kh_norm);
                kv.v_cache[pos * QSA_KV_HEADS + h] = Int8Group64Head256::quantize_from_f32(
                    &v_proj[h * QSA_HEAD_DIM..(h + 1) * QSA_HEAD_DIM],
                );
            }

            let mut idx_k = [0.0f32; 128];
            gemv_quant_neon(
                GgmlType::BF16,
                &self.idx_k_w,
                HIDDEN_SIZE,
                128,
                &x_batch[step],
                &x_q8_all[step],
                &mut idx_k,
            );
            let blk_id = pos / QSA_BLOCK_SIZE;
            if blk_id >= kv.block_index_k.len() {
                kv.block_index_k.resize(blk_id + 1, [0.0f32; 128]);
            }
            kv.block_index_k[blk_id] = idx_k;
        }

        // Step 2: Block-4 Sparse Index Selection + GQA-Grouped FlashAttention-4 NEON (`8 Q heads : 1 KV head` tile reuse!)
        for step in 0..k_len {
            let pos = (base_pos + step).min(kv.max_tokens - 1);
            let total_blocks = pos / QSA_BLOCK_SIZE + 1;
            let max_blocks = (self.indexer_budget_tokens / QSA_BLOCK_SIZE).max(8);

            if !share_sparse_index || step == 0 {
                if total_blocks <= max_blocks {
                    shared_top_blocks = (0..total_blocks).collect();
                } else {
                    let mut x_q8 = [ActQ8Block {
                        qs: [0; 32],
                        d: 0.0,
                        sum_q: 0,
                    }; HIDDEN_SIZE / 32];
                    quantize_row_q8(&x_batch[step], &mut x_q8);
                    let mut idx_q = [0.0f32; 512];
                    gemv_quant_neon(
                        GgmlType::BF16,
                        &self.idx_q_w,
                        HIDDEN_SIZE,
                        512,
                        &x_batch[step],
                        &x_q8,
                        &mut idx_q,
                    );
                    let mut scored: Vec<(usize, f32)> = (0..total_blocks)
                        .map(|b| {
                            let bk = &kv.block_index_k[b];
                            let mut s = dot_f32_neon(&idx_q[0..128], bk);
                            s = s.max(dot_f32_neon(&idx_q[128..256], bk));
                            s = s.max(dot_f32_neon(&idx_q[256..384], bk));
                            s = s.max(dot_f32_neon(&idx_q[384..512], bk));
                            (b, s)
                        })
                        .collect();
                    scored.sort_by(|a, b| b.1.total_cmp(&a.1));
                    scored.truncate(max_blocks - 1);
                    shared_top_blocks = scored.into_iter().map(|x| x.0).collect();
                    let cur_blk = pos / QSA_BLOCK_SIZE;
                    if !shared_top_blocks.contains(&cur_blk) {
                        shared_top_blocks.push(cur_blk);
                    }
                    shared_top_blocks.sort_unstable();
                }
            }

            let mut attended_positions =
                Vec::with_capacity(shared_top_blocks.len() * QSA_BLOCK_SIZE + 4);
            for &b in &shared_top_blocks {
                for off in 0..QSA_BLOCK_SIZE {
                    let p = b * QSA_BLOCK_SIZE + off;
                    if p <= pos {
                        attended_positions.push(p);
                    }
                }
            }
            for p in base_pos..=pos {
                if !attended_positions.contains(&p) {
                    attended_positions.push(p);
                }
            }

            let q_gate_step = &q_gate_flat[step * 8192..(step + 1) * 8192];
            // Prepare RMSNorm + Partial RoPE-64 across all 16 Query heads
            let mut q_prepped = [0.0f32; QSA_Q_HEADS * QSA_HEAD_DIM];
            for qh in 0..QSA_Q_HEADS {
                let dst_q = &mut q_prepped[qh * QSA_HEAD_DIM..(qh + 1) * QSA_HEAD_DIM];
                rmsnorm_f32_neon(
                    dst_q,
                    &q_gate_step[qh * QSA_HEAD_DIM..(qh + 1) * QSA_HEAD_DIM],
                    &self.q_norm_w,
                    1e-6,
                );
                Self::apply_partial_rope_64(dst_q, pos);
            }

            // Execute FlashAttention-4 grouped by KV head (`kvh = 0, 1`, each serving 8 Q heads simultaneously!)
            let mut attn_concat = [0.0f32; QSA_Q_HEADS * QSA_HEAD_DIM];
            for kvh in 0..QSA_KV_HEADS {
                let grp_range = (kvh * 8 * QSA_HEAD_DIM)..((kvh + 1) * 8 * QSA_HEAD_DIM);
                let st = flash_attention4_qsa_int8_gqa_neon(
                    &q_prepped[grp_range.clone()],
                    &kv.k_cache,
                    &kv.v_cache,
                    kvh,
                    QSA_KV_HEADS,
                    &attended_positions,
                    &mut attn_concat[grp_range],
                );
                kv.fa4_stats.merge(st);
            }

            // Apply Sigmoid Output Gate (`output_gate_type = "sigmoid"`)
            for i in 0..(QSA_Q_HEADS * QSA_HEAD_DIM) {
                let g_arg = q_gate_step[4096 + i].clamp(-30.0, 30.0);
                let sig = 1.0 / (1.0 + (-g_arg).exp());
                attn_concat[i] *= sig;
            }

            let mut a_q8 = [ActQ8Block {
                qs: [0; 32],
                d: 0.0,
                sum_q: 0,
            }; 4096 / 32];
            quantize_row_q8(&attn_concat, &mut a_q8);
            crate::quant_neon::gemv_quant_parallel_neon(
                self.out_type,
                &self.out_w,
                4096,
                HIDDEN_SIZE,
                &attn_concat,
                &a_q8,
                &mut out_batch[step],
                8,
            );
        }
    }
}

#[derive(Debug, Clone)]
pub struct RoutedSelection {
    /// Selected `(expert_id, variance_compensated_weight, is_opportunistic_tail)`
    pub active: Vec<(usize, f32, bool)>,
    pub mandatory_ssd_misses: Vec<usize>,
}

/// Phase 0 + Phase 4 **Variance-Preserving Shrinkage Scaling** ($\gamma(\mathcal{S}, \rho)$) &
/// **Cache-Aware Opportunistic Tail Routing** (`Top-1..4` Mandatory + `Top-5..8` RAM-Opportunistic!).
pub fn select_cache_aware_experts(
    router_weights_f32: &[f32], // [256 * 2048]
    x: &[f32],
    layer: usize,
    mandatory_k: usize,
    tail_skip_threshold: f32,
    inter_expert_corr_rho: f32,
    cache: &AsymmetricExpertCache,
) -> (Vec<(usize, f32)>, RoutedSelection) {
    let mut logits = [0.0f32; 256];
    for e in 0..256 {
        logits[e] = dot_f32_neon(
            &router_weights_f32[e * HIDDEN_SIZE..(e + 1) * HIDDEN_SIZE],
            x,
        );
    }

    // Pick Top-8 routed experts + normalize their softmax gates to sum to 1.0
    let mut indexed: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    indexed.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut top8: Vec<(usize, f32)> = indexed[0..8].to_vec();
    let max_l = top8[0].1;
    let mut sum_exp = 0.0f32;
    for item in top8.iter_mut() {
        item.1 = (item.1 - max_l).exp();
        sum_exp += item.1;
    }
    for item in top8.iter_mut() {
        item.1 /= sum_exp.max(1e-20);
    }

    // Full Top-8 target variance factor: (1 - rho)*sum(w_i^2) + rho*(sum w_i)^2
    let sum_w2_full: f32 = top8.iter().map(|x| x.1 * x.1).sum();
    let var_full = (1.0 - inter_expert_corr_rho) * sum_w2_full + inter_expert_corr_rho * 1.0;

    let mut kept: Vec<(usize, f32, bool)> = Vec::with_capacity(8);
    let mut mandatory_ssd_misses = Vec::new();

    for (rank, &(eid, w)) in top8.iter().enumerate() {
        let in_ram = cache.contains(layer, eid);
        if rank < mandatory_k {
            // Mandatory Top-4 (or boundary Top-8): always execute; fetch from SSD if not in RAM
            if !in_ram {
                mandatory_ssd_misses.push(eid);
            }
            kept.push((eid, w, false));
        } else if in_ram {
            // Zero-I/O Opportunistic Tail Hit! Execute in RAM for ~0 SSD cost!
            kept.push((eid, w, true));
        } else if w >= tail_skip_threshold {
            // Unusually heavy tail gate (>= tau_skip): keep & fetch to protect reasoning quality
            mandatory_ssd_misses.push(eid);
            kept.push((eid, w, false));
        }
    }

    // Compute Variance-Preserving Shrinkage Factor gamma(S, rho)
    let ws: f32 = kept.iter().map(|x| x.1).sum();
    let sum_w2_kept: f32 = kept.iter().map(|x| x.1 * x.1).sum();
    let var_kept = (1.0 - inter_expert_corr_rho) * sum_w2_kept + inter_expert_corr_rho * (ws * ws);
    let gamma = (var_full / var_kept.max(1e-20)).sqrt();

    for item in kept.iter_mut() {
        item.1 *= gamma;
    }

    (
        top8,
        RoutedSelection {
            active: kept,
            mandatory_ssd_misses,
        },
    )
}
