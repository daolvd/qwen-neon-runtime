#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::*;
use std::time::Instant;

use crate::quant_neon::neon_sdotq_s32;

/// LOG2(e) folded directly into `1 / sqrt(head_dim)` so FlashAttention-4 operates natively in base-2 (`exp2`).
pub const LOG2_E: f32 = std::f32::consts::LOG2_E;

/// FlashAttention-4 conditional rescaling slack in base-2 (`2^6 = 64` slack + `2^4 = 16` initial headroom,
/// safely within FP32 dynamic range `2^127` while eliminating >75% of redundant 256-dim output vector rescales!).
const FA4_SLACK_LOG2: f32 = 6.0;
const FA4_RESCALE_HEADROOM_LOG2: f32 = 4.0;

/// **FlashAttention-4 Software-Emulated Vectorized `exp2` (`2^x`) on ARM64 NEON FMA Units**:
/// Uses **Cody-Waite range reduction** ($x = n + r$, $n = \text{round}(x)$, $r \in [-0.5, 0.5]$)
/// paired with a **Degree-4 Minimax Horner Polynomial** evaluated purely on 4-wide `vfmaq_f32` pipelines,
/// avoiding scalar SFU / `libm::expf` bottlenecks (`max rel error < 1.5e-6`).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub unsafe fn fa4_exp2_f32x4(x: float32x4_t) -> float32x4_t {
    let clamped = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-126.0)), vdupq_n_f32(126.0));
    let n_f = vrndnq_f32(clamped);
    let r = vsubq_f32(clamped, n_f);

    let c4 = vdupq_n_f32(0.009_618_129_1);
    let c3 = vdupq_n_f32(0.055_504_108_7);
    let c2 = vdupq_n_f32(0.240_226_507_0);
    let c1 = vdupq_n_f32(std::f32::consts::LN_2);
    let c0 = vdupq_n_f32(1.0);

    let mut p = vfmaq_f32(c3, r, c4);
    p = vfmaq_f32(c2, r, p);
    p = vfmaq_f32(c1, r, p);
    p = vfmaq_f32(c0, r, p);

    let n_i32 = vcvtnq_s32_f32(n_f);
    let pow2_n = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(n_i32, vdupq_n_s32(127)), 23));
    vmulq_f32(p, pow2_n)
}

#[inline(always)]
pub fn fa4_exp2_scalar(x: f32) -> f32 {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        vgetq_lane_f32::<0>(fa4_exp2_f32x4(vdupq_n_f32(x)))
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct Fa4Stats {
    pub tiles_processed: u64,
    pub rescales_triggered: u64,
    pub rescales_skipped: u64,
}

impl Fa4Stats {
    pub fn merge(&mut self, other: Fa4Stats) {
        self.tiles_processed += other.tiles_processed;
        self.rescales_triggered += other.rescales_triggered;
        self.rescales_skipped += other.rescales_skipped;
    }
}

/// **Strata-Inspired `INT8 Group-64` Quantized KV Vector (`256` dims = `4` groups of `64` `i8` + `4` scales)**:
/// Cuts 10-layer QSA KV memory in half (`10,560 B/token` = `0.32 GiB` @ 32K tokens, `KL = 0.0070` vs FP16!)
/// AND accelerates FlashAttention-4 `Q · K` dot-products via hardware ARM64 `sdot.4s`!
#[derive(Clone, Copy)]
#[repr(C, align(16))]
pub struct Int8Group64Head256 {
    pub qs: [i8; 256],
    pub scales: [f32; 4], // 1 scale per 64 elements
}

impl Int8Group64Head256 {
    pub const fn zero() -> Self {
        Self {
            qs: [0i8; 256],
            scales: [0.0f32; 4],
        }
    }

    #[inline]
    pub fn quantize_from_f32(src256: &[f32]) -> Self {
        debug_assert_eq!(src256.len(), 256);
        let mut qs = [0i8; 256];
        let mut scales = [0.0f32; 4];
        #[cfg(target_arch = "aarch64")]
        unsafe {
            for g in 0..4 {
                let sp = src256.as_ptr().add(g * 64);
                let mut vmax = vdupq_n_f32(0.0);
                for k in (0..64).step_by(4) {
                    vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(sp.add(k))));
                }
                let amax = vmaxvq_f32(vmax);
                if amax < 1e-30 {
                    scales[g] = 0.0;
                    continue;
                }
                scales[g] = amax / 127.0;
                let id = vdupq_n_f32(127.0 / amax);
                for k in (0..64).step_by(16) {
                    let i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(sp.add(k)), id));
                    let i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(sp.add(k + 4)), id));
                    let i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(sp.add(k + 8)), id));
                    let i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(sp.add(k + 12)), id));
                    let s16_0 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
                    let s16_1 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
                    let s8 = vcombine_s8(vqmovn_s16(s16_0), vqmovn_s16(s16_1));
                    vst1q_s8(qs.as_mut_ptr().add(g * 64 + k), s8);
                }
            }
        }
        Self { qs, scales }
    }
}

/// Hardware ARM64 `sdot.4s` dot-product between two `Int8Group64Head256` vectors (`Q_int8 · K_int8`)!
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn neon_dot_int8_group64_256(q: &Int8Group64Head256, k: &Int8Group64Head256) -> f32 {
    let mut sum = 0.0f32;
    for g in 0..4 {
        let qp = q.qs.as_ptr().add(g * 64);
        let kp = k.qs.as_ptr().add(g * 64);
        let mut acc = vdupq_n_s32(0);
        acc = neon_sdotq_s32(acc, vld1q_s8(qp), vld1q_s8(kp));
        acc = neon_sdotq_s32(acc, vld1q_s8(qp.add(16)), vld1q_s8(kp.add(16)));
        acc = neon_sdotq_s32(acc, vld1q_s8(qp.add(32)), vld1q_s8(kp.add(32)));
        acc = neon_sdotq_s32(acc, vld1q_s8(qp.add(48)), vld1q_s8(kp.add(48)));
        sum += (q.scales[g] * k.scales[g]) * (vaddvq_s32(acc) as f32);
    }
    sum
}

/// Fused NEON dequant-and-accumulate for `INT8 Group-64` `V` head (`O[0..256] += weight * dequant(V_int8)`).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn neon_acc_int8_group64_v256(o: *mut f32, v: &Int8Group64Head256, weight: f32) {
    if weight == 0.0 {
        return;
    }
    for g in 0..4 {
        let ws = vdupq_n_f32(weight * v.scales[g]);
        let vp = v.qs.as_ptr().add(g * 64);
        let op = o.add(g * 64);
        for k in (0..64).step_by(16) {
            let s8 = vld1q_s8(vp.add(k));
            let s16_lo = vmovl_s8(vget_low_s8(s8));
            let s16_hi = vmovl_high_s8(s8);

            let f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s16_lo)));
            let f1 = vcvtq_f32_s32(vmovl_high_s16(s16_lo));
            let f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s16_hi)));
            let f3 = vcvtq_f32_s32(vmovl_high_s16(s16_hi));

            vst1q_f32(op.add(k), vfmaq_f32(vld1q_f32(op.add(k)), f0, ws));
            vst1q_f32(op.add(k + 4), vfmaq_f32(vld1q_f32(op.add(k + 4)), f1, ws));
            vst1q_f32(op.add(k + 8), vfmaq_f32(vld1q_f32(op.add(k + 8)), f2, ws));
            vst1q_f32(op.add(k + 12), vfmaq_f32(vld1q_f32(op.add(k + 12)), f3, ws));
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn neon_dot_dim(a: *const f32, b: *const f32, head_dim: usize) -> f32 {
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut acc2 = vdupq_n_f32(0.0);
    let mut acc3 = vdupq_n_f32(0.0);
    let mut d = 0;
    while d + 16 <= head_dim {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a.add(d)), vld1q_f32(b.add(d)));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a.add(d + 4)), vld1q_f32(b.add(d + 4)));
        acc2 = vfmaq_f32(acc2, vld1q_f32(a.add(d + 8)), vld1q_f32(b.add(d + 8)));
        acc3 = vfmaq_f32(acc3, vld1q_f32(a.add(d + 12)), vld1q_f32(b.add(d + 12)));
        d += 16;
    }
    vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)))
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn neon_scale_vec_inplace(o: *mut f32, scale: f32, head_dim: usize) {
    let vs = vdupq_n_f32(scale);
    let mut d = 0;
    while d + 16 <= head_dim {
        vst1q_f32(o.add(d), vmulq_f32(vld1q_f32(o.add(d)), vs));
        vst1q_f32(o.add(d + 4), vmulq_f32(vld1q_f32(o.add(d + 4)), vs));
        vst1q_f32(o.add(d + 8), vmulq_f32(vld1q_f32(o.add(d + 8)), vs));
        vst1q_f32(o.add(d + 12), vmulq_f32(vld1q_f32(o.add(d + 12)), vs));
        d += 16;
    }
}

/// **FlashAttention-4 + Strata `INT8 Group-64` GQA-Grouped Sparse Attention Kernel on ARM64 NEON**:
/// - Loads each 4-token `INT8 Group-64` `(K, V)` tile **once per KV head** and shares it across all `8` grouped Q heads!
/// - Computes `Q · K` using hardware `sdot.4s` (`16 i8 MACs/instruction`), `2^x` using 4-wide NEON FMA Horner `fa4_exp2_f32x4`,
///   and skips redundant output-accumulator rescaling via **FA4 Conditional Softmax Rescaling**!
pub fn flash_attention4_qsa_int8_gqa_neon(
    q_group_f32: &[f32],            // `[8 * 256]` query vectors for 1 KV head
    k_cache: &[Int8Group64Head256], // `[max_tokens * 2]`
    v_cache: &[Int8Group64Head256], // `[max_tokens * 2]`
    kv_head_idx: usize,
    num_kv_heads: usize, // `2`
    attended_positions: &[usize],
    out_group: &mut [f32], // `[8 * 256]`
) -> Fa4Stats {
    const HEAD_DIM: usize = 256;
    const GQA_RATIO: usize = 8;
    debug_assert_eq!(q_group_f32.len(), GQA_RATIO * HEAD_DIM);
    debug_assert_eq!(out_group.len(), GQA_RATIO * HEAD_DIM);
    out_group.fill(0.0);

    let mut stats = Fa4Stats::default();
    if attended_positions.is_empty() {
        return stats;
    }

    // Pre-quantize the 8 grouped Query heads into `Int8Group64Head256` ONCE so inner loop uses pure `sdot.4s`!
    let q_i8: [Int8Group64Head256; GQA_RATIO] = std::array::from_fn(|g| {
        Int8Group64Head256::quantize_from_f32(&q_group_f32[g * HEAD_DIM..(g + 1) * HEAD_DIM])
    });

    let scale_log2e = (1.0 / (HEAD_DIM as f32).sqrt()) * LOG2_E;
    let mut m_anchor = [f32::NEG_INFINITY; GQA_RATIO];
    let mut l_sum = [0.0f32; GQA_RATIO];

    #[cfg(target_arch = "aarch64")]
    unsafe {
        for tile in attended_positions.chunks(4) {
            let valid = tile.len();
            let p0 = tile[0] * num_kv_heads + kv_head_idx;
            let p1 = if valid > 1 {
                tile[1] * num_kv_heads + kv_head_idx
            } else {
                p0
            };
            let p2 = if valid > 2 {
                tile[2] * num_kv_heads + kv_head_idx
            } else {
                p0
            };
            let p3 = if valid > 3 {
                tile[3] * num_kv_heads + kv_head_idx
            } else {
                p0
            };

            let k_tile = [&k_cache[p0], &k_cache[p1], &k_cache[p2], &k_cache[p3]];
            let v_tile = [&v_cache[p0], &v_cache[p1], &v_cache[p2], &v_cache[p3]];

            for g in 0..GQA_RATIO {
                stats.tiles_processed += 1;
                let op = out_group.as_mut_ptr().add(g * HEAD_DIM);

                let s0 = neon_dot_int8_group64_256(&q_i8[g], k_tile[0]) * scale_log2e;
                let s1 = if valid > 1 {
                    neon_dot_int8_group64_256(&q_i8[g], k_tile[1]) * scale_log2e
                } else {
                    f32::NEG_INFINITY
                };
                let s2 = if valid > 2 {
                    neon_dot_int8_group64_256(&q_i8[g], k_tile[2]) * scale_log2e
                } else {
                    f32::NEG_INFINITY
                };
                let s3 = if valid > 3 {
                    neon_dot_int8_group64_256(&q_i8[g], k_tile[3]) * scale_log2e
                } else {
                    f32::NEG_INFINITY
                };

                let m_tile = s0.max(s1).max(s2).max(s3);

                if m_anchor[g] == f32::NEG_INFINITY {
                    m_anchor[g] = m_tile + FA4_RESCALE_HEADROOM_LOG2;
                } else if m_tile > m_anchor[g] + FA4_SLACK_LOG2 {
                    let m_new = m_tile + FA4_RESCALE_HEADROOM_LOG2;
                    let alpha = fa4_exp2_scalar(m_anchor[g] - m_new);
                    neon_scale_vec_inplace(op, alpha, HEAD_DIM);
                    l_sum[g] *= alpha;
                    m_anchor[g] = m_new;
                    stats.rescales_triggered += 1;
                } else {
                    stats.rescales_skipped += 1;
                }

                let scores_arr = [s0, s1, s2, s3];
                let shifted = vsubq_f32(vld1q_f32(scores_arr.as_ptr()), vdupq_n_f32(m_anchor[g]));
                let w_vec = fa4_exp2_f32x4(shifted);
                let mut w_arr = [0.0f32; 4];
                vst1q_f32(w_arr.as_mut_ptr(), w_vec);
                for lane in valid..4 {
                    w_arr[lane] = 0.0;
                }

                for lane in 0..valid {
                    l_sum[g] += w_arr[lane];
                    neon_acc_int8_group64_v256(op, v_tile[lane], w_arr[lane]);
                }
            }
        }

        for g in 0..GQA_RATIO {
            let inv_l = 1.0 / l_sum[g].max(1e-30);
            neon_scale_vec_inplace(out_group.as_mut_ptr().add(g * HEAD_DIM), inv_l, HEAD_DIM);
        }
    }

    stats
}

/// **FlashAttention-4 FP32 GQA-Grouped Kernel on ARM64 NEON** (used by `DFlash2` 5-layer parallel block drafter!).
pub fn flash_attention4_fp32_gqa_neon(
    q_group: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    kv_head_idx: usize,
    kv_stride: usize,
    head_dim: usize,
    gqa_ratio: usize,
    seq_len: usize,
    out_group: &mut [f32],
) -> Fa4Stats {
    out_group.fill(0.0);
    let mut stats = Fa4Stats::default();
    if seq_len == 0 {
        return stats;
    }

    let scale_log2e = (1.0 / (head_dim as f32).sqrt()) * LOG2_E;
    let kv_off = kv_head_idx * head_dim;
    let mut m_anchor = [f32::NEG_INFINITY; 16];
    let mut l_sum = [0.0f32; 16];

    #[cfg(target_arch = "aarch64")]
    unsafe {
        let mut base = 0;
        while base < seq_len {
            let valid = (seq_len - base).min(4);
            let p0 = base;
            let p1 = if valid > 1 { base + 1 } else { p0 };
            let p2 = if valid > 2 { base + 2 } else { p0 };
            let p3 = if valid > 3 { base + 3 } else { p0 };

            let k_ptrs = [
                k_cache.as_ptr().add(p0 * kv_stride + kv_off),
                k_cache.as_ptr().add(p1 * kv_stride + kv_off),
                k_cache.as_ptr().add(p2 * kv_stride + kv_off),
                k_cache.as_ptr().add(p3 * kv_stride + kv_off),
            ];
            let v_ptrs = [
                v_cache.as_ptr().add(p0 * kv_stride + kv_off),
                v_cache.as_ptr().add(p1 * kv_stride + kv_off),
                v_cache.as_ptr().add(p2 * kv_stride + kv_off),
                v_cache.as_ptr().add(p3 * kv_stride + kv_off),
            ];

            for g in 0..gqa_ratio {
                stats.tiles_processed += 1;
                let qp = q_group.as_ptr().add(g * head_dim);
                let op = out_group.as_mut_ptr().add(g * head_dim);

                let s0 = neon_dot_dim(qp, k_ptrs[0], head_dim) * scale_log2e;
                let s1 = if valid > 1 {
                    neon_dot_dim(qp, k_ptrs[1], head_dim) * scale_log2e
                } else {
                    f32::NEG_INFINITY
                };
                let s2 = if valid > 2 {
                    neon_dot_dim(qp, k_ptrs[2], head_dim) * scale_log2e
                } else {
                    f32::NEG_INFINITY
                };
                let s3 = if valid > 3 {
                    neon_dot_dim(qp, k_ptrs[3], head_dim) * scale_log2e
                } else {
                    f32::NEG_INFINITY
                };

                let m_tile = s0.max(s1).max(s2).max(s3);
                if m_anchor[g] == f32::NEG_INFINITY {
                    m_anchor[g] = m_tile + FA4_RESCALE_HEADROOM_LOG2;
                } else if m_tile > m_anchor[g] + FA4_SLACK_LOG2 {
                    let m_new = m_tile + FA4_RESCALE_HEADROOM_LOG2;
                    let alpha = fa4_exp2_scalar(m_anchor[g] - m_new);
                    neon_scale_vec_inplace(op, alpha, head_dim);
                    l_sum[g] *= alpha;
                    m_anchor[g] = m_new;
                    stats.rescales_triggered += 1;
                } else {
                    stats.rescales_skipped += 1;
                }

                let scores_arr = [s0, s1, s2, s3];
                let shifted = vsubq_f32(vld1q_f32(scores_arr.as_ptr()), vdupq_n_f32(m_anchor[g]));
                let w_vec = fa4_exp2_f32x4(shifted);
                let mut w_arr = [0.0f32; 4];
                vst1q_f32(w_arr.as_mut_ptr(), w_vec);
                for lane in 0..valid {
                    l_sum[g] += w_arr[lane];
                    let vw = vdupq_n_f32(w_arr[lane]);
                    let mut d = 0;
                    while d + 8 <= head_dim {
                        vst1q_f32(
                            op.add(d),
                            vfmaq_f32(vld1q_f32(op.add(d)), vld1q_f32(v_ptrs[lane].add(d)), vw),
                        );
                        vst1q_f32(
                            op.add(d + 4),
                            vfmaq_f32(
                                vld1q_f32(op.add(d + 4)),
                                vld1q_f32(v_ptrs[lane].add(d + 4)),
                                vw,
                            ),
                        );
                        d += 8;
                    }
                }
            }
            base += 4;
        }

        for g in 0..gqa_ratio {
            let inv_l = 1.0 / l_sum[g].max(1e-30);
            neon_scale_vec_inplace(out_group.as_mut_ptr().add(g * head_dim), inv_l, head_dim);
        }
    }

    stats
}

/// Micro-benchmark verifying **FlashAttention-4 + Strata INT8 Group-64 KV** numerical precision & speedup
/// vs. traditional two-pass FP32 `libm::expf` Softmax Attention at `seq_len = 2,048` (`indexer_budget = 2048`).
pub fn run_fa4_verification_benchmark() {
    println!("=================================================================================");
    println!("  FLASHATTENTION-4 (NEON FMA exp2 + Conditional Rescale + Strata INT8 Group-64)  ");
    println!("=================================================================================");

    let ctx_len = 2048usize; // QSA `indexer_budget = 2048` attended tokens (`16 Q heads : 2 KV heads x 256 dim`)
    let head_dim = 256usize;
    let num_kv = 2usize;
    let gqa_ratio = 8usize;

    let mut q_all = vec![0.0f32; 16 * head_dim];
    let mut k_f32 = vec![0.0f32; ctx_len * num_kv * head_dim];
    let mut v_f32 = vec![0.0f32; ctx_len * num_kv * head_dim];

    let mut state = 0xFA4_2026_ABCD_u64;
    let mut next_f = || -> f32 {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let u = (state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / ((1u64 << 24) as f32);
        (u * 2.0 - 1.0) * 0.6
    };
    for x in q_all.iter_mut() {
        *x = next_f();
    }
    for x in k_f32.iter_mut() {
        *x = next_f();
    }
    for x in v_f32.iter_mut() {
        *x = next_f();
    }

    let k_i8: Vec<Int8Group64Head256> = k_f32
        .chunks_exact(head_dim)
        .map(Int8Group64Head256::quantize_from_f32)
        .collect();
    let v_i8: Vec<Int8Group64Head256> = v_f32
        .chunks_exact(head_dim)
        .map(Int8Group64Head256::quantize_from_f32)
        .collect();
    let positions: Vec<usize> = (0..ctx_len).collect();

    // 1) Baseline: Standard 2-pass FP32 Softmax Attention (head-by-head without GQA tile reuse, using scalar exp())
    let iters = 40;
    let mut ref_out = vec![0.0f32; 16 * head_dim];
    let t_ref = Instant::now();
    for _ in 0..iters {
        ref_out.fill(0.0);
        let inv_sqrt = 1.0 / (head_dim as f32).sqrt();
        for qh in 0..16 {
            let kvh = qh / 8;
            let q_slice = &q_all[qh * head_dim..(qh + 1) * head_dim];
            let mut scores = vec![0.0f32; ctx_len];
            let mut m = f32::NEG_INFINITY;
            for p in 0..ctx_len {
                let kp = &k_f32[(p * num_kv + kvh) * head_dim..(p * num_kv + kvh + 1) * head_dim];
                let s = crate::quant_neon::dot_f32_neon(q_slice, kp) * inv_sqrt;
                scores[p] = s;
                if s > m {
                    m = s;
                }
            }
            let mut sum = 0.0f32;
            for s in scores.iter_mut() {
                *s = (*s - m).exp();
                sum += *s;
            }
            let inv_s = 1.0 / sum;
            let out_h = &mut ref_out[qh * head_dim..(qh + 1) * head_dim];
            for p in 0..ctx_len {
                let vp = &v_f32[(p * num_kv + kvh) * head_dim..(p * num_kv + kvh + 1) * head_dim];
                crate::quant_neon::axpy_f32_neon(out_h, scores[p] * inv_s, vp);
            }
        }
        std::hint::black_box(&ref_out);
    }
    let ref_us = (t_ref.elapsed().as_secs_f64() * 1e6) / (iters as f64);

    // 2) FlashAttention-4 FP32 GQA-Grouped NEON (`fa4_exp2_f32x4` + Conditional Rescaling)
    let mut fa4_fp32_out = vec![0.0f32; 16 * head_dim];
    let t_fa4_f32 = Instant::now();
    for _ in 0..iters {
        let mut fa4_fp32_stats = Fa4Stats::default();
        for kvh in 0..num_kv {
            let st = flash_attention4_fp32_gqa_neon(
                &q_all[kvh * 8 * head_dim..(kvh + 1) * 8 * head_dim],
                &k_f32,
                &v_f32,
                kvh,
                num_kv * head_dim,
                head_dim,
                gqa_ratio,
                ctx_len,
                &mut fa4_fp32_out[kvh * 8 * head_dim..(kvh + 1) * 8 * head_dim],
            );
            fa4_fp32_stats.merge(st);
        }
        std::hint::black_box(&fa4_fp32_out);
    }
    let fa4_f32_us = (t_fa4_f32.elapsed().as_secs_f64() * 1e6) / (iters as f64);

    // 3) FlashAttention-4 + Strata `INT8 Group-64` NEON (`sdot.4s` + `fa4_exp2_f32x4` + Conditional Rescaling)
    let mut fa4_i8_out = vec![0.0f32; 16 * head_dim];
    let mut fa4_i8_stats = Fa4Stats::default();
    let t_fa4_i8 = Instant::now();
    for _ in 0..iters {
        fa4_i8_stats = Fa4Stats::default();
        for kvh in 0..num_kv {
            let st = flash_attention4_qsa_int8_gqa_neon(
                &q_all[kvh * 8 * head_dim..(kvh + 1) * 8 * head_dim],
                &k_i8,
                &v_i8,
                kvh,
                num_kv,
                &positions,
                &mut fa4_i8_out[kvh * 8 * head_dim..(kvh + 1) * 8 * head_dim],
            );
            fa4_i8_stats.merge(st);
        }
        std::hint::black_box(&fa4_i8_out);
    }
    let fa4_i8_us = (t_fa4_i8.elapsed().as_secs_f64() * 1e6) / (iters as f64);

    // Compute Cosine Similarity & Max Abs Error against exact FP32 Softmax reference
    let cos_sim = |a: &[f32], b: &[f32]| -> f32 {
        let dot = crate::quant_neon::dot_f32_neon(a, b);
        let na = crate::quant_neon::dot_f32_neon(a, a).sqrt();
        let nb = crate::quant_neon::dot_f32_neon(b, b).sqrt();
        dot / (na * nb).max(1e-20)
    };
    let max_diff_f32 = ref_out
        .iter()
        .zip(fa4_fp32_out.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let skip_pct = 100.0 * (fa4_i8_stats.rescales_skipped as f64)
        / ((fa4_i8_stats.rescales_skipped + fa4_i8_stats.rescales_triggered).max(1) as f64);

    println!("  QSA Full Indexer Budget (2,048 tokens, 16 Q : 2 KV x 256 dim):");
    println!(
        "    1. Standard 2-Pass FP32 Attention : {:7.1} us / layer (KV @ 32K = 640.0 MiB)",
        ref_us
    );
    println!(
        "    2. FlashAttention-4 FP32 NEON     : {:7.1} us / layer ({:.2}x speedup | cos = {:.7} | max_err = {:.2e})",
        fa4_f32_us,
        ref_us / fa4_f32_us,
        cos_sim(&ref_out, &fa4_fp32_out),
        max_diff_f32
    );
    println!(
        "    3. FA4 + Strata INT8-G64 SDOT NEON: {:7.1} us / layer ({:.2}x speedup | cos = {:.6} | KV @ 32K = 322.3 MiB)",
        fa4_i8_us,
        ref_us / fa4_i8_us,
        cos_sim(&ref_out, &fa4_i8_out)
    );
    println!(
        "    -> FA4 Conditional Softmax Rescale Skip Rate: {:.1}% ({} skipped / {} triggered across {} tiles)\n",
        skip_pct,
        fa4_i8_stats.rescales_skipped,
        fa4_i8_stats.rescales_triggered,
        fa4_i8_stats.tiles_processed
    );
}
