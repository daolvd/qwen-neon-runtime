#include "common_dequant.h"

// Grid: (128 / 4 = 32, 32, 1) -> 4,096 SIMD-groups (`FP32` math in registers, `FP16` storage in `s_ring`!)
kernel void qwen4_gdn_recurrence_4096(
    device uint8_t       * act_arena [[buffer(0)]],
    device half4         * s_ring    [[buffer(1)]], // [R slots, 32, 128, 32] half4 (`R x 1 MiB / layer`)
    constant GdnParams   & p         [[buffer(2)]],
    uint3  tg_pos   [[threadgroup_position_in_grid]],
    uint   sg_id    [[simdgroup_index_in_threadgroup]],
    uint   lane     [[thread_index_in_simdgroup]]
) {
    const uint32_t row_j = tg_pos.x * 4u + sg_id;
    const uint32_t vh    = tg_pos.y;
    if (row_j >= 128u || vh >= 32u) return;

    const uint32_t kh = vh & 15u;
    const uint32_t slot_stride_vec4 = 32u * 128u * 32u; // 131,072 half4s = 1 MiB / slot
    const uint32_t row_vec_idx = (vh * 128u + row_j) * 32u + lane;
    const uint32_t R = max(p.ring_slots, 2u);

    float4 s_vec = float4(0.0f);

    device const float4 * q_all   = (device const float4 *)(act_arena + p.q_byte_offset);
    device const float4 * k_all   = (device const float4 *)(act_arena + p.k_byte_offset);
    device const float  * v_all   = (device const float  *)(act_arena + p.v_byte_offset);
    device const float  * dec_all = (device const float  *)(act_arena + p.decay_byte_offset);
    device const float  * bet_all = (device const float  *)(act_arena + p.beta_byte_offset);
    device float        * raw_out = (device float        *)(act_arena + p.raw_out_byte_offset);

    const float q_scale = 0.08838834764831845f; // 1.0 / sqrt(128.0)
    const bool linear_commit      = (p.parent_packed == 0xFFFFFFFEu);
    const bool cb_prefill_inplace = (p.parent_packed == 0xFFFFFFFCu);
    const bool cb_multi_seq_pack  = (p.parent_packed == 0xFFFFFFFDu);
    const bool cb_multi_seq_ptr   = (p.parent_packed == 0xFFFFFFFBu);
    const bool cb_multi_seq       = cb_multi_seq_pack || cb_multi_seq_ptr;
    const bool linear_chain       = linear_commit || cb_prefill_inplace;
    if (linear_chain && p.n_batch > 0u) {
        s_vec = float4(s_ring[(p.base_slot % R) * slot_stride_vec4 + row_vec_idx]);
    }

    for (uint32_t t = 0; t < p.n_batch; ++t) {
        uint32_t cb_slot = 0u;
        if (cb_multi_seq) {
            cb_slot = cb_multi_seq_ptr
                ? ((((device const uint4 *)(act_arena + p.base_slot))[t].z) % R)
                : (((p.base_slot >> (t * 4u)) & 0xFu) % R);
            s_vec = float4(s_ring[cb_slot * slot_stride_vec4 + row_vec_idx]);
        } else if (!linear_chain) {
            const uint32_t p_nib = ring_parent_nibble(p.parent_packed, t);
            // Register chain shortcut: if parent of `t` is `t - 1` (`t > 0 && p_nib == t - 1`), `s_vec` is ALREADY in registers!
            if (t == 0u || p_nib != (t - 1u)) {
                const uint32_t src_slot = ring_src_slot_zr(p.base_slot, R, p.parent_packed, t);
                s_vec = float4(s_ring[src_slot * slot_stride_vec4 + row_vec_idx]);
            }
        }
        const float4 q_vec = q_all[(t * 16u + kh) * 32u + lane];
        const float4 k_vec = k_all[(t * 16u + kh) * 32u + lane];
        const float  vj    = v_all[(t * 32u + vh) * 128u + row_j];
        const float  dec   = dec_all[t * 32u + vh];
        const float  bet   = bet_all[t * 32u + vh];

        s_vec *= dec;
        const float dot_sk = simd_sum(dot(s_vec, k_vec));
        const float delta  = (vj - dot_sk) * bet;
        s_vec = fma(float4(delta), k_vec, s_vec);

        if (cb_multi_seq) {
            s_ring[cb_slot * slot_stride_vec4 + row_vec_idx] = half4(clamp(s_vec, float4(-65500.0f), float4(65500.0f)));
        } else if (!linear_chain) {
            const uint32_t out_slot = ring_dst_slot_zr(p.base_slot, R, t);
            s_ring[out_slot * slot_stride_vec4 + row_vec_idx] = half4(clamp(s_vec, float4(-65500.0f), float4(65500.0f)));
        }

        const float out_j = simd_sum(dot(s_vec, q_vec)) * q_scale;
        if (lane == 0u) {
            raw_out[(t * 32u + vh) * 128u + row_j] = out_j;
        }
    }
    if (linear_chain && p.n_batch > 0u) {
        const uint32_t final_slot = cb_prefill_inplace ? (p.base_slot % R) : ((p.base_slot + p.n_batch) % R);
        s_ring[final_slot * slot_stride_vec4 + row_vec_idx] = half4(clamp(s_vec, float4(-65500.0f), float4(65500.0f)));
    }
}

// Phase C7 Prefill-Specialized Linear-Commit GDN Recurrence:
// Grid: (4, 32, 1) @ 256 threads (8 SGs x 4 rows/SG = 32 rows/TG, 4 TGs x 32 = 128 rows/head).
// Cooperatively tiles `TILE_T = 8` tokens of Q/K/V/decay/beta into `9.06 KiB` Threadgroup SRAM:
//   - Cuts redundant `Q/K` device reads by `32x` (`128 -> 4` TGs per head)
//   - Unlocks `4x` instruction-level parallelism across `s0..s3` `simd_sum` chains
//   - 100% bit-exact same FP32 recurrence math & `s_ring` FP16 commit as `qwen4_gdn_recurrence_4096`!
kernel void qwen4_gdn_recurrence_prefill(
    device uint8_t       * act_arena [[buffer(0)]],
    device half4         * s_ring    [[buffer(1)]],
    constant GdnParams   & p         [[buffer(2)]],
    uint3  tg_pos   [[threadgroup_position_in_grid]],
    uint   sg_id    [[simdgroup_index_in_threadgroup]],
    uint   lane     [[thread_index_in_simdgroup]]
) {
    const uint32_t base_row = tg_pos.x * 32u;
    const uint32_t vh       = tg_pos.y;
    if (base_row >= 128u || vh >= 32u || p.n_batch == 0u) return;

    const uint32_t kh = vh & 15u;
    const uint32_t row_off = sg_id * 4u;
    const uint32_t r0 = base_row + row_off;
    const uint32_t slot_stride_vec4 = 32u * 128u * 32u;
    const uint32_t R = max(p.ring_slots, 2u);

    device const half4 * src_base = s_ring + (p.base_slot % R) * slot_stride_vec4 + vh * (128u * 32u);
    float4 s0 = float4(src_base[(r0 + 0u) * 32u + lane]);
    float4 s1 = float4(src_base[(r0 + 1u) * 32u + lane]);
    float4 s2 = float4(src_base[(r0 + 2u) * 32u + lane]);
    float4 s3 = float4(src_base[(r0 + 3u) * 32u + lane]);

    device const float4 * q_all   = (device const float4 *)(act_arena + p.q_byte_offset);
    device const float4 * k_all   = (device const float4 *)(act_arena + p.k_byte_offset);
    device const float  * v_all   = (device const float  *)(act_arena + p.v_byte_offset);
    device const float  * dec_all = (device const float  *)(act_arena + p.decay_byte_offset);
    device const float  * bet_all = (device const float  *)(act_arena + p.beta_byte_offset);
    device float        * raw_out = (device float        *)(act_arena + p.raw_out_byte_offset);

    threadgroup float4 tg_q[8][32];
    threadgroup float4 tg_k[8][32];
    threadgroup float  tg_v[8][32];
    threadgroup float  tg_dec[8];
    threadgroup float  tg_bet[8];

    const float q_scale = 0.08838834764831845f;

    for (uint32_t t0 = 0; t0 < p.n_batch; t0 += 8u) {
        const uint32_t t_end = min(8u, p.n_batch - t0);
        if (sg_id < t_end) {
            const uint32_t t = t0 + sg_id;
            tg_q[sg_id][lane] = q_all[(t * 16u + kh) * 32u + lane];
            tg_k[sg_id][lane] = k_all[(t * 16u + kh) * 32u + lane];
            tg_v[sg_id][lane] = v_all[(t * 32u + vh) * 128u + base_row + lane];
            if (lane == 0u) {
                tg_dec[sg_id] = dec_all[t * 32u + vh];
                tg_bet[sg_id] = bet_all[t * 32u + vh];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint32_t dt = 0; dt < t_end; ++dt) {
            const float4 q_vec = tg_q[dt][lane];
            const float4 k_vec = tg_k[dt][lane];
            const float  dec   = tg_dec[dt];
            const float  bet   = tg_bet[dt];
            const float  v0    = tg_v[dt][row_off + 0u];
            const float  v1    = tg_v[dt][row_off + 1u];
            const float  v2    = tg_v[dt][row_off + 2u];
            const float  v3    = tg_v[dt][row_off + 3u];

            s0 *= dec;
            s1 *= dec;
            s2 *= dec;
            s3 *= dec;

            const float d0 = simd_sum(dot(s0, k_vec));
            const float d1 = simd_sum(dot(s1, k_vec));
            const float d2 = simd_sum(dot(s2, k_vec));
            const float d3 = simd_sum(dot(s3, k_vec));

            s0 = fma(float4((v0 - d0) * bet), k_vec, s0);
            s1 = fma(float4((v1 - d1) * bet), k_vec, s1);
            s2 = fma(float4((v2 - d2) * bet), k_vec, s2);
            s3 = fma(float4((v3 - d3) * bet), k_vec, s3);

            const float o0 = simd_sum(dot(s0, q_vec)) * q_scale;
            const float o1 = simd_sum(dot(s1, q_vec)) * q_scale;
            const float o2 = simd_sum(dot(s2, q_vec)) * q_scale;
            const float o3 = simd_sum(dot(s3, q_vec)) * q_scale;

            if (lane == 0u) {
                const uint32_t t = t0 + dt;
                *(device float4 *)(raw_out + (t * 32u + vh) * 128u + r0) = float4(o0, o1, o2, o3);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint32_t final_slot = (p.base_slot + p.n_batch) % R;
    device half4 * dst_base = s_ring + final_slot * slot_stride_vec4 + vh * (128u * 32u);
    dst_base[(r0 + 0u) * 32u + lane] = half4(clamp(s0, float4(-65500.0f), float4(65500.0f)));
    dst_base[(r0 + 1u) * 32u + lane] = half4(clamp(s1, float4(-65500.0f), float4(65500.0f)));
    dst_base[(r0 + 2u) * 32u + lane] = half4(clamp(s2, float4(-65500.0f), float4(65500.0f)));
    dst_base[(r0 + 3u) * 32u + lane] = half4(clamp(s3, float4(-65500.0f), float4(65500.0f)));
}

// ============================================================================
// Chunkwise WY (C = 32) GDN Prefill Kernels via `simdgroup_half8x8` (Zero-RAM-Overhead):
// Pass 1 (`qwen4_gdn_wy_prep_c32`): Fuses A_inv + causal Attn(Q*K^T) + WY factors W, U
//         in 2 x 64_K strips (`14,080 B <= 16 KiB` SRAM, 2+ TGs/core), eliminating
//         A_inv DRAM traffic and cutting barriers by >2x.
// Grid: (n_chunks, 32, 1), Threadgroup: 128 threads (4 SGs)
// ============================================================================
kernel void qwen4_gdn_wy_prep_c32(
    device uint8_t     * act_arena [[buffer(0)]],
    constant GdnParams & p         [[buffer(1)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint  tid    [[thread_index_in_threadgroup]],
    uint  sg_id  [[simdgroup_index_in_threadgroup]],
    uint  lane   [[thread_index_in_simdgroup]]
) {
    const uint32_t t0 = tg_pos.x * 32u;
    const uint32_t vh = tg_pos.y;
    if (t0 >= p.n_batch || vh >= 32u) return;

    const uint32_t L  = min(32u, p.n_batch - t0);
    const uint32_t kh = vh & 15u;
    const float q_scale = 0.08838834764831845f; // 1.0 / sqrt(128.0)

    device const float4 * q_all   = (device const float4 *)(act_arena + p.q_byte_offset);
    device const float4 * k_all   = (device const float4 *)(act_arena + p.k_byte_offset);
    device const float4 * v_all   = (device const float4 *)(act_arena + p.v_byte_offset);
    device const float  * dec_all = (device const float  *)(act_arena + p.decay_byte_offset);
    device const float  * bet_all = (device const float  *)(act_arena + p.beta_byte_offset);
    device half4        * attn_out = (device half4       *)(act_arena + p.wy_a_inv_byte_offset) + (tg_pos.x * 32u + vh) * 256u;
    device half4        * w_out   = (device half4        *)(act_arena + p.wy_w_byte_offset);
    device half4        * u_out   = (device half4        *)(act_arena + p.wy_u_byte_offset);

    alignas(16) threadgroup float tg_m[32][36]; // 4,608 B
    alignas(16) threadgroup half  tg_q[32][72]; // 4,608 B
    alignas(16) threadgroup half  tg_k[32][72]; // 4,608 B
    threadgroup float tg_g[32];                 //   128 B
    threadgroup float tg_bet[32];               //   128 B -> Total = 14,080 B <= 16,384 B

    if (sg_id == 0u) {
        const float dec_v = (lane < L) ? max(dec_all[(t0 + lane) * 32u + vh], 1e-30f) : 1.0f;
        tg_g[lane]   = simd_prefix_inclusive_sum(log(dec_v));
        tg_bet[lane] = (lane < L) ? bet_all[(t0 + lane) * 32u + vh] : 0.0f;
    }

    simdgroup_float8x8 m_mat[4], attn_mat[4];
    for (uint32_t jc = 0u; jc < 4u; ++jc) {
        m_mat[jc]    = simdgroup_float8x8(0.0f);
        attn_mat[jc] = simdgroup_float8x8(0.0f);
    }

    // 1) Compute lower-triangular K*K^T and Q*K^T in 2 x 64_K strips using `half8x8`
    const uint32_t row_ld = tid >> 2;
    const uint32_t s_ld   = tid & 3u;
    for (uint32_t kp = 0u; kp < 2u; ++kp) {
        if (row_ld < L) {
            const uint32_t qk_base = ((t0 + row_ld) * 16u + kh) * 32u + kp * 16u + s_ld * 4u;
            #pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) {
                *(threadgroup half4 *)&tg_q[row_ld][s_ld * 16u + c * 4u] =
                    half4(clamp(q_all[qk_base + c], float4(-65500.0f), float4(65500.0f)));
                *(threadgroup half4 *)&tg_k[row_ld][s_ld * 16u + c * 4u] =
                    half4(clamp(k_all[qk_base + c], float4(-65500.0f), float4(65500.0f)));
            }
        } else {
            #pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) {
                *(threadgroup half4 *)&tg_q[row_ld][s_ld * 16u + c * 4u] = half4(0.0h);
                *(threadgroup half4 *)&tg_k[row_ld][s_ld * 16u + c * 4u] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint32_t kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 mq_row, mk_row;
            simdgroup_load(mq_row, &tg_q[sg_id * 8u][kk], 72);
            simdgroup_load(mk_row, &tg_k[sg_id * 8u][kk], 72);
            for (uint32_t jc = 0u; jc <= sg_id; ++jc) {
                simdgroup_half8x8 mk_col;
                simdgroup_load(mk_col, &tg_k[jc * 8u][kk], 72, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(m_mat[jc],    mk_row, mk_col, m_mat[jc]);
                simdgroup_multiply_accumulate(attn_mat[jc], mq_row, mk_col, attn_mat[jc]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 2) Materialize causal Attn_causal[i, j] = (j <= i < L) ? q_scale * exp(G_i - G_j) * (Q*K^T) : 0
    for (uint32_t jc = 0u; jc <= sg_id; ++jc) {
        simdgroup_store(attn_mat[jc], &tg_m[sg_id * 8u][jc * 8u], 36);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t r0 = tid >> 3;
    const uint32_t c4 = tid & 7u;
    {
        half4 ha(0.0h), hb(0.0h);
        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            const uint32_t j = c4 * 4u + c;
            if (r0 < L && j <= r0) {
                const float v = tg_m[r0][j] * q_scale * exp(tg_g[r0] - tg_g[j]);
                ha[c] = half(clamp(v, -65500.0f, 65500.0f));
            }
            if ((r0 + 16u) < L && j <= (r0 + 16u)) {
                const float v = tg_m[r0 + 16u][j] * q_scale * exp(tg_g[r0 + 16u] - tg_g[j]);
                hb[c] = half(clamp(v, -65500.0f, 65500.0f));
            }
        }
        attn_out[r0 * 8u + c4]         = ha;
        attn_out[(r0 + 16u) * 8u + c4] = hb;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3) Build unit lower-triangular A = I + M in `tg_m`, solve A_inv in `tg_k` (FP32)
    for (uint32_t jc = 0u; jc <= sg_id; ++jc) {
        simdgroup_store(m_mat[jc], &tg_m[sg_id * 8u][jc * 8u], 36);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
        const uint32_t i = idx >> 5;
        const uint32_t j = idx & 31u;
        if (i < L && j < i) {
            tg_m[i][j] = tg_bet[i] * exp(tg_g[i] - tg_g[j]) * tg_m[i][j];
        } else {
            tg_m[i][j] = (i == j) ? 1.0f : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float (*tg_ainv_f)[36] = (threadgroup float (*)[36])tg_k;
    if (tid < 32u) {
        const uint32_t j = tid;
        for (uint32_t i = 0u; i < j; ++i) {
            tg_ainv_f[i][j] = 0.0f;
        }
        tg_ainv_f[j][j] = 1.0f;
        for (uint32_t i = j + 1u; i < 32u; ++i) {
            if (i < L) {
                float acc = -tg_m[i][j];
                for (uint32_t r = j + 1u; r < i; ++r) {
                    acc = fma(-tg_m[i][r], tg_ainv_f[r][j], acc);
                }
                tg_ainv_f[i][j] = acc;
            } else {
                tg_ainv_f[i][j] = 0.0f;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Convert FP32 A_inv -> `tg_ainv_h[32][40]` (`half`, 2,560 B aliasing `tg_m`)
    threadgroup half (*tg_ainv_h)[40] = (threadgroup half (*)[40])tg_m;
    *(threadgroup half4 *)&tg_ainv_h[r0][c4 * 4u] =
        half4(clamp(*(threadgroup float4 *)&tg_ainv_f[r0][c4 * 4u], float4(-65500.0f), float4(65500.0f)));
    *(threadgroup half4 *)&tg_ainv_h[r0 + 16u][c4 * 4u] =
        half4(clamp(*(threadgroup float4 *)&tg_ainv_f[r0 + 16u][c4 * 4u], float4(-65500.0f), float4(65500.0f)));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4) Compute W = A_inv * B_k and U = A_inv * B_v in 2 x 64_K strips via `half8x8`
    const float scale_k = (row_ld < L) ? (tg_bet[row_ld] * exp(tg_g[row_ld])) : 0.0f;
    const float scale_v = (row_ld < L) ? tg_bet[row_ld] : 0.0f;
    threadgroup float (*tg_out_w)[36] = (threadgroup float (*)[36])tg_q;
    threadgroup float (*tg_out_u)[36] = (threadgroup float (*)[36])tg_k;

    for (uint32_t kp = 0u; kp < 2u; ++kp) {
        if (row_ld < L) {
            const uint32_t k_base = ((t0 + row_ld) * 16u + kh) * 32u + kp * 16u + s_ld * 4u;
            const uint32_t v_base = ((t0 + row_ld) * 32u + vh) * 32u + kp * 16u + s_ld * 4u;
            #pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) {
                *(threadgroup half4 *)&tg_q[row_ld][s_ld * 16u + c * 4u] =
                    half4(clamp(k_all[k_base + c] * scale_k, float4(-65500.0f), float4(65500.0f)));
                *(threadgroup half4 *)&tg_k[row_ld][s_ld * 16u + c * 4u] =
                    half4(clamp(v_all[v_base + c] * scale_v, float4(-65500.0f), float4(65500.0f)));
            }
        } else {
            #pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) {
                *(threadgroup half4 *)&tg_q[row_ld][s_ld * 16u + c * 4u] = half4(0.0h);
                *(threadgroup half4 *)&tg_k[row_ld][s_ld * 16u + c * 4u] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 acc_w[8], acc_u[8];
        for (uint32_t jc = 0u; jc < 8u; ++jc) {
            acc_w[jc] = simdgroup_float8x8(0.0f);
            acc_u[jc] = simdgroup_float8x8(0.0f);
        }
        for (uint32_t kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 ma;
            simdgroup_load(ma, &tg_ainv_h[sg_id * 8u][kk], 40);
            #pragma unroll
            for (uint32_t jc = 0u; jc < 8u; ++jc) {
                simdgroup_half8x8 mb_k, mb_v;
                simdgroup_load(mb_k, &tg_q[kk][jc * 8u], 72);
                simdgroup_load(mb_v, &tg_k[kk][jc * 8u], 72);
                simdgroup_multiply_accumulate(acc_w[jc], ma, mb_k, acc_w[jc]);
                simdgroup_multiply_accumulate(acc_u[jc], ma, mb_v, acc_u[jc]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Flush cols 0..31 of current 64_K strip, then cols 32..63
        #pragma unroll
        for (uint32_t jc = 0u; jc < 4u; ++jc) {
            simdgroup_store(acc_w[jc], &tg_out_w[sg_id * 8u][jc * 8u], 36);
            simdgroup_store(acc_u[jc], &tg_out_u[sg_id * 8u][jc * 8u], 36);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (r0 < L) {
            const uint32_t out_idx0 = ((t0 + r0) * 32u + vh) * 32u + kp * 16u + c4;
            w_out[out_idx0] = half4(clamp(*(threadgroup float4 *)&tg_out_w[r0][c4 * 4u], float4(-65500.0f), float4(65500.0f)));
            u_out[out_idx0] = half4(clamp(*(threadgroup float4 *)&tg_out_u[r0][c4 * 4u], float4(-65500.0f), float4(65500.0f)));
        }
        if (r0 + 16u < L) {
            const uint32_t out_idx1 = ((t0 + r0 + 16u) * 32u + vh) * 32u + kp * 16u + c4;
            w_out[out_idx1] = half4(clamp(*(threadgroup float4 *)&tg_out_w[r0 + 16u][c4 * 4u], float4(-65500.0f), float4(65500.0f)));
            u_out[out_idx1] = half4(clamp(*(threadgroup float4 *)&tg_out_u[r0 + 16u][c4 * 4u], float4(-65500.0f), float4(65500.0f)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint32_t jc = 0u; jc < 4u; ++jc) {
            simdgroup_store(acc_w[4u + jc], &tg_out_w[sg_id * 8u][jc * 8u], 36);
            simdgroup_store(acc_u[4u + jc], &tg_out_u[sg_id * 8u][jc * 8u], 36);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (r0 < L) {
            const uint32_t out_idx0 = ((t0 + r0) * 32u + vh) * 32u + kp * 16u + 8u + c4;
            w_out[out_idx0] = half4(clamp(*(threadgroup float4 *)&tg_out_w[r0][c4 * 4u], float4(-65500.0f), float4(65500.0f)));
            u_out[out_idx0] = half4(clamp(*(threadgroup float4 *)&tg_out_u[r0][c4 * 4u], float4(-65500.0f), float4(65500.0f)));
        }
        if (r0 + 16u < L) {
            const uint32_t out_idx1 = ((t0 + r0 + 16u) * 32u + vh) * 32u + kp * 16u + 8u + c4;
            w_out[out_idx1] = half4(clamp(*(threadgroup float4 *)&tg_out_w[r0 + 16u][c4 * 4u], float4(-65500.0f), float4(65500.0f)));
            u_out[out_idx1] = half4(clamp(*(threadgroup float4 *)&tg_out_u[r0 + 16u][c4 * 4u], float4(-65500.0f), float4(65500.0f)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Pass 2 (`qwen4_gdn_wy_scan_out_c32`): V3 Register-only `simdgroup_half8x8 s_h[16]` inter-chunk scan
//         & intra-chunk output (`9,856 B <= 10,922 B` SRAM = 3 TGs/core, 0 `tg_s` spills).
// Grid: (4, 32, 1) -> each TG owns `32` V-cols of `S^T` (`4` SGs x `8` V-cols x `16` K-tiles of `8x8`).
kernel void qwen4_gdn_wy_scan_out_c32(
    device uint8_t     * act_arena [[buffer(0)]],
    device half4       * s_ring    [[buffer(1)]],
    constant GdnParams & p         [[buffer(2)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint  tid    [[thread_index_in_threadgroup]],
    uint  sg_id  [[simdgroup_index_in_threadgroup]],
    uint  lane   [[thread_index_in_simdgroup]]
) {
    const uint32_t v_block = tg_pos.x;
    const uint32_t vh      = tg_pos.y;
    if (v_block >= 4u || vh >= 32u || p.n_batch == 0u) return;

    const uint32_t v_base = v_block * 32u;
    const uint32_t kh     = vh & 15u;
    const uint32_t slot_stride_vec4 = 32u * 128u * 32u;
    const uint32_t R = max(p.ring_slots, 2u);
    const float q_scale = 0.08838834764831845f;

    device const float4 * q_all   = (device const float4 *)(act_arena + p.q_byte_offset);
    device const float4 * k_all   = (device const float4 *)(act_arena + p.k_byte_offset);
    device const float  * dec_all = (device const float  *)(act_arena + p.decay_byte_offset);
    device const half4  * attn_in = (device const half4  *)(act_arena + p.wy_a_inv_byte_offset);
    device const half4  * wy_w    = (device const half4  *)(act_arena + p.wy_w_byte_offset);
    device const half4  * wy_u    = (device const half4  *)(act_arena + p.wy_u_byte_offset);
    device float        * raw_out = (device float        *)(act_arena + p.raw_out_byte_offset);

    alignas(16) threadgroup half tg_wk[32][72];    // 4,608 B (64_K staging + float [32][36])
    alignas(16) threadgroup half tg_d[32][40];     // 2,560 B (`D` [32_T][32_V] half)
    alignas(16) threadgroup half tg_attn[32][40];  // 2,560 B (`Attn_causal` [32][32] half)
    threadgroup float tg_g[32];                    //   128 B -> Total = 9,856 B <= 10,922 B (3 TGs/core)

    threadgroup float (*tg_f)[36] = (threadgroup float (*)[36])tg_wk;

    const uint32_t row_ld = tid >> 2;
    const uint32_t s_ld   = tid & 3u;
    const uint32_t r0     = tid >> 3;
    const uint32_t c4     = tid & 7u;

    // Load initial state `S^T` (`128_K x 32_V`) once from `s_ring[base_slot]` into `s_h[16]`
    simdgroup_half8x8 s_h[16];
    device const half4 * src_base = s_ring + (p.base_slot % R) * slot_stride_vec4 + vh * (128u * 32u);
    for (uint32_t kp = 0u; kp < 2u; ++kp) {
        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            *(threadgroup half4 *)&tg_wk[row_ld][s_ld * 16u + c * 4u] =
                src_base[(v_base + row_ld) * 32u + kp * 16u + s_ld * 4u + c];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint32_t kb = 0u; kb < 8u; ++kb) {
            simdgroup_load(s_h[kp * 8u + kb], &tg_wk[sg_id * 8u][kb * 8u], 72, ulong2(0, 0), true);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint32_t t0 = 0u; t0 < p.n_batch; t0 += 32u) {
        const uint32_t L = min(32u, p.n_batch - t0);
        if (sg_id == 0u) {
            const float dec_v = (lane < L) ? max(dec_all[(t0 + lane) * 32u + vh], 1e-30f) : 1.0f;
            tg_g[lane] = simd_prefix_inclusive_sum(log(dec_v));
        }

        // Preload causal `Attn_causal` [32][32] `half`
        device const half4 * chunk_attn = attn_in + ((t0 >> 5) * 32u + vh) * 256u;
        *(threadgroup half4 *)&tg_attn[r0][c4 * 4u]       = chunk_attn[r0 * 8u + c4];
        *(threadgroup half4 *)&tg_attn[r0 + 16u][c4 * 4u] = chunk_attn[(r0 + 16u) * 8u + c4];

        // Step 1: `D = U - W * S^T` (`32_T x 32_V`) over 2 x 64_K strips
        simdgroup_float8x8 d_mat[4];
        for (uint32_t ti = 0u; ti < 4u; ++ti) {
            d_mat[ti] = simdgroup_float8x8(0.0f);
        }
        for (uint32_t kp = 0u; kp < 2u; ++kp) {
            if (row_ld < L) {
                device const half4 * ws = wy_w + ((t0 + row_ld) * 32u + vh) * 32u + kp * 16u + s_ld * 4u;
                #pragma unroll
                for (uint32_t c = 0u; c < 4u; ++c) {
                    *(threadgroup half4 *)&tg_wk[row_ld][s_ld * 16u + c * 4u] = ws[c];
                }
            } else {
                #pragma unroll
                for (uint32_t c = 0u; c < 4u; ++c) {
                    *(threadgroup half4 *)&tg_wk[row_ld][s_ld * 16u + c * 4u] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint32_t kb = 0u; kb < 8u; ++kb) {
                const simdgroup_half8x8 sh = s_h[kp * 8u + kb];
                #pragma unroll
                for (uint32_t ti = 0u; ti < 4u; ++ti) {
                    simdgroup_half8x8 mw;
                    simdgroup_load(mw, &tg_wk[ti * 8u][kb * 8u], 72);
                    simdgroup_multiply_accumulate(d_mat[ti], mw, sh, d_mat[ti]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint32_t ti = 0u; ti < 4u; ++ti) {
            simdgroup_store(d_mat[ti], &tg_f[ti * 8u][sg_id * 8u], 36);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (r0 < L) {
            const float4 u4a = float4(wy_u[((t0 + r0) * 32u + vh) * 32u + v_block * 8u + c4]);
            const float4 dfa = *(threadgroup float4 *)&tg_f[r0][c4 * 4u];
            *(threadgroup half4 *)&tg_d[r0][c4 * 4u] = half4(clamp(u4a - dfa, float4(-65500.0f), float4(65500.0f)));
        } else {
            *(threadgroup half4 *)&tg_d[r0][c4 * 4u] = half4(0.0h);
        }
        if (r0 + 16u < L) {
            const float4 u4b = float4(wy_u[((t0 + r0 + 16u) * 32u + vh) * 32u + v_block * 8u + c4]);
            const float4 dfb = *(threadgroup float4 *)&tg_f[r0 + 16u][c4 * 4u];
            *(threadgroup half4 *)&tg_d[r0 + 16u][c4 * 4u] = half4(clamp(u4b - dfb, float4(-65500.0f), float4(65500.0f)));
        } else {
            *(threadgroup half4 *)&tg_d[r0 + 16u][c4 * 4u] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step 2: `O_inter = Q * S^T` (2 x 64_K strips)
        simdgroup_float8x8 o_mat[4];
        for (uint32_t ti = 0u; ti < 4u; ++ti) {
            o_mat[ti] = simdgroup_float8x8(0.0f);
        }
        for (uint32_t kp = 0u; kp < 2u; ++kp) {
            if (row_ld < L) {
                const uint32_t q_base = ((t0 + row_ld) * 16u + kh) * 32u + kp * 16u + s_ld * 4u;
                #pragma unroll
                for (uint32_t c = 0u; c < 4u; ++c) {
                    *(threadgroup half4 *)&tg_wk[row_ld][s_ld * 16u + c * 4u] =
                        half4(clamp(q_all[q_base + c], float4(-65500.0f), float4(65500.0f)));
                }
            } else {
                #pragma unroll
                for (uint32_t c = 0u; c < 4u; ++c) {
                    *(threadgroup half4 *)&tg_wk[row_ld][s_ld * 16u + c * 4u] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint32_t kb = 0u; kb < 8u; ++kb) {
                const simdgroup_half8x8 sh = s_h[kp * 8u + kb];
                #pragma unroll
                for (uint32_t ti = 0u; ti < 4u; ++ti) {
                    simdgroup_half8x8 mq;
                    simdgroup_load(mq, &tg_wk[ti * 8u][kb * 8u], 72);
                    simdgroup_multiply_accumulate(o_mat[ti], mq, sh, o_mat[ti]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Step 3: `O_intra = Attn_causal * D` (reusing `d_mat`), then flush `O_inter * scale + O_intra`
        for (uint32_t ti = 0u; ti < 4u; ++ti) {
            d_mat[ti] = simdgroup_float8x8(0.0f);
            for (uint32_t kc = 0u; kc <= ti; ++kc) {
                simdgroup_half8x8 ma, md;
                simdgroup_load(ma, &tg_attn[ti * 8u][kc * 8u], 40);
                simdgroup_load(md, &tg_d[kc * 8u][sg_id * 8u], 40);
                simdgroup_multiply_accumulate(d_mat[ti], ma, md, d_mat[ti]);
            }
        }

        for (uint32_t ti = 0u; ti < 4u; ++ti) {
            simdgroup_store(o_mat[ti], &tg_f[ti * 8u][sg_id * 8u], 36);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float4 oi0 = (r0 < L)
            ? (*(threadgroup float4 *)&tg_f[r0][c4 * 4u] * (q_scale * exp(tg_g[r0])))
            : float4(0.0f);
        const float4 oi1 = ((r0 + 16u) < L)
            ? (*(threadgroup float4 *)&tg_f[r0 + 16u][c4 * 4u] * (q_scale * exp(tg_g[r0 + 16u])))
            : float4(0.0f);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint32_t ti = 0u; ti < 4u; ++ti) {
            simdgroup_store(d_mat[ti], &tg_f[ti * 8u][sg_id * 8u], 36);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (r0 < L) {
            const float4 oa0 = *(threadgroup float4 *)&tg_f[r0][c4 * 4u];
            *(device float4 *)(raw_out + ((t0 + r0) * 32u + vh) * 128u + v_base + c4 * 4u) = oi0 + oa0;
        }
        if (r0 + 16u < L) {
            const float4 oa1 = *(threadgroup float4 *)&tg_f[r0 + 16u][c4 * 4u];
            *(device float4 *)(raw_out + ((t0 + r0 + 16u) * 32u + vh) * 128u + v_base + c4 * 4u) = oi1 + oa1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step 4: `S^T = exp(G_{L-1}) * S^T + K_scaled^T * D` (all 4 SGs active on both 64_K strips)
        const float g_last = tg_g[L - 1u];
        const simdgroup_half8x8 diag_decay(half(exp(g_last)));
        const float k_scale = (row_ld < L) ? exp(g_last - tg_g[row_ld]) : 0.0f;
        for (uint32_t kp = 0u; kp < 2u; ++kp) {
            if (row_ld < L) {
                const uint32_t k_base = ((t0 + row_ld) * 16u + kh) * 32u + kp * 16u + s_ld * 4u;
                #pragma unroll
                for (uint32_t c = 0u; c < 4u; ++c) {
                    *(threadgroup half4 *)&tg_wk[row_ld][s_ld * 16u + c * 4u] =
                        half4(clamp(k_all[k_base + c] * k_scale, float4(-65500.0f), float4(65500.0f)));
                }
            } else {
                #pragma unroll
                for (uint32_t c = 0u; c < 4u; ++c) {
                    *(threadgroup half4 *)&tg_wk[row_ld][s_ld * 16u + c * 4u] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 ds[8];
            #pragma unroll
            for (uint32_t kb = 0u; kb < 8u; ++kb) {
                ds[kb] = simdgroup_float8x8(0.0f);
            }
            #pragma unroll
            for (uint32_t ti = 0u; ti < 4u; ++ti) {
                simdgroup_half8x8 md;
                simdgroup_load(md, &tg_d[ti * 8u][sg_id * 8u], 40);
                #pragma unroll
                for (uint32_t kb = 0u; kb < 8u; ++kb) {
                    simdgroup_half8x8 mk_t;
                    simdgroup_load(mk_t, &tg_wk[ti * 8u][kb * 8u], 72, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(ds[kb], mk_t, md, ds[kb]);
                }
            }
            #pragma unroll
            for (uint32_t kb = 0u; kb < 8u; ++kb) {
                simdgroup_multiply_accumulate(s_h[kp * 8u + kb], diag_decay, s_h[kp * 8u + kb], ds[kb]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Store final `S^T` from registers `s_h[16]` to `s_ring[final_slot]`
    const uint32_t final_slot = (p.base_slot + p.n_batch) % R;
    device half4 * dst_base = s_ring + final_slot * slot_stride_vec4 + vh * (128u * 32u);
    for (uint32_t kp = 0u; kp < 2u; ++kp) {
        #pragma unroll
        for (uint32_t kb = 0u; kb < 8u; ++kb) {
            simdgroup_store(s_h[kp * 8u + kb], &tg_wk[sg_id * 8u][kb * 8u], 72, ulong2(0, 0), true);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            dst_base[(v_base + row_ld) * 32u + kp * 16u + s_ld * 4u + c] =
                *(threadgroup half4 *)&tg_wk[row_ld][s_ld * 16u + c * 4u];
        }
        if (kp == 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void qwen4_gdn_rmsnorm_gate(
    device const uint8_t * weight_arena [[buffer(0)]],
    device uint8_t       * act_arena    [[buffer(1)]],
    constant GdnParams   & p            [[buffer(2)]],
    uint3  tg_pos   [[threadgroup_position_in_grid]],
    uint   sg_id    [[simdgroup_index_in_threadgroup]],
    uint   lane     [[thread_index_in_simdgroup]]
) {
    const uint32_t vh = tg_pos.x * 4u + sg_id;
    const uint32_t t  = tg_pos.y;
    if (vh >= 32u || t >= p.n_batch) return;

    const uint32_t head_vec4_off = (t * 32u + vh) * 32u + lane;
    device const float4 * raw_in4   = (device const float4 *)(act_arena + p.raw_out_byte_offset);
    device const float4 * z_in4     = (device const float4 *)(act_arena + p.z_byte_offset);
    device const float4 * ssm_norm4 = (device const float4 *)(weight_arena + p.ssm_norm_core_offset);
    device float4       * out4      = (device float4 *)(act_arena + p.gated_out_byte_offset);

    const float4 r = raw_in4[head_vec4_off];
    const float4 z = z_in4[head_vec4_off];
    const float4 w = ssm_norm4[lane];

    const float ss = simd_sum(dot(r, r)) * (1.0f / 128.0f);
    const float inv_rms = rsqrt(ss + 1e-6f);
    const float4 sig_z = 1.0f / (1.0f + exp(-z));

    out4[head_vec4_off] = (r * inv_rms) * w * sig_z;
}


// Zero-Copy Z_R Modular `ssm_conv1d` Ring (`[R slots, 3, 8192]` per layer, `0` memcpy on commit!)
kernel void qwen4_gdn_conv1d_silu(
    device const uint8_t       * weight_arena [[buffer(0)]],
    device uint8_t             * act_arena    [[buffer(1)]],
    device float               * conv_ring    [[buffer(2)]], // [R slots, 3, 8192]
    constant GdnConvPrepParams & p            [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint32_t c = gid;
    if (c >= 8192u) return;

    device const float4 * w_all = (device const float4 *)(weight_arena + p.conv_w_core_offset);
    const float4 w = w_all[c];

    const uint32_t R = max(p.ring_slots, 2u);
    const uint32_t slot_stride = 3u * 8192u;
    float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f;

    device const float * qkvz = (device const float *)(act_arena + p.qkvz_byte_offset);
    device float * conv_out   = (device float *)(act_arena + p.conv_raw_byte_offset);
    device float * v_out      = (device float *)(act_arena + p.v_out_byte_offset);
    device float * z_out      = (device float *)(act_arena + p.z_out_byte_offset);

    const bool linear_commit      = (p.parent_packed == 0xFFFFFFFEu);
    const bool cb_prefill_inplace = (p.parent_packed == 0xFFFFFFFCu);
    const bool cb_multi_seq_pack  = (p.parent_packed == 0xFFFFFFFDu);
    const bool cb_multi_seq_ptr   = (p.parent_packed == 0xFFFFFFFBu);
    const bool cb_multi_seq       = cb_multi_seq_pack || cb_multi_seq_ptr;
    const bool linear_chain       = linear_commit || cb_prefill_inplace;
    if (linear_chain && p.n_batch > 0u) {
        device const float * h_src = conv_ring + (p.base_slot % R) * slot_stride;
        h0 = h_src[0u * 8192u + c];
        h1 = h_src[1u * 8192u + c];
        h2 = h_src[2u * 8192u + c];
    }

    for (uint32_t t = 0; t < p.n_batch; ++t) {
        uint32_t cb_slot = 0u;
        if (cb_multi_seq) {
            cb_slot = cb_multi_seq_ptr
                ? ((((device const uint4 *)(act_arena + p.base_slot))[t].z) % R)
                : (((p.base_slot >> (t * 4u)) & 0xFu) % R);
            device const float * h_src = conv_ring + cb_slot * slot_stride;
            h0 = h_src[0u * 8192u + c];
            h1 = h_src[1u * 8192u + c];
            h2 = h_src[2u * 8192u + c];
        } else if (!linear_chain) {
            const uint32_t p_nib = ring_parent_nibble(p.parent_packed, t);
            if (t == 0u || p_nib != (t - 1u)) {
                const uint32_t src_slot = ring_src_slot_zr(p.base_slot, R, p.parent_packed, t);
                device const float * h_src = conv_ring + src_slot * slot_stride;
                h0 = h_src[0u * 8192u + c];
                h1 = h_src[1u * 8192u + c];
                h2 = h_src[2u * 8192u + c];
            }
        }
        const float x_cur = qkvz[t * 12288u + c];
        const float y = w.x * h0 + w.y * h1 + w.z * h2 + w.w * x_cur;
        const float y_silu = y / (1.0f + exp(-y));
        conv_out[t * 8192u + c] = y_silu;

        if (c >= 4096u) {
            const uint32_t vc = c - 4096u;
            v_out[t * 4096u + vc] = y_silu;
            z_out[t * 4096u + vc] = qkvz[t * 12288u + 8192u + vc];
        }

        h0 = h1;
        h1 = h2;
        h2 = x_cur;
        if (cb_multi_seq) {
            device float * snap = conv_ring + cb_slot * slot_stride;
            snap[0u * 8192u + c] = h0;
            snap[1u * 8192u + c] = h1;
            snap[2u * 8192u + c] = h2;
        } else if (!linear_chain) {
            const uint32_t out_slot = ring_dst_slot_zr(p.base_slot, R, t);
            device float * snap = conv_ring + out_slot * slot_stride;
            snap[0u * 8192u + c] = h0;
            snap[1u * 8192u + c] = h1;
            snap[2u * 8192u + c] = h2;
        }
    }
    if (linear_chain && p.n_batch > 0u) {
        const uint32_t final_slot = cb_prefill_inplace ? (p.base_slot % R) : ((p.base_slot + p.n_batch) % R);
        device float * snap = conv_ring + final_slot * slot_stride;
        snap[0u * 8192u + c] = h0;
        snap[1u * 8192u + c] = h1;
        snap[2u * 8192u + c] = h2;
    }
}

kernel void qwen4_gdn_l2_gates_prep(
    device const uint8_t       * weight_arena [[buffer(0)]],
    device uint8_t             * act_arena    [[buffer(1)]],
    constant GdnConvPrepParams & p            [[buffer(2)]],
    uint3  tg_pos   [[threadgroup_position_in_grid]],
    uint   sg_id    [[simdgroup_index_in_threadgroup]],
    uint   lane     [[thread_index_in_simdgroup]]
) {
    const uint32_t h_idx = tg_pos.x * 4u + sg_id;
    const uint32_t t     = tg_pos.y;
    if (h_idx >= 32u || t >= p.n_batch) return;

    device const float4 * conv4 = (device const float4 *)(act_arena + p.conv_raw_byte_offset) + (t * 64u + h_idx) * 32u;
    const float4 v = conv4[lane];
    const float inv_l2 = rsqrt(simd_sum(dot(v, v)) + 1e-6f);

    if (h_idx < 16u) {
        device float4 * q4 = (device float4 *)(act_arena + p.q_l2_byte_offset) + (t * 16u + h_idx) * 32u;
        q4[lane] = v * inv_l2;
    } else {
        device float4 * k4 = (device float4 *)(act_arena + p.k_l2_byte_offset) + (t * 16u + (h_idx - 16u)) * 32u;
        k4[lane] = v * inv_l2;
    }

    if (lane == 0u) {
        device const float * ba      = (device const float *)(act_arena + p.ba_byte_offset) + t * 64u;
        device const float * dt_bias = (device const float *)(weight_arena + p.dt_bias_core_offset);
        device const float * ssm_a   = (device const float *)(weight_arena + p.ssm_a_core_offset);

        const float raw_b = ba[h_idx];
        const float raw_a = ba[32u + h_idx] + dt_bias[h_idx];
        const float sp    = (raw_a > 20.0f) ? raw_a : ((raw_a < -20.0f) ? exp(raw_a) : log(1.0f + exp(raw_a)));
        ((device float *)(act_arena + p.beta_out_byte_offset))[t * 32u + h_idx]  = 1.0f / (1.0f + exp(-raw_b));
        ((device float *)(act_arena + p.decay_out_byte_offset))[t * 32u + h_idx] = exp(sp * ssm_a[h_idx]);
    }
}

