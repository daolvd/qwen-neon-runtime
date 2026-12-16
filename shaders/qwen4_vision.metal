#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

// ============================================================================
// Qwen4-35B-A3B Native Vision Transformer (`mmproj-F16.gguf`) Metal 3.1 Kernels
//   - 27-layer ViT (`d=1152`, `16` heads, `hd=72`, `ffn=4304`, LayerNorm + GELU_tanh)
//   - 2x2 Spatial Patch Merger (`qwen3vl_merger`: `post_ln(1152)` -> `4608 -> 4608 -> 2048`, exact GELU)
//   - 100% FP32 accumulation in all GEMM, LayerNorm, 2D RoPE, and Bidirectional FlashAttention kernels
// ============================================================================

struct VitGemmParams {
    uint64_t w_byte_offset;
    uint64_t bias_byte_offset;
    uint32_t x_byte_offset;
    uint32_t y_byte_offset;
    uint32_t res_byte_offset;
    uint32_t m_rows;
    uint32_t k_in;
    uint32_t n_out;
    uint32_t flags; // bit0=has_bias, bit1=has_res_f32, bit2=out_f32, bits[4..3]=act(0=none,1=gelu_tanh,2=gelu_exact)
    uint32_t pad0;
};

struct VitLayerNormParams {
    uint64_t w_byte_offset;
    uint64_t b_byte_offset;
    uint32_t x_byte_offset;
    uint32_t y_byte_offset;
    uint32_t n_rows;
    uint32_t dim; // 1152
    float    eps;
    uint32_t pad0;
};

struct VitRope2DParams {
    uint32_t qkv_byte_offset;
    uint32_t q_out_byte_offset;
    uint32_t k_out_byte_offset;
    uint32_t v_out_byte_offset;
    uint32_t pos_hw_byte_offset;
    uint32_t n_patches;
    uint32_t num_heads; // 16
    uint32_t head_dim;  // 72
};

struct VitAttnParams {
    uint32_t q_byte_offset;
    uint32_t k_byte_offset;
    uint32_t v_byte_offset;
    uint32_t out_byte_offset;
    uint32_t n_patches;
    uint32_t num_heads; // 16
    float    scale_log2; // (1 / sqrt(72)) * log2(e)
    uint32_t pad0;
};

constant float VIT_ROPE72_INV_FREQ[18] = {
    1.0000000000f, 0.5994842503f, 0.3593813664f, 0.2154434690f,
    0.1291549665f, 0.0774263683f, 0.0464158883f, 0.0278255940f,
    0.0166810054f, 0.0100000000f, 0.0059948425f, 0.0035938137f,
    0.0021544347f, 0.0012915497f, 0.0007742637f, 0.0004641589f,
    0.0002782559f, 0.0001668101f
};

inline float vit_gelu_tanh(float x) {
    const float c = 0.7978845608f * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanh(clamp(c, -10.0f, 10.0f)));
}

// Accurate Abramowitz-Stegun 7.1.26 erf(x) (max abs error < 1.5e-7) for exact `nn.GELU()` in `mm.0`
inline float vit_erf_approx(float x) {
    const float s = (x < 0.0f) ? -1.0f : 1.0f;
    const float ax = fabs(x);
    const float t = 1.0f / (1.0f + 0.3275911f * ax);
    const float poly = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    return s * (1.0f - poly * exp(-ax * ax));
}

inline float vit_gelu_exact(float x) {
    return 0.5f * x * (1.0f + vit_erf_approx(x * 0.7071067812f));
}

// ============================================================================
// 1) Steel `64x64` FP16->FP32 `simdgroup_matrix` GEMM + Fused Bias/GELU/Residual
//    Grid: (ceil(N/64), ceil(M/64), 1) @ 256 threads (8 SGs), 8 KiB SRAM (3-4 TGs/core!)
//    Requires `k_in % 16 == 0` (exact for ALL Qwen4 ViT dims: 768, 1152, 4304, 4608).
// ============================================================================
kernel void qwen4_vit_gemm_f16(
    device const uint8_t  * weight_arena [[buffer(0)]],
    device uint8_t        * act_arena    [[buffer(1)]],
    constant VitGemmParams & p           [[buffer(2)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint  tid    [[thread_index_in_threadgroup]],
    uint  sg_id  [[simdgroup_index_in_threadgroup]],
    uint  lane   [[thread_index_in_simdgroup]]
) {
    const uint32_t n_base = tg_pos.x * 64u;
    const uint32_t m_base = tg_pos.y * 64u;
    if (n_base >= p.n_out || m_base >= p.m_rows) return;

    const uint32_t sg_n  = sg_id & 3u;
    const uint32_t sg_m  = sg_id >> 2;
    const uint32_t n_sub = sg_n * 16u;
    const uint32_t m_sub = sg_m * 32u;

    alignas(16) threadgroup half  tg_x[64][24];
    alignas(16) threadgroup half  tg_w[64][24];
    alignas(16) threadgroup float tg_ep[8][64];

    device const half * x_ptr = (device const half *)(act_arena + p.x_byte_offset);
    device const half * w_ptr = (device const half *)(weight_arena + p.w_byte_offset);

    simdgroup_matrix<float, 8, 8> acc[4][2];
    #pragma unroll
    for (uint32_t mi = 0u; mi < 4u; ++mi) {
        #pragma unroll
        for (uint32_t ni = 0u; ni < 2u; ++ni) {
            acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint32_t ld_r = tid >> 2;        // 0..63
    const uint32_t ld_c = (tid & 3u) * 4u; // 0, 4, 8, 12
    const uint32_t gx_r = m_base + ld_r;
    const uint32_t gw_r = n_base + ld_r;
    const bool valid_x  = (gx_r < p.m_rows);
    const bool valid_w  = (gw_r < p.n_out);

    for (uint32_t k0 = 0u; k0 < p.k_in; k0 += 16u) {
        const uint32_t kc = k0 + ld_c;
        if (valid_x && kc < p.k_in) {
            *(threadgroup half4 *)(&tg_x[ld_r][ld_c]) = *(device const half4 *)(x_ptr + uint64_t(gx_r) * p.k_in + kc);
        } else {
            *(threadgroup half4 *)(&tg_x[ld_r][ld_c]) = half4(0.0h);
        }
        if (valid_w && kc < p.k_in) {
            *(threadgroup half4 *)(&tg_w[ld_r][ld_c]) = *(device const half4 *)(w_ptr + uint64_t(gw_r) * p.k_in + kc);
        } else {
            *(threadgroup half4 *)(&tg_w[ld_r][ld_c]) = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint32_t kk = 0u; kk < 16u; kk += 8u) {
            simdgroup_matrix<half, 8, 8> mw0, mw1;
            simdgroup_load(mw0, &tg_w[n_sub + 0u][kk], 24u, ulong2(0, 0), true);
            simdgroup_load(mw1, &tg_w[n_sub + 8u][kk], 24u, ulong2(0, 0), true);
            #pragma unroll
            for (uint32_t mi = 0u; mi < 4u; ++mi) {
                simdgroup_matrix<half, 8, 8> mx;
                simdgroup_load(mx, &tg_x[m_sub + mi * 8u][kk], 24u);
                simdgroup_multiply_accumulate(acc[mi][0], mx, mw0, acc[mi][0]);
                simdgroup_multiply_accumulate(acc[mi][1], mx, mw1, acc[mi][1]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const bool has_bias = (p.flags & 1u) != 0u;
    const bool has_res  = (p.flags & 2u) != 0u;
    const bool out_f32  = (p.flags & 4u) != 0u;
    const uint32_t act  = (p.flags >> 3) & 3u;

    device const float * bias_ptr = has_bias ? (device const float *)(weight_arena + p.bias_byte_offset) : nullptr;
    device const float * res_ptr  = has_res  ? (device const float *)(act_arena + p.res_byte_offset) : nullptr;
    device float       * y_f32    = (device float *)(act_arena + p.y_byte_offset);
    device half        * y_f16    = (device half *)(act_arena + p.y_byte_offset);

    #pragma unroll
    for (uint32_t mi = 0u; mi < 4u; ++mi) {
        #pragma unroll
        for (uint32_t ni = 0u; ni < 2u; ++ni) {
            simdgroup_store(acc[mi][ni], &tg_ep[sg_id][0], 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint32_t s = 0u; s < 2u; ++s) {
                const uint32_t idx = lane + s * 32u;
                const uint32_t rm = m_base + m_sub + mi * 8u + (idx >> 3);
                const uint32_t rn = n_base + n_sub + ni * 8u + (idx & 7u);
                if (rm < p.m_rows && rn < p.n_out) {
                    float v = tg_ep[sg_id][idx];
                    if (has_bias) v += bias_ptr[rn];
                    if (act == 1u) v = vit_gelu_tanh(v);
                    else if (act == 2u) v = vit_gelu_exact(v);
                    if (has_res) v += res_ptr[uint64_t(rm) * p.n_out + rn];
                    if (out_f32) {
                        y_f32[uint64_t(rm) * p.n_out + rn] = v;
                    } else {
                        y_f16[uint64_t(rm) * p.n_out + rn] = half(clamp(v, -65500.0f, 65500.0f));
                    }
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ============================================================================
// 2) Exact 1-Pass Register LayerNorm (`FP32 -> FP16`, `dim = 1152`)
//    Grid: (n_rows, 1, 1) @ 128 threads (`128 * 9 = 1152` exact, ZERO DRAM re-read!)
// ============================================================================
kernel void qwen4_vit_layernorm_f32_to_f16(
    device const uint8_t        * weight_arena [[buffer(0)]],
    device uint8_t              * act_arena    [[buffer(1)]],
    constant VitLayerNormParams & p            [[buffer(2)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint  tid    [[thread_index_in_threadgroup]],
    uint  sg_id  [[simdgroup_index_in_threadgroup]],
    uint  lane   [[thread_index_in_simdgroup]]
) {
    const uint32_t row = tg_pos.x;
    if (row >= p.n_rows) return;

    device const float * x_row = (device const float *)(act_arena + p.x_byte_offset) + uint64_t(row) * p.dim;
    device half        * y_row = (device half *)(act_arena + p.y_byte_offset) + uint64_t(row) * p.dim;
    device const float * w     = (device const float *)(weight_arena + p.w_byte_offset);
    device const float * b     = (device const float *)(weight_arena + p.b_byte_offset);

    float vals[9];
    float local_sum = 0.0f;
    #pragma unroll
    for (uint32_t j = 0u; j < 9u; ++j) {
        const uint32_t idx = tid + j * 128u;
        const float v = (idx < p.dim) ? x_row[idx] : 0.0f;
        vals[j] = v;
        local_sum += v;
    }

    threadgroup float tg_sum[4];
    threadgroup float tg_ss[4];
    const float sg_sum = simd_sum(local_sum);
    if (lane == 0u) tg_sum[sg_id] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = (tg_sum[0] + tg_sum[1] + tg_sum[2] + tg_sum[3]) / float(p.dim);

    float local_ss = 0.0f;
    #pragma unroll
    for (uint32_t j = 0u; j < 9u; ++j) {
        const uint32_t idx = tid + j * 128u;
        if (idx < p.dim) {
            const float d = vals[j] - mean;
            vals[j] = d;
            local_ss = fma(d, d, local_ss);
        }
    }
    const float sg_ss = simd_sum(local_ss);
    if (lane == 0u) tg_ss[sg_id] = sg_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_std = rsqrt((tg_ss[0] + tg_ss[1] + tg_ss[2] + tg_ss[3]) / float(p.dim) + p.eps);

    #pragma unroll
    for (uint32_t j = 0u; j < 9u; ++j) {
        const uint32_t idx = tid + j * 128u;
        if (idx < p.dim) {
            const float out_v = vals[j] * inv_std * w[idx] + b[idx];
            y_row[idx] = half(clamp(out_v, -65500.0f, 65500.0f));
        }
    }
}

// ============================================================================
// 3) Fused QKV Split + 2D Vision Axial RoPE (`head_dim = 72`, `16` heads)
//    Input:  `qkv_f16 [N, 3 * 1152]` (`Q`: 0..1152, `K`: 1152..2304, `V`: 2304..3456)
//    Output: `Q/K/V [16 heads, N, 72]` `half` (head-major contiguous for FlashAttn!)
//    Grid:   (N, 16, 1) @ 64 threads (lanes 0..35 cover all 36 rotate-half pairs)
// ============================================================================
kernel void qwen4_vit_rope_2d_qkv(
    device uint8_t           * act_arena [[buffer(0)]],
    constant VitRope2DParams & p         [[buffer(1)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint  tid    [[thread_index_in_threadgroup]]
) {
    const uint32_t tok = tg_pos.x;
    const uint32_t h   = tg_pos.y;
    if (tok >= p.n_patches || h >= p.num_heads || tid >= 36u) return;

    const uint32_t half_d = 36u;
    const uint32_t d_head = 72u;
    const uint32_t n_embd = p.num_heads * d_head; // 1152

    device const uint32_t * pos_hw = (device const uint32_t *)(act_arena + p.pos_hw_byte_offset);
    const uint32_t coord = (tid < 18u) ? pos_hw[tok * 2u] : pos_hw[tok * 2u + 1u]; // H first (0..17), W second (18..35)
    const uint32_t fi    = (tid < 18u) ? tid : (tid - 18u);
    const float angle    = float(coord) * VIT_ROPE72_INV_FREQ[fi];
    float c;
    const float s = sincos(angle, c);

    device const half * qkv_tok = (device const half *)(act_arena + p.qkv_byte_offset) + uint64_t(tok) * (3u * n_embd);
    const uint64_t head_tok_off = (uint64_t(h) * p.n_patches + tok) * d_head;

    device half * q_dst = (device half *)(act_arena + p.q_out_byte_offset) + head_tok_off;
    device half * k_dst = (device half *)(act_arena + p.k_out_byte_offset) + head_tok_off;
    device half * v_dst = (device half *)(act_arena + p.v_out_byte_offset) + head_tok_off;

    const float q0 = float(qkv_tok[0u * n_embd + h * d_head + tid]);
    const float q1 = float(qkv_tok[0u * n_embd + h * d_head + tid + half_d]);
    q_dst[tid]          = half(q0 * c - q1 * s);
    q_dst[tid + half_d] = half(q1 * c + q0 * s);

    const float k0 = float(qkv_tok[1u * n_embd + h * d_head + tid]);
    const float k1 = float(qkv_tok[1u * n_embd + h * d_head + tid + half_d]);
    k_dst[tid]          = half(k0 * c - k1 * s);
    k_dst[tid + half_d] = half(k1 * c + k0 * s);

    v_dst[tid]          = qkv_tok[2u * n_embd + h * d_head + tid];
    v_dst[tid + half_d] = qkv_tok[2u * n_embd + h * d_head + tid + half_d];
}

// ============================================================================
// 4) Hardware `simdgroup_matrix` Bidirectional FlashAttention-2 (`head_dim = 72`)
//    Tile: BQ=32, BK=32, D=72 (`9 x 8`), 128 threads (4 SGs), 15.7 KiB SRAM (2 TGs/core!)
//    Writes directly transposed `[N, 16 * 72 = 1152]` `half` for `attn_out` GEMM!
// ============================================================================
kernel void qwen4_vit_flash_attn_bidir_hd72(
    device uint8_t         * act_arena [[buffer(0)]],
    constant VitAttnParams & p         [[buffer(1)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint  tid    [[thread_index_in_threadgroup]],
    uint  sg_id  [[simdgroup_index_in_threadgroup]],
    uint  lane   [[thread_index_in_simdgroup]]
) {
    const uint32_t q_base = tg_pos.x * 32u;
    const uint32_t h      = tg_pos.y;
    if (q_base >= p.n_patches || h >= p.num_heads) return;

    const uint64_t head_base = uint64_t(h) * p.n_patches * 72u;
    device const half * q_head = (device const half *)(act_arena + p.q_byte_offset) + head_base;
    device const half * k_head = (device const half *)(act_arena + p.k_byte_offset) + head_base;
    device const half * v_head = (device const half *)(act_arena + p.v_byte_offset) + head_base;
    device half       * o_out  = (device half *)(act_arena + p.out_byte_offset);

    // Total SRAM = 4608 + 4608 + 4096 + 2048 + 384 = 15,744 B <= 16,384 B (`2` TGs/core!)
    alignas(16) threadgroup half  tg_q[32][72];
    alignas(16) threadgroup half  tg_kv[32][72];
    alignas(16) threadgroup float tg_s[32][32];
    alignas(16) threadgroup half  tg_p[32][32];
    threadgroup float             tg_m[32];
    threadgroup float             tg_l[32];
    threadgroup float             tg_alpha[32];

    // Cooperative load Q[32, 72] (`576` half4s across 128 threads)
    for (uint32_t idx4 = tid; idx4 < 576u; idx4 += 128u) {
        const uint32_t r = idx4 / 18u;
        const uint32_t c = (idx4 % 18u) * 4u;
        const uint32_t gr = q_base + r;
        *(threadgroup half4 *)(&tg_q[r][c]) = (gr < p.n_patches)
            ? *(device const half4 *)(q_head + uint64_t(gr) * 72u + c)
            : half4(0.0h);
    }
    if (tid < 32u) {
        tg_m[tid] = -1e30f;
        tg_l[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_matrix<float, 8, 8> o[9];
    #pragma unroll
    for (uint32_t d = 0u; d < 9u; ++d) {
        o[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    const uint32_t q_sub = sg_id * 8u;

    for (uint32_t kb = 0u; kb < p.n_patches; kb += 32u) {
        // 1) Load K[32, 72]
        for (uint32_t idx4 = tid; idx4 < 576u; idx4 += 128u) {
            const uint32_t r = idx4 / 18u;
            const uint32_t c = (idx4 % 18u) * 4u;
            const uint32_t gk = kb + r;
            *(threadgroup half4 *)(&tg_kv[r][c]) = (gk < p.n_patches)
                ? *(device const half4 *)(k_head + uint64_t(gk) * 72u + c)
                : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2) S[8, 32] = Q[8, 72] @ K[32, 72]^T
        simdgroup_matrix<float, 8, 8> s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> s2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> s3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint32_t kk = 0u; kk < 72u; kk += 8u) {
            simdgroup_matrix<half, 8, 8> mq, mk0, mk1, mk2, mk3;
            simdgroup_load(mq,  &tg_q[q_sub][kk], 72u);
            simdgroup_load(mk0, &tg_kv[0u][kk],   72u, ulong2(0, 0), true);
            simdgroup_load(mk1, &tg_kv[8u][kk],   72u, ulong2(0, 0), true);
            simdgroup_load(mk2, &tg_kv[16u][kk],  72u, ulong2(0, 0), true);
            simdgroup_load(mk3, &tg_kv[24u][kk],  72u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s0, mq, mk0, s0);
            simdgroup_multiply_accumulate(s1, mq, mk1, s1);
            simdgroup_multiply_accumulate(s2, mq, mk2, s2);
            simdgroup_multiply_accumulate(s3, mq, mk3, s3);
        }
        simdgroup_store(s0, &tg_s[q_sub][0u],  32u);
        simdgroup_store(s1, &tg_s[q_sub][8u],  32u);
        simdgroup_store(s2, &tg_s[q_sub][16u], 32u);
        simdgroup_store(s3, &tg_s[q_sub][24u], 32u);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // 3) Exact FP32 Online Softmax for this SG's 8 Q rows
        const bool valid_k = (kb + lane) < p.n_patches;
        bool sg_needs_rescale = false;
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t r = q_sub + i;
            const float sv = valid_k ? (tg_s[r][lane] * p.scale_log2) : -1e30f;
            const float m_tile = simd_max(sv);
            const float m_old  = tg_m[r];
            float m_new = m_old;
            float alpha = 1.0f;
            if (m_tile > -1e20f) {
                if (m_old < -1e20f) {
                    m_new = m_tile;
                } else if (m_tile > m_old) {
                    m_new = m_tile;
                    alpha = exp2(m_old - m_new);
                    sg_needs_rescale = true;
                }
            }
            const float prob = valid_k ? exp2(sv - m_new) : 0.0f;
            const float l_tile = simd_sum(prob);
            tg_p[r][lane] = half(prob);
            if (lane == 0u) {
                tg_m[r]     = m_new;
                tg_l[r]     = tg_l[r] * alpha + l_tile;
                tg_alpha[r] = alpha;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4) Zero-extra-SRAM 2-phase O rescale (reuses `tg_kv` as `float[16][72]` = 4,608 B!)
        threadgroup float * tg_o = (threadgroup float *)(&tg_kv[0][0]);
        if (sg_id < 2u && sg_needs_rescale) {
            const uint32_t local_row_base = sg_id * 8u;
            #pragma unroll
            for (uint32_t d = 0u; d < 9u; ++d) {
                simdgroup_store(o[d], tg_o + local_row_base * 72u + d * 8u, 72u);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const float a = tg_alpha[q_sub + i];
                if (a != 1.0f) {
                    threadgroup float * row_p = tg_o + (local_row_base + i) * 72u;
                    for (uint32_t d = lane; d < 72u; d += 32u) {
                        row_p[d] *= a;
                    }
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint32_t d = 0u; d < 9u; ++d) {
                simdgroup_load(o[d], tg_o + local_row_base * 72u + d * 8u, 72u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_id >= 2u && sg_needs_rescale) {
            const uint32_t local_row_base = (sg_id - 2u) * 8u;
            #pragma unroll
            for (uint32_t d = 0u; d < 9u; ++d) {
                simdgroup_store(o[d], tg_o + local_row_base * 72u + d * 8u, 72u);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const float a = tg_alpha[q_sub + i];
                if (a != 1.0f) {
                    threadgroup float * row_p = tg_o + (local_row_base + i) * 72u;
                    for (uint32_t d = lane; d < 72u; d += 32u) {
                        row_p[d] *= a;
                    }
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint32_t d = 0u; d < 9u; ++d) {
                simdgroup_load(o[d], tg_o + local_row_base * 72u + d * 8u, 72u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5) Load V[32, 72]
        for (uint32_t idx4 = tid; idx4 < 576u; idx4 += 128u) {
            const uint32_t r = idx4 / 18u;
            const uint32_t c = (idx4 % 18u) * 4u;
            const uint32_t gk = kb + r;
            *(threadgroup half4 *)(&tg_kv[r][c]) = (gk < p.n_patches)
                ? *(device const half4 *)(v_head + uint64_t(gk) * 72u + c)
                : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 6) O[8, 72] += P[8, 32] @ V[32, 72]
        simdgroup_matrix<half, 8, 8> mp0, mp1, mp2, mp3;
        simdgroup_load(mp0, &tg_p[q_sub][0u],  32u);
        simdgroup_load(mp1, &tg_p[q_sub][8u],  32u);
        simdgroup_load(mp2, &tg_p[q_sub][16u], 32u);
        simdgroup_load(mp3, &tg_p[q_sub][24u], 32u);
        #pragma unroll
        for (uint32_t d = 0u; d < 9u; ++d) {
            simdgroup_matrix<half, 8, 8> mv0, mv1, mv2, mv3;
            simdgroup_load(mv0, &tg_kv[0u][d * 8u],  72u);
            simdgroup_load(mv1, &tg_kv[8u][d * 8u],  72u);
            simdgroup_load(mv2, &tg_kv[16u][d * 8u], 72u);
            simdgroup_load(mv3, &tg_kv[24u][d * 8u], 72u);
            simdgroup_multiply_accumulate(o[d], mp0, mv0, o[d]);
            simdgroup_multiply_accumulate(o[d], mp1, mv1, o[d]);
            simdgroup_multiply_accumulate(o[d], mp2, mv2, o[d]);
            simdgroup_multiply_accumulate(o[d], mp3, mv3, o[d]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 7) 2-phase epilogue: divide by `tg_l[r]` and write directly transposed `[N, 1152]` `half`!
    threadgroup float * tg_o = (threadgroup float *)(&tg_kv[0][0]);
    if (sg_id < 2u) {
        const uint32_t local_row_base = sg_id * 8u;
        #pragma unroll
        for (uint32_t d = 0u; d < 9u; ++d) {
            simdgroup_store(o[d], tg_o + local_row_base * 72u + d * 8u, 72u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t tok = q_base + q_sub + i;
            if (tok < p.n_patches) {
                const float inv_l = (tg_l[q_sub + i] > 1e-24f) ? (1.0f / tg_l[q_sub + i]) : 0.0f;
                threadgroup float * row_p = tg_o + (local_row_base + i) * 72u;
                device half * dst_p = o_out + uint64_t(tok) * (p.num_heads * 72u) + h * 72u;
                for (uint32_t d = lane; d < 72u; d += 32u) {
                    dst_p[d] = half(clamp(row_p[d] * inv_l, -65500.0f, 65500.0f));
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id >= 2u) {
        const uint32_t local_row_base = (sg_id - 2u) * 8u;
        #pragma unroll
        for (uint32_t d = 0u; d < 9u; ++d) {
            simdgroup_store(o[d], tg_o + local_row_base * 72u + d * 8u, 72u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t tok = q_base + q_sub + i;
            if (tok < p.n_patches) {
                const float inv_l = (tg_l[q_sub + i] > 1e-24f) ? (1.0f / tg_l[q_sub + i]) : 0.0f;
                threadgroup float * row_p = tg_o + (local_row_base + i) * 72u;
                device half * dst_p = o_out + uint64_t(tok) * (p.num_heads * 72u) + h * 72u;
                for (uint32_t d = lane; d < 72u; d += 32u) {
                    dst_p[d] = half(clamp(row_p[d] * inv_l, -65500.0f, 65500.0f));
                }
            }
        }
    }
}
