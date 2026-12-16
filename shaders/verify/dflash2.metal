#include "common_dequant.h"

constant float DFLASH2_ROPE_INV_FREQ[64] = {
    1.000000000e+00f, 7.773650302e-01f, 6.042963902e-01f, 4.697588817e-01f,
    3.651741273e-01f, 2.838735965e-01f, 2.206734069e-01f, 1.715437896e-01f,
    1.333521432e-01f, 1.036632928e-01f, 8.058421878e-02f, 6.264335367e-02f,
    4.869675252e-02f, 3.785515249e-02f, 2.942727176e-02f, 2.287573200e-02f,
    1.778279410e-02f, 1.382372227e-02f, 1.074607828e-02f, 8.353625470e-03f,
    6.493816316e-03f, 5.048065717e-03f, 3.924189758e-03f, 3.050527890e-03f,
    2.371373706e-03f, 1.843422992e-03f, 1.433012570e-03f, 1.113973860e-03f,
    8.659643234e-04f, 6.731703824e-04f, 5.232991147e-04f, 4.067944321e-04f,
    3.162277660e-04f, 2.458244069e-04f, 1.910952975e-04f, 1.485508017e-04f,
    1.154781985e-04f, 8.976871324e-05f, 6.978305849e-05f, 5.424690937e-05f,
    4.216965034e-05f, 3.278121151e-05f, 2.548296748e-05f, 1.980956779e-05f,
    1.539926526e-05f, 1.197085030e-05f, 9.305720409e-06f, 7.233941627e-06f,
    5.623413252e-06f, 4.371444813e-06f, 3.398208329e-06f, 2.641648320e-06f,
    2.053525026e-06f, 1.596338544e-06f, 1.240937761e-06f, 9.646616199e-07f,
    7.498942093e-07f, 5.829415347e-07f, 4.531583638e-07f, 3.522694651e-07f,
    2.738419634e-07f, 2.128751662e-07f, 1.654817100e-07f, 1.286396945e-07f,
};


// Grid: (512 / 128 = 4, n_tok_copy, 1), TG: (128, 1, 1)
// Extracts exact `0.25 * (s0 + s1 + s2 + s3)` from `res_hc` [n_batch, 4, 2048] at entry of target trunk layers!
kernel void qwen4_hc_stream_mean(
    device const uint8_t        * act_arena [[buffer(0)]],
    device uint8_t              * dst_arena [[buffer(1)]],
    constant HcStreamMeanParams & p         [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint32_t i4 = gid.x; // 0..511 (`float4` across 2048)
    const uint32_t ti = gid.y; // 0..n_tok_copy-1
    if (i4 >= 512u || ti >= p.n_tok_copy) return;

    const uint32_t src_tok = p.src_tok_start + ti;
    const uint32_t dst_tok = p.dst_tok_start + ti;
    device const float4 * res4 = (device const float4 *)(act_arena + p.res_hc_byte_offset) + src_tok * 2048u;
    const float4 mean4 = 0.25f * (
        res4[0u * 512u + i4] +
        res4[1u * 512u + i4] +
        res4[2u * 512u + i4] +
        res4[3u * 512u + i4]
    );
    device float4 * dst4 = (device float4 *)(dst_arena + p.dst_byte_offset)
        + (dst_tok * p.n_feat_layers + p.feat_idx) * 512u;
    dst4[i4] = mean4;
}


// Grid: (1, n_batch, 1), TG: (128, 1, 1)
kernel void qwen4_dflash2_rmsnorm(
    device const uint8_t          * weight_arena [[buffer(0)]],
    device uint8_t                * act_arena    [[buffer(1)]],
    constant DFlash2RmsNormParams & p            [[buffer(2)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint  tid    [[thread_index_in_threadgroup]],
    uint  sg_id  [[simdgroup_index_in_threadgroup]],
    uint  lane   [[thread_index_in_simdgroup]]
) {
    const uint32_t tok = tg_pos.y;
    if (tok >= p.n_batch) return;
    const uint32_t dim4 = p.dim >> 2;
    device const float4 * x4 = (device const float4 *)(act_arena + p.src_byte_offset) + tok * dim4;
    device const float4 * w4 = (device const float4 *)(weight_arena + p.w_byte_offset);
    device float4       * y4 = (device float4       *)(act_arena + p.dst_byte_offset) + tok * dim4;

    float local_ss = 0.0f;
    for (uint32_t i = tid; i < dim4; i += 128u) {
        const float4 v = x4[i];
        local_ss += dot(v, v);
    }
    const float sg_ss = simd_sum(local_ss);
    threadgroup float tg_ss[4];
    if (lane == 0u) tg_ss[sg_id] = sg_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot_ss = tg_ss[0] + tg_ss[1] + tg_ss[2] + tg_ss[3];
    const float inv_rms = rsqrt(tot_ss / float(p.dim) + 1e-6f);
    for (uint32_t i = tid; i < dim4; i += 128u) {
        y4[i] = (x4[i] * inv_rms) * w4[i];
    }
}


// Grid: (2048 / 128 = 16, n_batch, 1), TG: (128, 1, 1)
// Exact `build_dflash2_conv` (`kernel=2, group=16, n_groups=128`):
//   dynamic layout: [n_batch, side=2, tap=2, n_groups=128]
//   base layout:    [side=2, tap=2, hidden=2048]
kernel void qwen4_dflash2_conv_2tap(
    device const uint8_t          * weight_arena [[buffer(0)]],
    device uint8_t                * act_arena    [[buffer(1)]],
    constant DFlash2Conv2TapParams & p           [[buffer(2)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint  tid    [[thread_index_in_threadgroup]]
) {
    const uint32_t d   = tg_pos.x * 128u + tid;
    const uint32_t tok = tg_pos.y;
    if (d >= 2048u || tok >= p.n_batch) return;

    const uint32_t g = d >> 4; // group_size = 16
    device const float * base = (device const float *)(weight_arena + p.base_byte_offset) + p.side * 4096u;
    device const float * dyn  = (device const float *)(act_arena + p.dyn_byte_offset) + tok * 512u + p.side * 256u;
    device const float * src  = (device const float *)(act_arena + p.src_byte_offset);
    device float       * dst  = (device float       *)(act_arena + p.dst_byte_offset);

    const float w0 = dyn[g] + base[d];
    float acc = w0 * src[tok * 2048u + d];
    if (tok > 0u) {
        const float w1 = dyn[128u + g] + base[2048u + d];
        acc = fma(w1, src[(tok - 1u) * 2048u + d], acc);
    }
    dst[tok * 2048u + d] = acc;
}


// Grid: (2 KV heads, n_batch, 1), TG: (64, 1, 1)
// K_ring: [5][2048][2][128] half @ 0; V_ring: [5][2048][2][128] half @ 5*2048*256
kernel void qwen4_dflash2_inject_kv(
    device const uint8_t          * weight_arena [[buffer(0)]],
    device const uint8_t          * act_arena    [[buffer(1)]],
    device half                   * kv_ring      [[buffer(2)]],
    constant DFlash2InjectKvParams & p           [[buffer(3)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint  tid    [[thread_index_in_threadgroup]],
    uint  sg_id  [[simdgroup_index_in_threadgroup]],
    uint  lane   [[thread_index_in_simdgroup]]
) {
    const uint32_t kvh = tg_pos.x; // 0..1
    const uint32_t tok = tg_pos.y;
    if (kvh >= 2u || tok >= p.n_batch || tid >= 64u) return;

    device const float * k_src = (device const float *)(act_arena + p.k_raw_byte_offset) + tok * 256u + kvh * 128u;
    device const float * v_src = (device const float *)(act_arena + p.v_raw_byte_offset) + tok * 256u + kvh * 128u;
    device const float * w_kn  = (device const float *)(weight_arena + p.k_norm_byte_offset);

    const float k0 = k_src[tid];
    const float k1 = k_src[tid + 64u];
    const float sg_ss = simd_sum(k0 * k0 + k1 * k1);
    threadgroup float tg_ss[2];
    if (lane == 0u) tg_ss[sg_id] = sg_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = rsqrt((tg_ss[0] + tg_ss[1]) * (1.0f / 128.0f) + 1e-6f);

    const float kn0 = (k0 * inv_rms) * w_kn[tid];
    const float kn1 = (k1 * inv_rms) * w_kn[tid + 64u];

    const uint32_t pos = p.start_pos + tok;
    const float angle = float(pos) * DFLASH2_ROPE_INV_FREQ[tid];
    float c;
    const float s = sincos(angle, c);
    const float kr0 = kn0 * c - kn1 * s;
    const float kr1 = kn0 * s + kn1 * c;

    const uint32_t slot = pos & 2047u;
    const uint32_t base_half = ((p.layer_idx * 2048u + slot) * 2u + kvh) * 128u;
    const uint32_t v_base_half = 5u * 2048u * 256u + base_half;

    kv_ring[base_half + tid]         = half(clamp(kr0, -65500.0f, 65500.0f));
    kv_ring[base_half + tid + 64u]   = half(clamp(kr1, -65500.0f, 65500.0f));
    kv_ring[v_base_half + tid]       = half(clamp(v_src[tid], -65500.0f, 65500.0f));
    kv_ring[v_base_half + tid + 64u] = half(clamp(v_src[tid + 64u], -65500.0f, 65500.0f));
}


// Grid: (18 = 16Q + 2K heads, n_batch, 1), TG: (64, 1, 1)
kernel void qwen4_dflash2_draft_qk_norm_rope(
    device const uint8_t         * weight_arena [[buffer(0)]],
    device uint8_t               * act_arena    [[buffer(1)]],
    constant DFlash2DraftQkParams & p           [[buffer(2)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint  tid    [[thread_index_in_threadgroup]],
    uint  sg_id  [[simdgroup_index_in_threadgroup]],
    uint  lane   [[thread_index_in_simdgroup]]
) {
    const uint32_t task = tg_pos.x;
    const uint32_t tok  = tg_pos.y;
    if (task >= 18u || tok >= p.n_batch || tid >= 64u) return;

    const bool is_q = (task < 16u);
    device float * vec = is_q
        ? ((device float *)(act_arena + p.q_byte_offset) + (tok * 16u + task) * 128u)
        : ((device float *)(act_arena + p.k_byte_offset) + (tok * 2u + (task - 16u)) * 128u);
    device const float * w_n = (device const float *)(weight_arena + (is_q ? p.q_norm_byte_offset : p.k_norm_byte_offset));

    const float x0 = vec[tid];
    const float x1 = vec[tid + 64u];
    const float sg_ss = simd_sum(x0 * x0 + x1 * x1);
    threadgroup float tg_ss[2];
    if (lane == 0u) tg_ss[sg_id] = sg_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = rsqrt((tg_ss[0] + tg_ss[1]) * (1.0f / 128.0f) + 1e-6f);

    const float n0 = (x0 * inv_rms) * w_n[tid];
    const float n1 = (x1 * inv_rms) * w_n[tid + 64u];

    const uint32_t pos = p.start_pos + tok;
    const float angle = float(pos) * DFLASH2_ROPE_INV_FREQ[tid];
    float c;
    const float s = sincos(angle, c);
    vec[tid]       = n0 * c - n1 * s;
    vec[tid + 64u] = n0 * s + n1 * c;
}


// Grid: (16 Q heads, n_batch, 1), TG: (128 = 4 simdgroups, 1, 1)
// Exact Causal SWA-2048 GQA (`16Q:2KV`, `head_dim=128`, `scale=1/sqrt(128)`) over FP16 Ring KV + FP32 Draft Block!
kernel void qwen4_dflash2_swa_gqa(
    device uint8_t               * act_arena [[buffer(0)]],
    device const half            * kv_ring   [[buffer(1)]],
    constant DFlash2SwaGqaParams & p         [[buffer(2)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint  sg_id  [[simdgroup_index_in_threadgroup]],
    uint  lane   [[thread_index_in_simdgroup]]
) {
    const uint32_t qh  = tg_pos.x; // 0..15
    const uint32_t tok = tg_pos.y; // 0..n_batch-1
    if (qh >= 16u || tok >= p.n_batch) return;

    const uint32_t kvh = qh >> 3; // 0..1 (8 Q heads per KV head)
    const uint32_t d4  = lane;    // 0..31 (`float4` covers 128 dims!)

    device const float4 * q_ptr = (device const float4 *)(act_arena + p.q_byte_offset) + (tok * 16u + qh) * 32u;
    const float4 q4 = q_ptr[d4] * 0.08838834764831845f; // 1.0 / sqrt(128.0)

    const uint32_t q_pos    = p.pos0 + tok;
    const uint32_t ring_min = (p.ctx_len > 2048u) ? (p.ctx_len - 2048u) : 0u;
    const uint32_t swa_min  = (q_pos + 1u > 2048u) ? (q_pos + 1u - 2048u) : 0u;
    const uint32_t p_start  = max(ring_min, swa_min);
    const uint32_t p_end    = min(p.ctx_len, p.pos0);
    const uint32_t n_ctx    = (p_end > p_start) ? (p_end - p_start) : 0u;
    const uint32_t n_blk    = (p.causal != 0u) ? (tok + 1u) : p.n_batch;
    const uint32_t n_tot    = n_ctx + n_blk;

    device const half4 * k_ring4 = (device const half4 *)(kv_ring + (p.layer_idx * 2048u * 256u));
    device const half4 * v_ring4 = (device const half4 *)(kv_ring + ((5u + p.layer_idx) * 2048u * 256u));
    device const float4 * k_blk4 = (device const float4 *)(act_arena + p.k_blk_byte_offset);
    device const float4 * v_blk4 = (device const float4 *)(act_arena + p.v_blk_byte_offset);

    float  m_sg = -3.40282347e+38f;
    float  l_sg = 0.0f;
    float4 acc4 = float4(0.0f);

    for (uint32_t idx = sg_id; idx < n_tot; idx += 4u) {
        float4 k4, v4;
        if (idx < n_ctx) {
            const uint32_t slot = (p_start + idx) & 2047u;
            const uint32_t off4 = (slot * 2u + kvh) * 32u + d4;
            k4 = float4(k_ring4[off4]);
            v4 = float4(v_ring4[off4]);
        } else {
            const uint32_t j    = idx - n_ctx;
            const uint32_t off4 = (j * 2u + kvh) * 32u + d4;
            k4 = k_blk4[off4];
            v4 = v_blk4[off4];
        }
        const float score = simd_sum(dot(q4, k4));
        const float m_new = max(m_sg, score);
        const float alpha = (l_sg > 0.0f) ? exp(m_sg - m_new) : 0.0f;
        const float beta  = exp(score - m_new);
        acc4 = acc4 * alpha + v4 * beta;
        l_sg = l_sg * alpha + beta;
        m_sg = m_new;
    }

    threadgroup float  tg_m[4];
    threadgroup float  tg_l[4];
    threadgroup float4 tg_acc[4][32];
    if (lane == 0u) {
        tg_m[sg_id] = m_sg;
        tg_l[sg_id] = l_sg;
    }
    tg_acc[sg_id][lane] = acc4;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float m_all = max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));
        float l_all = 0.0f;
        float4 o4   = float4(0.0f);
        #pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            if (tg_l[s] > 0.0f) {
                const float w = exp(tg_m[s] - m_all);
                l_all += tg_l[s] * w;
                o4    += tg_acc[s][lane] * w;
            }
        }
        device float4 * out4 = (device float4 *)(act_arena + p.out_byte_offset) + (tok * 16u + qh) * 32u;
        out4[d4] = (l_all > 0.0f) ? (o4 / l_all) : float4(0.0f);
    }
}


// Grid: ((((stride_floats/4) + 127) / 128), n_batch, 1), TG: (128, 1, 1)
kernel void qwen4_dflash2_silu_mul(
    device uint8_t             * act_arena [[buffer(0)]],
    constant DFlash2ElemParams & p         [[buffer(1)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint  tid    [[thread_index_in_threadgroup]]
) {
    const uint32_t i4  = tg_pos.x * 128u + tid;
    const uint32_t tok = tg_pos.y;
    const uint32_t s4  = p.stride_floats >> 2;
    if (i4 >= s4 || tok >= p.n_batch) return;

    device const float4 * g4 = (device const float4 *)(act_arena + p.a_byte_offset) + tok * s4;
    device const float4 * u4 = (device const float4 *)(act_arena + p.b_byte_offset) + tok * s4;
    device float4       * y4 = (device float4       *)(act_arena + p.dst_byte_offset) + tok * s4;
    const float4 gv = g4[i4];
    y4[i4] = (gv / (float4(1.0f) + exp(-gv))) * u4[i4];
}

// Grid: ((((stride_floats/4) + 127) / 128), n_batch, 1), TG: (128, 1, 1)
kernel void qwen4_dflash2_add_residual(
    device uint8_t             * act_arena [[buffer(0)]],
    constant DFlash2ElemParams & p         [[buffer(1)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint  tid    [[thread_index_in_threadgroup]]
) {
    const uint32_t i4  = tg_pos.x * 128u + tid;
    const uint32_t tok = tg_pos.y;
    const uint32_t s4  = p.stride_floats >> 2;
    if (i4 >= s4 || tok >= p.n_batch) return;

    device const float4 * a4 = (device const float4 *)(act_arena + p.a_byte_offset) + tok * s4;
    device const float4 * b4 = (device const float4 *)(act_arena + p.b_byte_offset) + tok * s4;
    device float4       * y4 = (device float4       *)(act_arena + p.dst_byte_offset) + tok * s4;
    y4[i4] = a4[i4] + b4[i4];
}


// Grid: (1, n_rows, 1), TG: (64, 1, 1)
// 1-Pass Exact Top-16 per row with 8 KiB SRAM (`64 x 16 = 1024` candidates -> 16 exact global argmax rounds)!
kernel void qwen4_dflash2_topk16(
    device const uint8_t          * core_arena [[buffer(0)]],
    device uint8_t                * act_arena  [[buffer(1)]],
    constant DFlash2TopK16Params  & p          [[buffer(2)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint  tid    [[thread_index_in_threadgroup]],
    uint  sg_id  [[simdgroup_index_in_threadgroup]],
    uint  lane   [[thread_index_in_simdgroup]]
) {
    const uint32_t row = tg_pos.y;
    if (row >= p.n_rows || tid >= 64u) return;

    device const float * logits = (device const float *)(act_arena + p.logits_byte_offset) + row * p.n_vocab;
    float    tv[16];
    uint32_t ti[16];
    #pragma unroll
    for (uint32_t k = 0u; k < 16u; ++k) {
        tv[k] = -3.40282347e+38f;
        ti[k] = 0u;
    }
    float    min_v = -3.40282347e+38f;
    uint32_t min_k = 0u;

    for (uint32_t idx = tid; idx < p.n_vocab; idx += 64u) {
        const float v = logits[idx];
        if (v > min_v) {
            tv[min_k] = v;
            ti[min_k] = idx;
            float nm = tv[0];
            uint32_t nk = 0u;
            #pragma unroll
            for (uint32_t k = 1u; k < 16u; ++k) {
                if (tv[k] < nm) {
                    nm = tv[k];
                    nk = k;
                }
            }
            min_v = nm;
            min_k = nk;
        }
    }

    threadgroup float    tg_v[1024];
    threadgroup uint32_t tg_i[1024];
    const uint32_t base = tid * 16u;
    #pragma unroll
    for (uint32_t k = 0u; k < 16u; ++k) {
        tg_v[base + k] = tv[k];
        tg_i[base + k] = ti[k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uint32_t * sl_map = (device const uint32_t *)(core_arena + p.shortlist_ids_core_offset);
    device uint32_t * out_ids  = (device uint32_t *)(act_arena + p.out_ids_byte_offset) + row * 16u;
    device float    * out_vals = (device float    *)(act_arena + p.out_vals_byte_offset) + row * 16u;

    threadgroup float    sg_best_v[2];
    threadgroup uint32_t sg_best_slot[2];

    for (uint32_t r = 0u; r < 16u; ++r) {
        float    lv = -3.40282347e+38f;
        uint32_t ls = 0u;
        for (uint32_t j = tid; j < 1024u; j += 64u) {
            const float cv = tg_v[j];
            if (cv > lv) {
                lv = cv;
                ls = j;
            }
        }
        for (uint32_t off = 16u; off > 0u; off >>= 1u) {
            const float    ov = simd_shuffle_down(lv, off);
            const uint32_t os = simd_shuffle_down(ls, off);
            if (ov > lv) {
                lv = ov;
                ls = os;
            }
        }
        if (lane == 0u) {
            sg_best_v[sg_id]    = lv;
            sg_best_slot[sg_id] = ls;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            const uint32_t win_sg = (sg_best_v[1] > sg_best_v[0]) ? 1u : 0u;
            const uint32_t win_slot = sg_best_slot[win_sg];
            const uint32_t raw_id = tg_i[win_slot];
            out_ids[r]  = (p.use_shortlist != 0u) ? sl_map[raw_id] : raw_id;
            out_vals[r] = sg_best_v[win_sg];
            tg_v[win_slot] = -3.40282347e+38f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
