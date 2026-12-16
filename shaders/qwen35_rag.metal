#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Qwen3.5-4B (`qwen35`) Layer-Stream NeuralRAG Sidecar Kernels (Metal 3.1)
// Reuses `qwen4_verify.metallib` for QGEMM (`Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`F32`)
// and `Gated DeltaNet` (`16K/32V/128D`, `conv=8192`, `k=4`), adding only the
// compact Qwen3.5-specific RMSNorm, SwiGLU, Split-Pack, and 16Q:4KV Gated GQA!
// ============================================================================

struct Qwen35RmsNormParams {
    uint32_t x_byte_offset;
    uint32_t add_byte_offset;     // if has_add != 0: `x += add` in-place before norm
    uint32_t out_byte_offset;
    uint32_t w_byte_offset;
    uint32_t dim;
    uint32_t n_batch;
    uint32_t has_add;
    float    eps;
};

struct Qwen35ElemwiseParams {
    uint32_t a_byte_offset;
    uint32_t b_byte_offset;
    uint32_t out_byte_offset;
    uint32_t count;
};

struct Qwen35PackPairParams {
    uint32_t a_byte_offset;
    uint32_t b_byte_offset;
    uint32_t out_byte_offset;
    uint32_t dim_a;
    uint32_t dim_b;
    uint32_t n_batch;
};

struct Qwen35GqaPrepParams {
    uint32_t q_raw_byte_offset;     // [n_batch, n_q_heads, 2 * head_dim] interleaved (Q, Gate)
    uint32_t k_raw_byte_offset;     // [n_batch, n_kv_heads, head_dim]
    uint32_t q_out_byte_offset;     // [n_batch, n_q_heads, head_dim]
    uint32_t gate_out_byte_offset;  // [n_batch, n_q_heads, head_dim]
    uint32_t k_out_byte_offset;     // [n_batch, n_kv_heads, head_dim]
    uint32_t q_norm_w_byte_offset;  // F32 [head_dim]
    uint32_t k_norm_w_byte_offset;  // F32 [head_dim]
    uint32_t n_batch;
    uint32_t n_q_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t rope_dims;
    float    rope_theta;
    float    rms_eps;
};

struct Qwen35GqaAttnParams {
    uint32_t q_byte_offset;         // [n_batch, n_q_heads, head_dim]
    uint32_t gate_byte_offset;      // [n_batch, n_q_heads, head_dim]
    uint32_t k_byte_offset;         // [n_batch, n_kv_heads, head_dim]
    uint32_t v_byte_offset;         // [n_batch, n_kv_heads, head_dim]
    uint32_t out_byte_offset;       // [n_batch, n_q_heads, head_dim]
    uint32_t n_batch;
    uint32_t n_q_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    float    scale;
};

// 1) Fused Optional Residual-Add + RMSNorm: 1 threadgroup (256 threads) per token row.
kernel void qwen35_rmsnorm(
    device const uint8_t         * w_arena   [[buffer(0)]],
    device uint8_t               * act_arena [[buffer(1)]],
    constant Qwen35RmsNormParams & p         [[buffer(2)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint  tid    [[thread_index_in_threadgroup]],
    uint  sg     [[simdgroup_index_in_threadgroup]],
    uint  lane   [[thread_index_in_simdgroup]]
) {
    const uint32_t t = tg_pos.x;
    if (t >= p.n_batch) return;

    device float * x_row         = (device float *)(act_arena + p.x_byte_offset) + t * p.dim;
    device const float * add_row = (device const float *)(act_arena + p.add_byte_offset) + t * p.dim;
    device float * out_row       = (device float *)(act_arena + p.out_byte_offset) + t * p.dim;
    device const float * w_row   = (device const float *)(w_arena + p.w_byte_offset);

    float local_ss = 0.0f;
    for (uint32_t d = tid; d < p.dim; d += 256u) {
        float v = x_row[d];
        if (p.has_add != 0u) {
            v += add_row[d];
            x_row[d] = v;
        }
        local_ss += v * v;
    }

    const float sg_ss = simd_sum(local_ss);
    threadgroup float tg_ss[8];
    if (lane == 0u) {
        tg_ss[sg] = sg_ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_ss = 0.0f;
    if (sg == 0u) {
        const float val = (lane < 8u) ? tg_ss[lane] : 0.0f;
        total_ss = simd_sum(val);
        if (lane == 0u) {
            tg_ss[0] = rsqrt(total_ss / float(p.dim) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = tg_ss[0];

    for (uint32_t d = tid; d < p.dim; d += 256u) {
        out_row[d] = x_row[d] * inv_rms * w_row[d];
    }
}

// 2) Dense SwiGLU elementwise: `out[i] = silu(a[i]) * b[i]`
kernel void qwen35_swiglu_mul(
    device uint8_t               * act_arena [[buffer(0)]],
    constant Qwen35ElemwiseParams & p        [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) return;
    const float g = ((device const float *)(act_arena + p.a_byte_offset))[gid];
    const float u = ((device const float *)(act_arena + p.b_byte_offset))[gid];
    const float silu_g = g / (1.0f + exp(-g));
    ((device float *)(act_arena + p.out_byte_offset))[gid] = silu_g * u;
}

// 3) Elementwise Residual Add: `out[i] = a[i] + b[i]`
kernel void qwen35_residual_add(
    device uint8_t               * act_arena [[buffer(0)]],
    constant Qwen35ElemwiseParams & p        [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) return;
    const float va = ((device const float *)(act_arena + p.a_byte_offset))[gid];
    const float vb = ((device const float *)(act_arena + p.b_byte_offset))[gid];
    ((device float *)(act_arena + p.out_byte_offset))[gid] = va + vb;
}

// 3b) Elementwise Multiply: `out[i] = a[i] * b[i]` (converts Qwen4 GDN `sigmoid(z)` -> Qwen3.5 `silu(z) = z * sigmoid(z)`)
kernel void qwen35_mul_elemwise(
    device uint8_t               * act_arena [[buffer(0)]],
    constant Qwen35ElemwiseParams & p        [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) return;
    const float va = ((device const float *)(act_arena + p.a_byte_offset))[gid];
    const float vb = ((device const float *)(act_arena + p.b_byte_offset))[gid];
    ((device float *)(act_arena + p.out_byte_offset))[gid] = va * vb;
}

// 4) Pack split projections `[n_batch, dim_a]` + `[n_batch, dim_b]` -> `[n_batch, dim_a + dim_b]`
kernel void qwen35_pack_pair(
    device uint8_t               * act_arena [[buffer(0)]],
    constant Qwen35PackPairParams & p        [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint32_t d = gid.x;
    const uint32_t t = gid.y;
    const uint32_t total = p.dim_a + p.dim_b;
    if (d >= total || t >= p.n_batch) return;
    device float * dst = (device float *)(act_arena + p.out_byte_offset) + t * total;
    if (d < p.dim_a) {
        dst[d] = ((device const float *)(act_arena + p.a_byte_offset))[t * p.dim_a + d];
    } else {
        dst[d] = ((device const float *)(act_arena + p.b_byte_offset))[t * p.dim_b + (d - p.dim_a)];
    }
}

// 5) Qwen3.5 Gated GQA Q/K Prep: Split interleaved `[Q, Gate]` + Per-Head RMSNorm + Partial RoPE!
// Grid: (n_q_heads + n_kv_heads, n_batch, 1), Threads: (head_dim, 1, 1) (<= 256 threads).
kernel void qwen35_gqa_rope_prep(
    device const uint8_t         * w_arena   [[buffer(0)]],
    device uint8_t               * act_arena [[buffer(1)]],
    constant Qwen35GqaPrepParams & p         [[buffer(2)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint  tid    [[thread_index_in_threadgroup]],
    uint  sg     [[simdgroup_index_in_threadgroup]],
    uint  lane   [[thread_index_in_simdgroup]]
) {
    const uint32_t h_all = tg_pos.x;
    const uint32_t t     = tg_pos.y;
    const uint32_t hd    = p.head_dim;
    if (t >= p.n_batch || h_all >= (p.n_q_heads + p.n_kv_heads) || tid >= hd) return;

    const bool is_q = (h_all < p.n_q_heads);
    const uint32_t h = is_q ? h_all : (h_all - p.n_q_heads);

    float v_in = 0.0f;
    if (is_q) {
        device const float * q_raw = (device const float *)(act_arena + p.q_raw_byte_offset)
            + (t * p.n_q_heads + h) * (2u * hd);
        device float * g_out = (device float *)(act_arena + p.gate_out_byte_offset)
            + (t * p.n_q_heads + h) * hd;
        v_in = q_raw[tid];
        g_out[tid] = q_raw[hd + tid];
    } else {
        device const float * k_raw = (device const float *)(act_arena + p.k_raw_byte_offset)
            + (t * p.n_kv_heads + h) * hd;
        v_in = k_raw[tid];
    }

    const float sg_ss = simd_sum(v_in * v_in);
    threadgroup float tg_ss[8];
    threadgroup float tg_vec[256];
    const uint32_t n_sg = (hd + 31u) >> 5;
    if (lane == 0u) {
        tg_ss[sg] = sg_ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float val = (lane < n_sg) ? tg_ss[lane] : 0.0f;
        const float tot = simd_sum(val);
        if (lane == 0u) {
            tg_ss[0] = rsqrt(tot / float(hd) + p.rms_eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float * nw = (device const float *)(w_arena + (is_q ? p.q_norm_w_byte_offset : p.k_norm_w_byte_offset));
    tg_vec[tid] = v_in * tg_ss[0] * nw[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // NeoX-style half-split RoPE on `[0 .. rope_dims)` matching `qwen35` / `llama.cpp`:
    // `(x[i], x[i + half_r])` rotated by `theta_i = pos * rope_theta^(-2*i / rope_dims)`!
    const uint32_t half_r = p.rope_dims >> 1;
    float v_out = tg_vec[tid];
    if (tid < p.rope_dims) {
        const uint32_t pair_i = (tid < half_r) ? tid : (tid - half_r);
        const float freq = pow(p.rope_theta, -2.0f * float(pair_i) / float(p.rope_dims));
        const float angle = float(t) * freq;
        const float c = cos(angle);
        const float s = sin(angle);
        const float x0 = tg_vec[pair_i];
        const float x1 = tg_vec[pair_i + half_r];
        v_out = (tid < half_r) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
    }

    if (is_q) {
        device float * q_out = (device float *)(act_arena + p.q_out_byte_offset)
            + (t * p.n_q_heads + h) * hd;
        q_out[tid] = v_out;
    } else {
        device float * k_out = (device float *)(act_arena + p.k_out_byte_offset)
            + (t * p.n_kv_heads + h) * hd;
        k_out[tid] = v_out;
    }
}

// 6) Causal Gated GQA (`16Q:4KV`, `head_dim <= 256`): online softmax + `out *= sigmoid(gate)`!
// Grid: (n_q_heads, n_batch, 1), Threads: (head_dim, 1, 1) (256 threads).
kernel void qwen35_gqa_causal_gated_attn(
    device uint8_t               * act_arena [[buffer(0)]],
    constant Qwen35GqaAttnParams & p         [[buffer(1)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint  tid    [[thread_index_in_threadgroup]],
    uint  sg     [[simdgroup_index_in_threadgroup]],
    uint  lane   [[thread_index_in_simdgroup]]
) {
    const uint32_t qh = tg_pos.x;
    const uint32_t t  = tg_pos.y;
    const uint32_t hd = p.head_dim;
    if (qh >= p.n_q_heads || t >= p.n_batch || tid >= hd) return;

    const uint32_t gqa_ratio = p.n_q_heads / p.n_kv_heads;
    const uint32_t kvh = qh / gqa_ratio;
    const uint32_t n_sg = (hd + 31u) >> 5;

    device const float * q_vec = (device const float *)(act_arena + p.q_byte_offset)
        + (t * p.n_q_heads + qh) * hd;
    device const float * g_vec = (device const float *)(act_arena + p.gate_byte_offset)
        + (t * p.n_q_heads + qh) * hd;
    device const float * k_all = (device const float *)(act_arena + p.k_byte_offset);
    device const float * v_all = (device const float *)(act_arena + p.v_byte_offset);

    const float q_d = q_vec[tid];
    const float g_d = g_vec[tid];

    threadgroup float tg_dot[8];
    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc_o = 0.0f;

    for (uint32_t s = 0u; s <= t; ++s) {
        const uint32_t kv_off = (s * p.n_kv_heads + kvh) * hd;
        const float prod = q_d * k_all[kv_off + tid];
        const float sg_dot = simd_sum(prod);
        if (lane == 0u) {
            tg_dot[sg] = sg_dot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float val = (lane < n_sg) ? tg_dot[lane] : 0.0f;
            const float total = simd_sum(val);
            if (lane == 0u) {
                tg_dot[0] = total * p.scale;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float score = tg_dot[0];
        const float m_new = max(m_max, score);
        const float alpha = exp(m_max - m_new);
        const float w_s   = exp(score - m_new);
        l_sum = l_sum * alpha + w_s;
        acc_o = acc_o * alpha + w_s * v_all[kv_off + tid];
        m_max = m_new;
    }

    const float sig_g = 1.0f / (1.0f + exp(-g_d));
    const float out_v = (acc_o / max(l_sum, 1e-20f)) * sig_g;
    device float * out_ptr = (device float *)(act_arena + p.out_byte_offset)
        + (t * p.n_q_heads + qh) * hd;
    out_ptr[tid] = out_v;
}
