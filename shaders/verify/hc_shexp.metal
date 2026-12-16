#include "common_dequant.h"

kernel void qwen4_hc_combine(
    device uint8_t           * act_arena [[buffer(0)]],
    constant HcCombineParams & p         [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint32_t i4  = gid.x; // 0..511 (`float4` index!)
    const uint32_t tok = gid.y;
    if (i4 >= 512u || tok >= p.n_batch) return;

    device float4       * res4 = (device float4 *)(act_arena + p.res_hc_byte_offset) + tok * 2048u;
    device const float4 * sub4 = (device const float4 *)(act_arena + p.sub_out_byte_offset) + tok * 512u;
    device const float  * inj  = (device const float  *)(act_arena + p.inject_byte_offset) + tok * 4u;

    const float4 val = sub4[i4];
    for (uint32_t s = 0; s < 4u; ++s) {
        const float ws = 2.0f / (1.0f + exp(-inj[s]));
        res4[s * 512u + i4] = fma(float4(ws), val, res4[s * 512u + i4]);
    }
}


// Grid: (1, n_batch, 1), Threadgroup: 128 threads (`4` SIMD-groups = `4` HC streams!)
// Holds all `512` `float4`s (`16` `float4`s/lane) of a stream in registers so `RES_HC` is read ONCE!
kernel void qwen4_hc_combine_snap_norm_fused(
    device const uint8_t             * weight_arena [[buffer(0)]],
    device uint8_t                   * act_arena    [[buffer(1)]],
    constant HcCombineSnapNormParams & p            [[buffer(2)]],
    uint3  tg_pos [[threadgroup_position_in_grid]],
    uint   sg_id  [[simdgroup_index_in_threadgroup]],
    uint   lane   [[thread_index_in_simdgroup]]
) {
    const uint32_t stream = tg_pos.x * 4u + sg_id;
    const uint32_t tok    = tg_pos.y;
    if (stream >= 4u || tok >= p.n_batch) return;

    const bool has_combine = (p.flags & 1u) != 0u;
    const bool has_snap    = (p.flags & 2u) != 0u;
    const bool has_norm    = (p.flags & 4u) != 0u;

    const uint32_t vec4_base = (tok * 4u + stream) * 512u;
    device float4 * res4 = (device float4 *)(act_arena + p.res_hc_byte_offset) + vec4_base;
    device const float4 * sub4 = (device const float4 *)(act_arena + p.sub_out_byte_offset) + tok * 512u;
    device float4 * snap4 = (device float4 *)(act_arena + p.snap_dst_byte_offset) + vec4_base;

    float ws = 0.0f;
    if (has_combine) {
        const float inj_s = ((device const float *)(act_arena + p.inject_byte_offset))[tok * 4u + stream];
        ws = 2.0f / (1.0f + exp(-inj_s));
    }

    float4 r_reg[16];
    float local_ss = 0.0f;
    for (uint32_t k = 0; k < 16u; ++k) {
        const uint32_t i = k * 32u + lane;
        float4 r = res4[i];
        if (has_combine) {
            r = fma(float4(ws), sub4[i], r);
            res4[i] = r;
        }
        if (has_snap) {
            snap4[i] = r;
        }
        r_reg[k] = r;
        local_ss += dot(r, r);
    }

    if (has_norm) {
        const float inv_rms = rsqrt(simd_sum(local_ss) * (1.0f / 2048.0f) + 1e-6f);
        device const float4 * w4 = (device const float4 *)(weight_arena + p.w_norm_core_offset) + stream * 512u;
        if ((p.flags & 8u) != 0u) {
            device half4 * out_h4 = (device half4 *)(act_arena + p.xn_out_byte_offset) + vec4_base;
            for (uint32_t k = 0; k < 16u; ++k) {
                const uint32_t i = k * 32u + lane;
                out_h4[i] = half4(clamp((r_reg[k] * inv_rms) * w4[i], -65500.0f, 65500.0f));
            }
        } else {
            device float4 * out4 = (device float4 *)(act_arena + p.xn_out_byte_offset) + vec4_base;
            for (uint32_t k = 0; k < 16u; ++k) {
                const uint32_t i = k * 32u + lane;
                out4[i] = (r_reg[k] * inv_rms) * w4[i];
            }
        }
    }
}


// Grid: ((n_out + 3) / 4, 1, 1), Threadgroup: 128 threads (`4` SIMD-groups)
// Fuses `hc.down_inject [8192->260]` (or `down_only [8192->256]`) `* 0.25` + `SiLU` + `inject` split (`0` `HC_LO_INJ` DRAM!)
kernel void qwen4_hc_down_silu_split_fused(
    device const uint8_t         * weight_arena [[buffer(0)]],
    device uint8_t               * act_arena    [[buffer(1)]],
    constant HcDownSiluSplitParams & p          [[buffer(2)]],
    uint3  tg_pos [[threadgroup_position_in_grid]],
    uint   sg_id  [[simdgroup_index_in_threadgroup]],
    uint   lane   [[thread_index_in_simdgroup]]
) {
    const uint32_t n_out = (p.has_inject != 0u) ? 260u : 256u;
    const uint32_t row = tg_pos.x * 4u + sg_id;
    if (row >= n_out) return;

    const uint32_t w_type = HAS_FC_A ? FC_TYPE_A : p.ggml_type;
    const uint32_t row_stride = ggml_row_bytes_metal(w_type, 8192u);
    device const uint8_t * row_ptr = weight_arena + p.w_down_core_offset + uint64_t(row) * uint64_t(row_stride);
    device const float4 * x4_base = (device const float4 *)(act_arena + p.xn_byte_offset);
    const uint32_t x_stride4 = 2048u; // 8192 / 4

    float w[8];
    if (p.n_batch <= 4u) {
        float4 acc_lo = float4(0.0f);
        for (uint32_t sb = 0; sb < 32u; ++sb) {
            decode_8_weights_lane(w_type, row_ptr, sb, lane, w);
            const float4 wl = float4(w[0], w[1], w[2], w[3]);
            const float4 wh = float4(w[4], w[5], w[6], w[7]);
            const uint32_t v4_off = sb * 64u + lane * 2u;

            acc_lo.x += dot(wl, x4_base[v4_off]) + dot(wh, x4_base[v4_off + 1u]);
            if (p.n_batch > 1u) {
                acc_lo.y += dot(wl, x4_base[x_stride4 + v4_off]) + dot(wh, x4_base[x_stride4 + v4_off + 1u]);
                if (p.n_batch > 2u) {
                    acc_lo.z += dot(wl, x4_base[2u * x_stride4 + v4_off]) + dot(wh, x4_base[2u * x_stride4 + v4_off + 1u]);
                    if (p.n_batch > 3u) {
                        acc_lo.w += dot(wl, x4_base[3u * x_stride4 + v4_off]) + dot(wh, x4_base[3u * x_stride4 + v4_off + 1u]);
                    }
                }
            }
        }
        const float4 tot_lo = simd_sum(acc_lo) * 0.25f;
        if (lane == 0u) {
            const float vals[4] = {tot_lo.x, tot_lo.y, tot_lo.z, tot_lo.w};
            if (row < 256u) {
                device float * dst = (device float *)(act_arena + p.lo_silu_byte_offset);
                for (uint32_t t = 0; t < p.n_batch; ++t) {
                    const float v = vals[t];
                    dst[t * 256u + row] = v / (1.0f + exp(-v));
                }
            } else {
                device float * inj = (device float *)(act_arena + p.inject_byte_offset);
                const uint32_t s_idx = row - 256u;
                for (uint32_t t = 0; t < p.n_batch; ++t) {
                    inj[t * 4u + s_idx] = vals[t];
                }
            }
        }
    } else if (p.n_batch <= 8u) {
        float4 acc_lo = float4(0.0f);
        float4 acc_hi = float4(0.0f);
        for (uint32_t sb = 0; sb < 32u; ++sb) {
            decode_8_weights_lane(w_type, row_ptr, sb, lane, w);
            const float4 wl = float4(w[0], w[1], w[2], w[3]);
            const float4 wh = float4(w[4], w[5], w[6], w[7]);
            const uint32_t v4_off = sb * 64u + lane * 2u;

            acc_lo.x += dot(wl, x4_base[v4_off]) + dot(wh, x4_base[v4_off + 1u]);
            acc_lo.y += dot(wl, x4_base[x_stride4 + v4_off]) + dot(wh, x4_base[x_stride4 + v4_off + 1u]);
            acc_lo.z += dot(wl, x4_base[2u * x_stride4 + v4_off]) + dot(wh, x4_base[2u * x_stride4 + v4_off + 1u]);
            acc_lo.w += dot(wl, x4_base[3u * x_stride4 + v4_off]) + dot(wh, x4_base[3u * x_stride4 + v4_off + 1u]);
            acc_hi.x += dot(wl, x4_base[4u * x_stride4 + v4_off]) + dot(wh, x4_base[4u * x_stride4 + v4_off + 1u]);
            if (p.n_batch > 5u) {
                acc_hi.y += dot(wl, x4_base[5u * x_stride4 + v4_off]) + dot(wh, x4_base[5u * x_stride4 + v4_off + 1u]);
                if (p.n_batch > 6u) {
                    acc_hi.z += dot(wl, x4_base[6u * x_stride4 + v4_off]) + dot(wh, x4_base[6u * x_stride4 + v4_off + 1u]);
                    if (p.n_batch > 7u) {
                        acc_hi.w += dot(wl, x4_base[7u * x_stride4 + v4_off]) + dot(wh, x4_base[7u * x_stride4 + v4_off + 1u]);
                    }
                }
            }
        }
        const float4 tot_lo = simd_sum(acc_lo) * 0.25f;
        const float4 tot_hi = simd_sum(acc_hi) * 0.25f;
        if (lane == 0u) {
            const float vals[8] = {tot_lo.x, tot_lo.y, tot_lo.z, tot_lo.w, tot_hi.x, tot_hi.y, tot_hi.z, tot_hi.w};
            if (row < 256u) {
                device float * dst = (device float *)(act_arena + p.lo_silu_byte_offset);
                for (uint32_t t = 0; t < p.n_batch; ++t) {
                    const float v = vals[t];
                    dst[t * 256u + row] = v / (1.0f + exp(-v));
                }
            } else {
                device float * inj = (device float *)(act_arena + p.inject_byte_offset);
                const uint32_t s_idx = row - 256u;
                for (uint32_t t = 0; t < p.n_batch; ++t) {
                    inj[t * 4u + s_idx] = vals[t];
                }
            }
        }
    } else {
        // 1-Weight-Pass B=64 path (`16x` less DRAM & dequant!): `1,024 B` zero-barrier per-SG SRAM (`100%` occupancy!)
        threadgroup float tg_acc[4][64];
        for (uint32_t tile_t = 0; tile_t < p.n_batch; tile_t += 64u) {
            const uint32_t tile_b = min(64u, p.n_batch - tile_t);
            if (lane == 0u) {
                for (uint32_t k = 0; k < tile_b; ++k) tg_acc[sg_id][k] = 0.0f;
            }
            device const float4 * x_tile = x4_base + tile_t * x_stride4;
            for (uint32_t sb = 0; sb < 32u; ++sb) {
                decode_8_weights_lane(w_type, row_ptr, sb, lane, w);
                const float4 wl = float4(w[0], w[1], w[2], w[3]);
                const float4 wh = float4(w[4], w[5], w[6], w[7]);
                const uint32_t v4_off = sb * 64u + lane * 2u;
                for (uint32_t k = 0; k < tile_b; k += 4u) {
                    const uint32_t cb = min(4u, tile_b - k);
                    device const float4 * xb = x_tile + k * x_stride4;
                    float4 acc = float4(0.0f);
                    acc.x = dot(wl, xb[v4_off]) + dot(wh, xb[v4_off + 1u]);
                    if (cb > 1u) acc.y = dot(wl, xb[x_stride4 + v4_off]) + dot(wh, xb[x_stride4 + v4_off + 1u]);
                    if (cb > 2u) acc.z = dot(wl, xb[2u * x_stride4 + v4_off]) + dot(wh, xb[2u * x_stride4 + v4_off + 1u]);
                    if (cb > 3u) acc.w = dot(wl, xb[3u * x_stride4 + v4_off]) + dot(wh, xb[3u * x_stride4 + v4_off + 1u]);
                    const float4 sa = simd_sum(acc);
                    if (lane == 0u) {
                        tg_acc[sg_id][k] += sa.x;
                        if (cb > 1u) tg_acc[sg_id][k + 1u] += sa.y;
                        if (cb > 2u) tg_acc[sg_id][k + 2u] += sa.z;
                        if (cb > 3u) tg_acc[sg_id][k + 3u] += sa.w;
                    }
                }
            }
            if (lane == 0u) {
                if (row < 256u) {
                    device float * dst = (device float *)(act_arena + p.lo_silu_byte_offset);
                    for (uint32_t k = 0; k < tile_b; ++k) {
                        const float v = tg_acc[sg_id][k] * 0.25f;
                        dst[(tile_t + k) * 256u + row] = v / (1.0f + exp(-v));
                    }
                } else {
                    device float * inj = (device float *)(act_arena + p.inject_byte_offset);
                    const uint32_t s_idx = row - 256u;
                    for (uint32_t k = 0; k < tile_b; ++k) {
                        inj[(tile_t + k) * 4u + s_idx] = tg_acc[sg_id][k] * 0.25f;
                    }
                }
            }
        }
    }
}


// Grid: (2048 / 4 = 512, 1, 1), Threadgroup: 128 threads (`4` SIMD-groups)
// `n_in = 256` = 1 single superblock! Decodes rows `(c, c+2048, c+4096, c+6144)` ONCE into registers,
// loops over `t = 0..n_batch`, and writes `CUR_2048[t, c]` directly (`0` `HC_GATE` DRAM reads or writes!)
kernel void qwen4_hc_up_collapse_fused(
    device const uint8_t        * weight_arena [[buffer(0)]],
    device uint8_t              * act_arena    [[buffer(1)]],
    constant HcUpCollapseParams & p            [[buffer(2)]],
    uint3  tg_pos [[threadgroup_position_in_grid]],
    uint   sg_id  [[simdgroup_index_in_threadgroup]],
    uint   lane   [[thread_index_in_simdgroup]]
) {
    const uint32_t c = tg_pos.x * 4u + sg_id;
    if (c >= 2048u) return;

    const uint32_t w_type = HAS_FC_A ? FC_TYPE_A : p.ggml_type;
    const uint32_t row_stride = ggml_row_bytes_metal(w_type, 256u);
    device const uint8_t * w_base = weight_arena + p.w_up_core_offset;

    half4 ws_lo[4];
    half4 ws_hi[4];
    float w[8];
    for (uint32_t s = 0; s < 4u; ++s) {
        device const uint8_t * r_ptr = w_base + uint64_t(s * 2048u + c) * uint64_t(row_stride);
        decode_8_weights_lane(w_type, r_ptr, 0u, lane, w);
        ws_lo[s] = half4(half(w[0]), half(w[1]), half(w[2]), half(w[3]));
        ws_hi[s] = half4(half(w[4]), half(w[5]), half(w[6]), half(w[7]));
    }

    const uint32_t v4_off = lane * 2u;
    device const float4 * lo_all4 = (device const float4 *)(act_arena + p.lo_silu_byte_offset);
    device const float  * xn_all  = (device const float  *)(act_arena + p.xn_byte_offset);
    device float        * out_all = (device float        *)(act_arena + p.mixed_out_byte_offset);

    for (uint32_t t = 0; t < p.n_batch; t += 4u) {
        const uint32_t cb = min(4u, p.n_batch - t);
        float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
        {
            device const float4 * x4 = lo_all4 + t * 64u;
            const float4 x0 = x4[v4_off]; const float4 x1 = x4[v4_off + 1u];
            a0.x = dot(float4(ws_lo[0]), x0) + dot(float4(ws_hi[0]), x1);
            a1.x = dot(float4(ws_lo[1]), x0) + dot(float4(ws_hi[1]), x1);
            a2.x = dot(float4(ws_lo[2]), x0) + dot(float4(ws_hi[2]), x1);
            a3.x = dot(float4(ws_lo[3]), x0) + dot(float4(ws_hi[3]), x1);
        }
        if (cb > 1u) {
            device const float4 * x4 = lo_all4 + (t + 1u) * 64u;
            const float4 x0 = x4[v4_off]; const float4 x1 = x4[v4_off + 1u];
            a0.y = dot(float4(ws_lo[0]), x0) + dot(float4(ws_hi[0]), x1);
            a1.y = dot(float4(ws_lo[1]), x0) + dot(float4(ws_hi[1]), x1);
            a2.y = dot(float4(ws_lo[2]), x0) + dot(float4(ws_hi[2]), x1);
            a3.y = dot(float4(ws_lo[3]), x0) + dot(float4(ws_hi[3]), x1);
            if (cb > 2u) {
                device const float4 * x4b = lo_all4 + (t + 2u) * 64u;
                const float4 x0 = x4b[v4_off]; const float4 x1 = x4b[v4_off + 1u];
                a0.z = dot(float4(ws_lo[0]), x0) + dot(float4(ws_hi[0]), x1);
                a1.z = dot(float4(ws_lo[1]), x0) + dot(float4(ws_hi[1]), x1);
                a2.z = dot(float4(ws_lo[2]), x0) + dot(float4(ws_hi[2]), x1);
                a3.z = dot(float4(ws_lo[3]), x0) + dot(float4(ws_hi[3]), x1);
                if (cb > 3u) {
                    device const float4 * x4c = lo_all4 + (t + 3u) * 64u;
                    const float4 x0 = x4c[v4_off]; const float4 x1 = x4c[v4_off + 1u];
                    a0.w = dot(float4(ws_lo[0]), x0) + dot(float4(ws_hi[0]), x1);
                    a1.w = dot(float4(ws_lo[1]), x0) + dot(float4(ws_hi[1]), x1);
                    a2.w = dot(float4(ws_lo[2]), x0) + dot(float4(ws_hi[2]), x1);
                    a3.w = dot(float4(ws_lo[3]), x0) + dot(float4(ws_hi[3]), x1);
                }
            }
        }
        const float4 g0 = simd_sum(a0);
        const float4 g1 = simd_sum(a1);
        const float4 g2 = simd_sum(a2);
        const float4 g3 = simd_sum(a3);
        if (lane == 0u) {
            const float gv0[4] = {g0.x, g0.y, g0.z, g0.w};
            const float gv1[4] = {g1.x, g1.y, g1.z, g1.w};
            const float gv2[4] = {g2.x, g2.y, g2.z, g2.w};
            const float gv3[4] = {g3.x, g3.y, g3.z, g3.w};
            for (uint32_t k = 0; k < cb; ++k) {
                device const float * xn_t = xn_all + (t + k) * 8192u;
                const float sum = xn_t[c]          * (1.0f / (1.0f + exp(-gv0[k])))
                                + xn_t[2048u + c]  * (1.0f / (1.0f + exp(-gv1[k])))
                                + xn_t[4096u + c]  * (1.0f / (1.0f + exp(-gv2[k])))
                                + xn_t[6144u + c]  * (1.0f / (1.0f + exp(-gv3[k])));
                out_all[(t + k) * 2048u + c] = 0.25f * sum;
            }
        }
    }
}


// Grid: (512 / 4 = 128, 1, 1), Threadgroup: 128 threads (`4` SIMD-groups)
// Fuses `shexp_gate [2048->512]` + `shexp_up [2048->512]` + `SiLU(g) * u -> SHEXP_INTER` (`0` `SHEXP_GATE/UP` DRAM!)
// Runs 100% CONCURRENTLY with `router_inp` and `shexp_gate_inp`!
kernel void qwen4_shexp_gate_up_silu_fused(
    device const uint8_t           * weight_arena [[buffer(0)]],
    device uint8_t                 * act_arena    [[buffer(1)]],
    constant ShexpGateUpSiluParams & p            [[buffer(2)]],
    uint3  tg_pos [[threadgroup_position_in_grid]],
    uint   sg_id  [[simdgroup_index_in_threadgroup]],
    uint   lane   [[thread_index_in_simdgroup]]
) {
    const uint32_t row = tg_pos.x * 4u + sg_id;
    if (row >= p.inter_size) return;

    const uint32_t g_type = HAS_FC_A ? FC_TYPE_A : p.gate_type;
    const uint32_t u_type = HAS_FC_B ? FC_TYPE_B : p.up_type;
    const uint32_t g_stride = ggml_row_bytes_metal(g_type, 2048u);
    const uint32_t u_stride = ggml_row_bytes_metal(u_type, 2048u);
    device const uint8_t * g_ptr = weight_arena + p.w_gate_core_offset + uint64_t(row) * uint64_t(g_stride);
    device const uint8_t * u_ptr = weight_arena + p.w_up_core_offset   + uint64_t(row) * uint64_t(u_stride);
    device const float4  * x4_base = (device const float4 *)(act_arena + p.x_byte_offset);
    device float         * inter_out = (device float *)(act_arena + p.inter_out_byte_offset);
    const uint32_t x_stride4 = 512u; // 2048 / 4

    float wg[8];
    float wu[8];
    if (p.n_batch <= 4u) {
        float4 acc_g = float4(0.0f);
        float4 acc_u = float4(0.0f);
        for (uint32_t sb = 0; sb < 8u; ++sb) {
            decode_8_weights_lane(g_type, g_ptr, sb, lane, wg);
            const half4 gl = half4(half(wg[0]), half(wg[1]), half(wg[2]), half(wg[3]));
            const half4 gh = half4(half(wg[4]), half(wg[5]), half(wg[6]), half(wg[7]));
            decode_8_weights_lane(u_type, u_ptr, sb, lane, wu);
            const half4 ul = half4(half(wu[0]), half(wu[1]), half(wu[2]), half(wu[3]));
            const half4 uh = half4(half(wu[4]), half(wu[5]), half(wu[6]), half(wu[7]));
            const uint32_t v4_off = sb * 64u + lane * 2u;
            {
                const float4 x0 = x4_base[v4_off]; const float4 x1 = x4_base[v4_off + 1u];
                acc_g.x += dot(float4(gl), x0) + dot(float4(gh), x1);
                acc_u.x += dot(float4(ul), x0) + dot(float4(uh), x1);
            }
            if (p.n_batch > 1u) {
                const float4 x0 = x4_base[x_stride4 + v4_off]; const float4 x1 = x4_base[x_stride4 + v4_off + 1u];
                acc_g.y += dot(float4(gl), x0) + dot(float4(gh), x1);
                acc_u.y += dot(float4(ul), x0) + dot(float4(uh), x1);
                if (p.n_batch > 2u) {
                    const float4 x0 = x4_base[2u * x_stride4 + v4_off]; const float4 x1 = x4_base[2u * x_stride4 + v4_off + 1u];
                    acc_g.z += dot(float4(gl), x0) + dot(float4(gh), x1);
                    acc_u.z += dot(float4(ul), x0) + dot(float4(uh), x1);
                    if (p.n_batch > 3u) {
                        const float4 x0 = x4_base[3u * x_stride4 + v4_off]; const float4 x1 = x4_base[3u * x_stride4 + v4_off + 1u];
                        acc_g.w += dot(float4(gl), x0) + dot(float4(gh), x1);
                        acc_u.w += dot(float4(ul), x0) + dot(float4(uh), x1);
                    }
                }
            }
        }
        const float4 sg = simd_sum(acc_g), su = simd_sum(acc_u);
        if (lane == 0u) {
            const float gv[4] = {sg.x, sg.y, sg.z, sg.w};
            const float uv[4] = {su.x, su.y, su.z, su.w};
            for (uint32_t t = 0; t < p.n_batch; ++t) {
                const float g = gv[t];
                inter_out[t * p.inter_size + row] = (g / (1.0f + exp(-g))) * uv[t];
            }
        }
        return;
    }
    if (p.n_batch <= 8u) {
        float4 acc_g_lo = float4(0.0f), acc_g_hi = float4(0.0f);
        float4 acc_u_lo = float4(0.0f), acc_u_hi = float4(0.0f);
        for (uint32_t sb = 0; sb < 8u; ++sb) {
            decode_8_weights_lane(g_type, g_ptr, sb, lane, wg);
            const half4 gl = half4(half(wg[0]), half(wg[1]), half(wg[2]), half(wg[3]));
            const half4 gh = half4(half(wg[4]), half(wg[5]), half(wg[6]), half(wg[7]));
            decode_8_weights_lane(u_type, u_ptr, sb, lane, wu);
            const half4 ul = half4(half(wu[0]), half(wu[1]), half(wu[2]), half(wu[3]));
            const half4 uh = half4(half(wu[4]), half(wu[5]), half(wu[6]), half(wu[7]));
            const uint32_t v4_off = sb * 64u + lane * 2u;
            {
                const float4 x0 = x4_base[v4_off]; const float4 x1 = x4_base[v4_off + 1u];
                acc_g_lo.x += dot(float4(gl), x0) + dot(float4(gh), x1);
                acc_u_lo.x += dot(float4(ul), x0) + dot(float4(uh), x1);
            }
            {
                const float4 x0 = x4_base[x_stride4 + v4_off]; const float4 x1 = x4_base[x_stride4 + v4_off + 1u];
                acc_g_lo.y += dot(float4(gl), x0) + dot(float4(gh), x1);
                acc_u_lo.y += dot(float4(ul), x0) + dot(float4(uh), x1);
            }
            {
                const float4 x0 = x4_base[2u * x_stride4 + v4_off]; const float4 x1 = x4_base[2u * x_stride4 + v4_off + 1u];
                acc_g_lo.z += dot(float4(gl), x0) + dot(float4(gh), x1);
                acc_u_lo.z += dot(float4(ul), x0) + dot(float4(uh), x1);
            }
            {
                const float4 x0 = x4_base[3u * x_stride4 + v4_off]; const float4 x1 = x4_base[3u * x_stride4 + v4_off + 1u];
                acc_g_lo.w += dot(float4(gl), x0) + dot(float4(gh), x1);
                acc_u_lo.w += dot(float4(ul), x0) + dot(float4(uh), x1);
            }
            {
                const float4 x0 = x4_base[4u * x_stride4 + v4_off]; const float4 x1 = x4_base[4u * x_stride4 + v4_off + 1u];
                acc_g_hi.x += dot(float4(gl), x0) + dot(float4(gh), x1);
                acc_u_hi.x += dot(float4(ul), x0) + dot(float4(uh), x1);
            }
            if (p.n_batch > 5u) {
                const float4 x0 = x4_base[5u * x_stride4 + v4_off]; const float4 x1 = x4_base[5u * x_stride4 + v4_off + 1u];
                acc_g_hi.y += dot(float4(gl), x0) + dot(float4(gh), x1);
                acc_u_hi.y += dot(float4(ul), x0) + dot(float4(uh), x1);
                if (p.n_batch > 6u) {
                    const float4 x0 = x4_base[6u * x_stride4 + v4_off]; const float4 x1 = x4_base[6u * x_stride4 + v4_off + 1u];
                    acc_g_hi.z += dot(float4(gl), x0) + dot(float4(gh), x1);
                    acc_u_hi.z += dot(float4(ul), x0) + dot(float4(uh), x1);
                    if (p.n_batch > 7u) {
                        const float4 x0 = x4_base[7u * x_stride4 + v4_off]; const float4 x1 = x4_base[7u * x_stride4 + v4_off + 1u];
                        acc_g_hi.w += dot(float4(gl), x0) + dot(float4(gh), x1);
                        acc_u_hi.w += dot(float4(ul), x0) + dot(float4(uh), x1);
                    }
                }
            }
        }
        const float4 sg_lo = simd_sum(acc_g_lo), su_lo = simd_sum(acc_u_lo);
        const float4 sg_hi = simd_sum(acc_g_hi), su_hi = simd_sum(acc_u_hi);
        if (lane == 0u) {
            const float gv[8] = {sg_lo.x, sg_lo.y, sg_lo.z, sg_lo.w, sg_hi.x, sg_hi.y, sg_hi.z, sg_hi.w};
            const float uv[8] = {su_lo.x, su_lo.y, su_lo.z, su_lo.w, su_hi.x, su_hi.y, su_hi.z, su_hi.w};
            for (uint32_t t = 0; t < p.n_batch; ++t) {
                const float g = gv[t];
                inter_out[t * p.inter_size + row] = (g / (1.0f + exp(-g))) * uv[t];
            }
        }
        return;
    }
    // 1-Weight-Pass B=64 path (`16x` less DRAM & dequant!): `2,048 B` zero-barrier per-SG SRAM (`100%` occupancy!)
    threadgroup float tg_g[4][64];
    threadgroup float tg_u[4][64];
    for (uint32_t tile_t = 0; tile_t < p.n_batch; tile_t += 64u) {
        const uint32_t tile_b = min(64u, p.n_batch - tile_t);
        if (lane == 0u) {
            for (uint32_t k = 0; k < tile_b; ++k) {
                tg_g[sg_id][k] = 0.0f;
                tg_u[sg_id][k] = 0.0f;
            }
        }
        device const float4 * x_tile = x4_base + tile_t * x_stride4;
        for (uint32_t sb = 0; sb < 8u; ++sb) {
            decode_8_weights_lane(g_type, g_ptr, sb, lane, wg);
            decode_8_weights_lane(u_type, u_ptr, sb, lane, wu);
            const float4 gl = float4(wg[0], wg[1], wg[2], wg[3]);
            const float4 gh = float4(wg[4], wg[5], wg[6], wg[7]);
            const float4 ul = float4(wu[0], wu[1], wu[2], wu[3]);
            const float4 uh = float4(wu[4], wu[5], wu[6], wu[7]);
            const uint32_t v4_off = sb * 64u + lane * 2u;
            for (uint32_t k = 0; k < tile_b; k += 4u) {
                const uint32_t cb = min(4u, tile_b - k);
                device const float4 * xb = x_tile + k * x_stride4;
                float4 ag = float4(0.0f), au = float4(0.0f);
                {
                    const float4 x0 = xb[v4_off]; const float4 x1 = xb[v4_off + 1u];
                    ag.x = dot(gl, x0) + dot(gh, x1);
                    au.x = dot(ul, x0) + dot(uh, x1);
                }
                if (cb > 1u) {
                    const float4 x0 = xb[x_stride4 + v4_off]; const float4 x1 = xb[x_stride4 + v4_off + 1u];
                    ag.y = dot(gl, x0) + dot(gh, x1);
                    au.y = dot(ul, x0) + dot(uh, x1);
                    if (cb > 2u) {
                        const float4 x0 = xb[2u * x_stride4 + v4_off]; const float4 x1 = xb[2u * x_stride4 + v4_off + 1u];
                        ag.z = dot(gl, x0) + dot(gh, x1);
                        au.z = dot(ul, x0) + dot(uh, x1);
                        if (cb > 3u) {
                            const float4 x0 = xb[3u * x_stride4 + v4_off]; const float4 x1 = xb[3u * x_stride4 + v4_off + 1u];
                            ag.w = dot(gl, x0) + dot(gh, x1);
                            au.w = dot(ul, x0) + dot(uh, x1);
                        }
                    }
                }
                const float4 sg_v = simd_sum(ag);
                const float4 su_v = simd_sum(au);
                if (lane == 0u) {
                    tg_g[sg_id][k] += sg_v.x; tg_u[sg_id][k] += su_v.x;
                    if (cb > 1u) { tg_g[sg_id][k + 1u] += sg_v.y; tg_u[sg_id][k + 1u] += su_v.y; }
                    if (cb > 2u) { tg_g[sg_id][k + 2u] += sg_v.z; tg_u[sg_id][k + 2u] += su_v.z; }
                    if (cb > 3u) { tg_g[sg_id][k + 3u] += sg_v.w; tg_u[sg_id][k + 3u] += su_v.w; }
                }
            }
        }
        if (lane == 0u) {
            for (uint32_t k = 0; k < tile_b; ++k) {
                const float g = tg_g[sg_id][k];
                inter_out[(tile_t + k) * p.inter_size + row] = (g / (1.0f + exp(-g))) * tg_u[sg_id][k];
            }
        }
    }
}


// Grid: (2048 / 8 = 256, 1, 1), Threadgroup: 128 threads (`4` SIMD-groups, `NR0 = 2` rows/SG!)
// Computes `FFN_OUT[t] = sigmoid(SHEXP_LOGIT[t]) * (W_down * SHEXP_INTER[t])` concurrently with `qwen4_gpu_router_invert`!
kernel void qwen4_shexp_down_gated(
    device const uint8_t          * weight_arena [[buffer(0)]],
    device uint8_t                * act_arena    [[buffer(1)]],
    constant ShexpDownGatedParams & p            [[buffer(2)]],
    uint3  tg_pos [[threadgroup_position_in_grid]],
    uint   sg_id  [[simdgroup_index_in_threadgroup]],
    uint   lane   [[thread_index_in_simdgroup]]
) {
    const uint32_t row0 = (tg_pos.x * 4u + sg_id) * 2u;
    if (row0 >= p.hidden_size) return;

    const uint32_t d_type = HAS_FC_A ? FC_TYPE_A : p.down_type;
    const uint32_t row_stride = ggml_row_bytes_metal(d_type, 512u);
    device const uint8_t * r0 = weight_arena + p.w_down_core_offset + uint64_t(row0) * uint64_t(row_stride);
    device const uint8_t * r1 = r0 + row_stride;

    // `n_in = 512` = ONLY 2 superblocks -> hold BOTH rows in `half4` registers (`16` regs) & vectorize `4` tokens/iter!
    half4 w0_lo[2], w0_hi[2], w1_lo[2], w1_hi[2];
    float w[8];
    for (uint32_t sb = 0; sb < 2u; ++sb) {
        decode_8_weights_lane(d_type, r0, sb, lane, w);
        w0_lo[sb] = half4(half(w[0]), half(w[1]), half(w[2]), half(w[3]));
        w0_hi[sb] = half4(half(w[4]), half(w[5]), half(w[6]), half(w[7]));
        decode_8_weights_lane(d_type, r1, sb, lane, w);
        w1_lo[sb] = half4(half(w[0]), half(w[1]), half(w[2]), half(w[3]));
        w1_hi[sb] = half4(half(w[4]), half(w[5]), half(w[6]), half(w[7]));
    }

    device const float4 * inter4_base = (device const float4 *)(act_arena + p.inter_byte_offset);
    device const float  * sh_logits   = (device const float  *)(act_arena + p.sh_logit_byte_offset);
    device float        * y_out       = (device float        *)(act_arena + p.y_out_byte_offset);
    const uint32_t inter_stride4 = 128u; // 512 / 4
    const uint32_t v0 = lane * 2u;
    const uint32_t v1 = 64u + lane * 2u;

    for (uint32_t t = 0; t < p.n_batch; t += 4u) {
        const uint32_t cb = min(4u, p.n_batch - t);
        float4 acc0 = float4(0.0f);
        float4 acc1 = float4(0.0f);
        {
            device const float4 * x4 = inter4_base + t * inter_stride4;
            const float4 x00 = x4[v0]; const float4 x01 = x4[v0 + 1u];
            const float4 x10 = x4[v1]; const float4 x11 = x4[v1 + 1u];
            acc0.x = dot(float4(w0_lo[0]), x00) + dot(float4(w0_hi[0]), x01) + dot(float4(w0_lo[1]), x10) + dot(float4(w0_hi[1]), x11);
            acc1.x = dot(float4(w1_lo[0]), x00) + dot(float4(w1_hi[0]), x01) + dot(float4(w1_lo[1]), x10) + dot(float4(w1_hi[1]), x11);
        }
        if (cb > 1u) {
            device const float4 * x4 = inter4_base + (t + 1u) * inter_stride4;
            const float4 x00 = x4[v0]; const float4 x01 = x4[v0 + 1u];
            const float4 x10 = x4[v1]; const float4 x11 = x4[v1 + 1u];
            acc0.y = dot(float4(w0_lo[0]), x00) + dot(float4(w0_hi[0]), x01) + dot(float4(w0_lo[1]), x10) + dot(float4(w0_hi[1]), x11);
            acc1.y = dot(float4(w1_lo[0]), x00) + dot(float4(w1_hi[0]), x01) + dot(float4(w1_lo[1]), x10) + dot(float4(w1_hi[1]), x11);
            if (cb > 2u) {
                device const float4 * x4b = inter4_base + (t + 2u) * inter_stride4;
                const float4 x00 = x4b[v0]; const float4 x01 = x4b[v0 + 1u];
                const float4 x10 = x4b[v1]; const float4 x11 = x4b[v1 + 1u];
                acc0.z = dot(float4(w0_lo[0]), x00) + dot(float4(w0_hi[0]), x01) + dot(float4(w0_lo[1]), x10) + dot(float4(w0_hi[1]), x11);
                acc1.z = dot(float4(w1_lo[0]), x00) + dot(float4(w1_hi[0]), x01) + dot(float4(w1_lo[1]), x10) + dot(float4(w1_hi[1]), x11);
                if (cb > 3u) {
                    device const float4 * x4c = inter4_base + (t + 3u) * inter_stride4;
                    const float4 x00 = x4c[v0]; const float4 x01 = x4c[v0 + 1u];
                    const float4 x10 = x4c[v1]; const float4 x11 = x4c[v1 + 1u];
                    acc0.w = dot(float4(w0_lo[0]), x00) + dot(float4(w0_hi[0]), x01) + dot(float4(w0_lo[1]), x10) + dot(float4(w0_hi[1]), x11);
                    acc1.w = dot(float4(w1_lo[0]), x00) + dot(float4(w1_hi[0]), x01) + dot(float4(w1_lo[1]), x10) + dot(float4(w1_hi[1]), x11);
                }
            }
        }
        const float4 sum0 = simd_sum(acc0);
        const float4 sum1 = simd_sum(acc1);
        if (lane == 0u) {
            const float s0v[4] = {sum0.x, sum0.y, sum0.z, sum0.w};
            const float s1v[4] = {sum1.x, sum1.y, sum1.z, sum1.w};
            for (uint32_t k = 0; k < cb; ++k) {
                const float sh_gate = 1.0f / (1.0f + exp(-sh_logits[t + k]));
                y_out[(t + k) * p.hidden_size + row0]      = sh_gate * s0v[k];
                y_out[(t + k) * p.hidden_size + row0 + 1u] = sh_gate * s1v[k];
            }
        }
    }
}

// ============================================================================
// 8. Phase C2: Ultra-Throughput Hardware `simd8x8` HC / SharedExp / Macro-MoE
//    - Eliminates ALL scalar `dot(float4)` bottlenecks for `n_batch >= 17` (`pp64..pp1024`)!
//    - Fused `K_TILE=64` single-X-load Gate+Up (`14,080 B` SRAM -> `2` TGs/core, `4x` fewer barriers!)
//    - `32x64` tiles for `HC_Down`, `ShExp_Down`, and `Macro_MoE_Down` (`2x` less X traffic, `+50%` MMA/load!)
// ============================================================================

// Grid: ((n_out + 31) / 32, (n_batch + 63) / 64, 1), Threadgroup: 256 threads (`8` SGs)
// Proven C2 `32x64` `K_TILE=64` (`8` barriers/SB, `13,824 B` SRAM = `2` TGs/core!)
kernel void qwen4_hc_down_silu_split_simd8x8(
    device const uint8_t           * weight_arena [[buffer(0)]],
    device uint8_t                 * act_arena    [[buffer(1)]],
    constant HcDownSiluSplitParams & p            [[buffer(2)]],
    uint3  tg_pos [[threadgroup_position_in_grid]],
    uint   tid    [[thread_index_in_threadgroup]],
    uint   sg_id  [[simdgroup_index_in_threadgroup]],
    uint   lane   [[thread_index_in_simdgroup]]
) {
    const uint32_t n_out    = ((p.has_inject & 1u) != 0u) ? 260u : 256u;
    const bool     xn_half  = ((p.has_inject & 2u) != 0u);
    const uint32_t row0     = tg_pos.x * 32u;
    const uint32_t tok_tile = (p.n_batch >= 65u) ? 128u : 64u;
    const uint32_t base_tok = tg_pos.y * tok_tile;
    if (row0 >= n_out || base_tok >= p.n_batch) return;

    const uint32_t rem_tok    = min(tok_tile, p.n_batch - base_tok);
    const uint32_t w_type     = HAS_FC_A ? FC_TYPE_A : p.ggml_type;
    const uint32_t row_stride = ggml_row_bytes_metal(w_type, 8192u);
    device const uint8_t * w_base   = weight_arena + p.w_down_core_offset;
    device const float4  * x4_base  = (device const float4 *)(act_arena + p.xn_byte_offset);
    device const half4   * xh4_base = (device const half4  *)(act_arena + p.xn_byte_offset);
    const uint32_t x_stride4 = 2048u;

    threadgroup half tg_w[32][72]; // 4,608 B
    threadgroup half tg_x[64][72]; // 9,216 B -> 13,824 B <= 16,384 B (`2` TGs/core!)

    device const uint8_t * ptr_r[4];
    #pragma unroll
    for (uint32_t i = 0; i < 4u; ++i) {
        const uint32_t ri = min(row0 + sg_id * 4u + i, n_out - 1u);
        ptr_r[i] = w_base + uint64_t(ri) * uint64_t(row_stride);
    }

    const uint32_t t0       = tid >> 4;
    const uint32_t v        = tid & 15u;
    const uint32_t lane_grp = lane >> 3;
    const uint32_t lane_c8  = (lane & 7u) * 8u;
    const uint32_t sg_r     = sg_id >> 2;
    const uint32_t sg_c     = sg_id & 3u;
    const uint32_t tok_off  = sg_c * 16u;
    float w[8];

    // Phase C12b: 128-Token Shared-Decode fast path (`2x` fewer `hc.down_inject` [8192->260] reads & dequants!)
    if (rem_tok > 64u) {
        const uint32_t rem_b = rem_tok - 64u;
        const bool has_b0    = tok_off < rem_b;
        const bool has_b1    = (tok_off + 8u) < rem_b;
        simdgroup_matrix<float, 8, 8> a00(0.0f), a01(0.0f), a10(0.0f), a11(0.0f);
        simdgroup_matrix<float, 8, 8> b00(0.0f), b01(0.0f), b10(0.0f), b11(0.0f);

        for (uint32_t sb = 0; sb < 32u; ++sb) {
            const uint32_t col_base = sb * 256u;
            half4 wr_lo[4], wr_hi[4];
            #pragma unroll
            for (uint32_t i = 0; i < 4u; ++i) {
                decode_8_weights_lane(w_type, ptr_r[i], sb, lane, w);
                wr_lo[i] = half4(half(w[0]), half(w[1]), half(w[2]), half(w[3]));
                wr_hi[i] = half4(half(w[4]), half(w[5]), half(w[6]), half(w[7]));
            }
            for (uint32_t hk = 0; hk < 4u; ++hk) {
                if (lane_grp == hk) {
                    #pragma unroll
                    for (uint32_t i = 0; i < 4u; ++i) {
                        threadgroup half4 * dst = (threadgroup half4 *)&tg_w[sg_id * 4u + i][lane_c8];
                        dst[0] = wr_lo[i];
                        dst[1] = wr_hi[i];
                    }
                }
                const uint32_t v4_col = (col_base + hk * 64u) >> 2;
                // Pass A (`tokens 0..63`)
                if (xn_half) {
                    #pragma unroll
                    for (uint32_t s = 0; s < 4u; ++s) {
                        const uint32_t t = t0 + s * 16u;
                        *(threadgroup half4 *)&tg_x[t][v * 4u] = xh4_base[(base_tok + t) * x_stride4 + v4_col + v];
                    }
                } else {
                    #pragma unroll
                    for (uint32_t s = 0; s < 4u; ++s) {
                        const uint32_t t = t0 + s * 16u;
                        const float4 xv = x4_base[(base_tok + t) * x_stride4 + v4_col + v];
                        *(threadgroup half4 *)&tg_x[t][v * 4u] = half4(clamp(xv, -65500.0f, 65500.0f));
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma unroll
                for (uint32_t kk = 0; kk < 64u; kk += 8u) {
                    simdgroup_matrix<half, 8, 8> mw0, mw1, mx;
                    simdgroup_load(mw0, &tg_w[sg_r * 16u][kk],      72);
                    simdgroup_load(mw1, &tg_w[sg_r * 16u + 8u][kk], 72);
                    simdgroup_load(mx,  &tg_x[tok_off][kk],         72, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(a00, mw0, mx, a00);
                    simdgroup_multiply_accumulate(a10, mw1, mx, a10);
                    simdgroup_load(mx,  &tg_x[tok_off + 8u][kk],    72, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(a01, mw0, mx, a01);
                    simdgroup_multiply_accumulate(a11, mw1, mx, a11);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // Pass B (`tokens 64..rem_tok-1`) — REUSES `tg_w` IN SRAM!
                if (xn_half) {
                    #pragma unroll
                    for (uint32_t s = 0; s < 4u; ++s) {
                        const uint32_t t = t0 + s * 16u;
                        *(threadgroup half4 *)&tg_x[t][v * 4u] = (t < rem_b)
                            ? xh4_base[(base_tok + 64u + t) * x_stride4 + v4_col + v]
                            : half4(0.0h);
                    }
                } else {
                    #pragma unroll
                    for (uint32_t s = 0; s < 4u; ++s) {
                        const uint32_t t = t0 + s * 16u;
                        const float4 xv = (t < rem_b)
                            ? x4_base[(base_tok + 64u + t) * x_stride4 + v4_col + v]
                            : float4(0.0f);
                        *(threadgroup half4 *)&tg_x[t][v * 4u] = half4(clamp(xv, -65500.0f, 65500.0f));
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (has_b0) {
                    #pragma unroll
                    for (uint32_t kk = 0; kk < 64u; kk += 8u) {
                        simdgroup_matrix<half, 8, 8> mw0, mw1, mx;
                        simdgroup_load(mw0, &tg_w[sg_r * 16u][kk],      72);
                        simdgroup_load(mw1, &tg_w[sg_r * 16u + 8u][kk], 72);
                        simdgroup_load(mx,  &tg_x[tok_off][kk],         72, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(b00, mw0, mx, b00);
                        simdgroup_multiply_accumulate(b10, mw1, mx, b10);
                        if (has_b1) {
                            simdgroup_load(mx, &tg_x[tok_off + 8u][kk], 72, ulong2(0, 0), true);
                            simdgroup_multiply_accumulate(b01, mw0, mx, b01);
                            simdgroup_multiply_accumulate(b11, mw1, mx, b11);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        threadgroup float * tg_out = (threadgroup float *)&tg_x[0][0];
        const uint32_t r   = tid & 31u;
        const uint32_t ts  = tid >> 5;
        const uint32_t row = row0 + r;

        simdgroup_store(a00, tg_out + (sg_r * 16u)      * 64u + tok_off,      64);
        simdgroup_store(a01, tg_out + (sg_r * 16u)      * 64u + tok_off + 8u, 64);
        simdgroup_store(a10, tg_out + (sg_r * 16u + 8u) * 64u + tok_off,      64);
        simdgroup_store(a11, tg_out + (sg_r * 16u + 8u) * 64u + tok_off + 8u, 64);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (row < n_out) {
            if (row < 256u) {
                device float * dst = (device float *)(act_arena + p.lo_silu_byte_offset);
                #pragma unroll
                for (uint32_t step = 0; step < 8u; ++step) {
                    const uint32_t t = ts + step * 8u;
                    const float val = tg_out[r * 64u + t] * 0.25f;
                    dst[(base_tok + t) * 256u + row] = val / (1.0f + exp(-val));
                }
            } else {
                device float * inj = (device float *)(act_arena + p.inject_byte_offset);
                const uint32_t s_idx = row - 256u;
                #pragma unroll
                for (uint32_t step = 0; step < 8u; ++step) {
                    const uint32_t t = ts + step * 8u;
                    inj[(base_tok + t) * 4u + s_idx] = tg_out[r * 64u + t] * 0.25f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_store(b00, tg_out + (sg_r * 16u)      * 64u + tok_off,      64);
        simdgroup_store(b01, tg_out + (sg_r * 16u)      * 64u + tok_off + 8u, 64);
        simdgroup_store(b10, tg_out + (sg_r * 16u + 8u) * 64u + tok_off,      64);
        simdgroup_store(b11, tg_out + (sg_r * 16u + 8u) * 64u + tok_off + 8u, 64);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (row < n_out) {
            if (row < 256u) {
                device float * dst = (device float *)(act_arena + p.lo_silu_byte_offset);
                #pragma unroll
                for (uint32_t step = 0; step < 8u; ++step) {
                    const uint32_t t = ts + step * 8u;
                    if (t < rem_b) {
                        const float val = tg_out[r * 64u + t] * 0.25f;
                        dst[(base_tok + 64u + t) * 256u + row] = val / (1.0f + exp(-val));
                    }
                }
            } else {
                device float * inj = (device float *)(act_arena + p.inject_byte_offset);
                const uint32_t s_idx = row - 256u;
                #pragma unroll
                for (uint32_t step = 0; step < 8u; ++step) {
                    const uint32_t t = ts + step * 8u;
                    if (t < rem_b) {
                        inj[(base_tok + 64u + t) * 4u + s_idx] = tg_out[r * 64u + t] * 0.25f;
                    }
                }
            }
        }
        return;
    }

    const bool has_c0       = tok_off < rem_tok;
    const bool has_c1       = (tok_off + 8u) < rem_tok;

    simdgroup_matrix<float, 8, 8> acc00(0.0f), acc01(0.0f), acc10(0.0f), acc11(0.0f);

    for (uint32_t sb = 0; sb < 32u; ++sb) {
        const uint32_t col_base = sb * 256u;
        half4 wr_lo[4], wr_hi[4];
        #pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) {
            decode_8_weights_lane(w_type, ptr_r[i], sb, lane, w);
            wr_lo[i] = half4(half(w[0]), half(w[1]), half(w[2]), half(w[3]));
            wr_hi[i] = half4(half(w[4]), half(w[5]), half(w[6]), half(w[7]));
        }
        for (uint32_t hk = 0; hk < 4u; ++hk) {
            if (lane_grp == hk) {
                #pragma unroll
                for (uint32_t i = 0; i < 4u; ++i) {
                    threadgroup half4 * dst = (threadgroup half4 *)&tg_w[sg_id * 4u + i][lane_c8];
                    dst[0] = wr_lo[i];
                    dst[1] = wr_hi[i];
                }
            }
            const uint32_t v4_col = (col_base + hk * 64u) >> 2;
            if (xn_half) {
                #pragma unroll
                for (uint32_t s = 0; s < 4u; ++s) {
                    const uint32_t t = t0 + s * 16u;
                    *(threadgroup half4 *)&tg_x[t][v * 4u] = (t < rem_tok)
                        ? xh4_base[(base_tok + t) * x_stride4 + v4_col + v]
                        : half4(0.0h);
                }
            } else {
                #pragma unroll
                for (uint32_t s = 0; s < 4u; ++s) {
                    const uint32_t t = t0 + s * 16u;
                    const float4 xv = (t < rem_tok)
                        ? x4_base[(base_tok + t) * x_stride4 + v4_col + v]
                        : float4(0.0f);
                    *(threadgroup half4 *)&tg_x[t][v * 4u] = half4(clamp(xv, -65500.0f, 65500.0f));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (has_c0) {
                #pragma unroll
                for (uint32_t kk = 0; kk < 64u; kk += 8u) {
                    simdgroup_matrix<half, 8, 8> mw0, mw1, mx;
                    simdgroup_load(mw0, &tg_w[sg_r * 16u][kk],      72);
                    simdgroup_load(mw1, &tg_w[sg_r * 16u + 8u][kk], 72);
                    simdgroup_load(mx,  &tg_x[tok_off][kk],         72, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc00, mw0, mx, acc00);
                    simdgroup_multiply_accumulate(acc10, mw1, mx, acc10);
                    if (has_c1) {
                        simdgroup_load(mx, &tg_x[tok_off + 8u][kk], 72, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(acc01, mw0, mx, acc01);
                        simdgroup_multiply_accumulate(acc11, mw1, mx, acc11);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float * tg_out = (threadgroup float *)&tg_x[0][0];
    simdgroup_store(acc00, tg_out + (sg_r * 16u)      * 64u + tok_off,      64);
    simdgroup_store(acc01, tg_out + (sg_r * 16u)      * 64u + tok_off + 8u, 64);
    simdgroup_store(acc10, tg_out + (sg_r * 16u + 8u) * 64u + tok_off,      64);
    simdgroup_store(acc11, tg_out + (sg_r * 16u + 8u) * 64u + tok_off + 8u, 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t r   = tid & 31u;
    const uint32_t ts  = tid >> 5;
    const uint32_t row = row0 + r;
    if (row < n_out) {
        if (row < 256u) {
            device float * dst = (device float *)(act_arena + p.lo_silu_byte_offset);
            #pragma unroll
            for (uint32_t step = 0; step < 8u; ++step) {
                const uint32_t t = ts + step * 8u;
                if (t < rem_tok) {
                    const float val = tg_out[r * 64u + t] * 0.25f;
                    dst[(base_tok + t) * 256u + row] = val / (1.0f + exp(-val));
                }
            }
        } else {
            device float * inj = (device float *)(act_arena + p.inject_byte_offset);
            const uint32_t s_idx = row - 256u;
            #pragma unroll
            for (uint32_t step = 0; step < 8u; ++step) {
                const uint32_t t = ts + step * 8u;
                if (t < rem_tok) {
                    inj[(base_tok + t) * 4u + s_idx] = tg_out[r * 64u + t] * 0.25f;
                }
            }
        }
    }
}

// Grid: (2048 / 16 = 128, (n_batch + 63) / 64, 1), Threadgroup: 256 threads (`8` SGs)
// 1-Superblock (`n_in = 256`) Fused 4-Stream HC Up + Sigmoid Collapse (`0` `HC_GATE` DRAM, `13,824 B` SRAM = `2` TGs/core!)
kernel void qwen4_hc_up_collapse_simd8x8(
    device const uint8_t        * weight_arena [[buffer(0)]],
    device uint8_t              * act_arena    [[buffer(1)]],
    constant HcUpCollapseParams & p            [[buffer(2)]],
    uint3  tg_pos [[threadgroup_position_in_grid]],
    uint   tid    [[thread_index_in_threadgroup]],
    uint   sg_id  [[simdgroup_index_in_threadgroup]],
    uint   lane   [[thread_index_in_simdgroup]]
) {
    const uint32_t row0     = tg_pos.x * 16u;
    const uint32_t tok_tile = (p.n_batch >= 65u) ? 128u : 64u;
    const uint32_t tile_tok = tg_pos.y * tok_tile;
    if (row0 >= 2048u || tile_tok >= p.n_batch) return;

    const uint32_t tile_rem   = min(tok_tile, p.n_batch - tile_tok);
    const uint32_t w_type     = HAS_FC_A ? FC_TYPE_A : p.ggml_type;
    const uint32_t row_stride = ggml_row_bytes_metal(w_type, 256u);
    device const uint8_t * w_base  = weight_arena + p.w_up_core_offset;
    device const float4  * lo_all4 = (device const float4 *)(act_arena + p.lo_silu_byte_offset);
    device const float   * xn_all  = (device const float  *)(act_arena + p.xn_byte_offset);
    device const half    * xn_all_h = (device const half  *)(act_arena + p.xn_byte_offset);
    device float         * out_all = (device float        *)(act_arena + p.mixed_out_byte_offset);
    const bool xn_half = ((p.pad0 & 1u) != 0u);

    threadgroup half tg_w[32][72]; // 4,608 B (`2` streams x `16` rows x `64` cols)
    threadgroup half tg_x[64][72]; // 9,216 B (`64` toks x `64` cols) -> 13,824 B <= 16,384 B

    // Decode `sb = 0` for all 4 streams (`r0, r1` per SG) ONCE into `half4` registers (`16` 32-bit regs!)
    // Reused across up to 128 tokens (`2` passes of 64) -> `2x` fewer `hc.up` weight reads & decodes!
    half4 w0_lo[4], w0_hi[4], w1_lo[4], w1_hi[4];
    float w[8];
    const uint32_t c0 = row0 + sg_id * 2u;
    const uint32_t c1 = c0 + 1u;
    #pragma unroll
    for (uint32_t s = 0; s < 4u; ++s) {
        device const uint8_t * p0 = w_base + uint64_t(s * 2048u + c0) * uint64_t(row_stride);
        device const uint8_t * p1 = w_base + uint64_t(s * 2048u + c1) * uint64_t(row_stride);
        decode_8_weights_lane(w_type, p0, 0u, lane, w);
        w0_lo[s] = half4(half(w[0]), half(w[1]), half(w[2]), half(w[3]));
        w0_hi[s] = half4(half(w[4]), half(w[5]), half(w[6]), half(w[7]));
        decode_8_weights_lane(w_type, p1, 0u, lane, w);
        w1_lo[s] = half4(half(w[0]), half(w[1]), half(w[2]), half(w[3]));
        w1_hi[s] = half4(half(w[4]), half(w[5]), half(w[6]), half(w[7]));
    }

    const uint32_t tok_off  = sg_id * 8u;
    const uint32_t t0       = tid >> 4;
    const uint32_t v        = tid & 15u;
    const uint32_t lane_grp = lane >> 3;
    const uint32_t lane_c8  = (lane & 7u) * 8u;
    const uint32_t r        = tid & 15u;
    const uint32_t ts       = tid >> 4;

    for (uint32_t pass_off = 0u; pass_off < tile_rem; pass_off += 64u) {
        const uint32_t base_tok = tile_tok + pass_off;
        const uint32_t rem_tok  = min(64u, tile_rem - pass_off);

        simdgroup_matrix<float, 8, 8> acc0[4], acc1[4];
        #pragma unroll
        for (uint32_t s = 0; s < 4u; ++s) {
            acc0[s] = simdgroup_matrix<float, 8, 8>(0.0f);
            acc1[s] = simdgroup_matrix<float, 8, 8>(0.0f);
        }

        for (uint32_t hk = 0; hk < 4u; ++hk) {
            const uint32_t v4_col = (hk * 64u) >> 2;
            #pragma unroll
            for (uint32_t st = 0; st < 4u; ++st) {
                const uint32_t t = t0 + st * 16u;
                const float4 xv = (t < rem_tok)
                    ? lo_all4[(base_tok + t) * 64u + v4_col + v]
                    : float4(0.0f);
                *(threadgroup half4 *)&tg_x[t][v * 4u] = half4(clamp(xv, -65500.0f, 65500.0f));
            }
            if (lane_grp == hk) {
                threadgroup half4 * d00 = (threadgroup half4 *)&tg_w[sg_id * 2u][lane_c8];
                threadgroup half4 * d01 = (threadgroup half4 *)&tg_w[sg_id * 2u + 1u][lane_c8];
                threadgroup half4 * d10 = (threadgroup half4 *)&tg_w[16u + sg_id * 2u][lane_c8];
                threadgroup half4 * d11 = (threadgroup half4 *)&tg_w[16u + sg_id * 2u + 1u][lane_c8];
                d00[0] = w0_lo[0]; d00[1] = w0_hi[0];
                d01[0] = w1_lo[0]; d01[1] = w1_hi[0];
                d10[0] = w0_lo[1]; d10[1] = w0_hi[1];
                d11[0] = w1_lo[1]; d11[1] = w1_hi[1];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tok_off < rem_tok) {
                #pragma unroll
                for (uint32_t kk = 0; kk < 64u; kk += 8u) {
                    simdgroup_matrix<half, 8, 8> mx, mw0, mw1;
                    simdgroup_load(mx,  &tg_x[tok_off][kk], 72, ulong2(0, 0), true);
                    simdgroup_load(mw0, &tg_w[0][kk],       72);
                    simdgroup_load(mw1, &tg_w[8][kk],       72);
                    simdgroup_multiply_accumulate(acc0[0], mw0, mx, acc0[0]);
                    simdgroup_multiply_accumulate(acc1[0], mw1, mx, acc1[0]);
                    simdgroup_load(mw0, &tg_w[16][kk],      72);
                    simdgroup_load(mw1, &tg_w[24][kk],      72);
                    simdgroup_multiply_accumulate(acc0[1], mw0, mx, acc0[1]);
                    simdgroup_multiply_accumulate(acc1[1], mw1, mx, acc1[1]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (lane_grp == hk) {
                threadgroup half4 * d20 = (threadgroup half4 *)&tg_w[sg_id * 2u][lane_c8];
                threadgroup half4 * d21 = (threadgroup half4 *)&tg_w[sg_id * 2u + 1u][lane_c8];
                threadgroup half4 * d30 = (threadgroup half4 *)&tg_w[16u + sg_id * 2u][lane_c8];
                threadgroup half4 * d31 = (threadgroup half4 *)&tg_w[16u + sg_id * 2u + 1u][lane_c8];
                d20[0] = w0_lo[2]; d20[1] = w0_hi[2];
                d21[0] = w1_lo[2]; d21[1] = w1_hi[2];
                d30[0] = w0_lo[3]; d30[1] = w0_hi[3];
                d31[0] = w1_lo[3]; d31[1] = w1_hi[3];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tok_off < rem_tok) {
                #pragma unroll
                for (uint32_t kk = 0; kk < 64u; kk += 8u) {
                    simdgroup_matrix<half, 8, 8> mx, mw0, mw1;
                    simdgroup_load(mx,  &tg_x[tok_off][kk], 72, ulong2(0, 0), true);
                    simdgroup_load(mw0, &tg_w[0][kk],       72);
                    simdgroup_load(mw1, &tg_w[8][kk],       72);
                    simdgroup_multiply_accumulate(acc0[2], mw0, mx, acc0[2]);
                    simdgroup_multiply_accumulate(acc1[2], mw1, mx, acc1[2]);
                    simdgroup_load(mw0, &tg_w[16][kk],      72);
                    simdgroup_load(mw1, &tg_w[24][kk],      72);
                    simdgroup_multiply_accumulate(acc0[3], mw0, mx, acc0[3]);
                    simdgroup_multiply_accumulate(acc1[3], mw1, mx, acc1[3]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float * tg_gate = (threadgroup float *)&tg_x[0][0]; // 4,096 B <= 9,216 B
        float sum_tok[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        #pragma unroll
        for (uint32_t s = 0; s < 4u; ++s) {
            simdgroup_store(acc0[s], tg_gate + tok_off, 64);
            simdgroup_store(acc1[s], tg_gate + 8u * 64u + tok_off, 64);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint32_t step = 0; step < 4u; ++step) {
                const uint32_t t = ts + step * 16u;
                if (t < rem_tok) {
                    const float g = tg_gate[r * 64u + t];
                    const uint32_t x_idx = (base_tok + t) * 8192u + s * 2048u + (row0 + r);
                    const float xv = xn_half ? float(xn_all_h[x_idx]) : xn_all[x_idx];
                    sum_tok[step] += xv * (1.0f / (1.0f + exp(-g)));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma unroll
        for (uint32_t step = 0; step < 4u; ++step) {
            const uint32_t t = ts + step * 16u;
            if (t < rem_tok) {
                out_all[(base_tok + t) * 2048u + (row0 + r)] = 0.25f * sum_tok[step];
            }
        }
    }
}

// Grid: ((inter_size + 15) / 16 = 32, (n_batch + 63) / 64, 1), Threadgroup: 256 threads (`8` SGs)
// Single-X-Load Fused Gate+Up+SiLU (`K_TILE=64`, `13,824 B` SRAM = `2` TGs/core!)
kernel void qwen4_shexp_gate_up_silu_simd8x8(
    device const uint8_t           * weight_arena [[buffer(0)]],
    device uint8_t                 * act_arena    [[buffer(1)]],
    constant ShexpGateUpSiluParams & p            [[buffer(2)]],
    uint3  tg_pos [[threadgroup_position_in_grid]],
    uint   tid    [[thread_index_in_threadgroup]],
    uint   sg_id  [[simdgroup_index_in_threadgroup]],
    uint   lane   [[thread_index_in_simdgroup]]
) {
    const uint32_t inter_sz = p.inter_size & 0xFFFFu;
    const bool     x_is_half = (p.inter_size & 0x80000000u) != 0u;
    const uint32_t row0     = tg_pos.x * 16u;
    const uint32_t base_tok = tg_pos.y * 64u;
    if (row0 >= inter_sz || base_tok >= p.n_batch) return;

    const uint32_t rem_tok  = min(64u, p.n_batch - base_tok);
    const uint32_t g_type   = HAS_FC_A ? FC_TYPE_A : p.gate_type;
    const uint32_t u_type   = HAS_FC_B ? FC_TYPE_B : p.up_type;
    const uint32_t g_stride = ggml_row_bytes_metal(g_type, 2048u);
    const uint32_t u_stride = ggml_row_bytes_metal(u_type, 2048u);

    const uint32_t r0 = min(row0 + sg_id * 2u, inter_sz - 1u);
    const uint32_t r1 = min(row0 + sg_id * 2u + 1u, inter_sz - 1u);
    device const uint8_t * g_ptr0 = weight_arena + p.w_gate_core_offset + uint64_t(r0) * uint64_t(g_stride);
    device const uint8_t * g_ptr1 = weight_arena + p.w_gate_core_offset + uint64_t(r1) * uint64_t(g_stride);
    device const uint8_t * u_ptr0 = weight_arena + p.w_up_core_offset   + uint64_t(r0) * uint64_t(u_stride);
    device const uint8_t * u_ptr1 = weight_arena + p.w_up_core_offset   + uint64_t(r1) * uint64_t(u_stride);
    device const float4  * x4_base  = (device const float4 *)(act_arena + p.x_byte_offset);
    device const half4   * xh4_base = (device const half4  *)(act_arena + p.x_byte_offset);
    device float         * inter_out = (device float *)(act_arena + p.inter_out_byte_offset);

    threadgroup half tg_wg[16][72]; // 2,304 B
    threadgroup half tg_wu[16][72]; // 2,304 B
    threadgroup half tg_x[64][72];  // 9,216 B -> 13,824 B <= 16,384 B (`2` TGs/core!)

    simdgroup_matrix<float, 8, 8> acc_g0(0.0f), acc_g1(0.0f);
    simdgroup_matrix<float, 8, 8> acc_u0(0.0f), acc_u1(0.0f);

    const uint32_t tok_off  = sg_id * 8u;
    const uint32_t t0       = tid >> 4;
    const uint32_t v        = tid & 15u;
    const uint32_t lane_grp = lane >> 3;
    const uint32_t lane_c8  = (lane & 7u) * 8u;
    float w[8];

    for (uint32_t sb = 0; sb < 8u; ++sb) {
        const uint32_t col_base = sb * 256u;
        decode_8_weights_lane(g_type, g_ptr0, sb, lane, w);
        const half4 g0_lo = half4(half(w[0]), half(w[1]), half(w[2]), half(w[3]));
        const half4 g0_hi = half4(half(w[4]), half(w[5]), half(w[6]), half(w[7]));
        decode_8_weights_lane(g_type, g_ptr1, sb, lane, w);
        const half4 g1_lo = half4(half(w[0]), half(w[1]), half(w[2]), half(w[3]));
        const half4 g1_hi = half4(half(w[4]), half(w[5]), half(w[6]), half(w[7]));
        decode_8_weights_lane(u_type, u_ptr0, sb, lane, w);
        const half4 u0_lo = half4(half(w[0]), half(w[1]), half(w[2]), half(w[3]));
        const half4 u0_hi = half4(half(w[4]), half(w[5]), half(w[6]), half(w[7]));
        decode_8_weights_lane(u_type, u_ptr1, sb, lane, w);
        const half4 u1_lo = half4(half(w[0]), half(w[1]), half(w[2]), half(w[3]));
        const half4 u1_hi = half4(half(w[4]), half(w[5]), half(w[6]), half(w[7]));

        for (uint32_t hk = 0; hk < 4u; ++hk) {
            if (lane_grp == hk) {
                threadgroup half4 * dg0 = (threadgroup half4 *)&tg_wg[sg_id * 2u][lane_c8];
                threadgroup half4 * dg1 = (threadgroup half4 *)&tg_wg[sg_id * 2u + 1u][lane_c8];
                threadgroup half4 * du0 = (threadgroup half4 *)&tg_wu[sg_id * 2u][lane_c8];
                threadgroup half4 * du1 = (threadgroup half4 *)&tg_wu[sg_id * 2u + 1u][lane_c8];
                dg0[0] = g0_lo; dg0[1] = g0_hi;
                dg1[0] = g1_lo; dg1[1] = g1_hi;
                du0[0] = u0_lo; du0[1] = u0_hi;
                du1[0] = u1_lo; du1[1] = u1_hi;
            }
            const uint32_t v4_col = (col_base + hk * 64u) >> 2;
            if (x_is_half) {
                #pragma unroll
                for (uint32_t st = 0; st < 4u; ++st) {
                    const uint32_t t = t0 + st * 16u;
                    *(threadgroup half4 *)&tg_x[t][v * 4u] = (t < rem_tok)
                        ? xh4_base[(base_tok + t) * 512u + v4_col + v]
                        : half4(0.0h);
                }
            } else {
                #pragma unroll
                for (uint32_t st = 0; st < 4u; ++st) {
                    const uint32_t t = t0 + st * 16u;
                    const float4 xv = (t < rem_tok)
                        ? x4_base[(base_tok + t) * 512u + v4_col + v]
                        : float4(0.0f);
                    *(threadgroup half4 *)&tg_x[t][v * 4u] = half4(clamp(xv, -65500.0f, 65500.0f));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tok_off < rem_tok) {
                #pragma unroll
                for (uint32_t kk = 0; kk < 64u; kk += 8u) {
                    simdgroup_matrix<half, 8, 8> mx, mw0, mw1;
                    simdgroup_load(mx,  &tg_x[tok_off][kk], 72, ulong2(0, 0), true);
                    simdgroup_load(mw0, &tg_wg[0][kk],      72);
                    simdgroup_load(mw1, &tg_wg[8][kk],      72);
                    simdgroup_multiply_accumulate(acc_g0, mw0, mx, acc_g0);
                    simdgroup_multiply_accumulate(acc_g1, mw1, mx, acc_g1);
                    simdgroup_load(mw0, &tg_wu[0][kk],      72);
                    simdgroup_load(mw1, &tg_wu[8][kk],      72);
                    simdgroup_multiply_accumulate(acc_u0, mw0, mx, acc_u0);
                    simdgroup_multiply_accumulate(acc_u1, mw1, mx, acc_u1);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float * tg_g = (threadgroup float *)&tg_x[0][0]; // 4,096 B
    threadgroup float * tg_u = tg_g + 1024u;                     // 4,096 B -> 8,192 B <= 9,216 B
    simdgroup_store(acc_g0, tg_g + tok_off, 64);
    simdgroup_store(acc_g1, tg_g + 8u * 64u + tok_off, 64);
    simdgroup_store(acc_u0, tg_u + tok_off, 64);
    simdgroup_store(acc_u1, tg_u + 8u * 64u + tok_off, 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t r  = tid & 15u;
    const uint32_t ts = tid >> 4;
    if (row0 + r < inter_sz) {
        #pragma unroll
        for (uint32_t step = 0; step < 4u; ++step) {
            const uint32_t t = ts + step * 16u;
            if (t < rem_tok) {
                const float g = tg_g[r * 64u + t];
                const float u = tg_u[r * 64u + t];
                inter_out[(base_tok + t) * inter_sz + (row0 + r)] = (g / (1.0f + exp(-g))) * u;
            }
        }
    }
}

// Grid: ((hidden_size + 31) / 32 = 64, (n_batch + 63) / 64, 1), Threadgroup: 256 threads (`8` SGs)
// Proven C2 `32x64` `K_TILE=64` Gated Shared Expert Down (`14,080 B` SRAM = `2` TGs/core!)
kernel void qwen4_shexp_down_gated_simd8x8(
    device const uint8_t          * weight_arena [[buffer(0)]],
    device uint8_t                * act_arena    [[buffer(1)]],
    constant ShexpDownGatedParams & p            [[buffer(2)]],
    uint3  tg_pos [[threadgroup_position_in_grid]],
    uint   tid    [[thread_index_in_threadgroup]],
    uint   sg_id  [[simdgroup_index_in_threadgroup]],
    uint   lane   [[thread_index_in_simdgroup]]
) {
    const uint32_t row0     = tg_pos.x * 32u;
    const uint32_t base_tok = tg_pos.y * 64u;
    if (row0 >= p.hidden_size || base_tok >= p.n_batch) return;

    const uint32_t rem_tok    = min(64u, p.n_batch - base_tok);
    const uint32_t d_type     = HAS_FC_A ? FC_TYPE_A : p.down_type;
    const uint32_t row_stride = ggml_row_bytes_metal(d_type, 512u);
    device const uint8_t * w_base  = weight_arena + p.w_down_core_offset;
    device const float4  * x4_base = (device const float4 *)(act_arena + p.inter_byte_offset);
    device const float   * sh_log  = (device const float  *)(act_arena + p.sh_logit_byte_offset);
    device float         * y_out   = (device float        *)(act_arena + p.y_out_byte_offset);

    threadgroup half  tg_w[32][72]; // 4,608 B
    threadgroup half  tg_x[64][72]; // 9,216 B
    threadgroup float tg_gate[64];  //   256 B -> 14,080 B <= 16,384 B

    if (tid < 64u) {
        const float lg = (tid < rem_tok) ? sh_log[base_tok + tid] : 0.0f;
        tg_gate[tid] = 1.0f / (1.0f + exp(-lg));
    }

    device const uint8_t * ptr_r[4];
    #pragma unroll
    for (uint32_t i = 0; i < 4u; ++i) {
        const uint32_t ri = min(row0 + sg_id * 4u + i, p.hidden_size - 1u);
        ptr_r[i] = w_base + uint64_t(ri) * uint64_t(row_stride);
    }

    const uint32_t t0       = tid >> 4;
    const uint32_t v        = tid & 15u;
    const uint32_t lane_grp = lane >> 3;
    const uint32_t lane_c8  = (lane & 7u) * 8u;
    const uint32_t sg_r     = sg_id >> 2;
    const uint32_t sg_c     = sg_id & 3u;
    const uint32_t tok_off  = sg_c * 16u;
    const bool has_c0       = tok_off < rem_tok;
    const bool has_c1       = (tok_off + 8u) < rem_tok;

    simdgroup_matrix<float, 8, 8> acc00(0.0f), acc01(0.0f), acc10(0.0f), acc11(0.0f);
    float w[8];

    for (uint32_t sb = 0; sb < 2u; ++sb) {
        const uint32_t col_base = sb * 256u;
        half4 wr_lo[4], wr_hi[4];
        #pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) {
            decode_8_weights_lane(d_type, ptr_r[i], sb, lane, w);
            wr_lo[i] = half4(half(w[0]), half(w[1]), half(w[2]), half(w[3]));
            wr_hi[i] = half4(half(w[4]), half(w[5]), half(w[6]), half(w[7]));
        }
        for (uint32_t hk = 0; hk < 4u; ++hk) {
            if (lane_grp == hk) {
                #pragma unroll
                for (uint32_t i = 0; i < 4u; ++i) {
                    threadgroup half4 * dst = (threadgroup half4 *)&tg_w[sg_id * 4u + i][lane_c8];
                    dst[0] = wr_lo[i];
                    dst[1] = wr_hi[i];
                }
            }
            const uint32_t v4_col = (col_base + hk * 64u) >> 2;
            #pragma unroll
            for (uint32_t st = 0; st < 4u; ++st) {
                const uint32_t t = t0 + st * 16u;
                const float4 xv = (t < rem_tok)
                    ? x4_base[(base_tok + t) * 128u + v4_col + v]
                    : float4(0.0f);
                *(threadgroup half4 *)&tg_x[t][v * 4u] = half4(clamp(xv, -65500.0f, 65500.0f));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (has_c0) {
                #pragma unroll
                for (uint32_t kk = 0; kk < 64u; kk += 8u) {
                    simdgroup_matrix<half, 8, 8> mw0, mw1, mx;
                    simdgroup_load(mw0, &tg_w[sg_r * 16u][kk],      72);
                    simdgroup_load(mw1, &tg_w[sg_r * 16u + 8u][kk], 72);
                    simdgroup_load(mx,  &tg_x[tok_off][kk],         72, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc00, mw0, mx, acc00);
                    simdgroup_multiply_accumulate(acc10, mw1, mx, acc10);
                    if (has_c1) {
                        simdgroup_load(mx, &tg_x[tok_off + 8u][kk], 72, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(acc01, mw0, mx, acc01);
                        simdgroup_multiply_accumulate(acc11, mw1, mx, acc11);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float * tg_out = (threadgroup float *)&tg_x[0][0];
    simdgroup_store(acc00, tg_out + (sg_r * 16u)      * 64u + tok_off,      64);
    simdgroup_store(acc01, tg_out + (sg_r * 16u)      * 64u + tok_off + 8u, 64);
    simdgroup_store(acc10, tg_out + (sg_r * 16u + 8u) * 64u + tok_off,      64);
    simdgroup_store(acc11, tg_out + (sg_r * 16u + 8u) * 64u + tok_off + 8u, 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t r  = tid & 31u;
    const uint32_t ts = tid >> 5;
    if (row0 + r < p.hidden_size) {
        #pragma unroll
        for (uint32_t step = 0; step < 8u; ++step) {
            const uint32_t t = ts + step * 8u;
            if (t < rem_tok) {
                y_out[(base_tok + t) * p.hidden_size + (row0 + r)] = tg_gate[t] * tg_out[r * 64u + t];
            }
        }
    }
}

