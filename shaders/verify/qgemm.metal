#include "common_dequant.h"

// 3-Tier Hardware-Optimal QGEMM (`0 B` SRAM = 100% Occupancy):
// - `n_out >= 12288` (`qkv_gate`, `49K shortlist`, `248K LM Head`): `NR0 = 4` (`16` rows/TG, `half4` register cache -> `123.8 GB/s`, `3.40 ms` LM Head!)
// - `n_out == 8192`  (`hc_*_up` Hyper-Connections, `attn_q`, `ple_key`): `NR0 = 2` (`8` rows/TG, pure 32-bit `float4` -> `0.0` HC drift!)
// - `n_out <  8192`  (`260..2048` small/med matrices): `NR0 = 1` (`4` rows/TG, pure 32-bit `float4` -> full 14-core TG saturation!)
kernel void qwen4_qgemm_batch_k(
    device const uint8_t * weight_arena [[buffer(0)]],
    device uint8_t       * act_arena    [[buffer(1)]],
    constant QGemmParams & p            [[buffer(2)]],
    uint3  tg_pos   [[threadgroup_position_in_grid]],
    uint   sg_id    [[simdgroup_index_in_threadgroup]],
    uint   lane     [[thread_index_in_simdgroup]]
) {
    // Skip-on-miss applies ONLY to the big LM heads (49K shortlist / 248K vocab) at the end of trunk:
    if ((p.accumulate & 2u) != 0u && p.n_out >= 32768u) {
        device const atomic_uint * first_miss_ptr = (device const atomic_uint *)(act_arena + p.miss_info_byte_offset);
        if (atomic_load_explicit(first_miss_ptr, memory_order_relaxed) != 0xFFFFFFFFu) {
            return;
        }
    }

    const uint32_t nr0 = (p.n_out >= 12288u) ? 4u : ((p.n_out >= 8192u) ? 2u : 1u);
    const uint32_t row0 = (tg_pos.x * 4u + sg_id) * nr0;
    if (row0 >= p.n_out) return;
    const uint32_t rem = min(nr0, p.n_out - row0);

    const uint32_t w_type = HAS_FC_A ? FC_TYPE_A : p.ggml_type;
    const uint32_t row_stride = ggml_row_bytes_metal(w_type, p.n_in);
    device const uint8_t * row_ptr = weight_arena + p.w_byte_offset + uint64_t(row0) * uint64_t(row_stride);
    device const float4 * x4_base = (device const float4 *)(act_arena + p.x_byte_offset);
    device float * y_base = (device float *)(act_arena + p.y_byte_offset);

    const uint32_t n_sb = p.n_in / 256u;
    const uint32_t x_stride4 = p.n_in / 4u;
    float w[8];

    // VGPR-Conserved Single-Pass 32-Lane Coalesced Register Path for `n_batch = 1..4` (`<= 16` FP32 accumulators -> 100% occupancy, 123.8 GB/s!):
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);
    float4 acc2 = float4(0.0f);
    float4 acc3 = float4(0.0f);

        if (rem == 4u) {
            device const uint8_t * r0 = row_ptr;
            device const uint8_t * r1 = r0 + row_stride;
            device const uint8_t * r2 = r1 + row_stride;
            device const uint8_t * r3 = r2 + row_stride;

            for (uint32_t sb = 0; sb < n_sb; ++sb) {
                decode_8_weights_lane(w_type, r0, sb, lane, w);
                const half4 w0_lo = half4(half(w[0]), half(w[1]), half(w[2]), half(w[3]));
                const half4 w0_hi = half4(half(w[4]), half(w[5]), half(w[6]), half(w[7]));

                decode_8_weights_lane(w_type, r1, sb, lane, w);
                const half4 w1_lo = half4(half(w[0]), half(w[1]), half(w[2]), half(w[3]));
                const half4 w1_hi = half4(half(w[4]), half(w[5]), half(w[6]), half(w[7]));

                decode_8_weights_lane(w_type, r2, sb, lane, w);
                const half4 w2_lo = half4(half(w[0]), half(w[1]), half(w[2]), half(w[3]));
                const half4 w2_hi = half4(half(w[4]), half(w[5]), half(w[6]), half(w[7]));

                decode_8_weights_lane(w_type, r3, sb, lane, w);
                const half4 w3_lo = half4(half(w[0]), half(w[1]), half(w[2]), half(w[3]));
                const half4 w3_hi = half4(half(w[4]), half(w[5]), half(w[6]), half(w[7]));

                const uint32_t v4_off = sb * 64u + lane * 2u;
                {
                    const float4 x0 = x4_base[v4_off]; const float4 x1 = x4_base[v4_off + 1u];
                    acc0.x += dot(float4(w0_lo), x0) + dot(float4(w0_hi), x1);
                    acc1.x += dot(float4(w1_lo), x0) + dot(float4(w1_hi), x1);
                    acc2.x += dot(float4(w2_lo), x0) + dot(float4(w2_hi), x1);
                    acc3.x += dot(float4(w3_lo), x0) + dot(float4(w3_hi), x1);
                }
                if (p.n_batch > 1u) {
                    const float4 x0 = x4_base[x_stride4 + v4_off]; const float4 x1 = x4_base[x_stride4 + v4_off + 1u];
                    acc0.y += dot(float4(w0_lo), x0) + dot(float4(w0_hi), x1);
                    acc1.y += dot(float4(w1_lo), x0) + dot(float4(w1_hi), x1);
                    acc2.y += dot(float4(w2_lo), x0) + dot(float4(w2_hi), x1);
                    acc3.y += dot(float4(w3_lo), x0) + dot(float4(w3_hi), x1);
                    if (p.n_batch > 2u) {
                        const float4 x0 = x4_base[2u * x_stride4 + v4_off]; const float4 x1 = x4_base[2u * x_stride4 + v4_off + 1u];
                        acc0.z += dot(float4(w0_lo), x0) + dot(float4(w0_hi), x1);
                        acc1.z += dot(float4(w1_lo), x0) + dot(float4(w1_hi), x1);
                        acc2.z += dot(float4(w2_lo), x0) + dot(float4(w2_hi), x1);
                        acc3.z += dot(float4(w3_lo), x0) + dot(float4(w3_hi), x1);
                        if (p.n_batch > 3u) {
                            const float4 x0 = x4_base[3u * x_stride4 + v4_off]; const float4 x1 = x4_base[3u * x_stride4 + v4_off + 1u];
                            acc0.w += dot(float4(w0_lo), x0) + dot(float4(w0_hi), x1);
                            acc1.w += dot(float4(w1_lo), x0) + dot(float4(w1_hi), x1);
                            acc2.w += dot(float4(w2_lo), x0) + dot(float4(w2_hi), x1);
                            acc3.w += dot(float4(w3_lo), x0) + dot(float4(w3_hi), x1);
                        }
                    }
                }
            }
        } else if (rem == 3u) {
            device const uint8_t * r0 = row_ptr;
            device const uint8_t * r1 = r0 + row_stride;
            device const uint8_t * r2 = r1 + row_stride;

            for (uint32_t sb = 0; sb < n_sb; ++sb) {
                decode_8_weights_lane(w_type, r0, sb, lane, w);
                const half4 w0_lo = half4(half(w[0]), half(w[1]), half(w[2]), half(w[3]));
                const half4 w0_hi = half4(half(w[4]), half(w[5]), half(w[6]), half(w[7]));

                decode_8_weights_lane(w_type, r1, sb, lane, w);
                const half4 w1_lo = half4(half(w[0]), half(w[1]), half(w[2]), half(w[3]));
                const half4 w1_hi = half4(half(w[4]), half(w[5]), half(w[6]), half(w[7]));

                decode_8_weights_lane(w_type, r2, sb, lane, w);
                const half4 w2_lo = half4(half(w[0]), half(w[1]), half(w[2]), half(w[3]));
                const half4 w2_hi = half4(half(w[4]), half(w[5]), half(w[6]), half(w[7]));

                const uint32_t v4_off = sb * 64u + lane * 2u;
                {
                    const float4 x0 = x4_base[v4_off]; const float4 x1 = x4_base[v4_off + 1u];
                    acc0.x += dot(float4(w0_lo), x0) + dot(float4(w0_hi), x1);
                    acc1.x += dot(float4(w1_lo), x0) + dot(float4(w1_hi), x1);
                    acc2.x += dot(float4(w2_lo), x0) + dot(float4(w2_hi), x1);
                }
                if (p.n_batch > 1u) {
                    const float4 x0 = x4_base[x_stride4 + v4_off]; const float4 x1 = x4_base[x_stride4 + v4_off + 1u];
                    acc0.y += dot(float4(w0_lo), x0) + dot(float4(w0_hi), x1);
                    acc1.y += dot(float4(w1_lo), x0) + dot(float4(w1_hi), x1);
                    acc2.y += dot(float4(w2_lo), x0) + dot(float4(w2_hi), x1);
                    if (p.n_batch > 2u) {
                        const float4 x0 = x4_base[2u * x_stride4 + v4_off]; const float4 x1 = x4_base[2u * x_stride4 + v4_off + 1u];
                        acc0.z += dot(float4(w0_lo), x0) + dot(float4(w0_hi), x1);
                        acc1.z += dot(float4(w1_lo), x0) + dot(float4(w1_hi), x1);
                        acc2.z += dot(float4(w2_lo), x0) + dot(float4(w2_hi), x1);
                        if (p.n_batch > 3u) {
                            const float4 x0 = x4_base[3u * x_stride4 + v4_off]; const float4 x1 = x4_base[3u * x_stride4 + v4_off + 1u];
                            acc0.w += dot(float4(w0_lo), x0) + dot(float4(w0_hi), x1);
                            acc1.w += dot(float4(w1_lo), x0) + dot(float4(w1_hi), x1);
                            acc2.w += dot(float4(w2_lo), x0) + dot(float4(w2_hi), x1);
                        }
                    }
                }
            }
        } else if (rem == 2u) {
            device const uint8_t * r0 = row_ptr;
            device const uint8_t * r1 = r0 + row_stride;

            for (uint32_t sb = 0; sb < n_sb; ++sb) {
                decode_8_weights_lane(w_type, r0, sb, lane, w);
                const float4 w0_lo = float4(w[0], w[1], w[2], w[3]);
                const float4 w0_hi = float4(w[4], w[5], w[6], w[7]);

                decode_8_weights_lane(w_type, r1, sb, lane, w);
                const float4 w1_lo = float4(w[0], w[1], w[2], w[3]);
                const float4 w1_hi = float4(w[4], w[5], w[6], w[7]);

                const uint32_t v4_off = sb * 64u + lane * 2u;
                {
                    const float4 x0 = x4_base[v4_off]; const float4 x1 = x4_base[v4_off + 1u];
                    acc0.x += dot(w0_lo, x0) + dot(w0_hi, x1);
                    acc1.x += dot(w1_lo, x0) + dot(w1_hi, x1);
                }
                if (p.n_batch > 1u) {
                    const float4 x0 = x4_base[x_stride4 + v4_off]; const float4 x1 = x4_base[x_stride4 + v4_off + 1u];
                    acc0.y += dot(w0_lo, x0) + dot(w0_hi, x1);
                    acc1.y += dot(w1_lo, x0) + dot(w1_hi, x1);
                    if (p.n_batch > 2u) {
                        const float4 x0 = x4_base[2u * x_stride4 + v4_off]; const float4 x1 = x4_base[2u * x_stride4 + v4_off + 1u];
                        acc0.z += dot(w0_lo, x0) + dot(w0_hi, x1);
                        acc1.z += dot(w1_lo, x0) + dot(w1_hi, x1);
                        if (p.n_batch > 3u) {
                            const float4 x0 = x4_base[3u * x_stride4 + v4_off]; const float4 x1 = x4_base[3u * x_stride4 + v4_off + 1u];
                            acc0.w += dot(w0_lo, x0) + dot(w0_hi, x1);
                            acc1.w += dot(w1_lo, x0) + dot(w1_hi, x1);
                        }
                    }
                }
            }
        } else {
            for (uint32_t sb = 0; sb < n_sb; ++sb) {
                decode_8_weights_lane(w_type, row_ptr, sb, lane, w);
                const float4 wl = float4(w[0], w[1], w[2], w[3]);
                const float4 wh = float4(w[4], w[5], w[6], w[7]);
                const uint32_t v4_off = sb * 64u + lane * 2u;
                acc0.x += dot(wl, x4_base[v4_off]) + dot(wh, x4_base[v4_off + 1u]);
                if (p.n_batch > 1u) {
                    acc0.y += dot(wl, x4_base[x_stride4 + v4_off]) + dot(wh, x4_base[x_stride4 + v4_off + 1u]);
                    if (p.n_batch > 2u) {
                        acc0.z += dot(wl, x4_base[2u * x_stride4 + v4_off]) + dot(wh, x4_base[2u * x_stride4 + v4_off + 1u]);
                        if (p.n_batch > 3u) {
                            acc0.w += dot(wl, x4_base[3u * x_stride4 + v4_off]) + dot(wh, x4_base[3u * x_stride4 + v4_off + 1u]);
                        }
                    }
                }
            }
        }

        float4 tot[4];
        tot[0] = simd_sum(acc0) * p.alpha;
        if (rem > 1u) tot[1] = simd_sum(acc1) * p.alpha;
        if (rem > 2u) tot[2] = simd_sum(acc2) * p.alpha;
        if (rem > 3u) tot[3] = simd_sum(acc3) * p.alpha;

    if (lane == 0u) {
        const bool do_add = ((p.accumulate & 1u) != 0u);
        for (uint32_t r = 0; r < rem; ++r) {
            const uint32_t ri = row0 + r;
            const float4 tl = tot[r];
            if (do_add) {
                y_base[ri] += tl.x;
                if (p.n_batch > 1u) y_base[p.n_out + ri] += tl.y;
                if (p.n_batch > 2u) y_base[2u * p.n_out + ri] += tl.z;
                if (p.n_batch > 3u) y_base[3u * p.n_out + ri] += tl.w;
            } else {
                y_base[ri] = tl.x;
                if (p.n_batch > 1u) y_base[p.n_out + ri] = tl.y;
                if (p.n_batch > 2u) y_base[2u * p.n_out + ri] = tl.z;
                if (p.n_batch > 3u) y_base[3u * p.n_out + ri] = tl.w;
            }
        }
    }
}

// Dedicated VGPR-Conserved `n_batch = 5..8` Core QGEMM (`nr0 <= 2` -> `<= 16` FP32 accumulators -> 100% occupancy!)
kernel void qwen4_qgemm_batch_k8(
    device const uint8_t * weight_arena [[buffer(0)]],
    device uint8_t       * act_arena    [[buffer(1)]],
    constant QGemmParams & p            [[buffer(2)]],
    uint3  tg_pos   [[threadgroup_position_in_grid]],
    uint   sg_id    [[simdgroup_index_in_threadgroup]],
    uint   lane     [[thread_index_in_simdgroup]]
) {
    if ((p.accumulate & 2u) != 0u && p.n_out >= 32768u) {
        device const atomic_uint * first_miss_ptr = (device const atomic_uint *)(act_arena + p.miss_info_byte_offset);
        if (atomic_load_explicit(first_miss_ptr, memory_order_relaxed) != 0xFFFFFFFFu) {
            return;
        }
    }

    const uint32_t nr0 = (p.n_out >= 8192u) ? 2u : 1u;
    const uint32_t row0 = (tg_pos.x * 4u + sg_id) * nr0;
    if (row0 >= p.n_out) return;
    const uint32_t rem = min(nr0, p.n_out - row0);

    const uint32_t w_type = HAS_FC_A ? FC_TYPE_A : p.ggml_type;
    const uint32_t row_stride = ggml_row_bytes_metal(w_type, p.n_in);
    device const uint8_t * row_ptr = weight_arena + p.w_byte_offset + uint64_t(row0) * uint64_t(row_stride);
    device const float4 * x4_base = (device const float4 *)(act_arena + p.x_byte_offset);
    device float * y_base = (device float *)(act_arena + p.y_byte_offset);

    const uint32_t n_sb = p.n_in / 256u;
    const uint32_t x_stride4 = p.n_in / 4u;
    float w[8];

    float4 acc0_lo = float4(0.0f), acc0_hi = float4(0.0f);
    float4 acc1_lo = float4(0.0f), acc1_hi = float4(0.0f);

    if (rem == 2u) {
        device const uint8_t * r0 = row_ptr;
        device const uint8_t * r1 = r0 + row_stride;

        if (p.n_out >= 12288u) {
            // `half4` weight register cache for 49K Shortlist LM Head & 12K QKV -> halves weight VGPRs for full occupancy!
            for (uint32_t sb = 0; sb < n_sb; ++sb) {
                decode_8_weights_lane(w_type, r0, sb, lane, w);
                const half4 w0_lo = half4(half(w[0]), half(w[1]), half(w[2]), half(w[3]));
                const half4 w0_hi = half4(half(w[4]), half(w[5]), half(w[6]), half(w[7]));

                decode_8_weights_lane(w_type, r1, sb, lane, w);
                const half4 w1_lo = half4(half(w[0]), half(w[1]), half(w[2]), half(w[3]));
                const half4 w1_hi = half4(half(w[4]), half(w[5]), half(w[6]), half(w[7]));

                const uint32_t v4_off = sb * 64u + lane * 2u;
                {
                    const float4 x0 = x4_base[v4_off]; const float4 x1 = x4_base[v4_off + 1u];
                    acc0_lo.x += dot(float4(w0_lo), x0) + dot(float4(w0_hi), x1);
                    acc1_lo.x += dot(float4(w1_lo), x0) + dot(float4(w1_hi), x1);
                }
                {
                    const float4 x0 = x4_base[x_stride4 + v4_off]; const float4 x1 = x4_base[x_stride4 + v4_off + 1u];
                    acc0_lo.y += dot(float4(w0_lo), x0) + dot(float4(w0_hi), x1);
                    acc1_lo.y += dot(float4(w1_lo), x0) + dot(float4(w1_hi), x1);
                }
                {
                    const float4 x0 = x4_base[2u * x_stride4 + v4_off]; const float4 x1 = x4_base[2u * x_stride4 + v4_off + 1u];
                    acc0_lo.z += dot(float4(w0_lo), x0) + dot(float4(w0_hi), x1);
                    acc1_lo.z += dot(float4(w1_lo), x0) + dot(float4(w1_hi), x1);
                }
                {
                    const float4 x0 = x4_base[3u * x_stride4 + v4_off]; const float4 x1 = x4_base[3u * x_stride4 + v4_off + 1u];
                    acc0_lo.w += dot(float4(w0_lo), x0) + dot(float4(w0_hi), x1);
                    acc1_lo.w += dot(float4(w1_lo), x0) + dot(float4(w1_hi), x1);
                }
                {
                    const float4 x0 = x4_base[4u * x_stride4 + v4_off]; const float4 x1 = x4_base[4u * x_stride4 + v4_off + 1u];
                    acc0_hi.x += dot(float4(w0_lo), x0) + dot(float4(w0_hi), x1);
                    acc1_hi.x += dot(float4(w1_lo), x0) + dot(float4(w1_hi), x1);
                }
                if (p.n_batch > 5u) {
                    const float4 x0 = x4_base[5u * x_stride4 + v4_off]; const float4 x1 = x4_base[5u * x_stride4 + v4_off + 1u];
                    acc0_hi.y += dot(float4(w0_lo), x0) + dot(float4(w0_hi), x1);
                    acc1_hi.y += dot(float4(w1_lo), x0) + dot(float4(w1_hi), x1);
                    if (p.n_batch > 6u) {
                        const float4 x0 = x4_base[6u * x_stride4 + v4_off]; const float4 x1 = x4_base[6u * x_stride4 + v4_off + 1u];
                        acc0_hi.z += dot(float4(w0_lo), x0) + dot(float4(w0_hi), x1);
                        acc1_hi.z += dot(float4(w1_lo), x0) + dot(float4(w1_hi), x1);
                        if (p.n_batch > 7u) {
                            const float4 x0 = x4_base[7u * x_stride4 + v4_off]; const float4 x1 = x4_base[7u * x_stride4 + v4_off + 1u];
                            acc0_hi.w += dot(float4(w0_lo), x0) + dot(float4(w0_hi), x1);
                            acc1_hi.w += dot(float4(w1_lo), x0) + dot(float4(w1_hi), x1);
                        }
                    }
                }
            }
        } else {
            // Pure FP32 weights for `n_out == 8192` Hyper-Connections (`0.0` HC drift)
            for (uint32_t sb = 0; sb < n_sb; ++sb) {
                decode_8_weights_lane(w_type, r0, sb, lane, w);
                const float4 w0_lo = float4(w[0], w[1], w[2], w[3]);
                const float4 w0_hi = float4(w[4], w[5], w[6], w[7]);

                decode_8_weights_lane(w_type, r1, sb, lane, w);
                const float4 w1_lo = float4(w[0], w[1], w[2], w[3]);
                const float4 w1_hi = float4(w[4], w[5], w[6], w[7]);

                const uint32_t v4_off = sb * 64u + lane * 2u;
                {
                    const float4 x0 = x4_base[v4_off]; const float4 x1 = x4_base[v4_off + 1u];
                    acc0_lo.x += dot(w0_lo, x0) + dot(w0_hi, x1);
                    acc1_lo.x += dot(w1_lo, x0) + dot(w1_hi, x1);
                }
                {
                    const float4 x0 = x4_base[x_stride4 + v4_off]; const float4 x1 = x4_base[x_stride4 + v4_off + 1u];
                    acc0_lo.y += dot(w0_lo, x0) + dot(w0_hi, x1);
                    acc1_lo.y += dot(w1_lo, x0) + dot(w1_hi, x1);
                }
                {
                    const float4 x0 = x4_base[2u * x_stride4 + v4_off]; const float4 x1 = x4_base[2u * x_stride4 + v4_off + 1u];
                    acc0_lo.z += dot(w0_lo, x0) + dot(w0_hi, x1);
                    acc1_lo.z += dot(w1_lo, x0) + dot(w1_hi, x1);
                }
                {
                    const float4 x0 = x4_base[3u * x_stride4 + v4_off]; const float4 x1 = x4_base[3u * x_stride4 + v4_off + 1u];
                    acc0_lo.w += dot(w0_lo, x0) + dot(w0_hi, x1);
                    acc1_lo.w += dot(w1_lo, x0) + dot(w1_hi, x1);
                }
                {
                    const float4 x0 = x4_base[4u * x_stride4 + v4_off]; const float4 x1 = x4_base[4u * x_stride4 + v4_off + 1u];
                    acc0_hi.x += dot(w0_lo, x0) + dot(w0_hi, x1);
                    acc1_hi.x += dot(w1_lo, x0) + dot(w1_hi, x1);
                }
                if (p.n_batch > 5u) {
                    const float4 x0 = x4_base[5u * x_stride4 + v4_off]; const float4 x1 = x4_base[5u * x_stride4 + v4_off + 1u];
                    acc0_hi.y += dot(w0_lo, x0) + dot(w0_hi, x1);
                    acc1_hi.y += dot(w1_lo, x0) + dot(w1_hi, x1);
                    if (p.n_batch > 6u) {
                        const float4 x0 = x4_base[6u * x_stride4 + v4_off]; const float4 x1 = x4_base[6u * x_stride4 + v4_off + 1u];
                        acc0_hi.z += dot(w0_lo, x0) + dot(w0_hi, x1);
                        acc1_hi.z += dot(w1_lo, x0) + dot(w1_hi, x1);
                        if (p.n_batch > 7u) {
                            const float4 x0 = x4_base[7u * x_stride4 + v4_off]; const float4 x1 = x4_base[7u * x_stride4 + v4_off + 1u];
                            acc0_hi.w += dot(w0_lo, x0) + dot(w0_hi, x1);
                            acc1_hi.w += dot(w1_lo, x0) + dot(w1_hi, x1);
                        }
                    }
                }
            }
        }
    } else {
        for (uint32_t sb = 0; sb < n_sb; ++sb) {
            decode_8_weights_lane(w_type, row_ptr, sb, lane, w);
            const float4 wl = float4(w[0], w[1], w[2], w[3]);
            const float4 wh = float4(w[4], w[5], w[6], w[7]);
            const uint32_t v4_off = sb * 64u + lane * 2u;
            acc0_lo.x += dot(wl, x4_base[v4_off]) + dot(wh, x4_base[v4_off + 1u]);
            acc0_lo.y += dot(wl, x4_base[x_stride4 + v4_off]) + dot(wh, x4_base[x_stride4 + v4_off + 1u]);
            acc0_lo.z += dot(wl, x4_base[2u * x_stride4 + v4_off]) + dot(wh, x4_base[2u * x_stride4 + v4_off + 1u]);
            acc0_lo.w += dot(wl, x4_base[3u * x_stride4 + v4_off]) + dot(wh, x4_base[3u * x_stride4 + v4_off + 1u]);
            acc0_hi.x += dot(wl, x4_base[4u * x_stride4 + v4_off]) + dot(wh, x4_base[4u * x_stride4 + v4_off + 1u]);
            if (p.n_batch > 5u) {
                acc0_hi.y += dot(wl, x4_base[5u * x_stride4 + v4_off]) + dot(wh, x4_base[5u * x_stride4 + v4_off + 1u]);
                if (p.n_batch > 6u) {
                    acc0_hi.z += dot(wl, x4_base[6u * x_stride4 + v4_off]) + dot(wh, x4_base[6u * x_stride4 + v4_off + 1u]);
                    if (p.n_batch > 7u) {
                        acc0_hi.w += dot(wl, x4_base[7u * x_stride4 + v4_off]) + dot(wh, x4_base[7u * x_stride4 + v4_off + 1u]);
                    }
                }
            }
        }
    }

    float4 tot_lo[2], tot_hi[2];
    tot_lo[0] = simd_sum(acc0_lo) * p.alpha;
    tot_hi[0] = simd_sum(acc0_hi) * p.alpha;
    if (rem > 1u) {
        tot_lo[1] = simd_sum(acc1_lo) * p.alpha;
        tot_hi[1] = simd_sum(acc1_hi) * p.alpha;
    }

    if (lane == 0u) {
        const bool do_add = ((p.accumulate & 1u) != 0u);
        for (uint32_t r = 0; r < rem; ++r) {
            const uint32_t ri = row0 + r;
            const float4 tl = tot_lo[r];
            const float4 th = tot_hi[r];
            const float vals[8] = {tl.x, tl.y, tl.z, tl.w, th.x, th.y, th.z, th.w};
            if (do_add) {
                for (uint32_t t = 0; t < p.n_batch; ++t) y_base[t * p.n_out + ri] += vals[t];
            } else {
                for (uint32_t t = 0; t < p.n_batch; ++t) y_base[t * p.n_out + ri] = vals[t];
            }
        }
    }
}

// Threadgroup SRAM Tile (`8,320 B` single-buffer = `3` TGs/core, `0` live weight regs, `mx[8]` register cache)
// + Hardware Pure-FP32 `simdgroup_matrix<float, 8, 8>` for `M = 4..8` (Speculative Verify, DFlash2 Block-8, Dense Batching):
// - Zero FP16 quantization error (`cos = 1.0000000`, `max_abs_err ~ 1e-6`) across ALL GGML types including F32/BF16/Q4_K/Q4_1/Q6_K/Q8_0!
// - `PASSES = 1` (`R = 8`, `n_out < 8192`) & `PASSES = 2` (`R = 16`, `n_out >= 8192`): `1.1–1.3x` at M=4, `2.8–5.6x` at M=8!
template <uint32_t PASSES>
inline void qgemm_tile_m8_fp32_impl(
    device const uint8_t * weight_arena,
    device uint8_t       * act_arena,
    constant QGemmParams & p,
    uint3  tg_pos,
    uint   tid,
    uint   sg_id,
    uint   lane,
    threadgroup float (&tg_buf)[8][260]
) {
    if ((p.accumulate & 2u) != 0u && p.n_out >= 32768u) {
        device const atomic_uint * first_miss_ptr = (device const atomic_uint *)(act_arena + p.miss_info_byte_offset);
        if (atomic_load_explicit(first_miss_ptr, memory_order_relaxed) != 0xFFFFFFFFu) {
            return;
        }
    }

    const uint32_t R_TILE = PASSES * 8u;
    const uint32_t row0 = tg_pos.x * R_TILE;
    if (row0 >= p.n_out) return;

    const uint32_t w_type     = HAS_FC_A ? FC_TYPE_A : p.ggml_type;
    const uint32_t row_stride = ggml_row_bytes_metal(w_type, p.n_in);
    const uint32_t x_stride4  = p.n_in >> 2;
    const uint32_t n_sb       = p.n_in / 256u;
    const bool     x_is_half  = ((p.accumulate & 8u) != 0u);

    device const uint8_t * w_arena_base = weight_arena + p.w_byte_offset;
    device const float4  * xf4_base     = (device const float4 *)(act_arena + p.x_byte_offset);
    device const half4   * xh4_base     = (device const half4  *)(act_arena + p.x_byte_offset);
    device float         * y_base       = (device float        *)(act_arena + p.y_byte_offset);

    device const uint8_t * p0[PASSES];
    device const uint8_t * p1[PASSES];
    #pragma unroll
    for (uint32_t pass = 0u; pass < PASSES; ++pass) {
        const uint32_t b = row0 + pass * 8u + sg_id * 2u;
        p0[pass] = w_arena_base + uint64_t(min(b,      p.n_out - 1u)) * uint64_t(row_stride);
        p1[pass] = w_arena_base + uint64_t(min(b + 1u, p.n_out - 1u)) * uint64_t(row_stride);
    }

    const uint32_t t_base = tid >> 6;
    const uint32_t v4     = tid & 63u;
    const uint32_t k0     = sg_id * 64u;

    simdgroup_matrix<float, 8, 8> acc[PASSES];
    #pragma unroll
    for (uint32_t pass = 0u; pass < PASSES; ++pass) {
        acc[pass] = simdgroup_matrix<float, 8, 8>(0.0f);
    }
    float wf[8];

    for (uint32_t sb = 0u; sb < n_sb; ++sb) {
        // 1) Coalesced FP32 X load -> cache SG's 8x64 slice into 8 `simdgroup_matrix<float, 8, 8>` (16 regs!)
        const uint32_t sb_v4 = sb * 64u + v4;
        if (x_is_half) {
            #pragma unroll
            for (uint32_t st = 0u; st < 4u; ++st) {
                const uint32_t t = t_base + st * 2u;
                *(threadgroup float4 *)&tg_buf[t][v4 * 4u] = (t < p.n_batch)
                    ? float4(xh4_base[t * x_stride4 + sb_v4])
                    : float4(0.0f);
            }
        } else {
            #pragma unroll
            for (uint32_t st = 0u; st < 4u; ++st) {
                const uint32_t t = t_base + st * 2u;
                *(threadgroup float4 *)&tg_buf[t][v4 * 4u] = (t < p.n_batch)
                    ? xf4_base[t * x_stride4 + sb_v4]
                    : float4(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<float, 8, 8> mx[8];
        #pragma unroll
        for (uint32_t k_i = 0u; k_i < 8u; ++k_i) {
            simdgroup_load(mx[k_i], &tg_buf[0][k0 + k_i * 8u], 260, ulong2(0, 0), true);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2) Decode 8 rows straight to tg_buf (0 live weight regs!) & run exact FP32 hardware MMAs!
        #pragma unroll
        for (uint32_t pass = 0u; pass < PASSES; ++pass) {
            decode_8_weights_lane(w_type, p0[pass], sb, lane, wf);
            {
                threadgroup float4 * d = (threadgroup float4 *)&tg_buf[sg_id * 2u][lane * 8u];
                d[0] = float4(wf[0], wf[1], wf[2], wf[3]);
                d[1] = float4(wf[4], wf[5], wf[6], wf[7]);
            }
            decode_8_weights_lane(w_type, p1[pass], sb, lane, wf);
            {
                threadgroup float4 * d = (threadgroup float4 *)&tg_buf[sg_id * 2u + 1u][lane * 8u];
                d[0] = float4(wf[0], wf[1], wf[2], wf[3]);
                d[1] = float4(wf[4], wf[5], wf[6], wf[7]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint32_t k_i = 0u; k_i < 8u; ++k_i) {
                simdgroup_matrix<float, 8, 8> mw;
                simdgroup_load(mw, &tg_buf[0][k0 + k_i * 8u], 260);
                simdgroup_multiply_accumulate(acc[pass], mw, mx[k_i], acc[pass]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float * tg_p = &tg_buf[0][0]; // PASSES <= 2 -> <= 2,048 B <= 8,320 B
    #pragma unroll
    for (uint32_t pass = 0u; pass < PASSES; ++pass) {
        simdgroup_store(acc[pass], tg_p + pass * 256u + sg_id * 64u, 8);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool do_add = ((p.accumulate & 1u) != 0u);
    const uint32_t t = tid & 7u;
    if (t < p.n_batch) {
        const uint32_t r = tid >> 3; // 0..15
        if (r < R_TILE && row0 + r < p.n_out) {
            const uint32_t pass = r >> 3;
            const uint32_t loc  = (r & 7u) * 8u + t;
            threadgroup const float * bp = tg_p + pass * 256u;
            const float val = (bp[0u * 64u + loc] + bp[1u * 64u + loc]
                             + bp[2u * 64u + loc] + bp[3u * 64u + loc]) * p.alpha;
            device float * dst = y_base + t * p.n_out + (row0 + r);
            if (do_add) *dst += val; else *dst = val;
        }
    }
}

kernel void qwen4_qgemm_tile_m8_r8_fp32(
    device const uint8_t * weight_arena [[buffer(0)]],
    device uint8_t       * act_arena    [[buffer(1)]],
    constant QGemmParams & p            [[buffer(2)]],
    uint3  tg_pos   [[threadgroup_position_in_grid]],
    uint   tid      [[thread_index_in_threadgroup]],
    uint   sg_id    [[simdgroup_index_in_threadgroup]],
    uint   lane     [[thread_index_in_simdgroup]]
) {
    alignas(16) threadgroup float tg_buf[8][260];
    qgemm_tile_m8_fp32_impl<1u>(weight_arena, act_arena, p, tg_pos, tid, sg_id, lane, tg_buf);
}

kernel void qwen4_qgemm_tile_m8_r16_fp32(
    device const uint8_t * weight_arena [[buffer(0)]],
    device uint8_t       * act_arena    [[buffer(1)]],
    constant QGemmParams & p            [[buffer(2)]],
    uint3  tg_pos   [[threadgroup_position_in_grid]],
    uint   tid      [[thread_index_in_threadgroup]],
    uint   sg_id    [[simdgroup_index_in_threadgroup]],
    uint   lane     [[thread_index_in_simdgroup]]
) {
    alignas(16) threadgroup float tg_buf[8][260];
    qgemm_tile_m8_fp32_impl<2u>(weight_arena, act_arena, p, tg_pos, tid, sg_id, lane, tg_buf);
}

// Threadgroup SRAM Dual-Tile (`tg_w[16][264]` + `tg_x[16][136]` = `12,800 B` -> `2` TGs/core, `0` bank conflicts)
// + 100%-Active Hardware `simdgroup_matrix<half, 8, 8>` (FP32 Acc) for `M = 9..16`:
// - Cuts barriers in half vs `qwen4_qgemm_simd8x8` (`4` vs `8`/sb) and eliminates 75% idle token lanes (`1.38x–1.54x` faster!).
// - `tile_m16_128` (`128` threads, `2x2` `mw x mx` register reuse): wins on `n_out >= 4096` or `n_in < 4096`.
// - `tile_m16_256` (`256` threads, `2` W rows/SG): wins on narrow long-K down-projections (`n_out < 4096 && n_in >= 4096`).
kernel void qwen4_qgemm_tile_m16_128(
    device const uint8_t * weight_arena [[buffer(0)]],
    device uint8_t       * act_arena    [[buffer(1)]],
    constant QGemmParams & p            [[buffer(2)]],
    uint3  tg_pos   [[threadgroup_position_in_grid]],
    uint   tid      [[thread_index_in_threadgroup]],
    uint   sg_id    [[simdgroup_index_in_threadgroup]],
    uint   lane     [[thread_index_in_simdgroup]]
) {
    if ((p.accumulate & 2u) != 0u && p.n_out >= 32768u) {
        device const atomic_uint * first_miss_ptr = (device const atomic_uint *)(act_arena + p.miss_info_byte_offset);
        if (atomic_load_explicit(first_miss_ptr, memory_order_relaxed) != 0xFFFFFFFFu) {
            return;
        }
    }
    const uint32_t row0     = tg_pos.x * 16u;
    const uint32_t base_tok = tg_pos.y * 16u;
    if (row0 >= p.n_out || base_tok >= p.n_batch) return;

    const uint32_t rem_tok    = min(16u, p.n_batch - base_tok);
    const uint32_t w_type     = HAS_FC_A ? FC_TYPE_A : p.ggml_type;
    const uint32_t row_stride = ggml_row_bytes_metal(w_type, p.n_in);
    const uint32_t x_stride4  = p.n_in >> 2;
    const uint32_t n_sb       = p.n_in / 256u;
    const bool     x_is_half  = ((p.accumulate & 8u) != 0u);

    device const uint8_t * wb  = weight_arena + p.w_byte_offset;
    device const float4  * xf4 = (device const float4 *)(act_arena + p.x_byte_offset);
    device const half4   * xh4 = (device const half4  *)(act_arena + p.x_byte_offset);
    device float         * yb  = (device float        *)(act_arena + p.y_byte_offset);

    alignas(16) threadgroup half tg_w[16][264]; // 8,448 B
    alignas(16) threadgroup half tg_x[16][136]; // 4,352 B -> Total = 12,800 B (`2` TGs/core!)

    device const uint8_t * pr[4];
    #pragma unroll
    for (uint32_t ri = 0u; ri < 4u; ++ri) {
        pr[ri] = wb + uint64_t(min(row0 + sg_id * 4u + ri, p.n_out - 1u)) * uint64_t(row_stride);
    }

    const uint32_t t_base = tid >> 5;  // 0..3 (128 / 32)
    const uint32_t v4     = tid & 31u; // 0..31 -> 128 cols
    const uint32_t k0     = sg_id * 32u;

    simdgroup_matrix<float, 8, 8> acc00(0.0f), acc01(0.0f), acc10(0.0f), acc11(0.0f);
    half4 w0, w1;

    for (uint32_t sb = 0u; sb < n_sb; ++sb) {
        #pragma unroll
        for (uint32_t ri = 0u; ri < 4u; ++ri) {
            decode_8_weights_half4(w_type, pr[ri], sb, lane, w0, w1);
            threadgroup half4 * d = (threadgroup half4 *)&tg_w[sg_id * 4u + ri][lane * 8u];
            d[0] = w0;
            d[1] = w1;
        }
        const uint32_t v4_h0 = sb * 64u + v4;
        if (x_is_half) {
            #pragma unroll
            for (uint32_t st = 0u; st < 4u; ++st) {
                const uint32_t t = t_base + st * 4u;
                *(threadgroup half4 *)&tg_x[t][v4 * 4u] = (t < rem_tok)
                    ? xh4[(base_tok + t) * x_stride4 + v4_h0]
                    : half4(0.0h);
            }
        } else {
            #pragma unroll
            for (uint32_t st = 0u; st < 4u; ++st) {
                const uint32_t t = t_base + st * 4u;
                const float4 xv = (t < rem_tok) ? xf4[(base_tok + t) * x_stride4 + v4_h0] : float4(0.0f);
                *(threadgroup half4 *)&tg_x[t][v4 * 4u] = half4(clamp(xv, -65500.0f, 65500.0f));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint32_t ki = 0u; ki < 4u; ++ki) {
            const uint32_t c = k0 + ki * 8u;
            simdgroup_matrix<half, 8, 8> mw0, mw1, mx0, mx1;
            simdgroup_load(mw0, &tg_w[0][c], 264);
            simdgroup_load(mw1, &tg_w[8][c], 264);
            simdgroup_load(mx0, &tg_x[0][c], 136, ulong2(0, 0), true);
            simdgroup_load(mx1, &tg_x[8][c], 136, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc00, mw0, mx0, acc00);
            simdgroup_multiply_accumulate(acc01, mw0, mx1, acc01);
            simdgroup_multiply_accumulate(acc10, mw1, mx0, acc10);
            simdgroup_multiply_accumulate(acc11, mw1, mx1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint32_t v4_h1 = v4_h0 + 32u;
        if (x_is_half) {
            #pragma unroll
            for (uint32_t st = 0u; st < 4u; ++st) {
                const uint32_t t = t_base + st * 4u;
                *(threadgroup half4 *)&tg_x[t][v4 * 4u] = (t < rem_tok)
                    ? xh4[(base_tok + t) * x_stride4 + v4_h1]
                    : half4(0.0h);
            }
        } else {
            #pragma unroll
            for (uint32_t st = 0u; st < 4u; ++st) {
                const uint32_t t = t_base + st * 4u;
                const float4 xv = (t < rem_tok) ? xf4[(base_tok + t) * x_stride4 + v4_h1] : float4(0.0f);
                *(threadgroup half4 *)&tg_x[t][v4 * 4u] = half4(clamp(xv, -65500.0f, 65500.0f));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint32_t ki = 0u; ki < 4u; ++ki) {
            const uint32_t c = k0 + ki * 8u;
            simdgroup_matrix<half, 8, 8> mw0, mw1, mx0, mx1;
            simdgroup_load(mw0, &tg_w[0][128u + c], 264);
            simdgroup_load(mw1, &tg_w[8][128u + c], 264);
            simdgroup_load(mx0, &tg_x[0][c],        136, ulong2(0, 0), true);
            simdgroup_load(mx1, &tg_x[8][c],        136, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc00, mw0, mx0, acc00);
            simdgroup_multiply_accumulate(acc01, mw0, mx1, acc01);
            simdgroup_multiply_accumulate(acc10, mw1, mx0, acc10);
            simdgroup_multiply_accumulate(acc11, mw1, mx1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 4-way K reduction in `tg_w` (`8,448 B >= 4 SGs * 16 * 16 * 4 = 4,096 B`)
    threadgroup float * tp = (threadgroup float *)&tg_w[0][0];
    simdgroup_store(acc00, tp + sg_id * 256u,                  16);
    simdgroup_store(acc01, tp + sg_id * 256u + 8u,             16);
    simdgroup_store(acc10, tp + sg_id * 256u + 8u * 16u,       16);
    simdgroup_store(acc11, tp + sg_id * 256u + 8u * 16u + 8u,  16);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool do_add = ((p.accumulate & 1u) != 0u);
    const uint32_t t  = tid & 15u;
    const uint32_t r0 = tid >> 4; // 0..7
    if (t < rem_tok) {
        #pragma unroll
        for (uint32_t h = 0u; h < 2u; ++h) {
            const uint32_t r = r0 + h * 8u;
            if (row0 + r < p.n_out) {
                const uint32_t loc = r * 16u + t;
                const float val = (tp[loc] + tp[256u + loc] + tp[512u + loc] + tp[768u + loc]) * p.alpha;
                device float * dst = yb + (base_tok + t) * p.n_out + (row0 + r);
                if (do_add) *dst += val; else *dst = val;
            }
        }
    }
}

kernel void qwen4_qgemm_tile_m16_256(
    device const uint8_t * weight_arena [[buffer(0)]],
    device uint8_t       * act_arena    [[buffer(1)]],
    constant QGemmParams & p            [[buffer(2)]],
    uint3  tg_pos   [[threadgroup_position_in_grid]],
    uint   tid      [[thread_index_in_threadgroup]],
    uint   sg_id    [[simdgroup_index_in_threadgroup]],
    uint   lane     [[thread_index_in_simdgroup]]
) {
    if ((p.accumulate & 2u) != 0u && p.n_out >= 32768u) {
        device const atomic_uint * first_miss_ptr = (device const atomic_uint *)(act_arena + p.miss_info_byte_offset);
        if (atomic_load_explicit(first_miss_ptr, memory_order_relaxed) != 0xFFFFFFFFu) {
            return;
        }
    }
    const uint32_t row0     = tg_pos.x * 16u;
    const uint32_t base_tok = tg_pos.y * 16u;
    if (row0 >= p.n_out || base_tok >= p.n_batch) return;

    const uint32_t rem_tok    = min(16u, p.n_batch - base_tok);
    const uint32_t w_type     = HAS_FC_A ? FC_TYPE_A : p.ggml_type;
    const uint32_t row_stride = ggml_row_bytes_metal(w_type, p.n_in);
    const uint32_t x_stride4  = p.n_in >> 2;
    const uint32_t n_sb       = p.n_in / 256u;
    const bool     x_is_half  = ((p.accumulate & 8u) != 0u);

    device const uint8_t * wb  = weight_arena + p.w_byte_offset;
    device const float4  * xf4 = (device const float4 *)(act_arena + p.x_byte_offset);
    device const half4   * xh4 = (device const half4  *)(act_arena + p.x_byte_offset);
    device float         * yb  = (device float        *)(act_arena + p.y_byte_offset);

    alignas(16) threadgroup half tg_w[16][264]; // 8,448 B
    alignas(16) threadgroup half tg_x[16][136]; // 4,352 B -> Total = 12,800 B (`2` TGs/core = `512` threads/core!)

    device const uint8_t * p0 = wb + uint64_t(min(row0 + sg_id * 2u,      p.n_out - 1u)) * uint64_t(row_stride);
    device const uint8_t * p1 = wb + uint64_t(min(row0 + sg_id * 2u + 1u, p.n_out - 1u)) * uint64_t(row_stride);

    const uint32_t sg_r = sg_id >> 2;        // 0..1 -> rows 0..7, 8..15
    const uint32_t sg_c = (sg_id >> 1) & 1u; // 0..1 -> tok  0..7, 8..15
    const uint32_t sg_k = sg_id & 1u;        // 0..1 -> col  0..63, 64..127
    const uint32_t t_lo = tid >> 5;          // 0..7 (256 / 32)
    const uint32_t v4   = tid & 31u;         // 0..31 -> 128 cols

    simdgroup_matrix<float, 8, 8> acc(0.0f);
    half4 w0, w1;

    for (uint32_t sb = 0u; sb < n_sb; ++sb) {
        decode_8_weights_half4(w_type, p0, sb, lane, w0, w1);
        {
            threadgroup half4 * d = (threadgroup half4 *)&tg_w[sg_id * 2u][lane * 8u];
            d[0] = w0;
            d[1] = w1;
        }
        decode_8_weights_half4(w_type, p1, sb, lane, w0, w1);
        {
            threadgroup half4 * d = (threadgroup half4 *)&tg_w[sg_id * 2u + 1u][lane * 8u];
            d[0] = w0;
            d[1] = w1;
        }

        const uint32_t v4_h0 = sb * 64u + v4;
        const uint32_t t_hi  = t_lo + 8u;
        if (x_is_half) {
            *(threadgroup half4 *)&tg_x[t_lo][v4 * 4u] = (t_lo < rem_tok) ? xh4[(base_tok + t_lo) * x_stride4 + v4_h0] : half4(0.0h);
            *(threadgroup half4 *)&tg_x[t_hi][v4 * 4u] = (t_hi < rem_tok) ? xh4[(base_tok + t_hi) * x_stride4 + v4_h0] : half4(0.0h);
        } else {
            const float4 x0 = (t_lo < rem_tok) ? xf4[(base_tok + t_lo) * x_stride4 + v4_h0] : float4(0.0f);
            const float4 x1 = (t_hi < rem_tok) ? xf4[(base_tok + t_hi) * x_stride4 + v4_h0] : float4(0.0f);
            *(threadgroup half4 *)&tg_x[t_lo][v4 * 4u] = half4(clamp(x0, -65500.0f, 65500.0f));
            *(threadgroup half4 *)&tg_x[t_hi][v4 * 4u] = half4(clamp(x1, -65500.0f, 65500.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint32_t ki = 0u; ki < 8u; ++ki) {
            const uint32_t col = sg_k * 64u + ki * 8u;
            simdgroup_matrix<half, 8, 8> mw, mx;
            simdgroup_load(mw, &tg_w[sg_r * 8u][col], 264);
            simdgroup_load(mx, &tg_x[sg_c * 8u][col], 136, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, mw, mx, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint32_t v4_h1 = v4_h0 + 32u;
        if (x_is_half) {
            *(threadgroup half4 *)&tg_x[t_lo][v4 * 4u] = (t_lo < rem_tok) ? xh4[(base_tok + t_lo) * x_stride4 + v4_h1] : half4(0.0h);
            *(threadgroup half4 *)&tg_x[t_hi][v4 * 4u] = (t_hi < rem_tok) ? xh4[(base_tok + t_hi) * x_stride4 + v4_h1] : half4(0.0h);
        } else {
            const float4 x0 = (t_lo < rem_tok) ? xf4[(base_tok + t_lo) * x_stride4 + v4_h1] : float4(0.0f);
            const float4 x1 = (t_hi < rem_tok) ? xf4[(base_tok + t_hi) * x_stride4 + v4_h1] : float4(0.0f);
            *(threadgroup half4 *)&tg_x[t_lo][v4 * 4u] = half4(clamp(x0, -65500.0f, 65500.0f));
            *(threadgroup half4 *)&tg_x[t_hi][v4 * 4u] = half4(clamp(x1, -65500.0f, 65500.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint32_t ki = 0u; ki < 8u; ++ki) {
            const uint32_t col = sg_k * 64u + ki * 8u;
            simdgroup_matrix<half, 8, 8> mw, mx;
            simdgroup_load(mw, &tg_w[sg_r * 8u][128u + col], 264);
            simdgroup_load(mx, &tg_x[sg_c * 8u][col],        136, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, mw, mx, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 2-way K reduction in `tg_w` (`8,448 B >= 2 * 16 * 16 * 4 = 2,048 B`)
    threadgroup float * tp = (threadgroup float *)&tg_w[0][0];
    simdgroup_store(acc, tp + sg_k * 256u + (sg_r * 8u) * 16u + (sg_c * 8u), 16);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool do_add = ((p.accumulate & 1u) != 0u);
    const uint32_t r  = tid >> 4; // 0..15
    const uint32_t t  = tid & 15u;
    if (t < rem_tok && (row0 + r) < p.n_out) {
        const uint32_t loc = r * 16u + t;
        const float val = (tp[loc] + tp[256u + loc]) * p.alpha;
        device float * dst = yb + (base_tok + t) * p.n_out + (row0 + r);
        if (do_add) *dst += val; else *dst = val;
    }
}

// B4+B5: Proven Peak-Coalesced `16x64` (`tg_w[16][264]`, `0` live W regs, `2` TGs/core!) Core QGEMM (`n_batch >= 17`!)
kernel void qwen4_qgemm_simd8x8(
    device const uint8_t * weight_arena [[buffer(0)]],
    device uint8_t       * act_arena    [[buffer(1)]],
    constant QGemmParams & p            [[buffer(2)]],
    uint3  tg_pos   [[threadgroup_position_in_grid]],
    uint   tid      [[thread_index_in_threadgroup]],
    uint   sg_id    [[simdgroup_index_in_threadgroup]],
    uint   lane     [[thread_index_in_simdgroup]]
) {
    if ((p.accumulate & 2u) != 0u && p.n_out >= 32768u) {
        device const atomic_uint * first_miss_ptr = (device const atomic_uint *)(act_arena + p.miss_info_byte_offset);
        if (atomic_load_explicit(first_miss_ptr, memory_order_relaxed) != 0xFFFFFFFFu) {
            return;
        }
    }
    const uint32_t row0     = tg_pos.x * 16u;
    const uint32_t base_tok = tg_pos.y * 64u;
    if (row0 >= p.n_out || base_tok >= p.n_batch) return;

    const uint32_t rem_tok    = min(64u, p.n_batch - base_tok);
    const uint32_t w_type     = HAS_FC_A ? FC_TYPE_A : p.ggml_type;
    const uint32_t row_stride = ggml_row_bytes_metal(w_type, p.n_in);
    const uint32_t x_stride4  = p.n_in >> 2;
    device const uint8_t * w_arena_base = weight_arena + p.w_byte_offset;
    device const float4  * x4_base      = (device const float4 *)(act_arena + p.x_byte_offset);
    device float         * y_base       = (device float *)(act_arena + p.y_byte_offset);

    threadgroup half tg_w[16][264]; // 8,448 B
    threadgroup half tg_x[64][40];  // 5,120 B -> Total = 13,568 B <= 16,384 B (`2` TGs/core!)

    const uint32_t my_r0 = min(row0 + sg_id * 2u, p.n_out - 1u);
    const uint32_t my_r1 = min(row0 + sg_id * 2u + 1u, p.n_out - 1u);
    device const uint8_t * ptr_r0 = w_arena_base + uint64_t(my_r0) * uint64_t(row_stride);
    device const uint8_t * ptr_r1 = w_arena_base + uint64_t(my_r1) * uint64_t(row_stride);

    const uint32_t n_sb = p.n_in / 256u;
    half4 w0, w1;

    if (rem_tok > 32u) {
        simdgroup_matrix<float, 8, 8> acc0(0.0f), acc1(0.0f);
        const uint32_t tok_off = sg_id * 8u;
        const uint32_t t_lo    = tid >> 3;
        const uint32_t v       = tid & 7u;

        for (uint32_t sb = 0; sb < n_sb; ++sb) {
            const uint32_t col_base = sb * 256u;
            decode_8_weights_half4(w_type, ptr_r0, sb, lane, w0, w1);
            {
                threadgroup half4 * dst0 = (threadgroup half4 *)&tg_w[sg_id * 2u][lane * 8u];
                dst0[0] = w0;
                dst0[1] = w1;
            }
            decode_8_weights_half4(w_type, ptr_r1, sb, lane, w0, w1);
            {
                threadgroup half4 * dst1 = (threadgroup half4 *)&tg_w[sg_id * 2u + 1u][lane * 8u];
                dst1[0] = w0;
                dst1[1] = w1;
            }

            for (uint32_t hk = 0; hk < 8u; ++hk) {
                const uint32_t hk_col = hk * 32u;
                const uint32_t v4_col = (col_base + hk_col) >> 2;
                const float4 xv0 = x4_base[(base_tok + t_lo) * x_stride4 + v4_col + v];
                *(threadgroup half4 *)&tg_x[t_lo][v * 4u] = half4(clamp(xv0, -65500.0f, 65500.0f));
                const uint32_t t_hi = t_lo + 32u;
                const float4 xv1 = (t_hi < rem_tok)
                    ? x4_base[(base_tok + t_hi) * x_stride4 + v4_col + v]
                    : float4(0.0f);
                *(threadgroup half4 *)&tg_x[t_hi][v * 4u] = half4(clamp(xv1, -65500.0f, 65500.0f));
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (tok_off < rem_tok) {
                    #pragma unroll
                    for (uint32_t kk = 0; kk < 32u; kk += 8u) {
                        simdgroup_matrix<half, 8, 8> mat_x, mat_w0, mat_w1;
                        simdgroup_load(mat_x,  &tg_x[tok_off][kk],     40, ulong2(0, 0), true);
                        simdgroup_load(mat_w0, &tg_w[0][hk_col + kk], 264);
                        simdgroup_load(mat_w1, &tg_w[8][hk_col + kk], 264);
                        simdgroup_multiply_accumulate(acc0, mat_w0, mat_x, acc0);
                        simdgroup_multiply_accumulate(acc1, mat_w1, mat_x, acc1);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        threadgroup float * tg_out = (threadgroup float *)&tg_w[0][0];
        simdgroup_store(acc0, tg_out + tok_off, 64);
        simdgroup_store(acc1, tg_out + 8u * 64u + tok_off, 64);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool do_add = ((p.accumulate & 1u) != 0u);
        const uint32_t r  = tid & 15u;
        const uint32_t ts = tid >> 4;
        if (row0 + r < p.n_out) {
            #pragma unroll
            for (uint32_t step = 0; step < 4u; ++step) {
                const uint32_t t = ts + step * 16u;
                if (t < rem_tok) {
                    const float val = tg_out[r * 64u + t] * p.alpha;
                    device float * dst = y_base + (base_tok + t) * p.n_out + (row0 + r);
                    if (do_add) *dst += val; else *dst = val;
                }
            }
        }
    } else {
        simdgroup_matrix<float, 8, 8> acc0(0.0f);
        const uint32_t sg_r    = sg_id >> 2;
        const uint32_t sg_c    = sg_id & 3u;
        const uint32_t tok_off = sg_c * 8u;
        const uint32_t t_lo    = tid >> 4;
        const uint32_t v       = tid & 15u;
        threadgroup half * tg_x32 = &tg_x[0][0];

        for (uint32_t sb = 0; sb < n_sb; ++sb) {
            const uint32_t col_base = sb * 256u;
            decode_8_weights_half4(w_type, ptr_r0, sb, lane, w0, w1);
            {
                threadgroup half4 * dst0 = (threadgroup half4 *)&tg_w[sg_id * 2u][lane * 8u];
                dst0[0] = w0;
                dst0[1] = w1;
            }
            decode_8_weights_half4(w_type, ptr_r1, sb, lane, w0, w1);
            {
                threadgroup half4 * dst1 = (threadgroup half4 *)&tg_w[sg_id * 2u + 1u][lane * 8u];
                dst1[0] = w0;
                dst1[1] = w1;
            }

            for (uint32_t hk = 0; hk < 4u; ++hk) {
                const uint32_t hk_col = hk * 64u;
                const uint32_t v4_col = (col_base + hk_col) >> 2;
                const float4 xv0 = (t_lo < rem_tok)
                    ? x4_base[(base_tok + t_lo) * x_stride4 + v4_col + v]
                    : float4(0.0f);
                *(threadgroup half4 *)(tg_x32 + t_lo * 72u + v * 4u) = half4(clamp(xv0, -65500.0f, 65500.0f));
                const uint32_t t_hi = t_lo + 16u;
                const float4 xv1 = (t_hi < rem_tok)
                    ? x4_base[(base_tok + t_hi) * x_stride4 + v4_col + v]
                    : float4(0.0f);
                *(threadgroup half4 *)(tg_x32 + t_hi * 72u + v * 4u) = half4(clamp(xv1, -65500.0f, 65500.0f));
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (tok_off < rem_tok) {
                    #pragma unroll
                    for (uint32_t kk = 0; kk < 64u; kk += 8u) {
                        simdgroup_matrix<half, 8, 8> mat_x, mat_w;
                        simdgroup_load(mat_x, tg_x32 + tok_off * 72u + kk, 72, ulong2(0, 0), true);
                        simdgroup_load(mat_w, &tg_w[sg_r * 8u][hk_col + kk], 264);
                        simdgroup_multiply_accumulate(acc0, mat_w, mat_x, acc0);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        threadgroup float * tg_out = (threadgroup float *)&tg_w[0][0];
        simdgroup_store(acc0, tg_out + (sg_r * 8u) * 32u + tok_off, 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool do_add = ((p.accumulate & 1u) != 0u);
        const uint32_t r  = tid & 15u;
        const uint32_t ts = tid >> 4;
        if (row0 + r < p.n_out) {
            #pragma unroll
            for (uint32_t step = 0; step < 2u; ++step) {
                const uint32_t t = ts + step * 16u;
                if (t < rem_tok) {
                    const float val = tg_out[r * 32u + t] * p.alpha;
                    device float * dst = y_base + (base_tok + t) * p.n_out + (row0 + r);
                    if (do_add) *dst += val; else *dst = val;
                }
            }
        }
    }
}

// ============================================================================
// C9: Fast `float4 -> half4` Row Converter + Steel `32x64` (`K_TILE=64`) QGEMM
// - `2x` fewer threadgroups, `2x` fewer barriers, `2x` less X DRAM traffic, `2x`
//   higher ALU/SRAM ratio (`2x2` = `4` `8x8` tiles/SG), `13,824 B <= 16 KiB` SRAM!
// - Supports Exact FP32 (`USE_FP16_ACC = false`) & Turbo FP16 (`USE_FP16_ACC = true`)
//   plus direct `half4` input X (`p.accumulate & 8u`)!
// ============================================================================


kernel void qwen4_convert_f32_to_half4(
    device uint8_t             * act_arena [[buffer(0)]],
    constant ConvertHalfParams & p         [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.n_vec4) return;
    const float4 xv = ((device const float4 *)(act_arena + p.src_byte_offset))[gid];
    ((device half4 *)(act_arena + p.dst_byte_offset))[gid] = half4(clamp(xv, -65500.0f, 65500.0f));
}

template <typename AccT>
inline void qgemm_steel_32x64_impl(
    device const uint8_t * weight_arena,
    device uint8_t       * act_arena,
    constant QGemmParams & p,
    uint3  tg_pos,
    uint   tid,
    uint   sg_id,
    uint   lane,
    threadgroup half (&tg_w)[32][72],
    threadgroup half (&tg_x)[64][72]
) {
    const uint32_t row0     = tg_pos.x * 32u;
    const uint32_t tok_tile = (p.n_batch >= 65u) ? 128u : 64u;
    const uint32_t base_tok = tg_pos.y * tok_tile;
    if (base_tok >= p.n_batch) return;
    const uint32_t rem_tok  = min(tok_tile, p.n_batch - base_tok);
    const uint32_t w_type   = HAS_FC_A ? FC_TYPE_A : p.ggml_type;
    const uint32_t row_stride = ggml_row_bytes_metal(w_type, p.n_in);
    const uint32_t x_stride4  = p.n_in >> 2;
    const bool x_is_half      = ((p.accumulate & 8u) != 0u);

    device const uint8_t * w_arena_base = weight_arena + p.w_byte_offset;
    device const float4  * xf4_base     = (device const float4 *)(act_arena + p.x_byte_offset);
    device const half4   * xh4_base     = (device const half4  *)(act_arena + p.x_byte_offset);
    device float         * y_base       = (device float        *)(act_arena + p.y_byte_offset);

    device const uint8_t * w_ptr[4];
    #pragma unroll
    for (uint32_t i = 0; i < 4u; ++i) {
        const uint32_t ri = min(row0 + sg_id * 4u + i, p.n_out - 1u);
        w_ptr[i] = w_arena_base + uint64_t(ri) * uint64_t(row_stride);
    }

    const uint32_t n_sb     = p.n_in / 256u;
    const uint32_t t0       = tid >> 4;
    const uint32_t v        = tid & 15u;
    const uint32_t lane_grp = lane >> 3;
    const uint32_t lane_c8  = (lane & 7u) * 8u;

    const uint32_t sg_r    = sg_id >> 2; // 0..1 (`16` rows per SG)
    const uint32_t sg_c    = sg_id & 3u; // 0..3 (`16` toks per SG)
    const uint32_t tok_off = sg_c * 16u;
    const bool do_add      = ((p.accumulate & 1u) != 0u);

    // Phase C12: 128-Token Shared-Decode fast path (`2x` fewer weight reads & `2x` fewer dequants!)
    if (rem_tok > 64u) {
        const uint32_t rem_b = rem_tok - 64u;
        const bool has_b0    = tok_off < rem_b;
        const bool has_b1    = (tok_off + 8u) < rem_b;
        simdgroup_matrix<AccT, 8, 8> a00(AccT(0)), a01(AccT(0)), a10(AccT(0)), a11(AccT(0));
        simdgroup_matrix<AccT, 8, 8> b00(AccT(0)), b01(AccT(0)), b10(AccT(0)), b11(AccT(0));

        for (uint32_t sb = 0; sb < n_sb; ++sb) {
            const uint32_t col_base = sb * 256u;
            half4 wr_lo[4], wr_hi[4];
            #pragma unroll
            for (uint32_t i = 0; i < 4u; ++i) {
                decode_8_weights_half4(w_type, w_ptr[i], sb, lane, wr_lo[i], wr_hi[i]);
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
                if (x_is_half) {
                    #pragma unroll
                    for (uint32_t st = 0; st < 4u; ++st) {
                        const uint32_t t = t0 + st * 16u;
                        *(threadgroup half4 *)&tg_x[t][v * 4u] = xh4_base[(base_tok + t) * x_stride4 + v4_col + v];
                    }
                } else {
                    #pragma unroll
                    for (uint32_t st = 0; st < 4u; ++st) {
                        const uint32_t t = t0 + st * 16u;
                        const float4 xv = xf4_base[(base_tok + t) * x_stride4 + v4_col + v];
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

                // Pass B (`tokens 64..rem_tok-1`) — REUSES `tg_w` ALREADY IN SRAM!
                if (x_is_half) {
                    #pragma unroll
                    for (uint32_t st = 0; st < 4u; ++st) {
                        const uint32_t t = t0 + st * 16u;
                        *(threadgroup half4 *)&tg_x[t][v * 4u] = (t < rem_b)
                            ? xh4_base[(base_tok + 64u + t) * x_stride4 + v4_col + v]
                            : half4(0.0h);
                    }
                } else {
                    #pragma unroll
                    for (uint32_t st = 0; st < 4u; ++st) {
                        const uint32_t t = t0 + st * 16u;
                        const float4 xv = (t < rem_b)
                            ? xf4_base[(base_tok + 64u + t) * x_stride4 + v4_col + v]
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

        threadgroup AccT * tg_out = (threadgroup AccT *)&tg_x[0][0];
        const uint32_t r  = tid & 31u;
        const uint32_t ts = tid >> 5;

        simdgroup_store(a00, tg_out + (sg_r * 16u)      * 64u + tok_off,      64);
        simdgroup_store(a01, tg_out + (sg_r * 16u)      * 64u + tok_off + 8u, 64);
        simdgroup_store(a10, tg_out + (sg_r * 16u + 8u) * 64u + tok_off,      64);
        simdgroup_store(a11, tg_out + (sg_r * 16u + 8u) * 64u + tok_off + 8u, 64);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (row0 + r < p.n_out) {
            #pragma unroll
            for (uint32_t step = 0; step < 8u; ++step) {
                const uint32_t t = ts + step * 8u;
                const float val = float(tg_out[r * 64u + t]) * p.alpha;
                device float * dst = y_base + (base_tok + t) * p.n_out + (row0 + r);
                if (do_add) *dst += val; else *dst = val;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_store(b00, tg_out + (sg_r * 16u)      * 64u + tok_off,      64);
        simdgroup_store(b01, tg_out + (sg_r * 16u)      * 64u + tok_off + 8u, 64);
        simdgroup_store(b10, tg_out + (sg_r * 16u + 8u) * 64u + tok_off,      64);
        simdgroup_store(b11, tg_out + (sg_r * 16u + 8u) * 64u + tok_off + 8u, 64);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (row0 + r < p.n_out) {
            #pragma unroll
            for (uint32_t step = 0; step < 8u; ++step) {
                const uint32_t t = ts + step * 8u;
                if (t < rem_b) {
                    const float val = float(tg_out[r * 64u + t]) * p.alpha;
                    device float * dst = y_base + (base_tok + 64u + t) * p.n_out + (row0 + r);
                    if (do_add) *dst += val; else *dst = val;
                }
            }
        }
        return;
    }

    const bool has_c0      = tok_off < rem_tok;
    const bool has_c1      = (tok_off + 8u) < rem_tok;

    simdgroup_matrix<AccT, 8, 8> acc00(AccT(0)), acc01(AccT(0));
    simdgroup_matrix<AccT, 8, 8> acc10(AccT(0)), acc11(AccT(0));

    for (uint32_t sb = 0; sb < n_sb; ++sb) {
        const uint32_t col_base = sb * 256u;
        half4 wr_lo[4], wr_hi[4];
        #pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) {
            decode_8_weights_half4(w_type, w_ptr[i], sb, lane, wr_lo[i], wr_hi[i]);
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
            if (x_is_half) {
                #pragma unroll
                for (uint32_t st = 0; st < 4u; ++st) {
                    const uint32_t t = t0 + st * 16u;
                    *(threadgroup half4 *)&tg_x[t][v * 4u] = (t < rem_tok)
                        ? xh4_base[(base_tok + t) * x_stride4 + v4_col + v]
                        : half4(0.0h);
                }
            } else {
                #pragma unroll
                for (uint32_t st = 0; st < 4u; ++st) {
                    const uint32_t t = t0 + st * 16u;
                    const float4 xv = (t < rem_tok)
                        ? xf4_base[(base_tok + t) * x_stride4 + v4_col + v]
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

    threadgroup AccT * tg_out = (threadgroup AccT *)&tg_x[0][0];
    simdgroup_store(acc00, tg_out + (sg_r * 16u)      * 64u + tok_off,      64);
    simdgroup_store(acc01, tg_out + (sg_r * 16u)      * 64u + tok_off + 8u, 64);
    simdgroup_store(acc10, tg_out + (sg_r * 16u + 8u) * 64u + tok_off,      64);
    simdgroup_store(acc11, tg_out + (sg_r * 16u + 8u) * 64u + tok_off + 8u, 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t r  = tid & 31u;
    const uint32_t ts = tid >> 5;
    if (row0 + r < p.n_out) {
        #pragma unroll
        for (uint32_t step = 0; step < 8u; ++step) {
            const uint32_t t = ts + step * 8u;
            if (t < rem_tok) {
                const float val = float(tg_out[r * 64u + t]) * p.alpha;
                device float * dst = y_base + (base_tok + t) * p.n_out + (row0 + r);
                if (do_add) *dst += val; else *dst = val;
            }
        }
    }
}

kernel void qwen4_qgemm_steel_32x64(
    device const uint8_t * weight_arena [[buffer(0)]],
    device uint8_t       * act_arena    [[buffer(1)]],
    constant QGemmParams & p            [[buffer(2)]],
    uint3  tg_pos   [[threadgroup_position_in_grid]],
    uint   tid      [[thread_index_in_threadgroup]],
    uint   sg_id    [[simdgroup_index_in_threadgroup]],
    uint   lane     [[thread_index_in_simdgroup]]
) {
    if ((p.accumulate & 2u) != 0u && p.n_out >= 32768u) {
        device const atomic_uint * first_miss_ptr = (device const atomic_uint *)(act_arena + p.miss_info_byte_offset);
        if (atomic_load_explicit(first_miss_ptr, memory_order_relaxed) != 0xFFFFFFFFu) {
            return;
        }
    }
    if (tg_pos.x * 32u >= p.n_out) return;

    alignas(16) threadgroup half tg_w[32][72]; // 4,608 B
    alignas(16) threadgroup half tg_x[64][72]; // 9,216 B -> Total = 13,824 B <= 16,384 B (`2` TGs/core!)

    if (USE_FP16_ACC) {
        qgemm_steel_32x64_impl<half>(weight_arena, act_arena, p, tg_pos, tid, sg_id, lane, tg_w, tg_x);
    } else {
        qgemm_steel_32x64_impl<float>(weight_arena, act_arena, p, tg_pos, tid, sg_id, lane, tg_w, tg_x);
    }
}

// Phase C12b: Ultra-Dense `64x128` `K_TILE=32` Direct `Q8_0` Hardware Steel QGEMM (`9,216 B` SRAM = `3` TGs/core!)
// - Covers ALL core `Q8_0` prefill projections (`qkv_gate`, `ssm_out`, `attn_q/k/v/o`, `idx_q/k`, `router_inp`, `ple_k/v`)!
// - `2x` fewer `X` DRAM reads (`64` rows/TG vs `32`), `2x` fewer `W` reads (`128`-tok shared decode),
//   `1.33` MMA/SRAM-load (`6` loads -> `8` FP32 MMAs!), `1` direct `block_q8_0` load/thread (`0` `hk` register shuffle),
//   and **100% FP32 accumulation (`cos = 1.0000000`)**!
// Grid: (n_out / 64, ceil(n_batch / (n_batch >= 65 ? 128 : 64)), 1) @ 256 threads (`8` SGs: `4` row-groups x `2` col-groups)
kernel void qwen4_qgemm_steel_64x128_q8_0(
    device const uint8_t * weight_arena [[buffer(0)]],
    device uint8_t       * act_arena    [[buffer(1)]],
    constant QGemmParams & p            [[buffer(2)]],
    uint3  tg_pos   [[threadgroup_position_in_grid]],
    uint   tid      [[thread_index_in_threadgroup]],
    uint   sg_id    [[simdgroup_index_in_threadgroup]],
    uint   lane     [[thread_index_in_simdgroup]]
) {
    (void)lane;
    const uint32_t row0     = tg_pos.x * 64u;
    const uint32_t tok_tile = (p.n_batch >= 65u) ? 128u : 64u;
    const uint32_t base_tok = tg_pos.y * tok_tile;
    if (row0 >= p.n_out || base_tok >= p.n_batch) return;

    const uint32_t rem_tok    = min(tok_tile, p.n_batch - base_tok);
    const uint32_t n_blk      = p.n_in >> 5;   // number of 32-elem Q8_0 blocks per row
    const uint32_t row_stride = n_blk * 34u;
    const uint32_t x_stride4  = p.n_in >> 2;
    const bool x_is_half      = ((p.accumulate & 8u) != 0u);
    const bool do_add         = ((p.accumulate & 1u) != 0u);

    const uint32_t row_l = tid >> 2; // 0..63
    const uint32_t q_sub = tid & 3u; // 0..3 (8 elems per thread)
    device const block_q8_0 * w_row_ptr = (device const block_q8_0 *)(
        weight_arena + p.w_byte_offset + uint64_t(row0 + row_l) * uint64_t(row_stride)
    );
    device const float4 * xf4_base = (device const float4 *)(act_arena + p.x_byte_offset);
    device const half4  * xh4_base = (device const half4  *)(act_arena + p.x_byte_offset);
    device float        * y_base   = (device float        *)(act_arena + p.y_byte_offset);

    // Total SRAM = `4,608 + 4,608 = 9,216 B <= 10,922 B` -> `3` TGs/core = `768` threads/core!
    alignas(16) threadgroup half tg_w[64][36];
    alignas(16) threadgroup half tg_x[64][36];

    const uint32_t sg_r    = sg_id >> 1; // 0..3 (`16` rows per SG)
    const uint32_t sg_c    = sg_id & 1u; // 0..1 (`32` toks per SG)
    const uint32_t tok_off = sg_c * 32u;

    if (rem_tok > 64u) {
        const uint32_t rem_b = rem_tok - 64u;
        const bool has_b0 = tok_off < rem_b;
        const bool has_b1 = (tok_off +  8u) < rem_b;
        const bool has_b2 = (tok_off + 16u) < rem_b;
        const bool has_b3 = (tok_off + 24u) < rem_b;

        simdgroup_matrix<float, 8, 8> a00(0.0f), a01(0.0f), a02(0.0f), a03(0.0f);
        simdgroup_matrix<float, 8, 8> a10(0.0f), a11(0.0f), a12(0.0f), a13(0.0f);
        simdgroup_matrix<float, 8, 8> b00(0.0f), b01(0.0f), b02(0.0f), b03(0.0f);
        simdgroup_matrix<float, 8, 8> b10(0.0f), b11(0.0f), b12(0.0f), b13(0.0f);

        for (uint32_t kb = 0u; kb < n_blk; ++kb) {
            // 1) Cooperative direct Q8_0 decode `64 x 32` (`1` block/row, 0 register buffering!)
            device const block_q8_0 * blk = w_row_ptr + kb;
            const half d_h = blk->d;
            device const uint16_t * qs16 = (device const uint16_t *)(blk->qs + q_sub * 8u);
            const uint32_t q_lo = uint32_t(qs16[0]) | (uint32_t(qs16[1]) << 16);
            const uint32_t q_hi = uint32_t(qs16[2]) | (uint32_t(qs16[3]) << 16);
            threadgroup half4 * wd = (threadgroup half4 *)&tg_w[row_l][q_sub * 8u];
            wd[0] = half4(as_type<char4>(q_lo)) * d_h;
            wd[1] = half4(as_type<char4>(q_hi)) * d_h;

            // 2) Cooperative load Pass A `X[0..63, kb*32..kb*32+31]`
            const uint32_t v4_off = kb * 8u + q_sub * 2u;
            threadgroup half4 * xd = (threadgroup half4 *)&tg_x[row_l][q_sub * 8u];
            if (x_is_half) {
                device const half4 * xp = xh4_base + (base_tok + row_l) * x_stride4 + v4_off;
                xd[0] = xp[0];
                xd[1] = xp[1];
            } else {
                device const float4 * xp = xf4_base + (base_tok + row_l) * x_stride4 + v4_off;
                xd[0] = half4(clamp(xp[0], -65500.0f, 65500.0f));
                xd[1] = half4(clamp(xp[1], -65500.0f, 65500.0f));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint32_t kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_matrix<half, 8, 8> mw0, mw1, mx0, mx1, mx2, mx3;
                simdgroup_load(mw0, &tg_w[sg_r * 16u][kk],      36);
                simdgroup_load(mw1, &tg_w[sg_r * 16u + 8u][kk], 36);
                simdgroup_load(mx0, &tg_x[tok_off +  0u][kk],   36, ulong2(0, 0), true);
                simdgroup_load(mx1, &tg_x[tok_off +  8u][kk],   36, ulong2(0, 0), true);
                simdgroup_load(mx2, &tg_x[tok_off + 16u][kk],   36, ulong2(0, 0), true);
                simdgroup_load(mx3, &tg_x[tok_off + 24u][kk],   36, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(a00, mw0, mx0, a00);
                simdgroup_multiply_accumulate(a10, mw1, mx0, a10);
                simdgroup_multiply_accumulate(a01, mw0, mx1, a01);
                simdgroup_multiply_accumulate(a11, mw1, mx1, a11);
                simdgroup_multiply_accumulate(a02, mw0, mx2, a02);
                simdgroup_multiply_accumulate(a12, mw1, mx2, a12);
                simdgroup_multiply_accumulate(a03, mw0, mx3, a03);
                simdgroup_multiply_accumulate(a13, mw1, mx3, a13);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 3) Cooperative load Pass B `X[64..rem_tok-1]` — REUSES `tg_w` ALREADY IN SRAM!
            if (row_l < rem_b) {
                if (x_is_half) {
                    device const half4 * xp = xh4_base + (base_tok + 64u + row_l) * x_stride4 + v4_off;
                    xd[0] = xp[0];
                    xd[1] = xp[1];
                } else {
                    device const float4 * xp = xf4_base + (base_tok + 64u + row_l) * x_stride4 + v4_off;
                    xd[0] = half4(clamp(xp[0], -65500.0f, 65500.0f));
                    xd[1] = half4(clamp(xp[1], -65500.0f, 65500.0f));
                }
            } else {
                xd[0] = half4(0.0h);
                xd[1] = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (has_b0) {
                #pragma unroll
                for (uint32_t kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_matrix<half, 8, 8> mw0, mw1, mx;
                    simdgroup_load(mw0, &tg_w[sg_r * 16u][kk],      36);
                    simdgroup_load(mw1, &tg_w[sg_r * 16u + 8u][kk], 36);
                    simdgroup_load(mx,  &tg_x[tok_off + 0u][kk],    36, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(b00, mw0, mx, b00);
                    simdgroup_multiply_accumulate(b10, mw1, mx, b10);
                    if (has_b1) {
                        simdgroup_load(mx, &tg_x[tok_off + 8u][kk], 36, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(b01, mw0, mx, b01);
                        simdgroup_multiply_accumulate(b11, mw1, mx, b11);
                        if (has_b2) {
                            simdgroup_load(mx, &tg_x[tok_off + 16u][kk], 36, ulong2(0, 0), true);
                            simdgroup_multiply_accumulate(b02, mw0, mx, b02);
                            simdgroup_multiply_accumulate(b12, mw1, mx, b12);
                            if (has_b3) {
                                simdgroup_load(mx, &tg_x[tok_off + 24u][kk], 36, ulong2(0, 0), true);
                                simdgroup_multiply_accumulate(b03, mw0, mx, b03);
                                simdgroup_multiply_accumulate(b13, mw1, mx, b13);
                            }
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Epilogue: reuse `tg_w` (`4,608 B`) + `tg_x` (`4,608 B`) as two `16 x 64` FP32 slabs (`4,096 B` each!)
        threadgroup float * tg_out0 = (threadgroup float *)&tg_w[0][0];
        threadgroup float * tg_out1 = (threadgroup float *)&tg_x[0][0];
        const uint32_t r  = tid & 31u; // 0..31
        const uint32_t ts = tid >> 5;  // 0..7

        // Pass A, rows 0..31 (`sg_r = 0, 1`)
        if (sg_r < 2u) {
            threadgroup float * dst_slab = (sg_r == 0u) ? tg_out0 : tg_out1;
            simdgroup_store(a00, dst_slab + tok_off +  0u, 64);
            simdgroup_store(a01, dst_slab + tok_off +  8u, 64);
            simdgroup_store(a02, dst_slab + tok_off + 16u, 64);
            simdgroup_store(a03, dst_slab + tok_off + 24u, 64);
            simdgroup_store(a10, dst_slab + 8u * 64u + tok_off +  0u, 64);
            simdgroup_store(a11, dst_slab + 8u * 64u + tok_off +  8u, 64);
            simdgroup_store(a12, dst_slab + 8u * 64u + tok_off + 16u, 64);
            simdgroup_store(a13, dst_slab + 8u * 64u + tok_off + 24u, 64);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            threadgroup const float * src_row = (r < 16u) ? (tg_out0 + r * 64u) : (tg_out1 + (r - 16u) * 64u);
            #pragma unroll
            for (uint32_t step = 0u; step < 8u; ++step) {
                const uint32_t t = ts + step * 8u;
                const float val = src_row[t] * p.alpha;
                device float * dst = y_base + (base_tok + t) * p.n_out + (row0 + r);
                if (do_add) *dst += val; else *dst = val;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Pass A, rows 32..63 (`sg_r = 2, 3`)
        if (sg_r >= 2u) {
            threadgroup float * dst_slab = (sg_r == 2u) ? tg_out0 : tg_out1;
            simdgroup_store(a00, dst_slab + tok_off +  0u, 64);
            simdgroup_store(a01, dst_slab + tok_off +  8u, 64);
            simdgroup_store(a02, dst_slab + tok_off + 16u, 64);
            simdgroup_store(a03, dst_slab + tok_off + 24u, 64);
            simdgroup_store(a10, dst_slab + 8u * 64u + tok_off +  0u, 64);
            simdgroup_store(a11, dst_slab + 8u * 64u + tok_off +  8u, 64);
            simdgroup_store(a12, dst_slab + 8u * 64u + tok_off + 16u, 64);
            simdgroup_store(a13, dst_slab + 8u * 64u + tok_off + 24u, 64);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            threadgroup const float * src_row = (r < 16u) ? (tg_out0 + r * 64u) : (tg_out1 + (r - 16u) * 64u);
            #pragma unroll
            for (uint32_t step = 0u; step < 8u; ++step) {
                const uint32_t t = ts + step * 8u;
                const float val = src_row[t] * p.alpha;
                device float * dst = y_base + (base_tok + t) * p.n_out + (row0 + 32u + r);
                if (do_add) *dst += val; else *dst = val;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Pass B, rows 0..31 (`sg_r = 0, 1`)
        if (sg_r < 2u) {
            threadgroup float * dst_slab = (sg_r == 0u) ? tg_out0 : tg_out1;
            simdgroup_store(b00, dst_slab + tok_off +  0u, 64);
            simdgroup_store(b01, dst_slab + tok_off +  8u, 64);
            simdgroup_store(b02, dst_slab + tok_off + 16u, 64);
            simdgroup_store(b03, dst_slab + tok_off + 24u, 64);
            simdgroup_store(b10, dst_slab + 8u * 64u + tok_off +  0u, 64);
            simdgroup_store(b11, dst_slab + 8u * 64u + tok_off +  8u, 64);
            simdgroup_store(b12, dst_slab + 8u * 64u + tok_off + 16u, 64);
            simdgroup_store(b13, dst_slab + 8u * 64u + tok_off + 24u, 64);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            threadgroup const float * src_row = (r < 16u) ? (tg_out0 + r * 64u) : (tg_out1 + (r - 16u) * 64u);
            #pragma unroll
            for (uint32_t step = 0u; step < 8u; ++step) {
                const uint32_t t = ts + step * 8u;
                if (t < rem_b) {
                    const float val = src_row[t] * p.alpha;
                    device float * dst = y_base + (base_tok + 64u + t) * p.n_out + (row0 + r);
                    if (do_add) *dst += val; else *dst = val;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Pass B, rows 32..63 (`sg_r = 2, 3`)
        if (sg_r >= 2u) {
            threadgroup float * dst_slab = (sg_r == 2u) ? tg_out0 : tg_out1;
            simdgroup_store(b00, dst_slab + tok_off +  0u, 64);
            simdgroup_store(b01, dst_slab + tok_off +  8u, 64);
            simdgroup_store(b02, dst_slab + tok_off + 16u, 64);
            simdgroup_store(b03, dst_slab + tok_off + 24u, 64);
            simdgroup_store(b10, dst_slab + 8u * 64u + tok_off +  0u, 64);
            simdgroup_store(b11, dst_slab + 8u * 64u + tok_off +  8u, 64);
            simdgroup_store(b12, dst_slab + 8u * 64u + tok_off + 16u, 64);
            simdgroup_store(b13, dst_slab + 8u * 64u + tok_off + 24u, 64);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            threadgroup const float * src_row = (r < 16u) ? (tg_out0 + r * 64u) : (tg_out1 + (r - 16u) * 64u);
            #pragma unroll
            for (uint32_t step = 0u; step < 8u; ++step) {
                const uint32_t t = ts + step * 8u;
                if (t < rem_b) {
                    const float val = src_row[t] * p.alpha;
                    device float * dst = y_base + (base_tok + 64u + t) * p.n_out + (row0 + 32u + r);
                    if (do_add) *dst += val; else *dst = val;
                }
            }
        }
        return;
    }

    // Single-pass `<= 64` tail (`rem_tok in 1..64`)
    const bool has_c0 = tok_off < rem_tok;
    const bool has_c1 = (tok_off +  8u) < rem_tok;
    const bool has_c2 = (tok_off + 16u) < rem_tok;
    const bool has_c3 = (tok_off + 24u) < rem_tok;

    simdgroup_matrix<float, 8, 8> a00(0.0f), a01(0.0f), a02(0.0f), a03(0.0f);
    simdgroup_matrix<float, 8, 8> a10(0.0f), a11(0.0f), a12(0.0f), a13(0.0f);

    for (uint32_t kb = 0u; kb < n_blk; ++kb) {
        device const block_q8_0 * blk = w_row_ptr + kb;
        const half d_h = blk->d;
        device const uint16_t * qs16 = (device const uint16_t *)(blk->qs + q_sub * 8u);
        const uint32_t q_lo = uint32_t(qs16[0]) | (uint32_t(qs16[1]) << 16);
        const uint32_t q_hi = uint32_t(qs16[2]) | (uint32_t(qs16[3]) << 16);
        threadgroup half4 * wd = (threadgroup half4 *)&tg_w[row_l][q_sub * 8u];
        wd[0] = half4(as_type<char4>(q_lo)) * d_h;
        wd[1] = half4(as_type<char4>(q_hi)) * d_h;

        const uint32_t v4_off = kb * 8u + q_sub * 2u;
        threadgroup half4 * xd = (threadgroup half4 *)&tg_x[row_l][q_sub * 8u];
        if (row_l < rem_tok) {
            if (x_is_half) {
                device const half4 * xp = xh4_base + (base_tok + row_l) * x_stride4 + v4_off;
                xd[0] = xp[0];
                xd[1] = xp[1];
            } else {
                device const float4 * xp = xf4_base + (base_tok + row_l) * x_stride4 + v4_off;
                xd[0] = half4(clamp(xp[0], -65500.0f, 65500.0f));
                xd[1] = half4(clamp(xp[1], -65500.0f, 65500.0f));
            }
        } else {
            xd[0] = half4(0.0h);
            xd[1] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (has_c0) {
            #pragma unroll
            for (uint32_t kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_matrix<half, 8, 8> mw0, mw1, mx;
                simdgroup_load(mw0, &tg_w[sg_r * 16u][kk],      36);
                simdgroup_load(mw1, &tg_w[sg_r * 16u + 8u][kk], 36);
                simdgroup_load(mx,  &tg_x[tok_off + 0u][kk],    36, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(a00, mw0, mx, a00);
                simdgroup_multiply_accumulate(a10, mw1, mx, a10);
                if (has_c1) {
                    simdgroup_load(mx, &tg_x[tok_off + 8u][kk], 36, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(a01, mw0, mx, a01);
                    simdgroup_multiply_accumulate(a11, mw1, mx, a11);
                    if (has_c2) {
                        simdgroup_load(mx, &tg_x[tok_off + 16u][kk], 36, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(a02, mw0, mx, a02);
                        simdgroup_multiply_accumulate(a12, mw1, mx, a12);
                        if (has_c3) {
                            simdgroup_load(mx, &tg_x[tok_off + 24u][kk], 36, ulong2(0, 0), true);
                            simdgroup_multiply_accumulate(a03, mw0, mx, a03);
                            simdgroup_multiply_accumulate(a13, mw1, mx, a13);
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float * tg_out0 = (threadgroup float *)&tg_w[0][0];
    threadgroup float * tg_out1 = (threadgroup float *)&tg_x[0][0];
    const uint32_t r  = tid & 31u;
    const uint32_t ts = tid >> 5;

    if (sg_r < 2u) {
        threadgroup float * dst_slab = (sg_r == 0u) ? tg_out0 : tg_out1;
        simdgroup_store(a00, dst_slab + tok_off +  0u, 64);
        simdgroup_store(a01, dst_slab + tok_off +  8u, 64);
        simdgroup_store(a02, dst_slab + tok_off + 16u, 64);
        simdgroup_store(a03, dst_slab + tok_off + 24u, 64);
        simdgroup_store(a10, dst_slab + 8u * 64u + tok_off +  0u, 64);
        simdgroup_store(a11, dst_slab + 8u * 64u + tok_off +  8u, 64);
        simdgroup_store(a12, dst_slab + 8u * 64u + tok_off + 16u, 64);
        simdgroup_store(a13, dst_slab + 8u * 64u + tok_off + 24u, 64);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        threadgroup const float * src_row = (r < 16u) ? (tg_out0 + r * 64u) : (tg_out1 + (r - 16u) * 64u);
        #pragma unroll
        for (uint32_t step = 0u; step < 8u; ++step) {
            const uint32_t t = ts + step * 8u;
            if (t < rem_tok) {
                const float val = src_row[t] * p.alpha;
                device float * dst = y_base + (base_tok + t) * p.n_out + (row0 + r);
                if (do_add) *dst += val; else *dst = val;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_r >= 2u) {
        threadgroup float * dst_slab = (sg_r == 2u) ? tg_out0 : tg_out1;
        simdgroup_store(a00, dst_slab + tok_off +  0u, 64);
        simdgroup_store(a01, dst_slab + tok_off +  8u, 64);
        simdgroup_store(a02, dst_slab + tok_off + 16u, 64);
        simdgroup_store(a03, dst_slab + tok_off + 24u, 64);
        simdgroup_store(a10, dst_slab + 8u * 64u + tok_off +  0u, 64);
        simdgroup_store(a11, dst_slab + 8u * 64u + tok_off +  8u, 64);
        simdgroup_store(a12, dst_slab + 8u * 64u + tok_off + 16u, 64);
        simdgroup_store(a13, dst_slab + 8u * 64u + tok_off + 24u, 64);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        threadgroup const float * src_row = (r < 16u) ? (tg_out0 + r * 64u) : (tg_out1 + (r - 16u) * 64u);
        #pragma unroll
        for (uint32_t step = 0u; step < 8u; ++step) {
            const uint32_t t = ts + step * 8u;
            if (t < rem_tok) {
                const float val = src_row[t] * p.alpha;
                device float * dst = y_base + (base_tok + t) * p.n_out + (row0 + 32u + r);
                if (do_add) *dst += val; else *dst = val;
            }
        }
    }
}

