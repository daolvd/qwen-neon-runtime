#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_C
#include "ggml_common_ref.h"
#include <string.h>

static inline float fp16_to_fp32_hw(uint16_t h) {
    __fp16 f16;
    memcpy(&f16, &h, sizeof(uint16_t));
    return (float)f16;
}

// Bit-exact GGML 1-token and 4-token dot products for IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S
// auto-vectorized by Apple Clang `-O3 -mcpu=apple-m3 -ffast-math` into ARM64 NEON FMA instructions!
void ggml_exact_iq_dot4(
    uint32_t ggml_type,
    const void * restrict row_raw,
    int n_cols,
    const float * restrict x0,
    const float * restrict x1,
    const float * restrict x2,
    const float * restrict x3,
    int n_batch,
    float * restrict out_sums
) {
    const int nb = n_cols / QK_K;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;

    #define ACC_ELEM(idx, wval) do { \
        const float w_ = (wval); \
        const int k_ = (idx); \
        s0 += w_ * x0[k_]; \
        if (n_batch > 1) { \
            s1 += w_ * x1[k_]; \
            if (n_batch > 2) { \
                s2 += w_ * x2[k_]; \
                if (n_batch > 3) s3 += w_ * x3[k_]; \
            } \
        } \
    } while (0)

    switch (ggml_type) {
        case 16: { // IQ2_XXS (66 B / 256)
            const block_iq2_xxs * x = (const block_iq2_xxs *)row_raw;
            uint32_t aux32[2];
            const uint8_t * aux8 = (const uint8_t *)aux32;
            for (int i = 0; i < nb; ++i) {
                const float d = fp16_to_fp32_hw(x[i].d);
                const int base_k = i * QK_K;
                for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
                    memcpy(aux32, x[i].qs + 4 * ib32, 2 * sizeof(uint32_t));
                    const float db = d * (0.5f + (aux32[1] >> 28)) * 0.25f;
                    for (int l = 0; l < 4; ++l) {
                        const uint8_t * grid = (const uint8_t *)(iq2xxs_grid + aux8[l]);
                        const uint8_t signs = ksigns_iq2xs[(aux32[1] >> (7 * l)) & 127];
                        const int off = base_k + ib32 * 32 + l * 8;
                        for (int j = 0; j < 8; ++j) {
                            const float w = db * (float)grid[j] * ((signs & kmask_iq2xs[j]) ? -1.0f : 1.0f);
                            ACC_ELEM(off + j, w);
                        }
                    }
                }
            }
            break;
        }
        case 17: { // IQ2_XS (74 B / 256)
            const block_iq2_xs * x = (const block_iq2_xs *)row_raw;
            for (int i = 0; i < nb; ++i) {
                const float d = fp16_to_fp32_hw(x[i].d);
                const int base_k = i * QK_K;
                for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
                    const float db0 = d * (0.5f + (x[i].scales[ib32] & 0xf)) * 0.25f;
                    const float db1 = d * (0.5f + (x[i].scales[ib32] >> 4)) * 0.25f;
                    for (int l = 0; l < 4; ++l) {
                        const float dl = (l < 2) ? db0 : db1;
                        const uint16_t qv = x[i].qs[4 * ib32 + l];
                        const uint8_t * grid = (const uint8_t *)(iq2xs_grid + (qv & 511));
                        const uint8_t signs = ksigns_iq2xs[qv >> 9];
                        const int off = base_k + ib32 * 32 + l * 8;
                        for (int j = 0; j < 8; ++j) {
                            const float w = dl * (float)grid[j] * ((signs & kmask_iq2xs[j]) ? -1.0f : 1.0f);
                            ACC_ELEM(off + j, w);
                        }
                    }
                }
            }
            break;
        }
        case 22: { // IQ2_S (82 B / 256)
            const block_iq2_s * x = (const block_iq2_s *)row_raw;
            for (int i = 0; i < nb; ++i) {
                const float d = fp16_to_fp32_hw(x[i].d);
                const uint8_t * qs = x[i].qs;
                const uint8_t * qh = x[i].qh;
                const uint8_t * signs = qs + QK_K / 8;
                const int base_k = i * QK_K;
                for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
                    const float db0 = d * (0.5f + (x[i].scales[ib32] & 0xf)) * 0.25f;
                    const float db1 = d * (0.5f + (x[i].scales[ib32] >> 4)) * 0.25f;
                    for (int l = 0; l < 4; ++l) {
                        const float dl = (l < 2) ? db0 : db1;
                        const uint8_t * grid = (const uint8_t *)(iq2s_grid + (qs[l] | ((qh[ib32] << (8 - 2 * l)) & 0x300)));
                        const int off = base_k + ib32 * 32 + l * 8;
                        for (int j = 0; j < 8; ++j) {
                            const float w = dl * (float)grid[j] * ((signs[l] & kmask_iq2xs[j]) ? -1.0f : 1.0f);
                            ACC_ELEM(off + j, w);
                        }
                    }
                    qs += 4;
                    signs += 4;
                }
            }
            break;
        }
        case 18: { // IQ3_XXS (98 B / 256)
            const block_iq3_xxs * x = (const block_iq3_xxs *)row_raw;
            uint32_t aux32;
            for (int i = 0; i < nb; ++i) {
                const float d = fp16_to_fp32_hw(x[i].d);
                const uint8_t * qs = x[i].qs;
                const uint8_t * scales_and_signs = qs + QK_K / 4;
                const int base_k = i * QK_K;
                for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
                    memcpy(&aux32, scales_and_signs + 4 * ib32, sizeof(uint32_t));
                    const float db = d * (0.5f + (aux32 >> 28)) * 0.5f;
                    for (int l = 0; l < 4; ++l) {
                        const uint8_t signs = ksigns_iq2xs[(aux32 >> (7 * l)) & 127];
                        const uint8_t * grid1 = (const uint8_t *)(iq3xxs_grid + qs[2 * l + 0]);
                        const uint8_t * grid2 = (const uint8_t *)(iq3xxs_grid + qs[2 * l + 1]);
                        const int off = base_k + ib32 * 32 + l * 8;
                        for (int j = 0; j < 4; ++j) {
                            ACC_ELEM(off + j,     db * (float)grid1[j] * ((signs & kmask_iq2xs[j])     ? -1.0f : 1.0f));
                            ACC_ELEM(off + j + 4, db * (float)grid2[j] * ((signs & kmask_iq2xs[j + 4]) ? -1.0f : 1.0f));
                        }
                    }
                    qs += 8;
                }
            }
            break;
        }
        case 21: { // IQ3_S (110 B / 256)
            const block_iq3_s * x = (const block_iq3_s *)row_raw;
            for (int i = 0; i < nb; ++i) {
                const float d = fp16_to_fp32_hw(x[i].d);
                const uint8_t * qs = x[i].qs;
                const uint8_t * qh = x[i].qh;
                const uint8_t * signs = x[i].signs;
                const int base_k = i * QK_K;
                for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
                    const float db1 = d * (1 + 2 * (x[i].scales[ib32 / 2] & 0xf));
                    const float db2 = d * (1 + 2 * (x[i].scales[ib32 / 2] >> 4));
                    for (int l = 0; l < 4; ++l) {
                        const uint8_t * grid1 = (const uint8_t *)(iq3s_grid + (qs[2 * l + 0] | ((qh[0] << (8 - 2 * l)) & 256)));
                        const uint8_t * grid2 = (const uint8_t *)(iq3s_grid + (qs[2 * l + 1] | ((qh[0] << (7 - 2 * l)) & 256)));
                        const int off = base_k + ib32 * 32 + l * 8;
                        for (int j = 0; j < 4; ++j) {
                            ACC_ELEM(off + j,     db1 * (float)grid1[j] * ((signs[l] & kmask_iq2xs[j])     ? -1.0f : 1.0f));
                            ACC_ELEM(off + j + 4, db1 * (float)grid2[j] * ((signs[l] & kmask_iq2xs[j + 4]) ? -1.0f : 1.0f));
                        }
                    }
                    qs += 8;
                    signs += 4;
                    for (int l = 0; l < 4; ++l) {
                        const uint8_t * grid1 = (const uint8_t *)(iq3s_grid + (qs[2 * l + 0] | ((qh[1] << (8 - 2 * l)) & 256)));
                        const uint8_t * grid2 = (const uint8_t *)(iq3s_grid + (qs[2 * l + 1] | ((qh[1] << (7 - 2 * l)) & 256)));
                        const int off = base_k + (ib32 + 1) * 32 + l * 8;
                        for (int j = 0; j < 4; ++j) {
                            ACC_ELEM(off + j,     db2 * (float)grid1[j] * ((signs[l] & kmask_iq2xs[j])     ? -1.0f : 1.0f));
                            ACC_ELEM(off + j + 4, db2 * (float)grid2[j] * ((signs[l] & kmask_iq2xs[j + 4]) ? -1.0f : 1.0f));
                        }
                    }
                    qh += 2;
                    qs += 8;
                    signs += 4;
                }
            }
            break;
        }
        case 19: { // IQ1_S (50 B / 256)
            const block_iq1_s * x = (const block_iq1_s *)row_raw;
            for (int i = 0; i < nb; ++i) {
                const float d = fp16_to_fp32_hw(x[i].d);
                const uint8_t  * qs = x[i].qs;
                const uint16_t * qh = x[i].qh;
                const int base_k = i * QK_K;
                for (int ib = 0; ib < QK_K / 32; ++ib) {
                    const float dl = d * (2 * ((qh[ib] >> 12) & 7) + 1);
                    const float delta = (qh[ib] & 0x8000) ? -IQ1S_DELTA : IQ1S_DELTA;
                    for (int l = 0; l < 4; ++l) {
                        const uint16_t idx = qs[l] | (((qh[ib] >> (3 * l)) & 7) << 8);
                        const int8_t * grid = (const int8_t *)(iq1s_grid + idx);
                        const int off = base_k + ib * 32 + l * 8;
                        for (int j = 0; j < 8; ++j) {
                            ACC_ELEM(off + j, dl * ((float)grid[j] + delta));
                        }
                    }
                    qs += 4;
                }
            }
            break;
        }
        case 29: { // IQ1_M (56 B / 256)
            const block_iq1_m * x = (const block_iq1_m *)row_raw;
            for (int i = 0; i < nb; ++i) {
                const uint16_t * sc = (const uint16_t *)x[i].scales;
                const uint16_t d_bits = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
                const float d = fp16_to_fp32_hw(d_bits);
                const uint8_t * qs = x[i].qs;
                const uint8_t * qh = x[i].qh;
                const int base_k = i * QK_K;
                for (int ib = 0; ib < QK_K / 32; ++ib) {
                    const float dl1 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 0x7) + 1);
                    const float dl2 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 0x7) + 1);
                    const uint16_t idx0 = qs[0] | ((qh[0] << 8) & 0x700);
                    const uint16_t idx1 = qs[1] | ((qh[0] << 4) & 0x700);
                    const uint16_t idx2 = qs[2] | ((qh[1] << 8) & 0x700);
                    const uint16_t idx3 = qs[3] | ((qh[1] << 4) & 0x700);
                    const float d0 = (qh[0] & 0x08) ? -IQ1S_DELTA : IQ1S_DELTA;
                    const float d1 = (qh[0] & 0x80) ? -IQ1S_DELTA : IQ1S_DELTA;
                    const float d2 = (qh[1] & 0x08) ? -IQ1S_DELTA : IQ1S_DELTA;
                    const float d3 = (qh[1] & 0x80) ? -IQ1S_DELTA : IQ1S_DELTA;
                    const uint16_t idxs[4] = {idx0, idx1, idx2, idx3};
                    const float deltas[4] = {d0, d1, d2, d3};
                    for (int l = 0; l < 4; ++l) {
                        const float dl = (l < 2) ? dl1 : dl2;
                        const int8_t * grid = (const int8_t *)(iq1s_grid + idxs[l]);
                        const int off = base_k + ib * 32 + l * 8;
                        for (int j = 0; j < 8; ++j) {
                            ACC_ELEM(off + j, dl * ((float)grid[j] + deltas[l]));
                        }
                    }
                    qs += 4;
                    qh += 2;
                }
            }
            break;
        }
        default:
            break;
    }

    #undef ACC_ELEM
    out_sums[0] = s0;
    if (n_batch > 1) out_sums[1] = s1;
    if (n_batch > 2) out_sums[2] = s2;
    if (n_batch > 3) out_sums[3] = s3;
}
