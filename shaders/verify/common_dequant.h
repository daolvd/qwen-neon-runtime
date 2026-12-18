#ifndef QWEN4_VERIFY_COMMON_DEQUANT_H
#define QWEN4_VERIFY_COMMON_DEQUANT_H

#define GGML_COMMON_DECL_METAL
#define GGML_COMMON_IMPL_METAL
#include "ggml_common_ref.h"
#include "../qwen4_abi.h"
#include <metal_simdgroup_matrix>

using namespace metal;

// ============================================================================
// Alignment-safe little-endian helpers & 64-bit packed vector loads
// ============================================================================
inline uint16_t load_u16_le(device const uint8_t * p) {
    return *(device const uint16_t *)(p);
}

inline uint32_t load_u32_le(device const uint8_t * p) {
    device const uint16_t * p16 = (device const uint16_t *)(p);
    return uint32_t(p16[0]) | (uint32_t(p16[1]) << 16);
}

inline void get_scale_min_k4_metal(uint32_t j, device const uint8_t * q, thread uint8_t & d, thread uint8_t & m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)   | ((q[j - 0] >> 6) << 4);
    }
}

inline uint32_t ggml_row_bytes_metal(uint32_t ggml_type, uint32_t n_cols) {
    switch (ggml_type) {
        case 0:  return n_cols * 4u;               // F32
        case 1:  return n_cols * 2u;               // F16
        case 30: return n_cols * 2u;               // BF16
        case 2:  return (n_cols / 32u) * 18u;      // Q4_0
        case 42: return (n_cols / 64u) * 18u;      // Q2_0
        case 3:  return (n_cols / 32u) * 20u;      // Q4_1
        case 8:  return (n_cols / 32u) * 34u;      // Q8_0
        case 20: return (n_cols / 32u) * 18u;      // IQ4_NL
        case 10: return (n_cols / 256u) * 84u;     // Q2_K
        case 11: return (n_cols / 256u) * 110u;    // Q3_K
        case 12: return (n_cols / 256u) * 144u;    // Q4_K
        case 13: return (n_cols / 256u) * 176u;    // Q5_K
        case 14: return (n_cols / 256u) * 210u;    // Q6_K
        case 16: return (n_cols / 256u) * 66u;     // IQ2_XXS
        case 17: return (n_cols / 256u) * 74u;     // IQ2_XS
        case 18: return (n_cols / 256u) * 98u;     // IQ3_XXS
        case 19: return (n_cols / 256u) * 50u;     // IQ1_S
        case 21: return (n_cols / 256u) * 110u;    // IQ3_S
        case 22: return (n_cols / 256u) * 82u;     // IQ2_S
        case 23: return (n_cols / 256u) * 136u;    // IQ4_XS
        case 29: return (n_cols / 256u) * 56u;     // IQ1_M
        default: return 0u;
    }
}

// ============================================================================
// Vectorized 32-Lane x 8-Weight = 256-Weight Superblock Decoder (All 14 Types)
// Uses `packed_uchar4` / `packed_char4` / `float4` coalesced hardware loads!
// ============================================================================
inline void decode_8_weights_lane(
    uint32_t ggml_type,
    device const uint8_t * row_ptr,
    uint32_t sb,
    uint32_t lane,
    thread float (&w)[8]
) {
    const uint32_t base_k = sb * 256u + lane * 8u;
    switch (ggml_type) {
        case 0: { // F32
            device const float4 * fp = (device const float4 *)((device const float *)row_ptr + base_k);
            const float4 f0 = fp[0];
            const float4 f1 = fp[1];
            w[0] = f0.x; w[1] = f0.y; w[2] = f0.z; w[3] = f0.w;
            w[4] = f1.x; w[5] = f1.y; w[6] = f1.z; w[7] = f1.w;
            break;
        }
        case 1: { // F16
            device const half4 * hp = (device const half4 *)((device const half *)row_ptr + base_k);
            const float4 f0 = float4(hp[0]);
            const float4 f1 = float4(hp[1]);
            w[0] = f0.x; w[1] = f0.y; w[2] = f0.z; w[3] = f0.w;
            w[4] = f1.x; w[5] = f1.y; w[6] = f1.z; w[7] = f1.w;
            break;
        }
        case 30: { // BF16
            device const ushort4 * bp = (device const ushort4 *)((device const uint16_t *)row_ptr + base_k);
            const uint4 u0 = uint4(bp[0]) << 16;
            const uint4 u1 = uint4(bp[1]) << 16;
            const float4 f0 = as_type<float4>(u0);
            const float4 f1 = as_type<float4>(u1);
            w[0] = f0.x; w[1] = f0.y; w[2] = f0.z; w[3] = f0.w;
            w[4] = f1.x; w[5] = f1.y; w[6] = f1.z; w[7] = f1.w;
            break;
        }
        case 8: { // Q8_0 (34 B / 32 — always 2-byte aligned!)
            const uint32_t blk_idx = sb * 8u + (lane >> 2);
            const uint32_t off8 = (lane & 3u) * 8u;
            device const block_q8_0 * blk = (device const block_q8_0 *)(row_ptr + blk_idx * 34u);
            const float d = float(blk->d);
            device const uint16_t * q16 = (device const uint16_t *)(blk->qs + off8);
            #pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                const uint16_t pair = q16[j];
                w[2u * j + 0u] = d * float(int8_t(pair & 0xFFu));
                w[2u * j + 1u] = d * float(int8_t(pair >> 8));
            }
            break;
        }
        case 42: { // Q2_0 (18 B / 64 — 2-byte aligned, 00=-1, 01=0, 10=+1, 11=+2)
            const uint32_t blk_idx = sb * 4u + (lane >> 3);
            const uint32_t byte_base = (lane & 7u) * 2u;
            device const block_q2_0 * blk = (device const block_q2_0 *)(row_ptr + blk_idx * 18u);
            const float d = float(blk->d);
            const uint16_t pair = *(device const uint16_t *)(blk->qs + byte_base);
            w[0] = d * float(int((pair >> 0u)  & 3u) - 1);
            w[1] = d * float(int((pair >> 2u)  & 3u) - 1);
            w[2] = d * float(int((pair >> 4u)  & 3u) - 1);
            w[3] = d * float(int((pair >> 6u)  & 3u) - 1);
            w[4] = d * float(int((pair >> 8u)  & 3u) - 1);
            w[5] = d * float(int((pair >> 10u) & 3u) - 1);
            w[6] = d * float(int((pair >> 12u) & 3u) - 1);
            w[7] = d * float(int((pair >> 14u) & 3u) - 1);
            break;
        }
        case 2: { // Q4_0 (18 B / 32 — always 2-byte aligned!)
            const uint32_t blk_idx = sb * 8u + (lane >> 2);
            const uint32_t sub = lane & 3u;
            device const block_q4_0 * blk = (device const block_q4_0 *)(row_ptr + blk_idx * 18u);
            const float d = float(blk->d);
            const uint32_t q_off = (sub & 1u) * 8u;
            const uint32_t shift = (sub >= 2u) ? 4u : 0u;
            device const uint16_t * q16 = (device const uint16_t *)(blk->qs + q_off);
            #pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                const uint16_t pair = q16[j];
                w[2u * j + 0u] = d * float(int(((pair & 0xFFu) >> shift) & 0x0Fu) - 8);
                w[2u * j + 1u] = d * float(int(((pair >> 8)    >> shift) & 0x0Fu) - 8);
            }
            break;
        }
        case 3: { // Q4_1 (20 B / 32 — always 4-byte aligned! val = d * q + m)
            const uint32_t blk_idx = sb * 8u + (lane >> 2);
            const uint32_t sub = lane & 3u;
            device const block_q4_1 * blk = (device const block_q4_1 *)(row_ptr + blk_idx * 20u);
            const float d = float(blk->d);
            const float m = float(blk->m);
            const uint32_t q_off = (sub & 1u) * 8u;
            const uint32_t shift = (sub >= 2u) ? 4u : 0u;
            device const uint16_t * q16 = (device const uint16_t *)(blk->qs + q_off);
            #pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                const uint16_t pair = q16[j];
                w[2u * j + 0u] = fma(d, float(((pair & 0xFFu) >> shift) & 0x0Fu), m);
                w[2u * j + 1u] = fma(d, float(((pair >> 8)    >> shift) & 0x0Fu), m);
            }
            break;
        }
        case 20: { // IQ4_NL (18 B / 32 — always 2-byte aligned!)
            const uint32_t blk_idx = sb * 8u + (lane >> 2);
            const uint32_t sub = lane & 3u;
            device const block_iq4_nl * blk = (device const block_iq4_nl *)(row_ptr + blk_idx * 18u);
            const float d = float(blk->d);
            const uint32_t q_off = (sub & 1u) * 8u;
            const uint32_t shift = (sub >= 2u) ? 4u : 0u;
            device const uint16_t * q16 = (device const uint16_t *)(blk->qs + q_off);
            #pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                const uint16_t pair = q16[j];
                w[2u * j + 0u] = d * float(kvalues_iq4nl[((pair & 0xFFu) >> shift) & 0x0Fu]);
                w[2u * j + 1u] = d * float(kvalues_iq4nl[((pair >> 8)    >> shift) & 0x0Fu]);
            }
            break;
        }
        case 23: { // IQ4_XS (136 B / 256)
            device const block_iq4_xs * blk = (device const block_iq4_xs *)(row_ptr + sb * 136u);
            const uint32_t ib = lane >> 2;
            const uint32_t sub = lane & 3u;
            const int ls = int(((blk->scales_l[ib >> 1] >> (4u * (ib & 1u))) & 0x0Fu)
                             | (((blk->scales_h >> (2u * ib)) & 3u) << 4u));
            const float dl = float(blk->d) * float(ls - 32);
            const uint32_t q_off = ib * 16u + (sub & 1u) * 8u;
            const uint32_t shift = (sub >= 2u) ? 4u : 0u;
            device const uint16_t * q16 = (device const uint16_t *)(blk->qs + q_off);
            #pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                const uint16_t pair = q16[j];
                w[2u * j + 0u] = dl * float(kvalues_iq4nl[((pair & 0xFFu) >> shift) & 0x0Fu]);
                w[2u * j + 1u] = dl * float(kvalues_iq4nl[((pair >> 8)    >> shift) & 0x0Fu]);
            }
            break;
        }
        case 10: { // Q2_K (84 B / 256 — 4-byte aligned, bit-exact with GGML dequantize_row_q2_K!)
            device const block_q2_K * blk = (device const block_q2_K *)(row_ptr + sb * 84u);
            const uint32_t half128 = lane >> 4;
            const uint32_t shift   = ((lane >> 2) & 3u) * 2u;
            const uint32_t q_off   = half128 * 32u + (lane & 3u) * 8u;
            const uint8_t  sc      = blk->scales[lane >> 1];
            const float    dl      = float(blk->d) * float(sc & 0x0Fu);
            const float    ml      = float(blk->dmin) * float(sc >> 4);
            device const uint16_t * q16 = (device const uint16_t *)(blk->qs + q_off);
            #pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                const uint16_t pair = q16[j];
                w[2u * j + 0u] = dl * float(((pair & 0xFFu) >> shift) & 3u) - ml;
                w[2u * j + 1u] = dl * float(((pair >> 8)    >> shift) & 3u) - ml;
            }
            break;
        }
        case 11: { // Q3_K (110 B / 256 — 2-byte aligned, bit-exact with GGML dequantize_row_q3_K!)
            device const block_q3_K * blk = (device const block_q3_K *)(row_ptr + sb * 110u);
            const uint32_t half128 = lane >> 4;
            const uint32_t shift   = ((lane >> 2) & 3u) * 2u;
            const uint32_t l_in_32 = (lane & 3u) * 8u;
            const uint32_t q_off   = half128 * 32u + l_in_32;
            const uint8_t  m_bit   = uint8_t(1u << (lane >> 2));
            const uint32_t is      = lane >> 1;
            const uint32_t low4    = (is < 8u) ? (uint32_t(blk->scales[is]) & 0x0Fu)
                                               : ((uint32_t(blk->scales[is - 8u]) >> 4u) & 0x0Fu);
            const uint32_t hi2     = (uint32_t(blk->scales[8u + (is & 3u)]) >> (2u * (is >> 2u))) & 0x03u;
            const float    dl      = float(blk->d) * float(int(low4 | (hi2 << 4u)) - 32);
            device const uint16_t * q16  = (device const uint16_t *)(blk->qs + q_off);
            device const uint16_t * hm16 = (device const uint16_t *)(blk->hmask + l_in_32);
            #pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                const uint16_t qp = q16[j];
                const uint16_t hp = hm16[j];
                const int q0 = int(((qp & 0xFFu) >> shift) & 3u) - (((hp & 0xFFu) & m_bit) ? 0 : 4);
                const int q1 = int(((qp >> 8)    >> shift) & 3u) - (((hp >> 8)    & m_bit) ? 0 : 4);
                w[2u * j + 0u] = dl * float(q0);
                w[2u * j + 1u] = dl * float(q1);
            }
            break;
        }
        case 12: { // Q4_K (144 B / 256)
            device const block_q4_K * blk = (device const block_q4_K *)(row_ptr + sb * 144u);
            const uint32_t is = lane >> 2;
            const uint32_t chunk64 = is >> 1;
            const uint32_t shift = (is & 1u) * 4u;
            const uint32_t q_off = chunk64 * 32u + (lane & 3u) * 8u;
            uint8_t sc, m;
            get_scale_min_k4_metal(is, blk->scales, sc, m);
            const float dl = float(blk->d) * float(sc);
            const float ml = float(blk->dmin) * float(m);
            device const uint16_t * q16 = (device const uint16_t *)(blk->qs + q_off);
            #pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                const uint16_t pair = q16[j];
                w[2u * j + 0u] = dl * float(((pair & 0xFFu) >> shift) & 0x0Fu) - ml;
                w[2u * j + 1u] = dl * float(((pair >> 8)    >> shift) & 0x0Fu) - ml;
            }
            break;
        }
        case 13: { // Q5_K (176 B / 256)
            device const block_q5_K * blk = (device const block_q5_K *)(row_ptr + sb * 176u);
            const uint32_t is = lane >> 2;
            const uint32_t chunk64 = is >> 1;
            const uint32_t shift = (is & 1u) * 4u;
            const uint16_t u_mask = uint16_t(1u << is);
            const uint32_t l_in_32 = (lane & 3u) * 8u;
            const uint32_t q_off = chunk64 * 32u + l_in_32;
            uint8_t sc, m;
            get_scale_min_k4_metal(is, blk->scales, sc, m);
            const float dl = float(blk->d) * float(sc);
            const float ml = float(blk->dmin) * float(m);
            device const uint16_t * ql16 = (device const uint16_t *)(blk->qs + q_off);
            device const uint16_t * qh16 = (device const uint16_t *)(blk->qh + l_in_32);
            #pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                const uint16_t pl = ql16[j];
                const uint16_t ph = qh16[j];
                w[2u * j + 0u] = dl * float((((pl & 0xFFu) >> shift) & 0x0Fu) + (((ph & 0xFFu) & u_mask) ? 16u : 0u)) - ml;
                w[2u * j + 1u] = dl * float((((pl >> 8)    >> shift) & 0x0Fu) + (((ph >> 8)    & u_mask) ? 16u : 0u)) - ml;
            }
            break;
        }
        case 14: { // Q6_K (210 B / 256 — 2-byte aligned!)
            device const block_q6_K * blk = (device const block_q6_K *)(row_ptr + sb * 210u);
            const uint32_t half128 = lane >> 4;
            const uint32_t quad32 = (lane >> 2) & 3u;
            const uint32_t l_base = (lane & 3u) * 8u;
            const uint32_t is = l_base >> 4;
            const float dl = float(blk->d) * float(blk->scales[half128 * 8u + is + quad32 * 2u]);
            const uint32_t ql_off = half128 * 64u + (quad32 & 1u) * 32u + l_base;
            const uint32_t ql_shift = (quad32 >= 2u) ? 4u : 0u;
            const uint32_t qh_off = half128 * 32u + l_base;
            const uint32_t qh_shift = quad32 * 2u;
            device const uint16_t * ql16 = (device const uint16_t *)(blk->ql + ql_off);
            device const uint16_t * qh16 = (device const uint16_t *)(blk->qh + qh_off);
            #pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                const uint16_t pl = ql16[j];
                const uint16_t ph = qh16[j];
                const int q0 = int((((pl & 0xFFu) >> ql_shift) & 0x0Fu) | ((((ph & 0xFFu) >> qh_shift) & 3u) << 4u)) - 32;
                const int q1 = int((((pl >> 8)    >> ql_shift) & 0x0Fu) | ((((ph >> 8)    >> qh_shift) & 3u) << 4u)) - 32;
                w[2u * j + 0u] = dl * float(q0);
                w[2u * j + 1u] = dl * float(q1);
            }
            break;
        }
        case 16: { // IQ2_XXS (66 B / 256)
            device const block_iq2_xxs * blk = (device const block_iq2_xxs *)(row_ptr + sb * 66u);
            const uint32_t ib32 = lane >> 2;
            const uint32_t l = lane & 3u;
            device const uint8_t * q8 = (device const uint8_t *)(blk->qs + 4u * ib32);
            const uint32_t aux1 = load_u32_le(q8 + 4u);
            const float db = float(blk->d) * (0.5f + float(aux1 >> 28)) * 0.25f;
            const uint2 gu2 = as_type<uint2>(iq2xxs_grid[q8[l]]);
            const uchar4 g0 = as_type<uchar4>(gu2.x);
            const uchar4 g1 = as_type<uchar4>(gu2.y);
            const uint8_t signs = ksigns_iq2xs[(aux1 >> (7u * l)) & 127u];
            w[0] = ((signs & 0x01u) ? -db : db) * float(g0.x);
            w[1] = ((signs & 0x02u) ? -db : db) * float(g0.y);
            w[2] = ((signs & 0x04u) ? -db : db) * float(g0.z);
            w[3] = ((signs & 0x08u) ? -db : db) * float(g0.w);
            w[4] = ((signs & 0x10u) ? -db : db) * float(g1.x);
            w[5] = ((signs & 0x20u) ? -db : db) * float(g1.y);
            w[6] = ((signs & 0x40u) ? -db : db) * float(g1.z);
            w[7] = ((signs & 0x80u) ? -db : db) * float(g1.w);
            break;
        }
        case 17: { // IQ2_XS (74 B / 256)
            device const block_iq2_xs * blk = (device const block_iq2_xs *)(row_ptr + sb * 74u);
            const uint32_t ib32 = lane >> 2;
            const uint32_t l = lane & 3u;
            const uint8_t sc_b = blk->scales[ib32];
            const float dl = float(blk->d) * (0.5f + float((l < 2u) ? (sc_b & 0x0Fu) : (sc_b >> 4))) * 0.25f;
            const uint16_t qv = blk->qs[4u * ib32 + l];
            const uint2 gu2 = as_type<uint2>(iq2xs_grid[qv & 511u]);
            const uchar4 g0 = as_type<uchar4>(gu2.x);
            const uchar4 g1 = as_type<uchar4>(gu2.y);
            const uint8_t signs = ksigns_iq2xs[qv >> 9];
            w[0] = ((signs & 0x01u) ? -dl : dl) * float(g0.x);
            w[1] = ((signs & 0x02u) ? -dl : dl) * float(g0.y);
            w[2] = ((signs & 0x04u) ? -dl : dl) * float(g0.z);
            w[3] = ((signs & 0x08u) ? -dl : dl) * float(g0.w);
            w[4] = ((signs & 0x10u) ? -dl : dl) * float(g1.x);
            w[5] = ((signs & 0x20u) ? -dl : dl) * float(g1.y);
            w[6] = ((signs & 0x40u) ? -dl : dl) * float(g1.z);
            w[7] = ((signs & 0x80u) ? -dl : dl) * float(g1.w);
            break;
        }
        case 22: { // IQ2_S (82 B / 256)
            device const block_iq2_s * blk = (device const block_iq2_s *)(row_ptr + sb * 82u);
            const uint32_t ib32 = lane >> 2;
            const uint32_t l = lane & 3u;
            const uint8_t sc_b = blk->scales[ib32];
            const float dl = float(blk->d) * (0.5f + float((l < 2u) ? (sc_b & 0x0Fu) : (sc_b >> 4))) * 0.25f;
            const uint16_t g_idx = uint16_t(blk->qs[4u * ib32 + l])
                                 | ((uint16_t(blk->qh[ib32]) << (8u - 2u * l)) & 0x300u);
            const uint2 gu2 = as_type<uint2>(iq2s_grid[g_idx]);
            const uchar4 g0 = as_type<uchar4>(gu2.x);
            const uchar4 g1 = as_type<uchar4>(gu2.y);
            const uint8_t signs = blk->qs[32u + 4u * ib32 + l];
            w[0] = ((signs & 0x01u) ? -dl : dl) * float(g0.x);
            w[1] = ((signs & 0x02u) ? -dl : dl) * float(g0.y);
            w[2] = ((signs & 0x04u) ? -dl : dl) * float(g0.z);
            w[3] = ((signs & 0x08u) ? -dl : dl) * float(g0.w);
            w[4] = ((signs & 0x10u) ? -dl : dl) * float(g1.x);
            w[5] = ((signs & 0x20u) ? -dl : dl) * float(g1.y);
            w[6] = ((signs & 0x40u) ? -dl : dl) * float(g1.z);
            w[7] = ((signs & 0x80u) ? -dl : dl) * float(g1.w);
            break;
        }
        case 18: { // IQ3_XXS (98 B / 256)
            device const block_iq3_xxs * blk = (device const block_iq3_xxs *)(row_ptr + sb * 98u);
            const uint32_t ib32 = lane >> 2;
            const uint32_t l = lane & 3u;
            const uint32_t aux32 = load_u32_le(blk->qs + 64u + 4u * ib32);
            const float db = float(blk->d) * (0.5f + float(aux32 >> 28)) * 0.5f;
            const uint8_t signs = ksigns_iq2xs[(aux32 >> (7u * l)) & 127u];
            const uchar4 g0 = as_type<uchar4>(iq3xxs_grid[blk->qs[8u * ib32 + 2u * l + 0u]]);
            const uchar4 g1 = as_type<uchar4>(iq3xxs_grid[blk->qs[8u * ib32 + 2u * l + 1u]]);
            w[0] = ((signs & 0x01u) ? -db : db) * float(g0.x);
            w[1] = ((signs & 0x02u) ? -db : db) * float(g0.y);
            w[2] = ((signs & 0x04u) ? -db : db) * float(g0.z);
            w[3] = ((signs & 0x08u) ? -db : db) * float(g0.w);
            w[4] = ((signs & 0x10u) ? -db : db) * float(g1.x);
            w[5] = ((signs & 0x20u) ? -db : db) * float(g1.y);
            w[6] = ((signs & 0x40u) ? -db : db) * float(g1.z);
            w[7] = ((signs & 0x80u) ? -db : db) * float(g1.w);
            break;
        }
        case 21: { // IQ3_S (110 B / 256)
            device const block_iq3_s * blk = (device const block_iq3_s *)(row_ptr + sb * 110u);
            const uint32_t ib32 = lane >> 2;
            const uint32_t l = lane & 3u;
            const uint8_t sc_b = blk->scales[ib32 >> 1];
            const float db = float(blk->d) * float(1u + 2u * ((ib32 & 1u) ? (sc_b >> 4) : (sc_b & 0x0Fu)));
            const uint8_t qh_b = blk->qh[ib32];
            const uint16_t idx1 = uint16_t(blk->qs[8u * ib32 + 2u * l + 0u]) | ((uint16_t(qh_b) << (8u - 2u * l)) & 256u);
            const uint16_t idx2 = uint16_t(blk->qs[8u * ib32 + 2u * l + 1u]) | ((uint16_t(qh_b) << (7u - 2u * l)) & 256u);
            const uchar4 g0 = as_type<uchar4>(iq3s_grid[idx1]);
            const uchar4 g1 = as_type<uchar4>(iq3s_grid[idx2]);
            const uint8_t signs = blk->signs[4u * ib32 + l];
            w[0] = ((signs & 0x01u) ? -db : db) * float(g0.x);
            w[1] = ((signs & 0x02u) ? -db : db) * float(g0.y);
            w[2] = ((signs & 0x04u) ? -db : db) * float(g0.z);
            w[3] = ((signs & 0x08u) ? -db : db) * float(g0.w);
            w[4] = ((signs & 0x10u) ? -db : db) * float(g1.x);
            w[5] = ((signs & 0x20u) ? -db : db) * float(g1.y);
            w[6] = ((signs & 0x40u) ? -db : db) * float(g1.z);
            w[7] = ((signs & 0x80u) ? -db : db) * float(g1.w);
            break;
        }
        case 19: { // IQ1_S (50 B / 256)
            device const block_iq1_s * blk = (device const block_iq1_s *)(row_ptr + sb * 50u);
            const uint32_t ib = lane >> 2;
            const uint32_t l  = lane & 3u;
            const uint16_t qh = load_u16_le((device const uint8_t *)(blk->qh + ib));
            const float dl = float(blk->d) * float(2u * ((qh >> 12) & 7u) + 1u);
            const float delta = (qh & 0x8000u) ? -IQ1S_DELTA : IQ1S_DELTA;
            const uint16_t idx = uint16_t(blk->qs[4u * ib + l]) | (((qh >> (3u * l)) & 7u) << 8);
            const uint32_t grid_u32 = iq1s_grid_gpu[idx];
            #pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                const uint32_t b = (grid_u32 >> (8u * j)) & 0xFFu;
                w[j]      = dl * (float(int(b & 0xFu) - 1) + delta);
                w[j + 4u] = dl * (float(int(b >> 4)   - 1) + delta);
            }
            break;
        }
        case 29: { // IQ1_M (56 B / 256)
            device const block_iq1_m * blk = (device const block_iq1_m *)(row_ptr + sb * 56u);
            const uint32_t ib = lane >> 2;
            const uint32_t l = lane & 3u;
            device const uint8_t * scp = (device const uint8_t *)blk->scales;
            const uint16_t sc0 = load_u16_le(scp + 0u);
            const uint16_t sc1 = load_u16_le(scp + 2u);
            const uint16_t sc2 = load_u16_le(scp + 4u);
            const uint16_t sc3 = load_u16_le(scp + 6u);
            const uint16_t d_bits = (sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u);
            const float d = float(as_type<half>(d_bits));
            const uint16_t sc_ib = load_u16_le(scp + 2u * (ib >> 1));
            const uint32_t sc_shift = 6u * (ib & 1u) + ((l < 2u) ? 0u : 3u);
            const float dl = d * float(2u * ((sc_ib >> sc_shift) & 0x7u) + 1u);
            const uint8_t qh_b = blk->qh[2u * ib + (l >> 1)];
            const uint16_t idx = uint16_t(blk->qs[4u * ib + l]) | ((uint16_t(qh_b) << ((l & 1u) ? 4u : 8u)) & 0x700u);
            const float delta = (qh_b & ((l & 1u) ? 0x80u : 0x08u)) ? -IQ1S_DELTA : IQ1S_DELTA;
            const uint32_t grid_u32 = iq1s_grid_gpu[idx];
            // `iq1s_grid_gpu` packs nibbles byte-interleaved: low nibble = elem j, high nibble = elem j+4!
            #pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                const uint32_t b = (grid_u32 >> (8u * j)) & 0xFFu;
                w[j]      = dl * (float(int(b & 0xFu) - 1) + delta);
                w[j + 4u] = dl * (float(int(b >> 4)   - 1) + delta);
            }
            break;
        }
        default: {
            for (uint32_t j = 0; j < 8; ++j) w[j] = 0.0f;
            break;
        }
    }
}

// ============================================================================
// Dynamic 32-Bank Threadgroup SRAM Lookup-Table Staging (All 6 IQ Grid Types!)
// Eliminates AGX Constant-Cache 32-lane divergent LUT serialization in MoE!
// Sized dynamically via `setThreadgroupMemoryLength:atIndex:0` (`1.1–8.0 KiB`)
// and compile-time specialized via `FC_TYPE_A` / `FC_TYPE_B`!
// ============================================================================
inline void stage_single_iq_lut(
    uint tid,
    uint32_t w_type,
    threadgroup uint32_t * tg_lut
) {
    if (w_type == 21u) { // IQ3_S: 512 x u32 = 2,048 B
        for (uint32_t i = tid; i < 512u; i += 128u) {
            tg_lut[i] = iq3s_grid[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else if (w_type == 18u) { // IQ3_XXS: 256 x u32 + 128 x u8 = 1,152 B
        tg_lut[tid]        = iq3xxs_grid[tid];
        tg_lut[tid + 128u] = iq3xxs_grid[tid + 128u];
        ((threadgroup uint8_t *)(tg_lut + 256u))[tid] = ksigns_iq2xs[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else if (w_type == 16u) { // IQ2_XXS: 256 x uint2 + 128 x u8 = 2,176 B
        threadgroup uint2 * t2 = (threadgroup uint2 *)tg_lut;
        t2[tid]        = as_type<uint2>(iq2xxs_grid[tid]);
        t2[tid + 128u] = as_type<uint2>(iq2xxs_grid[tid + 128u]);
        ((threadgroup uint8_t *)(tg_lut + 512u))[tid] = ksigns_iq2xs[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else if (w_type == 17u) { // IQ2_XS: 512 x uint2 + 128 x u8 = 4,224 B
        threadgroup uint2 * t2 = (threadgroup uint2 *)tg_lut;
        for (uint32_t i = tid; i < 512u; i += 128u) {
            t2[i] = as_type<uint2>(iq2xs_grid[i]);
        }
        ((threadgroup uint8_t *)(tg_lut + 1024u))[tid] = ksigns_iq2xs[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else if (w_type == 22u) { // IQ2_S: 1024 x uint2 = 8,192 B
        threadgroup uint2 * t2 = (threadgroup uint2 *)tg_lut;
        for (uint32_t i = tid; i < 1024u; i += 128u) {
            t2[i] = as_type<uint2>(iq2s_grid[i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else if (w_type == 19u || w_type == 29u) { // IQ1_S / IQ1_M: 2048 x u32 = 8,192 B
        for (uint32_t i = tid; i < 2048u; i += 128u) {
            tg_lut[i] = iq1s_grid_gpu[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 256-thread occupancy-safe variant for Macro-Prefill (`qwen4_moe_macro_gate_up/down_simd8x8`):
// Only stages LUTs <= 2,048 B (`IQ3_S` = 2,048 B, `IQ3_XXS` = 1,152 B) so static `14,336 B + LUT <= 16,384 B`,
// strictly preserving `2` TGs/core (`512` threads/core) on Apple M3 Pro across ALL 40 layers!
inline bool macro_type_uses_sram_lut(uint32_t w_type) {
    return (w_type == 21u || w_type == 18u);
}

inline void stage_macro_iq_lut_256(
    uint tid,
    uint32_t w_type,
    threadgroup uint32_t * tg_lut
) {
    if (w_type == 21u) { // IQ3_S: 512 x u32 = 2,048 B (`16,384 B` total SRAM -> `2` TGs/core!)
        tg_lut[tid]        = iq3s_grid[tid];
        tg_lut[tid + 256u] = iq3s_grid[tid + 256u];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else if (w_type == 18u) { // IQ3_XXS: 256 x u32 + 128 x u8 = 1,152 B (`15,488 B` total SRAM -> `2` TGs/core!)
        tg_lut[tid] = iq3xxs_grid[tid];
        if (tid < 128u) {
            ((threadgroup uint8_t *)(tg_lut + 256u))[tid] = ksigns_iq2xs[tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

inline void decode_8_weights_lane_lut(
    uint32_t ggml_type,
    device const uint8_t * row_ptr,
    uint32_t sb,
    uint32_t lane,
    thread float (&w)[8],
    const threadgroup uint32_t * tg_lut
) {
    if (ggml_type == 21u) { // IQ3_S (SRAM 32-bank!)
        device const block_iq3_s * blk = (device const block_iq3_s *)(row_ptr + sb * 110u);
        const uint32_t ib32 = lane >> 2;
        const uint32_t l = lane & 3u;
        const uint8_t sc_b = blk->scales[ib32 >> 1];
        const float db = float(blk->d) * float(1u + 2u * ((ib32 & 1u) ? (sc_b >> 4) : (sc_b & 0x0Fu)));
        const uint8_t qh_b = blk->qh[ib32];
        const uint16_t idx1 = uint16_t(blk->qs[8u * ib32 + 2u * l + 0u]) | ((uint16_t(qh_b) << (8u - 2u * l)) & 256u);
        const uint16_t idx2 = uint16_t(blk->qs[8u * ib32 + 2u * l + 1u]) | ((uint16_t(qh_b) << (7u - 2u * l)) & 256u);
        const uchar4 g0 = as_type<uchar4>(tg_lut[idx1]);
        const uchar4 g1 = as_type<uchar4>(tg_lut[idx2]);
        const uint8_t signs = blk->signs[4u * ib32 + l];
        w[0] = ((signs & 0x01u) ? -db : db) * float(g0.x);
        w[1] = ((signs & 0x02u) ? -db : db) * float(g0.y);
        w[2] = ((signs & 0x04u) ? -db : db) * float(g0.z);
        w[3] = ((signs & 0x08u) ? -db : db) * float(g0.w);
        w[4] = ((signs & 0x10u) ? -db : db) * float(g1.x);
        w[5] = ((signs & 0x20u) ? -db : db) * float(g1.y);
        w[6] = ((signs & 0x40u) ? -db : db) * float(g1.z);
        w[7] = ((signs & 0x80u) ? -db : db) * float(g1.w);
        return;
    }
    if (ggml_type == 18u) { // IQ3_XXS (SRAM 32-bank!)
        device const block_iq3_xxs * blk = (device const block_iq3_xxs *)(row_ptr + sb * 98u);
        const uint32_t ib32 = lane >> 2;
        const uint32_t l = lane & 3u;
        const uint32_t aux32 = load_u32_le(blk->qs + 64u + 4u * ib32);
        const float db = float(blk->d) * (0.5f + float(aux32 >> 28)) * 0.5f;
        const threadgroup uint8_t * tg_ks = (const threadgroup uint8_t *)(tg_lut + 256u);
        const uint8_t signs = tg_ks[(aux32 >> (7u * l)) & 127u];
        const uchar4 g0 = as_type<uchar4>(tg_lut[blk->qs[8u * ib32 + 2u * l + 0u]]);
        const uchar4 g1 = as_type<uchar4>(tg_lut[blk->qs[8u * ib32 + 2u * l + 1u]]);
        w[0] = ((signs & 0x01u) ? -db : db) * float(g0.x);
        w[1] = ((signs & 0x02u) ? -db : db) * float(g0.y);
        w[2] = ((signs & 0x04u) ? -db : db) * float(g0.z);
        w[3] = ((signs & 0x08u) ? -db : db) * float(g0.w);
        w[4] = ((signs & 0x10u) ? -db : db) * float(g1.x);
        w[5] = ((signs & 0x20u) ? -db : db) * float(g1.y);
        w[6] = ((signs & 0x40u) ? -db : db) * float(g1.z);
        w[7] = ((signs & 0x80u) ? -db : db) * float(g1.w);
        return;
    }
    if (ggml_type == 16u) { // IQ2_XXS (SRAM 32-bank!)
        device const block_iq2_xxs * blk = (device const block_iq2_xxs *)(row_ptr + sb * 66u);
        const uint32_t ib32 = lane >> 2;
        const uint32_t l = lane & 3u;
        device const uint8_t * q8 = (device const uint8_t *)(blk->qs + 4u * ib32);
        const uint32_t aux1 = load_u32_le(q8 + 4u);
        const float db = float(blk->d) * (0.5f + float(aux1 >> 28)) * 0.25f;
        const uint2 gu2 = ((const threadgroup uint2 *)tg_lut)[q8[l]];
        const uchar4 g0 = as_type<uchar4>(gu2.x);
        const uchar4 g1 = as_type<uchar4>(gu2.y);
        const threadgroup uint8_t * tg_ks = (const threadgroup uint8_t *)(tg_lut + 512u);
        const uint8_t signs = tg_ks[(aux1 >> (7u * l)) & 127u];
        w[0] = ((signs & 0x01u) ? -db : db) * float(g0.x);
        w[1] = ((signs & 0x02u) ? -db : db) * float(g0.y);
        w[2] = ((signs & 0x04u) ? -db : db) * float(g0.z);
        w[3] = ((signs & 0x08u) ? -db : db) * float(g0.w);
        w[4] = ((signs & 0x10u) ? -db : db) * float(g1.x);
        w[5] = ((signs & 0x20u) ? -db : db) * float(g1.y);
        w[6] = ((signs & 0x40u) ? -db : db) * float(g1.z);
        w[7] = ((signs & 0x80u) ? -db : db) * float(g1.w);
        return;
    }
    if (ggml_type == 17u) { // IQ2_XS (SRAM 32-bank!)
        device const block_iq2_xs * blk = (device const block_iq2_xs *)(row_ptr + sb * 74u);
        const uint32_t ib32 = lane >> 2;
        const uint32_t l = lane & 3u;
        const uint8_t sc_b = blk->scales[ib32];
        const float dl = float(blk->d) * (0.5f + float((l < 2u) ? (sc_b & 0x0Fu) : (sc_b >> 4))) * 0.25f;
        const uint16_t qv = blk->qs[4u * ib32 + l];
        const uint2 gu2 = ((const threadgroup uint2 *)tg_lut)[qv & 511u];
        const uchar4 g0 = as_type<uchar4>(gu2.x);
        const uchar4 g1 = as_type<uchar4>(gu2.y);
        const threadgroup uint8_t * tg_ks = (const threadgroup uint8_t *)(tg_lut + 1024u);
        const uint8_t signs = tg_ks[qv >> 9];
        w[0] = ((signs & 0x01u) ? -dl : dl) * float(g0.x);
        w[1] = ((signs & 0x02u) ? -dl : dl) * float(g0.y);
        w[2] = ((signs & 0x04u) ? -dl : dl) * float(g0.z);
        w[3] = ((signs & 0x08u) ? -dl : dl) * float(g0.w);
        w[4] = ((signs & 0x10u) ? -dl : dl) * float(g1.x);
        w[5] = ((signs & 0x20u) ? -dl : dl) * float(g1.y);
        w[6] = ((signs & 0x40u) ? -dl : dl) * float(g1.z);
        w[7] = ((signs & 0x80u) ? -dl : dl) * float(g1.w);
        return;
    }
    if (ggml_type == 22u) { // IQ2_S (SRAM 32-bank!)
        device const block_iq2_s * blk = (device const block_iq2_s *)(row_ptr + sb * 82u);
        const uint32_t ib32 = lane >> 2;
        const uint32_t l = lane & 3u;
        const uint8_t sc_b = blk->scales[ib32];
        const float dl = float(blk->d) * (0.5f + float((l < 2u) ? (sc_b & 0x0Fu) : (sc_b >> 4))) * 0.25f;
        const uint16_t g_idx = uint16_t(blk->qs[4u * ib32 + l])
                             | ((uint16_t(blk->qh[ib32]) << (8u - 2u * l)) & 0x300u);
        const uint2 gu2 = ((const threadgroup uint2 *)tg_lut)[g_idx];
        const uchar4 g0 = as_type<uchar4>(gu2.x);
        const uchar4 g1 = as_type<uchar4>(gu2.y);
        const uint8_t signs = blk->qs[32u + 4u * ib32 + l];
        w[0] = ((signs & 0x01u) ? -dl : dl) * float(g0.x);
        w[1] = ((signs & 0x02u) ? -dl : dl) * float(g0.y);
        w[2] = ((signs & 0x04u) ? -dl : dl) * float(g0.z);
        w[3] = ((signs & 0x08u) ? -dl : dl) * float(g0.w);
        w[4] = ((signs & 0x10u) ? -dl : dl) * float(g1.x);
        w[5] = ((signs & 0x20u) ? -dl : dl) * float(g1.y);
        w[6] = ((signs & 0x40u) ? -dl : dl) * float(g1.z);
        w[7] = ((signs & 0x80u) ? -dl : dl) * float(g1.w);
        return;
    }
    if (ggml_type == 19u) { // IQ1_S (SRAM 32-bank!)
        device const block_iq1_s * blk = (device const block_iq1_s *)(row_ptr + sb * 50u);
        const uint32_t ib = lane >> 2;
        const uint32_t l  = lane & 3u;
        const uint16_t qh = load_u16_le((device const uint8_t *)(blk->qh + ib));
        const float dl = float(blk->d) * float(2u * ((qh >> 12) & 7u) + 1u);
        const float delta = (qh & 0x8000u) ? -IQ1S_DELTA : IQ1S_DELTA;
        const uint16_t idx = uint16_t(blk->qs[4u * ib + l]) | (((qh >> (3u * l)) & 7u) << 8);
        const uint32_t grid_u32 = tg_lut[idx];
        #pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
            const uint32_t b = (grid_u32 >> (8u * j)) & 0xFFu;
            w[j]      = dl * (float(int(b & 0xFu) - 1) + delta);
            w[j + 4u] = dl * (float(int(b >> 4)   - 1) + delta);
        }
        return;
    }
    if (ggml_type == 29u) { // IQ1_M (SRAM 32-bank!)
        device const block_iq1_m * blk = (device const block_iq1_m *)(row_ptr + sb * 56u);
        const uint32_t ib = lane >> 2;
        const uint32_t l = lane & 3u;
        device const uint8_t * scp = (device const uint8_t *)blk->scales;
        const uint16_t sc0 = load_u16_le(scp + 0u);
        const uint16_t sc1 = load_u16_le(scp + 2u);
        const uint16_t sc2 = load_u16_le(scp + 4u);
        const uint16_t sc3 = load_u16_le(scp + 6u);
        const uint16_t d_bits = (sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u);
        const float d = float(as_type<half>(d_bits));
        const uint16_t sc_ib = load_u16_le(scp + 2u * (ib >> 1));
        const uint32_t sc_shift = 6u * (ib & 1u) + ((l < 2u) ? 0u : 3u);
        const float dl = d * float(2u * ((sc_ib >> sc_shift) & 0x7u) + 1u);
        const uint8_t qh_b = blk->qh[2u * ib + (l >> 1)];
        const uint16_t idx = uint16_t(blk->qs[4u * ib + l]) | ((uint16_t(qh_b) << ((l & 1u) ? 4u : 8u)) & 0x700u);
        const float delta = (qh_b & ((l & 1u) ? 0x80u : 0x08u)) ? -IQ1S_DELTA : IQ1S_DELTA;
        const uint32_t grid_u32 = tg_lut[idx];
        #pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
            const uint32_t b = (grid_u32 >> (8u * j)) & 0xFFu;
            w[j]      = dl * (float(int(b & 0xFu) - 1) + delta);
            w[j + 4u] = dl * (float(int(b >> 4)   - 1) + delta);
        }
        return;
    }
    decode_8_weights_lane(ggml_type, row_ptr, sb, lane, w);
}

inline void decode_8_weights_macro_lut(
    uint32_t ggml_type,
    device const uint8_t * row_ptr,
    uint32_t sb,
    uint32_t lane,
    thread float (&w)[8],
    const threadgroup uint32_t * tg_lut
) {
    if (ggml_type == 21u || ggml_type == 18u) {
        decode_8_weights_lane_lut(ggml_type, row_ptr, sb, lane, w, tg_lut);
    } else {
        decode_8_weights_lane(ggml_type, row_ptr, sb, lane, w);
    }
}

inline void decode_8_weights_half4(
    uint32_t ggml_type,
    device const uint8_t * row_ptr,
    uint32_t sb,
    uint32_t lane,
    thread half4 & w0,
    thread half4 & w1
) {
    switch (ggml_type) {
        case 1: { // F16
            const uint32_t base_k = sb * 256u + lane * 8u;
            device const half4 * hp = (device const half4 *)((device const half *)row_ptr + base_k);
            w0 = hp[0];
            w1 = hp[1];
            break;
        }
        case 8: { // Q8_0 (34 B / 32)
            const uint32_t blk_idx = sb * 8u + (lane >> 2);
            const uint32_t off8 = (lane & 3u) * 8u;
            device const block_q8_0 * blk = (device const block_q8_0 *)(row_ptr + blk_idx * 34u);
            const half dh = blk->d;
            device const uint16_t * q16 = (device const uint16_t *)(blk->qs + off8);
            const uint16_t p0 = q16[0];
            const uint16_t p1 = q16[1];
            const uint16_t p2 = q16[2];
            const uint16_t p3 = q16[3];
            w0 = dh * half4(half(int8_t(p0 & 0xFFu)), half(int8_t(p0 >> 8)), half(int8_t(p1 & 0xFFu)), half(int8_t(p1 >> 8)));
            w1 = dh * half4(half(int8_t(p2 & 0xFFu)), half(int8_t(p2 >> 8)), half(int8_t(p3 & 0xFFu)), half(int8_t(p3 >> 8)));
            break;
        }
        case 42: { // Q2_0 (18 B / 64 — fast half4 path!)
            const uint32_t blk_idx = sb * 4u + (lane >> 3);
            const uint32_t byte_base = (lane & 7u) * 2u;
            device const block_q2_0 * blk = (device const block_q2_0 *)(row_ptr + blk_idx * 18u);
            const half dh = blk->d;
            const uint16_t pair = *(device const uint16_t *)(blk->qs + byte_base);
            w0 = dh * half4(
                half(int((pair >> 0u)  & 3u) - 1),
                half(int((pair >> 2u)  & 3u) - 1),
                half(int((pair >> 4u)  & 3u) - 1),
                half(int((pair >> 6u)  & 3u) - 1)
            );
            w1 = dh * half4(
                half(int((pair >> 8u)  & 3u) - 1),
                half(int((pair >> 10u) & 3u) - 1),
                half(int((pair >> 12u) & 3u) - 1),
                half(int((pair >> 14u) & 3u) - 1)
            );
            break;
        }
        case 10: { // Q2_K (84 B / 256)
            device const block_q2_K * blk = (device const block_q2_K *)(row_ptr + sb * 84u);
            const uint32_t half128 = lane >> 4;
            const uint32_t shift   = ((lane >> 2) & 3u) * 2u;
            const uint32_t q_off   = half128 * 32u + (lane & 3u) * 8u;
            const uint8_t  sc      = blk->scales[lane >> 1];
            const float    dl      = float(blk->d) * float(sc & 0x0Fu);
            const float    ml      = float(blk->dmin) * float(sc >> 4);
            device const uint16_t * q16 = (device const uint16_t *)(blk->qs + q_off);
            const uint16_t p0 = q16[0];
            const uint16_t p1 = q16[1];
            const uint16_t p2 = q16[2];
            const uint16_t p3 = q16[3];
            const float4 qv0 = float4(
                float(((p0 & 0xFFu) >> shift) & 3u), float(((p0 >> 8) >> shift) & 3u),
                float(((p1 & 0xFFu) >> shift) & 3u), float(((p1 >> 8) >> shift) & 3u)
            );
            const float4 qv1 = float4(
                float(((p2 & 0xFFu) >> shift) & 3u), float(((p2 >> 8) >> shift) & 3u),
                float(((p3 & 0xFFu) >> shift) & 3u), float(((p3 >> 8) >> shift) & 3u)
            );
            w0 = half4(fma(float4(dl), qv0, float4(-ml)));
            w1 = half4(fma(float4(dl), qv1, float4(-ml)));
            break;
        }
        case 11: { // Q3_K (110 B / 256 — fast half4 path!)
            device const block_q3_K * blk = (device const block_q3_K *)(row_ptr + sb * 110u);
            const uint32_t half128 = lane >> 4;
            const uint32_t shift   = ((lane >> 2) & 3u) * 2u;
            const uint32_t l_in_32 = (lane & 3u) * 8u;
            const uint32_t q_off   = half128 * 32u + l_in_32;
            const uint8_t  m_bit   = uint8_t(1u << (lane >> 2));
            const uint32_t is      = lane >> 1;
            const uint32_t low4    = (is < 8u) ? (uint32_t(blk->scales[is]) & 0x0Fu)
                                               : ((uint32_t(blk->scales[is - 8u]) >> 4u) & 0x0Fu);
            const uint32_t hi2     = (uint32_t(blk->scales[8u + (is & 3u)]) >> (2u * (is >> 2u))) & 0x03u;
            const half     dl      = half(float(blk->d) * float(int(low4 | (hi2 << 4u)) - 32));
            device const uint16_t * q16  = (device const uint16_t *)(blk->qs + q_off);
            device const uint16_t * hm16 = (device const uint16_t *)(blk->hmask + l_in_32);
            const uint16_t qp0 = q16[0], hp0 = hm16[0];
            const uint16_t qp1 = q16[1], hp1 = hm16[1];
            const uint16_t qp2 = q16[2], hp2 = hm16[2];
            const uint16_t qp3 = q16[3], hp3 = hm16[3];
            w0 = half4(dl) * half4(
                half(int(((qp0 & 0xFFu) >> shift) & 3u) - (((hp0 & 0xFFu) & m_bit) ? 0 : 4)),
                half(int(((qp0 >> 8)    >> shift) & 3u) - (((hp0 >> 8)    & m_bit) ? 0 : 4)),
                half(int(((qp1 & 0xFFu) >> shift) & 3u) - (((hp1 & 0xFFu) & m_bit) ? 0 : 4)),
                half(int(((qp1 >> 8)    >> shift) & 3u) - (((hp1 >> 8)    & m_bit) ? 0 : 4))
            );
            w1 = half4(dl) * half4(
                half(int(((qp2 & 0xFFu) >> shift) & 3u) - (((hp2 & 0xFFu) & m_bit) ? 0 : 4)),
                half(int(((qp2 >> 8)    >> shift) & 3u) - (((hp2 >> 8)    & m_bit) ? 0 : 4)),
                half(int(((qp3 & 0xFFu) >> shift) & 3u) - (((hp3 & 0xFFu) & m_bit) ? 0 : 4)),
                half(int(((qp3 >> 8)    >> shift) & 3u) - (((hp3 >> 8)    & m_bit) ? 0 : 4))
            );
            break;
        }
        case 12: { // Q4_K (144 B / 256 — compute dl*q - ml in FP32 to prevent FP16 cancellation!)
            device const block_q4_K * blk = (device const block_q4_K *)(row_ptr + sb * 144u);
            const uint32_t is = lane >> 2;
            const uint32_t chunk64 = is >> 1;
            const uint32_t shift = (is & 1u) * 4u;
            const uint32_t q_off = chunk64 * 32u + (lane & 3u) * 8u;
            uint8_t sc, m;
            get_scale_min_k4_metal(is, blk->scales, sc, m);
            const float dl = float(blk->d) * float(sc);
            const float ml = float(blk->dmin) * float(m);
            device const uint16_t * q16 = (device const uint16_t *)(blk->qs + q_off);
            const uint16_t p0 = q16[0];
            const uint16_t p1 = q16[1];
            const uint16_t p2 = q16[2];
            const uint16_t p3 = q16[3];
            const float4 qv0 = float4(
                float(((p0 & 0xFFu) >> shift) & 0x0Fu), float(((p0 >> 8) >> shift) & 0x0Fu),
                float(((p1 & 0xFFu) >> shift) & 0x0Fu), float(((p1 >> 8) >> shift) & 0x0Fu)
            );
            const float4 qv1 = float4(
                float(((p2 & 0xFFu) >> shift) & 0x0Fu), float(((p2 >> 8) >> shift) & 0x0Fu),
                float(((p3 & 0xFFu) >> shift) & 0x0Fu), float(((p3 >> 8) >> shift) & 0x0Fu)
            );
            w0 = half4(fma(float4(dl), qv0, float4(-ml)));
            w1 = half4(fma(float4(dl), qv1, float4(-ml)));
            break;
        }
        case 3: { // Q4_1 (20 B / 32 -> fast half4 path for simdgroup_half8x8 GEMM, FP32 fma avoids cancellation!)
            const uint32_t blk_idx = sb * 8u + (lane >> 2);
            const uint32_t sub = lane & 3u;
            device const block_q4_1 * blk = (device const block_q4_1 *)(row_ptr + blk_idx * 20u);
            const float df = float(blk->d);
            const float mf = float(blk->m);
            const uint32_t q_off = (sub & 1u) * 8u;
            const uint32_t shift = (sub >= 2u) ? 4u : 0u;
            device const uint16_t * q16 = (device const uint16_t *)(blk->qs + q_off);
            const uint16_t p0 = q16[0], p1 = q16[1], p2 = q16[2], p3 = q16[3];
            const float4 qv0 = float4(
                float(((p0 & 0xFFu) >> shift) & 0x0Fu), float(((p0 >> 8) >> shift) & 0x0Fu),
                float(((p1 & 0xFFu) >> shift) & 0x0Fu), float(((p1 >> 8) >> shift) & 0x0Fu)
            );
            const float4 qv1 = float4(
                float(((p2 & 0xFFu) >> shift) & 0x0Fu), float(((p2 >> 8) >> shift) & 0x0Fu),
                float(((p3 & 0xFFu) >> shift) & 0x0Fu), float(((p3 >> 8) >> shift) & 0x0Fu)
            );
            w0 = half4(fma(float4(df), qv0, float4(mf)));
            w1 = half4(fma(float4(df), qv1, float4(mf)));
            break;
        }
        case 14: { // Q6_K (210 B / 256)
            device const block_q6_K * blk = (device const block_q6_K *)(row_ptr + sb * 210u);
            const uint32_t half128 = lane >> 4;
            const uint32_t quad32 = (lane >> 2) & 3u;
            const uint32_t l_base = (lane & 3u) * 8u;
            const uint32_t is = l_base >> 4;
            const half dl = half(float(blk->d) * float(blk->scales[half128 * 8u + is + quad32 * 2u]));
            const uint32_t ql_off = half128 * 64u + (quad32 & 1u) * 32u + l_base;
            const uint32_t ql_shift = (quad32 >= 2u) ? 4u : 0u;
            const uint32_t qh_off = half128 * 32u + l_base;
            const uint32_t qh_shift = quad32 * 2u;
            device const uint16_t * ql16 = (device const uint16_t *)(blk->ql + ql_off);
            device const uint16_t * qh16 = (device const uint16_t *)(blk->qh + qh_off);
            const uint16_t pl0 = ql16[0], ph0 = qh16[0];
            const uint16_t pl1 = ql16[1], ph1 = qh16[1];
            const uint16_t pl2 = ql16[2], ph2 = qh16[2];
            const uint16_t pl3 = ql16[3], ph3 = qh16[3];
            w0 = half4(dl) * half4(
                half(int((((pl0 & 0xFFu) >> ql_shift) & 0x0Fu) | ((((ph0 & 0xFFu) >> qh_shift) & 3u) << 4u)) - 32),
                half(int((((pl0 >> 8)    >> ql_shift) & 0x0Fu) | ((((ph0 >> 8)    >> qh_shift) & 3u) << 4u)) - 32),
                half(int((((pl1 & 0xFFu) >> ql_shift) & 0x0Fu) | ((((ph1 & 0xFFu) >> qh_shift) & 3u) << 4u)) - 32),
                half(int((((pl1 >> 8)    >> ql_shift) & 0x0Fu) | ((((ph1 >> 8)    >> qh_shift) & 3u) << 4u)) - 32)
            );
            w1 = half4(dl) * half4(
                half(int((((pl2 & 0xFFu) >> ql_shift) & 0x0Fu) | ((((ph2 & 0xFFu) >> qh_shift) & 3u) << 4u)) - 32),
                half(int((((pl2 >> 8)    >> ql_shift) & 0x0Fu) | ((((ph2 >> 8)    >> qh_shift) & 3u) << 4u)) - 32),
                half(int((((pl3 & 0xFFu) >> ql_shift) & 0x0Fu) | ((((ph3 & 0xFFu) >> qh_shift) & 3u) << 4u)) - 32),
                half(int((((pl3 >> 8)    >> ql_shift) & 0x0Fu) | ((((ph3 >> 8)    >> qh_shift) & 3u) << 4u)) - 32)
            );
            break;
        }
        case 18: { // IQ3_XXS (98 B / 256)
            device const block_iq3_xxs * blk = (device const block_iq3_xxs *)(row_ptr + sb * 98u);
            const uint32_t ib32 = lane >> 2;
            const uint32_t l = lane & 3u;
            const uint32_t aux32 = load_u32_le(blk->qs + 64u + 4u * ib32);
            const half db = half(float(blk->d) * (0.5f + float(aux32 >> 28)) * 0.5f);
            const uint8_t signs = ksigns_iq2xs[(aux32 >> (7u * l)) & 127u];
            const uchar4 g0 = as_type<uchar4>(iq3xxs_grid[blk->qs[8u * ib32 + 2u * l + 0u]]);
            const uchar4 g1 = as_type<uchar4>(iq3xxs_grid[blk->qs[8u * ib32 + 2u * l + 1u]]);
            const half4 s0 = select(half4(db), half4(-db), bool4((signs & 0x01u) != 0u, (signs & 0x02u) != 0u, (signs & 0x04u) != 0u, (signs & 0x08u) != 0u));
            const half4 s1 = select(half4(db), half4(-db), bool4((signs & 0x10u) != 0u, (signs & 0x20u) != 0u, (signs & 0x40u) != 0u, (signs & 0x80u) != 0u));
            w0 = s0 * half4(g0);
            w1 = s1 * half4(g1);
            break;
        }
        case 21: { // IQ3_S (110 B / 256)
            device const block_iq3_s * blk = (device const block_iq3_s *)(row_ptr + sb * 110u);
            const uint32_t ib32 = lane >> 2;
            const uint32_t l = lane & 3u;
            const uint8_t sc_b = blk->scales[ib32 >> 1];
            const half db = half(float(blk->d) * float(1u + 2u * ((ib32 & 1u) ? (sc_b >> 4) : (sc_b & 0x0Fu))));
            const uint8_t qh_b = blk->qh[ib32];
            const uint16_t idx1 = uint16_t(blk->qs[8u * ib32 + 2u * l + 0u]) | ((uint16_t(qh_b) << (8u - 2u * l)) & 256u);
            const uint16_t idx2 = uint16_t(blk->qs[8u * ib32 + 2u * l + 1u]) | ((uint16_t(qh_b) << (7u - 2u * l)) & 256u);
            const uchar4 g0 = as_type<uchar4>(iq3s_grid[idx1]);
            const uchar4 g1 = as_type<uchar4>(iq3s_grid[idx2]);
            const uint8_t signs = blk->signs[4u * ib32 + l];
            const half4 s0 = select(half4(db), half4(-db), bool4((signs & 0x01u) != 0u, (signs & 0x02u) != 0u, (signs & 0x04u) != 0u, (signs & 0x08u) != 0u));
            const half4 s1 = select(half4(db), half4(-db), bool4((signs & 0x10u) != 0u, (signs & 0x20u) != 0u, (signs & 0x40u) != 0u, (signs & 0x80u) != 0u));
            w0 = s0 * half4(g0);
            w1 = s1 * half4(g1);
            break;
        }
        default: {
            float wf[8];
            decode_8_weights_lane(ggml_type, row_ptr, sb, lane, wf);
            w0 = half4(half(wf[0]), half(wf[1]), half(wf[2]), half(wf[3]));
            w1 = half4(half(wf[4]), half(wf[5]), half(wf[6]), half(wf[7]));
            break;
        }
    }
}

inline void decode_8_weights_macro_lut_half4(
    uint32_t ggml_type,
    device const uint8_t * row_ptr,
    uint32_t sb,
    uint32_t lane,
    thread half4 & w0,
    thread half4 & w1,
    const threadgroup uint32_t * tg_lut
) {
    if (ggml_type == 21u) {
        device const block_iq3_s * blk = (device const block_iq3_s *)(row_ptr + sb * 110u);
        const uint32_t ib32 = lane >> 2;
        const uint32_t l = lane & 3u;
        const uint8_t sc_b = blk->scales[ib32 >> 1];
        const half db = half(float(blk->d) * float(1u + 2u * ((ib32 & 1u) ? (sc_b >> 4) : (sc_b & 0x0Fu))));
        const uint8_t qh_b = blk->qh[ib32];
        const uint16_t idx1 = uint16_t(blk->qs[8u * ib32 + 2u * l + 0u]) | ((uint16_t(qh_b) << (8u - 2u * l)) & 256u);
        const uint16_t idx2 = uint16_t(blk->qs[8u * ib32 + 2u * l + 1u]) | ((uint16_t(qh_b) << (7u - 2u * l)) & 256u);
        const uchar4 g0 = as_type<uchar4>(tg_lut[idx1]);
        const uchar4 g1 = as_type<uchar4>(tg_lut[idx2]);
        const uint8_t signs = blk->signs[4u * ib32 + l];
        const half4 s0 = select(half4(db), half4(-db), bool4((signs & 0x01u) != 0u, (signs & 0x02u) != 0u, (signs & 0x04u) != 0u, (signs & 0x08u) != 0u));
        const half4 s1 = select(half4(db), half4(-db), bool4((signs & 0x10u) != 0u, (signs & 0x20u) != 0u, (signs & 0x40u) != 0u, (signs & 0x80u) != 0u));
        w0 = s0 * half4(g0);
        w1 = s1 * half4(g1);
        return;
    }
    if (ggml_type == 18u) {
        device const block_iq3_xxs * blk = (device const block_iq3_xxs *)(row_ptr + sb * 98u);
        const uint32_t ib32 = lane >> 2;
        const uint32_t l = lane & 3u;
        const uint32_t aux32 = load_u32_le(blk->qs + 64u + 4u * ib32);
        const half db = half(float(blk->d) * (0.5f + float(aux32 >> 28)) * 0.5f);
        const threadgroup uint8_t * tg_ks = (const threadgroup uint8_t *)(tg_lut + 256u);
        const uint8_t signs = tg_ks[(aux32 >> (7u * l)) & 127u];
        const uchar4 g0 = as_type<uchar4>(tg_lut[blk->qs[8u * ib32 + 2u * l + 0u]]);
        const uchar4 g1 = as_type<uchar4>(tg_lut[blk->qs[8u * ib32 + 2u * l + 1u]]);
        const half4 s0 = select(half4(db), half4(-db), bool4((signs & 0x01u) != 0u, (signs & 0x02u) != 0u, (signs & 0x04u) != 0u, (signs & 0x08u) != 0u));
        const half4 s1 = select(half4(db), half4(-db), bool4((signs & 0x10u) != 0u, (signs & 0x20u) != 0u, (signs & 0x40u) != 0u, (signs & 0x80u) != 0u));
        w0 = s0 * half4(g0);
        w1 = s1 * half4(g1);
        return;
    }
    decode_8_weights_half4(ggml_type, row_ptr, sb, lane, w0, w1);
}

// ============================================================================
// 1. Threadgroup-Staged Batched-K (K = 1..4) Quantized GEMM (`qwen4_qgemm_batch_k`)
//    8 SIMD-groups (256 threads = 8 output rows/TG) cooperatively stage `x` into
//    threadgroup memory ONCE (`8x` reduction in activation device memory traffic!).
// ============================================================================
constant uint32_t FC_TYPE_A   [[function_constant(0)]];
constant uint32_t FC_TYPE_B   [[function_constant(1)]];
constant bool     FC_FP16_ACC [[function_constant(2)]];
constant bool HAS_FC_A     = is_function_constant_defined(FC_TYPE_A);
constant bool HAS_FC_B     = is_function_constant_defined(FC_TYPE_B);
constant bool USE_FP16_ACC = is_function_constant_defined(FC_FP16_ACC) ? FC_FP16_ACC : false;


inline float layer_jacobian_kappa_sq_metal(uint32_t layer_idx) {
    if (layer_idx < 4u || layer_idx >= 36u) return 1.80f; // Lexical & Output Formatting Boundaries
    if (layer_idx < 8u || layer_idx >= 32u) return 1.25f; // Transition Zones
    return 0.62f;                                         // Flat 4-Stream Hyper-Connection Knowledge Manifold
}

inline uint32_t ring_parent_nibble(uint32_t parent_packed, uint32_t t) {
    return (parent_packed >> (t * 4u)) & 0xFu;
}

inline uint32_t ring_src_slot_zr(uint32_t base_slot, uint32_t ring_slots, uint32_t parent_packed, uint32_t t) {
    const uint32_t p_nib = ring_parent_nibble(parent_packed, t);
    return (p_nib == 0xFu) ? base_slot : ((base_slot + 1u + p_nib) % ring_slots);
}

inline uint32_t ring_dst_slot_zr(uint32_t base_slot, uint32_t ring_slots, uint32_t t) {
    return (base_slot + 1u + t) % ring_slots;
}

#endif // QWEN4_VERIFY_COMMON_DEQUANT_H
