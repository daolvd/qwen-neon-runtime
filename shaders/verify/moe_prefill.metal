#include "common_dequant.h"

// Grid: (1, 1, 1), Threadgroup: 256 threads (`8` SIMD-groups)
// Routes ALL `n_batch <= 64` prefill tokens into 2 sorted CSR buckets (`small <= 8`, `large >= 9`)!
// Supports Split-Phase Async NVMe Overlap (`check_miss = 1` resident + exact post-load `alpha_mmse`, `check_miss = 2` cold-only)!
kernel void qwen4_gpu_router_invert_b64(
    device uint8_t               * act_arena         [[buffer(0)]],
    device const uint64_t        * gpu_offset_table  [[buffer(1)]],
    constant GpuRouterB64Params  & p                 [[buffer(2)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    device ClusterMissInfo * miss_info = (device ClusterMissInfo *)(act_arena + p.miss_info_byte_offset);

    threadgroup atomic_uint tg_exp_cnt[256];
    threadgroup atomic_uint tg_will_load[8];
    threadgroup uint16_t    tg_tok_eid[512];
    threadgroup float       tg_tok_w[512];
    threadgroup uint32_t    tg_sg_cnt_tot[8];
    threadgroup uint32_t    tg_sg_sm_tot[8];
    threadgroup uint32_t    tg_sg_lg_tot[8];

    atomic_store_explicit(&tg_exp_cnt[tid], 0u, memory_order_relaxed);
    if (tid < 8u) {
        atomic_store_explicit(&tg_will_load[tid], 0u, memory_order_relaxed);
    }
    tg_tok_eid[tid]        = 0xFFFFu;
    tg_tok_eid[tid + 256u] = 0xFFFFu;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 2A: Exact Top-8 Softmax + Cross-Token Cold Miss Union (`tg_will_load`)!
    for (uint32_t tok = sg; tok < p.n_batch; tok += 8u) {
        device const float * r_row = (device const float *)(act_arena + p.logits_byte_offset) + tok * 256u;

        float cand_v[8];
        for (uint32_t k = 0; k < 8u; ++k) {
            cand_v[k] = r_row[lane + k * 32u];
        }

        uint32_t top_eid[8];
        float    top_val[8];
        for (uint32_t pick = 0; pick < 8u; ++pick) {
            float best_local_v = -1e30f;
            uint32_t best_local_k = 0u;
            for (uint32_t k = 0; k < 8u; ++k) {
                if (cand_v[k] > best_local_v) {
                    best_local_v = cand_v[k];
                    best_local_k = k;
                }
            }
            const float max_v = simd_max(best_local_v);
            const uint32_t win_lane = simd_min((best_local_v == max_v) ? uint32_t(lane) : 31u);
            const uint32_t win_k = simd_broadcast(best_local_k, ushort(win_lane));
            top_eid[pick] = win_lane + win_k * 32u;
            top_val[pick] = max_v;
            if (lane == win_lane) {
                cand_v[win_k] = -1e30f;
            }
        }

        if (lane == 0u) {
            const float max_l = top_val[0];
            float probs8[8];
            float sum8 = 0.0f;
            for (uint32_t i = 0; i < 8u; ++i) {
                probs8[i] = exp(top_val[i] - max_l);
                sum8 += probs8[i];
            }
            const float inv8 = 1.0f / max(sum8, 1e-20f);
            for (uint32_t i = 0; i < 8u; ++i) {
                probs8[i] *= inv8;
                tg_tok_eid[tok * 8u + i] = uint16_t(top_eid[i]);
                tg_tok_w[tok * 8u + i]   = probs8[i];
            }

            bool in_ram_arr[8];
            float kept_mass = 0.0f;
            float missed_sq = 0.0f;
            uint32_t kept_cnt = 0u;
            uint32_t missed_mandatory = 0u;
            const bool exact_top8 = (p.min_gate_mass >= 0.99f);
            const float min_tail_p = exact_top8 ? 0.0f : 0.012f;

            for (uint32_t i = 0; i < 8u; ++i) {
                const uint32_t eid = top_eid[i];
                const bool in_ram = (gpu_offset_table[p.table_base_idx + eid] != 0xFFFFFFFFFFFFFFFFull);
                in_ram_arr[i] = in_ram;

                if (p.layer_idx < 40u && probs8[i] >= 0.18f && (in_ram || p.check_miss == 1u)) {
                    atomic_fetch_or_explicit(
                        &miss_info->high_mass_bitmap[p.layer_idx * 8u + (eid >> 5)],
                        (1u << (eid & 31u)),
                        memory_order_relaxed
                    );
                }

                if (in_ram && (exact_top8 || i < p.mandatory_k || probs8[i] >= min_tail_p)) {
                    kept_mass += probs8[i];
                    kept_cnt += 1u;
                } else {
                    missed_sq += probs8[i] * probs8[i];
                    if (!in_ram && (exact_top8 || i < p.mandatory_k)) {
                        missed_mandatory += 1u;
                    }
                }
            }

            if (p.check_miss == 1u) {
                const float rho = 0.14f;
                const float kappa_sq = layer_jacobian_kappa_sq_metal(p.layer_idx);
                const float one_minus_m = 1.0f - kept_mass;
                const float delta_sq = (1.0f - rho) * missed_sq + rho * (one_minus_m * one_minus_m);
                const float e_kl = kappa_sq * delta_sq;

                const float tau_sync = (p.mandatory_k >= 6u) ? 0.085f : 0.160f;
                const bool need_sync_replay = exact_top8
                    ? (missed_mandatory > 0u)
                    : ((p.min_gate_mass > 0.5f)
                        ? (missed_mandatory > 0u && kept_mass < p.min_gate_mass)
                        : ((missed_mandatory > 0u && e_kl > tau_sync) || (kept_cnt == 0u && missed_mandatory > 0u)));

                if (need_sync_replay) {
                    float sim_mass = kept_mass;
                    float sim_missed_sq = missed_sq;
                    const uint32_t lim_k = (exact_top8 || p.min_gate_mass > 0.5f) ? 8u : p.mandatory_k;
                    for (uint32_t i = 0; i < lim_k; ++i) {
                        if (!in_ram_arr[i]) {
                            const uint32_t eid = top_eid[i];
                            const uint32_t bit = 1u << (eid & 31u);
                            if (p.layer_idx < 40u) {
                                atomic_fetch_or_explicit(
                                    &miss_info->missing_bitmap[p.layer_idx * 8u + (eid >> 5)],
                                    bit,
                                    memory_order_relaxed
                                );
                            }
                            atomic_fetch_or_explicit(&tg_will_load[eid >> 5], bit, memory_order_relaxed);
                            sim_mass += probs8[i];
                            sim_missed_sq = max(0.0f, sim_missed_sq - probs8[i] * probs8[i]);
                            if (!exact_top8) {
                                if (p.min_gate_mass > 0.5f) {
                                    if (sim_mass >= p.min_gate_mass) break;
                                } else {
                                    const float rem_m = max(0.0f, 1.0f - sim_mass);
                                    const float sim_ekl = kappa_sq * ((1.0f - rho) * sim_missed_sq + rho * (rem_m * rem_m));
                                    if (sim_ekl <= tau_sync * 0.80f) break;
                                }
                            }
                        }
                    }
                    atomic_fetch_min_explicit(&miss_info->first_miss_layer, p.layer_idx, memory_order_relaxed);
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 2B: All `n_batch <= 64` tokens compute bit-exact post-load `alpha_mmse` in parallel (`1` thread/token)!
    if (tid < p.n_batch) {
        const uint32_t tok = tid;
        uint32_t will_mask[8];
        for (uint32_t w_i = 0; w_i < 8u; ++w_i) {
            will_mask[w_i] = (p.check_miss == 1u)
                ? atomic_load_explicit(&tg_will_load[w_i], memory_order_relaxed)
                : 0u;
        }

        float eff_mass = 0.0f;
        float eff_sq   = 0.0f;
        uint32_t eff_cnt = 0u;
        bool emit_in_ram[8];
        uint16_t eids[8];
        float probs[8];

        const bool exact_top8 = (p.min_gate_mass >= 0.99f);
        const float min_tail_p = exact_top8 ? 0.0f : 0.012f;
        for (uint32_t i = 0; i < 8u; ++i) {
            const uint16_t eid = tg_tok_eid[tok * 8u + i];
            const float pr     = tg_tok_w[tok * 8u + i];
            eids[i]  = eid;
            probs[i] = pr;
            const bool in_ram = (gpu_offset_table[p.table_base_idx + eid] != 0xFFFFFFFFFFFFFFFFull);
            const bool will_load = ((will_mask[eid >> 5] & (1u << (eid & 31u))) != 0u);
            const bool keep_prob = exact_top8 || i < p.mandatory_k || pr >= min_tail_p;
            emit_in_ram[i] = in_ram && keep_prob;
            if ((in_ram || will_load) && keep_prob) {
                eff_mass += pr;
                eff_sq   += pr * pr;
                eff_cnt  += 1u;
            }
        }

        float alpha_mmse = 1.0f;
        if (eff_cnt > 0u && eff_cnt < 8u) {
            const float rho = 0.14f;
            const float lambda_ridge = 0.018f;
            const float eff_one_m = max(0.0f, 1.0f - eff_mass);
            const float num = (1.0f - rho) * eff_sq + rho * eff_mass;
            const float den = (1.0f - rho) * eff_sq + rho * (eff_mass * eff_mass)
                            + lambda_ridge * (eff_one_m * eff_one_m);
            alpha_mmse = min(num / max(den, 1e-12f), 2.15f);
        }

        const bool cold_only = (p.check_miss == 2u);
        for (uint32_t i = 0; i < 8u; ++i) {
            const uint32_t eid = eids[i];
            const bool take = emit_in_ram[i]
                && (!cold_only || ((p.cold_mask[eid >> 5] & (1u << (eid & 31u))) != 0u));
            if (take) {
                tg_tok_w[tok * 8u + i] = probs[i] * alpha_mmse;
                atomic_fetch_add_explicit(&tg_exp_cnt[eid], 1u, memory_order_relaxed);
            } else {
                tg_tok_eid[tok * 8u + i] = 0xFFFFu;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Deterministic sorted exclusive prefix sums over experts `0..255` into Small (`1..8`) & Large (`9..64`) buckets!
    const uint32_t cnt        = atomic_load_explicit(&tg_exp_cnt[tid], memory_order_relaxed);
    const uint32_t is_small   = (cnt > 0u && cnt <= 8u) ? 1u : 0u;
    const uint32_t is_large   = (cnt >= 9u) ? 1u : 0u;

    const uint32_t pair_in_sg = simd_prefix_exclusive_sum(cnt);
    const uint32_t pair_sg    = simd_sum(cnt);
    const uint32_t sm_in_sg   = simd_prefix_exclusive_sum(is_small);
    const uint32_t sm_sg      = simd_sum(is_small);
    const uint32_t lg_in_sg   = simd_prefix_exclusive_sum(is_large);
    const uint32_t lg_sg      = simd_sum(is_large);

    if (lane == 0u) {
        tg_sg_cnt_tot[sg] = pair_sg;
        tg_sg_sm_tot[sg]  = sm_sg;
        tg_sg_lg_tot[sg]  = lg_sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t pair_base = 0u, sm_base = 0u, lg_base = 0u;
    for (uint32_t s = 0; s < sg; ++s) {
        pair_base += tg_sg_cnt_tot[s];
        sm_base   += tg_sg_sm_tot[s];
        lg_base   += tg_sg_lg_tot[s];
    }
    const uint32_t my_pair_off = pair_base + pair_in_sg;
    atomic_store_explicit(&tg_exp_cnt[tid], my_pair_off, memory_order_relaxed);

    if (cnt > 0u) {
        if (p.layer_idx < 40u) {
            atomic_fetch_or_explicit(
                &miss_info->used_bitmap[p.layer_idx * 8u + (tid >> 5)],
                (1u << (tid & 31u)),
                memory_order_relaxed
            );
        }
        const uint64_t slot_off = gpu_offset_table[p.table_base_idx + tid];
        if (is_small != 0u) {
            device PrefillMoeExpertDesc * descs = (device PrefillMoeExpertDesc *)(act_arena + p.small_descs_byte_offset);
            const uint32_t idx = sm_base + sm_in_sg;
            descs[idx].slot_byte_offset = slot_off;
            descs[idx].pair_offset      = my_pair_off;
            descs[idx].pair_count       = cnt;
        } else {
            device PrefillMoeExpertDesc * descs = (device PrefillMoeExpertDesc *)(act_arena + p.large_descs_byte_offset);
            const uint32_t idx = lg_base + lg_in_sg;
            if (idx < 64u) {
                descs[idx].slot_byte_offset = slot_off;
                descs[idx].pair_offset      = my_pair_off;
                descs[idx].pair_count       = cnt;
            }
        }
    }
    if (tid == 0u) {
        uint32_t tot_sm = 0u, tot_lg = 0u;
        for (uint32_t s = 0; s < 8u; ++s) {
            tot_sm += tg_sg_sm_tot[s];
            tot_lg += tg_sg_lg_tot[s];
        }
        const uint32_t clamped_lg = min(tot_lg, 64u);
        device uint32_t * counts = (device uint32_t *)(act_arena + p.counts_byte_offset);
        counts[0] = tot_sm;
        counts[1] = clamped_lg;
        // Write MTLDispatchThreadgroupsIndirectArguments for Bucket-S (+16 B) & Bucket-L (+32 B)
        counts[4]  = (p.inter_size + 3u) / 4u;
        counts[5]  = tot_sm;
        counts[6]  = 1u;
        counts[8]  = (p.inter_size + 15u) / 16u;
        counts[9]  = clamped_lg;
        counts[10] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device PrefillMoePair * pairs = (device PrefillMoePair *)(act_arena + p.pairs_byte_offset);
    const uint32_t n_slots = p.n_batch * 8u;
    for (uint32_t idx = tid; idx < n_slots; idx += 256u) {
        const uint16_t eid = tg_tok_eid[idx];
        if (eid < 256u) {
            const uint32_t dst = atomic_fetch_add_explicit(&tg_exp_cnt[eid], 1u, memory_order_relaxed);
            pairs[dst].tok_idx = idx >> 3;
            pairs[dst].weight  = tg_tok_w[idx];
        }
    }
}

// Bucket-S (`cnt = 1..8`): ZERO-SRAM pure-register Gate+Up+SiLU (`100%` GPU occupancy, `1x` weight read!)
// Grid: (inter_size / 4 = 128, 256, 1), Threadgroup: 128 threads (`4` SGs)
kernel void qwen4_moe_prefill_gate_up_small_b64(
    device const uint8_t         * expert_arena [[buffer(0)]],
    device uint8_t               * act_arena    [[buffer(1)]],
    constant PrefillMoeB64Params & p            [[buffer(2)]],
    uint3  tg_pos [[threadgroup_position_in_grid]],
    uint   sg_id  [[simdgroup_index_in_threadgroup]],
    uint   lane   [[thread_index_in_simdgroup]]
) {
    const uint32_t u_idx = tg_pos.y;
    const uint32_t num_small = ((device const uint32_t *)(act_arena + p.counts_byte_offset))[0];
    const uint32_t row_idx = tg_pos.x * 4u + sg_id;
    if (u_idx >= num_small || row_idx >= p.inter_size) return;

    const PrefillMoeExpertDesc desc = ((device const PrefillMoeExpertDesc *)(act_arena + p.small_descs_byte_offset))[u_idx];
    const uint32_t cnt = desc.pair_count;
    if (cnt == 0u) return;

    device const PrefillMoePair * pairs = (device const PrefillMoePair *)(act_arena + p.pairs_byte_offset) + desc.pair_offset;
    const uint32_t g_type = HAS_FC_A ? FC_TYPE_A : p.gate_type;
    const uint32_t u_type = HAS_FC_B ? FC_TYPE_B : p.up_type;
    const uint32_t gate_stride = ggml_row_bytes_metal(g_type, p.hidden_size);
    const uint32_t up_stride   = ggml_row_bytes_metal(u_type, p.hidden_size);

    device const uint8_t * gate_row = expert_arena + desc.slot_byte_offset + uint64_t(row_idx) * uint64_t(gate_stride);
    device const uint8_t * up_row   = expert_arena + desc.slot_byte_offset + uint64_t(p.gate_bytes) + uint64_t(row_idx) * uint64_t(up_stride);
    device const float4  * x4_base  = (device const float4 *)(act_arena + p.x_byte_offset);
    device float         * inter_base = (device float *)(act_arena + p.inter_byte_offset) + desc.pair_offset * p.inter_size;

    const uint32_t n_sb = p.hidden_size / 256u;
    const uint32_t x_stride4 = p.hidden_size / 4u;
    const uint32_t t0 = pairs[0].tok_idx;
    const uint32_t t1 = (cnt > 1u) ? pairs[1].tok_idx : t0;
    const uint32_t t2 = (cnt > 2u) ? pairs[2].tok_idx : t0;
    const uint32_t t3 = (cnt > 3u) ? pairs[3].tok_idx : t0;
    const uint32_t t4 = (cnt > 4u) ? pairs[4].tok_idx : t0;
    const uint32_t t5 = (cnt > 5u) ? pairs[5].tok_idx : t0;
    const uint32_t t6 = (cnt > 6u) ? pairs[6].tok_idx : t0;
    const uint32_t t7 = (cnt > 7u) ? pairs[7].tok_idx : t0;

    float4 acc_g0 = float4(0.0f), acc_g1 = float4(0.0f);
    float4 acc_u0 = float4(0.0f), acc_u1 = float4(0.0f);
    float w[8];

    for (uint32_t sb = 0; sb < n_sb; ++sb) {
        decode_8_weights_lane(g_type, gate_row, sb, lane, w);
        const half4 wg0 = half4(half(w[0]), half(w[1]), half(w[2]), half(w[3]));
        const half4 wg1 = half4(half(w[4]), half(w[5]), half(w[6]), half(w[7]));
        decode_8_weights_lane(u_type, up_row, sb, lane, w);
        const half4 wu0 = half4(half(w[0]), half(w[1]), half(w[2]), half(w[3]));
        const half4 wu1 = half4(half(w[4]), half(w[5]), half(w[6]), half(w[7]));
        const uint32_t v4_off = sb * 64u + lane * 2u;
        {
            const float4 x0 = x4_base[t0 * x_stride4 + v4_off]; const float4 x1 = x4_base[t0 * x_stride4 + v4_off + 1u];
            acc_g0.x += dot(float4(wg0), x0) + dot(float4(wg1), x1);
            acc_u0.x += dot(float4(wu0), x0) + dot(float4(wu1), x1);
        }
        if (cnt > 1u) {
            const float4 x0 = x4_base[t1 * x_stride4 + v4_off]; const float4 x1 = x4_base[t1 * x_stride4 + v4_off + 1u];
            acc_g0.y += dot(float4(wg0), x0) + dot(float4(wg1), x1);
            acc_u0.y += dot(float4(wu0), x0) + dot(float4(wu1), x1);
            if (cnt > 2u) {
                const float4 x0 = x4_base[t2 * x_stride4 + v4_off]; const float4 x1 = x4_base[t2 * x_stride4 + v4_off + 1u];
                acc_g0.z += dot(float4(wg0), x0) + dot(float4(wg1), x1);
                acc_u0.z += dot(float4(wu0), x0) + dot(float4(wu1), x1);
                if (cnt > 3u) {
                    const float4 x0 = x4_base[t3 * x_stride4 + v4_off]; const float4 x1 = x4_base[t3 * x_stride4 + v4_off + 1u];
                    acc_g0.w += dot(float4(wg0), x0) + dot(float4(wg1), x1);
                    acc_u0.w += dot(float4(wu0), x0) + dot(float4(wu1), x1);
                    if (cnt > 4u) {
                        const float4 x0 = x4_base[t4 * x_stride4 + v4_off]; const float4 x1 = x4_base[t4 * x_stride4 + v4_off + 1u];
                        acc_g1.x += dot(float4(wg0), x0) + dot(float4(wg1), x1);
                        acc_u1.x += dot(float4(wu0), x0) + dot(float4(wu1), x1);
                        if (cnt > 5u) {
                            const float4 x0 = x4_base[t5 * x_stride4 + v4_off]; const float4 x1 = x4_base[t5 * x_stride4 + v4_off + 1u];
                            acc_g1.y += dot(float4(wg0), x0) + dot(float4(wg1), x1);
                            acc_u1.y += dot(float4(wu0), x0) + dot(float4(wu1), x1);
                            if (cnt > 6u) {
                                const float4 x0 = x4_base[t6 * x_stride4 + v4_off]; const float4 x1 = x4_base[t6 * x_stride4 + v4_off + 1u];
                                acc_g1.z += dot(float4(wg0), x0) + dot(float4(wg1), x1);
                                acc_u1.z += dot(float4(wu0), x0) + dot(float4(wu1), x1);
                                if (cnt > 7u) {
                                    const float4 x0 = x4_base[t7 * x_stride4 + v4_off]; const float4 x1 = x4_base[t7 * x_stride4 + v4_off + 1u];
                                    acc_g1.w += dot(float4(wg0), x0) + dot(float4(wg1), x1);
                                    acc_u1.w += dot(float4(wu0), x0) + dot(float4(wu1), x1);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    const float4 g0 = simd_sum(acc_g0);
    const float4 u0 = simd_sum(acc_u0);
    const float4 g1 = (cnt > 4u) ? simd_sum(acc_g1) : float4(0.0f);
    const float4 u1 = (cnt > 4u) ? simd_sum(acc_u1) : float4(0.0f);
    if (lane == 0u) {
        inter_base[0u * p.inter_size + row_idx] = (g0.x / (1.0f + exp(-g0.x))) * u0.x;
        if (cnt > 1u) inter_base[1u * p.inter_size + row_idx] = (g0.y / (1.0f + exp(-g0.y))) * u0.y;
        if (cnt > 2u) inter_base[2u * p.inter_size + row_idx] = (g0.z / (1.0f + exp(-g0.z))) * u0.z;
        if (cnt > 3u) inter_base[3u * p.inter_size + row_idx] = (g0.w / (1.0f + exp(-g0.w))) * u0.w;
        if (cnt > 4u) inter_base[4u * p.inter_size + row_idx] = (g1.x / (1.0f + exp(-g1.x))) * u1.x;
        if (cnt > 5u) inter_base[5u * p.inter_size + row_idx] = (g1.y / (1.0f + exp(-g1.y))) * u1.y;
        if (cnt > 6u) inter_base[6u * p.inter_size + row_idx] = (g1.z / (1.0f + exp(-g1.z))) * u1.z;
        if (cnt > 7u) inter_base[7u * p.inter_size + row_idx] = (g1.w / (1.0f + exp(-g1.w))) * u1.w;
    }
}

// Bucket-L (`cnt = 9..64`): Hardware `simdgroup_matrix<half, 8, 8>` Gate+Up+SiLU (`16` rows x `64` toks/TG, `512` threads/core!)
// Grid: ((inter_size + 15) / 16 = 32, 64, 1), Threadgroup: 256 threads (`8` SIMD-groups)
kernel void qwen4_moe_prefill_gate_up_simd8x8_b64(
    device const uint8_t         * expert_arena [[buffer(0)]],
    device uint8_t               * act_arena    [[buffer(1)]],
    constant PrefillMoeB64Params & p            [[buffer(2)]],
    uint3  tg_pos [[threadgroup_position_in_grid]],
    uint   tid    [[thread_index_in_threadgroup]],
    uint   sg_id  [[simdgroup_index_in_threadgroup]],
    uint   lane   [[thread_index_in_simdgroup]]
) {
    const uint32_t u_idx = tg_pos.y;
    const uint32_t num_large = ((device const uint32_t *)(act_arena + p.counts_byte_offset))[1];
    const uint32_t row0 = tg_pos.x * 16u;
    if (u_idx >= num_large || row0 >= p.inter_size) return;

    const PrefillMoeExpertDesc desc = ((device const PrefillMoeExpertDesc *)(act_arena + p.large_descs_byte_offset))[u_idx];
    const uint32_t cnt = desc.pair_count;
    if (cnt == 0u) return;

    device const PrefillMoePair * pairs = (device const PrefillMoePair *)(act_arena + p.pairs_byte_offset) + desc.pair_offset;
    const uint32_t g_type = HAS_FC_A ? FC_TYPE_A : p.gate_type;
    const uint32_t u_type = HAS_FC_B ? FC_TYPE_B : p.up_type;
    const uint32_t gate_stride = ggml_row_bytes_metal(g_type, p.hidden_size);
    const uint32_t up_stride   = ggml_row_bytes_metal(u_type, p.hidden_size);
    const uint32_t x_stride4   = p.hidden_size >> 2;

    const uint32_t r0 = min(row0 + sg_id * 2u, p.inter_size - 1u);
    const uint32_t r1 = min(row0 + sg_id * 2u + 1u, p.inter_size - 1u);
    device const uint8_t * g_ptr0 = expert_arena + desc.slot_byte_offset + uint64_t(r0) * uint64_t(gate_stride);
    device const uint8_t * g_ptr1 = expert_arena + desc.slot_byte_offset + uint64_t(r1) * uint64_t(gate_stride);
    device const uint8_t * u_ptr0 = expert_arena + desc.slot_byte_offset + uint64_t(p.gate_bytes) + uint64_t(r0) * uint64_t(up_stride);
    device const uint8_t * u_ptr1 = expert_arena + desc.slot_byte_offset + uint64_t(p.gate_bytes) + uint64_t(r1) * uint64_t(up_stride);
    device const float4  * x4_base = (device const float4 *)(act_arena + p.x_byte_offset);
    device float         * inter_base = (device float *)(act_arena + p.inter_byte_offset) + desc.pair_offset * p.inter_size;

    // Total SRAM = `8,448 + 5,120 + 256 = 13,824 B <= 16,384 B` -> `2` TGs/core = `512` active threads/core!
    threadgroup half     tg_w[16][264];
    threadgroup half     tg_x[64][40];
    threadgroup uint32_t tg_toks[64];

    if (tid < 64u) {
        tg_toks[tid] = (tid < cnt) ? pairs[tid].tok_idx : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t n_sb = p.hidden_size / 256u;
    half4 w0, w1;

    if (cnt > 32u) {
        simdgroup_matrix<float, 8, 8> acc_g0(0.0f), acc_g1(0.0f);
        simdgroup_matrix<float, 8, 8> acc_u0(0.0f), acc_u1(0.0f);
        const uint32_t tok_off = sg_id * 8u;
        const uint32_t t_lo = tid >> 3; // 0..31
        const uint32_t v    = tid & 7u; // 0..7

        for (uint32_t sb = 0; sb < n_sb; ++sb) {
            const uint32_t col_base = sb * 256u;
            // 1) Decode 16 rows of W_gate ONCE
            decode_8_weights_half4(g_type, g_ptr0, sb, lane, w0, w1);
            {
                threadgroup half4 * d0 = (threadgroup half4 *)&tg_w[sg_id * 2u][lane * 8u];
                d0[0] = w0;
                d0[1] = w1;
            }
            decode_8_weights_half4(g_type, g_ptr1, sb, lane, w0, w1);
            {
                threadgroup half4 * d1 = (threadgroup half4 *)&tg_w[sg_id * 2u + 1u][lane * 8u];
                d1[0] = w0;
                d1[1] = w1;
            }
            for (uint32_t hk = 0; hk < 8u; ++hk) {
                const uint32_t hk_col = hk * 32u;
                const uint32_t v4_col = (col_base + hk_col) >> 2;
                const float4 xv0 = x4_base[tg_toks[t_lo] * x_stride4 + v4_col + v];
                *(threadgroup half4 *)&tg_x[t_lo][v * 4u] = half4(clamp(xv0, -65500.0f, 65500.0f));
                const uint32_t t_hi = t_lo + 32u;
                const float4 xv1 = (t_hi < cnt) ? x4_base[tg_toks[t_hi] * x_stride4 + v4_col + v] : float4(0.0f);
                *(threadgroup half4 *)&tg_x[t_hi][v * 4u] = half4(clamp(xv1, -65500.0f, 65500.0f));
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tok_off < cnt) {
                    #pragma unroll
                    for (uint32_t kk = 0; kk < 32u; kk += 8u) {
                        simdgroup_matrix<half, 8, 8> mx, mw0, mw1;
                        simdgroup_load(mx,  &tg_x[tok_off][kk],     40, ulong2(0, 0), true);
                        simdgroup_load(mw0, &tg_w[0][hk_col + kk], 264);
                        simdgroup_load(mw1, &tg_w[8][hk_col + kk], 264);
                        simdgroup_multiply_accumulate(acc_g0, mw0, mx, acc_g0);
                        simdgroup_multiply_accumulate(acc_g1, mw1, mx, acc_g1);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            // 2) Decode 16 rows of W_up ONCE (`x4_base` is L1-hot!)
            decode_8_weights_half4(u_type, u_ptr0, sb, lane, w0, w1);
            {
                threadgroup half4 * d0 = (threadgroup half4 *)&tg_w[sg_id * 2u][lane * 8u];
                d0[0] = w0;
                d0[1] = w1;
            }
            decode_8_weights_half4(u_type, u_ptr1, sb, lane, w0, w1);
            {
                threadgroup half4 * d1 = (threadgroup half4 *)&tg_w[sg_id * 2u + 1u][lane * 8u];
                d1[0] = w0;
                d1[1] = w1;
            }
            for (uint32_t hk = 0; hk < 8u; ++hk) {
                const uint32_t hk_col = hk * 32u;
                const uint32_t v4_col = (col_base + hk_col) >> 2;
                const float4 xv0 = x4_base[tg_toks[t_lo] * x_stride4 + v4_col + v];
                *(threadgroup half4 *)&tg_x[t_lo][v * 4u] = half4(clamp(xv0, -65500.0f, 65500.0f));
                const uint32_t t_hi = t_lo + 32u;
                const float4 xv1 = (t_hi < cnt) ? x4_base[tg_toks[t_hi] * x_stride4 + v4_col + v] : float4(0.0f);
                *(threadgroup half4 *)&tg_x[t_hi][v * 4u] = half4(clamp(xv1, -65500.0f, 65500.0f));
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tok_off < cnt) {
                    #pragma unroll
                    for (uint32_t kk = 0; kk < 32u; kk += 8u) {
                        simdgroup_matrix<half, 8, 8> mx, mw0, mw1;
                        simdgroup_load(mx,  &tg_x[tok_off][kk],     40, ulong2(0, 0), true);
                        simdgroup_load(mw0, &tg_w[0][hk_col + kk], 264);
                        simdgroup_load(mw1, &tg_w[8][hk_col + kk], 264);
                        simdgroup_multiply_accumulate(acc_u0, mw0, mx, acc_u0);
                        simdgroup_multiply_accumulate(acc_u1, mw1, mx, acc_u1);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        // Alias `tg_w` (`8,448 B`) as `tg_out_g[16][64]` (`4,096 B`) + `tg_out_u[16][64]` (`4,096 B`)!
        threadgroup float * tg_g = (threadgroup float *)&tg_w[0][0];
        threadgroup float * tg_u = tg_g + 1024u;
        simdgroup_store(acc_g0, tg_g + tok_off, 64);
        simdgroup_store(acc_g1, tg_g + 8u * 64u + tok_off, 64);
        simdgroup_store(acc_u0, tg_u + tok_off, 64);
        simdgroup_store(acc_u1, tg_u + 8u * 64u + tok_off, 64);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint32_t r  = tid & 15u;
        const uint32_t t0 = tid >> 4;
        if (row0 + r < p.inter_size) {
            #pragma unroll
            for (uint32_t step = 0; step < 4u; ++step) {
                const uint32_t t = t0 + step * 16u;
                if (t < cnt) {
                    const float g = tg_g[r * 64u + t];
                    const float u = tg_u[r * 64u + t];
                    inter_base[t * p.inter_size + (row0 + r)] = (g / (1.0f + exp(-g))) * u;
                }
            }
        }
    } else {
        // `cnt = 9..32` (`K_TILE = 64`, HALF the barriers!): 8 SGs arranged 2x4 (`8` rows x `8` tokens each)!
        simdgroup_matrix<float, 8, 8> acc_g(0.0f), acc_u(0.0f);
        const uint32_t sg_r    = sg_id >> 2;
        const uint32_t sg_c    = sg_id & 3u;
        const uint32_t tok_off = sg_c * 8u;
        const uint32_t t_lo    = tid >> 4;  // 0..15
        const uint32_t v       = tid & 15u; // 0..15
        threadgroup half * tg_x32 = &tg_x[0][0]; // 32 x 72 = 4,608 B <= 5,120 B!

        for (uint32_t sb = 0; sb < n_sb; ++sb) {
            const uint32_t col_base = sb * 256u;
            decode_8_weights_half4(g_type, g_ptr0, sb, lane, w0, w1);
            {
                threadgroup half4 * d0 = (threadgroup half4 *)&tg_w[sg_id * 2u][lane * 8u];
                d0[0] = w0;
                d0[1] = w1;
            }
            decode_8_weights_half4(g_type, g_ptr1, sb, lane, w0, w1);
            {
                threadgroup half4 * d1 = (threadgroup half4 *)&tg_w[sg_id * 2u + 1u][lane * 8u];
                d1[0] = w0;
                d1[1] = w1;
            }
            for (uint32_t hk = 0; hk < 4u; ++hk) {
                const uint32_t hk_col = hk * 64u;
                const uint32_t v4_col = (col_base + hk_col) >> 2;
                const float4 xv0 = (t_lo < cnt) ? x4_base[tg_toks[t_lo] * x_stride4 + v4_col + v] : float4(0.0f);
                *(threadgroup half4 *)(tg_x32 + t_lo * 72u + v * 4u) = half4(clamp(xv0, -65500.0f, 65500.0f));
                const uint32_t t_hi = t_lo + 16u;
                const float4 xv1 = (t_hi < cnt) ? x4_base[tg_toks[t_hi] * x_stride4 + v4_col + v] : float4(0.0f);
                *(threadgroup half4 *)(tg_x32 + t_hi * 72u + v * 4u) = half4(clamp(xv1, -65500.0f, 65500.0f));
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tok_off < cnt) {
                    #pragma unroll
                    for (uint32_t kk = 0; kk < 64u; kk += 8u) {
                        simdgroup_matrix<half, 8, 8> mx, mw;
                        simdgroup_load(mx, tg_x32 + tok_off * 72u + kk, 72, ulong2(0, 0), true);
                        simdgroup_load(mw, &tg_w[sg_r * 8u][hk_col + kk], 264);
                        simdgroup_multiply_accumulate(acc_g, mw, mx, acc_g);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            decode_8_weights_half4(u_type, u_ptr0, sb, lane, w0, w1);
            {
                threadgroup half4 * d0 = (threadgroup half4 *)&tg_w[sg_id * 2u][lane * 8u];
                d0[0] = w0;
                d0[1] = w1;
            }
            decode_8_weights_half4(u_type, u_ptr1, sb, lane, w0, w1);
            {
                threadgroup half4 * d1 = (threadgroup half4 *)&tg_w[sg_id * 2u + 1u][lane * 8u];
                d1[0] = w0;
                d1[1] = w1;
            }
            for (uint32_t hk = 0; hk < 4u; ++hk) {
                const uint32_t hk_col = hk * 64u;
                const uint32_t v4_col = (col_base + hk_col) >> 2;
                const float4 xv0 = (t_lo < cnt) ? x4_base[tg_toks[t_lo] * x_stride4 + v4_col + v] : float4(0.0f);
                *(threadgroup half4 *)(tg_x32 + t_lo * 72u + v * 4u) = half4(clamp(xv0, -65500.0f, 65500.0f));
                const uint32_t t_hi = t_lo + 16u;
                const float4 xv1 = (t_hi < cnt) ? x4_base[tg_toks[t_hi] * x_stride4 + v4_col + v] : float4(0.0f);
                *(threadgroup half4 *)(tg_x32 + t_hi * 72u + v * 4u) = half4(clamp(xv1, -65500.0f, 65500.0f));
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tok_off < cnt) {
                    #pragma unroll
                    for (uint32_t kk = 0; kk < 64u; kk += 8u) {
                        simdgroup_matrix<half, 8, 8> mx, mw;
                        simdgroup_load(mx, tg_x32 + tok_off * 72u + kk, 72, ulong2(0, 0), true);
                        simdgroup_load(mw, &tg_w[sg_r * 8u][hk_col + kk], 264);
                        simdgroup_multiply_accumulate(acc_u, mw, mx, acc_u);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        threadgroup float * tg_g = (threadgroup float *)&tg_w[0][0];
        threadgroup float * tg_u = tg_g + 512u; // 2,048 B + 2,048 B = 4,096 B <= 8,448 B!
        simdgroup_store(acc_g, tg_g + (sg_r * 8u) * 32u + tok_off, 32);
        simdgroup_store(acc_u, tg_u + (sg_r * 8u) * 32u + tok_off, 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint32_t r  = tid & 15u;
        const uint32_t t0 = tid >> 4;
        if (row0 + r < p.inter_size) {
            #pragma unroll
            for (uint32_t step = 0; step < 2u; ++step) {
                const uint32_t t = t0 + step * 16u;
                if (t < cnt) {
                    const float g = tg_g[r * 32u + t];
                    const float u = tg_u[r * 32u + t];
                    inter_base[t * p.inter_size + (row0 + r)] = (g / (1.0f + exp(-g))) * u;
                }
            }
        }
    }
}

// Bucket-S Down (`cnt = 1..8`): ZERO-ATOMIC per-SG SRAM accumulation (`2,048 B` SRAM = `100%` occupancy, 4-tok vectorized!)
// Grid: (hidden_size / 8 = 256, 1, 1), Threadgroup: 128 threads (`4` SGs)
kernel void qwen4_moe_prefill_down_small_b64(
    device const uint8_t         * expert_arena [[buffer(0)]],
    device uint8_t               * act_arena    [[buffer(1)]],
    constant PrefillMoeB64Params & p            [[buffer(2)]],
    uint3  tg_pos [[threadgroup_position_in_grid]],
    uint   sg_id  [[simdgroup_index_in_threadgroup]],
    uint   lane   [[thread_index_in_simdgroup]]
) {
    const uint32_t num_small = ((device const uint32_t *)(act_arena + p.counts_byte_offset))[0];
    const uint32_t row0 = tg_pos.x * 8u + sg_id * 2u;
    if (num_small == 0u || row0 >= p.hidden_size) return;

    const uint32_t d_type = HAS_FC_A ? FC_TYPE_A : p.down_type;
    const uint32_t down_stride = ggml_row_bytes_metal(d_type, p.inter_size);
    const uint64_t down_base0 = uint64_t(p.gate_bytes) + uint64_t(p.up_bytes) + uint64_t(row0) * uint64_t(down_stride);
    device const PrefillMoeExpertDesc * descs = (device const PrefillMoeExpertDesc *)(act_arena + p.small_descs_byte_offset);
    device const PrefillMoePair       * pairs_all = (device const PrefillMoePair *)(act_arena + p.pairs_byte_offset);
    const uint32_t inter_v4_stride = p.inter_size / 4u;
    device const float4 * inter4_all = (device const float4 *)(act_arena + p.inter_byte_offset);

    threadgroup float tg_y0[4][64];
    threadgroup float tg_y1[4][64];
    if (lane == 0u) {
        for (uint32_t t = 0; t < p.n_batch; ++t) {
            tg_y0[sg_id][t] = 0.0f;
            tg_y1[sg_id][t] = 0.0f;
        }
    }

    const uint32_t v0 = lane * 2u;
    const uint32_t v1 = 64u + lane * 2u;
    float wd[8];

    for (uint32_t ui = 0; ui < num_small; ++ui) {
        const PrefillMoeExpertDesc desc = descs[ui];
        const uint32_t cnt = desc.pair_count;
        if (cnt == 0u) continue;

        device const uint8_t * dr0 = expert_arena + desc.slot_byte_offset + down_base0;
        device const uint8_t * dr1 = dr0 + down_stride;

        decode_8_weights_lane(d_type, dr0, 0u, lane, wd);
        const half4 w0_lo0 = half4(half(wd[0]), half(wd[1]), half(wd[2]), half(wd[3]));
        const half4 w0_hi0 = half4(half(wd[4]), half(wd[5]), half(wd[6]), half(wd[7]));
        decode_8_weights_lane(d_type, dr0, 1u, lane, wd);
        const half4 w0_lo1 = half4(half(wd[0]), half(wd[1]), half(wd[2]), half(wd[3]));
        const half4 w0_hi1 = half4(half(wd[4]), half(wd[5]), half(wd[6]), half(wd[7]));

        decode_8_weights_lane(d_type, dr1, 0u, lane, wd);
        const half4 w1_lo0 = half4(half(wd[0]), half(wd[1]), half(wd[2]), half(wd[3]));
        const half4 w1_hi0 = half4(half(wd[4]), half(wd[5]), half(wd[6]), half(wd[7]));
        decode_8_weights_lane(d_type, dr1, 1u, lane, wd);
        const half4 w1_lo1 = half4(half(wd[0]), half(wd[1]), half(wd[2]), half(wd[3]));
        const half4 w1_hi1 = half4(half(wd[4]), half(wd[5]), half(wd[6]), half(wd[7]));

        device const PrefillMoePair * pairs = pairs_all + desc.pair_offset;
        device const float4 * inter4_base = inter4_all + desc.pair_offset * inter_v4_stride;

        for (uint32_t k = 0; k < cnt; k += 4u) {
            const uint32_t cb = min(4u, cnt - k);
            float4 acc0 = float4(0.0f);
            float4 acc1 = float4(0.0f);
            {
                device const float4 * iv = inter4_base + k * inter_v4_stride;
                const float4 x00 = iv[v0]; const float4 x01 = iv[v0 + 1u];
                const float4 x10 = iv[v1]; const float4 x11 = iv[v1 + 1u];
                acc0.x = dot(float4(w0_lo0), x00) + dot(float4(w0_hi0), x01) + dot(float4(w0_lo1), x10) + dot(float4(w0_hi1), x11);
                acc1.x = dot(float4(w1_lo0), x00) + dot(float4(w1_hi0), x01) + dot(float4(w1_lo1), x10) + dot(float4(w1_hi1), x11);
            }
            if (cb > 1u) {
                device const float4 * iv = inter4_base + (k + 1u) * inter_v4_stride;
                const float4 x00 = iv[v0]; const float4 x01 = iv[v0 + 1u];
                const float4 x10 = iv[v1]; const float4 x11 = iv[v1 + 1u];
                acc0.y = dot(float4(w0_lo0), x00) + dot(float4(w0_hi0), x01) + dot(float4(w0_lo1), x10) + dot(float4(w0_hi1), x11);
                acc1.y = dot(float4(w1_lo0), x00) + dot(float4(w1_hi0), x01) + dot(float4(w1_lo1), x10) + dot(float4(w1_hi1), x11);
                if (cb > 2u) {
                    device const float4 * iv2 = inter4_base + (k + 2u) * inter_v4_stride;
                    const float4 x00 = iv2[v0]; const float4 x01 = iv2[v0 + 1u];
                    const float4 x10 = iv2[v1]; const float4 x11 = iv2[v1 + 1u];
                    acc0.z = dot(float4(w0_lo0), x00) + dot(float4(w0_hi0), x01) + dot(float4(w0_lo1), x10) + dot(float4(w0_hi1), x11);
                    acc1.z = dot(float4(w1_lo0), x00) + dot(float4(w1_hi0), x01) + dot(float4(w1_lo1), x10) + dot(float4(w1_hi1), x11);
                    if (cb > 3u) {
                        device const float4 * iv3 = inter4_base + (k + 3u) * inter_v4_stride;
                        const float4 x00 = iv3[v0]; const float4 x01 = iv3[v0 + 1u];
                        const float4 x10 = iv3[v1]; const float4 x11 = iv3[v1 + 1u];
                        acc0.w = dot(float4(w0_lo0), x00) + dot(float4(w0_hi0), x01) + dot(float4(w0_lo1), x10) + dot(float4(w0_hi1), x11);
                        acc1.w = dot(float4(w1_lo0), x00) + dot(float4(w1_hi0), x01) + dot(float4(w1_lo1), x10) + dot(float4(w1_hi1), x11);
                    }
                }
            }
            const float4 s0 = simd_sum(acc0);
            const float4 s1 = simd_sum(acc1);
            if (lane == 0u) {
                const PrefillMoePair p0 = pairs[k];
                tg_y0[sg_id][p0.tok_idx] += s0.x * p0.weight;
                tg_y1[sg_id][p0.tok_idx] += s1.x * p0.weight;
                if (cb > 1u) {
                    const PrefillMoePair p1 = pairs[k + 1u];
                    tg_y0[sg_id][p1.tok_idx] += s0.y * p1.weight;
                    tg_y1[sg_id][p1.tok_idx] += s1.y * p1.weight;
                }
                if (cb > 2u) {
                    const PrefillMoePair p2 = pairs[k + 2u];
                    tg_y0[sg_id][p2.tok_idx] += s0.z * p2.weight;
                    tg_y1[sg_id][p2.tok_idx] += s1.z * p2.weight;
                }
                if (cb > 3u) {
                    const PrefillMoePair p3 = pairs[k + 3u];
                    tg_y0[sg_id][p3.tok_idx] += s0.w * p3.weight;
                    tg_y1[sg_id][p3.tok_idx] += s1.w * p3.weight;
                }
            }
        }
    }

    if (lane == 0u) {
        device float * y_base = (device float *)(act_arena + p.y_byte_offset);
        for (uint32_t t = 0; t < p.n_batch; ++t) {
            y_base[t * p.hidden_size + row0]      += tg_y0[sg_id][t];
            y_base[t * p.hidden_size + row0 + 1u] += tg_y1[sg_id][t];
        }
    }
}

// Bucket-L Down (`cnt = 9..64`): ZERO-ATOMIC Hardware `simdgroup_matrix<half, 8, 8>` (`10,880 B` SRAM -> `3` TGs/core = `384` threads/core!)
// Grid: (hidden_size / 8 = 256, 1, 1), Threadgroup: 128 threads (`4` SGs = `8` rows x `32` tokens/tile!)
kernel void qwen4_moe_prefill_down_simd8x8_b64(
    device const uint8_t         * expert_arena [[buffer(0)]],
    device uint8_t               * act_arena    [[buffer(1)]],
    constant PrefillMoeB64Params & p            [[buffer(2)]],
    uint3  tg_pos [[threadgroup_position_in_grid]],
    uint   tid    [[thread_index_in_threadgroup]],
    uint   sg_id  [[simdgroup_index_in_threadgroup]],
    uint   lane   [[thread_index_in_simdgroup]]
) {
    const uint32_t num_large = ((device const uint32_t *)(act_arena + p.counts_byte_offset))[1];
    const uint32_t row0 = tg_pos.x * 8u;
    if (num_large == 0u || row0 >= p.hidden_size) return;

    const uint32_t d_type = HAS_FC_A ? FC_TYPE_A : p.down_type;
    const uint32_t down_stride = ggml_row_bytes_metal(d_type, p.inter_size);
    const uint32_t r0 = min(row0 + sg_id * 2u, p.hidden_size - 1u);
    const uint32_t r1 = min(row0 + sg_id * 2u + 1u, p.hidden_size - 1u);
    const uint64_t down_off0 = uint64_t(p.gate_bytes) + uint64_t(p.up_bytes) + uint64_t(r0) * uint64_t(down_stride);
    const uint64_t down_off1 = uint64_t(p.gate_bytes) + uint64_t(p.up_bytes) + uint64_t(r1) * uint64_t(down_stride);

    device const PrefillMoeExpertDesc * descs = (device const PrefillMoeExpertDesc *)(act_arena + p.large_descs_byte_offset);
    device const PrefillMoePair       * pairs_all = (device const PrefillMoePair *)(act_arena + p.pairs_byte_offset);
    const uint32_t inter_v4_stride = p.inter_size / 4u; // 128
    device const float4 * inter4_all = (device const float4 *)(act_arena + p.inter_byte_offset);

    // Total SRAM = `4,224 + 4,608 + 2,048 = 10,880 B <= 10,922 B` -> `3` TGs/core = `384` active threads/core!
    threadgroup half  tg_w[8][264];
    threadgroup half  tg_x[32][72];
    threadgroup float tg_y[8][64];

    for (uint32_t idx = tid; idx < 512u; idx += 128u) {
        tg_y[idx >> 6][idx & 63u] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t t0_ld = tid >> 4;  // 0..7
    const uint32_t v_ld  = tid & 15u; // 0..15 (`float4` idx within 64-float K_TILE)
    const uint32_t tok_off = sg_id * 8u;
    half4 w0, w1;

    for (uint32_t ui = 0; ui < num_large; ++ui) {
        const PrefillMoeExpertDesc desc = descs[ui];
        const uint32_t cnt = desc.pair_count;
        if (cnt == 0u) continue;

        device const uint8_t * ptr0 = expert_arena + desc.slot_byte_offset + down_off0;
        device const uint8_t * ptr1 = expert_arena + desc.slot_byte_offset + down_off1;
        device const PrefillMoePair * pairs = pairs_all + desc.pair_offset;
        device const float4 * inter4_base = inter4_all + desc.pair_offset * inter_v4_stride;

        for (uint32_t tok_base = 0; tok_base < cnt; tok_base += 32u) {
            const uint32_t rem_t = min(32u, cnt - tok_base);
            simdgroup_matrix<float, 8, 8> acc(0.0f);

            for (uint32_t sb = 0; sb < 2u; ++sb) {
                decode_8_weights_half4(d_type, ptr0, sb, lane, w0, w1);
                {
                    threadgroup half4 * d0 = (threadgroup half4 *)&tg_w[sg_id * 2u][lane * 8u];
                    d0[0] = w0;
                    d0[1] = w1;
                }
                decode_8_weights_half4(d_type, ptr1, sb, lane, w0, w1);
                {
                    threadgroup half4 * d1 = (threadgroup half4 *)&tg_w[sg_id * 2u + 1u][lane * 8u];
                    d1[0] = w0;
                    d1[1] = w1;
                }

                for (uint32_t hk = 0; hk < 4u; ++hk) {
                    const uint32_t v4_col = sb * 64u + hk * 16u;
                    #pragma unroll
                    for (uint32_t st = 0; st < 4u; ++st) {
                        const uint32_t lt = t0_ld + st * 8u;
                        float4 iv = float4(0.0f);
                        if (lt < rem_t) {
                            const float pw = pairs[tok_base + lt].weight;
                            iv = inter4_base[(tok_base + lt) * inter_v4_stride + v4_col + v_ld] * pw;
                        }
                        *(threadgroup half4 *)&tg_x[lt][v_ld * 4u] = half4(clamp(iv, -65500.0f, 65500.0f));
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    if (tok_off < rem_t) {
                        #pragma unroll
                        for (uint32_t kk = 0; kk < 64u; kk += 8u) {
                            simdgroup_matrix<half, 8, 8> mx, mw;
                            simdgroup_load(mx, &tg_x[tok_off][kk],       72, ulong2(0, 0), true);
                            simdgroup_load(mw, &tg_w[0][hk * 64u + kk], 264);
                            simdgroup_multiply_accumulate(acc, mw, mx, acc);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }

            // Alias `tg_x` (`4,608 B`) as `tg_part[8][32]` (`1,024 B`) & race-free scatter-add into `tg_y`!
            threadgroup float * tg_part = (threadgroup float *)&tg_x[0][0];
            simdgroup_store(acc, tg_part + tok_off, 32);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint32_t idx = tid; idx < 256u; idx += 128u) {
                const uint32_t r = idx >> 5;  // 0..7
                const uint32_t t = idx & 31u; // 0..31
                if (t < rem_t) {
                    const uint32_t tok_i = pairs[tok_base + t].tok_idx;
                    tg_y[r][tok_i] += tg_part[r * 32u + t];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    device float * y_base = (device float *)(act_arena + p.y_byte_offset);
    for (uint32_t idx = tid; idx < 512u; idx += 128u) {
        const uint32_t r = idx & 7u;
        const uint32_t t = idx >> 3;
        if (t < p.n_batch && row0 + r < p.hidden_size) {
            y_base[t * p.hidden_size + (row0 + r)] += tg_y[r][t];
        }
    }
}


// Stage 0 (0.03 ms, 0 B extra RAM!): pre-convert `cur_2048` (`8 MiB` FP32) -> `pair_out_half` (`4 MiB` FP16, fits in L2/SLC!)
// Cuts scattered `X` gather DRAM bandwidth inside `qwen4_moe_macro_gate_up_simd8x8` in HALF (`80 -> 40 GiB`) + removes `clamp()`!
kernel void qwen4_moe_macro_prep_x_half(
    device uint8_t          * act_arena [[buffer(0)]],
    constant MacroMoeParams & p         [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint32_t total4 = p.n_batch * (p.hidden_size >> 2);
    if (gid >= total4) return;
    const float4 xv = ((device const float4 *)(act_arena + p.x_byte_offset))[gid];
    ((device half4 *)(act_arena + p.pair_out_half_byte_offset))[gid] = half4(clamp(xv, -65500.0f, 65500.0f));
}

// C12 Upgrade: `128`-Token Shared-Decode Fused Gate+Up + 32-Bank SRAM IQ-LUT + Exact FP32 / Fast FP16 MMA!
template <typename AccT>
inline void moe_macro_gate_up_impl(
    device const uint8_t    * expert_arena,
    device uint8_t          * act_arena,
    constant MacroMoeParams & p,
    uint3  tg_pos,
    uint   tid,
    uint   sg_id,
    uint   lane,
    threadgroup half     (&tg_wg)[16][72],
    threadgroup half     (&tg_wu)[16][72],
    threadgroup half     (&tg_x)[64][72],
    threadgroup uint32_t (&tg_toks)[128],
    const threadgroup uint32_t * tg_lut
) {
    const uint32_t u_idx = tg_pos.y;
    const uint32_t row0  = tg_pos.x * 16u;
    const PrefillMoeExpertDesc desc = ((device const PrefillMoeExpertDesc *)(act_arena + p.descs_byte_offset))[u_idx];
    const uint32_t cnt = desc.pair_count;
    if (cnt == 0u) return;

    device const PrefillMoePair * pairs_all = (device const PrefillMoePair *)(act_arena + p.pairs_byte_offset) + desc.pair_offset;
    const uint32_t g_type = HAS_FC_A ? FC_TYPE_A : p.gate_type;
    const uint32_t u_type = HAS_FC_B ? FC_TYPE_B : p.up_type;
    const bool u_shares_lut = (u_type == g_type);
    const uint32_t gate_stride = ggml_row_bytes_metal(g_type, p.hidden_size);
    const uint32_t up_stride   = ggml_row_bytes_metal(u_type, p.hidden_size);
    const uint32_t x_stride4   = p.hidden_size >> 2;

    const uint32_t r0 = min(row0 + sg_id * 2u, p.inter_size - 1u);
    const uint32_t r1 = min(row0 + sg_id * 2u + 1u, p.inter_size - 1u);
    device const uint8_t * g_ptr0 = expert_arena + desc.slot_byte_offset + uint64_t(r0) * uint64_t(gate_stride);
    device const uint8_t * g_ptr1 = expert_arena + desc.slot_byte_offset + uint64_t(r1) * uint64_t(gate_stride);
    device const uint8_t * u_ptr0 = expert_arena + desc.slot_byte_offset + uint64_t(p.gate_bytes) + uint64_t(r0) * uint64_t(up_stride);
    device const uint8_t * u_ptr1 = expert_arena + desc.slot_byte_offset + uint64_t(p.gate_bytes) + uint64_t(r1) * uint64_t(up_stride);
    const bool x_direct_half = ((p.flags & 1u) != 0u);
    device const half4 * xh4_base = (device const half4 *)(act_arena + (x_direct_half ? p.x_byte_offset : p.pair_out_half_byte_offset));
    device half        * inter_all = (device half *)(act_arena + p.inter_half_byte_offset) + desc.pair_offset * p.inter_size;

    const uint32_t n_sb     = p.hidden_size / 256u;
    const uint32_t t0       = tid >> 4;
    const uint32_t v        = tid & 15u;
    const uint32_t lane_grp = lane >> 3;
    const uint32_t lane_c8  = (lane & 7u) * 8u;

    for (uint32_t tok_base = 0u; tok_base < cnt; tok_base += 128u) {
        const uint32_t rem_t = min(128u, cnt - tok_base);
        device const PrefillMoePair * pairs = pairs_all + tok_base;
        device half * inter_base = inter_all + tok_base * p.inter_size;

        if (tid < 128u) {
            tg_toks[tid] = (tid < rem_t) ? pairs[tid].tok_idx : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (rem_t > 64u) {
            const uint32_t rem_b = rem_t - 64u;
            const uint32_t tok_off = sg_id * 8u;
            const bool has_b = tok_off < rem_b;
            simdgroup_matrix<AccT, 8, 8> acc_g0_a(AccT(0)), acc_g1_a(AccT(0));
            simdgroup_matrix<AccT, 8, 8> acc_u0_a(AccT(0)), acc_u1_a(AccT(0));
            simdgroup_matrix<AccT, 8, 8> acc_g0_b(AccT(0)), acc_g1_b(AccT(0));
            simdgroup_matrix<AccT, 8, 8> acc_u0_b(AccT(0)), acc_u1_b(AccT(0));

            for (uint32_t sb = 0; sb < n_sb; ++sb) {
                const uint32_t col_base = sb * 256u;
                half4 g0_lo, g0_hi, g1_lo, g1_hi, u0_lo, u0_hi, u1_lo, u1_hi;
                decode_8_weights_macro_lut_half4(g_type, g_ptr0, sb, lane, g0_lo, g0_hi, tg_lut);
                decode_8_weights_macro_lut_half4(g_type, g_ptr1, sb, lane, g1_lo, g1_hi, tg_lut);
                if (u_shares_lut) { decode_8_weights_macro_lut_half4(u_type, u_ptr0, sb, lane, u0_lo, u0_hi, tg_lut); } else { decode_8_weights_half4(u_type, u_ptr0, sb, lane, u0_lo, u0_hi); }
                if (u_shares_lut) { decode_8_weights_macro_lut_half4(u_type, u_ptr1, sb, lane, u1_lo, u1_hi, tg_lut); } else { decode_8_weights_half4(u_type, u_ptr1, sb, lane, u1_lo, u1_hi); }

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
                    // Pass A (`tokens 0..63`)
                    #pragma unroll
                    for (uint32_t st = 0; st < 4u; ++st) {
                        const uint32_t t = t0 + st * 16u;
                        *(threadgroup half4 *)&tg_x[t][v * 4u] = xh4_base[tg_toks[t] * x_stride4 + v4_col + v];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    #pragma unroll
                    for (uint32_t kk = 0; kk < 64u; kk += 8u) {
                        simdgroup_matrix<half, 8, 8> mx, mw0, mw1;
                        simdgroup_load(mx,  &tg_x[tok_off][kk], 72, ulong2(0, 0), true);
                        simdgroup_load(mw0, &tg_wg[0][kk],      72);
                        simdgroup_load(mw1, &tg_wg[8][kk],      72);
                        simdgroup_multiply_accumulate(acc_g0_a, mw0, mx, acc_g0_a);
                        simdgroup_multiply_accumulate(acc_g1_a, mw1, mx, acc_g1_a);
                        simdgroup_load(mw0, &tg_wu[0][kk],      72);
                        simdgroup_load(mw1, &tg_wu[8][kk],      72);
                        simdgroup_multiply_accumulate(acc_u0_a, mw0, mx, acc_u0_a);
                        simdgroup_multiply_accumulate(acc_u1_a, mw1, mx, acc_u1_a);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    // Pass B (`tokens 64..rem_t-1`) — REUSES `tg_wg` & `tg_wu` ALREADY IN SRAM!
                    #pragma unroll
                    for (uint32_t st = 0; st < 4u; ++st) {
                        const uint32_t t = t0 + st * 16u;
                        *(threadgroup half4 *)&tg_x[t][v * 4u] = (t < rem_b)
                            ? xh4_base[tg_toks[64u + t] * x_stride4 + v4_col + v]
                            : half4(0.0h);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    if (has_b) {
                        #pragma unroll
                        for (uint32_t kk = 0; kk < 64u; kk += 8u) {
                            simdgroup_matrix<half, 8, 8> mx, mw0, mw1;
                            simdgroup_load(mx,  &tg_x[tok_off][kk], 72, ulong2(0, 0), true);
                            simdgroup_load(mw0, &tg_wg[0][kk],      72);
                            simdgroup_load(mw1, &tg_wg[8][kk],      72);
                            simdgroup_multiply_accumulate(acc_g0_b, mw0, mx, acc_g0_b);
                            simdgroup_multiply_accumulate(acc_g1_b, mw1, mx, acc_g1_b);
                            simdgroup_load(mw0, &tg_wu[0][kk],      72);
                            simdgroup_load(mw1, &tg_wu[8][kk],      72);
                            simdgroup_multiply_accumulate(acc_u0_b, mw0, mx, acc_u0_b);
                            simdgroup_multiply_accumulate(acc_u1_b, mw1, mx, acc_u1_b);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }

            threadgroup AccT * tg_g = (threadgroup AccT *)&tg_x[0][0];
            threadgroup AccT * tg_u = tg_g + 1024u;
            const uint32_t r  = tid & 15u;
            const uint32_t ts = tid >> 4;

            // Store Pass A (`0..63`)
            simdgroup_store(acc_g0_a, tg_g + tok_off, 64);
            simdgroup_store(acc_g1_a, tg_g + 8u * 64u + tok_off, 64);
            simdgroup_store(acc_u0_a, tg_u + tok_off, 64);
            simdgroup_store(acc_u1_a, tg_u + 8u * 64u + tok_off, 64);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (row0 + r < p.inter_size) {
                #pragma unroll
                for (uint32_t step = 0; step < 4u; ++step) {
                    const uint32_t t = ts + step * 16u;
                    const float g = float(tg_g[r * 64u + t]);
                    const float u = float(tg_u[r * 64u + t]);
                    const float v_silu = (g / (1.0f + exp(-g))) * u;
                    inter_base[t * p.inter_size + (row0 + r)] = half(clamp(v_silu, -65500.0f, 65500.0f));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Store Pass B (`64..rem_t-1`)
            simdgroup_store(acc_g0_b, tg_g + tok_off, 64);
            simdgroup_store(acc_g1_b, tg_g + 8u * 64u + tok_off, 64);
            simdgroup_store(acc_u0_b, tg_u + tok_off, 64);
            simdgroup_store(acc_u1_b, tg_u + 8u * 64u + tok_off, 64);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (row0 + r < p.inter_size) {
                #pragma unroll
                for (uint32_t step = 0; step < 4u; ++step) {
                    const uint32_t t = ts + step * 16u;
                    if (t < rem_b) {
                        const float g = float(tg_g[r * 64u + t]);
                        const float u = float(tg_u[r * 64u + t]);
                        const float v_silu = (g / (1.0f + exp(-g))) * u;
                        inter_base[(64u + t) * p.inter_size + (row0 + r)] = half(clamp(v_silu, -65500.0f, 65500.0f));
                    }
                }
            }
        } else if (rem_t > 32u) {
            simdgroup_matrix<AccT, 8, 8> acc_g0(AccT(0)), acc_g1(AccT(0));
            simdgroup_matrix<AccT, 8, 8> acc_u0(AccT(0)), acc_u1(AccT(0));
            const uint32_t tok_off = sg_id * 8u;

            for (uint32_t sb = 0; sb < n_sb; ++sb) {
                const uint32_t col_base = sb * 256u;
                half4 g0_lo, g0_hi, g1_lo, g1_hi, u0_lo, u0_hi, u1_lo, u1_hi;
                decode_8_weights_macro_lut_half4(g_type, g_ptr0, sb, lane, g0_lo, g0_hi, tg_lut);
                decode_8_weights_macro_lut_half4(g_type, g_ptr1, sb, lane, g1_lo, g1_hi, tg_lut);
                if (u_shares_lut) { decode_8_weights_macro_lut_half4(u_type, u_ptr0, sb, lane, u0_lo, u0_hi, tg_lut); } else { decode_8_weights_half4(u_type, u_ptr0, sb, lane, u0_lo, u0_hi); }
                if (u_shares_lut) { decode_8_weights_macro_lut_half4(u_type, u_ptr1, sb, lane, u1_lo, u1_hi, tg_lut); } else { decode_8_weights_half4(u_type, u_ptr1, sb, lane, u1_lo, u1_hi); }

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
                    #pragma unroll
                    for (uint32_t st = 0; st < 4u; ++st) {
                        const uint32_t t = t0 + st * 16u;
                        *(threadgroup half4 *)&tg_x[t][v * 4u] = (t < rem_t)
                            ? xh4_base[tg_toks[t] * x_stride4 + v4_col + v]
                            : half4(0.0h);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    if (tok_off < rem_t) {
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

            threadgroup AccT * tg_g = (threadgroup AccT *)&tg_x[0][0];
            threadgroup AccT * tg_u = tg_g + 1024u;
            simdgroup_store(acc_g0, tg_g + tok_off, 64);
            simdgroup_store(acc_g1, tg_g + 8u * 64u + tok_off, 64);
            simdgroup_store(acc_u0, tg_u + tok_off, 64);
            simdgroup_store(acc_u1, tg_u + 8u * 64u + tok_off, 64);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint32_t r  = tid & 15u;
            const uint32_t ts = tid >> 4;
            if (row0 + r < p.inter_size) {
                #pragma unroll
                for (uint32_t step = 0; step < 4u; ++step) {
                    const uint32_t t = ts + step * 16u;
                    if (t < rem_t) {
                        const float g = float(tg_g[r * 64u + t]);
                        const float u = float(tg_u[r * 64u + t]);
                        const float v_silu = (g / (1.0f + exp(-g))) * u;
                        inter_base[t * p.inter_size + (row0 + r)] = half(clamp(v_silu, -65500.0f, 65500.0f));
                    }
                }
            }
        } else {
            simdgroup_matrix<AccT, 8, 8> acc_g(AccT(0)), acc_u(AccT(0));
            const uint32_t sg_r    = sg_id >> 2;
            const uint32_t sg_c    = sg_id & 3u;
            const uint32_t tok_off = sg_c * 8u;

            for (uint32_t sb = 0; sb < n_sb; ++sb) {
                const uint32_t col_base = sb * 256u;
                half4 g0_lo, g0_hi, g1_lo, g1_hi, u0_lo, u0_hi, u1_lo, u1_hi;
                decode_8_weights_macro_lut_half4(g_type, g_ptr0, sb, lane, g0_lo, g0_hi, tg_lut);
                decode_8_weights_macro_lut_half4(g_type, g_ptr1, sb, lane, g1_lo, g1_hi, tg_lut);
                if (u_shares_lut) { decode_8_weights_macro_lut_half4(u_type, u_ptr0, sb, lane, u0_lo, u0_hi, tg_lut); } else { decode_8_weights_half4(u_type, u_ptr0, sb, lane, u0_lo, u0_hi); }
                if (u_shares_lut) { decode_8_weights_macro_lut_half4(u_type, u_ptr1, sb, lane, u1_lo, u1_hi, tg_lut); } else { decode_8_weights_half4(u_type, u_ptr1, sb, lane, u1_lo, u1_hi); }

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
                    *(threadgroup half4 *)&tg_x[t0][v * 4u] = (t0 < rem_t)
                        ? xh4_base[tg_toks[t0] * x_stride4 + v4_col + v]
                        : half4(0.0h);
                    const uint32_t t1 = t0 + 16u;
                    *(threadgroup half4 *)&tg_x[t1][v * 4u] = (t1 < rem_t)
                        ? xh4_base[tg_toks[t1] * x_stride4 + v4_col + v]
                        : half4(0.0h);
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    if (tok_off < rem_t) {
                        #pragma unroll
                        for (uint32_t kk = 0; kk < 64u; kk += 8u) {
                            simdgroup_matrix<half, 8, 8> mx, mwg, mwu;
                            simdgroup_load(mx,  &tg_x[tok_off][kk],     72, ulong2(0, 0), true);
                            simdgroup_load(mwg, &tg_wg[sg_r * 8u][kk],  72);
                            simdgroup_load(mwu, &tg_wu[sg_r * 8u][kk],  72);
                            simdgroup_multiply_accumulate(acc_g, mwg, mx, acc_g);
                            simdgroup_multiply_accumulate(acc_u, mwu, mx, acc_u);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }

            threadgroup AccT * tg_g = (threadgroup AccT *)&tg_x[0][0];
            threadgroup AccT * tg_u = tg_g + 512u;
            simdgroup_store(acc_g, tg_g + (sg_r * 8u) * 32u + tok_off, 32);
            simdgroup_store(acc_u, tg_u + (sg_r * 8u) * 32u + tok_off, 32);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint32_t r  = tid & 15u;
            const uint32_t ts = tid >> 4;
            if (row0 + r < p.inter_size) {
                #pragma unroll
                for (uint32_t step = 0; step < 2u; ++step) {
                    const uint32_t t = ts + step * 16u;
                    if (t < rem_t) {
                        const float g = float(tg_g[r * 32u + t]);
                        const float u = float(tg_u[r * 32u + t]);
                        const float v_silu = (g / (1.0f + exp(-g))) * u;
                        inter_base[t * p.inter_size + (row0 + r)] = half(clamp(v_silu, -65500.0f, 65500.0f));
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void qwen4_moe_macro_gate_up_simd8x8(
    device const uint8_t    * expert_arena [[buffer(0)]],
    device uint8_t          * act_arena    [[buffer(1)]],
    constant MacroMoeParams & p            [[buffer(2)]],
    threadgroup uint32_t    * tg_lut       [[threadgroup(0)]],
    uint3  tg_pos [[threadgroup_position_in_grid]],
    uint   tid    [[thread_index_in_threadgroup]],
    uint   sg_id  [[simdgroup_index_in_threadgroup]],
    uint   lane   [[thread_index_in_simdgroup]]
) {
    if (tg_pos.y >= p.num_active_experts || tg_pos.x * 16u >= p.inter_size) return;
    const uint32_t g_type = HAS_FC_A ? FC_TYPE_A : p.gate_type;
    stage_macro_iq_lut_256(tid, g_type, tg_lut);
    // Total SRAM = `14,336 B + IQ3_S(2,048 B) = 16,384 B` -> STILL `2` TGs/core = `512` threads/core!
    alignas(16) threadgroup half tg_wg[16][72];
    alignas(16) threadgroup half tg_wu[16][72];
    alignas(16) threadgroup half tg_x[64][72];
    threadgroup uint32_t         tg_toks[128];

    if (USE_FP16_ACC) {
        moe_macro_gate_up_impl<half>(expert_arena, act_arena, p, tg_pos, tid, sg_id, lane, tg_wg, tg_wu, tg_x, tg_toks, tg_lut);
    } else {
        moe_macro_gate_up_impl<float>(expert_arena, act_arena, p, tg_pos, tid, sg_id, lane, tg_wg, tg_wu, tg_x, tg_toks, tg_lut);
    }
}

// Grid: ((hidden_size + 31) / 32 = 64, num_active_experts, 1), Threadgroup: 256 threads (`8` SGs)
// C12 Upgrade: `128`-Token Shared-Decode `32x64` + 32-Bank SRAM IQ-LUT + Exact FP32 / Fast FP16 MMA!
template <typename AccT>
inline void moe_macro_down_impl(
    device const uint8_t    * expert_arena,
    device uint8_t          * act_arena,
    constant MacroMoeParams & p,
    uint3  tg_pos,
    uint   tid,
    uint   sg_id,
    uint   lane,
    threadgroup half  (&tg_w)[32][72],
    threadgroup half  (&tg_x)[64][72],
    threadgroup float (&tg_weights)[128],
    const threadgroup uint32_t * tg_lut
) {
    const uint32_t u_idx = tg_pos.y;
    const uint32_t row0  = tg_pos.x * 32u;
    const PrefillMoeExpertDesc desc = ((device const PrefillMoeExpertDesc *)(act_arena + p.descs_byte_offset))[u_idx];
    const uint32_t cnt = desc.pair_count;
    if (cnt == 0u) return;

    device const PrefillMoePair * pairs_all = (device const PrefillMoePair *)(act_arena + p.pairs_byte_offset) + desc.pair_offset;
    const uint32_t d_type = HAS_FC_A ? FC_TYPE_A : p.down_type;
    const uint32_t down_stride = ggml_row_bytes_metal(d_type, p.inter_size);
    const uint32_t inter_h4_stride = p.inter_size >> 2;

    const uint64_t down_part = desc.slot_byte_offset + uint64_t(p.gate_bytes) + uint64_t(p.up_bytes);
    device const uint8_t * d_ptr[4];
    #pragma unroll
    for (uint32_t i = 0; i < 4u; ++i) {
        const uint32_t ri = min(row0 + sg_id * 4u + i, p.hidden_size - 1u);
        d_ptr[i] = expert_arena + down_part + uint64_t(ri) * uint64_t(down_stride);
    }

    device const half4 * inter4_all = (device const half4 *)(act_arena + p.inter_half_byte_offset) + desc.pair_offset * inter_h4_stride;
    device half        * out_all    = (device half *)(act_arena + p.pair_out_half_byte_offset) + desc.pair_offset * p.hidden_size;

    const uint32_t n_sb     = p.inter_size / 256u; // 2
    const uint32_t t0       = tid >> 4;
    const uint32_t v        = tid & 15u;
    const uint32_t lane_grp = lane >> 3;
    const uint32_t lane_c8  = (lane & 7u) * 8u;

    for (uint32_t tok_base = 0u; tok_base < cnt; tok_base += 128u) {
        const uint32_t rem_t = min(128u, cnt - tok_base);
        device const PrefillMoePair * pairs = pairs_all + tok_base;
        device const half4 * inter4_base = inter4_all + tok_base * inter_h4_stride;
        device half * out_base = out_all + tok_base * p.hidden_size;

        if (tid < 128u) {
            tg_weights[tid] = (tid < rem_t) ? pairs[tid].weight : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (rem_t > 64u) {
            const uint32_t rem_b   = rem_t - 64u;
            const uint32_t sg_r    = sg_id >> 2;
            const uint32_t sg_c    = sg_id & 3u;
            const uint32_t tok_off = sg_c * 16u;
            const bool has_b0      = tok_off < rem_b;
            const bool has_b1      = (tok_off + 8u) < rem_b;

            simdgroup_matrix<AccT, 8, 8> a00(AccT(0)), a01(AccT(0)), a10(AccT(0)), a11(AccT(0));
            simdgroup_matrix<AccT, 8, 8> b00(AccT(0)), b01(AccT(0)), b10(AccT(0)), b11(AccT(0));

            for (uint32_t sb = 0; sb < n_sb; ++sb) {
                const uint32_t col_base = sb * 256u;
                half4 wr_lo[4], wr_hi[4];
                #pragma unroll
                for (uint32_t i = 0; i < 4u; ++i) {
                    decode_8_weights_macro_lut_half4(d_type, d_ptr[i], sb, lane, wr_lo[i], wr_hi[i], tg_lut);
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
                    const uint32_t h4_col = (col_base + hk * 64u) >> 2;
                    // Pass A (`tokens 0..63`)
                    #pragma unroll
                    for (uint32_t st = 0; st < 4u; ++st) {
                        const uint32_t t = t0 + st * 16u;
                        *(threadgroup half4 *)&tg_x[t][v * 4u] = inter4_base[t * inter_h4_stride + h4_col + v];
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

                    // Pass B (`tokens 64..rem_t-1`) — REUSES `tg_w` ALREADY IN SRAM!
                    #pragma unroll
                    for (uint32_t st = 0; st < 4u; ++st) {
                        const uint32_t t = t0 + st * 16u;
                        *(threadgroup half4 *)&tg_x[t][v * 4u] = (t < rem_b)
                            ? inter4_base[(64u + t) * inter_h4_stride + h4_col + v]
                            : half4(0.0h);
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

            // Store Pass A (`0..63`)
            simdgroup_store(a00, tg_out + (sg_r * 16u)      * 64u + tok_off,      64);
            simdgroup_store(a01, tg_out + (sg_r * 16u)      * 64u + tok_off + 8u, 64);
            simdgroup_store(a10, tg_out + (sg_r * 16u + 8u) * 64u + tok_off,      64);
            simdgroup_store(a11, tg_out + (sg_r * 16u + 8u) * 64u + tok_off + 8u, 64);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (row0 + r < p.hidden_size) {
                #pragma unroll
                for (uint32_t step = 0; step < 8u; ++step) {
                    const uint32_t t = ts + step * 8u;
                    const float val = float(tg_out[r * 64u + t]) * tg_weights[t];
                    out_base[t * p.hidden_size + (row0 + r)] = half(clamp(val, -65500.0f, 65500.0f));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Store Pass B (`64..rem_t-1`)
            simdgroup_store(b00, tg_out + (sg_r * 16u)      * 64u + tok_off,      64);
            simdgroup_store(b01, tg_out + (sg_r * 16u)      * 64u + tok_off + 8u, 64);
            simdgroup_store(b10, tg_out + (sg_r * 16u + 8u) * 64u + tok_off,      64);
            simdgroup_store(b11, tg_out + (sg_r * 16u + 8u) * 64u + tok_off + 8u, 64);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (row0 + r < p.hidden_size) {
                #pragma unroll
                for (uint32_t step = 0; step < 8u; ++step) {
                    const uint32_t t = ts + step * 8u;
                    if (t < rem_b) {
                        const float val = float(tg_out[r * 64u + t]) * tg_weights[64u + t];
                        out_base[(64u + t) * p.hidden_size + (row0 + r)] = half(clamp(val, -65500.0f, 65500.0f));
                    }
                }
            }
        } else if (rem_t > 32u) {
            simdgroup_matrix<AccT, 8, 8> acc00(AccT(0)), acc01(AccT(0)), acc10(AccT(0)), acc11(AccT(0));
            const uint32_t sg_r    = sg_id >> 2;
            const uint32_t sg_c    = sg_id & 3u;
            const uint32_t tok_off = sg_c * 16u;
            const bool has_c0      = tok_off < rem_t;
            const bool has_c1      = (tok_off + 8u) < rem_t;

            for (uint32_t sb = 0; sb < n_sb; ++sb) {
                const uint32_t col_base = sb * 256u;
                half4 wr_lo[4], wr_hi[4];
                #pragma unroll
                for (uint32_t i = 0; i < 4u; ++i) {
                    decode_8_weights_macro_lut_half4(d_type, d_ptr[i], sb, lane, wr_lo[i], wr_hi[i], tg_lut);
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
                    const uint32_t h4_col = (col_base + hk * 64u) >> 2;
                    #pragma unroll
                    for (uint32_t st = 0; st < 4u; ++st) {
                        const uint32_t t = t0 + st * 16u;
                        *(threadgroup half4 *)&tg_x[t][v * 4u] = (t < rem_t)
                            ? inter4_base[t * inter_h4_stride + h4_col + v]
                            : half4(0.0h);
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
            if (row0 + r < p.hidden_size) {
                #pragma unroll
                for (uint32_t step = 0; step < 8u; ++step) {
                    const uint32_t t = ts + step * 8u;
                    if (t < rem_t) {
                        const float val = float(tg_out[r * 64u + t]) * tg_weights[t];
                        out_base[t * p.hidden_size + (row0 + r)] = half(clamp(val, -65500.0f, 65500.0f));
                    }
                }
            }
        } else {
            simdgroup_matrix<AccT, 8, 8> acc0(AccT(0)), acc1(AccT(0));
            const uint32_t sg_r    = sg_id >> 1;
            const uint32_t sg_c    = sg_id & 1u;
            const uint32_t tok_off = sg_c * 16u;
            const bool has_c0      = tok_off < rem_t;
            const bool has_c1      = (tok_off + 8u) < rem_t;

            for (uint32_t sb = 0; sb < n_sb; ++sb) {
                const uint32_t col_base = sb * 256u;
                half4 wr_lo[4], wr_hi[4];
                #pragma unroll
                for (uint32_t i = 0; i < 4u; ++i) {
                    decode_8_weights_macro_lut_half4(d_type, d_ptr[i], sb, lane, wr_lo[i], wr_hi[i], tg_lut);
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
                    const uint32_t h4_col = (col_base + hk * 64u) >> 2;
                    *(threadgroup half4 *)&tg_x[t0][v * 4u] = (t0 < rem_t)
                        ? inter4_base[t0 * inter_h4_stride + h4_col + v]
                        : half4(0.0h);
                    const uint32_t t1 = t0 + 16u;
                    *(threadgroup half4 *)&tg_x[t1][v * 4u] = (t1 < rem_t)
                        ? inter4_base[t1 * inter_h4_stride + h4_col + v]
                        : half4(0.0h);
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    if (has_c0) {
                        #pragma unroll
                        for (uint32_t kk = 0; kk < 64u; kk += 8u) {
                            simdgroup_matrix<half, 8, 8> mw, mx;
                            simdgroup_load(mw, &tg_w[sg_r * 8u][kk], 72);
                            simdgroup_load(mx, &tg_x[tok_off][kk],   72, ulong2(0, 0), true);
                            simdgroup_multiply_accumulate(acc0, mw, mx, acc0);
                            if (has_c1) {
                                simdgroup_load(mx, &tg_x[tok_off + 8u][kk], 72, ulong2(0, 0), true);
                                simdgroup_multiply_accumulate(acc1, mw, mx, acc1);
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }

            threadgroup AccT * tg_out = (threadgroup AccT *)&tg_x[0][0];
            simdgroup_store(acc0, tg_out + (sg_r * 8u) * 32u + tok_off,      32);
            simdgroup_store(acc1, tg_out + (sg_r * 8u) * 32u + tok_off + 8u, 32);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint32_t r  = tid & 31u;
            const uint32_t ts = tid >> 5;
            if (row0 + r < p.hidden_size) {
                #pragma unroll
                for (uint32_t step = 0; step < 4u; ++step) {
                    const uint32_t t = ts + step * 8u;
                    if (t < rem_t) {
                        const float val = float(tg_out[r * 32u + t]) * tg_weights[t];
                        out_base[t * p.hidden_size + (row0 + r)] = half(clamp(val, -65500.0f, 65500.0f));
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void qwen4_moe_macro_down_simd8x8(
    device const uint8_t    * expert_arena [[buffer(0)]],
    device uint8_t          * act_arena    [[buffer(1)]],
    constant MacroMoeParams & p            [[buffer(2)]],
    threadgroup uint32_t    * tg_lut       [[threadgroup(0)]],
    uint3  tg_pos [[threadgroup_position_in_grid]],
    uint   tid    [[thread_index_in_threadgroup]],
    uint   sg_id  [[simdgroup_index_in_threadgroup]],
    uint   lane   [[thread_index_in_simdgroup]]
) {
    if (tg_pos.y >= p.num_active_experts || tg_pos.x * 32u >= p.hidden_size) return;
    const uint32_t d_type = HAS_FC_A ? FC_TYPE_A : p.down_type;
    stage_macro_iq_lut_256(tid, d_type, tg_lut);
    // Total SRAM = `14,336 B + IQ3_S(2,048 B) = 16,384 B` (`2` TGs/core!)
    alignas(16) threadgroup half tg_w[32][72];
    alignas(16) threadgroup half tg_x[64][72];
    threadgroup float            tg_weights[128];

    if (USE_FP16_ACC) {
        moe_macro_down_impl<half>(expert_arena, act_arena, p, tg_pos, tid, sg_id, lane, tg_w, tg_x, tg_weights, tg_lut);
    } else {
        moe_macro_down_impl<float>(expert_arena, act_arena, p, tg_pos, tid, sg_id, lane, tg_w, tg_x, tg_weights, tg_lut);
    }
}

// Grid: (((hidden_size / 4) + 127) / 128 = 4, n_batch, 1), Threadgroup: 128 threads
// Vectorized `half4` -> `float4` coalesced zero-atomic reduction of 8 weighted expert outputs into `ffn_out`!
kernel void qwen4_moe_macro_reduce_pairs(
    device uint8_t          * act_arena [[buffer(0)]],
    constant MacroMoeParams & p         [[buffer(1)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint  tid    [[thread_index_in_threadgroup]]
) {
    const uint32_t d4  = tg_pos.x * 128u + tid;
    const uint32_t tok = tg_pos.y;
    const uint32_t h4  = p.hidden_size >> 2;
    if (d4 >= h4 || tok >= p.n_batch) return;

    device const int32_t * pidx = (device const int32_t *)(act_arena + p.tok_pair_idx_byte_offset) + tok * 8u;
    device const half4   * pair_out4 = (device const half4 *)(act_arena + p.pair_out_half_byte_offset);
    float4 sum = float4(0.0f);
    #pragma unroll
    for (uint32_t k = 0; k < 8u; ++k) {
        const int32_t pi = pidx[k];
        if (pi >= 0) {
            sum += float4(pair_out4[uint32_t(pi) * h4 + d4]);
        }
    }
    ((device float4 *)(act_arena + p.y_byte_offset))[tok * h4 + d4] += sum;
}

