#include "common_dequant.h"

// Single Threadgroup of 256 threads (`1` thread per expert `0..256`)!
kernel void qwen4_gpu_router_invert(
    device uint8_t               * act_arena         [[buffer(0)]],
    device const uint64_t        * gpu_offset_table  [[buffer(1)]], // [41 * 256] byte offsets (`UINT64_MAX` = on SSD)
    constant GpuRouterParams     & p                 [[buffer(2)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    device ClusterMissInfo * miss_info = (device ClusterMissInfo *)(act_arena + p.miss_info_byte_offset);
    // Single-Pass All-Layer Miss Discovery: layers AFTER an earlier cold miss keep running
    // (Shared + resident Wiener-MMSE experts) so every cold miss across all 40 layers is found
    // in ONE GPU pass. `LAYER_ENTRY_RES_HC[first_miss]` stays bit-exact for the single replay.

    threadgroup float tg_tok_weights[8][256];
    threadgroup atomic_uint tg_unique_cnt;

    for (uint32_t b = 0; b < 8u; ++b) {
        tg_tok_weights[b][tid] = 0.0f;
    }
    if (tid == 0u) {
        atomic_store_explicit(&tg_unique_cnt, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // SIMD-groups `0..n_batch-1` (`sg < p.n_batch`, up to `8` tokens = `8` SIMD-groups!) compute exact Top-8 + Softmax + Wiener-MMSE!
    if (sg < p.n_batch && sg < 8u) {
        const uint32_t tok = sg;
        device const float * r_row = (device const float *)(act_arena + p.logits_byte_offset) + tok * 256u;

        // Each of the 32 lanes holds 8 candidate logits (`lane + k * 32`)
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
            float full_sq = 0.0f;
            for (uint32_t i = 0; i < 8u; ++i) {
                probs8[i] *= inv8;
                full_sq += probs8[i] * probs8[i];
            }

            bool resident[8];
            bool in_ram_arr[8];
            float kept_mass = 0.0f;
            float kept_sq = 0.0f;
            float missed_sq = 0.0f;
            uint32_t kept_cnt = 0u;
            uint32_t missed_mandatory = 0u;

            const bool do_check_miss = (p.check_miss & 1u) != 0u;
            const bool is_spec_draft = (p.check_miss & 2u) != 0u;
            const bool exact_top8 = (p.min_gate_mass >= 0.99f);
            const bool strict_mode = (p.min_gate_mass > 0.5f);
            const bool relax_deep_tok = is_spec_draft && !strict_mode && (tok >= 4u);
            const float min_tail_p = exact_top8 ? 0.0f : (relax_deep_tok ? 0.038f : 0.012f);
            const uint32_t eff_mand_k = relax_deep_tok ? min(p.mandatory_k, 3u) : p.mandatory_k;

            for (uint32_t i = 0; i < 8u; ++i) {
                const uint32_t eid = top_eid[i];
                const uint64_t off = gpu_offset_table[p.table_base_idx + eid];
                const bool in_ram = (off != 0xFFFFFFFFFFFFFFFFull);
                in_ram_arr[i] = in_ram;

                // Record heavy-probability (`p >= 0.18`) activations for CPU Lagrange-GDSF & Bayesian Markov Preloader!
                if (p.layer_idx < 40u && probs8[i] >= 0.18f && (in_ram || do_check_miss)) {
                    atomic_fetch_or_explicit(
                        &miss_info->high_mass_bitmap[p.layer_idx * 8u + (eid >> 5)],
                        (1u << (eid & 31u)),
                        memory_order_relaxed
                    );
                }

                if (in_ram && (exact_top8 || i < eff_mand_k || probs8[i] >= min_tail_p)) {
                    resident[i] = true;
                    kept_mass += probs8[i];
                    kept_sq += probs8[i] * probs8[i];
                    kept_cnt += 1u;
                } else {
                    resident[i] = false;
                    missed_sq += probs8[i] * probs8[i];
                    if (!in_ram && i < eff_mand_k) {
                        missed_mandatory += 1u;
                    }
                }
            }

            const float rho = 0.14f;
            const float kappa_sq = layer_jacobian_kappa_sq_metal(p.layer_idx);
            const float one_minus_m = 1.0f - kept_mass;
            const float delta_sq = (1.0f - rho) * missed_sq + rho * (one_minus_m * one_minus_m);
            const float e_kl = kappa_sq * delta_sq;

            bool need_sync_replay = false;
            float tau_sync = 0.16f;
            if (p.min_gate_mass >= 0.99f) {
                // Lossless Exact Top-8 Mode (WikiText-2 Top-8 & `--top-k 8` exact!)
                need_sync_replay = (missed_mandatory > 0u);
            } else if (p.min_gate_mass > 0.5f) {
                // Strict Top-8 Prefill mode
                need_sync_replay = (missed_mandatory > 0u && kept_mass < p.min_gate_mass);
            } else {
                // Mathematical epsilon-KL Distortion Stopping Rule:
                // Only relax `tok >= 1` / `tok >= 4` on speculative drafts (`is_spec_draft == true`);
                // committed linear batches (Prefill tails / Teacher-Forced PPL) keep uniform root-quality `tau_sync` for all `tok`!
                if (p.mandatory_k >= 6u) {
                    tau_sync = (!is_spec_draft || tok == 0u) ? 0.115f : ((tok < 4u) ? 0.280f : 0.440f);
                } else {
                    tau_sync = (!is_spec_draft || tok == 0u) ? 0.160f : ((tok < 4u) ? 0.360f : 0.520f);
                }
                need_sync_replay = (missed_mandatory > 0u && e_kl > tau_sync)
                                || (kept_cnt == 0u && missed_mandatory > 0u);
            }

            if (do_check_miss && need_sync_replay) {
                // Greedy 0-1 Minimum-I/O Selection: load ONLY the minimal prefix of cold experts needed to satisfy `\kappa_l^2 \delta_l^2(S) <= 0.80 * tau_sync`!
                float sim_mass = kept_mass;
                float sim_missed_sq = missed_sq;
                const uint32_t lim_k = (p.min_gate_mass > 0.5f) ? 8u : p.mandatory_k;
                for (uint32_t i = 0; i < lim_k; ++i) {
                    if (!in_ram_arr[i]) {
                        const uint32_t eid = top_eid[i];
                        if (p.layer_idx < 40u) {
                            atomic_fetch_or_explicit(
                                &miss_info->missing_bitmap[p.layer_idx * 8u + (eid >> 5)],
                                (1u << (eid & 31u)),
                                memory_order_relaxed
                            );
                        }
                        sim_mass += probs8[i];
                        sim_missed_sq = max(0.0f, sim_missed_sq - probs8[i] * probs8[i]);
                        if (p.min_gate_mass >= 0.99f) {
                            // Load all missing Top-8 experts
                        } else if (p.min_gate_mass > 0.5f) {
                            if (sim_mass >= p.min_gate_mass) break;
                        } else {
                            const float rem_m = max(0.0f, 1.0f - sim_mass);
                            const float sim_ekl = kappa_sq * ((1.0f - rho) * sim_missed_sq + rho * (rem_m * rem_m));
                            if (sim_ekl <= tau_sync * 0.80f) break;
                        }
                    }
                }
                atomic_fetch_min_explicit(&miss_info->first_miss_layer, p.layer_idx, memory_order_relaxed);
            } else {
                // No sync stall! Queue at most 1 heavy cold miss on the primary chain (`tok = 0..3` or linear batch) for FREE background MTP warming!
                const float bg_ekl_thresh = (p.mandatory_k >= 6u) ? 0.070f : 0.085f;
                const uint32_t bg_max_i   = (p.mandatory_k >= 6u) ? 3u : 2u;
                const float bg_min_prob   = (p.mandatory_k >= 6u) ? 0.16f : 0.18f;
                if (do_check_miss && p.layer_idx < 40u && (!is_spec_draft || tok < 4u) && missed_mandatory > 0u && e_kl > bg_ekl_thresh) {
                    for (uint32_t i = 0; i < bg_max_i; ++i) {
                        if (!in_ram_arr[i] && probs8[i] >= bg_min_prob) {
                            const uint32_t eid = top_eid[i];
                            atomic_fetch_or_explicit(
                                &miss_info->missing_bitmap[p.layer_idx * 8u + (eid >> 5)],
                                (1u << (eid & 31u)),
                                memory_order_relaxed
                            );
                            break;
                        }
                    }
                }
            }
            // Always run the resident experts (exact path when no miss; approximate propagation
            // path after a miss so later layers can still discover their own cold misses).
            if (kept_cnt > 0u) {
                // Closed-Form Self-Regularizing Wiener-Ridge MMSE Scale `\alpha^*(S)` (`1.000` when `kept_cnt == 8`, dampens noise as `m_S -> 0`!):
                float alpha_mmse = 1.0f;
                if (kept_cnt < 8u) {
                    const float lambda_ridge = 0.018f;
                    const float num = (1.0f - rho) * kept_sq + rho * kept_mass;
                    const float den = (1.0f - rho) * kept_sq + rho * (kept_mass * kept_mass)
                                    + lambda_ridge * (one_minus_m * one_minus_m);
                    alpha_mmse = min(num / max(den, 1e-12f), 2.15f);
                }
                for (uint32_t i = 0; i < 8u; ++i) {
                    if (resident[i]) {
                        tg_tok_weights[tok][top_eid[i]] = probs8[i] * alpha_mmse;
                    }
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float4 w_lo = float4(
        tg_tok_weights[0][tid],
        tg_tok_weights[1][tid],
        tg_tok_weights[2][tid],
        tg_tok_weights[3][tid]
    );
    const float4 w_hi = float4(
        tg_tok_weights[4][tid],
        tg_tok_weights[5][tid],
        tg_tok_weights[6][tid],
        tg_tok_weights[7][tid]
    );
    uint32_t mask = 0u;
    if (w_lo.x > 0.0f) mask |= 1u;
    if (w_lo.y > 0.0f) mask |= 2u;
    if (w_lo.z > 0.0f) mask |= 4u;
    if (w_lo.w > 0.0f) mask |= 8u;
    if (w_hi.x > 0.0f) mask |= 16u;
    if (w_hi.y > 0.0f) mask |= 32u;
    if (w_hi.z > 0.0f) mask |= 64u;
    if (w_hi.w > 0.0f) mask |= 128u;

    if (mask != 0u) {
        if (p.layer_idx < 40u) {
            atomic_fetch_or_explicit(
                &miss_info->used_bitmap[p.layer_idx * 8u + (tid >> 5)],
                (1u << (tid & 31u)),
                memory_order_relaxed
            );
        }
        const uint32_t u_idx = atomic_fetch_add_explicit(&tg_unique_cnt, 1u, memory_order_relaxed);
        if (u_idx < 64u) {
            device UniqueMoeTask * tasks = (device UniqueMoeTask *)(act_arena + p.unique_tasks_byte_offset);
            tasks[u_idx].tok_weights_lo   = w_lo;
            tasks[u_idx].tok_weights_hi   = w_hi;
            tasks[u_idx].slot_byte_offset = gpu_offset_table[p.table_base_idx + tid];
            tasks[u_idx].active_mask      = mask;
            tasks[u_idx].pad0             = tid;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        const uint32_t final_cnt = min(atomic_load_explicit(&tg_unique_cnt, memory_order_relaxed), 64u);
        device uint32_t * out_cnt = (device uint32_t *)(act_arena + p.unique_count_byte_offset);
        out_cnt[0] = final_cnt;
        // Write MTLDispatchThreadgroupsIndirectArguments at +16 B (128-bit aligned inside 256 B slot)
        out_cnt[4] = (p.inter_size + 3u) / 4u;
        out_cnt[5] = final_cnt;
        out_cnt[6] = 1u;
    }
}

// Fixed Grid: (inter_size / 4 = 128, eff_max_u, 1), Threadgroup: 128 threads (`n_batch = 1..4` SRAM IQ-LUT + 1-tok fast path!)
kernel void qwen4_moe_unique_gate_up_silu(
    device const uint8_t         * expert_arena [[buffer(0)]],
    device uint8_t               * act_arena    [[buffer(1)]],
    constant UniqueMoeLayerParams & p           [[buffer(2)]],
    threadgroup uint32_t         * tg_lut       [[threadgroup(0)]],
    uint3  tg_pos [[threadgroup_position_in_grid]],
    uint   tid    [[thread_index_in_threadgroup]],
    uint   sg_id  [[simdgroup_index_in_threadgroup]],
    uint   lane   [[thread_index_in_simdgroup]]
) {
    const uint32_t u_idx = tg_pos.y;
    const uint32_t num_unique = *((device const uint32_t *)(act_arena + p.unique_count_byte_offset));
    if (u_idx >= num_unique) return;

    const uint32_t g_type = HAS_FC_A ? FC_TYPE_A : p.gate_type;
    const uint32_t u_type = HAS_FC_B ? FC_TYPE_B : p.up_type;
    stage_single_iq_lut(tid, g_type, tg_lut);

    const uint32_t row_idx = tg_pos.x * 4u + sg_id;
    if (row_idx >= p.inter_size) return;

    const UniqueMoeTask task = ((device const UniqueMoeTask *)(act_arena + p.unique_tasks_byte_offset))[u_idx];
    const uint32_t mask = task.active_mask;

    const uint32_t gate_stride = ggml_row_bytes_metal(g_type, p.hidden_size);
    const uint32_t up_stride   = ggml_row_bytes_metal(u_type, p.hidden_size);

    device const uint8_t * gate_row = expert_arena + task.slot_byte_offset + uint64_t(row_idx) * uint64_t(gate_stride);
    device const uint8_t * up_row   = expert_arena + task.slot_byte_offset + uint64_t(p.gate_bytes) + uint64_t(row_idx) * uint64_t(up_stride);
    device const float4  * x4_base  = (device const float4 *)(act_arena + p.x_byte_offset);

    const uint32_t n_sb = p.hidden_size / 256u;
    const uint32_t x_stride4 = p.hidden_size / 4u;
    const bool same_gu = (g_type == u_type);
    float w[8];

    // Zero-branch single-token fast path (~55% of speculative experts have popcount(mask) == 1!):
    if (mask != 0u && (mask & (mask - 1u)) == 0u) {
        const uint32_t single_t = ctz(mask);
        if (single_t >= p.n_batch) return;
        device const float4 * x4_t = x4_base + single_t * x_stride4;
        float acc_g1 = 0.0f;
        float acc_u1 = 0.0f;
        for (uint32_t sb = 0; sb < n_sb; ++sb) {
            const uint32_t v4_off = sb * 64u + lane * 2u;
            const float4 x0 = x4_t[v4_off];
            const float4 x1 = x4_t[v4_off + 1u];
            decode_8_weights_lane_lut(g_type, gate_row, sb, lane, w, tg_lut);
            acc_g1 += dot(float4(w[0], w[1], w[2], w[3]), x0) + dot(float4(w[4], w[5], w[6], w[7]), x1);
            if (same_gu) {
                decode_8_weights_lane_lut(u_type, up_row, sb, lane, w, tg_lut);
            } else {
                decode_8_weights_lane(u_type, up_row, sb, lane, w);
            }
            acc_u1 += dot(float4(w[0], w[1], w[2], w[3]), x0) + dot(float4(w[4], w[5], w[6], w[7]), x1);
        }
        const float g1 = simd_sum(acc_g1);
        const float u1 = simd_sum(acc_u1);
        if (lane == 0u) {
            const uint32_t stride_tok = max(p.n_batch, 1u);
            device float * inter_base = (device float *)(act_arena + p.inter_byte_offset) + (u_idx * stride_tok) * p.inter_size;
            inter_base[single_t * p.inter_size + row_idx] = (g1 / (1.0f + exp(-g1))) * u1;
        }
        return;
    }

    float4 acc_g = float4(0.0f);
    float4 acc_u = float4(0.0f);

    for (uint32_t sb = 0; sb < n_sb; ++sb) {
        decode_8_weights_lane_lut(g_type, gate_row, sb, lane, w, tg_lut);
        const float4 wg0 = float4(w[0], w[1], w[2], w[3]);
        const float4 wg1 = float4(w[4], w[5], w[6], w[7]);

        if (same_gu) {
            decode_8_weights_lane_lut(u_type, up_row, sb, lane, w, tg_lut);
        } else {
            decode_8_weights_lane(u_type, up_row, sb, lane, w);
        }
        const float4 wu0 = float4(w[0], w[1], w[2], w[3]);
        const float4 wu1 = float4(w[4], w[5], w[6], w[7]);
        const uint32_t v4_off = sb * 64u + lane * 2u;

        if (mask & 1u) {
            const float4 x0 = x4_base[v4_off]; const float4 x1 = x4_base[v4_off + 1u];
            acc_g.x += dot(wg0, x0) + dot(wg1, x1);
            acc_u.x += dot(wu0, x0) + dot(wu1, x1);
        }
        if (mask & 2u) {
            const float4 x0 = x4_base[x_stride4 + v4_off]; const float4 x1 = x4_base[x_stride4 + v4_off + 1u];
            acc_g.y += dot(wg0, x0) + dot(wg1, x1);
            acc_u.y += dot(wu0, x0) + dot(wu1, x1);
        }
        if (mask & 4u) {
            const float4 x0 = x4_base[2u * x_stride4 + v4_off]; const float4 x1 = x4_base[2u * x_stride4 + v4_off + 1u];
            acc_g.z += dot(wg0, x0) + dot(wg1, x1);
            acc_u.z += dot(wu0, x0) + dot(wu1, x1);
        }
        if (mask & 8u) {
            const float4 x0 = x4_base[3u * x_stride4 + v4_off]; const float4 x1 = x4_base[3u * x_stride4 + v4_off + 1u];
            acc_g.w += dot(wg0, x0) + dot(wg1, x1);
            acc_u.w += dot(wu0, x0) + dot(wu1, x1);
        }
    }

    const float4 g4 = simd_sum(acc_g);
    const float4 u4 = simd_sum(acc_u);
    if (lane == 0u) {
        const uint32_t stride_tok = max(p.n_batch, 1u);
        device float * inter_base = (device float *)(act_arena + p.inter_byte_offset) + (u_idx * stride_tok) * p.inter_size;
        if (mask & 1u) inter_base[0u * p.inter_size + row_idx] = (g4.x / (1.0f + exp(-g4.x))) * u4.x;
        if ((mask & 2u) && p.n_batch > 1u) inter_base[1u * p.inter_size + row_idx] = (g4.y / (1.0f + exp(-g4.y))) * u4.y;
        if ((mask & 4u) && p.n_batch > 2u) inter_base[2u * p.inter_size + row_idx] = (g4.z / (1.0f + exp(-g4.z))) * u4.z;
        if ((mask & 8u) && p.n_batch > 3u) inter_base[3u * p.inter_size + row_idx] = (g4.w / (1.0f + exp(-g4.w))) * u4.w;
    }
}

// VGPR-Conserved `n_batch = 5..8` Unique-Expert Gate+Up+SiLU (SRAM IQ-LUT + `half4` weights!)
kernel void qwen4_moe_unique_gate_up_silu_k8(
    device const uint8_t         * expert_arena [[buffer(0)]],
    device uint8_t               * act_arena    [[buffer(1)]],
    constant UniqueMoeLayerParams & p           [[buffer(2)]],
    threadgroup uint32_t         * tg_lut       [[threadgroup(0)]],
    uint3  tg_pos [[threadgroup_position_in_grid]],
    uint   tid    [[thread_index_in_threadgroup]],
    uint   sg_id  [[simdgroup_index_in_threadgroup]],
    uint   lane   [[thread_index_in_simdgroup]]
) {
    const uint32_t u_idx = tg_pos.y;
    const uint32_t num_unique = *((device const uint32_t *)(act_arena + p.unique_count_byte_offset));
    if (u_idx >= num_unique) return;

    const uint32_t g_type = HAS_FC_A ? FC_TYPE_A : p.gate_type;
    const uint32_t u_type = HAS_FC_B ? FC_TYPE_B : p.up_type;
    stage_single_iq_lut(tid, g_type, tg_lut);

    const uint32_t row_idx = tg_pos.x * 4u + sg_id;
    if (row_idx >= p.inter_size) return;

    const UniqueMoeTask task = ((device const UniqueMoeTask *)(act_arena + p.unique_tasks_byte_offset))[u_idx];
    const uint32_t mask = task.active_mask;

    const uint32_t gate_stride = ggml_row_bytes_metal(g_type, p.hidden_size);
    const uint32_t up_stride   = ggml_row_bytes_metal(u_type, p.hidden_size);

    device const uint8_t * gate_row = expert_arena + task.slot_byte_offset + uint64_t(row_idx) * uint64_t(gate_stride);
    device const uint8_t * up_row   = expert_arena + task.slot_byte_offset + uint64_t(p.gate_bytes) + uint64_t(row_idx) * uint64_t(up_stride);
    device const float4  * x4_base  = (device const float4 *)(act_arena + p.x_byte_offset);

    const uint32_t n_sb = p.hidden_size / 256u;
    const uint32_t x_stride4 = p.hidden_size / 4u;
    const bool same_gu = (g_type == u_type);
    float w[8];

    // Zero-branch single-token fast path (`~55%` of speculative tree experts have `popcount(mask) == 1`!):
    if (mask != 0u && (mask & (mask - 1u)) == 0u) {
        const uint32_t single_t = ctz(mask);
        if (single_t >= p.n_batch) return;
        device const float4 * x4_t = x4_base + single_t * x_stride4;
        float acc_g1 = 0.0f;
        float acc_u1 = 0.0f;
        for (uint32_t sb = 0; sb < n_sb; ++sb) {
            const uint32_t v4_off = sb * 64u + lane * 2u;
            const float4 x0 = x4_t[v4_off];
            const float4 x1 = x4_t[v4_off + 1u];
            decode_8_weights_lane_lut(g_type, gate_row, sb, lane, w, tg_lut);
            acc_g1 += dot(float4(w[0], w[1], w[2], w[3]), x0) + dot(float4(w[4], w[5], w[6], w[7]), x1);
            if (same_gu) {
                decode_8_weights_lane_lut(u_type, up_row, sb, lane, w, tg_lut);
            } else {
                decode_8_weights_lane(u_type, up_row, sb, lane, w);
            }
            acc_u1 += dot(float4(w[0], w[1], w[2], w[3]), x0) + dot(float4(w[4], w[5], w[6], w[7]), x1);
        }
        const float g1 = simd_sum(acc_g1);
        const float u1 = simd_sum(acc_u1);
        if (lane == 0u) {
            const uint32_t stride_tok = max(p.n_batch, 1u);
            device float * inter_base = (device float *)(act_arena + p.inter_byte_offset) + (u_idx * stride_tok) * p.inter_size;
            inter_base[single_t * p.inter_size + row_idx] = (g1 / (1.0f + exp(-g1))) * u1;
        }
        return;
    }

    float4 acc_g = float4(0.0f), acc_g_hi = float4(0.0f);
    float4 acc_u = float4(0.0f), acc_u_hi = float4(0.0f);
    const bool has_lo = (mask & 0x0Fu) != 0u;
    const bool has_hi = (mask & 0xF0u) != 0u;

    for (uint32_t sb = 0; sb < n_sb; ++sb) {
        decode_8_weights_lane_lut(g_type, gate_row, sb, lane, w, tg_lut);
        const half4 wg0 = half4(half(w[0]), half(w[1]), half(w[2]), half(w[3]));
        const half4 wg1 = half4(half(w[4]), half(w[5]), half(w[6]), half(w[7]));

        if (same_gu) {
            decode_8_weights_lane_lut(u_type, up_row, sb, lane, w, tg_lut);
        } else {
            decode_8_weights_lane(u_type, up_row, sb, lane, w);
        }
        const half4 wu0 = half4(half(w[0]), half(w[1]), half(w[2]), half(w[3]));
        const half4 wu1 = half4(half(w[4]), half(w[5]), half(w[6]), half(w[7]));
        const uint32_t v4_off = sb * 64u + lane * 2u;

        if (has_lo) {
            if (mask & 1u) {
                const float4 x0 = x4_base[v4_off]; const float4 x1 = x4_base[v4_off + 1u];
                acc_g.x += dot(float4(wg0), x0) + dot(float4(wg1), x1);
                acc_u.x += dot(float4(wu0), x0) + dot(float4(wu1), x1);
            }
            if (mask & 2u) {
                const float4 x0 = x4_base[x_stride4 + v4_off]; const float4 x1 = x4_base[x_stride4 + v4_off + 1u];
                acc_g.y += dot(float4(wg0), x0) + dot(float4(wg1), x1);
                acc_u.y += dot(float4(wu0), x0) + dot(float4(wu1), x1);
            }
            if (mask & 4u) {
                const float4 x0 = x4_base[2u * x_stride4 + v4_off]; const float4 x1 = x4_base[2u * x_stride4 + v4_off + 1u];
                acc_g.z += dot(float4(wg0), x0) + dot(float4(wg1), x1);
                acc_u.z += dot(float4(wu0), x0) + dot(float4(wu1), x1);
            }
            if (mask & 8u) {
                const float4 x0 = x4_base[3u * x_stride4 + v4_off]; const float4 x1 = x4_base[3u * x_stride4 + v4_off + 1u];
                acc_g.w += dot(float4(wg0), x0) + dot(float4(wg1), x1);
                acc_u.w += dot(float4(wu0), x0) + dot(float4(wu1), x1);
            }
        }
        if (has_hi) {
            if (mask & 16u) {
                const float4 x0 = x4_base[4u * x_stride4 + v4_off]; const float4 x1 = x4_base[4u * x_stride4 + v4_off + 1u];
                acc_g_hi.x += dot(float4(wg0), x0) + dot(float4(wg1), x1);
                acc_u_hi.x += dot(float4(wu0), x0) + dot(float4(wu1), x1);
            }
            if (mask & 32u) {
                const float4 x0 = x4_base[5u * x_stride4 + v4_off]; const float4 x1 = x4_base[5u * x_stride4 + v4_off + 1u];
                acc_g_hi.y += dot(float4(wg0), x0) + dot(float4(wg1), x1);
                acc_u_hi.y += dot(float4(wu0), x0) + dot(float4(wu1), x1);
            }
            if (mask & 64u) {
                const float4 x0 = x4_base[6u * x_stride4 + v4_off]; const float4 x1 = x4_base[6u * x_stride4 + v4_off + 1u];
                acc_g_hi.z += dot(float4(wg0), x0) + dot(float4(wg1), x1);
                acc_u_hi.z += dot(float4(wu0), x0) + dot(float4(wu1), x1);
            }
            if (mask & 128u) {
                const float4 x0 = x4_base[7u * x_stride4 + v4_off]; const float4 x1 = x4_base[7u * x_stride4 + v4_off + 1u];
                acc_g_hi.w += dot(float4(wg0), x0) + dot(float4(wg1), x1);
                acc_u_hi.w += dot(float4(wu0), x0) + dot(float4(wu1), x1);
            }
        }
    }

    const float4 g4 = has_lo ? simd_sum(acc_g) : float4(0.0f);
    const float4 u4 = has_lo ? simd_sum(acc_u) : float4(0.0f);
    const float4 g4_hi = has_hi ? simd_sum(acc_g_hi) : float4(0.0f);
    const float4 u4_hi = has_hi ? simd_sum(acc_u_hi) : float4(0.0f);
    if (lane == 0u) {
        const uint32_t stride_tok = max(p.n_batch, 1u);
        device float * inter_base = (device float *)(act_arena + p.inter_byte_offset) + (u_idx * stride_tok) * p.inter_size;
        if (has_lo) {
            if (mask & 1u) inter_base[0u * p.inter_size + row_idx] = (g4.x / (1.0f + exp(-g4.x))) * u4.x;
            if (mask & 2u) inter_base[1u * p.inter_size + row_idx] = (g4.y / (1.0f + exp(-g4.y))) * u4.y;
            if (mask & 4u) inter_base[2u * p.inter_size + row_idx] = (g4.z / (1.0f + exp(-g4.z))) * u4.z;
            if (mask & 8u) inter_base[3u * p.inter_size + row_idx] = (g4.w / (1.0f + exp(-g4.w))) * u4.w;
        }
        if (has_hi) {
            if ((mask & 16u) && p.n_batch > 4u) inter_base[4u * p.inter_size + row_idx] = (g4_hi.x / (1.0f + exp(-g4_hi.x))) * u4_hi.x;
            if ((mask & 32u) && p.n_batch > 5u) inter_base[5u * p.inter_size + row_idx] = (g4_hi.y / (1.0f + exp(-g4_hi.y))) * u4_hi.y;
            if ((mask & 64u) && p.n_batch > 6u) inter_base[6u * p.inter_size + row_idx] = (g4_hi.z / (1.0f + exp(-g4_hi.z))) * u4_hi.z;
            if ((mask & 128u) && p.n_batch > 7u) inter_base[7u * p.inter_size + row_idx] = (g4_hi.w / (1.0f + exp(-g4_hi.w))) * u4_hi.w;
        }
    }
}

// B4: 32-Lane Coalesced 4-Way Split-K Hardware `simdgroup_matrix<half, 8, 8>` Unique-Expert Gate+Up+SiLU:
// - Grid: `((inter_size + 7) / 8 = 64, max_unique_tasks, 1)`, Threadgroup: `128` threads (`4` SIMD-groups = `8` rows x `8` tokens/TG!)
// - ALL `32` lanes of each SIMD-group decode `2` full superblocks coalesced (`16` barriers total instead of `192`!)
kernel void qwen4_moe_unique_gate_up_simd8x8(
    device const uint8_t          * expert_arena [[buffer(0)]],
    device uint8_t                * act_arena    [[buffer(1)]],
    constant UniqueMoeLayerParams & p            [[buffer(2)]],
    uint3  tg_pos [[threadgroup_position_in_grid]],
    uint   tid    [[thread_index_in_threadgroup]],
    uint   sg_id  [[simdgroup_index_in_threadgroup]],
    uint   lane   [[thread_index_in_simdgroup]]
) {
    const uint32_t u_idx = tg_pos.y;
    const uint32_t num_unique = *((device const uint32_t *)(act_arena + p.unique_count_byte_offset));
    const uint32_t row0 = tg_pos.x * 8u;
    if (u_idx >= num_unique || row0 >= p.inter_size) return;

    const UniqueMoeTask task = ((device const UniqueMoeTask *)(act_arena + p.unique_tasks_byte_offset))[u_idx];
    const uint32_t mask = task.active_mask;

    const uint32_t g_type = HAS_FC_A ? FC_TYPE_A : p.gate_type;
    const uint32_t u_type = HAS_FC_B ? FC_TYPE_B : p.up_type;
    const uint32_t gate_stride = ggml_row_bytes_metal(g_type, p.hidden_size);
    const uint32_t up_stride   = ggml_row_bytes_metal(u_type, p.hidden_size);

    const uint32_t r0 = min(row0 + sg_id * 2u, p.inter_size - 1u);
    const uint32_t r1 = min(row0 + sg_id * 2u + 1u, p.inter_size - 1u);
    device const uint8_t * g_ptr0 = expert_arena + task.slot_byte_offset + uint64_t(r0) * uint64_t(gate_stride);
    device const uint8_t * g_ptr1 = expert_arena + task.slot_byte_offset + uint64_t(r1) * uint64_t(gate_stride);
    device const uint8_t * u_ptr0 = expert_arena + task.slot_byte_offset + uint64_t(p.gate_bytes) + uint64_t(r0) * uint64_t(up_stride);
    device const uint8_t * u_ptr1 = expert_arena + task.slot_byte_offset + uint64_t(p.gate_bytes) + uint64_t(r1) * uint64_t(up_stride);
    device const float   * x_base = (device const float *)(act_arena + p.x_byte_offset);

    threadgroup half tg_x[256][8];   // 4,096 B (stride `8` halfs = `16 B = 4` banks -> `0` bank conflicts!)
    threadgroup half tg_w[8][264];   // 4,224 B (stride `264` halfs = `528 B mod 128 B = 16 B = 4` banks -> `0` bank conflicts!)

    simdgroup_matrix<float, 8, 8> acc_g(0.0f);
    simdgroup_matrix<float, 8, 8> acc_u(0.0f);

    const uint32_t n_sb = p.hidden_size / 256u;
    const uint32_t k_start = sg_id * 64u;
    half4 w0, w1;

    for (uint32_t sb = 0; sb < n_sb; ++sb) {
        const uint32_t col_base = sb * 256u;
        for (uint32_t idx = tid; idx < 2048u; idx += 128u) {
            const uint32_t k_c = idx >> 3;
            const uint32_t t_i = idx & 7u;
            const float xv = (t_i < p.n_batch && ((mask & (1u << t_i)) != 0u))
                ? x_base[t_i * p.hidden_size + col_base + k_c]
                : 0.0f;
            tg_x[k_c][t_i] = half(clamp(xv, -65500.0f, 65500.0f));
        }
        decode_8_weights_half4(g_type, g_ptr0, sb, lane, w0, w1);
        {
            threadgroup half4 * dst0 = (threadgroup half4 *)&tg_w[sg_id * 2u][lane * 8u];
            dst0[0] = w0;
            dst0[1] = w1;
        }
        decode_8_weights_half4(g_type, g_ptr1, sb, lane, w0, w1);
        {
            threadgroup half4 * dst1 = (threadgroup half4 *)&tg_w[sg_id * 2u + 1u][lane * 8u];
            dst1[0] = w0;
            dst1[1] = w1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint32_t kk = k_start; kk < k_start + 64u; kk += 8u) {
            simdgroup_matrix<half, 8, 8> mat_w, mat_x;
            simdgroup_load(mat_w, &tg_w[0][kk], 264);
            simdgroup_load(mat_x, &tg_x[kk][0], 8);
            simdgroup_multiply_accumulate(acc_g, mat_w, mat_x, acc_g);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        decode_8_weights_half4(u_type, u_ptr0, sb, lane, w0, w1);
        {
            threadgroup half4 * dst0 = (threadgroup half4 *)&tg_w[sg_id * 2u][lane * 8u];
            dst0[0] = w0;
            dst0[1] = w1;
        }
        decode_8_weights_half4(u_type, u_ptr1, sb, lane, w0, w1);
        {
            threadgroup half4 * dst1 = (threadgroup half4 *)&tg_w[sg_id * 2u + 1u][lane * 8u];
            dst1[0] = w0;
            dst1[1] = w1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint32_t kk = k_start; kk < k_start + 64u; kk += 8u) {
            simdgroup_matrix<half, 8, 8> mat_w, mat_x;
            simdgroup_load(mat_w, &tg_w[0][kk], 264);
            simdgroup_load(mat_x, &tg_x[kk][0], 8);
            simdgroup_multiply_accumulate(acc_u, mat_w, mat_x, acc_u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float * part_g = (threadgroup float *)&tg_w[0][0];
    threadgroup float * part_u = part_g + 256u; // 1,024 B + 1,024 B = 2,048 B <= 4,096 B!
    simdgroup_store(acc_g, part_g + sg_id * 64u, 8);
    simdgroup_store(acc_u, part_u + sg_id * 64u, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64u) {
        const uint32_t r = tid >> 3;
        const uint32_t t = tid & 7u;
        if (row0 + r < p.inter_size && t < p.n_batch && ((mask & (1u << t)) != 0u)) {
            const float g = part_g[0u * 64u + tid] + part_g[1u * 64u + tid] + part_g[2u * 64u + tid] + part_g[3u * 64u + tid];
            const float u = part_u[0u * 64u + tid] + part_u[1u * 64u + tid] + part_u[2u * 64u + tid] + part_u[3u * 64u + tid];
            device float * inter_base = (device float *)(act_arena + p.inter_byte_offset) + (u_idx * p.n_batch) * p.inter_size;
            inter_base[t * p.inter_size + (row0 + r)] = (g / (1.0f + exp(-g))) * u;
        }
    }
}

// Fixed Grid: (hidden_size / 8 = 256, 1, 1), Threadgroup: 128 threads (`n_batch = 1..4` SRAM IQ-LUT + 1-tok fast path!)
kernel void qwen4_moe_unique_down_accum(
    device const uint8_t         * expert_arena [[buffer(0)]],
    device uint8_t               * act_arena    [[buffer(1)]],
    constant UniqueMoeLayerParams & p           [[buffer(2)]],
    threadgroup uint32_t         * tg_lut       [[threadgroup(0)]],
    uint3  tg_pos [[threadgroup_position_in_grid]],
    uint   tid    [[thread_index_in_threadgroup]],
    uint   sg_id  [[simdgroup_index_in_threadgroup]],
    uint   lane   [[thread_index_in_simdgroup]]
) {
    const uint32_t num_unique = *((device const uint32_t *)(act_arena + p.unique_count_byte_offset));
    if (num_unique == 0u) return;

    const uint32_t d_type = HAS_FC_A ? FC_TYPE_A : p.down_type;
    stage_single_iq_lut(tid, d_type, tg_lut);

    const uint32_t row0 = tg_pos.x * 8u + sg_id * 2u;
    if (row0 >= p.hidden_size) return;

    const uint32_t down_stride = ggml_row_bytes_metal(d_type, p.inter_size);
    const uint64_t down_base0 = uint64_t(p.gate_bytes) + uint64_t(p.up_bytes) + uint64_t(row0) * uint64_t(down_stride);
    device const UniqueMoeTask * tasks = (device const UniqueMoeTask *)(act_arena + p.unique_tasks_byte_offset);
    device const float4 * inter4_all   = (device const float4 *)(act_arena + p.inter_byte_offset);
    const uint32_t inter_v4_stride     = p.inter_size / 4u; // 128 float4s

    float4 tot0 = float4(0.0f), tot1 = float4(0.0f);
    float wd[8];

    for (uint32_t ui = 0; ui < num_unique; ++ui) {
        const UniqueMoeTask task = tasks[ui];
        const uint32_t mask = task.active_mask;
        if (mask == 0u) continue;
        device const uint8_t * dr0 = expert_arena + task.slot_byte_offset + down_base0;
        device const uint8_t * dr1 = dr0 + down_stride;
        const uint32_t stride_tok = max(p.n_batch, 1u);
        device const float4 * t_inter4 = inter4_all + (ui * stride_tok) * inter_v4_stride;

        if ((mask & (mask - 1u)) == 0u) {
            const uint32_t single_t = ctz(mask);
            if (single_t < p.n_batch) {
                device const float4 * i_t = t_inter4 + single_t * inter_v4_stride;
                float s0 = 0.0f, s1 = 0.0f;
                for (uint32_t sb = 0; sb < 2u; ++sb) {
                    const uint32_t v4_off = sb * 64u + lane * 2u;
                    const float4 i0 = i_t[v4_off];
                    const float4 i1 = i_t[v4_off + 1u];
                    decode_8_weights_lane_lut(d_type, dr0, sb, lane, wd, tg_lut);
                    s0 += dot(float4(wd[0], wd[1], wd[2], wd[3]), i0) + dot(float4(wd[4], wd[5], wd[6], wd[7]), i1);
                    decode_8_weights_lane_lut(d_type, dr1, sb, lane, wd, tg_lut);
                    s1 += dot(float4(wd[0], wd[1], wd[2], wd[3]), i0) + dot(float4(wd[4], wd[5], wd[6], wd[7]), i1);
                }
                const float tw = (single_t == 0u) ? task.tok_weights_lo.x
                               : (single_t == 1u) ? task.tok_weights_lo.y
                               : (single_t == 2u) ? task.tok_weights_lo.z : task.tok_weights_lo.w;
                if (single_t == 0u) { tot0.x = fma(tw, s0, tot0.x); tot1.x = fma(tw, s1, tot1.x); }
                else if (single_t == 1u) { tot0.y = fma(tw, s0, tot0.y); tot1.y = fma(tw, s1, tot1.y); }
                else if (single_t == 2u) { tot0.z = fma(tw, s0, tot0.z); tot1.z = fma(tw, s1, tot1.z); }
                else { tot0.w = fma(tw, s0, tot0.w); tot1.w = fma(tw, s1, tot1.w); }
            }
            continue;
        }

        float4 sub0 = float4(0.0f), sub1 = float4(0.0f);
        for (uint32_t sb = 0; sb < 2u; ++sb) {
            decode_8_weights_lane_lut(d_type, dr0, sb, lane, wd, tg_lut);
            const float4 w0_0 = float4(wd[0], wd[1], wd[2], wd[3]);
            const float4 w0_1 = float4(wd[4], wd[5], wd[6], wd[7]);

            decode_8_weights_lane_lut(d_type, dr1, sb, lane, wd, tg_lut);
            const float4 w1_0 = float4(wd[0], wd[1], wd[2], wd[3]);
            const float4 w1_1 = float4(wd[4], wd[5], wd[6], wd[7]);

            const uint32_t v4_off = sb * 64u + lane * 2u;
            if (mask & 1u) {
                const float4 i0 = t_inter4[v4_off]; const float4 i1 = t_inter4[v4_off + 1u];
                sub0.x += dot(w0_0, i0) + dot(w0_1, i1);
                sub1.x += dot(w1_0, i0) + dot(w1_1, i1);
            }
            if ((mask & 2u) && p.n_batch > 1u) {
                const float4 i0 = t_inter4[inter_v4_stride + v4_off]; const float4 i1 = t_inter4[inter_v4_stride + v4_off + 1u];
                sub0.y += dot(w0_0, i0) + dot(w0_1, i1);
                sub1.y += dot(w1_0, i0) + dot(w1_1, i1);
            }
            if ((mask & 4u) && p.n_batch > 2u) {
                const float4 i0 = t_inter4[2u * inter_v4_stride + v4_off]; const float4 i1 = t_inter4[2u * inter_v4_stride + v4_off + 1u];
                sub0.z += dot(w0_0, i0) + dot(w0_1, i1);
                sub1.z += dot(w1_0, i0) + dot(w1_1, i1);
            }
            if ((mask & 8u) && p.n_batch > 3u) {
                const float4 i0 = t_inter4[3u * inter_v4_stride + v4_off]; const float4 i1 = t_inter4[3u * inter_v4_stride + v4_off + 1u];
                sub0.w += dot(w0_0, i0) + dot(w0_1, i1);
                sub1.w += dot(w1_0, i0) + dot(w1_1, i1);
            }
        }
        tot0 = fma(task.tok_weights_lo, sub0, tot0);
        tot1 = fma(task.tok_weights_lo, sub1, tot1);
    }

    const float4 out0 = simd_sum(tot0);
    const float4 out1 = simd_sum(tot1);

    if (lane == 0u) {
        device float * y_base = (device float *)(act_arena + p.y_byte_offset);
        y_base[row0] += out0.x;
        y_base[row0 + 1u] += out1.x;
        if (p.n_batch > 1u) { y_base[p.hidden_size + row0] += out0.y; y_base[p.hidden_size + row0 + 1u] += out1.y; }
        if (p.n_batch > 2u) { y_base[2u * p.hidden_size + row0] += out0.z; y_base[2u * p.hidden_size + row0 + 1u] += out1.z; }
        if (p.n_batch > 3u) { y_base[3u * p.hidden_size + row0] += out0.w; y_base[3u * p.hidden_size + row0 + 1u] += out1.w; }
    }
}

// VGPR-Conserved `n_batch = 5..8` Unique-Expert Down (SRAM IQ-LUT + `NR0 = 2` + `half4` weights!)
kernel void qwen4_moe_unique_down_accum_k8(
    device const uint8_t         * expert_arena [[buffer(0)]],
    device uint8_t               * act_arena    [[buffer(1)]],
    constant UniqueMoeLayerParams & p           [[buffer(2)]],
    threadgroup uint32_t         * tg_lut       [[threadgroup(0)]],
    uint3  tg_pos [[threadgroup_position_in_grid]],
    uint   tid    [[thread_index_in_threadgroup]],
    uint   sg_id  [[simdgroup_index_in_threadgroup]],
    uint   lane   [[thread_index_in_simdgroup]]
) {
    const uint32_t num_unique = *((device const uint32_t *)(act_arena + p.unique_count_byte_offset));
    if (num_unique == 0u) return;

    const uint32_t d_type = HAS_FC_A ? FC_TYPE_A : p.down_type;
    stage_single_iq_lut(tid, d_type, tg_lut);

    const uint32_t row0 = tg_pos.x * 8u + sg_id * 2u;
    if (row0 >= p.hidden_size) return;

    const uint32_t down_stride = ggml_row_bytes_metal(d_type, p.inter_size);
    const uint64_t down_base0 = uint64_t(p.gate_bytes) + uint64_t(p.up_bytes) + uint64_t(row0) * uint64_t(down_stride);
    device const UniqueMoeTask * tasks = (device const UniqueMoeTask *)(act_arena + p.unique_tasks_byte_offset);
    device const float4 * inter4_all   = (device const float4 *)(act_arena + p.inter_byte_offset);
    const uint32_t inter_v4_stride     = p.inter_size / 4u; // 128 float4s

    float4 tot0_lo = float4(0.0f), tot1_lo = float4(0.0f);
    float4 tot0_hi = float4(0.0f), tot1_hi = float4(0.0f);
    float wd[8];

    for (uint32_t ui = 0; ui < num_unique; ++ui) {
        const UniqueMoeTask task = tasks[ui];
        const uint32_t mask = task.active_mask;
        if (mask == 0u) continue;
        const uint64_t slot_off = task.slot_byte_offset;
        device const uint8_t * dr0 = expert_arena + slot_off + down_base0;
        device const uint8_t * dr1 = dr0 + down_stride;
        const uint32_t stride_tok = max(p.n_batch, 1u);
        device const float4 * t_inter4 = inter4_all + (ui * stride_tok) * inter_v4_stride;

        // Zero-branch single-token fast path (`popcount(mask) == 1`): 2 scalar accumulators, hoisted weight!
        if ((mask & (mask - 1u)) == 0u) {
            const uint32_t single_t = ctz(mask);
            if (single_t < p.n_batch) {
                device const float4 * i_t = t_inter4 + single_t * inter_v4_stride;
                float s0 = 0.0f, s1 = 0.0f;
                for (uint32_t sb = 0; sb < 2u; ++sb) {
                    const uint32_t v4_off = sb * 64u + lane * 2u;
                    const float4 i0 = i_t[v4_off];
                    const float4 i1 = i_t[v4_off + 1u];
                    decode_8_weights_lane_lut(d_type, dr0, sb, lane, wd, tg_lut);
                    s0 += dot(float4(wd[0], wd[1], wd[2], wd[3]), i0) + dot(float4(wd[4], wd[5], wd[6], wd[7]), i1);
                    decode_8_weights_lane_lut(d_type, dr1, sb, lane, wd, tg_lut);
                    s1 += dot(float4(wd[0], wd[1], wd[2], wd[3]), i0) + dot(float4(wd[4], wd[5], wd[6], wd[7]), i1);
                }
                const float tw = (single_t < 4u)
                    ? ((single_t == 0u) ? task.tok_weights_lo.x : (single_t == 1u) ? task.tok_weights_lo.y : (single_t == 2u) ? task.tok_weights_lo.z : task.tok_weights_lo.w)
                    : ((single_t == 4u) ? task.tok_weights_hi.x : (single_t == 5u) ? task.tok_weights_hi.y : (single_t == 6u) ? task.tok_weights_hi.z : task.tok_weights_hi.w);
                switch (single_t) {
                    case 0u: tot0_lo.x = fma(tw, s0, tot0_lo.x); tot1_lo.x = fma(tw, s1, tot1_lo.x); break;
                    case 1u: tot0_lo.y = fma(tw, s0, tot0_lo.y); tot1_lo.y = fma(tw, s1, tot1_lo.y); break;
                    case 2u: tot0_lo.z = fma(tw, s0, tot0_lo.z); tot1_lo.z = fma(tw, s1, tot1_lo.z); break;
                    case 3u: tot0_lo.w = fma(tw, s0, tot0_lo.w); tot1_lo.w = fma(tw, s1, tot1_lo.w); break;
                    case 4u: tot0_hi.x = fma(tw, s0, tot0_hi.x); tot1_hi.x = fma(tw, s1, tot1_hi.x); break;
                    case 5u: tot0_hi.y = fma(tw, s0, tot0_hi.y); tot1_hi.y = fma(tw, s1, tot1_hi.y); break;
                    case 6u: tot0_hi.z = fma(tw, s0, tot0_hi.z); tot1_hi.z = fma(tw, s1, tot1_hi.z); break;
                    default: tot0_hi.w = fma(tw, s0, tot0_hi.w); tot1_hi.w = fma(tw, s1, tot1_hi.w); break;
                }
            }
            continue;
        }

        const bool has_lo = (mask & 0x0Fu) != 0u;
        const bool has_hi = (mask & 0xF0u) != 0u;
        const float4 tw_lo = task.tok_weights_lo;
        const float4 tw_hi = task.tok_weights_hi;

        for (uint32_t sb = 0; sb < 2u; ++sb) {
            decode_8_weights_lane_lut(d_type, dr0, sb, lane, wd, tg_lut);
            const half4 w0_0 = half4(half(wd[0]), half(wd[1]), half(wd[2]), half(wd[3]));
            const half4 w0_1 = half4(half(wd[4]), half(wd[5]), half(wd[6]), half(wd[7]));

            decode_8_weights_lane_lut(d_type, dr1, sb, lane, wd, tg_lut);
            const half4 w1_0 = half4(half(wd[0]), half(wd[1]), half(wd[2]), half(wd[3]));
            const half4 w1_1 = half4(half(wd[4]), half(wd[5]), half(wd[6]), half(wd[7]));

            const uint32_t v4_off = sb * 64u + lane * 2u;
            if (has_lo) {
                if (mask & 1u) {
                    const float4 i0 = t_inter4[v4_off]; const float4 i1 = t_inter4[v4_off + 1u];
                    tot0_lo.x = fma(tw_lo.x, dot(float4(w0_0), i0) + dot(float4(w0_1), i1), tot0_lo.x);
                    tot1_lo.x = fma(tw_lo.x, dot(float4(w1_0), i0) + dot(float4(w1_1), i1), tot1_lo.x);
                }
                if (mask & 2u) {
                    const float4 i0 = t_inter4[inter_v4_stride + v4_off]; const float4 i1 = t_inter4[inter_v4_stride + v4_off + 1u];
                    tot0_lo.y = fma(tw_lo.y, dot(float4(w0_0), i0) + dot(float4(w0_1), i1), tot0_lo.y);
                    tot1_lo.y = fma(tw_lo.y, dot(float4(w1_0), i0) + dot(float4(w1_1), i1), tot1_lo.y);
                }
                if (mask & 4u) {
                    const float4 i0 = t_inter4[2u * inter_v4_stride + v4_off]; const float4 i1 = t_inter4[2u * inter_v4_stride + v4_off + 1u];
                    tot0_lo.z = fma(tw_lo.z, dot(float4(w0_0), i0) + dot(float4(w0_1), i1), tot0_lo.z);
                    tot1_lo.z = fma(tw_lo.z, dot(float4(w1_0), i0) + dot(float4(w1_1), i1), tot1_lo.z);
                }
                if (mask & 8u) {
                    const float4 i0 = t_inter4[3u * inter_v4_stride + v4_off]; const float4 i1 = t_inter4[3u * inter_v4_stride + v4_off + 1u];
                    tot0_lo.w = fma(tw_lo.w, dot(float4(w0_0), i0) + dot(float4(w0_1), i1), tot0_lo.w);
                    tot1_lo.w = fma(tw_lo.w, dot(float4(w1_0), i0) + dot(float4(w1_1), i1), tot1_lo.w);
                }
            }
            if (has_hi) {
                if ((mask & 16u) && p.n_batch > 4u) {
                    const float4 i0 = t_inter4[4u * inter_v4_stride + v4_off]; const float4 i1 = t_inter4[4u * inter_v4_stride + v4_off + 1u];
                    tot0_hi.x = fma(tw_hi.x, dot(float4(w0_0), i0) + dot(float4(w0_1), i1), tot0_hi.x);
                    tot1_hi.x = fma(tw_hi.x, dot(float4(w1_0), i0) + dot(float4(w1_1), i1), tot1_hi.x);
                }
                if ((mask & 32u) && p.n_batch > 5u) {
                    const float4 i0 = t_inter4[5u * inter_v4_stride + v4_off]; const float4 i1 = t_inter4[5u * inter_v4_stride + v4_off + 1u];
                    tot0_hi.y = fma(tw_hi.y, dot(float4(w0_0), i0) + dot(float4(w0_1), i1), tot0_hi.y);
                    tot1_hi.y = fma(tw_hi.y, dot(float4(w1_0), i0) + dot(float4(w1_1), i1), tot1_hi.y);
                }
                if ((mask & 64u) && p.n_batch > 6u) {
                    const float4 i0 = t_inter4[6u * inter_v4_stride + v4_off]; const float4 i1 = t_inter4[6u * inter_v4_stride + v4_off + 1u];
                    tot0_hi.z = fma(tw_hi.z, dot(float4(w0_0), i0) + dot(float4(w0_1), i1), tot0_hi.z);
                    tot1_hi.z = fma(tw_hi.z, dot(float4(w1_0), i0) + dot(float4(w1_1), i1), tot1_hi.z);
                }
                if ((mask & 128u) && p.n_batch > 7u) {
                    const float4 i0 = t_inter4[7u * inter_v4_stride + v4_off]; const float4 i1 = t_inter4[7u * inter_v4_stride + v4_off + 1u];
                    tot0_hi.w = fma(tw_hi.w, dot(float4(w0_0), i0) + dot(float4(w0_1), i1), tot0_hi.w);
                    tot1_hi.w = fma(tw_hi.w, dot(float4(w1_0), i0) + dot(float4(w1_1), i1), tot1_hi.w);
                }
            }
        }
    }

    const float4 out0_lo = simd_sum(tot0_lo);
    const float4 out1_lo = simd_sum(tot1_lo);
    const float4 out0_hi = simd_sum(tot0_hi);
    const float4 out1_hi = simd_sum(tot1_hi);
    if (lane == 0u) {
        device float * y_base = (device float *)(act_arena + p.y_byte_offset);
        y_base[row0] += out0_lo.x; y_base[row0 + 1u] += out1_lo.x;
        y_base[p.hidden_size + row0] += out0_lo.y; y_base[p.hidden_size + row0 + 1u] += out1_lo.y;
        y_base[2u * p.hidden_size + row0] += out0_lo.z; y_base[2u * p.hidden_size + row0 + 1u] += out1_lo.z;
        y_base[3u * p.hidden_size + row0] += out0_lo.w; y_base[3u * p.hidden_size + row0 + 1u] += out1_lo.w;
        if (p.n_batch > 4u) { y_base[4u * p.hidden_size + row0] += out0_hi.x; y_base[4u * p.hidden_size + row0 + 1u] += out1_hi.x; }
        if (p.n_batch > 5u) { y_base[5u * p.hidden_size + row0] += out0_hi.y; y_base[5u * p.hidden_size + row0 + 1u] += out1_hi.y; }
        if (p.n_batch > 6u) { y_base[6u * p.hidden_size + row0] += out0_hi.z; y_base[6u * p.hidden_size + row0 + 1u] += out1_hi.z; }
        if (p.n_batch > 7u) { y_base[7u * p.hidden_size + row0] += out0_hi.w; y_base[7u * p.hidden_size + row0 + 1u] += out1_hi.w; }
    }
}


// B4: 32-Lane Coalesced 4-Way Split-K Hardware `simdgroup_matrix<half, 8, 8>` Unique-Expert Down + 8-Token Accumulate:
// - Grid: `((hidden_size + 7) / 8 = 256, 1, 1)`, Threadgroup: `128` threads (`4` SIMD-groups = `8` rows x `8` tokens/TG!)
// - ALL `32` lanes of each SIMD-group decode `2` full superblocks coalesced (`4` barriers/expert instead of `48`!)
kernel void qwen4_moe_unique_down_simd8x8(
    device const uint8_t          * expert_arena [[buffer(0)]],
    device uint8_t                * act_arena    [[buffer(1)]],
    constant UniqueMoeLayerParams & p            [[buffer(2)]],
    uint3  tg_pos [[threadgroup_position_in_grid]],
    uint   tid    [[thread_index_in_threadgroup]],
    uint   sg_id  [[simdgroup_index_in_threadgroup]],
    uint   lane   [[thread_index_in_simdgroup]]
) {
    const uint32_t num_unique = *((device const uint32_t *)(act_arena + p.unique_count_byte_offset));
    const uint32_t row0 = tg_pos.x * 8u;
    if (num_unique == 0u || row0 >= p.hidden_size) return;

    const uint32_t r0 = min(row0 + sg_id * 2u, p.hidden_size - 1u);
    const uint32_t r1 = min(row0 + sg_id * 2u + 1u, p.hidden_size - 1u);

    const uint32_t d_type = HAS_FC_A ? FC_TYPE_A : p.down_type;
    const uint32_t down_stride = ggml_row_bytes_metal(d_type, p.inter_size);
    const uint64_t down_off0 = uint64_t(p.gate_bytes) + uint64_t(p.up_bytes) + uint64_t(r0) * uint64_t(down_stride);
    const uint64_t down_off1 = uint64_t(p.gate_bytes) + uint64_t(p.up_bytes) + uint64_t(r1) * uint64_t(down_stride);
    device const UniqueMoeTask * tasks = (device const UniqueMoeTask *)(act_arena + p.unique_tasks_byte_offset);
    device const float * inter_all     = (device const float *)(act_arena + p.inter_byte_offset);

    threadgroup half tg_x[256][8];   // 4,096 B (`0` bank conflicts!)
    threadgroup half tg_w[8][264];   // 4,224 B (`0` bank conflicts!)

    simdgroup_matrix<float, 8, 8> acc_tot(0.0f);
    const uint32_t n_sb = p.inter_size / 256u; // 2
    const uint32_t k_start = sg_id * 64u;
    half4 w0, w1;

    for (uint32_t ui = 0; ui < num_unique; ++ui) {
        const UniqueMoeTask task = tasks[ui];
        const uint32_t mask = task.active_mask;
        const float tw[8] = {
            task.tok_weights_lo.x, task.tok_weights_lo.y, task.tok_weights_lo.z, task.tok_weights_lo.w,
            task.tok_weights_hi.x, task.tok_weights_hi.y, task.tok_weights_hi.z, task.tok_weights_hi.w
        };
        device const uint8_t * ptr0 = expert_arena + task.slot_byte_offset + down_off0;
        device const uint8_t * ptr1 = expert_arena + task.slot_byte_offset + down_off1;
        device const float   * ui_inter = inter_all + (ui * p.n_batch) * p.inter_size;

        for (uint32_t sb = 0; sb < n_sb; ++sb) {
            const uint32_t col_base = sb * 256u;
            for (uint32_t idx = tid; idx < 2048u; idx += 128u) {
                const uint32_t k_c = idx >> 3;
                const uint32_t t_i = idx & 7u;
                const float iv = (t_i < p.n_batch && ((mask & (1u << t_i)) != 0u))
                    ? (tw[t_i] * ui_inter[t_i * p.inter_size + col_base + k_c])
                    : 0.0f;
                tg_x[k_c][t_i] = half(clamp(iv, -65500.0f, 65500.0f));
            }
            decode_8_weights_half4(d_type, ptr0, sb, lane, w0, w1);
            {
                threadgroup half4 * dst0 = (threadgroup half4 *)&tg_w[sg_id * 2u][lane * 8u];
                dst0[0] = w0;
                dst0[1] = w1;
            }
            decode_8_weights_half4(d_type, ptr1, sb, lane, w0, w1);
            {
                threadgroup half4 * dst1 = (threadgroup half4 *)&tg_w[sg_id * 2u + 1u][lane * 8u];
                dst1[0] = w0;
                dst1[1] = w1;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint32_t kk = k_start; kk < k_start + 64u; kk += 8u) {
                simdgroup_matrix<half, 8, 8> mat_w, mat_x;
                simdgroup_load(mat_w, &tg_w[0][kk], 264);
                simdgroup_load(mat_x, &tg_x[kk][0], 8);
                simdgroup_multiply_accumulate(acc_tot, mat_w, mat_x, acc_tot);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float * part_f = (threadgroup float *)&tg_w[0][0];
    simdgroup_store(acc_tot, part_f + sg_id * 64u, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64u) {
        const uint32_t r = tid >> 3;
        const uint32_t t = tid & 7u;
        if (row0 + r < p.hidden_size && t < p.n_batch) {
            const float sum_v = part_f[0u * 64u + tid] + part_f[1u * 64u + tid] + part_f[2u * 64u + tid] + part_f[3u * 64u + tid];
            ((device float *)(act_arena + p.y_byte_offset))[t * p.hidden_size + (row0 + r)] += sum_v;
        }
    }
}

