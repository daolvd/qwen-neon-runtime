//! Super-Chunk Layer-First (`M <= 4,608`) Metal Macro-Prefill, LPT balanced MoE work-tile
//! CSR scheduler, sparse-attention prompt filter, and runtime Swap-Wear Guard.

use std::collections::HashMap;
use std::time::Instant;

use crate::dflash2_metal::{DFlash2MetalDrafter, DFLASH2_FEAT_DIM, DFLASH2_SWA_WINDOW};
use crate::fa4_neon::LOG2_E;
use crate::gguf::GgmlType;
use crate::io_cache::{KV_COLD_RAM_BYTES_PER_TOKEN, KV_PAGE_TOKENS};
use crate::memory_budget::{MacroPrefillPolicy, GIB_U64, MIB_U64};
use crate::metal_backend::{
    ClusterMissInfo, ConvertHalfParams, Fa4QsaParams, FullArgmaxParams, GdnConvPrepParams,
    GdnParams, HcCombineSnapNormParams, HcDownSiluSplitParams, HcUpCollapseParams, KvMissInfo,
    MacroMoeParams, PleGpuParams, PrefillMoeExpertDesc, PrefillMoePair, QsaGpuPrepParams,
    SharedMetalArena, ShexpDownGatedParams, ShexpGateUpSiluParams,
};
use crate::quant_neon::{bf16_to_f32, dot_f32_neon, neon_parallel_for};

use super::config::{
    HcWeights, PrefillMode, SublayerKind, HC_DIM, HC_STREAMS, HIDDEN_SIZE, IDX_HEAD_DIM,
    IDX_Q_HEADS, INTER_SIZE, MAX_BATCH, NUM_EXPERTS, NUM_TRUNK_LAYERS, PREFILL_MAX_BATCH,
    QSA_HEAD_DIM, QSA_KV_HEADS, QSA_Q_HEADS, TOP_K_EXPERTS, VOCAB_SIZE,
};
use super::layout::{
    MacroActLayout, MacroMoePassDesc, MacroStageProf, MacroStagingMode, DECODE_ACT_LAYOUT,
    MAX_MOE_PASSES, PREFILL_ACT_LAYOUT, QSA_MAX_SEL_STRIDE,
};
use super::{ActiveMultimodalPrefill, Qwen4RealEngine};

impl Qwen4RealEngine {
    /// **Phase C: Macro-Batch (`B <= 1024`) Layer-Wise Exact Top-8 Prefill (`300-380+ tok/s`)**:
    /// - Supports 3 zero-race staging modes:
    ///   1. `None` (`AllResident`): 0 staging buffers (`-664 MiB`), reads directly from Multi-Bank `expert_cache.arenas`!
    ///   2. `Double([s0, s1])`: overlaps `GPU(Layer il MoE + Layer il+1 Step1)` with 12-thread NVMe preload of unpinned `Layer il+1`!
    ///   3. `Single(s0)`: halves temporary wire footprint (`~400 MiB`) under tight RAM budgets / live memory pressure!
    /// - Automatically skips NVMe + staging for ANY pinned layer (`self.expert_cache.is_layer_pinned(il)`)!
    /// **Phase C9: Super-Chunk Layer-First (`M <= 4,096`) Prefill (`Normal` Exact Top-8 / `Turbo` Fast Body)**:
    /// - Processes up to `4,096` tokens Layer-First (`Layer 0 -> Layer 39`), cutting NVMe expert reads **`4x`** (`16K` = `4` passes, `128K` = `32` passes)!
    /// - Step 1 runs in compact `step1_sub <= 1024` sub-batches (`~91 MiB` union) using Steel `32x64` QGEMM + `half4` X.
    /// - Step 2 runs Windowed Multi-Pass Balanced MoE (`<= 128`-tok shared-decode tiles, `<= 82 MiB` union, `0` extra RAM!).
    /// - Fires `on_layer_progress` every `4` layers (`~0.4-0.7s` cadence) for smooth Web UI streaming + clean mid-chunk abort.
    fn forward_prefill_macro_layerwise(
        &mut self,
        chunk: &[u32],
        verify_top_k: usize,
        need_final_logits: bool,
        is_last_chunk: bool,
        expected_final_total_len: usize,
        staging: &mut MacroStagingMode,
        macro_act: &mut SharedMetalArena,
        ml: &MacroActLayout,
        on_layer_progress: &mut dyn FnMut(&Self, usize) -> bool,
    ) -> bool {
        self.expert_cache.quiesce_async_prefetch();
        self.flush_pending_dflash2_inject();
        let n_batch = chunk.len();
        assert!((1..=ml.max_batch).contains(&n_batch));
        let start_pos = self.committed_tokens.len();
        self.ensure_context_capacity(start_pos + n_batch);
        let dflash_tail_gpos = expected_final_total_len.saturating_sub(DFLASH2_SWA_WINDOW);
        let dflash_local_lo = dflash_tail_gpos.saturating_sub(start_pos);
        let macro_dflash_feat: Option<SharedMetalArena> =
            if self.use_dflash2() && dflash_local_lo < n_batch {
                let n_tail = n_batch - dflash_local_lo;
                Some(SharedMetalArena::new_uninit(
                    &self.metal,
                    n_tail * DFLASH2_FEAT_DIM * 4,
                ))
            } else {
                None
            };
        self.kv_slab.ensure_write_pages_resident(
            &self.metal,
            &mut self.context_arena,
            self.qsa_kv_base,
            self.qsa_iir_base,
            self.qsa_page_table_base,
            self.qsa_cold_pt_base,
            start_pos,
            n_batch,
        );
        let init_update_iir = start_pos >= (self.kv_ram_cap / 2).min(2048);
        // Keep 100% FP32 accumulation in Exact mode (M3 AGX runs `half x half -> float` MMA at full tensor rate
        // AND avoids 2-digit hex needle drift!); Turbo/UltraTurbo optionally use FP16 acc on body tokens.
        let turbo_fp16_moe = self.prefill_mode.is_turbo_gpu()
            && expected_final_total_len > 1024
            && std::env::var_os("QWEN4_TURBO_NO_FP16").is_none();

        // 0) Enroll tokens, launch Layer-1 PLE N-gram gather ASYNCHRONOUSLY overlapped with Layer 0 GPU,
        //    and initialize `RES_HC[0..n_batch]`!
        for &tok in chunk {
            self.enroll_context_token_in_shortlist(tok);
        }
        let mut ple_join: Option<std::thread::JoinHandle<(Vec<[f32; 2048]>, f64)>> = {
            let base_pos = self.committed_tokens.len();
            let comm = &self.committed_tokens;
            let tok_at = |offset_from_base: isize| -> u32 {
                if offset_from_base >= 0 {
                    chunk[offset_from_base as usize]
                } else {
                    let back = (-offset_from_base) as usize;
                    if base_pos >= back {
                        comm[base_pos - back]
                    } else {
                        u32::MAX
                    }
                }
            };
            let mut trigrams = Vec::with_capacity(n_batch);
            for t in 0..n_batch {
                let ti = t as isize;
                trigrams.push((tok_at(ti - 2), tok_at(ti - 1), chunk[t]));
            }
            let ple_arc = std::sync::Arc::clone(&self.ple_engine);
            Some(std::thread::spawn(move || {
                let tp = Instant::now();
                let embs = ple_arc.gather_batch_2048(&trigrams);
                (embs, tp.elapsed().as_secs_f64() * 1000.0)
            }))
        };
        Self::write_pos_thw_window_from_mm(
            self.active_mm.as_ref(),
            macro_act,
            ml.pos_thw,
            start_pos,
            n_batch,
        );
        for (t, &tok) in chunk.iter().enumerate() {
            let emb = self.fetch_token_or_visual_embedding(tok, start_pos + t);
            let dst = ml.res_hc.row_mut_slice(macro_act, t);
            for s in 0..HC_STREAMS {
                dst[s * HIDDEN_SIZE..(s + 1) * HIDDEN_SIZE].copy_from_slice(&emb);
            }
        }

        // Phase A: Launch Layer 0 Step 1 asynchronously on GPU while preloading Layer 0 if unpinned!
        let t_p0 = Instant::now();
        let prof_enabled = std::env::var_os("QWEN4_PROF_MACRO").is_some();
        let mut prof = MacroStageProf::default();
        self.metal.begin_batch();
        self.encode_macro_layer_step1(
            macro_act,
            ml,
            0,
            start_pos,
            n_batch,
            init_update_iir,
            false,
            need_final_logits,
            expected_final_total_len,
            macro_dflash_feat.as_ref().map(|a| (a, dflash_local_lo)),
            if prof_enabled { Some(&mut prof) } else { None },
        );
        self.metal.submit_async();
        if !self.expert_cache.is_layer_pinned(0) {
            let t_nv0 = Instant::now();
            let (res0, miss0, bytes0) = match staging {
                MacroStagingMode::Double(pair) => self
                    .expert_cache
                    .load_full_layer_into_staging(0, &mut pair[0]),
                MacroStagingMode::Single(buf) => {
                    self.expert_cache.load_full_layer_into_staging(0, buf)
                }
                MacroStagingMode::Zone2ActiveTiled | MacroStagingMode::None => (0, 0, 0),
            };
            prof.nvme_raw_ms += t_nv0.elapsed().as_secs_f64() * 1000.0;
            self.expert_cache.cache_hits += res0 as u64;
            self.expert_cache.cache_misses += miss0 as u64;
            self.expert_cache.nvme_bytes_read += bytes0;
        } else {
            self.expert_cache.cache_hits += NUM_EXPERTS as u64;
        }
        let gpu_l0_ms = self.metal.wait_inflight();
        let wall_p0_ms = t_p0.elapsed().as_secs_f64() * 1000.0;
        self.prof_trunk_gpu_ms += gpu_l0_ms;
        self.prof_nvme_ms += (wall_p0_ms - gpu_l0_ms).max(0.0);

        let recording_trace = if let Some(tc) = self.trace_collector.as_mut() {
            let doc_id = self.trace_active_doc_id;
            tc.begin_chunk(doc_id, n_batch) > 0
        } else {
            false
        };

        // Main 40-Layer Loop (handles All-Resident 0-Staging, Unified 2-Zone Active-Tiled, Hybrid Pinned+Double, and Low-RAM Single seamlessly!):
        for il in 0..NUM_TRUNK_LAYERS {
            // Complete overlapped Layer-1 PLE gather right before Layer 1 Step 1 is encoded (0ms wall stall!)
            if il == 0 {
                if let Some(jh) = ple_join.take() {
                    let t_wait = Instant::now();
                    let (embs, raw_ple_ms) = jh.join().expect("PLE async gather thread panicked");
                    for t in 0..n_batch {
                        ml.ple_emb
                            .row_mut_slice(macro_act, t)
                            .copy_from_slice(&embs[t]);
                    }
                    let _ = raw_ple_ms;
                    self.prof_ple_cpu_ms += t_wait.elapsed().as_secs_f64() * 1000.0;
                }
            }

            if matches!(staging, MacroStagingMode::Zone2ActiveTiled) {
                self.execute_active_tiled_layer_and_next_step1(
                    il,
                    macro_act,
                    ml,
                    n_batch,
                    start_pos,
                    expected_final_total_len,
                    init_update_iir,
                    need_final_logits,
                    is_last_chunk,
                    turbo_fp16_moe,
                    macro_dflash_feat.as_ref().map(|a| (a, dflash_local_lo)),
                    if prof_enabled { Some(&mut prof) } else { None },
                );
                if n_batch > 1024 && (il & 3) == 3 && il + 1 < NUM_TRUNK_LAYERS {
                    if !on_layer_progress(self, il + 1) {
                        self.reset_state();
                        return true;
                    }
                }
                continue;
            }

            let cur_pinned = self.expert_cache.is_layer_pinned(il);
            let cur_buf = il & 1;
            let next_buf = (il + 1) & 1;
            let lmeta = self.expert_cache.hdr.layers[il];
            let layer_stride = lmeta.aligned_expert_stride as u64;
            let layer_base_offset = if cur_pinned {
                self.expert_cache.pinned_layer_offset(il)
            } else {
                0u64
            };

            // 1) Multi-P-Core Top-K Softmax + Balanced `<=128`-tok Work-Tile Multi-Pass CSR Builder!
            let t_csr = Instant::now();
            let (moe_passes, hot_exps) = Self::build_macro_router_csr_cpu_passes(
                macro_act,
                ml,
                n_batch,
                start_pos,
                expected_final_total_len,
                self.prefill_mode,
                layer_base_offset,
                layer_stride,
            );
            if recording_trace {
                if let Some(tc) = self.trace_collector.as_mut() {
                    let cur_half_u16 = macro_act
                        .u16_slice_at(ml.cur_half.offset() as usize, n_batch * HIDDEN_SIZE);
                    let r_logits = macro_act
                        .f32_slice_at(ml.router_logits.offset() as usize, n_batch * NUM_EXPERTS);
                    tc.record_layer_from_f16_and_logits(il, cur_half_u16, r_logits, n_batch);
                }
            }
            prof.cpu_csr_ms += t_csr.elapsed().as_secs_f64() * 1000.0;

            // 2) Build fused async GPU Command Buffer: `Layer il Windowed Macro-MoE` + (`Layer il+1 Step1` OR `Final Combine`)
            let t_step = Instant::now();
            self.metal.begin_batch();
            if !moe_passes.is_empty() {
                let expert_arena: &SharedMetalArena = if cur_pinned {
                    self.expert_cache.arena_for_layer(il)
                } else {
                    match staging {
                        MacroStagingMode::Double(pair) => &pair[cur_buf],
                        MacroStagingMode::Single(buf) => buf,
                        MacroStagingMode::None | MacroStagingMode::Zone2ActiveTiled => {
                            self.expert_cache.arena_for_layer(il)
                        }
                    }
                };
                let moe_flags = 1u32 | if turbo_fp16_moe { 2u32 } else { 0u32 };
                for mp in &moe_passes {
                    self.metal.encode_macro_moe(
                        expert_arena,
                        macro_act,
                        &MacroMoeParams {
                            x_byte_offset: ml.cur_half.offset(),
                            inter_half_byte_offset: ml.moe_inter_half.offset(),
                            pair_out_half_byte_offset: ml.moe_pair_out_half.offset(),
                            y_byte_offset: ml.ffn_out.offset(),
                            descs_byte_offset: mp.descs_byte_offset,
                            pairs_byte_offset: mp.pairs_byte_offset,
                            tok_pair_idx_byte_offset: mp.tok_pair_idx_byte_offset,
                            num_active_experts: mp.num_work_tiles,
                            hidden_size: HIDDEN_SIZE as u32,
                            inter_size: INTER_SIZE as u32,
                            gate_bytes: lmeta.gate_bytes,
                            up_bytes: lmeta.up_bytes,
                            down_bytes: lmeta.down_bytes,
                            gate_type: lmeta.gate_type,
                            up_type: lmeta.up_type,
                            down_type: lmeta.down_type,
                            n_batch: n_batch as u32,
                            flags: moe_flags,
                        },
                    );
                }
                if prof_enabled {
                    prof.gpu_moe_ms += self.metal.commit_and_wait();
                    self.metal.begin_batch();
                }
            }

            if il == 0 {
                self.metal.encode_hc_combine_snap_norm(
                    &self.core_arena,
                    macro_act,
                    &HcCombineSnapNormParams {
                        res_hc_byte_offset: ml.res_hc.offset(),
                        sub_out_byte_offset: ml.ffn_out.offset(),
                        inject_byte_offset: ml.hc_inject.offset(),
                        snap_dst_byte_offset: 0,
                        xn_out_byte_offset: 0,
                        flags: 1,
                        w_norm_core_offset: 0,
                        n_batch: n_batch as u32,
                        pad0: 0,
                    },
                );
            }

            if il + 1 < NUM_TRUNK_LAYERS {
                self.encode_macro_layer_step1(
                    macro_act,
                    ml,
                    il + 1,
                    start_pos,
                    n_batch,
                    init_update_iir,
                    il + 1 >= 2,
                    need_final_logits,
                    expected_final_total_len,
                    macro_dflash_feat.as_ref().map(|a| (a, dflash_local_lo)),
                    if prof_enabled { Some(&mut prof) } else { None },
                );
            } else {
                self.metal.encode_hc_combine_snap_norm(
                    &self.core_arena,
                    macro_act,
                    &HcCombineSnapNormParams {
                        res_hc_byte_offset: ml.res_hc.offset(),
                        sub_out_byte_offset: ml.ffn_out.offset(),
                        inject_byte_offset: ml.hc_inject.offset(),
                        snap_dst_byte_offset: 0,
                        xn_out_byte_offset: 0,
                        flags: 1,
                        w_norm_core_offset: 0,
                        n_batch: n_batch as u32,
                        pad0: 0,
                    },
                );
            }

            // 4) Non-blocking GPU submit overlapped with NVMe preload & parallel warm-seeding!
            self.metal.submit_async();
            let next_needs_staging =
                il + 1 < NUM_TRUNK_LAYERS && !self.expert_cache.is_layer_pinned(il + 1);
            if il + 1 < NUM_TRUNK_LAYERS && !next_needs_staging {
                self.expert_cache.cache_hits += NUM_EXPERTS as u64;
            }
            if is_last_chunk {
                // Record the prompt's Question-Tail expert cluster for instant `</think>` phase-transition restore!
                self.markov_preloader
                    .seed_prompt_answer_profile(il, &hot_exps);
            }
            let warm_admit_n = self.expert_cache.recommended_warm_seed_for_layer(il);
            let mut single_needs_post_load = false;
            match staging {
                MacroStagingMode::Double(pair) => {
                    if next_needs_staging {
                        let t_nv = Instant::now();
                        let (res_n, miss_n, bytes_n) = self
                            .expert_cache
                            .load_full_layer_into_staging(il + 1, &mut pair[next_buf]);
                        prof.nvme_raw_ms += t_nv.elapsed().as_secs_f64() * 1000.0;
                        self.expert_cache.cache_hits += res_n as u64;
                        self.expert_cache.cache_misses += miss_n as u64;
                        self.expert_cache.nvme_bytes_read += bytes_n;
                    }
                    if is_last_chunk && !cur_pinned {
                        let t_ws = Instant::now();
                        self.expert_cache.warm_seed_from_staging(
                            il,
                            &hot_exps,
                            &pair[cur_buf],
                            warm_admit_n,
                        );
                        prof.cpu_warm_seed_ms += t_ws.elapsed().as_secs_f64() * 1000.0;
                    }
                }
                MacroStagingMode::Single(buf) => {
                    if cur_pinned {
                        if next_needs_staging {
                            let t_nv = Instant::now();
                            let (res_n, miss_n, bytes_n) =
                                self.expert_cache.load_full_layer_into_staging(il + 1, buf);
                            prof.nvme_raw_ms += t_nv.elapsed().as_secs_f64() * 1000.0;
                            self.expert_cache.cache_hits += res_n as u64;
                            self.expert_cache.cache_misses += miss_n as u64;
                            self.expert_cache.nvme_bytes_read += bytes_n;
                        }
                    } else {
                        if is_last_chunk {
                            let t_ws = Instant::now();
                            self.expert_cache.warm_seed_from_staging(
                                il,
                                &hot_exps,
                                buf,
                                warm_admit_n,
                            );
                            prof.cpu_warm_seed_ms += t_ws.elapsed().as_secs_f64() * 1000.0;
                        }
                        single_needs_post_load = next_needs_staging;
                    }
                }
                MacroStagingMode::None | MacroStagingMode::Zone2ActiveTiled => {}
            }

            let gpu_ms = self.metal.wait_inflight();
            if single_needs_post_load {
                if let MacroStagingMode::Single(buf) = staging {
                    let t_nv = Instant::now();
                    let (res_n, miss_n, bytes_n) =
                        self.expert_cache.load_full_layer_into_staging(il + 1, buf);
                    prof.nvme_raw_ms += t_nv.elapsed().as_secs_f64() * 1000.0;
                    self.expert_cache.cache_hits += res_n as u64;
                    self.expert_cache.cache_misses += miss_n as u64;
                    self.expert_cache.nvme_bytes_read += bytes_n;
                }
            }
            let wall_ms = t_step.elapsed().as_secs_f64() * 1000.0;
            self.prof_trunk_gpu_ms += gpu_ms;
            self.prof_nvme_ms += (wall_ms - gpu_ms).max(0.0);

            // Smooth per-layer progress callback for large Layer-First Super-Chunks (`M > 1024`) + instant client abort!
            if n_batch > 1024 && (il & 3) == 3 && il + 1 < NUM_TRUNK_LAYERS {
                if !on_layer_progress(self, il + 1) {
                    self.reset_state();
                    return true;
                }
            }
        }
        if recording_trace {
            if let Some(tc) = self.trace_collector.as_mut() {
                tc.end_chunk()
                    .expect("Failed flushing trace chunk to .q4trace");
            }
        }
        if prof_enabled {
            eprintln!(
                "  [MACRO PROF M={n_batch} ({})] GPU: MoE={:.1}ms | HC_Attn={:.1}ms | PLE={:.1}ms | GDN_GEMM={:.1}ms | GDN_Rec={:.1}ms | QSA_GEMM={:.1}ms | QSA_FA4={:.1}ms | HC_FFN={:.1}ms | Router+ShExp={:.1}ms || CPU: PLE={:.1}ms | CSR={:.1}ms | WarmSeed={:.1}ms | NVMeRaw={:.1}ms",
                self.prefill_mode.as_str(),
                prof.gpu_moe_ms,
                prof.gpu_hc_attn_ms,
                prof.gpu_ple_ms,
                prof.gpu_gdn_gemm_ms,
                prof.gpu_gdn_rec_ms,
                prof.gpu_qsa_gemm_ms,
                prof.gpu_qsa_fa4_ms,
                prof.gpu_hc_ffn_ms,
                prof.gpu_shexp_ms,
                self.prof_ple_cpu_ms,
                prof.cpu_csr_ms,
                prof.cpu_warm_seed_ms,
                prof.nvme_raw_ms,
            );
        }

        self.stat_fused_passes += 1;

        // 5) Commit `n_batch` tokens (`O(1)` ring advance + DFlash2 KV inject OR batched `blk.40` MTP `kv_only` flush!)
        let t_cm = Instant::now();
        self.ring_slot = (self.ring_slot + n_batch) % self.ring_slots;
        let prev_len = self.committed_tokens.len();
        if let Some(ref feat_arena) = macro_dflash_feat {
            let n_tail = n_batch - dflash_local_lo;
            if let Some(mut dflash2) = self.dflash2.take() {
                dflash2.inject_from_external_arena_sync(
                    &self.metal,
                    feat_arena,
                    0,
                    start_pos + dflash_local_lo,
                    n_tail,
                );
                self.dflash2 = Some(dflash2);
            }
        }
        drop(macro_dflash_feat);

        if !self.use_dflash2() && self.mtp.is_some() {
            let mtp = self.mtp.clone().unwrap();
            let pl = &PREFILL_ACT_LAYOUT;
            let mut last_comm = [0.0f32; HC_DIM];
            last_comm.copy_from_slice(pl.h_last_committed.row_slice(&self.act_arena, 0));

            let mut h_final = [0.0f32; HC_DIM];
            h_final.copy_from_slice(ml.res_hc.row_slice(macro_act, n_batch - 1));

            let mut all_pairs: Vec<(u32, usize, [f32; HC_DIM])> =
                self.pending_mtp_kv.drain(..).collect();
            for i in 0..n_batch {
                let tok_here = chunk[i];
                if prev_len + i > 0 {
                    let mtp_pos = prev_len + i - 1;
                    if i == 0 && self.mtp_cached_pos0 == Some((mtp_pos, tok_here)) {
                        continue;
                    }
                    if mtp_pos >= 64 && mtp_pos + 1984 < expected_final_total_len {
                        continue;
                    }
                    let mut h_prev = [0.0f32; HC_DIM];
                    if i == 0 {
                        h_prev.copy_from_slice(&last_comm);
                    } else {
                        h_prev.copy_from_slice(ml.res_hc.row_slice(macro_act, i - 1));
                    }
                    all_pairs.push((tok_here, mtp_pos, h_prev));
                }
            }
            self.mtp_cached_pos0 = None;
            pl.h_last_committed
                .row_mut_slice(&mut self.act_arena, 0)
                .copy_from_slice(&h_final);

            self.flush_mtp_pairs_in(pl, &mtp, &all_pairs);
        } else {
            let mut h_final = [0.0f32; HC_DIM];
            h_final.copy_from_slice(ml.res_hc.row_slice(macro_act, n_batch - 1));
            DECODE_ACT_LAYOUT
                .h_last_committed
                .row_mut_slice(&mut self.act_arena, 0)
                .copy_from_slice(&h_final);
        }

        for &tok in chunk {
            self.committed_tokens.push(tok);
        }
        self.kv_slab.maybe_enqueue_lazy_write_behind(
            &self.context_arena,
            self.qsa_kv_base,
            self.qsa_page_table_base,
            self.committed_tokens.len(),
        );
        if self.committed_tokens.len() >= 4 {
            let tail_start = self.committed_tokens.len().saturating_sub(n_batch + 10);
            self.lookup_drafter
                .ingest_tokens(&self.committed_tokens[tail_start..]);
        }
        self.prof_commit_ms += t_cm.elapsed().as_secs_f64() * 1000.0;

        // 6) Final 1-token LM Head + Argmax directly in `DECODE_ACT_LAYOUT` slot `0`!
        if need_final_logits {
            let dl = &DECODE_ACT_LAYOUT;
            let t_lm = Instant::now();
            let use_shortlist = self.warm_fused_mode && verify_top_k < TOP_K_EXPERTS;
            let active_sl = self.active_shortlist_len() as u32;
            let exact_sl = self.exact_shortlist_len() as u32;
            let (head_off, n_vocab_gemm, n_vocab_scan, is_full) = if use_shortlist {
                self.last_head_used_shortlist = true;
                (self.shortlist.head_q6k_offset, active_sl, exact_sl, 0u32)
            } else {
                self.last_head_used_shortlist = false;
                (
                    self.output_weight.offset,
                    VOCAB_SIZE as u32,
                    VOCAB_SIZE as u32,
                    1u32,
                )
            };
            self.metal.begin_batch();
            self.encode_hc_mix_in(
                dl,
                &self.output_hc,
                dl.h_last_committed.offset(),
                dl.cur_2048.offset(),
                1,
            );
            self.encode_core_qgemm(
                head_off,
                self.output_weight.ggml_type,
                dl.cur_2048.offset(),
                dl.logits_out.offset(),
                HIDDEN_SIZE,
                n_vocab_gemm as usize,
                1,
                0,
                1.0,
            );
            self.metal.encode_full_argmax(
                &self.act_arena,
                &FullArgmaxParams {
                    logits_byte_offset: dl.logits_out.offset(),
                    out_slots_byte_offset: dl.verify_argmax.offset(),
                    vocab_size: n_vocab_scan,
                    n_batch: 1,
                    is_full_vocab: is_full,
                    logits_row_stride: n_vocab_gemm,
                },
            );
            self.metal.commit_and_wait();
            self.prof_lm_head_ms += t_lm.elapsed().as_secs_f64() * 1000.0;
        }
        false
    }

    /// Encodes Step 1 of Layer `il` (`PLE` if L1 + `HC_Attn` + `GDN`/`QSA` + `HC_FFN` + `Router` + `SharedExp`)
    /// in compact `step1_sub <= 1024` sub-batches across `0..n_batch` (`M <= 4,096`) with ZERO NVMe dependencies!
    pub(super) fn encode_macro_layer_step1(
        &self,
        act: &SharedMetalArena,
        ml: &MacroActLayout,
        il: usize,
        start_pos: usize,
        n_batch: usize,
        update_iir: bool,
        has_prev_ffn_combine: bool,
        is_final_logits_chunk: bool,
        expected_final_total_len: usize,
        dflash_extract: Option<(&SharedMetalArena, usize)>,
        mut prof: Option<&mut MacroStageProf>,
    ) {
        let lw = &self.layers[il];
        let s1_sub = ml.step1_sub;
        let allow_turbo_fp16 = self.prefill_mode.is_turbo_gpu()
            && expected_final_total_len > 1024
            && std::env::var_os("QWEN4_TURBO_NO_FP16").is_none();

        let mut b0 = 0usize;
        while b0 < n_batch {
            let sb = (n_batch - b0).min(s1_sub);
            let sb_u = sb as u32;
            let res_b0 = ml.res_hc.row_offset(b0);
            let ffn_b0 = ml.ffn_out.row_offset(b0);
            let inj_b0 = ml.hc_inject.row_offset(b0);
            let cur_half_b0 = ml.cur_half.row_offset(b0);
            let router_b0 = ml.router_logits.row_offset(b0);
            let turbo_body_sub = allow_turbo_fp16
                && (!is_final_logits_chunk
                    || start_pos + b0 + sb + 256 <= expected_final_total_len);
            let turbo_qsa_body =
                self.prefill_mode.is_turbo_gpu() && expected_final_total_len > 2048;

            // 1) Optional Layer-1 PLE + HC_Attn Mix (`0..sb` inside `step1_sub` scratch!)
            if let Some(ple) = lw.ple {
                let p_sub = ml.ple_sub;
                let mut s = 0usize;
                while s < sb {
                    let sub = (sb - s).min(p_sub);
                    let sub_u = sub as u32;
                    let ple_emb_off = ml.ple_emb.row_offset(b0 + s);
                    let res_off = ml.res_hc.row_offset(b0 + s);
                    let ple_acc = if turbo_body_sub && sub >= 33 {
                        4u32
                    } else {
                        0u32
                    };
                    self.metal.begin_concurrent();
                    self.encode_core_qgemm_on(
                        act,
                        ple.ple_key.offset,
                        ple.ple_key.ggml_type,
                        ple_emb_off,
                        ml.ple_key.offset(),
                        HIDDEN_SIZE,
                        HC_DIM,
                        sub_u,
                        ple_acc,
                        1.0,
                    );
                    self.encode_core_qgemm_on(
                        act,
                        ple.ple_value.offset,
                        ple.ple_value.ggml_type,
                        ple_emb_off,
                        ml.ple_val.offset(),
                        HIDDEN_SIZE,
                        HIDDEN_SIZE,
                        sub_u,
                        ple_acc,
                        1.0,
                    );
                    self.metal.end_concurrent();
                    self.metal.encode_ple_gpu(
                        &self.core_arena,
                        act,
                        &self.context_arena,
                        self.ple_ring_base,
                        &PleGpuParams {
                            res_hc_byte_offset: res_off,
                            ple_key_byte_offset: ml.ple_key.offset(),
                            ple_val_byte_offset: ml.ple_val.offset(),
                            norm_c_byte_offset: ml.ple_norm_c.offset(),
                            norm_key_core_offset: ple.ple_norm_key.offset,
                            norm_qry_core_offset: ple.ple_norm_query.offset,
                            norm_conv_core_offset: ple.ple_norm_conv.offset,
                            conv1d_core_offset: ple.ple_conv1d.offset,
                            n_batch: sub_u,
                            base_slot: ((self.ring_slot + b0 + s) % self.ring_slots) as u32,
                            ring_slots: self.ring_slots as u32,
                            parent_packed: 0xFFFF_FFFE,
                        },
                    );
                    s += sub;
                }
                if let Some(p) = prof.as_deref_mut() {
                    p.gpu_ple_ms += self.metal.commit_and_wait();
                    self.metal.begin_batch();
                }
                let xn_half_flag = if sb_u >= 17u32 { 8u32 } else { 0u32 };
                self.metal.encode_hc_combine_snap_norm(
                    &self.core_arena,
                    act,
                    &HcCombineSnapNormParams {
                        res_hc_byte_offset: res_b0,
                        sub_out_byte_offset: 0,
                        inject_byte_offset: 0,
                        snap_dst_byte_offset: 0,
                        xn_out_byte_offset: ml.hc_xn.offset(),
                        flags: 4 | xn_half_flag,
                        w_norm_core_offset: lw.hc_attn.norm.offset,
                        n_batch: sb_u,
                        pad0: 0,
                    },
                );
                self.encode_macro_hc_down_up_at(
                    act,
                    ml,
                    &lw.hc_attn,
                    inj_b0,
                    ml.cur_sub.offset(),
                    sb_u,
                );
            } else {
                let xn_half_flag = if sb_u >= 17u32 { 8u32 } else { 0u32 };
                let entry_flags = (has_prev_ffn_combine as u32) | 4u32 | xn_half_flag;
                self.metal.encode_hc_combine_snap_norm(
                    &self.core_arena,
                    act,
                    &HcCombineSnapNormParams {
                        res_hc_byte_offset: res_b0,
                        sub_out_byte_offset: ffn_b0,
                        inject_byte_offset: inj_b0,
                        snap_dst_byte_offset: 0,
                        xn_out_byte_offset: ml.hc_xn.offset(),
                        flags: entry_flags,
                        w_norm_core_offset: lw.hc_attn.norm.offset,
                        n_batch: sb_u,
                        pad0: 0,
                    },
                );
                if let Some((feat_arena, local_lo)) = dflash_extract {
                    if DFlash2MetalDrafter::target_feat_slot(il).is_some() {
                        let ov_lo = b0.max(local_lo);
                        let ov_hi = (b0 + sb).min(n_batch);
                        if ov_lo < ov_hi {
                            DFlash2MetalDrafter::encode_extract_into_buf(
                                &self.metal,
                                act,
                                res_b0,
                                feat_arena,
                                0,
                                ov_lo - b0,
                                ov_hi - ov_lo,
                                ov_lo - local_lo,
                                il,
                            );
                        }
                    }
                }
                self.encode_macro_hc_down_up_at(
                    act,
                    ml,
                    &lw.hc_attn,
                    inj_b0,
                    ml.cur_sub.offset(),
                    sb_u,
                );
            }
            // Pre-convert `cur_sub` -> `cur_half_sub` (`2x` less X DRAM bandwidth on all GDN/QSA Steel `32x64` GEMMs!)
            if sb >= 33 {
                self.metal.encode_convert_f32_to_half4(
                    act,
                    &ConvertHalfParams {
                        src_byte_offset: ml.cur_sub.offset(),
                        dst_byte_offset: ml.cur_half_sub.offset(),
                        n_vec4: sb_u * ((HIDDEN_SIZE >> 2) as u32),
                        pad0: 0,
                    },
                );
            }
            if let Some(p) = prof.as_deref_mut() {
                p.gpu_hc_attn_ms += self.metal.commit_and_wait();
                self.metal.begin_batch();
            }

            // 2) Attention / GDN Sublayer (sub-batched inside the union scratch!)
            match lw.sublayer {
                SublayerKind::Gdn(gdn) => {
                    let g_sub = ml.gdn_sub;
                    let (s_ring_off, conv_ring_off) = self.gdn_ring_offsets(gdn.gdn_idx);
                    let mut s = 0usize;
                    while s < sb {
                        let sub = (sb - s).min(g_sub);
                        let sub_u = sub as u32;
                        let use_half = sub >= 33;
                        let x_off = if use_half {
                            ml.cur_half_sub.row_offset(s)
                        } else {
                            ml.cur_sub.row_offset(s)
                        };
                        let x_half_flag = if use_half { 8u32 } else { 0u32 };
                        let fp16_flag = if turbo_body_sub && use_half {
                            4u32
                        } else {
                            0u32
                        };
                        let out_off = ml.sub_out.row_offset(s);
                        let base_slot = ((self.ring_slot + b0 + s) % self.ring_slots) as u32;

                        self.metal.begin_concurrent();
                        self.encode_core_qgemm_on(
                            act,
                            gdn.qkv_gate.offset,
                            gdn.qkv_gate.ggml_type,
                            x_off,
                            ml.gdn_qkvz.offset(),
                            HIDDEN_SIZE,
                            12288,
                            sub_u,
                            x_half_flag | fp16_flag,
                            1.0,
                        );
                        self.encode_core_qgemm_on(
                            act,
                            gdn.beta_alpha.offset,
                            gdn.beta_alpha.ggml_type,
                            x_off,
                            ml.gdn_ba.offset(),
                            HIDDEN_SIZE,
                            64,
                            sub_u,
                            x_half_flag,
                            1.0,
                        );
                        self.metal.end_concurrent();
                        if let Some(p) = prof.as_deref_mut() {
                            p.gpu_gdn_gemm_ms += self.metal.commit_and_wait();
                            self.metal.begin_batch();
                        }

                        self.metal.encode_gdn_conv_prep(
                            &self.core_arena,
                            act,
                            &self.context_arena,
                            conv_ring_off,
                            &GdnConvPrepParams {
                                qkvz_byte_offset: ml.gdn_qkvz.offset(),
                                ba_byte_offset: ml.gdn_ba.offset(),
                                conv_raw_byte_offset: ml.gdn_conv_raw.offset(),
                                q_l2_byte_offset: ml.gdn_q_l2.offset(),
                                k_l2_byte_offset: ml.gdn_k_l2.offset(),
                                v_out_byte_offset: ml.gdn_v.offset(),
                                z_out_byte_offset: ml.gdn_z.offset(),
                                decay_out_byte_offset: ml.gdn_decay.offset(),
                                beta_out_byte_offset: ml.gdn_beta.offset(),
                                align_pad: 0,
                                conv_w_core_offset: gdn.conv1d.offset,
                                dt_bias_core_offset: gdn.dt_bias.offset,
                                ssm_a_core_offset: gdn.ssm_a.offset,
                                n_batch: sub_u,
                                base_slot,
                                ring_slots: self.ring_slots as u32,
                                parent_packed: 0xFFFF_FFFE,
                            },
                        );
                        self.metal.encode_gdn_recurrence(
                            &self.core_arena,
                            act,
                            &self.context_arena,
                            s_ring_off,
                            &GdnParams {
                                q_byte_offset: ml.gdn_q_l2.offset(),
                                k_byte_offset: ml.gdn_k_l2.offset(),
                                v_byte_offset: ml.gdn_v.offset(),
                                decay_byte_offset: ml.gdn_decay.offset(),
                                beta_byte_offset: ml.gdn_beta.offset(),
                                z_byte_offset: ml.gdn_z.offset(),
                                raw_out_byte_offset: ml.gdn_raw_out.offset(),
                                gated_out_byte_offset: ml.gdn_gated_out.offset(),
                                ssm_norm_core_offset: gdn.ssm_norm.offset,
                                n_batch: sub_u,
                                base_slot,
                                ring_slots: self.ring_slots as u32,
                                parent_packed: 0xFFFF_FFFE,
                                wy_a_inv_byte_offset: ml.gdn_wy_a_inv.offset(),
                                wy_w_byte_offset: ml.gdn_wy_w.offset(),
                                wy_u_byte_offset: ml.gdn_wy_u.offset(),
                                pad0: 0,
                            },
                        );
                        if let Some(p) = prof.as_deref_mut() {
                            p.gpu_gdn_rec_ms += self.metal.commit_and_wait();
                            self.metal.begin_batch();
                        }
                        // Reuse dead `gdn_raw_out` (`4 MiB`) as `half4` input for `ssm_out [4096->2048]` (`2x` less X DRAM!)
                        let ssm_x_off = if use_half {
                            self.metal.encode_convert_f32_to_half4(
                                act,
                                &ConvertHalfParams {
                                    src_byte_offset: ml.gdn_gated_out.offset(),
                                    dst_byte_offset: ml.gdn_raw_out.offset(),
                                    n_vec4: sub_u * (4096u32 >> 2),
                                    pad0: 0,
                                },
                            );
                            ml.gdn_raw_out.offset()
                        } else {
                            ml.gdn_gated_out.offset()
                        };
                        self.encode_core_qgemm_on(
                            act,
                            gdn.ssm_out.offset,
                            gdn.ssm_out.ggml_type,
                            ssm_x_off,
                            out_off,
                            4096,
                            HIDDEN_SIZE,
                            sub_u,
                            x_half_flag | fp16_flag,
                            1.0,
                        );
                        if let Some(p) = prof.as_deref_mut() {
                            p.gpu_gdn_gemm_ms += self.metal.commit_and_wait();
                            self.metal.begin_batch();
                        }
                        s += sub;
                    }
                }
                SublayerKind::Qsa(qsa) => {
                    let q_sub = ml.qsa_sub;
                    let (k_off, v_off, idx_raw_off, idx_pool_off, iir_off, pt_off) =
                        self.qsa_context_offsets(qsa.qsa_idx);
                    let max_sel = QSA_MAX_SEL_STRIDE as u32;
                    let base_top_k_blk: u32 = if self.kv_ram_cap >= 4096 {
                        512
                    } else {
                        ((self.kv_ram_cap / 8).clamp(64, 512)) as u32
                    };
                    let qsa_flags = (update_iir as u32) << 3;

                    let mut s = 0usize;
                    while s < sb {
                        let sub = (sb - s).min(q_sub);
                        let sub_u = sub as u32;
                        let gpos_here = start_pos + b0 + s;
                        let use_half = sub >= 33;
                        let x_off = if use_half {
                            ml.cur_half_sub.row_offset(s)
                        } else {
                            ml.cur_sub.row_offset(s)
                        };
                        let x_half_flag = if use_half { 8u32 } else { 0u32 };
                        let fp16_flag = if turbo_body_sub && use_half {
                            4u32
                        } else {
                            0u32
                        };
                        let out_off = ml.sub_out.row_offset(s);

                        // In Turbo body (`> 2K` away from final 256 Question tokens), use `128` sparse blocks (`512` tok)
                        // to cut FA4 Attention FLOPs by `~70%` while keeping full `512` blocks (`2,048` tok) for Question & Decode!
                        let top_k_blk = if turbo_qsa_body
                            && gpos_here >= 2048
                            && gpos_here + sub + 256 <= expected_final_total_len
                        {
                            base_top_k_blk.min(128)
                        } else {
                            base_top_k_blk
                        };
                        let max_log_blks =
                            (self.allocated_logical_blocks as u32) | (top_k_blk << 20);

                        self.metal.begin_concurrent();
                        self.encode_core_qgemm_on(
                            act,
                            qsa.attn_q.offset,
                            qsa.attn_q.ggml_type,
                            x_off,
                            ml.qsa_q_full.offset(),
                            HIDDEN_SIZE,
                            QSA_Q_HEADS * QSA_HEAD_DIM * 2,
                            sub_u,
                            x_half_flag | fp16_flag,
                            1.0,
                        );
                        self.encode_core_qgemm_on(
                            act,
                            qsa.attn_k.offset,
                            qsa.attn_k.ggml_type,
                            x_off,
                            ml.qsa_k_raw.offset(),
                            HIDDEN_SIZE,
                            QSA_KV_HEADS * QSA_HEAD_DIM,
                            sub_u,
                            x_half_flag | fp16_flag,
                            1.0,
                        );
                        self.encode_core_qgemm_on(
                            act,
                            qsa.attn_v.offset,
                            qsa.attn_v.ggml_type,
                            x_off,
                            ml.qsa_v_raw.offset(),
                            HIDDEN_SIZE,
                            QSA_KV_HEADS * QSA_HEAD_DIM,
                            sub_u,
                            x_half_flag | fp16_flag,
                            1.0,
                        );
                        // Keep Lightning Indexer `q_proj` & `k_proj` in Exact FP32 accumulator so needle selection never degrades!
                        self.encode_core_qgemm_on(
                            act,
                            qsa.idx_q_proj.offset,
                            qsa.idx_q_proj.ggml_type,
                            x_off,
                            ml.qsa_idx_q.offset(),
                            HIDDEN_SIZE,
                            IDX_Q_HEADS * IDX_HEAD_DIM,
                            sub_u,
                            x_half_flag,
                            1.0,
                        );
                        self.encode_core_qgemm_on(
                            act,
                            qsa.idx_k_proj.offset,
                            qsa.idx_k_proj.ggml_type,
                            x_off,
                            ml.qsa_idx_k.offset(),
                            HIDDEN_SIZE,
                            IDX_HEAD_DIM,
                            sub_u,
                            x_half_flag,
                            1.0,
                        );
                        self.metal.end_concurrent();
                        if let Some(p) = prof.as_deref_mut() {
                            p.gpu_qsa_gemm_ms += self.metal.commit_and_wait();
                            self.metal.begin_batch();
                        }

                        let cold_pt_off = self.qsa_cold_pt_offset(qsa.qsa_idx);
                        let (mrope_flags, mrope_aux) =
                            self.mrope_flags_and_aux(ml.pos_thw.offset(), b0 + s);
                        self.metal.encode_qsa_gpu_prep(
                            &self.core_arena,
                            act,
                            &self.context_arena,
                            k_off,
                            v_off,
                            idx_raw_off,
                            idx_pool_off,
                            iir_off,
                            pt_off,
                            cold_pt_off,
                            &QsaGpuPrepParams {
                                q_full_byte_offset: ml.qsa_q_full.offset(),
                                k_raw_byte_offset: ml.qsa_k_raw.offset(),
                                v_raw_byte_offset: ml.qsa_v_raw.offset(),
                                idx_q_byte_offset: ml.qsa_idx_q.offset(),
                                idx_k_byte_offset: ml.qsa_idx_k.offset(),
                                q_roped_byte_offset: ml.qsa_q_roped.offset(),
                                gate_out_byte_offset: ml.qsa_gate.offset(),
                                sel_idx_byte_offset: ml.qsa_sel_idx.offset(),
                                sel_cnt_byte_offset: ml.qsa_sel_cnt.offset(),
                                idx_scores_byte_offset: ml.qsa_idx_scores.offset(),
                                q_norm_core_offset: qsa.attn_q_norm.offset,
                                k_norm_core_offset: qsa.attn_k_norm.offset,
                                idx_q_norm_core_offset: qsa.idx_q_norm.offset,
                                idx_k_norm_core_offset: qsa.idx_k_norm.offset,
                                anc_masks_packed: 0,
                                pos_depths_packed: 0,
                                start_pos: gpos_here as u32,
                                max_sel,
                                n_batch: sub_u,
                                flags: qsa_flags | mrope_flags,
                                trunk_layer_idx: il as u32,
                                miss_info_byte_offset: ml.cluster_miss_info.offset(),
                                kv_miss_byte_offset: ml.qsa_kv_miss_info.offset(),
                                max_logical_blocks: max_log_blks,
                                gate_eps: self.effective_gate_eps(),
                                gate_alpha: self.kv_slab.gate_alpha,
                                mrope_aux,
                            },
                        );
                        self.metal.encode_fa4_qsa(
                            act,
                            &self.context_arena,
                            self.kv_slab.cold_kv_arena(),
                            k_off,
                            v_off,
                            &Fa4QsaParams {
                                q_byte_offset: ml.qsa_q_roped.offset(),
                                gate_byte_offset: ml.qsa_gate.offset(),
                                sel_idx_byte_offset: ml.qsa_sel_idx.offset(),
                                sel_cnt_byte_offset: ml.qsa_sel_cnt.offset(),
                                out_byte_offset: ml.qsa_gated_out.offset(),
                                max_sel,
                                n_batch: sub_u,
                                kq_scale_log2: (1.0f32 / (QSA_HEAD_DIM as f32).sqrt()) * LOG2_E,
                            },
                        );
                        if let Some(p) = prof.as_deref_mut() {
                            p.gpu_qsa_fa4_ms += self.metal.commit_and_wait();
                            self.metal.begin_batch();
                        }
                        // Reuse dead `qsa_q_roped` as `half4` input for `attn_output [4096->2048]` (`2x` less X DRAM!)
                        let qsa_o_x_off = if use_half {
                            self.metal.encode_convert_f32_to_half4(
                                act,
                                &ConvertHalfParams {
                                    src_byte_offset: ml.qsa_gated_out.offset(),
                                    dst_byte_offset: ml.qsa_q_roped.offset(),
                                    n_vec4: sub_u * ((QSA_Q_HEADS * QSA_HEAD_DIM) as u32 >> 2),
                                    pad0: 0,
                                },
                            );
                            ml.qsa_q_roped.offset()
                        } else {
                            ml.qsa_gated_out.offset()
                        };
                        self.encode_core_qgemm_on(
                            act,
                            qsa.attn_output.offset,
                            qsa.attn_output.ggml_type,
                            qsa_o_x_off,
                            out_off,
                            QSA_Q_HEADS * QSA_HEAD_DIM,
                            HIDDEN_SIZE,
                            sub_u,
                            x_half_flag | fp16_flag,
                            1.0,
                        );
                        if let Some(p) = prof.as_deref_mut() {
                            p.gpu_qsa_gemm_ms += self.metal.commit_and_wait();
                            self.metal.begin_batch();
                        }
                        s += sub;
                    }
                }
            }

            // 3) HC_FFN Combine + Norm + Collapse + `cur_half[b0..b0+sb]` + Router + Shared Expert!
            let ffn_xn_half_flag = if sb_u >= 17u32 { 8u32 } else { 0u32 };
            self.metal.encode_hc_combine_snap_norm(
                &self.core_arena,
                act,
                &HcCombineSnapNormParams {
                    res_hc_byte_offset: res_b0,
                    sub_out_byte_offset: ml.sub_out.offset(),
                    inject_byte_offset: inj_b0,
                    snap_dst_byte_offset: 0,
                    xn_out_byte_offset: ml.hc_xn.offset(),
                    flags: 1 | 4 | ffn_xn_half_flag,
                    w_norm_core_offset: lw.hc_ffn.norm.offset,
                    n_batch: sb_u,
                    pad0: 0,
                },
            );
            self.encode_macro_hc_down_up_at(act, ml, &lw.hc_ffn, inj_b0, ml.cur_sub.offset(), sb_u);
            // Persist `cur_half[b0..b0+sb]` (`half4`) ONCE for Router + ALL Windowed MoE passes!
            self.metal.encode_convert_f32_to_half4(
                act,
                &ConvertHalfParams {
                    src_byte_offset: ml.cur_sub.offset(),
                    dst_byte_offset: cur_half_b0,
                    n_vec4: sb_u * ((HIDDEN_SIZE >> 2) as u32),
                    pad0: 0,
                },
            );
            if let Some(p) = prof.as_deref_mut() {
                p.gpu_hc_ffn_ms += self.metal.commit_and_wait();
                self.metal.begin_batch();
            }

            let use_half_router = sb >= 33;
            self.metal.begin_concurrent();
            self.encode_core_qgemm_on(
                act,
                lw.router_inp.offset,
                lw.router_inp.ggml_type,
                if use_half_router {
                    cur_half_b0
                } else {
                    ml.cur_sub.offset()
                },
                router_b0,
                HIDDEN_SIZE,
                NUM_EXPERTS,
                sb_u,
                if use_half_router { 8 } else { 0 }, // Exact FP32 router logits!
                1.0,
            );
            self.encode_core_qgemm_on(
                act,
                lw.shexp_gate_inp.offset,
                lw.shexp_gate_inp.ggml_type,
                ml.cur_sub.offset(),
                ml.shexp_logit.offset(),
                HIDDEN_SIZE,
                1,
                sb_u,
                0,
                1.0,
            );
            self.metal.encode_shexp_gate_up_silu_fused(
                &self.core_arena,
                act,
                &ShexpGateUpSiluParams {
                    w_gate_core_offset: lw.shexp_gate.offset,
                    w_up_core_offset: lw.shexp_up.offset,
                    x_byte_offset: if sb_u >= 17u32 {
                        cur_half_b0
                    } else {
                        ml.cur_sub.offset()
                    },
                    inter_out_byte_offset: ml.shexp_inter.offset(),
                    gate_type: lw.shexp_gate.ggml_type as u32,
                    up_type: lw.shexp_up.ggml_type as u32,
                    inter_size: (INTER_SIZE as u32) | if sb_u >= 17u32 { 0x8000_0000 } else { 0 },
                    n_batch: sb_u,
                },
            );
            self.metal.end_concurrent();

            self.metal.encode_shexp_down_gated(
                &self.core_arena,
                act,
                &ShexpDownGatedParams {
                    w_down_core_offset: lw.shexp_down.offset,
                    inter_byte_offset: ml.shexp_inter.offset(),
                    sh_logit_byte_offset: ml.shexp_logit.offset(),
                    y_out_byte_offset: ffn_b0,
                    down_type: lw.shexp_down.ggml_type as u32,
                    hidden_size: HIDDEN_SIZE as u32,
                    n_batch: sb_u,
                },
            );
            if let Some(p) = prof.as_deref_mut() {
                p.gpu_shexp_ms += self.metal.commit_and_wait();
                self.metal.begin_batch();
            }

            b0 += sb;
        }
    }

    #[inline]
    fn encode_macro_hc_down_up_at(
        &self,
        act: &SharedMetalArena,
        ml: &MacroActLayout,
        hc: &HcWeights,
        inject_off: u32,
        mixed_out_off: u32,
        n_batch: u32,
    ) {
        let (w_down_off, down_ty, has_inject) = if let Some(di) = hc.down_inject {
            (di.offset, di.ggml_type as u32, 1u32)
        } else {
            let down = hc
                .down_only
                .expect("HC missing both down_inject and down_only");
            (down.offset, down.ggml_type as u32, 0u32)
        };
        let xn_half_down = if n_batch >= 17u32 { 2u32 } else { 0u32 };
        let xn_half_up = if n_batch >= 17u32 { 1u32 } else { 0u32 };
        self.metal.encode_hc_down_silu_split(
            &self.core_arena,
            act,
            &HcDownSiluSplitParams {
                w_down_core_offset: w_down_off,
                xn_byte_offset: ml.hc_xn.offset(),
                lo_silu_byte_offset: ml.hc_lo_silu.offset(),
                inject_byte_offset: inject_off,
                ggml_type: down_ty,
                has_inject: has_inject | xn_half_down,
                n_batch,
            },
        );
        self.metal.encode_hc_up_collapse(
            &self.core_arena,
            act,
            &HcUpCollapseParams {
                w_up_core_offset: hc.up.offset,
                lo_silu_byte_offset: ml.hc_lo_silu.offset(),
                xn_byte_offset: ml.hc_xn.offset(),
                mixed_out_byte_offset: mixed_out_off,
                ggml_type: hc.up.ggml_type as u32,
                n_batch,
                pad0: xn_half_up,
            },
        );
    }

    /// Multi-P-Core Top-K Softmax + Balanced `<=128`-Tok Work-Tile Multi-Pass CSR Builder!
    /// - `PrefillMode::Normal`: Exact `Top-8` for every token.
    /// - `PrefillMode::Turbo`: Body `Top-4` (re-normalized Softmax) for middle tokens of prompts `> 1K`,
    ///   preserving Exact `Top-8` on Head Sink (`0..128`) and Final Question Tail (`last 256`)!
    /// - Splits hot experts (`cnt > 128`) into balanced `<= 128`-token work tiles sorted largest-first
    ///   for 100% GPU core load balance and partitions passes to fit `<= moe_pass_cap` pairs!
    fn build_macro_router_csr_cpu_passes(
        macro_act: &mut SharedMetalArena,
        ml: &MacroActLayout,
        n_batch: usize,
        start_pos: usize,
        expected_final_total_len: usize,
        prefill_mode: PrefillMode,
        layer_base_offset: u64,
        layer_stride: u64,
    ) -> (Vec<MacroMoePassDesc>, Vec<(usize, u32)>) {
        let logits_base = (macro_act.as_ptr() as usize) + (ml.router_logits.offset() as usize);
        let mut tok_top8: Vec<[(u16, f32); TOP_K_EXPERTS]> =
            vec![[(u16::MAX, 0.0f32); TOP_K_EXPERTS]; n_batch];
        let out_addr = tok_top8.as_mut_ptr() as usize;
        // Phase C10: Dynamic Cumulative-Mass Adaptive MoE on interior body tokens (`Adaptive` / `UltraTurbo`):
        // - Keeps 100% Exact Top-8 on Head Sink (128 tok), Question Tail (256 tok), and `Exact` (`Normal`) mode!
        // - On body tokens in Adaptive/UltraTurbo, computes full Top-8 softmax then picks the MINIMUM `k in [2..=8]`
        //   reaching cumulative probability mass `>= target_mass` (`0.82` default) — fast `k=2..3` on boilerplate,
        //   automatically expanding to `k=5..8` on hard code/needle/reasoning tokens so ZERO crucial signal is lost!
        let adaptive_body = prefill_mode.is_turbo_gpu() && expected_final_total_len > 1024;
        let forced_body_k: Option<usize> = if adaptive_body {
            std::env::var("QWEN4_TURBO_BODY_K")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .map(|v| v.clamp(2, TOP_K_EXPERTS))
        } else {
            None
        };
        let target_mass: f32 = std::env::var("QWEN4_ADAPTIVE_MASS")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .unwrap_or(0.86f32)
            .clamp(0.50f32, 0.999f32);

        neon_parallel_for(n_batch, |tok| {
            let row = unsafe {
                core::slice::from_raw_parts(
                    (logits_base as *const f32).add(tok * NUM_EXPERTS),
                    NUM_EXPERTS,
                )
            };
            let gpos = start_pos + tok;
            let is_adaptive_interior =
                adaptive_body && gpos >= 128 && gpos + 256 < expected_final_total_len;

            // Always find full Top-8 first so Cumulative-Mass pruning is 100% informed by the true router distribution!
            let k_scan = if let Some(fk) = forced_body_k {
                if is_adaptive_interior {
                    fk
                } else {
                    TOP_K_EXPERTS
                }
            } else {
                TOP_K_EXPERTS
            };
            let mut best = [(u16::MAX, f32::NEG_INFINITY); TOP_K_EXPERTS];
            for (eid, &v) in row.iter().enumerate() {
                if v > best[k_scan - 1].1 {
                    let mut p = k_scan - 1;
                    while p > 0 && v > best[p - 1].1 {
                        best[p] = best[p - 1];
                        p -= 1;
                    }
                    best[p] = (eid as u16, v);
                }
            }
            let max_v = best[0].1;
            let mut sum = 0.0f32;
            for item in &mut best[..k_scan] {
                item.1 = (item.1 - max_v).exp();
                sum += item.1;
            }
            let inv = 1.0f32 / sum.max(1e-20f32);
            for item in &mut best[..k_scan] {
                item.1 *= inv;
            }

            let mut k_keep = k_scan;
            if is_adaptive_interior && forced_body_k.is_none() {
                let mut cum = 0.0f32;
                let mut chosen = TOP_K_EXPERTS;
                for idx in 0..TOP_K_EXPERTS {
                    cum += best[idx].1;
                    if idx + 1 >= 3 && cum >= target_mass {
                        chosen = idx + 1;
                        break;
                    }
                }
                k_keep = chosen;
                if k_keep < TOP_K_EXPERTS {
                    let renorm = 1.0f32 / cum.max(1e-20f32);
                    for item in &mut best[..k_keep] {
                        item.1 *= renorm;
                    }
                }
            }
            for item in &mut best[k_keep..] {
                *item = (u16::MAX, 0.0f32);
            }
            unsafe {
                *(out_addr as *mut [(u16, f32); TOP_K_EXPERTS]).add(tok) = best;
            }
        });

        let mut exp_cnt = [0u32; NUM_EXPERTS];
        let mut warm_score = [0u32; NUM_EXPERTS];
        let mut total_pairs = 0usize;
        for tok in 0..n_batch {
            let gpos = start_pos + tok;
            // Tail-Weighted Path Scoring: prioritize Question Tail (16x) > Near Tail (4x) > Sink (3x) > Body (1x)
            // weighted by actual router softmax probability so Decode starts with the EXACT task/question experts hot!
            let pos_mult: f32 = if gpos + 256 >= expected_final_total_len {
                1600.0f32
            } else if gpos + 512 >= expected_final_total_len {
                400.0f32
            } else if gpos < 64 {
                300.0f32
            } else {
                100.0f32
            };
            for k in 0..TOP_K_EXPERTS {
                let (eid, gw) = tok_top8[tok][k];
                if eid != u16::MAX {
                    let eu = eid as usize;
                    exp_cnt[eu] += 1;
                    warm_score[eu] = warm_score[eu].saturating_add((gw * pos_mult).max(1.0) as u32);
                    total_pairs += 1;
                }
            }
        }
        if total_pairs == 0 {
            return (Vec::new(), Vec::new());
        }

        // LPT bin-packing uses unweighted `exp_cnt` for exact GPU tile load balance!
        let mut lpt_exps: Vec<(usize, u32)> = Vec::with_capacity(NUM_EXPERTS);
        let mut hot_exps: Vec<(usize, u32)> = Vec::with_capacity(NUM_EXPERTS);
        for eid in 0..NUM_EXPERTS {
            if exp_cnt[eid] > 0 {
                lpt_exps.push((eid, exp_cnt[eid]));
                hot_exps.push((eid, warm_score[eid]));
            }
        }
        lpt_exps.sort_unstable_by(|a, b| b.1.cmp(&a.1));
        hot_exps.sort_unstable_by(|a, b| b.1.cmp(&a.1));

        // LPT bin-pack active experts into `1..=n_moe_passes_cap` balanced passes (`<= moe_pass_cap` pairs each!)
        let min_passes = ((total_pairs + ml.moe_pass_cap - 1) / ml.moe_pass_cap).max(1);
        let mut n_passes = min_passes.min(ml.n_moe_passes_cap);
        let mut exp_pass = [0u8; NUM_EXPERTS];
        let mut pass_loads = [0usize; MAX_MOE_PASSES];
        for &(eid, c) in &lpt_exps {
            let cu = c as usize;
            let mut chosen: Option<usize> = None;
            let mut best_load = usize::MAX;
            for p in 0..n_passes {
                if pass_loads[p] + cu <= ml.moe_pass_cap && pass_loads[p] < best_load {
                    best_load = pass_loads[p];
                    chosen = Some(p);
                }
            }
            let p_idx = if let Some(p) = chosen {
                p
            } else {
                assert!(
                    n_passes < ml.n_moe_passes_cap,
                    "MoE pass capacity overflow (total_pairs={total_pairs}, cap={})",
                    ml.moe_pass_cap
                );
                let p = n_passes;
                n_passes += 1;
                p
            };
            pass_loads[p_idx] += cu;
            exp_pass[eid] = p_idx as u8;
        }

        // Build balanced `<=128`-token work tiles per pass and compute per-expert cursors!
        let mut exp_cursor = [0u32; NUM_EXPERTS];
        let mut pass_cursors = [0u32; MAX_MOE_PASSES];
        let mut pass_descs: [Vec<PrefillMoeExpertDesc>; MAX_MOE_PASSES] =
            std::array::from_fn(|_| Vec::new());

        for &(eid, c) in &lpt_exps {
            let p = exp_pass[eid] as usize;
            let base_pair = pass_cursors[p];
            exp_cursor[eid] = base_pair;
            pass_cursors[p] += c;

            let slot_off = layer_base_offset + (eid as u64) * layer_stride;
            let cu = c as usize;
            if cu <= 128 {
                pass_descs[p].push(PrefillMoeExpertDesc {
                    slot_byte_offset: slot_off,
                    pair_offset: base_pair,
                    pair_count: c,
                });
            } else {
                let n_tiles = (cu + 127) / 128;
                let base_sz = cu / n_tiles;
                let rem = cu % n_tiles;
                let mut cur_off = base_pair;
                for t in 0..n_tiles {
                    let tc = (base_sz + usize::from(t < rem)) as u32;
                    pass_descs[p].push(PrefillMoeExpertDesc {
                        slot_byte_offset: slot_off,
                        pair_offset: cur_off,
                        pair_count: tc,
                    });
                    cur_off += tc;
                }
            }
        }

        let desc_stride_bytes =
            (ml.descs_per_pass_cap * core::mem::size_of::<PrefillMoeExpertDesc>()) as u32;
        let pairs_stride_bytes = (ml.moe_pass_cap * core::mem::size_of::<PrefillMoePair>()) as u32;
        let tok_idx_stride_bytes =
            (ml.max_batch * TOP_K_EXPERTS * core::mem::size_of::<i32>()) as u32;

        let mut out_passes = Vec::with_capacity(n_passes);
        let mut pairs_ptrs = [core::ptr::null_mut::<PrefillMoePair>(); MAX_MOE_PASSES];
        let mut tok_idx_ptrs = [core::ptr::null_mut::<i32>(); MAX_MOE_PASSES];

        for p in 0..n_passes {
            if pass_descs[p].is_empty() {
                continue;
            }
            pass_descs[p].sort_unstable_by(|a, b| b.pair_count.cmp(&a.pair_count));
            let n_tiles = pass_descs[p].len();
            assert!(n_tiles <= ml.descs_per_pass_cap);

            let descs_off = ml.moe_descs.offset() + (p as u32) * desc_stride_bytes;
            let pairs_off = ml.moe_pairs.offset() + (p as u32) * pairs_stride_bytes;
            let tok_idx_off = ml.tok_pair_idx.offset() + (p as u32) * tok_idx_stride_bytes;

            unsafe {
                let dst_descs = core::slice::from_raw_parts_mut(
                    macro_act.as_mut_ptr().add(descs_off as usize) as *mut PrefillMoeExpertDesc,
                    n_tiles,
                );
                dst_descs.copy_from_slice(&pass_descs[p]);

                let ti_ptr = macro_act.as_mut_ptr().add(tok_idx_off as usize) as *mut i32;
                // Fill with `-1` (`0xFF` bytes) so skipped slots are ignored by `qwen4_moe_macro_reduce_pairs`!
                core::ptr::write_bytes(ti_ptr, 0xFF, n_batch * TOP_K_EXPERTS);
                tok_idx_ptrs[p] = ti_ptr;
                pairs_ptrs[p] =
                    macro_act.as_mut_ptr().add(pairs_off as usize) as *mut PrefillMoePair;
            }

            out_passes.push(MacroMoePassDesc {
                descs_byte_offset: descs_off,
                pairs_byte_offset: pairs_off,
                tok_pair_idx_byte_offset: tok_idx_off,
                num_work_tiles: n_tiles as u32,
            });
        }

        for tok in 0..n_batch {
            for k in 0..TOP_K_EXPERTS {
                let (eid, w) = tok_top8[tok][k];
                if eid == u16::MAX {
                    continue;
                }
                let p = exp_pass[eid as usize] as usize;
                let p_off = exp_cursor[eid as usize];
                exp_cursor[eid as usize] = p_off + 1;
                unsafe {
                    *pairs_ptrs[p].add(p_off as usize) = PrefillMoePair {
                        tok_idx: tok as u32,
                        weight: w,
                    };
                    *tok_idx_ptrs[p].add(tok * TOP_K_EXPERTS + k) = p_off as i32;
                }
            }
        }

        (out_passes, hot_exps)
    }

    /// Unified Prompt Prefill Dispatcher (`Phase C9` Super-Chunk Layer-First `M <= 4,096` + Dual `Normal`/`Turbo` + Exact SSD Tail):
    /// - Supports prompts from `1` token up to full `128K` (`131,072` tok) in ONE unified Layer-First Macro pipeline!
    /// - Prompts `>= 2K` automatically scale up to `M <= 4,096` tokens per Layer-First Super-Chunk (`4x` fewer SSD reads + `4x` bigger MoE batch!).
    /// - In `PrefillMode::Normal`: 100% Exact `Top-8` MoE + `512`-block QSA + `FP32` accumulation.
    /// - In `PrefillMode::Turbo`: Body `Top-4` MoE + `256`-block QSA + `FP16` bulk GEMM/MoE accumulation, while ALWAYS running the
    ///   final `128`-token Question tail in 100% Exact `FP32` + `Top-8` + `512`-block QSA + Exact KV-SSD Swap-In!
    pub fn prefill_prompt_metal(
        &mut self,
        prompt_ids: &[u32],
        verify_top_k: usize,
        need_final_logits: bool,
    ) -> (usize, usize) {
        let (ls, lb, _aborted) = self.prefill_prompt_metal_with_progress(
            prompt_ids,
            verify_top_k,
            need_final_logits,
            |_, _, _| true,
        );
        (ls, lb)
    }

    /// Question-Aware **Sparse-Attention Block-32 Pre-Filter** (`Ultra-Turbo`, `< 10 ms` on 6 NEON P-Cores):
    /// - Activates ONLY for prompts `> 2,048` tokens in `PrefillMode::UltraTurbo`.
    /// - Preserves `100%` exact Head Sink (`first 64 tok`) and Tail Question + Chat Footer (`last 192 tok`).
    /// - Scores every middle `Block-32` span using 3 general-purpose, language-agnostic signals:
    ///   1. **Query×Key Lexical Sparse Attention**: quadratic-recency-weighted `IDF^2` overlap + exact bigram match against the user's Question.
    ///   2. **Query×Key Semantic Embedding Sparse Attention**: real `token_embd.weight` BF16 cosine similarity (`dot_f32_neon` across 6 P-Cores, 0 disk I/O!).
    ///   3. **Self-Information Entropy**: mean + peak token `IDF` per block (preserves unique entities, numbers, headings, code even for generic summarization queries).
    /// - Combines `15%` evenly strided structural anchors + `±1` neighbor halo expansion around top Query-Attention peaks + Top-K remaining blocks in exact chronological order!
    fn sparse_attention_filter_prompt(&mut self, prompt_ids: &[u32]) -> (Vec<u32>, f64) {
        let t0 = Instant::now();
        let n = prompt_ids.len();
        const BLOCK_SZ: usize = 32;
        const HEAD_KEEP: usize = 64;
        const TAIL_KEEP: usize = 192;
        if n <= 2048 || n <= HEAD_KEEP + TAIL_KEEP + BLOCK_SZ * 8 {
            return (prompt_ids.to_vec(), 0.0);
        }

        let keep_pct: usize = std::env::var("QWEN4_ULTRA_KEEP_PCT")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(43)
            .clamp(25, 85);
        let body_start = HEAD_KEEP;
        let body_end = n - TAIL_KEEP;
        let body = &prompt_ids[body_start..body_end];
        let n_blocks = (body.len() + BLOCK_SZ - 1) / BLOCK_SZ;
        let target_total = ((n * keep_pct) / 100).max(HEAD_KEEP + TAIL_KEEP + BLOCK_SZ * 4);
        let target_body_toks = target_total.saturating_sub(HEAD_KEEP + TAIL_KEEP);
        let k_blocks = ((target_body_toks + BLOCK_SZ - 1) / BLOCK_SZ).clamp(4, n_blocks);
        if k_blocks >= n_blocks {
            return (prompt_ids.to_vec(), 0.0);
        }

        // 1) Extract Question span right before the final `<|im_end|>` (`248046`) with quadratic recency weighting
        let mut q_end = n;
        for idx in (body_end..n).rev() {
            if prompt_ids[idx] == 248_046 {
                q_end = idx;
                break;
            }
        }
        let q_start = q_end.saturating_sub(96).max(body_start);
        let q_span = &prompt_ids[q_start..q_end];
        let q_len_f = q_span.len().max(1) as f32;

        // 2) Compute exact Block Document Frequency (`df`) & `IDF` over all `Block-32` body spans
        let mut df: HashMap<u32, u32> = HashMap::with_capacity(4096);
        let mut seen_blk: Vec<u32> = Vec::with_capacity(BLOCK_SZ);
        for bi in 0..n_blocks {
            let s = bi * BLOCK_SZ;
            let e = (s + BLOCK_SZ).min(body.len());
            seen_blk.clear();
            for &tok in &body[s..e] {
                if tok < 248_000 && tok != 198 && !seen_blk.contains(&tok) {
                    seen_blk.push(tok);
                    *df.entry(tok).or_insert(0) += 1;
                }
            }
        }
        let n_blks_f = n_blocks as f32;
        let idf_of = |tok: u32, df_map: &HashMap<u32, u32>| -> f32 {
            let d = df_map.get(&tok).copied().unwrap_or(0) as f32;
            (1.0f32 + n_blks_f / (1.0f32 + d)).ln()
        };

        // 3) Build IDF-weighted Query token map, Query bigrams, and L2-normalized Query Embedding `q_emb[2048]`
        let mut q_weights: HashMap<u32, f32> = HashMap::with_capacity(96);
        let mut q_bigrams: HashMap<(u32, u32), f32> = HashMap::with_capacity(96);
        for (qi, &tok) in q_span.iter().enumerate() {
            if tok >= 248_000 || tok == 198 {
                continue;
            }
            let frac = (qi as f32 + 1.0) / q_len_f;
            let rec_w = 0.20 + 0.80 * frac * frac;
            let idf = idf_of(tok, &df);
            if idf > 0.35 {
                let w = rec_w * idf;
                let entry = q_weights.entry(tok).or_insert(0.0);
                if w > *entry {
                    *entry = w;
                }
            }
            if qi + 1 < q_span.len() {
                let next_tok = q_span[qi + 1];
                if next_tok < 248_000 && next_tok != 198 {
                    let idf2 = idf_of(next_tok, &df);
                    if idf + idf2 > 1.2 {
                        let bw = rec_w * (idf + idf2);
                        let entry = q_bigrams.entry((tok, next_tok)).or_insert(0.0);
                        if bw > *entry {
                            *entry = bw;
                        }
                    }
                }
            }
        }

        let mut q_top_toks: Vec<(u32, f32)> = q_weights.iter().map(|(&t, &w)| (t, w)).collect();
        q_top_toks.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        q_top_toks.truncate(48);

        let mut q_emb = [0.0f32; HIDDEN_SIZE];
        for &(tok, w) in &q_top_toks {
            let emb = self.fetch_token_embedding(tok);
            for d in 0..HIDDEN_SIZE {
                q_emb[d] += w * emb[d];
            }
        }
        let q_norm = dot_f32_neon(&q_emb, &q_emb).sqrt();
        let has_q_emb = q_norm > 1e-6;
        if has_q_emb {
            let inv_q = 1.0f32 / q_norm;
            for v in &mut q_emb {
                *v *= inv_q;
            }
        }

        // 4) Pre-resolve flat per-token `(idf, shortlist_idx)` for lock-free 6-P-Core parallel block scoring (0 disk I/O!)
        let mut body_idf = vec![0.0f32; body.len()];
        let mut body_sl = vec![-1i32; body.len()];
        let mut body_qw = vec![0.0f32; body.len()];
        for (i, &tok) in body.iter().enumerate() {
            if tok < 248_000 && tok != 198 {
                let idf = idf_of(tok, &df);
                body_idf[i] = idf;
                if let Some(&sl) = self.shortlist.tok_to_sl.get(&tok) {
                    body_sl[i] = sl as i32;
                }
                if let Some(&qw) = q_weights.get(&tok) {
                    body_qw[i] = qw * idf;
                }
            }
        }

        // Sequential bigram lexical bonus (fast O(N) hash lookup) + parallel Embedding + Entropy scoring!
        let mut s_lex = vec![0.0f32; n_blocks];
        let mut s_sem = vec![0.0f32; n_blocks];
        let mut s_ent = vec![0.0f32; n_blocks];

        for bi in 0..n_blocks {
            let s = bi * BLOCK_SZ;
            let e = (s + BLOCK_SZ).min(body.len());
            let mut lex = 0.0f32;
            seen_blk.clear();
            for i in s..e {
                let tok = body[i];
                let qw = body_qw[i];
                if qw > 0.0 && !seen_blk.contains(&tok) {
                    seen_blk.push(tok);
                    lex += qw;
                }
                if i + 1 < e {
                    if let Some(&bw) = q_bigrams.get(&(tok, body[i + 1])) {
                        lex += 2.5 * bw;
                    }
                }
            }
            s_lex[bi] = lex;
        }

        let core_emb_addr =
            (self.core_arena.as_ptr() as usize) + (self.shortlist.embd_bf16_offset as usize);
        let sl_has_embd = self.shortlist.has_embd;
        let sl_embd_is_q8 = self.shortlist.embd_is_q8;
        let sl_embd_row_bytes = if sl_embd_is_q8 {
            GgmlType::Q8_0.row_bytes(HIDDEN_SIZE)
        } else {
            HIDDEN_SIZE * 2
        };
        let q_emb_addr = q_emb.as_ptr() as usize;
        let body_idf_addr = body_idf.as_ptr() as usize;
        let body_sl_addr = body_sl.as_ptr() as usize;
        let s_sem_addr = s_sem.as_mut_ptr() as usize;
        let s_ent_addr = s_ent.as_mut_ptr() as usize;
        let body_len = body.len();

        neon_parallel_for(n_blocks, |bi| {
            let s = bi * BLOCK_SZ;
            let e = (s + BLOCK_SZ).min(body_len);
            let cnt = (e - s).max(1);
            let idfs =
                unsafe { core::slice::from_raw_parts((body_idf_addr as *const f32).add(s), cnt) };
            let sls =
                unsafe { core::slice::from_raw_parts((body_sl_addr as *const i32).add(s), cnt) };

            let mut sum_idf = 0.0f32;
            let mut max_idf = 0.0f32;
            let mut top8: [(i32, f32); 8] = [(-1, 0.0f32); 8];
            for j in 0..cnt {
                let idf = idfs[j];
                sum_idf += idf;
                if idf > max_idf {
                    max_idf = idf;
                }
                let sl = sls[j];
                if sl >= 0 && idf > top8[7].1 {
                    let mut p = 7usize;
                    while p > 0 && idf > top8[p - 1].1 {
                        top8[p] = top8[p - 1];
                        p -= 1;
                    }
                    top8[p] = (sl, idf);
                }
            }
            let ent = (sum_idf / (cnt as f32)) + 0.35 * max_idf;

            let mut cos = 0.0f32;
            if has_q_emb && sl_has_embd {
                let mut blk_emb = [0.0f32; HIDDEN_SIZE];
                let mut tmp_row = [0.0f32; HIDDEN_SIZE];
                let mut any = false;
                for &(sl, w) in &top8 {
                    if sl < 0 || w <= 0.0 {
                        break;
                    }
                    any = true;
                    // SAFETY: `sl` is validated in `0..MAX_SHORTLIST_VOCAB` and `core_emb_addr` points into immutable `core_arena`.
                    let raw = unsafe {
                        core::slice::from_raw_parts(
                            (core_emb_addr as *const u8).add((sl as usize) * sl_embd_row_bytes),
                            sl_embd_row_bytes,
                        )
                    };
                    if sl_embd_is_q8 {
                        crate::quant_neon::dequant_row_f32(GgmlType::Q8_0, raw, &mut tmp_row);
                        for d in 0..HIDDEN_SIZE {
                            blk_emb[d] += w * tmp_row[d];
                        }
                    } else {
                        for d in 0..HIDDEN_SIZE {
                            let v = bf16_to_f32(u16::from_le_bytes([raw[2 * d], raw[2 * d + 1]]));
                            blk_emb[d] += w * v;
                        }
                    }
                }
                if any {
                    let bn = dot_f32_neon(&blk_emb, &blk_emb).sqrt();
                    if bn > 1e-6 {
                        let qv = unsafe {
                            core::slice::from_raw_parts(q_emb_addr as *const f32, HIDDEN_SIZE)
                        };
                        cos = (dot_f32_neon(qv, &blk_emb) / bn).max(0.0);
                    }
                }
            }

            unsafe {
                *(s_sem_addr as *mut f32).add(bi) = cos;
                *(s_ent_addr as *mut f32).add(bi) = ent;
            }
        });

        // 5) Normalize signals & select Top-K blocks (15% Structural Skeleton + ±1 Halo around Query peaks + Top Score)
        let max_lex = s_lex.iter().copied().fold(0.0f32, f32::max).max(1e-6);
        let max_sem = s_sem.iter().copied().fold(0.0f32, f32::max).max(1e-6);
        let max_ent = s_ent.iter().copied().fold(0.0f32, f32::max).max(1e-6);
        let has_lex = max_lex > 0.01;

        let mut combined = vec![0.0f32; n_blocks];
        let mut query_score = vec![0.0f32; n_blocks];
        for bi in 0..n_blocks {
            let nl = if has_lex { s_lex[bi] / max_lex } else { 0.0 };
            let ns = s_sem[bi] / max_sem;
            let ne = s_ent[bi] / max_ent;
            query_score[bi] = if has_lex { 0.75 * nl + 0.25 * ns } else { ns };
            combined[bi] = if has_lex {
                0.55 * nl + 0.20 * ns + 0.25 * ne
            } else {
                0.40 * ns + 0.60 * ne
            };
        }

        let mut keep = vec![false; n_blocks];
        let mut kept_cnt = 0usize;

        // A) 15% Evenly-Spaced Structural Skeleton Anchors (preserves global flow for summarization prompts!)
        let anchor_k = ((k_blocks * 15) / 100).max(2).min(k_blocks);
        for a in 0..anchor_k {
            let bi = ((a * n_blocks) / anchor_k).min(n_blocks - 1);
            if !keep[bi] {
                keep[bi] = true;
                kept_cnt += 1;
            }
        }

        // B) ±1 Neighbor Halo Expansion around Top Query-Attention Peaks (prevents clipping sentences/passcodes at 32-tok seams!)
        let mut q_order: Vec<usize> = (0..n_blocks).collect();
        q_order.sort_unstable_by(|&a, &b| query_score[b].total_cmp(&query_score[a]));
        let n_peaks = (k_blocks / 6).clamp(2, 10);
        for &pk in q_order.iter().take(n_peaks) {
            if kept_cnt >= k_blocks {
                break;
            }
            for &nb in &[pk, pk.saturating_sub(1), (pk + 1).min(n_blocks - 1)] {
                if !keep[nb] && kept_cnt < k_blocks {
                    keep[nb] = true;
                    kept_cnt += 1;
                }
            }
        }

        // C) Fill remaining budget with highest combined Sparse-Attention + Self-Information blocks
        let mut order: Vec<usize> = (0..n_blocks).filter(|&bi| !keep[bi]).collect();
        order.sort_unstable_by(|&a, &b| combined[b].total_cmp(&combined[a]));
        for bi in order {
            if kept_cnt >= k_blocks {
                break;
            }
            keep[bi] = true;
            kept_cnt += 1;
        }

        // D) Reassemble in exact chronological order (`Head Sink` + kept `Block-32` spans + `Tail Question`)
        let mut out = Vec::with_capacity(HEAD_KEEP + kept_cnt * BLOCK_SZ + TAIL_KEEP);
        out.extend_from_slice(&prompt_ids[..HEAD_KEEP]);
        for bi in 0..n_blocks {
            if keep[bi] {
                let s = body_start + bi * BLOCK_SZ;
                let e = (s + BLOCK_SZ).min(body_end);
                out.extend_from_slice(&prompt_ids[s..e]);
            }
        }
        out.extend_from_slice(&prompt_ids[body_end..]);

        let filter_ms = t0.elapsed().as_secs_f64() * 1000.0;
        (out, filter_ms)
    }

    pub fn prefill_prompt_metal_with_progress<F>(
        &mut self,
        prompt_ids: &[u32],
        verify_top_k: usize,
        need_final_logits: bool,
        mut on_progress: F,
    ) -> (usize, usize, bool)
    where
        F: FnMut(&Self, usize, usize) -> bool,
    {
        assert!(!prompt_ids.is_empty());
        let orig_prompt_len = prompt_ids.len();
        let filtered_storage: Vec<u32>;
        let effective_ids: &[u32] = if self.prefill_mode.uses_sparse_filter()
            && self.active_mm.is_none()
            && orig_prompt_len > 2048
        {
            let (kept, filter_ms) = self.sparse_attention_filter_prompt(prompt_ids);
            self.last_prefill_raw_tokens = orig_prompt_len;
            self.last_prefill_kept_tokens = kept.len();
            self.last_prefill_filter_ms = filter_ms;
            filtered_storage = kept;
            &filtered_storage
        } else {
            self.last_prefill_raw_tokens = orig_prompt_len;
            self.last_prefill_kept_tokens = orig_prompt_len;
            self.last_prefill_filter_ms = 0.0;
            prompt_ids
        };
        let eff_len = effective_ids.len();
        let map_done = |eff_done: usize| -> usize {
            if eff_len == orig_prompt_len || eff_len == 0 {
                eff_done
            } else if eff_done >= eff_len {
                orig_prompt_len
            } else {
                ((eff_done as u64 * orig_prompt_len as u64) / eff_len as u64) as usize
            }
        };

        let macro_min_batch: usize = if self.expert_cache.layer_scratch_only {
            1
        } else if matches!(
            self.budget_plan.macro_prefill_policy,
            MacroPrefillPolicy::CompactActiveTiled { .. }
        ) {
            32
        } else if self.expert_cache.all_resident {
            64
        } else {
            192
        };

        let expected_final_total = self.committed_tokens.len() + eff_len;
        self.ensure_context_capacity(expected_final_total);
        let will_spill_kv =
            self.kv_slab.has_evicted_pages() || expected_final_total > self.kv_ram_cap;
        // Pre-size Zero-Copy GPU Cold-KV Arena ONCE upfront (`0` mid-prefill resizes, `0 B` SSD writes!).
        if will_spill_kv && self.kv_slab.is_zero_write_ssd() {
            self.kv_slab
                .ensure_cold_capacity_for_tokens(&self.metal, expected_final_total);
        }
        // In Zero-Write Direct-GPU Cold-KV mode, Macro-Prefill ALREADY attends ALL Cold RAM pages directly on Metal GPU
        // (`0` swap-ins, `0` B=64 tail needed!). Only reserve the `64`-tok B=64 tail for External SSD spill mode.
        let exact_kv_tail =
            if !self.kv_slab.is_zero_write_ssd() && will_spill_kv && need_final_logits {
                64usize.min(eff_len)
            } else {
                0usize
            };
        let macro_body_len = eff_len.saturating_sub(exact_kv_tail);

        // Unlock Super-Chunk Layer-First (`M <= 4,608` <= `6,016` evictable KV pages!) automatically when `macro_body_len >= 2048`!
        let target_layer_first_b: usize = if macro_body_len >= 2048 { 4608 } else { 1024 };

        // Ensure a single Macro Super-Chunk never requests more KV write pages than evictable dynamic RAM pages (`6,016` tok at `8K` cap)!
        let kv_evictable_pages = self
            .kv_slab
            .hot_ram_pages
            .saturating_sub(self.kv_slab.pinned_sink_pages + self.kv_slab.pinned_local_pages + 4);
        let kv_safe_max_b = if will_spill_kv {
            (kv_evictable_pages * KV_PAGE_TOKENS).min(target_layer_first_b)
        } else {
            target_layer_first_b
        };

        let mut p_idx = 0usize;
        let mut last_slot = 0usize;
        let mut last_batch_len = 1usize;

        let can_try_macro = macro_body_len >= macro_min_batch && kv_safe_max_b >= macro_min_batch;

        if can_try_macro {
            let max_layer_bytes = NUM_EXPERTS * self.expert_cache.slot_stride;
            let live = self.metal.memory_snapshot();
            let avail = live.sys_avail_bytes;
            // Account for lazy In-RAM Cold KV growth so staging NEVER pushes macOS into SSD swap!
            let expected_cold_kv_bytes: u64 = if self.kv_slab.is_zero_write_ssd() {
                let overflow_toks =
                    expected_final_total.saturating_sub(self.kv_slab.hot_ram_tokens);
                ((overflow_toks * KV_COLD_RAM_BYTES_PER_TOKEN) as u64)
                    .min(self.kv_slab.cold_ram_cap_bytes() as u64)
                    .saturating_sub(self.kv_slab.cold_ram_bytes_used() as u64)
            } else {
                0
            };
            let eff_avail = avail.saturating_sub(expected_cold_kv_bytes);
            let heavy_swap_pressure = (live.swap_used_bytes > 4 * GIB_U64
                && eff_avail < 2500 * MIB_U64)
                || (live.swap_used_bytes > 8 * GIB_U64 && eff_avail < 3500 * MIB_U64);

            let want_4k = kv_safe_max_b >= 2048 && macro_body_len >= 2048;
            let act_4k_est: u64 = 310 * MIB_U64;
            let act_1k_est: u64 = 148 * MIB_U64;

            // Runtime Swap-Wear Guard: keeps peak staging + Cold KV well inside live RAM headroom (`0` macOS swap growth!)
            let chosen_mode: Option<(u8, usize)> = if self.expert_cache.all_resident {
                Some((0, kv_safe_max_b)) // Mode 0 = AllResident Zero-Staging (`~303 MiB` max act!)
            } else {
                match self.budget_plan.macro_prefill_policy {
                    MacroPrefillPolicy::AllResidentZeroStaging { max_batch } => {
                        Some((0, max_batch.max(kv_safe_max_b)))
                    }
                    MacroPrefillPolicy::DoubleBuffered { max_batch, .. } => {
                        let need_2buf_4k = (2 * max_layer_bytes as u64) + act_4k_est;
                        let need_1buf_4k = (max_layer_bytes as u64) + act_4k_est;
                        let need_2buf_1k = (2 * max_layer_bytes as u64) + act_1k_est;
                        let need_1buf_1k = (max_layer_bytes as u64) + act_1k_est;

                        if want_4k
                            && !heavy_swap_pressure
                            && (avail == 0 || eff_avail >= need_2buf_4k + 650 * MIB_U64)
                        {
                            Some((2, kv_safe_max_b)) // Double-Buf Layer-First `M <= 4096` (`4x` less SSD, 0 wait!)
                        } else if want_4k
                            && (avail == 0 || eff_avail >= need_1buf_4k + 350 * MIB_U64)
                        {
                            // Single-Buf Layer-First `M <= 4096` (`~635 MiB` total — avoids triggering macOS swap!)
                            Some((1, kv_safe_max_b))
                        } else if !heavy_swap_pressure
                            && (avail == 0 || eff_avail >= need_2buf_1k + 700 * MIB_U64)
                        {
                            Some((2, max_batch))
                        } else if avail == 0 || eff_avail >= need_1buf_1k + 350 * MIB_U64 {
                            eprintln!(
                                "  [Swap-Wear Guard] Tight live headroom (avail={:.2} GiB, coldKV~{:.0} MiB, swap={:.1} GiB) -> Single-Buffer (B<=512, ~400 MiB)",
                                avail as f64 / GIB_U64 as f64,
                                expected_cold_kv_bytes as f64 / MIB_U64 as f64,
                                live.swap_used_bytes as f64 / GIB_U64 as f64,
                            );
                            Some((1, max_batch.min(512)))
                        } else {
                            eprintln!(
                                "  [Swap-Wear Guard] Critical live pressure (avail={:.2} GiB, swap={:.1} GiB) -> B=64 zero-staging prefill to prevent SSD swap writes",
                                avail as f64 / GIB_U64 as f64,
                                live.swap_used_bytes as f64 / GIB_U64 as f64,
                            );
                            None
                        }
                    }
                    MacroPrefillPolicy::SingleBuffered { max_batch, .. } => {
                        let need_1buf_4k = (max_layer_bytes as u64) + act_4k_est;
                        let need_1buf_1k = (max_layer_bytes as u64) + act_1k_est;
                        if want_4k
                            && !heavy_swap_pressure
                            && (avail == 0 || eff_avail >= need_1buf_4k + 350 * MIB_U64)
                        {
                            Some((1, kv_safe_max_b))
                        } else if !heavy_swap_pressure
                            && (avail == 0 || eff_avail >= need_1buf_1k + 350 * MIB_U64)
                        {
                            Some((1, max_batch))
                        } else {
                            eprintln!(
                                "  [Swap-Wear Guard] Critical live pressure (avail={:.2} GiB, swap={:.1} GiB) -> B=64 zero-staging prefill",
                                avail as f64 / GIB_U64 as f64,
                                live.swap_used_bytes as f64 / GIB_U64 as f64,
                            );
                            None
                        }
                    }
                    MacroPrefillPolicy::CompactActiveTiled { max_batch, .. } => {
                        Some((3, max_batch))
                    }
                    MacroPrefillPolicy::DisabledB64 => {
                        if self.expert_cache.layer_scratch_only {
                            Some((3, 256))
                        } else {
                            None
                        }
                    }
                }
            };

            if let Some((mode_tag, macro_max_b_raw)) = chosen_mode {
                let macro_max_b = macro_max_b_raw.min(kv_safe_max_b).max(macro_min_batch);
                let t_alloc = Instant::now();
                let mut staging = match mode_tag {
                    0 => MacroStagingMode::None,
                    3 => MacroStagingMode::Zone2ActiveTiled,
                    1 => MacroStagingMode::Single(SharedMetalArena::new_uninit(
                        &self.metal,
                        max_layer_bytes,
                    )),
                    _ => MacroStagingMode::Double([
                        SharedMetalArena::new_uninit(&self.metal, max_layer_bytes),
                        SharedMetalArena::new_uninit(&self.metal, max_layer_bytes),
                    ]),
                };
                let n_macro_chunks = (macro_body_len + macro_max_b - 1) / macro_max_b;
                let balanced_b = (macro_body_len + n_macro_chunks - 1) / n_macro_chunks;
                let ml = MacroActLayout::build(balanced_b, self.allocated_logical_blocks);
                let mut macro_act = SharedMetalArena::new_uninit(&self.metal, ml.total_bytes);
                unsafe {
                    let mi = macro_act
                        .as_mut_ptr()
                        .add(ml.cluster_miss_info.offset() as usize)
                        as *mut ClusterMissInfo;
                    core::ptr::write_bytes(mi, 0, 1);
                    (*mi).first_miss_layer = u32::MAX;
                    let kmi = macro_act
                        .as_mut_ptr()
                        .add(ml.qsa_kv_miss_info.offset() as usize)
                        as *mut KvMissInfo;
                    core::ptr::write_bytes(kmi, 0, 1);
                    (*kmi).first_miss_qsa_layer = u32::MAX;
                }
                if std::env::var_os("QWEN4_PROF_MACRO").is_some() {
                    let stg_desc = match mode_tag {
                        0 => "0x0MiB (AllResident)".to_string(),
                        1 => format!(
                            "1x{:.1}MiB (Layer-First Single)",
                            max_layer_bytes as f64 / MIB_U64 as f64
                        ),
                        _ => format!(
                            "2x{:.1}MiB (Layer-First Double)",
                            max_layer_bytes as f64 / MIB_U64 as f64
                        ),
                    };
                    eprintln!(
                        "  [MACRO ALLOC M={balanced_b} x {n_macro_chunks} (mode={}, tail={exact_kv_tail})] staging={stg_desc} + act={:.1}MiB in {:.1}ms",
                        self.prefill_mode.as_str(),
                        ml.total_bytes as f64 / (1024.0 * 1024.0),
                        t_alloc.elapsed().as_secs_f64() * 1000.0
                    );
                }

                while macro_body_len - p_idx >= macro_min_batch {
                    let chunk_end = (p_idx + balanced_b).min(macro_body_len);
                    let chunk = &effective_ids[p_idx..chunk_end];
                    let chunk_len = chunk.len();
                    let is_last_total = chunk_end == eff_len;
                    let is_last_macro = macro_body_len - chunk_end < macro_min_batch;
                    let base_p_idx = p_idx;
                    let mut layer_cb = |eng: &Self, layers_done: usize| -> bool {
                        let virtual_done = (base_p_idx
                            + (chunk_len * layers_done) / NUM_TRUNK_LAYERS)
                            .min(chunk_end.saturating_sub(1));
                        on_progress(eng, map_done(virtual_done), orig_prompt_len)
                    };
                    let aborted = self.forward_prefill_macro_layerwise(
                        chunk,
                        verify_top_k,
                        is_last_total && need_final_logits,
                        is_last_macro,
                        expected_final_total,
                        &mut staging,
                        &mut macro_act,
                        &ml,
                        &mut layer_cb,
                    );
                    if aborted {
                        return (0, 1, true);
                    }
                    last_slot = 0;
                    last_batch_len = 1;
                    p_idx = chunk_end;
                    if !on_progress(self, map_done(p_idx), orig_prompt_len) {
                        return (last_slot, last_batch_len, true);
                    }
                }
            }
        }

        while p_idx < eff_len {
            let chunk_end = (p_idx + PREFILL_MAX_BATCH).min(eff_len);
            let chunk = &effective_ids[p_idx..chunk_end];
            let is_last = chunk_end == eff_len;
            let prefill_k = if eff_len <= 512 || p_idx < 128 || chunk_end + 128 >= eff_len {
                TOP_K_EXPERTS
            } else {
                verify_top_k.max(4)
            };

            if chunk.len() > MAX_BATCH {
                self.forward_prefill_layerwise_b64(
                    chunk,
                    prefill_k,
                    is_last && need_final_logits,
                    expected_final_total,
                );
                last_slot = 0;
                last_batch_len = 1;
            } else {
                if is_last && need_final_logits {
                    self.forward_verify_batch_metal(chunk, prefill_k);
                } else {
                    self.forward_prefill_chunk_no_logits(chunk, prefill_k);
                }
                self.commit_accepted_tokens(chunk, chunk.len());
                last_slot = chunk.len() - 1;
                last_batch_len = chunk.len();
            }
            p_idx = chunk_end;
            if !on_progress(self, map_done(p_idx), orig_prompt_len) {
                return (last_slot, last_batch_len, true);
            }
        }
        (last_slot, last_batch_len, false)
    }

    /// Prefills a multimodal prompt (text + 1..N images) with full 3D Interleaved M-RoPE (`[11, 11, 10]`)
    /// and direct `[N_vis, 2048]` visual embedding injection, seamlessly shifting post-image decode RoPE!
    pub fn prefill_multimodal_prompt_with_progress<F>(
        &mut self,
        prompt: &crate::vision::MultimodalPrompt,
        verify_top_k: usize,
        need_final_logits: bool,
        on_progress: F,
    ) -> (usize, usize, bool)
    where
        F: FnMut(&Self, usize, usize) -> bool,
    {
        if !prompt.has_vision {
            return self.prefill_prompt_metal_with_progress(
                &prompt.token_ids,
                verify_top_k,
                need_final_logits,
                on_progress,
            );
        }
        let base_pos = self.committed_tokens.len();
        let prev_delta = self.rope_pos_delta;
        let base_rope_pos = ((base_pos as i32) + prev_delta).max(0) as u32;
        let pos_thw = if base_rope_pos == 0 {
            prompt.pos_thw.clone()
        } else {
            prompt
                .pos_thw
                .iter()
                .map(|p| {
                    [
                        p[0] + base_rope_pos,
                        p[1] + base_rope_pos,
                        p[2] + base_rope_pos,
                        0,
                    ]
                })
                .collect()
        };
        self.active_mm = Some(ActiveMultimodalPrefill {
            base_pos,
            prev_rope_pos_delta: prev_delta,
            pos_thw,
            visual_slot: prompt.visual_slot.clone(),
            visual_embs: prompt.visual_embs.clone(),
        });
        let res = self.prefill_prompt_metal_with_progress(
            &prompt.token_ids,
            verify_top_k,
            need_final_logits,
            on_progress,
        );
        self.active_mm = None;
        if !res.2 {
            self.rope_pos_delta += prompt.rope_pos_delta;
        }
        res
    }
}
