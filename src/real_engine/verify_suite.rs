//! Hardware numerical parity & micro-benchmark suite (`qwen4-neon verify-metal`):
//! validates Metal GPU kernels against ARM64 NEON CPU reference implementations.

use std::io;
use std::path::Path;
use std::time::Instant;

use crate::fa4_neon::{flash_attention4_qsa_int8_gqa_neon, Int8Group64Head256, LOG2_E};
use crate::gguf::GgmlType;
use crate::io_cache::{
    pack_v_int8_to_int4_neon, unpack_v_int4_to_int8_neon, KV_PAGE_K_BYTES, KV_PAGE_TOKENS,
    KV_PAGE_V4_BYTES,
};
use crate::metal_backend::{
    Fa4QsaParams, GdnParams, GpuRouterParams, MacroMoeParams, PrefillMoeExpertDesc, PrefillMoePair,
    QGemmParams, SharedMetalArena, UniqueMoeLayerParams,
};
use crate::quant_neon::{
    execute_swiglu_expert_grouped_neon, f16_to_f32, gemm_batch_quant_parallel_neon,
    quantize_row_q8, ActQ8Block,
};

use super::config::{
    SublayerKind, GDN_HEAD_DIM, GDN_K_HEADS, GDN_STATE_ELEMENTS, GDN_STATE_SLOT_BYTES, GDN_V_HEADS,
    HIDDEN_SIZE, INTER_SIZE, NUM_EXPERTS, QSA_HEAD_DIM, QSA_KV_HEADS, RING_SLOTS, SHORTLIST_VOCAB,
    VOCAB_SIZE,
};
use super::layout::{act_off, MacroActLayout};
use super::Qwen4RealEngine;

fn cosine_similarity(a: &[f32], b: &[f32]) -> (f64, f32) {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let mut max_err = 0.0f32;
    let mut has_nan = false;
    for (&x, &y) in a.iter().zip(b.iter()) {
        if x.is_nan() || y.is_nan() {
            has_nan = true;
        }
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
        let diff = (x - y).abs();
        if diff.is_nan() {
            has_nan = true;
        } else if diff > max_err {
            max_err = diff;
        }
    }
    if has_nan {
        return (f64::NAN, f32::NAN);
    }
    let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-30);
    (cos, max_err)
}

/// Comprehensive Hardware Numerical Parity & Speedup Suite (`qwen4-neon verify-metal`):
/// Benchmarks & bit-verifies **14-Core Apple Metal GPU** vs **6-P-Core ARM64 NEON** on REAL `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` tensors!
pub fn run_metal_vs_neon_verify_suite(
    shard1_path: &Path,
    shard2_path: &Path,
    q4exp_path: &Path,
    tiktoken_path: &Path,
) -> io::Result<()> {
    let model_label = shard1_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("Qwen4-35B-A3B.gguf");
    println!("================================================================================");
    println!("  APPLE M3 PRO 14-CORE METAL GPU V2 vs. 6-P-CORE ARM64 NEON VERIFY PARITY SUITE");
    println!("  Real Weights: {} + Repacked 16KB .q4exp", model_label);
    println!("================================================================================");

    let mut engine = Qwen4RealEngine::load_with_options(
        shard1_path,
        shard2_path,
        q4exp_path,
        tiktoken_path,
        2048,
        256,
        false,
    )?;

    let mut x_batch = vec![0.0f32; 4 * HIDDEN_SIZE];
    for (i, v) in x_batch.iter_mut().enumerate() {
        let u = ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as f32 / (1u32 << 24) as f32;
        *v = (u - 0.5) * 0.4;
    }
    engine
        .act_arena
        .f32_mut_slice_at(act_off::CUR_2048 as usize, 4 * HIDDEN_SIZE)
        .copy_from_slice(&x_batch);

    let mut q8_0 = vec![
        ActQ8Block {
            qs: [0; 32],
            d: 0.0,
            sum_q: 0,
        };
        HIDDEN_SIZE / 32
    ];
    let mut q8_1 = q8_0.clone();
    let mut q8_2 = q8_0.clone();
    let mut q8_3 = q8_0.clone();
    quantize_row_q8(&x_batch[0..2048], &mut q8_0);
    quantize_row_q8(&x_batch[2048..4096], &mut q8_1);
    quantize_row_q8(&x_batch[4096..6144], &mut q8_2);
    quantize_row_q8(&x_batch[6144..8192], &mut q8_3);

    // Test 1: Real `output.weight` (`Q6_K` [2048 -> 248320], 417.18 MB) K=4 Verify (Threadgroup-staged!)
    let out_w = engine.output_weight;
    let w_slice = engine
        .core_arena
        .slice_at(out_w.offset as usize, out_w.byte_len);
    let mut neon_logits = vec![0.0f32; 4 * VOCAB_SIZE];
    let xf_refs = [
        &x_batch[0..2048],
        &x_batch[2048..4096],
        &x_batch[4096..6144],
        &x_batch[6144..8192],
    ];
    let xq_refs: [&[ActQ8Block]; 4] = [&q8_0, &q8_1, &q8_2, &q8_3];

    let t_neon = Instant::now();
    gemm_batch_quant_parallel_neon(
        out_w.ggml_type,
        w_slice,
        HIDDEN_SIZE,
        VOCAB_SIZE,
        &xf_refs,
        &xq_refs,
        &mut neon_logits,
        6,
    );
    let neon_lm_ms = t_neon.elapsed().as_secs_f64() * 1000.0;

    for _ in 0..12 {
        engine.metal.begin_batch();
        engine.encode_core_qgemm(
            out_w.offset,
            out_w.ggml_type,
            act_off::CUR_2048,
            act_off::LOGITS_OUT,
            HIDDEN_SIZE,
            VOCAB_SIZE,
            4,
            0,
            1.0,
        );
        engine.metal.commit_and_wait();
    }
    let t_mtl = Instant::now();
    engine.metal.begin_batch();
    engine.encode_core_qgemm(
        out_w.offset,
        out_w.ggml_type,
        act_off::CUR_2048,
        act_off::LOGITS_OUT,
        HIDDEN_SIZE,
        VOCAB_SIZE,
        4,
        0,
        1.0,
    );
    let gpu_hw_ms = engine.metal.commit_and_wait();
    let mtl_wall_ms = t_mtl.elapsed().as_secs_f64() * 1000.0;

    let mtl_logits = engine
        .act_arena
        .f32_slice_at(act_off::LOGITS_OUT as usize, 4 * VOCAB_SIZE);
    let (cos_lm, err_lm) = cosine_similarity(&neon_logits, mtl_logits);
    let mut argmax_matches = 0;
    for b in 0..4 {
        let nb_sl = &neon_logits[b * VOCAB_SIZE..(b + 1) * VOCAB_SIZE];
        let mb_sl = &mtl_logits[b * VOCAB_SIZE..(b + 1) * VOCAB_SIZE];
        let a_n = nb_sl
            .iter()
            .enumerate()
            .max_by(|x, y| x.1.total_cmp(y.1))
            .unwrap()
            .0;
        let a_m = mb_sl
            .iter()
            .enumerate()
            .max_by(|x, y| x.1.total_cmp(y.1))
            .unwrap()
            .0;
        if a_n == a_m {
            argmax_matches += 1;
        }
    }
    println!(
        "  [1] LM Head `output.weight` ({:?} [2048->248320], {:.0} MB, K=4): NEON = {:.2} ms | Metal GPU = {:.2} ms (HW {:.2} ms, {:.2}x faster!) | cos = {:.6} | max_err = {:.4} | Top-1 Match = {}/4",
        out_w.ggml_type,
        out_w.byte_len as f64 / (1024.0 * 1024.0),
        neon_lm_ms,
        mtl_wall_ms,
        gpu_hw_ms,
        neon_lm_ms / mtl_wall_ms,
        cos_lm,
        err_lm,
        argmax_matches
    );
    assert!(
        cos_lm.is_finite() && err_lm.is_finite() && cos_lm > 0.9999 && argmax_matches == 4,
        "Full LM Head parity failed ({:?}): cos={cos_lm}, max_err={err_lm}, top1={argmax_matches}/4",
        out_w.ggml_type
    );

    // Test 1b: Shortlist-49K Head (`engine.shortlist.head_q6k_offset`, dynamic `out_w.ggml_type` [2048 -> 49152], K=4)
    {
        assert_eq!(
            engine.shortlist.head_row_bytes,
            out_w.ggml_type.row_bytes(HIDDEN_SIZE),
            "Shortlist head row stride mismatch against output.weight quant {:?}",
            out_w.ggml_type
        );
        let sl_bytes = SHORTLIST_VOCAB * engine.shortlist.head_row_bytes;
        let sl_w_slice = engine
            .core_arena
            .slice_at(engine.shortlist.head_q6k_offset as usize, sl_bytes);
        let mut neon_sl = vec![0.0f32; 4 * SHORTLIST_VOCAB];
        let t_neon_sl = Instant::now();
        gemm_batch_quant_parallel_neon(
            out_w.ggml_type,
            sl_w_slice,
            HIDDEN_SIZE,
            SHORTLIST_VOCAB,
            &xf_refs,
            &xq_refs,
            &mut neon_sl,
            6,
        );
        let neon_sl_ms = t_neon_sl.elapsed().as_secs_f64() * 1000.0;

        for _ in 0..8 {
            engine.metal.begin_batch();
            engine.encode_core_qgemm(
                engine.shortlist.head_q6k_offset,
                out_w.ggml_type,
                act_off::CUR_2048,
                act_off::LOGITS_OUT,
                HIDDEN_SIZE,
                SHORTLIST_VOCAB,
                4,
                0,
                1.0,
            );
            engine.metal.commit_and_wait();
        }
        let t_mtl_sl = Instant::now();
        engine.metal.begin_batch();
        engine.encode_core_qgemm(
            engine.shortlist.head_q6k_offset,
            out_w.ggml_type,
            act_off::CUR_2048,
            act_off::LOGITS_OUT,
            HIDDEN_SIZE,
            SHORTLIST_VOCAB,
            4,
            0,
            1.0,
        );
        let sl_hw_ms = engine.metal.commit_and_wait();
        let mtl_sl_ms = t_mtl_sl.elapsed().as_secs_f64() * 1000.0;

        let mtl_sl = engine
            .act_arena
            .f32_slice_at(act_off::LOGITS_OUT as usize, 4 * SHORTLIST_VOCAB);
        let (cos_sl, err_sl) = cosine_similarity(&neon_sl, mtl_sl);
        let mut sl_argmax_matches = 0usize;
        for b in 0..4 {
            let nb_sl = &neon_sl[b * SHORTLIST_VOCAB..(b + 1) * SHORTLIST_VOCAB];
            let mb_sl = &mtl_sl[b * SHORTLIST_VOCAB..(b + 1) * SHORTLIST_VOCAB];
            let a_n = nb_sl
                .iter()
                .enumerate()
                .max_by(|x, y| x.1.total_cmp(y.1))
                .unwrap()
                .0;
            let a_m = mb_sl
                .iter()
                .enumerate()
                .max_by(|x, y| x.1.total_cmp(y.1))
                .unwrap()
                .0;
            if a_n == a_m {
                sl_argmax_matches += 1;
            }
        }
        println!(
            "  [1b] Shortlist-49K Head ({:?} [2048->49152], {:.1} MB, K=4): NEON = {:.2} ms | Metal GPU = {:.2} ms (HW {:.2} ms, {:.2}x faster!) | cos = {:.6} | max_err = {:.4} | Top-1 Match = {}/4",
            out_w.ggml_type,
            sl_bytes as f64 / (1024.0 * 1024.0),
            neon_sl_ms,
            mtl_sl_ms,
            sl_hw_ms,
            neon_sl_ms / mtl_sl_ms,
            cos_sl,
            err_sl,
            sl_argmax_matches
        );
        assert!(
            cos_sl.is_finite() && err_sl.is_finite() && cos_sl > 0.9999 && sl_argmax_matches == 4,
            "Shortlist-49K Head parity failed ({:?}): cos={cos_sl}, max_err={err_sl}, top1={sl_argmax_matches}/4",
            out_w.ggml_type
        );
    }

    // Test 2: V2 100% GPU Token-to-Expert Deduplicated Router + Unique-Expert Grouped MoE vs CPU NEON!
    let exp_ids: Vec<usize> = (0..16).collect();
    let slot_map = engine.expert_cache.ensure_layer_experts(0, &exp_ids);
    let l0_meta = engine.expert_cache.hdr.layers[0];

    // Construct synthetic router logits where token `t` picks `8` experts `(t*2 + k_i) % 16` (`14` unique experts across `32` token-expert pairs!)
    let mut router_logits = vec![-20.0f32; 4 * NUM_EXPERTS];
    let mut neon_moe_out = vec![0.0f32; 4 * HIDDEN_SIZE];
    for t in 0..4 {
        let mut raw_l = [0.0f32; 8];
        for k_i in 0..8 {
            let eid = (t * 2 + k_i) % 16;
            let lv = 2.0 - (k_i as f32) * 0.15;
            router_logits[t * NUM_EXPERTS + eid] = lv;
            raw_l[k_i] = lv;
        }
        let max_l = raw_l[0];
        let sum8: f32 = raw_l.iter().map(|v| (v - max_l).exp()).sum();
        for k_i in 0..8 {
            let eid = (t * 2 + k_i) % 16;
            let w = (raw_l[k_i] - max_l).exp() / sum8;
            let blob = engine
                .expert_cache
                .arena_for_layer(0)
                .slice_at(slot_map[&eid] as usize, l0_meta.raw_expert_bytes as usize);
            let out_sl = &mut neon_moe_out[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE];
            execute_swiglu_expert_grouped_neon(
                blob,
                GgmlType::from_u32(l0_meta.gate_type).unwrap(),
                GgmlType::from_u32(l0_meta.up_type).unwrap(),
                GgmlType::from_u32(l0_meta.down_type).unwrap(),
                HIDDEN_SIZE,
                INTER_SIZE,
                &[xf_refs[t]],
                &[xq_refs[t]],
                &[w],
                &mut [out_sl],
            );
        }
    }
    let t_neon_moe = Instant::now();
    let mut dummy_out = vec![0.0f32; 4 * HIDDEN_SIZE];
    for t in 0..4 {
        for k_i in 0..8 {
            let eid = (t * 2 + k_i) % 16;
            let blob = engine
                .expert_cache
                .arena_for_layer(0)
                .slice_at(slot_map[&eid] as usize, l0_meta.raw_expert_bytes as usize);
            let out_sl = &mut dummy_out[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE];
            execute_swiglu_expert_grouped_neon(
                blob,
                GgmlType::from_u32(l0_meta.gate_type).unwrap(),
                GgmlType::from_u32(l0_meta.up_type).unwrap(),
                GgmlType::from_u32(l0_meta.down_type).unwrap(),
                HIDDEN_SIZE,
                INTER_SIZE,
                &[xf_refs[t]],
                &[xq_refs[t]],
                &[0.125],
                &mut [out_sl],
            );
        }
    }
    let neon_moe_ms = t_neon_moe.elapsed().as_secs_f64() * 1000.0;

    engine
        .act_arena
        .f32_mut_slice_at(act_off::ROUTER_LOGITS as usize, 4 * NUM_EXPERTS)
        .copy_from_slice(&router_logits);
    engine.clear_cluster_miss_info();

    let r_params = GpuRouterParams {
        logits_byte_offset: act_off::ROUTER_LOGITS,
        unique_tasks_byte_offset: act_off::UNIQUE_MOE_TASKS,
        unique_count_byte_offset: act_off::UNIQUE_MOE_COUNT,
        miss_info_byte_offset: act_off::CLUSTER_MISS_INFO,
        layer_idx: 0,
        table_base_idx: 0,
        mandatory_k: 8,
        n_batch: 4,
        check_miss: 0,
        min_gate_mass: 0.0,
        inter_size: INTER_SIZE as u32,
    };
    let u_moe_params = UniqueMoeLayerParams {
        x_byte_offset: act_off::CUR_2048,
        inter_byte_offset: act_off::MOE_INTER,
        y_byte_offset: act_off::FFN_OUT,
        unique_tasks_byte_offset: act_off::UNIQUE_MOE_TASKS,
        unique_count_byte_offset: act_off::UNIQUE_MOE_COUNT,
        hidden_size: HIDDEN_SIZE as u32,
        inter_size: INTER_SIZE as u32,
        gate_bytes: l0_meta.gate_bytes,
        up_bytes: l0_meta.up_bytes,
        down_bytes: l0_meta.down_bytes,
        gate_type: l0_meta.gate_type,
        up_type: l0_meta.up_type,
        down_type: l0_meta.down_type,
        n_batch: 4,
    };

    engine
        .act_arena
        .f32_mut_slice_at(act_off::FFN_OUT as usize, 4 * HIDDEN_SIZE)
        .fill(0.0);
    engine.metal.begin_batch();
    engine.metal.encode_gpu_routed_moe(
        engine.expert_cache.arena_for_layer(0),
        &engine.act_arena,
        &engine.expert_cache.offset_table_arena,
        &r_params,
        &u_moe_params,
    );
    engine.metal.commit_and_wait();

    engine
        .act_arena
        .f32_mut_slice_at(act_off::FFN_OUT as usize, 4 * HIDDEN_SIZE)
        .fill(0.0);
    let t_mtl_moe = Instant::now();
    engine.metal.begin_batch();
    engine.metal.encode_gpu_routed_moe(
        engine.expert_cache.arena_for_layer(0),
        &engine.act_arena,
        &engine.expert_cache.offset_table_arena,
        &r_params,
        &u_moe_params,
    );
    let moe_hw_ms = engine.metal.commit_and_wait();
    let mtl_moe_ms = t_mtl_moe.elapsed().as_secs_f64() * 1000.0;

    let mtl_moe_out = engine
        .act_arena
        .f32_slice_at(act_off::FFN_OUT as usize, 4 * HIDDEN_SIZE);
    let unique_cnt = engine
        .act_arena
        .u32_slice_at(act_off::UNIQUE_MOE_COUNT as usize, 1)[0];
    let (cos_moe, err_moe) = cosine_similarity(&neon_moe_out, mtl_moe_out);
    let (l0_gt, l0_ut, l0_dt) = (
        GgmlType::from_u32(l0_meta.gate_type).unwrap(),
        GgmlType::from_u32(l0_meta.up_type).unwrap(),
        GgmlType::from_u32(l0_meta.down_type).unwrap(),
    );
    println!(
        "  [2] V2 GPU-Routed Unique-Expert MoE (32 tasks -> {} unique experts, {:?}/{:?}/{:?}): CPU = {:.2} ms | Metal GPU = {:.2} ms (HW {:.2} ms, {:.1}x faster!) | cos = {:.7} | max_err = {:.5}",
        unique_cnt,
        l0_gt,
        l0_ut,
        l0_dt,
        neon_moe_ms,
        mtl_moe_ms,
        moe_hw_ms,
        neon_moe_ms / mtl_moe_ms,
        cos_moe,
        err_moe
    );

    // Test 3: FlashAttention-4 QSA (`16` Q heads, `2` KV heads, `INT8 Group-64` @ 1,024 ctx in `context_arena`, K=4)
    let ctx_len = 1024usize;
    let mut cpu_k_vec = vec![Int8Group64Head256::zero(); ctx_len * 2];
    let mut cpu_v_vec = vec![Int8Group64Head256::zero(); ctx_len * 2];
    let (k_off0, v_off0, _, _, _, _) = engine.qsa_context_offsets(0);
    let cell_sz = core::mem::size_of::<[Int8Group64Head256; QSA_KV_HEADS]>();
    for p in 0..ctx_len {
        let mut kf = [0.0f32; 512];
        let mut vf = [0.0f32; 512];
        for i in 0..512 {
            kf[i] = (((p * 131 + i * 17) % 251) as f32 - 125.0) * 0.01;
            vf[i] = (((p * 73 + i * 29) % 251) as f32 - 125.0) * 0.01;
        }
        cpu_k_vec[p * 2] = Int8Group64Head256::quantize_from_f32(&kf[0..256]);
        cpu_k_vec[p * 2 + 1] = Int8Group64Head256::quantize_from_f32(&kf[256..512]);
        cpu_v_vec[p * 2] = Int8Group64Head256::quantize_from_f32(&vf[0..256]);
        cpu_v_vec[p * 2 + 1] = Int8Group64Head256::quantize_from_f32(&vf[256..512]);
        let pair_k = [cpu_k_vec[p * 2], cpu_k_vec[p * 2 + 1]];
        let pair_v = [cpu_v_vec[p * 2], cpu_v_vec[p * 2 + 1]];
        unsafe {
            core::ptr::copy_nonoverlapping(
                pair_k.as_ptr() as *const u8,
                engine.context_arena.as_mut_ptr().add(k_off0 + p * cell_sz),
                cell_sz,
            );
            core::ptr::copy_nonoverlapping(
                pair_v.as_ptr() as *const u8,
                engine.context_arena.as_mut_ptr().add(v_off0 + p * cell_sz),
                cell_sz,
            );
        }
    }
    let sel_positions: Vec<usize> = (0..ctx_len).collect();
    let sel_i32: Vec<i32> = (0..ctx_len as i32).collect();
    let mut q_test = vec![0.0f32; 4 * 4096];
    for (i, v) in q_test.iter_mut().enumerate() {
        *v = (((i * 19 + 7) % 199) as f32 - 99.0) * 0.01;
    }
    engine
        .act_arena
        .f32_mut_slice_at(act_off::QSA_Q_ROPED as usize, 4 * 4096)
        .copy_from_slice(&q_test);
    engine
        .act_arena
        .f32_mut_slice_at(act_off::QSA_GATE as usize, 4 * 4096)
        .fill(50.0);
    for b in 0..4 {
        engine
            .act_arena
            .u32_mut_slice_at(act_off::QSA_SEL_CNT as usize, 4)[b] = ctx_len as u32;
        engine
            .act_arena
            .i32_mut_slice_at(act_off::QSA_SEL_IDX as usize + b * 2048 * 4, ctx_len)
            .copy_from_slice(&sel_i32);
    }

    let mut neon_fa4_out = vec![0.0f32; 4 * 4096];
    let t_neon_fa4 = Instant::now();
    for b in 0..4 {
        for kvh in 0..2 {
            let q_grp = &q_test[b * 4096 + kvh * 2048..b * 4096 + (kvh + 1) * 2048];
            let o_grp = &mut neon_fa4_out[b * 4096 + kvh * 2048..b * 4096 + (kvh + 1) * 2048];
            flash_attention4_qsa_int8_gqa_neon(
                q_grp,
                &cpu_k_vec,
                &cpu_v_vec,
                kvh,
                2,
                &sel_positions,
                o_grp,
            );
        }
    }
    let neon_fa4_ms = t_neon_fa4.elapsed().as_secs_f64() * 1000.0;

    let fa4_p = Fa4QsaParams {
        q_byte_offset: act_off::QSA_Q_ROPED,
        gate_byte_offset: act_off::QSA_GATE,
        sel_idx_byte_offset: act_off::QSA_SEL_IDX,
        sel_cnt_byte_offset: act_off::QSA_SEL_CNT,
        out_byte_offset: act_off::QSA_GATED_OUT,
        max_sel: 2048,
        n_batch: 4,
        kq_scale_log2: (1.0f32 / 16.0f32) * LOG2_E,
    };
    engine.metal.begin_batch();
    engine.metal.encode_fa4_qsa(
        &engine.act_arena,
        &engine.context_arena,
        engine.kv_slab.cold_kv_arena(),
        k_off0,
        v_off0,
        &fa4_p,
    );
    engine.metal.commit_and_wait();

    let t_mtl_fa4 = Instant::now();
    engine.metal.begin_batch();
    engine.metal.encode_fa4_qsa(
        &engine.act_arena,
        &engine.context_arena,
        engine.kv_slab.cold_kv_arena(),
        k_off0,
        v_off0,
        &fa4_p,
    );
    let fa4_hw_ms = engine.metal.commit_and_wait();
    let mtl_fa4_ms = t_mtl_fa4.elapsed().as_secs_f64() * 1000.0;

    let mtl_fa4_out = engine
        .act_arena
        .f32_slice_at(act_off::QSA_GATED_OUT as usize, 4 * 4096);
    let (cos_fa4, err_fa4) = cosine_similarity(&neon_fa4_out, mtl_fa4_out);
    println!(
        "  [3] FlashAttention-4 QSA (16Q:2KV, INT8 Group-64 @ 1024 ctx, K=4): NEON = {:.3} ms | Metal GPU = {:.3} ms (HW {:.3} ms, {:.2}x faster!) | cos = {:.7} | max_err = {:.5}",
        neon_fa4_ms,
        mtl_fa4_ms,
        fa4_hw_ms,
        neon_fa4_ms / mtl_fa4_ms,
        cos_fa4,
        err_fa4
    );

    // Test 3b: Phase C12 Hardware `simdgroup_matrix` GQA-8 Fused FA4 (`n_batch = 16`, `1024 ctx`) vs CPU NEON reference!
    {
        let b16 = 16usize;
        let q_bytes = b16 * 4096 * 4;
        let g_bytes = b16 * 4096 * 4;
        let sel_idx_bytes = b16 * 2048 * 4;
        let sel_cnt_bytes = b16 * 4;
        let out_bytes = b16 * 4096 * 4;
        let q_off = 0u32;
        let g_off = q_off + q_bytes as u32;
        let si_off = g_off + g_bytes as u32;
        let sc_off = si_off + sel_idx_bytes as u32;
        let o_off = ((sc_off + sel_cnt_bytes as u32) + 255) & !255;
        let mut fa4_g8_arena = SharedMetalArena::new(&engine.metal, o_off as usize + out_bytes);
        let mut q16 = vec![0.0f32; b16 * 4096];
        for (i, v) in q16.iter_mut().enumerate() {
            *v = (((i * 23 + 11) % 211) as f32 - 105.0) * 0.012;
        }
        fa4_g8_arena
            .f32_mut_slice_at(q_off as usize, b16 * 4096)
            .copy_from_slice(&q16);
        fa4_g8_arena
            .f32_mut_slice_at(g_off as usize, b16 * 4096)
            .fill(50.0);
        for b in 0..b16 {
            fa4_g8_arena.u32_mut_slice_at(sc_off as usize, b16)[b] = ctx_len as u32;
            fa4_g8_arena
                .i32_mut_slice_at(si_off as usize + b * 2048 * 4, ctx_len)
                .copy_from_slice(&sel_i32);
        }
        let mut neon16 = vec![0.0f32; b16 * 4096];
        for b in 0..b16 {
            for kvh in 0..2 {
                flash_attention4_qsa_int8_gqa_neon(
                    &q16[b * 4096 + kvh * 2048..b * 4096 + (kvh + 1) * 2048],
                    &cpu_k_vec,
                    &cpu_v_vec,
                    kvh,
                    2,
                    &sel_positions,
                    &mut neon16[b * 4096 + kvh * 2048..b * 4096 + (kvh + 1) * 2048],
                );
            }
        }
        let p16 = Fa4QsaParams {
            q_byte_offset: q_off,
            gate_byte_offset: g_off,
            sel_idx_byte_offset: si_off,
            sel_cnt_byte_offset: sc_off,
            out_byte_offset: o_off,
            max_sel: 2048,
            n_batch: b16 as u32,
            kq_scale_log2: (1.0f32 / 16.0f32) * LOG2_E,
        };
        engine.metal.begin_batch();
        engine.metal.encode_fa4_qsa(
            &fa4_g8_arena,
            &engine.context_arena,
            engine.kv_slab.cold_kv_arena(),
            k_off0,
            v_off0,
            &p16,
        );
        let g8_hw_ms = engine.metal.commit_and_wait();
        let mtl16 = fa4_g8_arena.f32_slice_at(o_off as usize, b16 * 4096);
        let (cos_g8, err_g8) = cosine_similarity(&neon16, mtl16);
        println!(
            "  [3b] C12 Hardware simdgroup_matrix GQA-8 FA4 (K=16 @ 1024 ctx): HW = {:.3} ms | cos = {:.7} | max_err = {:.5}",
            g8_hw_ms, cos_g8, err_g8
        );
        assert!(
            cos_g8 > 0.9995,
            "GQA-8 FA4 simdgroup_matrix parity failed: cos={cos_g8}, max_err={err_g8}"
        );
    }

    // Test 3c: Phase C12 128-Tok Shared-Decode Steel QGEMM (`n_batch = 132`, crossing 128+4 boundary!) vs 1-tok QGEMM!
    {
        let n_in = HIDDEN_SIZE;
        let n_out = 256usize;
        let nb = 132usize;
        let wt = engine.layers[0].router_inp;
        let x_bytes = nb * n_in * 4;
        let y_bytes = nb * n_out * 4;
        let mut qa = SharedMetalArena::new(&engine.metal, x_bytes + y_bytes * 2 + 1024);
        let x_off = 0u32;
        let y_steel_off = ((x_bytes + 255) & !255) as u32;
        let y_ref_off = (((y_steel_off as usize) + y_bytes + 255) & !255) as u32;
        let mut x_data = vec![0.0f32; nb * n_in];
        for (i, v) in x_data.iter_mut().enumerate() {
            *v = (((i * 37 + 13) % 199) as f32 - 99.0) * 0.01;
        }
        qa.f32_mut_slice_at(x_off as usize, nb * n_in)
            .copy_from_slice(&x_data);
        engine.metal.begin_batch();
        engine.metal.encode_qgemm(
            &engine.core_arena,
            &qa,
            &QGemmParams {
                w_byte_offset: wt.offset,
                x_byte_offset: x_off,
                y_byte_offset: y_steel_off,
                ggml_type: wt.ggml_type as u32,
                n_in: n_in as u32,
                n_out: n_out as u32,
                n_batch: nb as u32,
                accumulate: 0,
                alpha: 1.0,
                miss_info_byte_offset: 0,
                pad0: 0,
            },
        );
        for t in 0..nb {
            engine.metal.encode_qgemm(
                &engine.core_arena,
                &qa,
                &QGemmParams {
                    w_byte_offset: wt.offset,
                    x_byte_offset: x_off + (t * n_in * 4) as u32,
                    y_byte_offset: y_ref_off + (t * n_out * 4) as u32,
                    ggml_type: wt.ggml_type as u32,
                    n_in: n_in as u32,
                    n_out: n_out as u32,
                    n_batch: 1,
                    accumulate: 0,
                    alpha: 1.0,
                    miss_info_byte_offset: 0,
                    pad0: 0,
                },
            );
        }
        let _ = engine.metal.commit_and_wait();
        let y_s = qa.f32_slice_at(y_steel_off as usize, nb * n_out);
        let y_r = qa.f32_slice_at(y_ref_off as usize, nb * n_out);
        let (cos_st, err_st) = cosine_similarity(y_r, y_s);
        println!(
            "  [3c] C12 128-Tok Shared-Decode Steel QGEMM (K=132=128+4, {:?}): cos = {:.7} | max_err = {:.5}",
            wt.ggml_type, cos_st, err_st
        );
        assert!(
            cos_st > 0.9999,
            "128-Tok Steel QGEMM parity failed: cos={cos_st}, max_err={err_st}"
        );
    }

    // Test 3d: Phase C12 Macro-MoE (`qwen4_moe_macro_gate_up_simd8x8` + `down_simd8x8` + 32-Bank SRAM IQ-LUT)
    // across ALL distinct quant layers (covering IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, Q4_K, Q6_K) at `cnt = 100` (> 64 Pass A+B)!
    {
        let mut seen_tuples: Vec<(u32, u32, u32)> = Vec::new();
        let mut test_layers: Vec<usize> = Vec::new();
        for il in 0..engine.expert_cache.hdr.num_layers {
            let lm = engine.expert_cache.hdr.layers[il];
            let key = (lm.gate_type, lm.up_type, lm.down_type);
            if !seen_tuples.contains(&key) {
                seen_tuples.push(key);
                test_layers.push(il);
            }
        }
        let nb = 100usize; // Exercises 128-tok Shared-Decode Pass A (64) + Pass B (36)!
        let mut x_data = vec![0.0f32; nb * HIDDEN_SIZE];
        for (i, v) in x_data.iter_mut().enumerate() {
            *v = (((i * 29 + 17) % 197) as f32 - 98.0) * 0.01;
        }
        let x_bytes = nb * HIDDEN_SIZE * 4;
        let inter_bytes = nb * INTER_SIZE * 2;
        let pair_out_bytes = nb * HIDDEN_SIZE * 2;
        let y_bytes = nb * HIDDEN_SIZE * 4;
        let desc_bytes = core::mem::size_of::<PrefillMoeExpertDesc>();
        let pairs_bytes = nb * core::mem::size_of::<PrefillMoePair>();
        let tpi_bytes = nb * 8 * 4;
        let mut off = 0usize;
        let x_off = off as u32;
        off = (off + x_bytes + 255) & !255;
        let inter_off = off as u32;
        off = (off + inter_bytes + 255) & !255;
        let po_off = off as u32;
        off = (off + pair_out_bytes + 255) & !255;
        let y_off = off as u32;
        off = (off + y_bytes + 255) & !255;
        let d_off = off as u32;
        off = (off + desc_bytes + 255) & !255;
        let p_off = off as u32;
        off = (off + pairs_bytes + 255) & !255;
        let tpi_off = off as u32;
        off = (off + tpi_bytes + 255) & !255;
        let mut ma = SharedMetalArena::new(&engine.metal, off + 1024);
        ma.f32_mut_slice_at(x_off as usize, nb * HIDDEN_SIZE)
            .copy_from_slice(&x_data);
        let mut worst_cos = 1.0f64;
        let mut worst_err = 0.0f32;
        let mut worst_desc = String::new();

        for &il in &test_layers {
            let lm = engine.expert_cache.hdr.layers[il];
            let smap = engine.expert_cache.ensure_layer_experts(il, &[0]);
            let slot_off = smap[&0];
            unsafe {
                let d_ptr = ma.as_mut_ptr().add(d_off as usize) as *mut PrefillMoeExpertDesc;
                *d_ptr = PrefillMoeExpertDesc {
                    slot_byte_offset: slot_off,
                    pair_offset: 0,
                    pair_count: nb as u32,
                };
                let p_ptr = ma.as_mut_ptr().add(p_off as usize) as *mut PrefillMoePair;
                for t in 0..nb {
                    *p_ptr.add(t) = PrefillMoePair {
                        tok_idx: t as u32,
                        weight: 0.25 + 0.005 * (t as f32),
                    };
                }
                let tpi_ptr = ma.as_mut_ptr().add(tpi_off as usize) as *mut i32;
                for t in 0..nb {
                    *tpi_ptr.add(t * 8) = t as i32;
                    for k in 1..8 {
                        *tpi_ptr.add(t * 8 + k) = -1;
                    }
                }
            }
            ma.f32_mut_slice_at(y_off as usize, nb * HIDDEN_SIZE)
                .fill(0.0);
            engine.metal.begin_batch();
            engine.metal.encode_macro_moe(
                engine.expert_cache.arena_for_layer(il),
                &ma,
                &MacroMoeParams {
                    x_byte_offset: x_off,
                    inter_half_byte_offset: inter_off,
                    pair_out_half_byte_offset: po_off,
                    y_byte_offset: y_off,
                    descs_byte_offset: d_off,
                    pairs_byte_offset: p_off,
                    tok_pair_idx_byte_offset: tpi_off,
                    num_active_experts: 1,
                    hidden_size: HIDDEN_SIZE as u32,
                    inter_size: INTER_SIZE as u32,
                    gate_bytes: lm.gate_bytes,
                    up_bytes: lm.up_bytes,
                    down_bytes: lm.down_bytes,
                    gate_type: lm.gate_type,
                    up_type: lm.up_type,
                    down_type: lm.down_type,
                    n_batch: nb as u32,
                    flags: 0, // FP32 acc, convert X -> half inside Stage 0
                },
            );
            let _ = engine.metal.commit_and_wait();
            let gpu_y = ma.f32_slice_at(y_off as usize, nb * HIDDEN_SIZE);

            // Spot-check tokens `[0, 31, 63, 64, 80, 99]` (covering Pass A + Pass B boundary!) against CPU NEON
            let blob = engine
                .expert_cache
                .arena_for_layer(il)
                .slice_at(slot_off as usize, lm.raw_expert_bytes as usize);
            let gt = GgmlType::from_u32(lm.gate_type).unwrap();
            let ut = GgmlType::from_u32(lm.up_type).unwrap();
            let dt = GgmlType::from_u32(lm.down_type).unwrap();
            let mut cpu_cat = Vec::new();
            let mut gpu_cat = Vec::new();
            for &t in &[0usize, 31, 63, 64, 80, 99] {
                let xt = &x_data[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE];
                let mut xq = vec![
                    ActQ8Block {
                        d: 0.0,
                        sum_q: 0,
                        qs: [0; 32]
                    };
                    HIDDEN_SIZE / 32
                ];
                quantize_row_q8(xt, &mut xq);
                let mut cpu_out = vec![0.0f32; HIDDEN_SIZE];
                let w = 0.25 + 0.005 * (t as f32);
                execute_swiglu_expert_grouped_neon(
                    blob,
                    gt,
                    ut,
                    dt,
                    HIDDEN_SIZE,
                    INTER_SIZE,
                    &[xt],
                    &[xq.as_slice()],
                    &[w],
                    &mut [cpu_out.as_mut_slice()],
                );
                cpu_cat.extend_from_slice(&cpu_out);
                gpu_cat.extend_from_slice(&gpu_y[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE]);
            }
            let (cos_m, err_m) = cosine_similarity(&cpu_cat, &gpu_cat);
            if cos_m < worst_cos {
                worst_cos = cos_m;
                worst_err = err_m;
                worst_desc = format!("L{il:02} ({gt:?}/{ut:?}/{dt:?})");
            }
            assert!(
                cos_m > 0.999,
                "Macro-MoE SRAM LUT parity failed on L{il} ({gt:?}/{ut:?}/{dt:?}): cos={cos_m}, max_err={err_m}"
            );
        }
        println!(
            "  [3d] C12 Macro-MoE 128-Tok + 32-Bank SRAM LUT ({} quant combos, cnt=100 Pass A+B): worst {} cos = {:.7} | max_err = {:.5}",
            test_layers.len(), worst_desc, worst_cos, worst_err
        );
    }

    // Test 4: NEON `V_INT8 <-> V_INT4` Packing Accuracy + `16 KB` `F_NOCACHE` KV Slab Round-Trip!
    {
        let mut src_v8 = vec![0u8; KV_PAGE_K_BYTES];
        let mut packed_v4 = vec![0u8; KV_PAGE_V4_BYTES];
        let mut unpacked_v8 = vec![0u8; KV_PAGE_K_BYTES];
        let mut orig_f = Vec::with_capacity(KV_PAGE_TOKENS * QSA_KV_HEADS * QSA_HEAD_DIM);
        let mut rt_f = Vec::with_capacity(KV_PAGE_TOKENS * QSA_KV_HEADS * QSA_HEAD_DIM);
        for cell_i in 0..(KV_PAGE_TOKENS * QSA_KV_HEADS) {
            let mut vf = [0.0f32; 256];
            for d in 0..256 {
                vf[d] = (((cell_i * 97 + d * 31) % 251) as f32 - 125.0) * 0.015;
            }
            let c8 = Int8Group64Head256::quantize_from_f32(&vf);
            let base = cell_i * 272;
            unsafe {
                core::ptr::copy_nonoverlapping(
                    (&c8 as *const Int8Group64Head256) as *const u8,
                    src_v8.as_mut_ptr().add(base),
                    272,
                );
            }
            for g in 0..4 {
                for j in 0..64 {
                    orig_f.push((c8.qs[g * 64 + j] as f32) * c8.scales[g]);
                }
            }
        }
        let t_p4 = Instant::now();
        pack_v_int8_to_int4_neon(&src_v8, &mut packed_v4);
        let pack_us = t_p4.elapsed().as_secs_f64() * 1e6;
        let t_u4 = Instant::now();
        unpack_v_int4_to_int8_neon(&packed_v4, &mut unpacked_v8);
        let unpack_us = t_u4.elapsed().as_secs_f64() * 1e6;

        for cell_i in 0..(KV_PAGE_TOKENS * QSA_KV_HEADS) {
            let base = cell_i * 272;
            let mut c8 = Int8Group64Head256::zero();
            unsafe {
                core::ptr::copy_nonoverlapping(
                    unpacked_v8.as_ptr().add(base),
                    (&mut c8 as *mut Int8Group64Head256) as *mut u8,
                    272,
                );
            }
            for g in 0..4 {
                for j in 0..64 {
                    rt_f.push((c8.qs[g * 64 + j] as f32) * c8.scales[g]);
                }
            }
        }
        let (cos_v4, err_v4) = cosine_similarity(&orig_f, &rt_f);
        println!(
            "  [4] KV Slab NEON `V_INT8 <-> V_INT4` (16-tok 16KB Page): Pack = {:.1} us | Unpack = {:.1} us | cos = {:.6} | max_err = {:.4}",
            pack_us, unpack_us, cos_v4, err_v4
        );
    }

    // Test 5: Chunkwise WY (`C = 32`) GDN Prefill vs Serial Reference (`n_batch = 64, 256, 77` + non-zero `s_ring` state)
    if let SublayerKind::Gdn(gdn0) = engine.layers[0].sublayer {
        let (s_off, _) = engine.gdn_ring_offsets(0);
        let ml = MacroActLayout::build(256, engine.allocated_logical_blocks);
        let mut tmp_act = SharedMetalArena::new(&engine.metal, ml.total_bytes);

        let mut base_q = vec![0.0f32; 256 * GDN_K_HEADS * GDN_HEAD_DIM];
        let mut base_k = vec![0.0f32; 256 * GDN_K_HEADS * GDN_HEAD_DIM];
        let mut base_v = vec![0.0f32; 256 * GDN_V_HEADS * GDN_HEAD_DIM];
        let mut base_dec = vec![0.0f32; 256 * GDN_V_HEADS];
        let mut base_bet = vec![0.0f32; 256 * GDN_V_HEADS];
        for t in 0..256 {
            for kh in 0..GDN_K_HEADS {
                let off = (t * GDN_K_HEADS + kh) * GDN_HEAD_DIM;
                let mut sq = 0.0f32;
                let mut sk = 0.0f32;
                for d in 0..GDN_HEAD_DIM {
                    let qv = ((((t * 37 + kh * 19 + d * 13) % 251) as f32) - 125.0) * 0.01;
                    let kv = ((((t * 53 + kh * 29 + d * 11) % 251) as f32) - 125.0) * 0.01;
                    base_q[off + d] = qv;
                    base_k[off + d] = kv;
                    sq += qv * qv;
                    sk += kv * kv;
                }
                let inv_q = 1.0f32 / (sq + 1e-6).sqrt();
                let inv_k = 1.0f32 / (sk + 1e-6).sqrt();
                for d in 0..GDN_HEAD_DIM {
                    base_q[off + d] *= inv_q;
                    base_k[off + d] *= inv_k;
                }
            }
            for vh in 0..GDN_V_HEADS {
                let off = (t * GDN_V_HEADS + vh) * GDN_HEAD_DIM;
                for d in 0..GDN_HEAD_DIM {
                    base_v[off + d] =
                        ((((t * 43 + vh * 23 + d * 17) % 251) as f32) - 125.0) * 0.012;
                }
                base_dec[t * GDN_V_HEADS + vh] = 0.86 + (((t * 17 + vh * 7) % 100) as f32) * 0.0012;
                base_bet[t * GDN_V_HEADS + vh] =
                    0.06 + (((t * 29 + vh * 11) % 100) as f32) * 0.0028;
            }
        }
        tmp_act
            .f32_mut_slice_at(ml.gdn_q_l2.offset() as usize, base_q.len())
            .copy_from_slice(&base_q);
        tmp_act
            .f32_mut_slice_at(ml.gdn_k_l2.offset() as usize, base_k.len())
            .copy_from_slice(&base_k);
        tmp_act
            .f32_mut_slice_at(ml.gdn_v.offset() as usize, base_v.len())
            .copy_from_slice(&base_v);
        tmp_act
            .f32_mut_slice_at(ml.gdn_z.offset() as usize, 256 * 4096)
            .fill(1.0);
        tmp_act
            .f32_mut_slice_at(ml.gdn_decay.offset() as usize, base_dec.len())
            .copy_from_slice(&base_dec);
        tmp_act
            .f32_mut_slice_at(ml.gdn_beta.offset() as usize, base_bet.len())
            .copy_from_slice(&base_bet);

        for &nb in &[64usize, 256usize, 77usize] {
            let base_slot = if nb == 77 { 1u32 } else { 0u32 };
            let final_slot = ((base_slot as usize) + nb) % RING_SLOTS;
            let init_off = s_off + (base_slot as usize) * GDN_STATE_SLOT_BYTES;
            let final_off = s_off + final_slot * GDN_STATE_SLOT_BYTES;

            let mut init_s = vec![0u16; GDN_STATE_ELEMENTS];
            if base_slot != 0 {
                // Non-zero initial state (`0x3400`..`0xBC00` bounded FP16) tests `s_ring` transpose load + decay carry!
                for (i, v) in init_s.iter_mut().enumerate() {
                    let sign = if (i & 1) != 0 { 0x8000u16 } else { 0u16 };
                    let mant = ((i * 37 + 13) & 0x3FF) as u16;
                    *v = sign | (0x3400u16 + (mant >> 1));
                }
            }

            let serial_p = GdnParams {
                q_byte_offset: ml.gdn_q_l2.offset(),
                k_byte_offset: ml.gdn_k_l2.offset(),
                v_byte_offset: ml.gdn_v.offset(),
                decay_byte_offset: ml.gdn_decay.offset(),
                beta_byte_offset: ml.gdn_beta.offset(),
                z_byte_offset: ml.gdn_z.offset(),
                raw_out_byte_offset: ml.gdn_raw_out.offset(),
                gated_out_byte_offset: ml.gdn_gated_out.offset(),
                ssm_norm_core_offset: gdn0.ssm_norm.offset,
                n_batch: nb as u32,
                base_slot,
                ring_slots: RING_SLOTS as u32,
                parent_packed: 0xFFFF_FFFE,
                wy_a_inv_byte_offset: 0,
                wy_w_byte_offset: 0,
                wy_u_byte_offset: 0,
                pad0: 0,
            };
            let wy_p = GdnParams {
                wy_a_inv_byte_offset: ml.gdn_wy_a_inv.offset(),
                wy_w_byte_offset: ml.gdn_wy_w.offset(),
                wy_u_byte_offset: ml.gdn_wy_u.offset(),
                pad0: 1,
                ..serial_p
            };

            engine
                .context_arena
                .u16_mut_slice_at(init_off, GDN_STATE_ELEMENTS)
                .copy_from_slice(&init_s);
            engine.metal.begin_batch();
            engine.metal.encode_gdn_recurrence(
                &engine.core_arena,
                &tmp_act,
                &engine.context_arena,
                s_off,
                &serial_p,
            );
            engine.metal.commit_and_wait();
            let ref_out = tmp_act
                .f32_slice_at(ml.gdn_raw_out.offset() as usize, nb * 4096)
                .to_vec();
            let ref_state: Vec<f32> = engine
                .context_arena
                .u16_slice_at(final_off, GDN_STATE_ELEMENTS)
                .iter()
                .map(|&b| f16_to_f32(b))
                .collect();

            engine
                .context_arena
                .u16_mut_slice_at(init_off, GDN_STATE_ELEMENTS)
                .copy_from_slice(&init_s);
            engine.metal.begin_batch();
            engine.metal.encode_gdn_recurrence(
                &engine.core_arena,
                &tmp_act,
                &engine.context_arena,
                s_off,
                &wy_p,
            );
            engine.metal.commit_and_wait();
            let wy_out = tmp_act
                .f32_slice_at(ml.gdn_raw_out.offset() as usize, nb * 4096)
                .to_vec();
            let wy_state: Vec<f32> = engine
                .context_arena
                .u16_slice_at(final_off, GDN_STATE_ELEMENTS)
                .iter()
                .map(|&b| f16_to_f32(b))
                .collect();

            let (cos_out, err_out) = cosine_similarity(&ref_out, &wy_out);
            let (cos_st, err_st) = cosine_similarity(&ref_state, &wy_state);
            assert!(
                cos_out >= 0.99995 && err_out < 2e-3,
                "Chunkwise WY raw_out parity failed (nb={nb}): cos={cos_out}, max_err={err_out}"
            );
            assert!(
                cos_st >= 0.99995 && err_st < 2e-3,
                "Chunkwise WY s_ring[final_slot] parity failed (nb={nb}): cos={cos_st}, max_err={err_st}"
            );

            if nb == 64 || nb == 256 {
                let mut serial_hw = f64::INFINITY;
                let mut wy_hw = f64::INFINITY;
                for _ in 0..5 {
                    engine.metal.begin_batch();
                    engine.metal.encode_gdn_recurrence(
                        &engine.core_arena,
                        &tmp_act,
                        &engine.context_arena,
                        s_off,
                        &serial_p,
                    );
                    engine.metal.commit_and_wait();
                    engine.metal.begin_batch();
                    engine.metal.encode_gdn_recurrence(
                        &engine.core_arena,
                        &tmp_act,
                        &engine.context_arena,
                        s_off,
                        &wy_p,
                    );
                    engine.metal.commit_and_wait();
                }
                for _ in 0..5 {
                    engine.metal.begin_batch();
                    engine.metal.encode_gdn_recurrence(
                        &engine.core_arena,
                        &tmp_act,
                        &engine.context_arena,
                        s_off,
                        &serial_p,
                    );
                    let hs = engine.metal.commit_and_wait();
                    if hs > 0.001 && hs < serial_hw {
                        serial_hw = hs;
                    }
                    engine.metal.begin_batch();
                    engine.metal.encode_gdn_recurrence(
                        &engine.core_arena,
                        &tmp_act,
                        &engine.context_arena,
                        s_off,
                        &wy_p,
                    );
                    let hw = engine.metal.commit_and_wait();
                    if hw > 0.001 && hw < wy_hw {
                        wy_hw = hw;
                    }
                }
                println!(
                    "  [5] GDN Chunkwise WY C=32 (nb={nb}): out cos={:.7} (err={:.5}) | s_ring cos={:.7} (err={:.5}) | HW {:.3} ms vs rec_prefill {:.3} ms ({:.2}x faster)",
                    cos_out, err_out, cos_st, err_st, wy_hw, serial_hw, serial_hw / wy_hw.max(1e-6)
                );
            } else {
                println!(
                    "  [5] GDN Chunkwise WY C=32 (nb={nb}, init_slot={base_slot}): out cos={:.7} (err={:.5}) | s_ring cos={:.7} (err={:.5})",
                    cos_out, err_out, cos_st, err_st
                );
            }
        }
        engine.reset_state();
    }

    // Test 6: Indirect MoE Dispatch Edge Cases (`unique_cnt == 0` and partial resident subset)
    {
        let mut tmp_tbl = SharedMetalArena::new(&engine.metal, NUM_EXPERTS * 8);
        tmp_tbl.u64_mut_slice_at(0, NUM_EXPERTS).fill(u64::MAX);
        engine
            .act_arena
            .f32_mut_slice_at(act_off::ROUTER_LOGITS as usize, 4 * NUM_EXPERTS)
            .copy_from_slice(&router_logits);
        engine
            .act_arena
            .f32_mut_slice_at(act_off::FFN_OUT as usize, 4 * HIDDEN_SIZE)
            .fill(1.25);
        engine.clear_cluster_miss_info();

        let r_edge = GpuRouterParams {
            logits_byte_offset: act_off::ROUTER_LOGITS,
            unique_tasks_byte_offset: act_off::UNIQUE_MOE_TASKS,
            unique_count_byte_offset: act_off::UNIQUE_MOE_COUNT,
            miss_info_byte_offset: act_off::CLUSTER_MISS_INFO,
            layer_idx: 0,
            table_base_idx: 0,
            mandatory_k: 4,
            n_batch: 4,
            check_miss: 1,
            min_gate_mass: 0.0,
            inter_size: INTER_SIZE as u32,
        };
        engine.metal.begin_batch();
        engine.metal.encode_gpu_routed_moe(
            engine.expert_cache.arena_for_layer(0),
            &engine.act_arena,
            &tmp_tbl,
            &r_edge,
            &u_moe_params,
        );
        engine.metal.commit_and_wait();

        let cnt_words = engine
            .act_arena
            .u32_slice_at(act_off::UNIQUE_MOE_COUNT as usize, 8);
        assert_eq!(
            cnt_words[0], 0,
            "Expected unique_cnt == 0 on all-miss table"
        );
        assert_eq!(cnt_words[5], 0, "Expected indirect dispatch Y == 0");
        assert!(
            engine
                .act_arena
                .f32_slice_at(act_off::FFN_OUT as usize, 4 * HIDDEN_SIZE)
                .iter()
                .all(|&v| v == 1.25),
            "Indirect MoE modified FFN_OUT when unique_cnt == 0"
        );

        // Partial resident (`even` experts resident, `odd` missing -> exact `check_miss=0` Wiener-MMSE parity)
        for eid in (0..16).step_by(2) {
            tmp_tbl.u64_mut_slice_at(0, NUM_EXPERTS)[eid] = slot_map[&eid];
        }
        let mut cpu_part = vec![0.0f32; 4 * HIDDEN_SIZE];
        for t in 0..4 {
            let mut raw_l = [0.0f32; 8];
            for k_i in 0..8 {
                raw_l[k_i] = 2.0 - (k_i as f32) * 0.15;
            }
            let max_l = raw_l[0];
            let sum8: f32 = raw_l.iter().map(|v| (v - max_l).exp()).sum();
            let mut kept_mass = 0.0f32;
            let mut kept_sq = 0.0f32;
            for k_i in 0..8 {
                let eid = (t * 2 + k_i) % 16;
                if eid % 2 == 0 {
                    let p = (raw_l[k_i] - max_l).exp() / sum8;
                    kept_mass += p;
                    kept_sq += p * p;
                }
            }
            let one_minus_m = 1.0f32 - kept_mass;
            let num = 0.86f32 * kept_sq + 0.14f32 * kept_mass;
            let den = 0.86f32 * kept_sq
                + 0.14f32 * (kept_mass * kept_mass)
                + 0.018f32 * (one_minus_m * one_minus_m);
            let alpha_mmse = (num / den.max(1e-12)).min(2.15f32);
            for k_i in 0..8 {
                let eid = (t * 2 + k_i) % 16;
                if eid % 2 == 0 {
                    let w = ((raw_l[k_i] - max_l).exp() / sum8) * alpha_mmse;
                    let blob = engine
                        .expert_cache
                        .arena_for_layer(0)
                        .slice_at(slot_map[&eid] as usize, l0_meta.raw_expert_bytes as usize);
                    let out_sl = &mut cpu_part[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE];
                    execute_swiglu_expert_grouped_neon(
                        blob,
                        GgmlType::from_u32(l0_meta.gate_type).unwrap(),
                        GgmlType::from_u32(l0_meta.up_type).unwrap(),
                        GgmlType::from_u32(l0_meta.down_type).unwrap(),
                        HIDDEN_SIZE,
                        INTER_SIZE,
                        &[xf_refs[t]],
                        &[xq_refs[t]],
                        &[w],
                        &mut [out_sl],
                    );
                }
            }
        }
        engine
            .act_arena
            .f32_mut_slice_at(act_off::FFN_OUT as usize, 4 * HIDDEN_SIZE)
            .fill(0.0);
        engine.clear_cluster_miss_info();
        let r_part = GpuRouterParams {
            mandatory_k: 8,
            check_miss: 0,
            ..r_edge
        };
        engine.metal.begin_batch();
        engine.metal.encode_gpu_routed_moe(
            engine.expert_cache.arena_for_layer(0),
            &engine.act_arena,
            &tmp_tbl,
            &r_part,
            &u_moe_params,
        );
        engine.metal.commit_and_wait();
        let part_cnt = engine
            .act_arena
            .u32_slice_at(act_off::UNIQUE_MOE_COUNT as usize, 8);
        assert_eq!(part_cnt[0], 7);
        assert_eq!(part_cnt[5], 7);
        let gpu_part = engine
            .act_arena
            .f32_slice_at(act_off::FFN_OUT as usize, 4 * HIDDEN_SIZE);
        let (cos_part, err_part) = cosine_similarity(&cpu_part, gpu_part);
        assert!(
            cos_part >= 0.9999 && err_part < 1e-3,
            "Indirect MoE partial resident parity failed: cos={cos_part}, max_err={err_part}"
        );
        println!(
            "  [6] Indirect MoE Edge Cases: cnt=0 (FFN untouched) & partial-resident (7 unique): cos = {:.7} | max_err = {:.5}",
            cos_part, err_part
        );
        engine.clear_cluster_miss_info();
    }
    println!("================================================================================\n");
    Ok(())
}
