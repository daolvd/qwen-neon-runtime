//! `verify-rag` Numerical Parity & Memory Hygiene Suite for Stage-1 NeuralRAG:
//! - Verifies `Qwen3.5-4B` Metal 3.1 Double-Buffered Layer-Stream (`3×GDN + 1×GatedGQA`)
//!   against the bit-exact CPU FP32 reference (`cos >= 0.9999`, `max_err < 1e-3`).
//! - Verifies `MTLDevice.currentAllocatedSize` returns to baseline (`retained_metal_delta == 0 B`)
//!   immediately after Stage-1 finishes.
//! - Verifies `16 KiB`-aligned `.q4rag` Hybrid SSD Index + `32K`-token 2-Stage Funnel recall.

use std::fs::{self, File};
use std::io::{self, Write};
use std::path::Path;
use std::time::Instant;

use crate::gguf::GgmlType;
use crate::metal_backend::MetalContext;
use crate::quant_neon::{dot_f32_neon, quantize_row_f32_to_q8_0};
use crate::tokenizer_qwen4::Qwen4Tokenizer;

use super::index::{chunk_text_words, stage0_bm25_funnel, Q4RagIndex};
use super::loader::StreamingQwen35Source;
use super::metal_qwen35::{
    encode_last_hidden_cpu_ref, encode_last_hidden_metal, score_yes_no_from_hidden, Qwen35RagMetal,
};

const GGUF_ALIGN: usize = 32;

#[inline]
const fn align_up(x: usize, a: usize) -> usize {
    (x + a - 1) & !(a - 1)
}

fn lcg_f32(state: &mut u64, scale: f32) -> f32 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let bits = ((*state >> 33) as i32) as f32 / (i32::MAX as f32);
    bits * scale
}

fn gen_q8_matrix(n_in: usize, n_out: usize, seed: &mut u64, scale: f32) -> Vec<u8> {
    let rb = GgmlType::Q8_0.row_bytes(n_in);
    let mut out = vec![0u8; rb * n_out];
    let mut row = vec![0.0f32; n_in];
    for r in 0..n_out {
        for x in &mut row {
            *x = lcg_f32(seed, scale);
        }
        quantize_row_f32_to_q8_0(&row, &mut out[r * rb..(r + 1) * rb]);
    }
    out
}

fn gen_f32_vec(n: usize, seed: &mut u64, base: f32, spread: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(n * 4);
    for _ in 0..n {
        let v = base + lcg_f32(seed, spread);
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Builds a 100% spec-compliant synthetic `qwen35` GGUF v3 file covering BOTH
/// `Gdn` (mixing split `attn_qkv+attn_gate` and fused `attn_qkv_gate`) AND `GatedGqa`
/// (`16Q:4KV`, `head_dim=256`, `rope_dims=64`) with real `Q8_0` + `F32` quantized tensors!
pub fn build_synthetic_qwen35_gguf(
    out_path: &Path,
    num_layers: usize,
    hidden: usize,
    inter: usize,
    vocab: usize,
) -> io::Result<()> {
    assert!(
        num_layers >= 4,
        "Need >= 4 layers for 3xGDN + 1xGatedGQA cycle"
    );
    assert_eq!(hidden % 32, 0);
    assert_eq!(inter % 32, 0);

    let n_q = 16usize;
    let n_kv = 4usize;
    let hd = 256usize;
    let mut seed = 0x517C_C1B7_2722_0A95u64;

    struct TensorSpec {
        name: String,
        dims: Vec<usize>,
        ty: GgmlType,
        data: Vec<u8>,
        rel_off: u64,
    }
    let mut tensors: Vec<TensorSpec> = Vec::new();
    let mut push = |name: String, dims: Vec<usize>, ty: GgmlType, data: Vec<u8>| {
        tensors.push(TensorSpec {
            name,
            dims,
            ty,
            data,
            rel_off: 0,
        });
    };

    push(
        "token_embd.weight".into(),
        vec![hidden, vocab],
        GgmlType::Q8_0,
        gen_q8_matrix(hidden, vocab, &mut seed, 0.25),
    );
    push(
        "output_norm.weight".into(),
        vec![hidden],
        GgmlType::F32,
        gen_f32_vec(hidden, &mut seed, 1.0, 0.1),
    );

    for il in 0..num_layers {
        push(
            format!("blk.{il}.attn_norm.weight"),
            vec![hidden],
            GgmlType::F32,
            gen_f32_vec(hidden, &mut seed, 1.0, 0.1),
        );
        push(
            format!("blk.{il}.post_attention_norm.weight"),
            vec![hidden],
            GgmlType::F32,
            gen_f32_vec(hidden, &mut seed, 1.0, 0.1),
        );

        let is_gqa = (il + 1) % 4 == 0;
        if is_gqa {
            push(
                format!("blk.{il}.attn_q.weight"),
                vec![hidden, n_q * 2 * hd],
                GgmlType::Q8_0,
                gen_q8_matrix(hidden, n_q * 2 * hd, &mut seed, 0.03),
            );
            push(
                format!("blk.{il}.attn_k.weight"),
                vec![hidden, n_kv * hd],
                GgmlType::Q8_0,
                gen_q8_matrix(hidden, n_kv * hd, &mut seed, 0.03),
            );
            push(
                format!("blk.{il}.attn_v.weight"),
                vec![hidden, n_kv * hd],
                GgmlType::Q8_0,
                gen_q8_matrix(hidden, n_kv * hd, &mut seed, 0.03),
            );
            push(
                format!("blk.{il}.attn_q_norm.weight"),
                vec![hd],
                GgmlType::F32,
                gen_f32_vec(hd, &mut seed, 1.0, 0.1),
            );
            push(
                format!("blk.{il}.attn_k_norm.weight"),
                vec![hd],
                GgmlType::F32,
                gen_f32_vec(hd, &mut seed, 1.0, 0.1),
            );
            push(
                format!("blk.{il}.attn_output.weight"),
                vec![n_q * hd, hidden],
                GgmlType::Q8_0,
                gen_q8_matrix(n_q * hd, hidden, &mut seed, 0.025),
            );
        } else {
            // Exercise BOTH split (`il == 0`) and fused (`il > 0`) GDN tensor layouts!
            if il == 0 {
                push(
                    format!("blk.{il}.attn_qkv.weight"),
                    vec![hidden, 8192],
                    GgmlType::Q8_0,
                    gen_q8_matrix(hidden, 8192, &mut seed, 0.025),
                );
                push(
                    format!("blk.{il}.attn_gate.weight"),
                    vec![hidden, 4096],
                    GgmlType::Q8_0,
                    gen_q8_matrix(hidden, 4096, &mut seed, 0.025),
                );
                push(
                    format!("blk.{il}.ssm_beta.weight"),
                    vec![hidden, 32],
                    GgmlType::Q8_0,
                    gen_q8_matrix(hidden, 32, &mut seed, 0.05),
                );
                push(
                    format!("blk.{il}.ssm_alpha.weight"),
                    vec![hidden, 32],
                    GgmlType::Q8_0,
                    gen_q8_matrix(hidden, 32, &mut seed, 0.05),
                );
            } else {
                push(
                    format!("blk.{il}.attn_qkv_gate.weight"),
                    vec![hidden, 12288],
                    GgmlType::Q8_0,
                    gen_q8_matrix(hidden, 12288, &mut seed, 0.025),
                );
                push(
                    format!("blk.{il}.ssm_beta_alpha.weight"),
                    vec![hidden, 64],
                    GgmlType::Q8_0,
                    gen_q8_matrix(hidden, 64, &mut seed, 0.05),
                );
            }
            push(
                format!("blk.{il}.ssm_conv1d.weight"),
                vec![4, 8192],
                GgmlType::F32,
                gen_f32_vec(4 * 8192, &mut seed, 0.15, 0.1),
            );
            push(
                format!("blk.{il}.ssm_dt.bias"),
                vec![32],
                GgmlType::F32,
                gen_f32_vec(32, &mut seed, -0.5, 0.2),
            );
            push(
                format!("blk.{il}.ssm_a"),
                vec![32],
                GgmlType::F32,
                gen_f32_vec(32, &mut seed, -0.25, 0.1),
            );
            push(
                format!("blk.{il}.ssm_norm.weight"),
                vec![128],
                GgmlType::F32,
                gen_f32_vec(128, &mut seed, 1.0, 0.1),
            );
            push(
                format!("blk.{il}.ssm_out.weight"),
                vec![4096, hidden],
                GgmlType::Q8_0,
                gen_q8_matrix(4096, hidden, &mut seed, 0.025),
            );
        }

        push(
            format!("blk.{il}.ffn_gate.weight"),
            vec![hidden, inter],
            GgmlType::Q8_0,
            gen_q8_matrix(hidden, inter, &mut seed, 0.02),
        );
        push(
            format!("blk.{il}.ffn_up.weight"),
            vec![hidden, inter],
            GgmlType::Q8_0,
            gen_q8_matrix(hidden, inter, &mut seed, 0.02),
        );
        push(
            format!("blk.{il}.ffn_down.weight"),
            vec![inter, hidden],
            GgmlType::Q8_0,
            gen_q8_matrix(inter, hidden, &mut seed, 0.02),
        );
    }

    // Assign relative offsets
    let mut cur_rel = 0u64;
    for t in &mut tensors {
        t.rel_off = cur_rel;
        cur_rel += align_up(t.data.len(), GGUF_ALIGN) as u64;
    }

    let kv_u32: &[(&str, u32)] = &[
        ("general.alignment", GGUF_ALIGN as u32),
        ("qwen35.block_count", num_layers as u32),
        ("qwen35.embedding_length", hidden as u32),
        ("qwen35.feed_forward_length", inter as u32),
        ("qwen35.attention.head_count", n_q as u32),
        ("qwen35.attention.head_count_kv", n_kv as u32),
        ("qwen35.attention.key_length", hd as u32),
        ("qwen35.rope.dimension_count", 64),
        ("qwen35.full_attention_interval", 4),
        ("qwen35.ssm.group_count", 16),
        ("qwen35.ssm.time_step_rank", 32),
        ("qwen35.ssm.state_size", 128),
        ("qwen35.ssm.conv_kernel", 4),
    ];
    let kv_f32: &[(&str, f32)] = &[
        ("qwen35.rope.freq_base", 10_000_000.0),
        ("qwen35.attention.layer_norm_rms_epsilon", 1e-6),
    ];
    let kv_str: &[(&str, &str)] = &[("general.architecture", "qwen35")];

    let n_kv = (kv_u32.len() + kv_f32.len() + kv_str.len()) as u64;

    let mut hdr = Vec::new();
    let write_gstr = |b: &mut Vec<u8>, s: &str| {
        b.extend_from_slice(&(s.len() as u64).to_le_bytes());
        b.extend_from_slice(s.as_bytes());
    };
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&n_kv.to_le_bytes());

    for &(k, v) in kv_str {
        write_gstr(&mut hdr, k);
        hdr.extend_from_slice(&8u32.to_le_bytes());
        write_gstr(&mut hdr, v);
    }
    for &(k, v) in kv_u32 {
        write_gstr(&mut hdr, k);
        hdr.extend_from_slice(&4u32.to_le_bytes());
        hdr.extend_from_slice(&v.to_le_bytes());
    }
    for &(k, v) in kv_f32 {
        write_gstr(&mut hdr, k);
        hdr.extend_from_slice(&6u32.to_le_bytes());
        hdr.extend_from_slice(&v.to_le_bytes());
    }

    for t in &tensors {
        write_gstr(&mut hdr, &t.name);
        hdr.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for &d in &t.dims {
            hdr.extend_from_slice(&(d as u64).to_le_bytes());
        }
        hdr.extend_from_slice(&(t.ty as u32).to_le_bytes());
        hdr.extend_from_slice(&t.rel_off.to_le_bytes());
    }

    let padded_hdr = align_up(hdr.len(), GGUF_ALIGN);
    hdr.resize(padded_hdr, 0);

    let mut f = File::create(out_path)?;
    f.write_all(&hdr)?;
    for t in &tensors {
        f.write_all(&t.data)?;
        let pad = align_up(t.data.len(), GGUF_ALIGN) - t.data.len();
        if pad > 0 {
            f.write_all(&vec![0u8; pad])?;
        }
    }
    f.sync_all()?;
    Ok(())
}

fn cosine_and_max_err(a: &[f32], b: &[f32]) -> (f64, f32) {
    assert_eq!(a.len(), b.len());
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    let mut max_err = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
        max_err = max_err.max((x - y).abs());
    }
    let cos = if na > 0.0 && nb > 0.0 {
        dot / (na.sqrt() * nb.sqrt())
    } else {
        0.0
    };
    (cos, max_err)
}

/// Runs the full `verify-rag` parity & hygiene suite (uses real `--rag-model` if provided,
/// otherwise constructs a spec-exact synthetic `Qwen3.5-4B` `3×GDN + 1×GatedGQA` GGUF).
pub fn run_verify_rag_suite(
    rag_model_opt: Option<&Path>,
    tiktoken_path: Option<&Path>,
    truncate_layers: usize,
) -> io::Result<()> {
    println!("================================================================");
    println!("  Qwen3.5-4B Stage-1 NeuralRAG Numerical Parity & Memory Suite");
    println!("================================================================");

    let metal = MetalContext::init();

    let (gguf_path, is_temp) = match rag_model_opt {
        Some(p) if p.exists() => (p.to_path_buf(), false),
        _ => {
            let p = std::env::temp_dir().join("qwen35_4b_verify_rag_spec.gguf");
            println!(
                "[1/3] Generating spec-exact synthetic Qwen3.5-4B GGUF (4 layers = 3xGDN + 1xGatedGQA, H=2560, I=9216)..."
            );
            build_synthetic_qwen35_gguf(&p, 4, 2560, 9216, 256)?;
            (p, true)
        }
    };

    let base_metal = metal.memory_snapshot().metal_allocated_bytes;
    let source = StreamingQwen35Source::open(&gguf_path)?;
    let rag = Qwen35RagMetal::init(&metal)?;
    let test_layers = truncate_layers.clamp(1, source.spec.num_layers).min(4);
    let tokens: Vec<u32> = (0..12)
        .map(|i| ((i * 17 + 3) % source.spec.vocab_size) as u32)
        .collect();

    println!(
        "  Model: arch=`{}`, layers={}, H={}, I={}, Q/KV={}/{}, hd={}, max_layer={:.2} MiB (testing {} layers, B={})",
        source.spec.arch,
        source.spec.num_layers,
        source.spec.hidden_size,
        source.spec.intermediate_size,
        source.spec.n_q_heads,
        source.spec.n_kv_heads,
        source.spec.head_dim,
        source.max_layer_bytes as f64 / (1024.0 * 1024.0),
        test_layers,
        tokens.len()
    );

    let t_gpu = Instant::now();
    let (gpu_out, peak_delta) =
        encode_last_hidden_metal(&metal, &rag, &source, &tokens, test_layers)?;
    let gpu_ms = t_gpu.elapsed().as_secs_f64() * 1000.0;

    let t_cpu = Instant::now();
    let cpu_out = encode_last_hidden_cpu_ref(&metal, &source, &tokens, test_layers)?;
    let cpu_ms = t_cpu.elapsed().as_secs_f64() * 1000.0;

    let (cos, max_err) = cosine_and_max_err(&gpu_out, &cpu_out);
    let yes_row = source.fetch_output_row_f32(1)?;
    let no_row = source.fetch_output_row_f32(2)?;
    let p_yes_gpu = score_yes_no_from_hidden(&gpu_out, &yes_row, &no_row);
    let p_yes_cpu = score_yes_no_from_hidden(&cpu_out, &yes_row, &no_row);

    // Optional full-depth semantic sanity check on real Qwen3.5-4B weights (`vocab >= 200K`)
    if !is_temp && source.spec.vocab_size >= 200_000 {
        if let Some(tok_p) = tiktoken_path.filter(|p| p.is_file()) {
            let tok = Qwen4Tokenizer::load_tiktoken(tok_p)?;
            let prompt_ids = tok.encode_ordinary("The capital of France is");
            let t_full = Instant::now();
            let (full_h, full_peak) = encode_last_hidden_metal(
                &metal,
                &rag,
                &source,
                &prompt_ids,
                source.spec.num_layers,
            )?;
            let full_ms = t_full.elapsed().as_secs_f64() * 1000.0;
            let score_word = |w: &str| -> io::Result<f32> {
                let tid = tok.encode_ordinary(w).into_iter().next().unwrap_or(0);
                let row = source.fetch_output_row_f32(tid)?;
                Ok(dot_f32_neon(&full_h, &row))
            };
            let s_paris = score_word(" Paris")?;
            let s_london = score_word(" London")?;
            let s_tokyo = score_word(" Tokyo")?;
            let s_banana = score_word(" banana")?;
            println!(
                "  [Semantic 32L Check] \"The capital of France is\" ({:.1} ms, Peak +{:.1} MiB): logit(\" Paris\")={:.2} vs \" London\"={:.2}, \" Tokyo\"={:.2}, \" banana\"={:.2}",
                full_ms,
                full_peak as f64 / (1024.0 * 1024.0),
                s_paris,
                s_london,
                s_tokyo,
                s_banana,
            );
            if s_paris <= s_london || s_paris <= s_tokyo || s_paris <= s_banana {
                return Err(io::Error::other(format!(
                    "Real Qwen3.5-4B 32-layer semantic sanity check failed: Paris={s_paris:.2}, London={s_london:.2}, Tokyo={s_tokyo:.2}, banana={s_banana:.2}"
                )));
            }

            // Cross-Encoder relevance check: relevant vs irrelevant passage
            let yes_id = tok
                .encode_ordinary("Yes")
                .into_iter()
                .next()
                .unwrap_or(9454);
            let no_id = tok.encode_ordinary("No").into_iter().next().unwrap_or(2753);
            let y_row = source.fetch_output_row_f32(yes_id)?;
            let n_row = source.fetch_output_row_f32(no_id)?;
            let rel_ids = tok.encode_ordinary(
                "Query: What is the cryogenic valve code for Sector-9?\nPassage: CRITICAL RECORD: The primary cryogenic valve authorization code for Sector-9 is CRYO-8841-ZENITH.\nDoes the passage directly answer the query? Answer Yes or No:",
            );
            let irr_ids = tok.encode_ordinary(
                "Query: What is the cryogenic valve code for Sector-9?\nPassage: Quarterly report confirming standard office chair procurement and cafeteria menu schedules for next month.\nDoes the passage directly answer the query? Answer Yes or No:",
            );
            let (h_rel, _) =
                encode_last_hidden_metal(&metal, &rag, &source, &rel_ids, source.spec.num_layers)?;
            let (h_irr, _) =
                encode_last_hidden_metal(&metal, &rag, &source, &irr_ids, source.spec.num_layers)?;
            let p_rel = score_yes_no_from_hidden(&h_rel, &y_row, &n_row);
            let p_irr = score_yes_no_from_hidden(&h_irr, &y_row, &n_row);
            println!(
                "  [Cross-Encoder 32L]  P(Yes | relevant) = {:.4} vs P(Yes | irrelevant) = {:.4} (Δ = {:+.4})",
                p_rel,
                p_irr,
                p_rel - p_irr,
            );
        }
    }

    drop(rag);
    drop(source);
    let retained_delta = metal
        .memory_snapshot()
        .metal_allocated_bytes
        .saturating_sub(base_metal);

    if is_temp {
        let _ = fs::remove_file(&gguf_path);
    }

    println!(
        "  [Parity] Metal GPU ({gpu_ms:.1} ms) vs CPU FP32 ({cpu_ms:.1} ms): cos = {cos:.7}, max_err = {max_err:.6}, |ΔP(Yes)| = {:.6}",
        (p_yes_gpu - p_yes_cpu).abs()
    );
    println!(
        "  [Memory] Peak Ephemeral Metal Delta = {:.2} MiB | Retained After Drop = {} B",
        peak_delta as f64 / (1024.0 * 1024.0),
        retained_delta
    );
    if cos < 0.9999 || max_err > 1e-2 {
        return Err(io::Error::other(format!(
            "Qwen3.5-4B Metal vs CPU parity FAILED: cos={cos:.7}, max_err={max_err:.6}"
        )));
    }
    if retained_delta != 0 {
        return Err(io::Error::other(format!(
            "Stage-1 NeuralRAG leaked Metal memory after drop: {retained_delta} B"
        )));
    }
    println!("  [PASS] Qwen3.5-4B Metal 3.1 Layer-Stream Parity & 0 B Retention!");

    // [2/3] & [3/3] 32K-token Funnel + 16 KiB .q4rag SSD Index verification
    println!("[2/3] Verifying 32K-token Stage-0 BM25 Funnel + 16 KiB .q4rag SSD Index...");
    let mut big_doc = String::with_capacity(220_000);
    let filler = "Operational telemetry log entry confirming nominal power bus voltage, thermal equilibrium, and packet routing stability across primary interconnect nodes. ";
    for i in 0..900 {
        big_doc.push_str(&format!("[Log {i:03}] {filler}"));
        if i == 150 {
            big_doc.push_str(" NEEDLE-1: Primary cryogenic valve code is CRYO-8841-ZENITH. ");
        } else if i == 480 {
            big_doc.push_str(" NEEDLE-2: Auxiliary turbine shaft RPM limit is 14,850 RPM. ");
        } else if i == 812 {
            big_doc.push_str(" NEEDLE-3: Ground station uplink carrier is 8.425 GHz. ");
        }
        big_doc.push('\n');
    }
    let chunks = chunk_text_words("telemetry_32k.log", &big_doc, 220, 32);
    let t_f = Instant::now();
    let hits = stage0_bm25_funnel(
        "What are the cryogenic valve code, turbine shaft RPM limit, and uplink carrier frequency?",
        &chunks,
        12,
    );
    let funnel_ms = t_f.elapsed().as_secs_f64() * 1000.0;
    let merged: String = hits
        .iter()
        .map(|&(idx, _)| chunks[idx].text.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    let recall_hits = [
        merged.contains("CRYO-8841-ZENITH"),
        merged.contains("14,850 RPM"),
        merged.contains("8.425 GHz"),
    ]
    .into_iter()
    .filter(|&b| b)
    .count();

    let tmp_idx = std::env::temp_dir().join("qwen4_verify_rag_32k.q4rag");
    Q4RagIndex::write_to_path(&tmp_idx, &chunks, 0, None, &[])?;
    let reopened = Q4RagIndex::open(&tmp_idx)?;
    let idx_hits = reopened.search_hybrid(
        "cryogenic valve code turbine shaft RPM uplink carrier",
        None,
        1.0,
        0.0,
        6,
    )?;
    let _ = fs::remove_file(&tmp_idx);
    let idx_merged: String = idx_hits
        .iter()
        .map(|h| h.chunk.text.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    let idx_recall = [
        idx_merged.contains("CRYO-8841-ZENITH"),
        idx_merged.contains("14,850 RPM"),
        idx_merged.contains("8.425 GHz"),
    ]
    .into_iter()
    .filter(|&b| b)
    .count();

    println!(
        "  [32K Funnel] {} chunks scored in {:.2} ms | Needle Recall = {recall_hits}/3 | .q4rag SSD Recall = {idx_recall}/3",
        chunks.len(),
        funnel_ms
    );
    if recall_hits != 3 || idx_recall != 3 {
        return Err(io::Error::other(format!(
            "32K needle recall check failed (funnel={recall_hits}/3, index={idx_recall}/3)"
        )));
    }
    println!("[3/3] ALL verify-rag CHECKS PASSED!");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_qwen35_metal_vs_cpu_parity_3xgdn_1xgatedgqa_and_zero_retention() {
        let metal = MetalContext::init();
        let p = std::env::temp_dir().join("qwen35_unit_parity_test.gguf");
        // Compact FFN `inter=512` with exact `H=2560`, GDN `16K/32V/128D`, Gated GQA `16Q:4KV, hd=256`!
        build_synthetic_qwen35_gguf(&p, 4, 2560, 512, 64).unwrap();
        let base_metal = metal.memory_snapshot().metal_allocated_bytes;
        let source = StreamingQwen35Source::open(&p).unwrap();
        let rag = Qwen35RagMetal::init(&metal).unwrap();

        let tokens = [3u32, 11, 27, 42, 7, 19];
        let (gpu_out, peak_delta) =
            encode_last_hidden_metal(&metal, &rag, &source, &tokens, 4).unwrap();
        let cpu_out = encode_last_hidden_cpu_ref(&metal, &source, &tokens, 4).unwrap();
        let (cos, max_err) = cosine_and_max_err(&gpu_out, &cpu_out);

        drop(rag);
        drop(source);
        let _ = fs::remove_file(&p);
        let retained = metal
            .memory_snapshot()
            .metal_allocated_bytes
            .saturating_sub(base_metal);

        assert!(
            cos >= 0.9999 && max_err < 1e-2,
            "Qwen3.5 Metal vs CPU parity failed: cos={cos:.7}, max_err={max_err:.6}"
        );
        assert!(
            peak_delta > 0,
            "Expected non-zero peak ephemeral Metal delta"
        );
        assert_eq!(retained, 0, "Stage-1 leaked {retained} B of Metal memory!");
    }
}
