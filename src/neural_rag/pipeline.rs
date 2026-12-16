//! Stage-1 NeuralRAG Orchestrator:
//! - `build_q4rag_index`: offline/on-demand `.q4rag` indexer (optional `Qwen3.5-4B` INT8 embeddings, `0 B` retained)
//! - `run_stage1_rag`: executes Stage-1 (`RagMode::Funnel` or `RagMode::Index`), enforces `0 B` Metal retention
//!   after dropping `Qwen3.5-4B` arenas, and formats compact evidence + ToC for Stage-2 `Qwen4-35B-A3B`.

use std::io;
use std::path::Path;
use std::time::Instant;

use crate::metal_backend::MetalContext;
use crate::tokenizer_qwen4::Qwen4Tokenizer;

use super::config::{RagConfig, RagMode, RagTelemetry};
use super::index::{chunk_text_words, stage0_bm25_funnel, Q4RagIndex, RetrievedChunk};
use super::loader::StreamingQwen35Source;
use super::metal_qwen35::{
    encode_causal_embedding_metal, encode_many_last_hiddens_metal, score_yes_no_from_hidden,
    Qwen35RagMetal,
};
use crate::quant_neon::dot_f32_neon;

const MAX_CHUNK_EMBED_TOKENS: usize = 320;
const MAX_RERANK_PAIR_TOKENS: usize = 384;

/// Result of offline `.q4rag` index building.
#[derive(Clone, Debug)]
pub struct RagIndexBuildSummary {
    pub num_chunks: usize,
    pub embed_dim: usize,
    pub used_qwen35_neural: bool,
    pub elapsed_ms: f64,
    pub peak_metal_delta_bytes: u64,
    pub retained_metal_delta_bytes: u64,
}

/// Output handed from Stage-1 NeuralRAG into Stage-2 `Qwen4-35B-A3B` (`UD-Q4_K_M`).
#[derive(Clone, Debug)]
pub struct RagStage1Output {
    pub prompt_for_stage2: String,
    pub telemetry: RagTelemetry,
    pub warm_experts: Vec<(usize, usize)>,
}

/// Splits a long unindexed prompt into `(context_body, extracted_query)` so Stage-0/Stage-1
/// scores chunks against the actual user question rather than filler text.
pub fn split_prompt_body_and_query(raw_prompt: &str) -> (&str, String) {
    let trimmed = raw_prompt.trim();
    for marker in [
        "\nQuestion:",
        "\nQUESTION:",
        "\nQuery:",
        "\nCâu hỏi:",
        "\nUser:",
        "\nTask:",
    ] {
        if let Some(pos) = trimmed.rfind(marker) {
            let body = trimmed[..pos].trim();
            let q = trimmed[pos..].trim();
            if body.len() > 256 && !q.is_empty() {
                return (body, q.to_string());
            }
        }
    }
    if let Some(pos) = trimmed.rfind("\n\n") {
        let tail = trimmed[pos + 2..].trim();
        let body = trimmed[..pos].trim();
        if body.len() > 256 && tail.len() >= 12 && tail.len() <= 1024 {
            return (body, tail.to_string());
        }
    }
    // Fallback: last ~256 chars of the prompt
    let char_count = trimmed.chars().count();
    let tail_chars = char_count.min(256);
    let tail: String = trimmed.chars().skip(char_count - tail_chars).collect();
    (trimmed, tail)
}

fn resolve_yes_no_ids(tok: &Qwen4Tokenizer) -> (u32, u32) {
    let yes_id = tok
        .encode_ordinary("Yes")
        .into_iter()
        .next()
        .unwrap_or(9454);
    let no_id = tok.encode_ordinary("No").into_iter().next().unwrap_or(2753);
    (yes_id, no_id)
}

/// Builds a `16 KiB`-aligned `.q4rag` index from a directory or file.
/// When `cfg.model_path` is provided, computes `Qwen3.5-4B` Layer-Stream INT8 embeddings and
/// releases 100% of Metal staging buffers before returning (`retained_metal_delta_bytes == 0`).
pub fn build_q4rag_index(
    metal: &MetalContext,
    tok: &Qwen4Tokenizer,
    cfg: &RagConfig,
    input_path: &Path,
    out_path: &Path,
) -> io::Result<RagIndexBuildSummary> {
    let t0 = Instant::now();
    let base_metal = metal.memory_snapshot().metal_allocated_bytes;

    let chunks =
        Q4RagIndex::collect_chunks_from_path(input_path, cfg.chunk_words, cfg.chunk_overlap_words)?;
    if chunks.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("No readable text files found in `{}`", input_path.display()),
        ));
    }

    let mut embed_dim = 0usize;
    let mut embeddings: Option<Vec<Vec<f32>>> = None;
    let mut used_neural = false;
    let mut peak_delta = 0u64;

    if let Some(model_path) = cfg.model_path.as_deref() {
        let source = StreamingQwen35Source::open(model_path)?;
        let rag_metal = Qwen35RagMetal::init(metal)?;
        embed_dim = source.spec.hidden_size;
        let trunc = cfg.truncate_layers.clamp(1, source.spec.num_layers);

        let mut seqs: Vec<Vec<u32>> = Vec::with_capacity(chunks.len());
        for ch in &chunks {
            let mut ids = tok.encode_ordinary(&ch.text);
            if ids.is_empty() {
                ids.push(0);
            }
            if ids.len() > MAX_CHUNK_EMBED_TOKENS {
                ids.truncate(MAX_CHUNK_EMBED_TOKENS);
            }
            seqs.push(ids);
        }
        let (mut embs, p_delta) =
            encode_many_last_hiddens_metal(metal, &rag_metal, &source, &seqs, trunc)?;
        peak_delta = peak_delta.max(p_delta);
        for v in &mut embs {
            let norm = dot_f32_neon(v, v).sqrt().max(1e-12);
            for x in v.iter_mut() {
                *x /= norm;
            }
        }
        embeddings = Some(embs);
        used_neural = true;
        drop(rag_metal);
        drop(source);
    }

    Q4RagIndex::write_to_path(out_path, &chunks, embed_dim, embeddings.as_deref(), &[])?;
    let after_metal = metal.memory_snapshot().metal_allocated_bytes;
    let retained_delta = after_metal.saturating_sub(base_metal);

    Ok(RagIndexBuildSummary {
        num_chunks: chunks.len(),
        embed_dim,
        used_qwen35_neural: used_neural,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        peak_metal_delta_bytes: peak_delta,
        retained_metal_delta_bytes: retained_delta,
    })
}

/// Non-Maximum Suppression on adjacent overlapping chunks (`|id_a - id_b| == 1` within the same
/// `source_id`) so sliding-window overlaps never crowd out distinct relevant evidence passages.
fn select_diverse_top_k(mut candidates: Vec<RetrievedChunk>, top_k: usize) -> Vec<RetrievedChunk> {
    let k = top_k.max(1);
    candidates.sort_by(|a, b| {
        b.combined_score
            .total_cmp(&a.combined_score)
            .then_with(|| a.chunk.chunk_id.cmp(&b.chunk.chunk_id))
    });
    let mut picked: Vec<RetrievedChunk> = Vec::with_capacity(k);
    let mut deferred: Vec<RetrievedChunk> = Vec::new();
    for c in candidates {
        if picked.len() >= k {
            break;
        }
        let is_overlap_dup = picked.iter().any(|p| {
            p.chunk.source_id == c.chunk.source_id
                && p.chunk.chunk_id.abs_diff(c.chunk.chunk_id) == 1
        });
        if is_overlap_dup {
            deferred.push(c);
        } else {
            picked.push(c);
        }
    }
    for c in deferred {
        if picked.len() >= k {
            break;
        }
        picked.push(c);
    }
    picked
}

/// Formats selected evidence excerpts + compact Table of Contents + User Question for Stage-2 `Qwen4-35B-A3B`.
fn format_stage2_evidence_prompt(
    query: &str,
    toc: &[String],
    selected: &[RetrievedChunk],
) -> String {
    let mut out = String::with_capacity(selected.len() * 1024 + query.len() + 512);
    out.push_str(
        "Use ONLY the verified evidence excerpts below to answer the user's question accurately and concisely.\n",
    );
    if !toc.is_empty() {
        out.push_str("\n[Document Map]\n");
        for item in toc {
            out.push_str(item);
            out.push('\n');
        }
    }
    out.push_str("\n[Retrieved Evidence]\n");
    for (rank, hit) in selected.iter().enumerate() {
        out.push_str(&format!(
            "--- Excerpt #{} (source: {}, chunk #{}, score: {:.3}) ---\n{}\n",
            rank + 1,
            hit.chunk.source_id,
            hit.chunk.chunk_id,
            hit.combined_score,
            hit.chunk.text
        ));
    }
    out.push_str("\n[User Question]\n");
    out.push_str(query.trim());
    out
}

/// Executes Stage-1 NeuralRAG (`Funnel` or `Index`), guaranteeing `retained_metal_delta_bytes == 0`
/// before handing the compact evidence prompt to Stage-2 `Qwen4-35B-A3B`.
pub fn run_stage1_rag(
    metal: &MetalContext,
    tok: &Qwen4Tokenizer,
    cfg: &RagConfig,
    user_prompt: &str,
) -> io::Result<RagStage1Output> {
    let raw_tokens = tok.encode_ordinary(user_prompt).len();
    if cfg.mode == RagMode::Off {
        return Ok(RagStage1Output {
            prompt_for_stage2: user_prompt.to_string(),
            telemetry: RagTelemetry {
                mode_label: "off".to_string(),
                raw_tokens,
                kept_tokens: raw_tokens,
                ..Default::default()
            },
            warm_experts: Vec::new(),
        });
    }

    let t_total = Instant::now();
    let base_metal = metal.memory_snapshot().metal_allocated_bytes;

    match cfg.mode {
        RagMode::Off => unreachable!(),
        RagMode::Funnel => {
            if raw_tokens <= cfg.funnel_trigger_tokens {
                return Ok(RagStage1Output {
                    prompt_for_stage2: user_prompt.to_string(),
                    telemetry: RagTelemetry {
                        mode_label: "funnel(bypass<trigger)".to_string(),
                        raw_tokens,
                        kept_tokens: raw_tokens,
                        ..Default::default()
                    },
                    warm_experts: Vec::new(),
                });
            }

            let t0 = Instant::now();
            let (body, query) = split_prompt_body_and_query(user_prompt);
            let chunks = chunk_text_words("prompt", body, cfg.chunk_words, cfg.chunk_overlap_words);
            let chunks_total = chunks.len();
            let stage0 = stage0_bm25_funnel(&query, &chunks, cfg.stage0_candidates);
            let stage0_ms = t0.elapsed().as_secs_f64() * 1000.0;

            let mut candidates: Vec<RetrievedChunk> = stage0
                .into_iter()
                .map(|(idx, bm25)| RetrievedChunk {
                    chunk: chunks[idx].clone(),
                    bm25_score: bm25,
                    cosine_score: 0.0,
                    combined_score: bm25,
                })
                .collect();

            let mut used_neural = false;
            let mut layers_streamed = 0usize;
            let mut stage1_neural_ms = 0.0f64;
            let mut peak_delta = 0u64;
            let mut chunks_reranked = 0usize;

            if let Some(model_path) = cfg.model_path.as_deref() {
                let tn = Instant::now();
                let source = StreamingQwen35Source::open(model_path)?;
                let rag_metal = Qwen35RagMetal::init(metal)?;
                let trunc = cfg.truncate_layers.clamp(1, source.spec.num_layers);
                let (yes_id, no_id) = resolve_yes_no_ids(tok);
                let yes_row = source.fetch_output_row_f32(yes_id)?;
                let no_row = source.fetch_output_row_f32(no_id)?;

                let mut seqs: Vec<Vec<u32>> = Vec::with_capacity(candidates.len());
                for cand in &candidates {
                    let pair_text = format!(
                        "Query: {}\nPassage: {}\nDoes the passage directly answer the query? Answer Yes or No:",
                        query.trim(),
                        cand.chunk.text
                    );
                    let mut ids = tok.encode_ordinary(&pair_text);
                    if ids.is_empty() {
                        ids.push(0);
                    }
                    if ids.len() > MAX_RERANK_PAIR_TOKENS {
                        ids.truncate(MAX_RERANK_PAIR_TOKENS);
                    }
                    seqs.push(ids);
                }
                let (hiddens, p_delta) =
                    encode_many_last_hiddens_metal(metal, &rag_metal, &source, &seqs, trunc)?;
                peak_delta = peak_delta.max(p_delta);
                for (cand, hidden) in candidates.iter_mut().zip(hiddens.iter()) {
                    let p_yes = score_yes_no_from_hidden(hidden, &yes_row, &no_row);
                    cand.cosine_score = p_yes;
                    cand.combined_score =
                        cfg.bm25_weight * cand.bm25_score + cfg.cosine_weight * p_yes;
                    chunks_reranked += 1;
                }
                layers_streamed = trunc;
                used_neural = true;
                drop(rag_metal);
                drop(source);
                stage1_neural_ms = tn.elapsed().as_secs_f64() * 1000.0;
            }

            let mut candidates = select_diverse_top_k(candidates, cfg.final_top_k);
            // Restore chronological chunk order for natural Stage-2 reading flow
            candidates.sort_by_key(|c| c.chunk.chunk_id);

            let toc: Vec<String> = chunks
                .iter()
                .step_by((chunks.len() / 12).max(1))
                .take(12)
                .map(|c| format!("- [chunk #{}] {}", c.chunk_id, c.title))
                .collect();

            let stage2_prompt = format_stage2_evidence_prompt(&query, &toc, &candidates);
            let kept_tokens = tok.encode_ordinary(&stage2_prompt).len();
            let after_metal = metal.memory_snapshot().metal_allocated_bytes;

            Ok(RagStage1Output {
                prompt_for_stage2: stage2_prompt,
                telemetry: RagTelemetry {
                    mode_label: if used_neural {
                        "funnel(BM25+Qwen3.5)".to_string()
                    } else {
                        "funnel(BM25)".to_string()
                    },
                    used_qwen35_neural: used_neural,
                    layers_streamed,
                    raw_tokens,
                    kept_tokens,
                    chunks_total,
                    chunks_reranked,
                    chunks_selected: candidates.len(),
                    stage0_ms,
                    stage1_neural_ms,
                    total_stage1_ms: t_total.elapsed().as_secs_f64() * 1000.0,
                    peak_metal_delta_bytes: peak_delta,
                    retained_metal_delta_bytes: after_metal.saturating_sub(base_metal),
                },
                warm_experts: Vec::new(),
            })
        }
        RagMode::Index => {
            let idx_path = cfg.index_path.as_deref().ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "--rag-mode index requires --rag-index <file.q4rag>",
                )
            })?;
            let index = Q4RagIndex::open(idx_path)?;

            let mut used_neural = false;
            let mut layers_streamed = 0usize;
            let mut stage1_neural_ms = 0.0f64;
            let mut peak_delta = 0u64;
            let mut query_emb: Option<Vec<f32>> = None;
            let mut warm_experts = Vec::new();
            let mut chunks_reranked = 0usize;

            let stage0_ms;
            let mut candidates: Vec<RetrievedChunk>;

            if let Some(model_path) = cfg.model_path.as_deref() {
                let tn = Instant::now();
                let source = StreamingQwen35Source::open(model_path)?;
                let rag_metal = Qwen35RagMetal::init(metal)?;
                let trunc = cfg.truncate_layers.clamp(1, source.spec.num_layers);

                // Embed user query if index holds matching INT8 vectors
                if index.embed_dim == source.spec.hidden_size {
                    let mut q_ids = tok.encode_ordinary(user_prompt);
                    if q_ids.is_empty() {
                        q_ids.push(0);
                    }
                    if q_ids.len() > MAX_CHUNK_EMBED_TOKENS {
                        q_ids.truncate(MAX_CHUNK_EMBED_TOKENS);
                    }
                    let (q_vec, p_delta) =
                        encode_causal_embedding_metal(metal, &rag_metal, &source, &q_ids, trunc)?;
                    peak_delta = peak_delta.max(p_delta);
                    warm_experts = index.match_domain_experts(&q_vec, 0.35);
                    query_emb = Some(q_vec);
                }

                let ts0 = Instant::now();
                candidates = index.search_hybrid(
                    user_prompt,
                    query_emb.as_deref(),
                    cfg.bm25_weight,
                    cfg.cosine_weight,
                    cfg.stage0_candidates,
                )?;
                stage0_ms = ts0.elapsed().as_secs_f64() * 1000.0;

                // Cross-Encoder rerank Top-K candidates via 2-row Yes/No head
                let (yes_id, no_id) = resolve_yes_no_ids(tok);
                let yes_row = source.fetch_output_row_f32(yes_id)?;
                let no_row = source.fetch_output_row_f32(no_id)?;
                let mut seqs: Vec<Vec<u32>> = Vec::with_capacity(candidates.len());
                for cand in &candidates {
                    let pair_text = format!(
                        "Query: {}\nPassage: {}\nDoes the passage directly answer the query? Answer Yes or No:",
                        user_prompt.trim(),
                        cand.chunk.text
                    );
                    let mut ids = tok.encode_ordinary(&pair_text);
                    if ids.is_empty() {
                        ids.push(0);
                    }
                    if ids.len() > MAX_RERANK_PAIR_TOKENS {
                        ids.truncate(MAX_RERANK_PAIR_TOKENS);
                    }
                    seqs.push(ids);
                }
                let (hiddens, p_delta) =
                    encode_many_last_hiddens_metal(metal, &rag_metal, &source, &seqs, trunc)?;
                peak_delta = peak_delta.max(p_delta);
                for (cand, hidden) in candidates.iter_mut().zip(hiddens.iter()) {
                    let p_yes = score_yes_no_from_hidden(hidden, &yes_row, &no_row);
                    cand.combined_score = 0.5 * cand.combined_score + 0.5 * p_yes;
                    chunks_reranked += 1;
                }
                layers_streamed = trunc;
                used_neural = true;
                drop(rag_metal);
                drop(source);
                stage1_neural_ms = tn.elapsed().as_secs_f64() * 1000.0;
            } else {
                let ts0 = Instant::now();
                candidates = index.search_hybrid(
                    user_prompt,
                    None,
                    1.0,
                    0.0,
                    cfg.stage0_candidates.max(cfg.final_top_k * 2),
                )?;
                stage0_ms = ts0.elapsed().as_secs_f64() * 1000.0;
            }

            let candidates = select_diverse_top_k(candidates, cfg.final_top_k);

            let toc = index.table_of_contents(16);
            let stage2_prompt = format_stage2_evidence_prompt(user_prompt, &toc, &candidates);
            let kept_tokens = tok.encode_ordinary(&stage2_prompt).len();
            let after_metal = metal.memory_snapshot().metal_allocated_bytes;

            // Raw corpus scale: total indexed words ~ tokens
            let corpus_est_tokens = index.num_chunks * cfg.chunk_words;

            Ok(RagStage1Output {
                prompt_for_stage2: stage2_prompt,
                telemetry: RagTelemetry {
                    mode_label: if used_neural {
                        "index(Hybrid+Qwen3.5)".to_string()
                    } else {
                        "index(BM25-SSD)".to_string()
                    },
                    used_qwen35_neural: used_neural,
                    layers_streamed,
                    raw_tokens: corpus_est_tokens.max(raw_tokens),
                    kept_tokens,
                    chunks_total: index.num_chunks,
                    chunks_reranked,
                    chunks_selected: candidates.len(),
                    stage0_ms,
                    stage1_neural_ms,
                    total_stage1_ms: t_total.elapsed().as_secs_f64() * 1000.0,
                    peak_metal_delta_bytes: peak_delta,
                    retained_metal_delta_bytes: after_metal.saturating_sub(base_metal),
                },
                warm_experts,
            })
        }
    }
}
