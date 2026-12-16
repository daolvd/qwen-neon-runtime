//! Configuration, dynamic `Qwen3.5-4B` GGUF model specification, and telemetry structures
//! for the Stage-1 NeuralRAG sidecar engine.

use std::collections::HashMap;
use std::io;
use std::path::PathBuf;

use crate::gguf::{GgufFile, MetadataValue};

/// Explicit NeuralRAG execution mode (replaces ambiguous booleans).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum RagMode {
    /// Disable Stage-1 NeuralRAG; feed raw prompt straight into Stage-2 `Qwen4-35B-A3B`.
    #[default]
    Off,
    /// Two-stage in-memory funnel for raw long prompts (`> funnel_trigger_tokens`):
    /// Stage-0 pure-Rust BM25 (`< 15 ms`, `32K -> 4K`) -> Stage-1 `Qwen3.5-4B` Layer-Stream
    /// Cross-Encoder Rerank (`4K -> ~1.5K`). Falls back to BM25+Lexical if no `--rag-model` is provided.
    Funnel,
    /// Persistent `16 KiB`-aligned `.q4rag` SSD index: Hybrid BM25 + INT8 Neural Cosine retrieval
    /// + optional `Qwen3.5-4B` Layer-Stream Rerank + `DomainExpertProfile` warm-start.
    Index,
}

impl RagMode {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "off" | "none" | "disabled" => Ok(Self::Off),
            "funnel" | "auto" | "prompt" => Ok(Self::Funnel),
            "index" | "ssd" | "hybrid" => Ok(Self::Index),
            other => Err(format!(
                "Invalid --rag-mode value '{other}' (expected 'off', 'funnel', or 'index')"
            )),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Funnel => "funnel",
            Self::Index => "index",
        }
    }
}

/// Runtime configuration for Stage-1 NeuralRAG (all defaults centralized here, always overridable).
#[derive(Clone, Debug)]
pub struct RagConfig {
    pub mode: RagMode,
    pub model_path: Option<PathBuf>,
    pub index_path: Option<PathBuf>,
    /// Number of `Qwen3.5-4B` trunk layers to stream (`12..=32`, default `16` = 2× faster rerank/embed).
    pub truncate_layers: usize,
    /// Minimum raw prompt token count before `RagMode::Funnel` activates on unindexed prompts.
    pub funnel_trigger_tokens: usize,
    /// Chunk size in approximate whitespace words/tokens for document/prompt chunking.
    pub chunk_words: usize,
    /// Overlap between consecutive chunks (words) so facts never split across boundaries.
    pub chunk_overlap_words: usize,
    /// Number of candidate chunks passed from Stage-0 BM25 to Stage-1 `Qwen3.5-4B` rerank.
    pub stage0_candidates: usize,
    /// Final Top-K evidence chunks forwarded to Stage-2 `Qwen4-35B-A3B`.
    pub final_top_k: usize,
    /// Hybrid score blend weights (`bm25_weight + cosine_weight == 1.0`).
    pub bm25_weight: f32,
    pub cosine_weight: f32,
}

impl Default for RagConfig {
    fn default() -> Self {
        Self {
            mode: RagMode::Off,
            model_path: None,
            index_path: None,
            truncate_layers: 16,
            funnel_trigger_tokens: 4_096,
            chunk_words: 220,
            chunk_overlap_words: 32,
            stage0_candidates: 16,
            final_top_k: 6,
            bm25_weight: 0.45,
            cosine_weight: 0.55,
        }
    }
}

/// Per-layer attention sublayer kind detected dynamically from GGUF tensor inventory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qwen35LayerKind {
    /// Linear-time Gated DeltaNet (`16K / 32V / 128D`, `conv=8192`, `kernel=4`).
    Gdn,
    /// Full Causal Gated GQA (`16Q : 4KV`, `head_dim=256`, partial RoPE `64`).
    GatedGqa,
}

/// Architecture hyperparameters parsed 100% dynamically from `Qwen3.5-4B` GGUF metadata + tensors.
#[derive(Clone, Debug)]
pub struct Qwen35ModelSpec {
    pub arch: String,
    pub num_layers: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub rope_dims: usize,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    pub ssm_k_heads: usize,
    pub ssm_v_heads: usize,
    pub ssm_head_dim: usize,
    pub ssm_conv_kernel: usize,
    pub tie_word_embeddings: bool,
    pub layer_kinds: Vec<Qwen35LayerKind>,
}

fn kv_usize(kv: &HashMap<String, MetadataValue>, key: &str) -> Option<usize> {
    match kv.get(key)? {
        MetadataValue::U32(v) => Some(*v as usize),
        MetadataValue::I32(v) if *v >= 0 => Some(*v as usize),
        MetadataValue::U64(v) => Some(*v as usize),
        MetadataValue::I64(v) if *v >= 0 => Some(*v as usize),
        _ => None,
    }
}

fn kv_f32(kv: &HashMap<String, MetadataValue>, key: &str) -> Option<f32> {
    match kv.get(key)? {
        MetadataValue::F32(v) => Some(*v),
        MetadataValue::F64(v) => Some(*v as f32),
        MetadataValue::U32(v) => Some(*v as f32),
        _ => None,
    }
}

fn kv_str(kv: &HashMap<String, MetadataValue>, key: &str) -> Option<String> {
    match kv.get(key)? {
        MetadataValue::String(s) => Some(s.clone()),
        _ => None,
    }
}

impl Qwen35ModelSpec {
    /// Parses `Qwen35ModelSpec` dynamically from an open `GgufFile` (zero hard-coded dims).
    pub fn from_gguf(gguf: &GgufFile) -> io::Result<Self> {
        let arch = kv_str(&gguf.kv, "general.architecture").unwrap_or_else(|| "qwen35".to_string());
        let get_u = |suffix: &str| -> Option<usize> {
            kv_usize(&gguf.kv, &format!("{arch}.{suffix}"))
                .or_else(|| kv_usize(&gguf.kv, &format!("qwen35.{suffix}")))
                .or_else(|| kv_usize(&gguf.kv, &format!("qwen3.{suffix}")))
        };
        let get_f = |suffix: &str| -> Option<f32> {
            kv_f32(&gguf.kv, &format!("{arch}.{suffix}"))
                .or_else(|| kv_f32(&gguf.kv, &format!("qwen35.{suffix}")))
                .or_else(|| kv_f32(&gguf.kv, &format!("qwen3.{suffix}")))
        };

        let embd = gguf.tensors.get("token_embd.weight").ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "Missing `token_embd.weight` in Qwen3.5 GGUF",
            )
        })?;
        let hidden_size = get_u("embedding_length")
            .or_else(|| embd.dims.first().copied())
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "Cannot determine hidden_size")
            })?;
        let vocab_size =
            embd.dims.get(1).copied().ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "Invalid token_embd dims")
            })?;

        let num_layers = get_u("block_count").unwrap_or_else(|| {
            let mut n = 0usize;
            while gguf
                .tensors
                .contains_key(&format!("blk.{n}.attn_norm.weight"))
            {
                n += 1;
            }
            n
        });
        if num_layers == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Qwen3.5 GGUF contains 0 transformer blocks",
            ));
        }

        let intermediate_size = get_u("feed_forward_length")
            .or_else(|| {
                gguf.tensors
                    .get("blk.0.ffn_gate.weight")
                    .and_then(|t| t.dims.get(1).copied())
            })
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Cannot determine intermediate_size",
                )
            })?;

        let n_q_heads = get_u("attention.head_count").unwrap_or(16);
        let n_kv_heads = get_u("attention.head_count_kv").unwrap_or(4);
        let head_dim = get_u("attention.key_length").unwrap_or(256);
        let rope_dims = get_u("rope.dimension_count").unwrap_or(head_dim / 4);
        let rope_theta = get_f("rope.freq_base").unwrap_or(10_000_000.0);
        let rms_norm_eps = get_f("attention.layer_norm_rms_epsilon").unwrap_or(1e-6);

        let ssm_k_heads = get_u("ssm.group_count").unwrap_or(16);
        let ssm_v_heads = get_u("ssm.time_step_rank").unwrap_or(32);
        let ssm_head_dim = get_u("ssm.state_size").unwrap_or(128);
        let ssm_conv_kernel = get_u("ssm.conv_kernel").unwrap_or(4);

        let tie_word_embeddings = !gguf.tensors.contains_key("output.weight");
        let full_attn_interval = get_u("full_attention_interval").unwrap_or(4).max(1);

        let mut layer_kinds = Vec::with_capacity(num_layers);
        for il in 0..num_layers {
            let is_gdn = gguf
                .tensors
                .contains_key(&format!("blk.{il}.ssm_out.weight"));
            let is_gqa = gguf
                .tensors
                .contains_key(&format!("blk.{il}.attn_q.weight"));
            if is_gdn {
                layer_kinds.push(Qwen35LayerKind::Gdn);
            } else if is_gqa || (il + 1) % full_attn_interval == 0 {
                layer_kinds.push(Qwen35LayerKind::GatedGqa);
            } else {
                layer_kinds.push(Qwen35LayerKind::Gdn);
            }
        }

        Ok(Self {
            arch,
            num_layers,
            hidden_size,
            intermediate_size,
            vocab_size,
            n_q_heads,
            n_kv_heads,
            head_dim,
            rope_dims,
            rope_theta,
            rms_norm_eps,
            ssm_k_heads,
            ssm_v_heads,
            ssm_head_dim,
            ssm_conv_kernel,
            tie_word_embeddings,
            layer_kinds,
        })
    }
}

/// Telemetry emitted after Stage-1 NeuralRAG finishes (and after all ephemeral buffers are dropped!).
#[derive(Clone, Debug, Default)]
pub struct RagTelemetry {
    pub mode_label: String,
    pub used_qwen35_neural: bool,
    pub layers_streamed: usize,
    pub raw_tokens: usize,
    pub kept_tokens: usize,
    pub chunks_total: usize,
    pub chunks_reranked: usize,
    pub chunks_selected: usize,
    pub stage0_ms: f64,
    pub stage1_neural_ms: f64,
    pub total_stage1_ms: f64,
    pub peak_metal_delta_bytes: u64,
    pub retained_metal_delta_bytes: u64,
}

impl RagTelemetry {
    pub fn compression_ratio(&self) -> f64 {
        if self.kept_tokens == 0 {
            1.0
        } else {
            (self.raw_tokens as f64) / (self.kept_tokens as f64)
        }
    }
}
