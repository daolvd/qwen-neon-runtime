//! Core Qwen4-35B-A3B architecture constants, prefill modes, and weight arena descriptors.

use std::collections::HashMap;

use crate::gguf::GgmlType;

pub const HIDDEN_SIZE: usize = 2048;
pub const HC_STREAMS: usize = 4;
pub const HC_DIM: usize = HIDDEN_SIZE * HC_STREAMS; // 8192
pub const HC_LOW_RANK: usize = 256;
pub const INTER_SIZE: usize = 512;
pub const NUM_TRUNK_LAYERS: usize = 40;
pub const NUM_CLUSTERS: usize = 10; // 10 Super-Blocks of `[3 x GDN + 1 x QSA]`
pub const MTP_LAYER_IDX: usize = 40;
pub const NUM_EXPERTS: usize = 256;
pub const TOP_K_EXPERTS: usize = 8;
pub const VOCAB_SIZE: usize = 248_320;
pub const SHORTLIST_VOCAB: usize = 49_152;
pub const DYN_SHORTLIST_CAP: usize = 512;
pub const MAX_SHORTLIST_VOCAB: usize = SHORTLIST_VOCAB + DYN_SHORTLIST_CAP; // 49,664 (16-row & 256-row aligned!)
pub const MAX_BATCH: usize = 8; // Phase B3: up to 8-Node Depth-4 Adaptive Speculative Tree!
pub const PREFILL_MAX_BATCH: usize = 64; // Phase B5: Layer-Wise Batched Prefill (`B = 64`, `simdgroup_matrix 8x8`, `+0.004 GiB` RAM)!
pub const RING_SLOTS: usize = 9; // Phase B3: Z_9 Modular Ring (1 committed + up to 8 speculative working slots, 0 memcpy!)

// Gated DeltaNet constants (`30` layers)
pub const GDN_K_HEADS: usize = 16;
pub const GDN_V_HEADS: usize = 32;
pub const GDN_HEAD_DIM: usize = 128;
pub const GDN_CONV_DIM: usize = 8192;
pub const GDN_STATE_ELEMENTS: usize = GDN_V_HEADS * GDN_HEAD_DIM * GDN_HEAD_DIM; // 524,288 (`1 MiB` in FP16)
pub const GDN_STATE_SLOT_BYTES: usize = GDN_STATE_ELEMENTS * 2; // 1,048,576 B (1 MiB FP16)
pub const GDN_CONV_HIST_FLOATS: usize = 3 * GDN_CONV_DIM; // 24,576 (`96 KiB` FP32)
pub const GDN_CONV_SLOT_BYTES: usize = GDN_CONV_HIST_FLOATS * 4; // 98,304 B

// PLE conv ring (`1` layer: `layers.1.ple`)
pub const PLE_CONV_HIST_FLOATS: usize = 9 * HC_DIM; // 73,728
pub const PLE_CONV_SLOT_BYTES: usize = PLE_CONV_HIST_FLOATS * 4; // 294,912 B

// QSA constants (`10` trunk layers + `1` MTP layer = `11` layers)
pub const NUM_QSA_TOTAL: usize = 11;
pub const QSA_Q_HEADS: usize = 16;
pub const QSA_KV_HEADS: usize = 2;
pub const QSA_HEAD_DIM: usize = 256;
pub const QSA_ROPE_DIMS: usize = 64;
pub const IDX_Q_HEADS: usize = 4;
pub const IDX_HEAD_DIM: usize = 128;
pub const IDX_KPOOL: usize = 4;
pub const IDX_TOP_BLOCKS: usize = 512; // 2048 / 4
pub const MTP_KV_SLIDING_CAP: usize = 2056; // 64 Sink + 1,992 Local ring (8 speculative slack slots) for `blk.40` MTP
pub const IDX_RAW_RING_SLOTS: usize = 512; // 512-slot circular ring for aligned `qsa_sub = 256` Block-4 pooling (`2.75 MiB` total!)

/// Phase C9 Tri-Mode Prefill:
/// - `Normal`: 100% Exact (`Top-8` MoE + `512`-block/`2,048`-tok QSA + `FP32` accumulation + Layer-First `M <= 4,608`).
/// - `Turbo`: Keeps 100% tokens (`M <= 4,608` Layer-First + Body `Top-3` MoE + Body `128`-block/`512`-tok QSA + `FP16` bulk GEMM/MoE;
///   preserves Exact `Top-8` + `512`-block QSA + `FP32` on Head Sink, Final Question Tail & Decode).
/// - `UltraTurbo`: Question-Aware **Sparse-Attention Block-32 Pre-Filter** (`~43%` kept on prompts `> 2K`, `< 10 ms` on 6 NEON P-Cores,
///   combining IDF Query×Key + Bigram + `token_embd` Cosine + Self-Information Entropy + Structural Anchors + ±1 Halo) fed into full
///   Turbo GPU pipeline -> **`~1,000+ tok/s` effective Prefill on 16K–128K** + faster Decode (`~2×` shorter KV)!
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefillMode {
    Normal,
    Turbo,
    UltraTurbo,
}

impl Default for PrefillMode {
    fn default() -> Self {
        Self::Normal
    }
}

impl PrefillMode {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "normal" | "standard" | "exact" | "thuong" | "thường" | "default" => {
                Some(Self::Normal)
            }
            "turbo" | "adaptive" | "balanced" | "fast" | "tubo" => Some(Self::Turbo),
            "ultra" | "ultra-turbo" | "ultraturbo" | "ultra_turbo" | "ultratubo" => {
                Some(Self::UltraTurbo)
            }
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::Turbo => "turbo",
            Self::UltraTurbo => "ultra",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Normal => "Exact (Full Top-8 · ε=0 · Coding/Reasoning)",
            Self::Turbo => "Adaptive (Cumulative-MoE · ε=0.001 · 100% Tokens)",
            Self::UltraTurbo => "Ultra-Turbo (Sparse Filter · ε=0.01 · ~1000 tok/s)",
        }
    }

    #[inline]
    pub fn default_gate_eps(self) -> f32 {
        match self {
            Self::Normal => 0.0f32,      // Exact Attention: 0 omitted Top-K cold pages
            Self::Turbo => 0.001f32,     // Error-Bounded Adaptive: <= 0.1% omitted Top-K mass
            Self::UltraTurbo => 0.01f32, // Turbo: <= 1.0% omitted Top-K mass
        }
    }

    #[inline]
    pub fn is_turbo_gpu(self) -> bool {
        matches!(self, Self::Turbo | Self::UltraTurbo)
    }

    #[inline]
    pub fn uses_sparse_filter(self) -> bool {
        matches!(self, Self::UltraTurbo)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ArenaTensor {
    pub offset: u64,
    pub byte_len: usize,
    pub ggml_type: GgmlType,
}

#[derive(Clone, Copy)]
pub struct HcWeights {
    pub norm: ArenaTensor,                // F32 [8192]
    pub down_inject: Option<ArenaTensor>, // [8192 -> 260]
    pub down_only: Option<ArenaTensor>,   // [8192 -> 256]
    pub up: ArenaTensor,                  // [256 -> 8192]
}

#[derive(Clone, Copy)]
pub struct GdnLayerWeights {
    pub qkv_gate: ArenaTensor,   // [2048 -> 12288]
    pub beta_alpha: ArenaTensor, // [2048 -> 64]
    pub conv1d: ArenaTensor,     // F32 [4, 8192]
    pub dt_bias: ArenaTensor,    // F32 [32]
    pub ssm_a: ArenaTensor,      // F32 [32]
    pub ssm_norm: ArenaTensor,   // F32 [128]
    pub ssm_out: ArenaTensor,    // [4096 -> 2048]
    pub gdn_idx: usize,          // 0..29
}

#[derive(Clone, Copy)]
pub struct QsaLayerWeights {
    pub attn_q: ArenaTensor,      // [2048 -> 8192]
    pub attn_k: ArenaTensor,      // [2048 -> 512]
    pub attn_v: ArenaTensor,      // [2048 -> 512]
    pub attn_q_norm: ArenaTensor, // F32 [256]
    pub attn_k_norm: ArenaTensor, // F32 [256]
    pub attn_output: ArenaTensor, // [4096 -> 2048]
    pub idx_q_proj: ArenaTensor,  // BF16 [2048 -> 512]
    pub idx_k_proj: ArenaTensor,  // BF16 [2048 -> 128]
    pub idx_q_norm: ArenaTensor,  // F32 [128]
    pub idx_k_norm: ArenaTensor,  // F32 [128]
    pub qsa_idx: usize,           // 0..9 for trunk, 10 for blk.40 MTP
}

#[derive(Clone, Copy)]
pub enum SublayerKind {
    Gdn(GdnLayerWeights),
    Qsa(QsaLayerWeights),
}

#[derive(Clone, Copy)]
pub struct PleLayerWeights {
    pub ple_key: ArenaTensor,        // BF16 [2048 -> 8192]
    pub ple_value: ArenaTensor,      // BF16 [2048 -> 2048]
    pub ple_norm_key: ArenaTensor,   // F32 [8192]
    pub ple_norm_query: ArenaTensor, // F32 [8192]
    pub ple_norm_conv: ArenaTensor,  // F32 [8192]
    pub ple_conv1d: ArenaTensor,     // BF16 [4, 1, 8192]
}

#[derive(Clone)]
pub struct TrunkLayerWeights {
    pub hc_attn: HcWeights,
    pub sublayer: SublayerKind,
    pub hc_ffn: HcWeights,
    pub router_inp: ArenaTensor,      // F32 [2048 -> 256]
    pub shexp_gate_inp: ArenaTensor,  // F32 [2048 -> 1]
    pub shexp_gate: ArenaTensor,      // [2048 -> 512]
    pub shexp_up: ArenaTensor,        // [2048 -> 512]
    pub shexp_down: ArenaTensor,      // [512 -> 2048]
    pub ple: Option<PleLayerWeights>, // Some on layer 1
}

#[derive(Clone)]
pub struct MtpBlockWeights {
    pub enorm: ArenaTensor,   // F32 [2048]
    pub hnorm: ArenaTensor,   // F32 [8192]
    pub eh_proj: ArenaTensor, // Q4_K [4096 -> 2048]
    pub hc_attn: HcWeights,
    pub qsa: QsaLayerWeights, // qsa_idx = 10
    pub hc_ffn: HcWeights,
    pub router_inp: ArenaTensor,
    pub shexp_gate_inp: ArenaTensor,
    pub shexp_gate: ArenaTensor,
    pub shexp_up: ArenaTensor,
    pub shexp_down: ArenaTensor,
    pub hc_head: HcWeights,
    pub exps_packed_base: u64, // 256 MTP experts packed contiguously inside `core_arena` (supports mixed Q4_K + Q6_K!)
    pub exp_stride: usize,
    pub gate_bytes: u32,
    pub up_bytes: u32,
    pub down_bytes: u32,
    pub gate_type: u32,
    pub up_type: u32,
    pub down_type: u32,
    pub resident_expert_ids: Vec<usize>,
}

#[derive(Clone)]
pub struct ShortlistWeights {
    pub head_q6k_offset: u64, // [49664, 2048] output.weight quant (`head_row_bytes` per row!)
    pub head_row_bytes: usize,
    pub embd_bf16_offset: u64, // [49664, 2048] BF16 (`194.00 MiB`) or Q8_0 (`103.06 MiB`)
    pub embd_is_q8: bool,
    pub has_embd: bool,
    pub ids_u32_offset: u64, // [49664] u32 (`194 KiB`)
    pub ids_vec: Vec<u32>,
    pub tok_to_sl: HashMap<u32, usize>,
    pub dyn_cursor: usize,
    pub dyn_populated: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeadEvalMode {
    /// Intermediate prefill chunks: snapshot `RES_HC -> H_NEXTN_SNAPS` ONLY, skipping `output_hc + 417 MB LM Head + argmax`!
    SkipLogits,
    /// Fast Decode Verify: run `Stage-1 49K Shortlist Head` (`HW 0.72 ms`) with exact single-slot `248K` fallback on demand!
    ShortlistStage1,
    /// Exact Full `248,320`-Vocab `Q6_K` LM Head (`WikiText-2` PPL/KL & Top-8 reference mode).
    Full248K,
}
