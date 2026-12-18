//! Qwen4-35B-A3B V2 Metal GPU Inference Engine.
//!
//! Organized into cohesive submodules by responsibility:
//! - [`config`]: Model architecture constants, [`PrefillMode`], and weight descriptors
//! - [`layout`]: Zero-copy Metal activation arena layouts (`Decode`, `B=64`, `Macro`)
//! - [`expert_cache`]: Multi-bank 2-class GDSF expert slab cache & `F_NOCACHE` NVMe streaming
//! - [`markov_preloader`]: Multi-hop router subspace & dual-phase trajectory preloader
//! - [`scheduler`]: Modular `Z_R` speculative tree-ring schedule & adaptive tree governor
//! - [`loader`]: Multi-shard GGUF loading, `Q8_0` core-arena packing & state lifecycle
//! - [`trunk`]: Shared GPU layer/sublayer encoders & miss-info telemetry
//! - [`prefill_b64`]: Classic `B <= 64` zero-staging layer-wise prefill
//! - [`prefill_macro`]: Super-chunk layer-first macro-prefill & Swap-Wear Guard
//! - [`verify_decode`]: Speculative verify, chained `blk.40` MTP / DFlash2 drafting & sampling
//! - [`verify_suite`]: Metal GPU vs ARM64 NEON numerical parity suite
//! - [`runner`]: CLI chat & multi-needle verification runners

#![allow(dead_code, clippy::too_many_arguments, clippy::needless_range_loop)]

mod async_prefetch;
pub mod config;
pub mod continuous_batch;
pub mod core_cache;
pub mod expert_cache;
pub mod expert_predictor;
pub mod layer_scratch;
mod layer_stream_decode;
pub mod layout;
mod loader;
pub mod markov_preloader;
mod prefill_active_tiled;
mod prefill_b64;
mod prefill_macro;
pub mod prefix_cache;
pub mod repetition_guard;
mod route_trace;
pub mod runner;
pub mod scheduler;
pub mod swap_watchdog;
mod trunk;
mod verify_decode;
pub mod verify_suite;

use std::collections::HashMap;
use std::fs::File;

use crate::dflash2_metal::DFlash2MetalDrafter;
use crate::dflash2_neon::StrataPromptLookupDrafter;
use crate::gguf::GgmlType;
use crate::io_cache::{MetalKvSlabCache, PleNgramEngine};
use crate::memory_budget::{DrafterMode, MemoryBudgetPlan};
use crate::metal_backend::{DeviceProfile, MetalContext, SharedMetalArena};
use crate::tokenizer_qwen4::Qwen4Tokenizer;

#[allow(unused_imports)]
pub use config::{
    ArenaTensor, GdnLayerWeights, HcWeights, HeadEvalMode, MtpBlockWeights, PleLayerWeights,
    PrefillMode, QsaLayerWeights, ShortlistWeights, SublayerKind, TrunkLayerWeights,
    DYN_SHORTLIST_CAP, GDN_CONV_DIM, GDN_CONV_HIST_FLOATS, GDN_CONV_SLOT_BYTES, GDN_HEAD_DIM,
    GDN_K_HEADS, GDN_STATE_ELEMENTS, GDN_STATE_SLOT_BYTES, GDN_V_HEADS, HC_DIM, HC_LOW_RANK,
    HC_STREAMS, HIDDEN_SIZE, IDX_HEAD_DIM, IDX_KPOOL, IDX_Q_HEADS, IDX_RAW_RING_SLOTS,
    IDX_TOP_BLOCKS, INTER_SIZE, MAX_BATCH, MAX_SHORTLIST_VOCAB, MTP_KV_SLIDING_CAP, MTP_LAYER_IDX,
    NUM_CLUSTERS, NUM_EXPERTS, NUM_QSA_TOTAL, NUM_TRUNK_LAYERS, PLE_CONV_HIST_FLOATS,
    PLE_CONV_SLOT_BYTES, PREFILL_MAX_BATCH, QSA_HEAD_DIM, QSA_KV_HEADS, QSA_Q_HEADS, QSA_ROPE_DIMS,
    RING_SLOTS, SHORTLIST_VOCAB, TOP_K_EXPERTS, VOCAB_SIZE,
};
pub use continuous_batch::{CbKvPagePool, CbTokenSpec, CB_MAX_SLOTS};
pub use core_cache::CoreCacheConfig;
pub use expert_cache::{MetalExpertSlabCache, TRANSIENT_BYPASS_SLOTS};
pub use expert_predictor::ExpertTrajectoryPredictor;
#[allow(unused_imports)]
pub use layout::{
    act_arena_bytes_for_blocks, act_off, align_up_pow2, build_act_layout, build_act_layout_ext,
    ActLayout, ArenaBuf, ACT_ARENA_SCORES_BASE, ACT_ARENA_TOTAL_BYTES, ALIGN_METAL_VEC,
    DECODE_ACT_LAYOUT, MAX_UNIQUE_MOE_TASKS, PREFILL_ACT_LAYOUT, QSA_MAX_SEL_STRIDE,
};
pub use markov_preloader::MarkovSubspacePreloader;
#[allow(unused_imports)]
pub use prefix_cache::{PrefixCacheConfig, PrefixCacheStats, PrefixStateCache};
#[allow(unused_imports)]
pub use repetition_guard::{
    EscalationEvent, EscalationReason, RepetitionTopKEscalator, StepUncertainty,
    TopKEscalationConfig,
};
#[allow(unused_imports)]
pub use runner::{
    run_kv_ssd_needle_test, run_multi_needle_code_zero_write_test, run_real_chat_generation,
    run_real_chat_generation_with_budget, run_real_chat_generation_with_options, ChatRunOptions,
};
pub use scheduler::{AdaptiveTreeGovernor, TreeRingSchedule};
#[allow(unused_imports)]
pub use swap_watchdog::{
    SwapPressureLevel, SwapWatchdog, SwapWatchdogConfig, SwapWatchdogDecision, SwapWatchdogStats,
};
pub use verify_suite::run_metal_vs_neon_verify_suite;

/// Ephemeral multimodal prefill overlay holding 3D M-RoPE `(T, H, W, 0)` coordinates and
/// `[N_vis, 2048]` visual embeddings active ONLY during a multimodal prefill call.
pub(crate) struct ActiveMultimodalPrefill {
    pub(crate) base_pos: usize,
    pub(crate) prev_rope_pos_delta: i32,
    pub(crate) pos_thw: Vec<[u32; 4]>,
    pub(crate) visual_slot: Vec<Option<usize>>,
    pub(crate) visual_embs: Vec<[f32; HIDDEN_SIZE]>,
}

/// V2 100% Metal GPU `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` + `20.5B N-gram` + `1-Buffer Chained blk.40 MTP` Engine:
/// - **Context in Unified Memory RAM (`context_arena`)**: Zero-Copy 5-Slot `FP16` GDN State Ring + 11-Layer `INT8 Group-64` QSA KV + GPU Block-4 Lightning Indexer (`max_seq = 8,192`, `0` byte `memcpy` on commit/rollback!).
/// - **10 Super-Blocks (`[3×GDN + 1×QSA]`) + Async Multi-Layer NVMe Preload + Adaptive 40-Layer Single-Command-Buffer Fusion**.
/// - **1-Command-Buffer Chained `K=3` Native `blk.40` MTP (`32,768` Hot-Vocab Shortlist, `0` CPU syncs!)** overlapped with background NVMe cache warming!
pub struct Qwen4RealEngine {
    pub metal: MetalContext,
    pub device_profile: DeviceProfile,
    pub budget_plan: MemoryBudgetPlan,
    pub core_arena: SharedMetalArena,
    pub act_arena: SharedMetalArena,
    pub context_arena: SharedMetalArena,
    pub expert_cache: MetalExpertSlabCache,
    pub kv_slab: MetalKvSlabCache,
    pub markov_preloader: MarkovSubspacePreloader,
    pub expert_predictor: Option<ExpertTrajectoryPredictor>,
    pub(crate) trace_collector: Option<expert_predictor::trace::TraceCollector>,
    pub(crate) trace_active_doc_id: u32,
    pub ple_engine: std::sync::Arc<PleNgramEngine>,
    pub tokenizer: Qwen4Tokenizer,

    shard1_file: File,
    tok_embd_abs_offset: u64,
    tok_embd_type: GgmlType,
    tok_embd_row_bytes: usize,
    tok_embd_cache: HashMap<u32, [f32; HIDDEN_SIZE]>,
    tok_embd_cache_cap: usize,

    pub layers: Vec<TrunkLayerWeights>,
    pub output_hc: HcWeights,
    pub output_weight: ArenaTensor,
    pub shortlist: ShortlistWeights,
    pub mtp: Option<MtpBlockWeights>,
    pub dflash2: Option<DFlash2MetalDrafter>,
    pub drafter_mode: DrafterMode,
    dflash2_pending_inject: Option<(usize, usize)>,
    last_verify_sync_misses: usize,

    // Context Arena byte bases (all 256-byte & 16KB aligned!)
    gdn_s_ring_base: usize,
    gdn_conv_ring_base: usize,
    ple_ring_base: usize,
    qsa_kv_base: usize,
    qsa_kv_mtp_base: usize,
    qsa_idx_raw_base: usize,
    qsa_idx_pool_base: usize,
    qsa_iir_base: usize,
    qsa_page_table_base: usize,
    qsa_cold_pt_base: usize,

    // Zero-Copy Runtime State (Dynamic Context Growth: `kv_ram_cap` -> x2 -> `max_seq <= 1M`!)
    pub kv_ram_cap: usize,               // Hot RAM KV cap per trunk QSA layer
    pub max_seq: usize, // Logical max sequence ceiling (up to `1,048,576` = 1M tokens!)
    pub allocated_logical_seq: usize, // Currently allocated growable suffix token capacity
    pub allocated_logical_blocks: usize, // Currently allocated Block-4 indexer capacity
    pub allocated_logical_pages: usize, // Currently allocated 16-token page-table capacity
    pub ring_slots: usize, // Dynamic modular GDN/Conv/PLE ring slots (`9` <=20G, `17` 24-64G, `33` 80G+)
    pub cb_max_slots: usize, // RAM-scaled Continuous Batching concurrency cap (`1..=32`)
    pub last_cb_logits_offset: usize, // Active CB logits byte offset in `act_arena`
    pub last_cb_argmax_offset: usize, // Active CB argmax slots byte offset in `act_arena`
    pub ring_slot: usize, // 0..ring_slots committed slot in all 30 GDN + 1 PLE rings!
    pub committed_tokens: Vec<u32>,
    pub lookup_drafter: StrataPromptLookupDrafter,
    pub tree_gov: AdaptiveTreeGovernor,
    mtp_cached_pos0: Option<(usize, u32)>,
    pending_mtp_kv: Vec<(u32, usize, [f32; HC_DIM])>,
    pending_warm_misses: Vec<(usize, usize)>,
    pub last_high_mass_bitmap: [u32; 40 * 8],
    pub warm_fused_mode: bool,
    pub prefill_mode: PrefillMode,
    pub kv_eps_override: Option<f32>,
    pub last_prefill_raw_tokens: usize,
    pub last_prefill_kept_tokens: usize,
    pub last_prefill_filter_ms: f64,

    // Native Vision 3D M-RoPE state (`0` / `None` for pure text prompts -> zero overhead!)
    pub(crate) rope_pos_delta: i32,
    pub(crate) active_mm: Option<ActiveMultimodalPrefill>,

    // Telemetry & 2-Stage Head State
    pub last_head_used_shortlist: bool,
    pub prof_trunk_gpu_ms: f64,
    pub prof_lm_head_ms: f64,
    pub prof_nvme_ms: f64,
    pub prof_ple_cpu_ms: f64,
    pub prof_mtp_draft_ms: f64,
    pub prof_commit_ms: f64,
    pub stat_fused_passes: usize,
    pub stat_layer_stream_passes: usize,
    pub stat_cluster_replays: usize,
    pub stat_tree_alt_hits: usize,
    pub stat_shortlist_fast_hits: usize,
    pub stat_lookahead_loaded: u64,
    pub stat_lookahead_hits: u64,
    pub stat_horizon_loaded: u64,
    pub stat_horizon_hits: u64,
    pub split_moe_overlap: bool,
    pub spec_max_draft: Option<usize>,
    pub dflash_full_vocab: Option<bool>,
    pub prof_split_overlap_saved_ms: f64,
    pub prof_la_overrun_ms: f64,
    pub prof_pred_cpu_ms: f64,
    pub stat_split_overlap_layers: u64,
    pub stat_stream_unique_experts: u64,
    pub stat_stream_cold_experts: u64,
    pub(super) lookahead_overrun_ema_ms: f64,
    pub(super) lookahead_adaptive_width: usize,
    pub prefix_cache: PrefixStateCache,
    pub swap_watchdog: SwapWatchdog,
    pub(super) decode_layer_stream_active: bool,
    pub(super) decode_low_miss_streak: u8,
}
