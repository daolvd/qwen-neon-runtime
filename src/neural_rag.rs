//! Stage-1 NeuralRAG Engine (`Qwen3.5-4B` Double-Buffered Layer-Stream + `16 KiB` `.q4rag` Hybrid SSD Index).
//!
//! Strictly ephemeral Metal allocations (`retained_metal_delta == 0 B` after Stage-1 completes),
//! feeding compact retrieved evidence + Document Map into Stage-2 `Qwen4-35B-A3B` (`UD-Q4_K_M`).

pub mod config;
pub mod index;
pub mod loader;
pub mod metal_qwen35;
pub mod mlx_repack;
pub mod pipeline;
pub mod verify;

pub use config::{Qwen35LayerKind, Qwen35ModelSpec, RagConfig, RagMode, RagTelemetry};
pub use index::{
    chunk_text_words, stage0_bm25_funnel, DomainExpertProfile, Q4RagIndex, RetrievedChunk,
    TextChunk,
};
pub use mlx_repack::{repack_mlx_qwen35_to_gguf, MlxRepackSummary};
pub use pipeline::{
    build_q4rag_index, run_stage1_rag, split_prompt_body_and_query, RagIndexBuildSummary,
    RagStage1Output,
};
pub use verify::{build_synthetic_qwen35_gguf, run_verify_rag_suite};
