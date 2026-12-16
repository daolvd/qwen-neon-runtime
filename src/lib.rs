//! `qwen4-neon` library crate: Metal 3.1 + ARM64 NEON + NVMe `F_NOCACHE` inference engine
//! for `Qwen4-35B-A3B` (`UD-Q4_K_M` / `IQ3_XXS`), speculative drafters (`blk.40 MTP-Q2` / `DFlash2`),
//! Dynamic `4K -> 1M` Context, Unified 2-Zone Expert Arena, Vision, and NeuralRAG.

pub mod bench_suite;
pub mod config;
pub mod dflash2_metal;
pub mod dflash2_neon;
pub mod fa4_neon;
pub mod gguf;
pub mod io_cache;
pub mod json;
pub mod layers_neon;
pub mod memory_budget;
pub mod metal_backend;
pub mod neural_rag;
pub mod openai_tools;
pub mod pipeline;
pub mod quant_neon;
pub mod real_engine;
pub mod server_queue;
pub mod tokenizer_qwen4;
pub mod ui_server;
pub mod vision;
