# Technical Details — Implemented Optimizations & Impact

A concise engineering index of every technique implemented in **`qwen4-neon`**, where it lives in the codebase, and its measured practical effect on **Apple M3 Pro (`18 GiB` Unified Memory, 14-Core Metal GPU, `150 GB/s`)**.

---

## 1. Unified Memory & Zero-Swap Engineering

| Technique | Module(s) | Practical Impact |
| :--- | :--- | :--- |
| **File-Backed CoW `.q4core` (`mmap`)** | `src/real_engine/core_cache.rs`, `src/metal_backend.rs` | Maps packed `core_arena` (`2.15–2.78 GiB`) cleanly from disk via `MAP_PRIVATE` + `MTLBuffer NoCopy`. Cuts cold startup from `5.45s` → **`0.21–0.31s`** (`~0.8 ms` mmap) with **`0 B` swap writes** for Core weights. |
| **Direct `MAP_ANON` Expert Arena + `SwapWatchdog` Idle Release** | `src/real_engine/swap_watchdog.rs`, `src/real_engine/expert_cache.rs` | Bypasses macOS `libmalloc` (which pins freed large blocks in swap). On idle under swap pressure, drops the entire unpinned expert bank via `munmap` and recreates a demand-zero arena while keeping live KV intact: idle footprint drops **`6.20 GiB` → `0.46–0.58 GiB` (`RSS ~8 MiB`)**. |
| **Continuous Parametric RAM Budget Solver** | `src/memory_budget.rs`, `src/config.rs` | Computes exact Zone 1, Zone 2, KV, and PLE splits from live `recommendedMaxWorkingSetSize`, free RAM, and swap pressure (`--ram auto` or `--ram <N>gb`), preventing OOM/thrashing across 8 GiB–192 GiB Macs. |
| **Zero-Write Cold KV Cache (`V_INT8 ↔ V_INT4`) + Block-4 Indexer** | `src/io_cache.rs`, `src/fa4_neon.rs` | Compresses Cold KV to INT4 in RAM (`0 B` SSD writes by default) and dynamically grows logical context `4K → 1M` tokens with GPU Block-4 Lightning Indexer sparse selection (`> 2,048` ctx, `2/2` NIAH 3K PASS). |

---

## 2. NVMe MoE Streaming & Expert Trajectory Prediction

| Technique | Module(s) | Practical Impact |
| :--- | :--- | :--- |
| **`16 KiB`-Aligned `.q4exp` + LBA-Coalesced `F_NOCACHE` `pread`** | `src/gguf.rs`, `src/real_engine/async_prefetch.rs` | Aligns all `10,240` experts to NVMe pages with `F_NOCACHE` and coalesces contiguous LBA runs across parallel workers — eliminating OS page-cache bloat and maximizing SSD throughput. |
| **Unified 2-Zone Expert Cache (`Zone 1 SLRU` + `Zone 2 Ping-Pong`)** | `src/real_engine/expert_cache.rs`, `src/real_engine/layer_scratch.rs` | Keeps hot experts protected in Zone 1 (`75%` Protected / `25%` Probationary + Lagrange-GDSF) while streaming transient cold experts through `2×32` Ping-Pong Zone 2 scratch; heavy hitters promote via in-RAM `memcpy` (`0` extra SSD reads). |
| **Zero-Replay Split Resident/Cold GPU+NVMe Overlap** | `src/real_engine/layer_stream_decode.rs` | Partitions each layer's routed experts into resident and missing sets: launches Metal compute on resident experts immediately while missing experts stream asynchronously from NVMe — hiding **`~11–14 ms/pass`** GPU compute behind I/O with **`0` cluster replays**. |
| **Learned `list-5` Expert Trajectory Predictor (`.q4pred`)** | `src/real_engine/expert_predictor.rs`, `trainer.rs`, `src/bin/route_sim.rs` | `Q8_0` low-rank MLP (`2048→R→256×5`, `16.7–33.2 MiB`, `< 0.08 ms/layer` on NEON) forecasts Top-8 experts **`d = 1..5` layers ahead** to prefetch `d=1` into Zone 2 and `d=2..5` into Zone 1 Probationary — strictly lossless (never alters router decisions). Includes AMX trainer and offline cache simulator `route_sim`. |
| **Compact-Active-Tiled 0-Staging Macro-Prefill** | `src/real_engine/prefill_active_tiled.rs`, `src/real_engine/prefill_macro.rs` | Groups prefill tokens by unique expert (1-Pass CSR / Active-Tiled `B ≤ 512`) with `simdgroup_matrix<half, 8, 8>` and 32-bank SRAM IQ-LUTs — lifting `pp512` to **`240–328 tok/s`**. |

---

## 3. Speculative Decoding, Metal 3.1 Kernels & Quality Guards

| Technique | Module(s) | Practical Impact |
| :--- | :--- | :--- |
| **`blk.40` Native MTP Tree (Dynamic `Q2_K`) + `DFlash2` Drafter** | `src/real_engine/verify_decode.rs`, `src/dflash2_metal.rs`, `src/real_engine/scheduler.rs` | Quantizes all `256` MTP experts to `Q2_K` on load (saving **`~276 MiB` RAM** with 100% lossless target verification), yielding **`3.3–5.9 tok/pass`** (`1.5–1.6×` faster than `K=1` greedy). Also supports `DFlash2` Metal block drafting and 3/4-gram prompt lookup. |
| **Unified Ring-Buffer Rollback (30×GDN + Conv + PLE)** | `src/real_engine/trunk.rs`, `shaders/verify/gdn.metal` | Tracks recurrent GDN `S_t`, `short-conv1d`, and Layer-2 PLE dilated conv state on a shared ring slot for **O(1) zero-copy commit/rollback** of speculative tree branches. |
| **Fused Metal 3.1 Kernels + Strict Parity Guard** | `shaders/verify/`, `src/real_engine/verify_suite.rs`, `src/bench_suite.rs` | Custom kernels (`QGEMM` Steel `32×64`/`64×128`, Unique-MoE, CSR Prefill, Split-KV8 FA4, GDN WY `C=32`, 49K Shortlist Head) reaching **`139 GB/s`** (`~93%` of M3 Pro's `150 GB/s` bandwidth) with fail-fast parity guards (`cos ≥ 0.99999`, `0 NaN/Inf`). |
| **Adaptive Top-K Escalation & Reverse Downshift Guard** | `src/real_engine/repetition_guard.rs` | Uses zero-overhead live confidence signals (`shortlist_hit`, draft acceptance, loop/think detectors) to escalate `Top-4/6 → Top-8` on hard code/reasoning spans and downshift `Top-8 → Top-7 → Top-6` on easy spans (locked to `Exact Top-8` for JSON `response_format`). |

---

## 4. Local Agent Server, Multimodal Vision & Stage-1 NeuralRAG

| Technique | Module(s) | Practical Impact |
| :--- | :--- | :--- |
| **Native OpenAI Tool Calling & Structured Output** | `src/openai_tools.rs`, `src/json.rs`, `src/ui_server.rs` | Full `/v1/chat/completions` support matching Qwen4's native XML tool template (`tools`, `tool_choice`, **parallel tool calls**, JSON Schema type coercion, `response_format`, SSE `delta.tool_calls`), verified with multi-file autonomous coding agents (`5` parallel tool calls/turn). |
| **Hybrid GDN+QSA Disk-Backed Prefix Snapshot Cache (`.q4pfx`)** | `src/real_engine/prefix_cache.rs` | LRU disk snapshots of full recurrent + attention state (`0 B` permanent GPU RAM) restoring system + tool-schema prefixes in **`4.0–5.3 ms`** plus `0.0 ms` live incremental KV reuse across turns. |
| **Bounded Multi-Client Queue & Prefix-Affinity Scheduler** | `src/server_queue.rs`, `src/ui_server.rs` | Serves concurrent Web UI + agent clients safely (`32` HTTP conns, `429` backpressure, anti-starvation prefix grouping, SSE keepalives, dead-client auto-cancel, `< 1 ms` lock-free `/health` & `/api/status`). |
| **Layer-Stream Metal ViT Vision + macOS ANE OCR** | `src/vision/`, `shaders/qwen4_vision.metal` | Encodes images directly on Metal GPU (`mmproj-F16.gguf`) with interleaved M-RoPE and optional macOS Vision Framework OCR on Apple Neural Engine (`hybrid` / `vit` / `ocr`). |
| **Ephemeral Stage-1 NeuralRAG (`.q4rag`)** | `src/neural_rag/`, `shaders/qwen35_rag.metal` | Hybrid BM25 + `Qwen3.5-4B` Metal layer-stream context compressor with **`0 B` retained Metal memory** after Stage-1 completes. |
