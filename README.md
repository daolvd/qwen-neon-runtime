# `qwen4-neon`

A zero-dependency **Rust + Apple Metal 3.1 + ARM64 NEON** inference engine for **`Qwen4-35B-A3B`** (`30× Gated DeltaNet + 10× QSA`, `4-Stream Hyper-Connections`, `20.5B` Layer-2 PLE N-gram table, and `blk.40` MTP / `DFlash2` speculative drafting) engineered for **Apple Silicon (macOS ARM64)**.

`qwen4-neon` runs a **35B MoE + 20.5B PLE** model inside a **`4–6 GiB` Unified Memory budget** (dropping to **`~0.46–0.58 GiB` idle**) using clean file-backed `.q4core` mapping, `16 KiB`-aligned NVMe `F_NOCACHE` expert streaming, a learned 5-layer expert trajectory predictor (`.q4pred`), speculative tree verification, and an OpenAI-compatible agent server.

> For a concise breakdown of every implemented optimization and its measured effect, see **[`docs/TECHNICAL_DETAILS.md`](docs/TECHNICAL_DETAILS.md)**.

---

## Architecture

### System & Unified Memory Topology

![qwen4-neon Apple Silicon Unified Memory & Zero-Swap MoE Architecture](docs/assets/architecture.svg)

### Zero-Replay Layer-Pipelined Decode Loop

![Zero-Replay Layer-Pipelined Speculative Decode](docs/assets/decode_pipeline.svg)

---

## Repository Layout

```text
.
├── Cargo.toml                 # Zero external Rust crate dependencies
├── build.rs                   # Compiles C/Obj-C FFI bridges & Metal 3.1 shaders (.metallib)
├── docs/
│   ├── TECHNICAL_DETAILS.md   # Concise index of implemented techniques & practical impact
│   └── assets/                # Vector architecture diagrams (SVG)
├── shaders/                   # Metal 3.1 compute kernels (verify/, vision, neural_rag)
├── src/
│   ├── lib.rs / main.rs       # Library root & CLI entrypoint
│   ├── real_engine/           # Core engine (loader, 2-zone SLRU, list-5 predictor, prefill, verify/decode, prefix_cache, swap_watchdog)
│   ├── metal_backend.rs       # Safe Rust RAII wrappers & #[repr(C)] ABI structs
│   ├── metal_bridge.m         # Objective-C ARC bridge to Apple Metal framework
│   ├── quant_neon.rs          # ARM64 NEON quant/dequant, GEMV/GEMM & worker pool
│   ├── iq_exact.c             # Bit-exact C/NEON kernels for GGML IQ quant formats
│   ├── gguf.rs / io_cache.rs  # GGUF/.q4exp loader, POSIX F_NOCACHE, KV slab & PLE N-gram
│   ├── memory_budget.rs       # Continuous Unified Memory planner
│   ├── dflash2_*.rs           # DFlash2 Metal/NEON & prompt-lookup drafters
│   ├── openai_tools.rs        # Native OpenAI tool calling & JSON schema coercion
│   ├── server_queue.rs        # Bounded multi-client queue & prefix-affinity scheduler
│   ├── ui_server.rs           # Zero-dep HTTP/SSE OpenAI API & Telemetry Studio server
│   ├── vision/                # Metal ViT + M-RoPE + macOS ANE OCR
│   ├── neural_rag/            # Stage-1 ephemeral NeuralRAG + .q4rag index
│   └── bin/route_sim.rs       # Offline expert-cache policy simulator
├── benchmarks/                # Benchmark datasets, runner script & M3 Pro reports
├── macos-app/                 # Native Swift 6 macOS companion app (Qwen4Studio)
└── tools/                     # Model preload scripts & NVMe F_NOCACHE micro-benchmark
```

---

## Quick Start

### Prerequisites
- macOS on **Apple Silicon (ARM64)** with Xcode Command Line Tools (`xcrun metal`, `xcrun metallib`, `clang`) and Rust (`cargo`).

### 1. Build & Test
```bash
cargo check --all-targets
cargo test
cargo build --release
```

### 2. Download Models (Trained Predictors + Upstream Base Weights)
Self-trained `.q4pred` expert trajectory predictors and the repacked Stage-1 NeuralRAG model are published on HuggingFace at **[`vanDaniel/qwen4-35b-a3b-neon-predictors`](https://huggingface.co/vanDaniel/qwen4-35b-a3b-neon-predictors)**:

```bash
pip install -U huggingface_hub
mkdir -p models

# 1) Flagship list-5 Expert Trajectory Predictor (33.2 MiB — recommended)
hf download vanDaniel/qwen4-35b-a3b-neon-predictors \
  qwen4_ud_q4km_r256_l5.q4pred \
  --local-dir ./models

# (Optional) Compact rank-128 predictor (16.7 MiB) & Stage-1 NeuralRAG model (2.45 GiB)
hf download vanDaniel/qwen4-35b-a3b-neon-predictors \
  qwen4_ud_q4km_r128_l5.q4pred Qwen3.5-4B-Q4_1.gguf \
  --local-dir ./models

# 2) Official Qwen4 tokenizer assets
python3 tools/preload_models.py --fast-only

# 3) Upstream base Qwen4-35B-A3B weights (pick IQ3_XXS for 4 GiB RAM / speed, or UD-Q4_K_M for max quality):
#    Option A — GSQ-RCO-IQ3_XXS (14.5 GiB) + shared PLE Shard 2/2 (10.7 GiB)
./tools/preload_heavy.sh

#    Option B — UD-Q4_K_M (22.0 GiB) + shared PLE Shard 2/2
hf download unsloth/Qwen4-35B-A3B-GGUF \
  UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --local-dir ./models
ln -sf ../UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf \
  models/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf
```

### 3. Repack `16 KiB`-Aligned `.q4exp` & Verify Metal Parity
```bash
# Repack experts locally (~15–25s on Apple Silicon NVMe)
./target/release/qwen4-neon repack \
  models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  models/routed_experts.q4exp

# Verify bit/numerical parity (Metal GPU vs ARM64 NEON)
./target/release/qwen4-neon \
  --model models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --ple models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf \
  --q4exp models/routed_experts.q4exp \
  verify-metal
```

### 4. Run OpenAI API Server / Telemetry Studio or CLI Chat
```bash
# OpenAI-compatible Server (http://127.0.0.1:7860/v1) + Telemetry Studio UI (IQ3_XXS, Top-8 exact)
./target/release/qwen4-neon \
  --model models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --ple models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf \
  --q4exp models/routed_experts.q4exp \
  --predictor models/qwen4_ud_q4km_r256_l5.q4pred \
  ui --port 7860 --ram 4.5gb --top-k 8

# High-Quality UD-Q4_K_M CLI Chat (Top-8 exact + list-5 predictor)
./target/release/qwen4-neon \
  --model models/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --ple models/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf \
  --q4exp models/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M.q4exp \
  --predictor models/qwen4_ud_q4km_r256_l5.q4pred \
  chat "Write a clean Rust binary search implementation with unit tests." \
  --ram 6.5gb --top-k 8 --max-tokens 256
```

### 5. Run Full 6-Pillar Benchmark Suite
```bash
./target/release/qwen4-neon \
  --model models/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --ple models/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf \
  --q4exp models/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M.q4exp \
  --predictor models/qwen4_ud_q4km_r256_l5.q4pred \
  bench-suite all --quick --ram 6.5gb --top-k 8
```

---

## Verified Benchmarks (Apple M3 Pro · `18 GiB` Unified Memory)

Full reports: [`benchmarks/REPORT_Q4KM_20261216.md`](benchmarks/REPORT_Q4KM_20261216.md), [`benchmarks/REPORT_IQ3_TOPK8.md`](benchmarks/REPORT_IQ3_TOPK8.md), and [`benchmarks/LATEST_BENCHMARK_REPORT.md`](benchmarks/LATEST_BENCHMARK_REPORT.md).

| Configuration (`Qwen4-35B-A3B`) | Active RAM (`Mach`) | Idle RAM | `pp512` (tok/s) | `tg80` Warm (tok/s) | `WikiText-2 PPL` | `HumanEval / MBPP` | `NIAH 3K` |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `UD-Q4_K_M` · `Top-8` exact + `list-5` pred | `~5.4–5.8 GiB` | `~0.5 GiB` | `240.5 – 258.6` | **`28.9 – 29.8`** *(peak 30.9)* | `4.45` | `6/6 PASS` | `2/2 PASS` |
| `GSQ-RCO-IQ3_XXS` · `Top-8` exact + `list-5` pred | `~4.0–5.9 GiB` | `0.46 GiB` | `294.9 – 328.1` | **`32.7 – 36.4`** *(code 40–50)* | `5.35` | `6/6 PASS` | `2/2 PASS` |
| `GSQ-RCO-IQ3_XXS` · `Top-6` | **`~2.1–3.9 GiB`** | `0.46 GiB` | `271.6 – 310.4` | **`41.6 – 41.9`** *(peak 52.1)* | `5.69` | `5/6 PASS` | `2/2 PASS` |

- **Metal GPU vs ARM64 NEON Parity (`verify-metal`):** Full 248K LM Head and 49K Shortlist Head achieve **`cos = 0.999992`**, `max_err <= 0.0027`, `Top-1 Match = 4/4` on both `Q8_0` (`UD-Q4_K_M`) and `Q6_K` (`IQ3_XXS`).
- **Unit Test Suite (`cargo test`):** **`63/63` PASS**.
