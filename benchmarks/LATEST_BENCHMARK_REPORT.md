# Báo cáo Kiểm thử Hiệu năng & Chất lượng `Qwen4-35B-A3B` (`qwen4-neon` Metal GPU)

- **Model**: `Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf` (`LM Head Q6K`) | **Prefill**: `Exact (Full Top-8 · ε=0 · Coding/Reasoning)`
- **Thiết bị GPU**: `Apple M3 Pro` | **Verify Top-K**: `8` | **GDSF Hot Slots**: `2785` | **Hot KV Cap**: `4096` tokens
- **Bộ nhớ Vật lý (`Mach phys_footprint`)**: Bắt đầu `3.20 GiB` -> Kết thúc `4.64 GiB` (RSS `3.29 GiB`, Metal Alloc `6.97 GiB`, Swap `14.06 GiB`)
- **Tổng thời gian chạy Suite**: `216.21s` (Timestamp `1797425441`)

## 1. Micro-Kernel Hardware Roofline (`MTLCommandBuffer` Pure GPU Timer)

| Kernel | Cấu hình | GPU HW (ms) | Wall (ms) | Băng thông (GB/s) | Tăng tốc vs NEON | Cosine | Max Err |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `QGEMM Tier-1 (NR0=4 half4)` | `LM Head Q6K [2048->248320]` | 4.209 | 4.442 | 100.1 | 108.2x | 0.999992 | 0.00267 |
| `QGEMM Shortlist-49K (NR0=4)` | `Stage-1 Q6K [2048->49152]` | 0.835 | 1.197 | 99.8 | 8.2x | 0.999992 | 0.00196 |
| `QGEMM Tier-2 (NR0=2 FP32)` | `HC Up Q8_0 [256->8192]` | 0.048 | 0.245 | 49.0 | 0.6x | 0.999994 | 0.00547 |
| `QGEMM Tier-3 (NR0=1 FP32)` | `GDN Out Q8_0 [4096->2048]` | 0.157 | 0.323 | 57.5 | 6.0x | 0.999993 | 0.00321 |
| `QGEMM simd8x8 (M=32)` | `GDN QKV Q8_0 [2048->12288]` | 0.618 | 0.954 | 46.2 | 11.6x | 0.999993 | 0.00390 |
| `Unique-Expert MoE (NR0=2)` | `32->14 Uniq Q2_0/Q3K` | 0.279 | 0.439 | 52.2 | 151.8x | 0.999968 | 0.00011 |
| `Unique-Expert MoE (K=8)` | `64->16 Uniq 8-Tok Coalesced` | 0.506 | 0.960 | 32.9 | 236.5x | 0.999966 | 0.00011 |
| `Prefill CSR MoE (B=64)` | `512->16 Uniq 1-Pass CSR` | 1.855 | 2.575 | 9.0 | 705.6x | 0.999966 | 0.00011 |
| `Split-KV8 FA4 (ctx=512)` | `16Q:2KV INT8-G64 K=4` | 0.183 | 0.464 | 12.2 | 6.3x | 0.999984 | 0.00005 |
| `Split-KV8 FA4 (ctx=1024)` | `16Q:2KV INT8-G64 K=4` | 0.208 | 0.407 | 21.5 | 12.9x | 0.999976 | 0.00006 |
| `Split-KV8 FA4 (ctx=2048)` | `16Q:2KV INT8-G64 K=4` | 0.433 | 1.055 | 20.6 | 7.3x | 0.999970 | 0.00006 |
| `5-Slot FP16 GDN Tree Ring` | `32V x 128x128 K=4 Branch` | 0.085 | 0.293 | 61.4 | 1.0x | 1.000000 | 0.00101 |

## 2. Độ chuẩn xác Ngôn ngữ trên `WikiText-2` (`Perplexity` & `KL-Divergence`)

| Chỉ số | Giá trị |
| :--- | ---: |
| Số token đánh giá (`248,320` full vocab) | `160` |
| `PPL` (`Top-8` Exact Reference) | `5.2068` |
| `PPL` (`Top-8` + Wiener-MMSE + RAM Tail) | `5.1945` (`-0.23%`) |
| Mean Forward `KL(P_Top8 \|\| P_Top8)` | `0.00059 nats` |
| `Top-1` Next-Token Agreement | `98.12%` |
| `Top-5` Containment | `100.00%` |

## 3. Ma trận Thông lượng Chuẩn `llama-bench` (`pp` & `tg`)

| Bài test | Tokens | Độ trễ (ms) | Tốc độ (tok/s) | Peak/Warm (tok/s) | Cache Hit (%) | NVMe (MiB/tok) | Ghi chú |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `pp64` | 64 | 792.6 | **80.75** | 80.75 | 59.3% | 27.67 | Exact (Full Top-8 · ε=0 · Coding/Reasoning) Top-8 Prefill |
| `pp256` | 256 | 1443.3 | **177.38** | 177.38 | 51.4% | 10.97 | Exact (Full Top-8 · ε=0 · Coding/Reasoning) Top-8 Prefill |
| `pp512` | 512 | 2229.7 | **229.63** | 229.63 | 43.7% | 7.58 | Exact (Full Top-8 · ε=0 · Coding/Reasoning) Top-8 Prefill |
| `tg80_cold_spec` | 80 | 5532.6 | **14.46** | 19.65 | 86.9% | 81.85 | Cold NVMe 8-Node Depth-4 MTP Tree (3.08 tok/pass, 2 Tree-B rescues) |
| `tg80_warm_spec` | 80 | 3868.1 | **20.68** | 22.95 | 88.8% | 73.12 | Warm 8-Node Depth-4 MTP Tree (1.68x faster than K=1 Greedy, 2.96 tok/pass) |
| `tg40_warm_greedy` | 40 | 3253.2 | **12.30** | 12.30 | 91.9% | 47.75 | Warm K=1 Greedy Baseline (1.00 tok/pass) |

## 4. Kiểm thử Sinh Code Thực tế `OpenAI HumanEval` & `Google MBPP` (`pass@1`)

| Task ID | Unit Test | Tokens | Tốc độ (tok/s) | Peak (tok/s) | Draft Accept (%) | Avg Tok/Pass | Tree-B Rescues |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `HumanEval/0` | **PASS** | 172 | 33.40 | 38.16 | 94.1% | 5.93 | 0 |
| `HumanEval/2` | **PASS** | 97 | 30.34 | 34.32 | 90.8% | 5.11 | 0 |
| `HumanEval/4` | **PASS** | 150 | 30.32 | 38.50 | 86.4% | 5.00 | 0 |
| `HumanEval/23` | **PASS** | 52 | 30.26 | 31.30 | 93.2% | 4.33 | 0 |
| `MBPP/1` | **PASS** | 30 | 29.90 | 31.98 | 88.9% | 4.29 | 0 |
| `MBPP/2` | **PASS** | 61 | 30.16 | 31.83 | 90.7% | 4.69 | 0 |

## 5. Đa miền `LMSYS MT-Bench` + Toán `GSM8K` + `VI-Systems` (MoE Cache Stress)

| Bài test | Miền | Tokens | Tốc độ (tok/s) | Cache Hit (%) | NVMe (MiB/tok) | Bypass | Markov | Ghi chú |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `MT-Bench Turn-1 (coding)` | `coding` | 72 | 22.04 | 85.0% | 94.71 | 0 | 0 | Domain switch #1 |
| `MT-Bench Turn-2 (coding)` | `coding` | 72 | 18.94 | 86.5% | 96.57 | 0 | 0 | Turn-2 Warm (-3.11 tok/s, +1.5% hit) |
| `MT-Bench Turn-1 (math)` | `math` | 72 | 20.08 | 78.3% | 87.06 | 0 | 0 | Domain switch #2 |
| `MT-Bench Turn-2 (math)` | `math` | 72 | 21.15 | 82.0% | 82.77 | 0 | 0 | Turn-2 Warm (+1.07 tok/s, +3.8% hit) |
| `MT-Bench Turn-1 (stem)` | `stem` | 72 | 7.78 | 87.2% | 93.16 | 0 | 0 | Domain switch #3 |
| `MT-Bench Turn-1 (humanities)` | `humanities` | 72 | 11.84 | 88.0% | 85.51 | 0 | 0 | Domain switch #4 |
| `GSM8K Math #0` | `gsm8k_math` | 82 | 10.22 | 81.9% | 90.32 | 0 | 0 | Target 18 -> PASS |
| `GSM8K Math #1` | `gsm8k_math` | 36 | 11.83 | 85.2% | 73.59 | 0 | 0 | Target 3 -> PASS |
| `vi_rust_lru` | `rust_systems_vi` | 88 | 1.88 | 82.3% | 105.82 | 0 | 0 | Full-248K Exact Verify |
| `vi_metal_simd` | `gpu_architecture_vi` | 88 | 13.50 | 87.4% | 95.01 | 0 | 0 | Full-248K Exact Verify |

## 6. Ngữ cảnh Dài `> 2,048` Tokens (`GPU Block-4 Lightning Indexer` Sparse QSA NIAH)

| Case ID | Prompt Tokens | Vị trí Kim | Passkey | Kết quả | Prefill (tok/s) | Decode (tok/s) | Mach RAM (GiB) |
| :--- | ---: | :--- | :--- | :---: | ---: | ---: | ---: |
| `niah_3k_depth15` | 2900 | 15% (Early) | `AGX-7391-DELTA` | **PASS** | 194.19 | 13.36 | 4.58 |
| `niah_3k_depth55` | 2900 | 55% (Middle) | `NVME-4826-SIGMA` | **PASS** | 211.02 | 15.35 | 4.64 |

