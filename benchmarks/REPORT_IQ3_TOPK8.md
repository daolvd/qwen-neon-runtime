# Báo cáo Kiểm thử Hiệu năng & Chất lượng `Qwen4-35B-A3B` (`qwen4-neon` Metal GPU)

- **Model**: `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` (`LM Head Q6K`) | **Prefill**: `Exact (Full Top-8 · ε=0 · Coding/Reasoning)`
- **Thiết bị GPU**: `Apple M3 Pro` | **Verify Top-K**: `8` | **GDSF Hot Slots**: `4437` | **Hot KV Cap**: `4096` tokens
- **Bộ nhớ Vật lý (`Mach phys_footprint`)**: Bắt đầu `2.30 GiB` -> Kết thúc `5.93 GiB` (RSS `5.32 GiB`, Metal Alloc `7.50 GiB`, Swap `10.85 GiB`)
- **Tổng thời gian chạy Suite**: `88.69s` (Timestamp `1797398827`)

## 1. Micro-Kernel Hardware Roofline (`MTLCommandBuffer` Pure GPU Timer)

| Kernel | Cấu hình | GPU HW (ms) | Wall (ms) | Băng thông (GB/s) | Tăng tốc vs NEON | Cosine | Max Err |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `QGEMM Tier-1 (NR0=4 half4)` | `LM Head Q6K [2048->248320]` | 3.479 | 3.813 | 121.1 | 7.4x | 0.999992 | 0.00267 |
| `QGEMM Shortlist-49K (NR0=4)` | `Stage-1 Q6K [2048->49152]` | 0.700 | 0.888 | 119.1 | 13.2x | 0.999992 | 0.00196 |
| `QGEMM Tier-2 (NR0=2 FP32)` | `HC Up Q8_0 [256->8192]` | 0.022 | 0.160 | 108.5 | 1.3x | 0.999994 | 0.00547 |
| `QGEMM Tier-3 (NR0=1 FP32)` | `GDN Out Q6K [4096->2048]` | 0.135 | 0.289 | 51.8 | 2.0x | 0.999993 | 0.00324 |
| `QGEMM simd8x8 (M=32)` | `GDN QKV Q4K [2048->12288]` | 0.593 | 0.741 | 27.0 | 6.1x | 0.999993 | 0.00388 |
| `Unique-Expert MoE (NR0=2)` | `32->14 Uniq IQ2XXS/IQ3S` | 0.378 | 0.510 | 36.7 | 78.2x | 1.000000 | 0.00000 |
| `Unique-Expert MoE (K=8)` | `64->16 Uniq 8-Tok Coalesced` | 0.612 | 0.752 | 25.9 | 106.8x | 1.000000 | 0.00000 |
| `Prefill CSR MoE (B=64)` | `512->16 Uniq 1-Pass CSR` | 1.502 | 1.712 | 10.6 | 375.4x | 1.000000 | 0.00001 |
| `Split-KV8 FA4 (ctx=512)` | `16Q:2KV INT8-G64 K=4` | 0.080 | 0.182 | 28.0 | 5.9x | 0.999984 | 0.00005 |
| `Split-KV8 FA4 (ctx=1024)` | `16Q:2KV INT8-G64 K=4` | 0.154 | 0.262 | 28.9 | 6.8x | 0.999976 | 0.00006 |
| `Split-KV8 FA4 (ctx=2048)` | `16Q:2KV INT8-G64 K=4` | 0.307 | 0.426 | 29.1 | 7.2x | 0.999970 | 0.00006 |
| `5-Slot FP16 GDN Tree Ring` | `32V x 128x128 K=4 Branch` | 0.032 | 0.156 | 164.5 | 1.0x | 1.000000 | 0.00101 |

## 2. Độ chuẩn xác Ngôn ngữ trên `WikiText-2` (`Perplexity` & `KL-Divergence`)

| Chỉ số | Giá trị |
| :--- | ---: |
| Số token đánh giá (`248,320` full vocab) | `160` |
| `PPL` (`Top-8` Exact Reference) | `5.3504` |
| `PPL` (`Top-8` + Wiener-MMSE + RAM Tail) | `5.3952` (`+0.84%`) |
| Mean Forward `KL(P_Top8 \|\| P_Top8)` | `0.00060 nats` |
| `Top-1` Next-Token Agreement | `100.00%` |
| `Top-5` Containment | `100.00%` |

## 3. Ma trận Thông lượng Chuẩn `llama-bench` (`pp` & `tg`)

| Bài test | Tokens | Độ trễ (ms) | Tốc độ (tok/s) | Peak/Warm (tok/s) | Cache Hit (%) | NVMe (MiB/tok) | Ghi chú |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `pp64` | 64 | 539.2 | **118.69** | 118.69 | 75.8% | 17.17 | Exact (Full Top-8 · ε=0 · Coding/Reasoning) Top-8 Prefill |
| `pp256` | 256 | 984.8 | **259.94** | 259.94 | 70.8% | 6.74 | Exact (Full Top-8 · ε=0 · Coding/Reasoning) Top-8 Prefill |
| `pp512` | 512 | 1560.6 | **328.07** | 328.07 | 63.3% | 5.02 | Exact (Full Top-8 · ε=0 · Coding/Reasoning) Top-8 Prefill |
| `tg80_cold_spec` | 80 | 2395.6 | **33.39** | 36.88 | 90.1% | 81.67 | Cold NVMe 8-Node Depth-4 MTP Tree (2.86 tok/pass, 0 Tree-B rescues) |
| `tg80_warm_spec` | 80 | 2287.0 | **34.98** | 40.56 | 92.6% | 72.87 | Warm 8-Node Depth-4 MTP Tree (1.37x faster than K=1 Greedy, 2.86 tok/pass) |
| `tg40_warm_greedy` | 40 | 1561.0 | **25.62** | 25.62 | 96.1% | 80.11 | Warm K=1 Greedy Baseline (1.00 tok/pass) |

## 4. Kiểm thử Sinh Code Thực tế `OpenAI HumanEval` & `Google MBPP` (`pass@1`)

| Task ID | Unit Test | Tokens | Tốc độ (tok/s) | Peak (tok/s) | Draft Accept (%) | Avg Tok/Pass | Tree-B Rescues |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `HumanEval/0` | **PASS** | 172 | 49.69 | 59.08 | 92.9% | 5.93 | 0 |
| `HumanEval/2` | **PASS** | 95 | 39.94 | 51.94 | 76.5% | 4.52 | 0 |
| `HumanEval/4` | **PASS** | 150 | 47.95 | 58.40 | 87.9% | 5.36 | 0 |
| `HumanEval/23` | **PASS** | 52 | 22.17 | 24.29 | 81.6% | 4.00 | 0 |
| `MBPP/1` | **PASS** | 35 | 39.01 | 39.01 | 65.8% | 3.18 | 0 |
| `MBPP/2` | **PASS** | 62 | 45.12 | 50.85 | 84.5% | 4.43 | 0 |

## 5. Đa miền `LMSYS MT-Bench` + Toán `GSM8K` + `VI-Systems` (MoE Cache Stress)

| Bài test | Miền | Tokens | Tốc độ (tok/s) | Cache Hit (%) | NVMe (MiB/tok) | Bypass | Markov | Ghi chú |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `MT-Bench Turn-1 (coding)` | `coding` | 72 | 40.92 | 88.0% | 69.62 | 0 | 2978 | Domain switch #1 |
| `MT-Bench Turn-2 (coding)` | `coding` | 72 | 37.62 | 90.6% | 71.74 | 0 | 2953 | Turn-2 Warm (-3.30 tok/s, +2.6% hit) |
| `MT-Bench Turn-1 (math)` | `math` | 72 | 41.36 | 86.5% | 73.51 | 0 | 3274 | Domain switch #2 |
| `MT-Bench Turn-2 (math)` | `math` | 72 | 43.16 | 89.0% | 70.89 | 0 | 2857 | Turn-2 Warm (+1.80 tok/s, +2.4% hit) |
| `MT-Bench Turn-1 (stem)` | `stem` | 72 | 35.30 | 90.2% | 80.56 | 0 | 4022 | Domain switch #3 |
| `MT-Bench Turn-1 (humanities)` | `humanities` | 72 | 28.88 | 92.3% | 95.65 | 0 | 5001 | Domain switch #4 |
| `GSM8K Math #0` | `gsm8k_math` | 81 | 37.71 | 88.3% | 77.54 | 0 | 4155 | Target 18 -> PASS |
| `GSM8K Math #1` | `gsm8k_math` | 35 | 47.27 | 92.0% | 57.70 | 0 | 1397 | Target 3 -> PASS |
| `vi_rust_lru` | `rust_systems_vi` | 88 | 27.44 | 89.1% | 111.17 | 0 | 6199 | Full-248K Exact Verify |
| `vi_metal_simd` | `gpu_architecture_vi` | 88 | 28.44 | 92.1% | 99.05 | 0 | 5908 | Full-248K Exact Verify |

## 6. Ngữ cảnh Dài `> 2,048` Tokens (`GPU Block-4 Lightning Indexer` Sparse QSA NIAH)

| Case ID | Prompt Tokens | Vị trí Kim | Passkey | Kết quả | Prefill (tok/s) | Decode (tok/s) | Mach RAM (GiB) |
| :--- | ---: | :--- | :--- | :---: | ---: | ---: | ---: |
| `niah_3k_depth15` | 2900 | 15% (Early) | `AGX-7391-DELTA` | **PASS** | 285.82 | 22.71 | 5.87 |
| `niah_3k_depth55` | 2900 | 55% (Middle) | `NVME-4826-SIGMA` | **PASS** | 299.29 | 31.51 | 5.93 |

