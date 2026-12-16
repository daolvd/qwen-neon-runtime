# Báo cáo Kiểm thử Hiệu năng & Chất lượng `Qwen4-35B-A3B` (`qwen4-neon` Metal GPU)

- **Model**: `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` (`LM Head Q6K`) | **Prefill**: `Exact (Full Top-8 · ε=0 · Coding/Reasoning)`
- **Thiết bị GPU**: `Apple M3 Pro` | **Verify Top-K**: `6` | **GDSF Hot Slots**: `2453` | **Hot KV Cap**: `4096` tokens
- **Bộ nhớ Vật lý (`Mach phys_footprint`)**: Bắt đầu `0.50 GiB` -> Kết thúc `3.93 GiB` (RSS `3.39 GiB`, Metal Alloc `5.50 GiB`, Swap `10.89 GiB`)
- **Tổng thời gian chạy Suite**: `83.90s` (Timestamp `1797398722`)

## 1. Micro-Kernel Hardware Roofline (`MTLCommandBuffer` Pure GPU Timer)

| Kernel | Cấu hình | GPU HW (ms) | Wall (ms) | Băng thông (GB/s) | Tăng tốc vs NEON | Cosine | Max Err |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `QGEMM Tier-1 (NR0=4 half4)` | `LM Head Q6K [2048->248320]` | 3.219 | 3.411 | 130.8 | 88.0x | 0.999992 | 0.00267 |
| `QGEMM Shortlist-49K (NR0=4)` | `Stage-1 Q6K [2048->49152]` | 0.646 | 0.804 | 129.1 | 7.2x | 0.999992 | 0.00196 |
| `QGEMM Tier-2 (NR0=2 FP32)` | `HC Up Q8_0 [256->8192]` | 0.022 | 0.155 | 107.0 | 0.5x | 0.999994 | 0.00547 |
| `QGEMM Tier-3 (NR0=1 FP32)` | `GDN Out Q6K [4096->2048]` | 0.141 | 0.310 | 49.5 | 1.4x | 0.999993 | 0.00324 |
| `QGEMM simd8x8 (M=32)` | `GDN QKV Q4K [2048->12288]` | 0.589 | 0.726 | 27.1 | 5.7x | 0.999993 | 0.00388 |
| `Unique-Expert MoE (NR0=2)` | `32->14 Uniq IQ2XXS/IQ3S` | 0.854 | 0.999 | 16.2 | 40.4x | 1.000000 | 0.00000 |
| `Unique-Expert MoE (K=8)` | `64->16 Uniq 8-Tok Coalesced` | 0.772 | 0.956 | 20.6 | 83.6x | 1.000000 | 0.00000 |
| `Prefill CSR MoE (B=64)` | `512->16 Uniq 1-Pass CSR` | 1.457 | 1.640 | 10.9 | 390.3x | 1.000000 | 0.00001 |
| `Split-KV8 FA4 (ctx=512)` | `16Q:2KV INT8-G64 K=4` | 0.080 | 0.238 | 28.0 | 3.1x | 0.999984 | 0.00005 |
| `Split-KV8 FA4 (ctx=1024)` | `16Q:2KV INT8-G64 K=4` | 0.154 | 0.278 | 28.9 | 5.3x | 0.999976 | 0.00006 |
| `Split-KV8 FA4 (ctx=2048)` | `16Q:2KV INT8-G64 K=4` | 0.306 | 0.476 | 29.1 | 6.4x | 0.999970 | 0.00006 |
| `5-Slot FP16 GDN Tree Ring` | `32V x 128x128 K=4 Branch` | 0.032 | 0.194 | 163.8 | 1.0x | 1.000000 | 0.00101 |

## 2. Độ chuẩn xác Ngôn ngữ trên `WikiText-2` (`Perplexity` & `KL-Divergence`)

| Chỉ số | Giá trị |
| :--- | ---: |
| Số token đánh giá (`248,320` full vocab) | `160` |
| `PPL` (`Top-8` Exact Reference) | `5.3570` |
| `PPL` (`Top-6` + Wiener-MMSE + RAM Tail) | `5.6856` (`+6.13%`) |
| Mean Forward `KL(P_Top8 \|\| P_Top6)` | `0.09466 nats` |
| `Top-1` Next-Token Agreement | `89.38%` |
| `Top-5` Containment | `99.38%` |

## 3. Ma trận Thông lượng Chuẩn `llama-bench` (`pp` & `tg`)

| Bài test | Tokens | Độ trễ (ms) | Tốc độ (tok/s) | Peak/Warm (tok/s) | Cache Hit (%) | NVMe (MiB/tok) | Ghi chú |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `pp64` | 64 | 612.9 | **104.42** | 104.42 | 53.6% | 30.13 | Exact (Full Top-8 · ε=0 · Coding/Reasoning) Top-8 Prefill |
| `pp256` | 256 | 1038.0 | **246.62** | 246.62 | 45.2% | 11.91 | Exact (Full Top-8 · ε=0 · Coding/Reasoning) Top-8 Prefill |
| `pp512` | 512 | 1649.7 | **310.36** | 310.36 | 36.9% | 8.15 | Exact (Full Top-8 · ε=0 · Coding/Reasoning) Top-8 Prefill |
| `tg80_cold_spec` | 80 | 2285.8 | **35.00** | 38.57 | 96.1% | 10.56 | Cold NVMe 8-Node Depth-4 MTP Tree (2.50 tok/pass, 1 Tree-B rescues) |
| `tg80_warm_spec` | 80 | 1923.1 | **41.60** | 47.81 | 99.1% | 3.93 | Warm 8-Node Depth-4 MTP Tree (1.20x faster than K=1 Greedy, 2.86 tok/pass) |
| `tg40_warm_greedy` | 40 | 1155.4 | **34.62** | 34.62 | 99.6% | 1.92 | Warm K=1 Greedy Baseline (1.00 tok/pass) |

## 4. Kiểm thử Sinh Code Thực tế `OpenAI HumanEval` & `Google MBPP` (`pass@1`)

| Task ID | Unit Test | Tokens | Tốc độ (tok/s) | Peak (tok/s) | Draft Accept (%) | Avg Tok/Pass | Tree-B Rescues |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `HumanEval/0` | **PASS** | 172 | 64.32 | 83.65 | 82.6% | 4.91 | 0 |
| `HumanEval/2` | **PASS** | 96 | 69.25 | 86.00 | 85.6% | 4.80 | 0 |
| `HumanEval/4` | **PASS** | 150 | 76.37 | 86.22 | 91.8% | 5.36 | 0 |
| `HumanEval/23` | **PASS** | 52 | 63.48 | 84.80 | 89.1% | 4.33 | 0 |
| `MBPP/1` | **PASS** | 30 | 48.69 | 48.69 | 58.3% | 3.33 | 0 |
| `MBPP/2` | **FAIL** | 89 | 63.47 | 69.33 | 80.7% | 4.68 | 0 |

## 5. Đa miền `LMSYS MT-Bench` + Toán `GSM8K` + `VI-Systems` (MoE Cache Stress)

| Bài test | Miền | Tokens | Tốc độ (tok/s) | Cache Hit (%) | NVMe (MiB/tok) | Bypass | Markov | Ghi chú |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `MT-Bench Turn-1 (coding)` | `coding` | 72 | 47.85 | 95.5% | 8.74 | 1 | 50 | Domain switch #1 |
| `MT-Bench Turn-2 (coding)` | `coding` | 72 | 43.28 | 97.0% | 7.23 | 0 | 52 | Turn-2 Warm (-4.56 tok/s, +1.5% hit) |
| `MT-Bench Turn-1 (math)` | `math` | 72 | 46.74 | 96.6% | 7.05 | 1 | 73 | Domain switch #2 |
| `MT-Bench Turn-2 (math)` | `math` | 72 | 51.33 | 98.7% | 3.68 | 5 | 64 | Turn-2 Warm (+4.59 tok/s, +2.1% hit) |
| `MT-Bench Turn-1 (stem)` | `stem` | 72 | 46.92 | 97.2% | 5.85 | 1 | 64 | Domain switch #3 |
| `MT-Bench Turn-1 (humanities)` | `humanities` | 72 | 33.44 | 97.7% | 7.12 | 0 | 85 | Domain switch #4 |
| `GSM8K Math #0` | `gsm8k_math` | 79 | 47.40 | 95.8% | 7.41 | 0 | 67 | Target 18 -> CHECK |
| `GSM8K Math #1` | `gsm8k_math` | 37 | 52.31 | 98.2% | 3.92 | 0 | 32 | Target 3 -> PASS |
| `vi_rust_lru` | `rust_systems_vi` | 88 | 31.59 | 98.0% | 6.88 | 5 | 139 | Full-248K Exact Verify |
| `vi_metal_simd` | `gpu_architecture_vi` | 88 | 33.34 | 98.8% | 6.39 | 5 | 188 | Full-248K Exact Verify |

## 6. Ngữ cảnh Dài `> 2,048` Tokens (`GPU Block-4 Lightning Indexer` Sparse QSA NIAH)

| Case ID | Prompt Tokens | Vị trí Kim | Passkey | Kết quả | Prefill (tok/s) | Decode (tok/s) | Mach RAM (GiB) |
| :--- | ---: | :--- | :--- | :---: | ---: | ---: | ---: |
| `niah_3k_depth15` | 2900 | 15% (Early) | `AGX-7391-DELTA` | **PASS** | 253.89 | 30.20 | 3.87 |
| `niah_3k_depth55` | 2900 | 55% (Middle) | `NVME-4826-SIGMA` | **PASS** | 264.43 | 49.95 | 3.93 |

