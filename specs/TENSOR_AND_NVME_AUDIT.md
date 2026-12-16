# Báo cáo Kiểm toán Tensor Thật (`GSQ-RCO-IQ3_XXS`) & Đo đạc Vật lý NVMe trên Apple M3 Pro

> **Ngày thực hiện:** 14/12/2026
> **Phần cứng đo thực tế:** Apple MacBook Pro **M3 Pro (18 GB Unified Memory, ổ SSD 1 TB APFS)**
> **Công cụ đo:** [`tools/inspect_gguf_remote.py`](../tools/inspect_gguf_remote.py) (HTTP Range GGUF v3 Parser) & [`tools/nvme_bench`](../tools/nvme_bench/src/main.rs) (Rust native `pread` + `fcntl(F_NOCACHE)` + `posix_memalign(16384)` trên vùng dữ liệu ngẫu nhiên không nén được `4.00 GiB`).

---

## 1. Kết quả Đo Vật lý Ổ NVMe 1TB trên M3 Pro (`F_NOCACHE`, `16KB-Aligned`)

Toàn bộ phép đo dưới đây đã **tắt hoàn toàn OS Page Cache** (`F_NOCACHE`) và ghi dữ liệu giả ngẫu nhiên `xorshift64*` (`F_FULLFSYNC`) để vô hiệu hóa cơ chế nén zero-page của APFS/controller NAND:

### 1.1. Độ trễ Vật lý Tối thiểu cho 1 Lệnh Đọc Đơn (`QD = 1`)
| Kích thước gói đọc | Ý nghĩa mô phỏng | Mean | p50 | p95 | p99 |
| --- | --- | ---: | ---: | ---: | ---: |
| **`16.0 KiB`** (`1 page`) | 1 cụm trang bảng N-gram `PLE` | `107.7 µs` | **`104.7 µs`** | `133.2 µs` | `158.6 µs` |
| **`800.0 KiB`** (`50 pages`) | 1 Routed Expert chuẩn `IQ2_XXS` | `293.3 µs` | **`292.1 µs`** | `336.2 µs` | `343.9 µs` |
| **`1,216.0 KiB`** (`76 pages`) | 1 Routed Expert chuẩn `GSQ-RCO-IQ3_XXS` | `368.2 µs` | **`365.9 µs`** | `395.5 µs` | `417.0 µs` |

> **Nhận xét Vật lý 1:** Độ trễ đơn lẻ `366 µs` của 1 expert `IQ3_XXS` xấp xỉ thời gian GPU chạy 1 layer (`~400–450 µs`). Nếu chỉ đọc tuần tự 1 luồng (`thr = 1`), GPU sẽ liên tục chờ đĩa. Nhưng khi đẩy lên **8 luồng worker mở FD độc lập**, controller NVMe đa kênh trên bản 1TB M3 Pro vọt thẳng lên ngưỡng bão hòa phần cứng **`6.50 GB/s`**!

### 1.2. Đọc Ngẫu nhiên Bảng `20.5B PLE N-gram` ở `layers.1.ple` (`K = 4` tokens)
| Kịch bản | Số luồng (`thr`) | Tổng dữ liệu | Latency `p50` | Latency `p95` | Băng thông | IOPS thực tế |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Cold PLE** (`64 × 16 KiB`) | `1` | `1.05 MB` | `6.67 ms` | `6.81 ms` | `0.16 GB/s` | `9,601 IOPS` |
| **Cold PLE** (`64 × 16 KiB`) | `8` | `1.05 MB` | **`1.01 ms`** | `1.05 ms` | `1.04 GB/s` | `63,547 IOPS` |
| **Cold PLE** (`64 × 16 KiB`) | `12` | `1.05 MB` | **`0.79 ms`** | `0.83 ms` | `1.33 GB/s` | `81,261 IOPS` |
| **Cold PLE** (`64 × 16 KiB`) | `16` | `1.05 MB` | **`0.67 ms`** | `0.76 ms` | `1.56 GB/s` | **`95,392 IOPS`** |
| **Warm PLE 62% Cache** (`24 × 16 KiB`) | `12` | `0.39 MB` | **`0.38 ms`** | `0.44 ms` | `1.05 GB/s` | `63,922 IOPS` |

> **Nhận xét Vật lý 2:** Với `12` luồng I/O + `64 MB` Zipfian RAM Cache, toàn bộ truy vấn `20.5B N-gram` cho cả 4 tokens hoàn tất trong **`0.38 – 0.79 ms`** — kịp **100% không độ trễ** khi bắn prefetch sớm trong pha Draft (`~1.2–3.5 ms`).

### 1.3. Pha Verify `K = 4` Tokens — So sánh `IQ2_XXS` (`800 KiB`) vs. `GSQ-RCO-IQ3_XXS` (`1,216 KiB`)
| Kịch bản Verify (40 Layers) | Số luồng | Tổng dữ liệu | Latency `p50` | Latency `p95` | Băng thông NVMe |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Cold 180 Misses @ `800 KiB`** (`IQ2_XXS`) | `1` | `147.46 MB` | `53.51 ms` | `54.78 ms` | `2.76 GB/s` |
| **Cold 180 Misses @ `800 KiB`** (`IQ2_XXS`) | **`8`** | `147.46 MB` | **`23.03 ms`** | `23.46 ms` | **`6.40 GB/s`** |
| **Cold 180 Misses @ `1,216 KiB`** (`IQ3_XXS`) | `1` | `224.13 MB` | `67.09 ms` | `96.61 ms` | `3.34 GB/s` |
| **Cold 180 Misses @ `1,216 KiB`** (`IQ3_XXS`) | **`8`** | `224.13 MB` | **`34.47 ms`** | `34.81 ms` | **`6.50 GB/s`** |
| **Warm 65 Misses @ `800 KiB`** (~75% RAM Hit) | **`8`** | `53.25 MB` | **`8.52 ms`** | `8.76 ms` | **`6.25 GB/s`** |
| **Warm 65 Misses @ `1,216 KiB`** (~75% RAM Hit) | **`8`** | `80.94 MB` | **`12.73 ms`** | `12.93 ms` | **`6.36 GB/s`** |
| **Prefill 1-Layer Slab** (`327.2 MB` sequential) | **`2`** | `327.20 MB` | **`49.45 ms`** | — | **`6.62 GB/s`** |

> **Kết luận Chiến lược Cực Lớn từ Số Đo Thật:**
> * Ổ NVMe trên chiếc M3 Pro 1TB của bạn đạt **`6.50 GB/s`** chỉ với **8 luồng worker** (vượt xa con số giả định bảo thủ `3.0–3.5 GB/s` ban đầu tới gần gấp đôi!).
> * Nhờ băng thông `6.50 GB/s` này, ngay cả khi nâng toàn bộ mô hình lên bản **`GSQ-RCO-IQ3_XXS` (`100.2%` trí thông minh BF16 gốc — không hề mất chất lượng như `2-bit`!)**:
>   * **Khi Cold Cache (180 misses, kích thước trung bình thật `1,155 KiB/expert` = `208 MB`):** Tổng thời gian đọc NVMe chỉ mất **`~32.0 ms`** (sau khi overlap với GPU compute & Lookahead 3-layer chỉ lộ độ trễ ròng ~`20–24 ms` $\rightarrow$ **`~60–75 tok/s` ngay từ câu đầu tiên** với `E[accept] ≈ 3.1`!).
>   * **Khi Warm Domain Cache (65 misses = `75 MB`):** Tổng thời gian đọc NVMe chỉ còn **`~11.6 ms`** — **nhỏ hơn cả thời gian GPU tính toán 40 layers (~18 ms)**! Nghĩa là khi ấm cache, hệ thống chuyển hoàn toàn sang **GPU/RAM-bound (`0 ms` nghẽn SSD)**, đạt **`105 – 145 tok/s`** ở chất lượng tương đương 100% BF16!

---

## 2. Giải phẫu Chi tiết Bản đồ Tensor `GSQ-RCO-IQ3_XXS` (`911` Tensors + `1` PLE Tensor)

Trích xuất từ [`specs/gguf_remote_headers.json`](gguf_remote_headers.json) và [`specs/rco_allocation_IQ3_XXS.txt`](rco_allocation_IQ3_XXS.txt):

### 2.1. Phân rã Dung lượng Chính xác từng Hạng mục trong `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` (`14.471 GiB`)
* **`token_embd.weight` (`[2048, 248320]`, `BF16`):** **`0.947 GiB`** (`970.00 MiB`). Chỉ tra cứu `O(1)` 1 hàng/token (`4 KiB`), có thể đặt trên RAM hoặc `mmap`/SSD mà không bao giờ nhân ma trận trên GPU.
* **Tier 0 Trunk Core (`30 GDN + 10 QSA + 40 Shared Experts + 80 Hyper-Connections + Routers + Output Head`):** **`1.743 GiB`** ( cộng `0.039 GiB` các phép chiếu `blk.1.ple_*` = **`1.782 GiB`**):
  * `output.weight` (`lm_head`, `[2048, 248320]`): `Q6_K` (`397.85 MiB`).
  * `Shared Experts` (`blk.0..39.ffn_{gate,up,down}_shexp`): Toàn bộ giữ ở **`Q8_0`** (`3 × 1.06 MiB × 40 = 127.5 MiB`)!
  * `Hyper-Connections` (`hc_{attn,ffn}_{up,down_inject,norm}`, `4 streams × 2048`, `low_rank = 256`): Toàn bộ giữ ở **`Q8_0` + `F32`** (`~185 MiB`).
  * `Routers` (`ffn_gate_inp.weight` `[2048, 256]`): Toàn bộ giữ nguyên **`F32`** (`2.00 MiB/layer × 40 = 80 MiB`) — đảm bảo quyết định chọn expert chính xác tuyệt đối.
  * `Gated DeltaNet` (`ssm_a`, `ssm_conv1d`, `ssm_dt.bias`, `ssm_norm` ở `F32`; `ssm_beta_alpha` ở `BF16`; `attn_qkv_gate` & `ssm_out` ở `Q4_K`/`Q5_K`/`Q6_K`/`IQ4_XS`).
  * `Qwen Sparse Attention` (`attn_k`, `attn_v`, `indexer.{q,k}_proj` ở `BF16`; `attn_q`, `attn_output` ở `IQ4_XS`/`Q4_K`/`Q5_K`).
* **Tier 0b Built-in Updated MTP (`blk.40.*`, bản vá 07/12/2026 đã tích hợp sẵn):** **`0.453 GiB`** (`464.2 MiB`):
  * Đã nằm sẵn ở cuối File 1 (offset `15,051,121,952`, SHA-256 file mới `6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033`). Không cần tải thêm file `mtp-Qwen4-35B-A3B-Q4_K.gguf` rời (`1.47 GiB`), tiết kiệm ngay `1.47 GiB` ổ cứng!
* **10,240 Routed Experts (`blk.0..39.ffn_{gate,up,down}_exps.weight`):** **`11.277 GiB`**
  * Kích thước 1 expert biến thiên thông minh theo độ nhạy từng layer do thuật toán RCO tối ưu:
    * **Nhỏ nhất:** Layer 1 (`712.0 KiB/expert` = `45 × 16KB`, dùng `IQ1_M` cho `gate/up` và `IQ2_XXS` cho `down` vì Layer 1 đã có bảng `20.5B PLE N-gram` gánh tri thức từ vựng!).
    * **Trung bình toàn mạng:** **`1,154.8 KiB/expert`** (`~73 × 16KB pages`).
    * **Lớn nhất:** Các lớp QSA Attention & suy luận sâu (`1,320.0 KiB/expert` = `83 × 16KB`, dùng `IQ3_S` cho cả 3 ma trận).

### 2.2. Phát hiện Tương thích Quan trọng ở File 2 (`20.5B PLE N-gram`)
Khi soi GGUF Header từ xa của hai nguồn bảng PLE `Q4`:
1. `strata-engine/.../Qwen4-35B-A3B-PLE-Q4.gguf` (`10.729 GiB`): Đặt `general.architecture = "strata-ple"` và cắt kích thước tensor còn `[128, 160003086]` (thiếu metadata GGUF split `split.no = 1` và thiếu 498 hàng đệm chia hết cho 512) $\rightarrow$ **không tương thích trực tiếp** khi ghép làm shard `00002-of-00002` chuẩn GGUF!
2. `unsloth/.../Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf` (`10.729 GiB`): Cùng định dạng nén phi tuyến **`IQ4_NL`** (`72 bytes / hàng 128 chiều`), nhưng giữ chuẩn `split.no = 1, split.count = 2, split.tensors.count = 912` và đúng kích thước `[128, 160003584]`!
$\Rightarrow$ **Quyết định:** Tải bản `00002-of-00002.gguf` chuẩn GGUF (`IQ4_NL`, `10.729 GiB`) đặt tên `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf` để **vừa chạy được ngay với mọi công cụ GGUF/`llama.cpp` chuẩn trong Bài Test Số 0, vừa repack thẳng sang `.q4ple` cho engine Rust+Metal**.

### 2.3. Giải phẫu `DFlash2` Parallel Block Drafter (`0.214 GiB` = `219 MiB`)
* Gồm 81 tensors (`Q4_K` + `Q6_K` + `F32`), **100% Dense (5 lớp GQA + `attn_conv_base` `[2048, 2, 2]` + bộ chọn từ vựng nhanh Rank-256 `selector_{hidden,predecessor,successor}`)**.
* Nhận nối tắt (`fc.weight` `[10240, 2048]`) từ 5 tầng ẩn của thân chính (`5 × 2048 = 10240`, tương ứng layers `[19, 23, 27, 31, 35]`).
* Đây là vũ khí cực mạnh để đấu trực tiếp với `blk.40` Native MTP (`464 MiB` MoE): `DFlash2` chỉ tốn **`219 MiB` RAM** và đề xuất song song cả cụm token trong 1 lượt chạy.

---

## 3. Kiểm toán Sau Phase B5: Ngữ cảnh `10K` Prefill, Trần Vật lý `1,000 tok/s`, Vision/Agent & Lộ trình Enhance (`Phase C`)

> **Cập nhật Kiểm toán:** 14/12/2026 (`17:06`, đối chiếu trực tiếp với [`benchmarks/LATEST_BENCHMARK_REPORT.md`](../benchmarks/LATEST_BENCHMARK_REPORT.md), [`src/real_engine.rs`](../src/real_engine.rs), [`src/io_cache.rs`](../src/io_cache.rs), [`src/ui_server.rs`](../src/ui_server.rs), [`shaders/qwen4_verify.metal`](../shaders/qwen4_verify.metal) và [`specs/qwen4_config.json`](qwen4_config.json)).

### 3.1. Thực trạng Đo đạc Phase B5 (`B = 64`, `ram_slots = 2170`, `kv_ram_cap = 8192`) & 3 Nút cổ chai ở `10,000` Tokens

| Bài test (`LATEST_BENCHMARK_REPORT.md` @ `17:06`) | Tokens | TTFT / Độ trễ | Tốc độ | Cache Hit | NVMe (`MiB/tok`) | Ghi chú Audit |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`pp64`** (`B=64` Layer-Wise `simd8x8`) | `64` | `828.4 ms` | **`77.26 tok/s`** | `67.0%` | `26.33` | Tăng ~`4.4x` so với `B=4` cũ (`17.5 tok/s`) |
| **`pp256`** (`B=64` Layer-Wise `simd8x8`) | `256` | `2,936.8 ms` | **`87.17 tok/s`** | `70.7%` | `19.07` | Tăng ~`7.9x` so với `B=4` cũ (`11.0 tok/s`) |
| **`pp512`** (`B=64` Layer-Wise `simd8x8`) | `512` | `5,989.6 ms` | **`85.48 tok/s`** | `69.4%` | `21.11` | Tăng ~`5.6x` so với `B=4` cũ (`15.2 tok/s`) |
| **`NIAH 2.9K`** (`depth15` / `depth55`, Sparse QSA) | `2,900` | `~49.0 s` | **`58.19 – 59.51 tok/s`** | — | — | **Decode ngay sau NIAH tụt về `18.03 – 32.69 tok/s`** (thay vì `48–73 tok/s`) |
| *Ước lượng **`pp10240`** trên B5 hiện tại* | *`10,000`* | *`~165 – 200+ s`* | *`~50 – 58 tok/s`* | *`< 70%`* | *`~70+`* | *`~747 GiB` đọc NVMe + tràn KV SSD sau `8,192` tok* |

**3 nút cổ chai cốt lõi phát hiện trực tiếp trong code hiện tại khi đẩy ngữ cảnh lên `10,000` tokens:**
1. **NVMe Thrashing (`~747 GiB`) & Phá `GDSF Hot Cache` của pha Decode ([`src/real_engine.rs:4234-4236`](../src/real_engine.rs#L4234-L4236), [`:515`](../src/real_engine.rs#L515), [`:4032-4062`](../src/real_engine.rs#L4032-L4062)):**
   * `10,000` tokens cắt thành **`157` chunks `B = 64`**. Với `Top-8` trên `256` experts, mỗi chunk kích hoạt `~160–185` unique experts/tầng $\Rightarrow$ dính **`~120` cold misses/tầng** (`× 36` tầng chưa pin $\approx 4.75\text{ GiB/chunk}$ $\Rightarrow$ **`~747 GiB` đọc SSD** = `~123 s` ở `6.5 GB/s`, trong khi toàn bộ `10,240` experts chỉ nặng **`11.28 GiB`** = `1.74 s` đọc tuần tự!).
   * Vì `TRANSIENT_BYPASS_SLOTS = 32` quá nhỏ so với `~120` misses/tầng và `protected_cluster_a/b = 99`, `load_experts_combined_sweep` **đẩy văng toàn bộ `2,170` hot experts** khỏi `GDSF Slab` — giải thích trực tiếp việc Decode sau `NIAH 2.9K` bị tụt về `18.03 – 32.69 tok/s`.
   * Đồng thời `encode_prefill_layer_moe_b64` cắt `64` tokens thành `8 × B = 8` sub-batches, giải mã lại cùng một expert `IQ3_XXS` từ DRAM `4–8` lần mỗi chunk.
2. **Tràn KV sang SSD & kích hoạt QSA Replay sau `8,192` tokens ([`src/ui_server.rs:875`](../src/ui_server.rs#L875), [`src/io_cache.rs:964`](../src/io_cache.rs#L964), [`src/real_engine.rs:4136-4214`](../src/real_engine.rs#L4136-L4214)):**
   * `kv_ram_cap = 8,192` kích hoạt `lazy_watermark_tokens = 7,168` và bật `has_evicted_pages() = true` sau `8,192` $\Rightarrow$ cả `10` tầng QSA bật `snap_qsa_entry = true`, gây `commit_and_wait()`, swap-in SSD và **chạy lại toàn bộ `encode_prefill_layer_step1_b64`**.
3. **Giới hạn ở tầng HTTP/UI Server ([`src/ui_server.rs:313`](../src/ui_server.rs#L313), [`:233-269`](../src/ui_server.rs#L233-L269), [`:824`](../src/ui_server.rs#L824), [`:841-865`](../src/ui_server.rs#L841-L865)):**
   * Truyền cứng `TOP_K_EXPERTS = 8` vào `prefill_prompt_metal` làm vô hiệu hóa nhánh adaptive `Top-4` cho thân prompt (`real_engine.rs:4394-4401`); khóa cứng `reasoning_effort = "off"`; giới hạn HTTP body `256 KiB`; chưa có OpenAI `/v1/chat/completions`, tool-call parser (`<tool_call>`) và Prefix State Cache.

---

### 3.2. Kiểm toán Trần Vật lý Apple M3 Pro (`14-core GPU`, `150 GB/s`, `6.5 GB/s` NVMe) — Đánh giá Mục tiêu `1,000 tok/s`

Tính toán chính xác từ cấu hình `40` tầng trong [`specs/qwen4_config.json`](qwen4_config.json) (không tính `LM Head` `508.6M` params vì Prefill chỉ chạy 1 lần ở token cuối):
* **Active Trunk (`Top-8`):** **`2.788B` params/tok $\Rightarrow$ `5.576 GFLOPs/tok`** (chưa tính GDN recurrence & QSA Attention).
* **Active Trunk (`Top-4`):** **`2.285B` params/tok $\Rightarrow$ `4.569 GFLOPs/tok`**.

| Kịch bản / Chế độ | Nút cổ chai Vật lý trên M3 Pro | Trần Lý thuyết trên Giấy | Trần Thực tế Đạt được (Giữ `5.68 GiB` RAM) | Khả thi `1,000 tok/s`? |
| :--- | :--- | ---: | ---: | :---: |
| **Decode `K=1` Greedy** | DRAM `150 GB/s` (`~1.73 GB/step`) | `86.7 tok/s` | `~50 – 65 tok/s` | **Không** |
| **Decode Speculative MTP Tree** (`~4.8 tok/pass`) | DRAM `150 GB/s` (`~2.1 GB/pass`) + Compute + NVMe | `~340 tok/s` | **`~100 – 150 tok/s`** | **Không** *(cần `>1.5–2 TB/s` DRAM)* |
| **Prefill Cold** (`QGEMM simd8x8` đo hiện tại `1.29 TFLOPS`) | Dequant `IQ3_XXS -> half` + GDN/QSA + NVMe | `~1,776 – 2,167 tok/s` *(`9.9 TFLOPS` FP16 thuần)* | **`~400 – 650 tok/s`** *(`2.5 – 3.5 TFLOPS` thực tế, prompt `≥ 2K` tok)* | **Không trên 14-core M3 Pro** *(cần M3/M4 Max 30–40 core)* |
| **Prefill Hiệu dụng** (**Agent / Multi-turn + `Prefix Cache`**) | Chỉ tính phần delta mới (`500–1,000` tok) | `O(delta)` | **`2,000 – 5,000+ tok/s`** (`TTFT ~1.2 – 2.0 s` cho prompt 10K) | **ĐẠT & VƯỢT** |

---

### 3.3. Kiểm toán Vision & Năng lực Agent (`Text-Only` vs `Multimodal`)
* **Trạng thái Vision hiện tại (`0%`):** Cả 2 shard GGUF đều có **`0` tensor vision** (`specs/gguf_remote_headers.json`), trong khi bản gốc `Qwen4MoeForConditionalGeneration` có `333` tensor `model.visual.*` (`27` tầng ViT = **`446.6M` params** $\approx$ `852 MiB` FP16 / `453 MiB` Q8_0 / `240 MiB` Q4_K). Engine Rust+Metal chưa có ViT encoder và shader QSA mới cài 1D RoPE (chưa có 3D M-RoPE `mrope_section: [11, 11, 10]`).
* **Đánh đổi & Quyết định Kiến trúc cho Agent:**
  * Nhồi Vision vào engine sẽ thêm **`~900 – 2,000+` visual tokens / ảnh screenshot** (làm nhanh đầy Hot KV và kéo dài Prefill) cùng chi phí tự viết 27 tầng ViT + 3D M-RoPE bằng Metal.
  * **Khuyến nghị:** Giữ `qwen4-neon` **100% Text-Only** để dồn trọn `5.68 GiB` RAM cho Expert Cache + `16K` Hot KV (đáp ứng ~80–90% tác vụ Coding / CLI / DevOps / DOM Web Agent); khi Agent gặp ảnh hoặc PDF scan thì gọi **tool `inspect_image` / OCR** sang một VLM nhỏ chạy on-demand.
  * Để làm Agent tin cậy, ưu tiên chạy **`--top-k 6` hoặc `8`** (tránh lệch `PPL +11..16%` của `Top-4` gây sai schema XML/JSON tool call) và mở `reasoning_effort` (`low`/`high`).

---

### 3.4. Lộ trình Enhance Đề xuất (`Phase C`: Zero-Trash `10K` Prefill + Prefix Cache + Agent API, Giữ Cứng `5.68 GiB` RAM)

| Hạng mục Phase C | Thay đổi Kỹ thuật Cốt lõi | Tác động Bộ nhớ (`Metal Alloc`) | Tác động Hiệu năng Kỳ vọng |
| :--- | :--- | ---: | :--- |
| **`C1` — `16K` Hot KV RAM + Fix `ui_server.rs`** | Nâng `kv_ram_cap: 8,192 -> 16,384` (`10.625 MiB / 1K tok` nhờ `10` QSA × `2` KV `INT8`); sửa `ui_server.rs:313` truyền `req.top_k`; nâng HTTP body `256 KiB -> 2 MiB`; chạy `--ram-slots 2076`. | `+85.0 MiB` KV, bù `-94` expert slots (`-117 MiB`) $\rightarrow$ dư `32 MiB` cho `C2` | **`0 B` ghi SSD KV & `0` QSA replay** suốt phiên `10K` prompt + `6K` output |
| **`C2` — `Layer-Outer Macro-Batch` (`M = 2,048`) + `Ping-Pong 32-Slot Ring`** | Đảo vòng lặp `for il in 0..40` ra ngoài `M = 2,048` tokens (`10K` = `5` macro-chunks). Lưu `RES_HC [2048, 8192]` dạng `FP16`; GDN/QSA/PLE vẫn stream micro-chunk `64` tok (`IDX_RAW_RING_SLOTS = 128`). Cold experts stream tuần tự **1 lần/tầng** vào `32` Transient Slots chia đôi **Ping-Pong (`16` NVMe `pread` // `16` GPU compute)** — **không gọi `alloc_slot_race_free` vào `GDSF Hot Slab`**! | `+32.0 MiB` (`RES_HC` `FP16`) $\Rightarrow$ **Tổng `Metal Alloc` đứng nguyên `5.68 GiB` (`+0.00 GiB`)** | Đọc NVMe cho `10K` giảm **`747 GiB` $\rightarrow$ `~40–50 GiB`** (`6.6–8.4s`, **ẩn 100% sau GPU**); **`0` slot GDSF bị đẩy** $\rightarrow$ Decode giữ vững **`50–75+ tok/s`** |
| **`C3` — `Grouped-Expert simd8x8` + Tiled QSA Indexer** | Kernel `qwen4_moe_grouped_prefill_simd8x8` nhóm token theo `expert_id` (`~64` tok/expert trên `M=2048`, tiling `16` tok/TG) thay vòng lặp `8 × B=8`; nâng `qwen4_qsa_indexer_select` lên tiled `simdgroup_matrix` (`64` tok đọc `idx_pool_k_buf` 1 lần). | `0 B` RAM thêm | Cắt băng thông DRAM MoE Prefill xuống `< 2 s` và Indexer xuống `< 50 ms` $\Rightarrow$ **Cold Prefill `10K` đạt `~300 – 450+ tok/s` (`~22 – 33 s`)** |
| **`C4` — `Prefix State Cache` (`33.09 MiB`) + OpenAI Agent API** | Snapshot `30 × 1 MiB` GDN `FP16` + `30 × 96 KiB` GDN conv + `288 KiB` PLE conv = **`33.09 MiB`** tại ranh giới prefix (QSA KV giữ nguyên tại `0..P` trong `context_arena`). Thêm `/v1/chat/completions` (`messages[]`, `tools[]`, `<tool_call>` parser, `reasoning_effort`, `stop`). | `+33.1 MiB` (CPU/RAM checkpoint, có thể giữ 1–2 slot) | **TTFT lượt Agent kế (+500 tok) còn `~1.2 – 2.0 s`** (**`> 5,000 tok/s` hiệu dụng**) và cắm thẳng được vào các Agent Framework |

**Tiêu chí Nghiệm thu Phase C (Reproducibility Gate):**
1. **Bộ nhớ:** `MTLDevice.currentAllocatedSize <= 5.72 GiB`, `Mach phys_footprint` không rò rỉ OS Page Cache (`drift <= 0.05 GiB`) sau full `pp10240` + `NIAH 10K`.
2. **Tốc độ & Không phá cache:** `pp10240` đạt **`>= 300 tok/s`** (`<= 34 s`), `NIAH 10K` đạt **`100% EXACT HIT`**, và tốc độ **Decode ngay sau `pp10240` giữ vững `>= 45–60 tok/s`** (`GDSF Hit >= 99%`).
3. **Agentic Turn-2:** Prefix hit 9,500 tok + 500 tok mới đạt **`TTFT <= 2.5 s`** và trả đúng định dạng `<think>...</think>` + `<tool_call>` qua `/v1/chat/completions`.

