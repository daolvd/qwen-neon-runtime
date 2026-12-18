use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::io_cache::KV_PAGE_TOKENS;
use crate::json::{json_escape, parse_json, JsonVal};
use crate::memory_budget::{RamBudgetSpec, RamOverrides};
use crate::metal_backend::MacOsMemorySnapshot;
use crate::neural_rag::{run_stage1_rag, RagConfig, RagMode};
use crate::openai_tools::{
    append_assistant_tool_calls_tokens, append_qwen4_tools_and_format_tokens,
    parse_openai_tools_config, reorder_tool_messages, strip_markdown_json_fence,
    OpenAiToolCallStreamParser, OpenAiToolsConfig, ParsedToolCall,
};
use crate::real_engine::config::{HeadEvalMode, MAX_BATCH};
use crate::real_engine::continuous_batch::{CbKvPagePool, CbTokenSpec, CB_MAX_SLOTS};
use crate::real_engine::layout::QSA_MAX_SEL_STRIDE;
use crate::real_engine::swap_watchdog::SwapWatchdogStats;
use crate::real_engine::{
    EscalationEvent, PrefillMode, Qwen4RealEngine, RepetitionTopKEscalator, StepUncertainty,
    SwapPressureLevel, TopKEscalationConfig, TreeRingSchedule, NUM_EXPERTS, NUM_TRUNK_LAYERS,
    TOP_K_EXPERTS,
};
use crate::server_queue::{
    run_queued_sse_keepalive, EnqueueError, InferenceQueue, LiveServerState,
    ServerConcurrencyConfig,
};
use crate::tokenizer_qwen4::{
    Qwen4Tokenizer, Utf8StreamDecoder, TOK_IM_END, TOK_IM_START, TOK_THINK_CLOSE, TOK_THINK_OPEN,
};
use crate::vision::{
    build_multimodal_chat_prompt_with_ocr, build_multimodal_followup_turn,
    decode_base64_image_payload, format_ocr_context_block, MultimodalPrompt, VisionConfig,
    VisionEngine, VisionMode, DEFAULT_MIN_PIXELS, HARD_MAX_PIXELS, MAX_DECODED_IMAGE_BYTES,
};

const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
const MIB: f64 = 1024.0 * 1024.0;

#[derive(Debug)]
struct StreamQueryReq {
    prompt: String,
    max_tokens: usize, // 0 = Full (run until model emits EOS or hits remaining `max_seq`!)
    speculative: bool,
    top_k: usize,
    auto_downshift: bool,
    keep_context: bool,
    temperature: f32,
    rep_penalty: f32,
    reasoning_effort: String,  // "off" | "low" | "high"
    prefill_mode: PrefillMode, // Normal (Exact Top-8) | Turbo (Fast Body Top-4 + QSA 1K + FP16)
    niah_tokens: usize, // 0 = normal prompt; >0 = server-generated exact N-token NIAH (up to 128K!)
    niah_depth_pct: usize, // 5..=95
    niah_key: String,
    images: Vec<Vec<u8>>,
    vision_mode: VisionMode,
    vision_max_pixels: Option<usize>,
    image_decode_err: Option<String>,
}

impl Default for StreamQueryReq {
    fn default() -> Self {
        Self {
            prompt: "Viết hàm binary_search tổng quát bằng Rust cho slice đã sắp xếp kèm 2 unit test và giải thích ngắn gọn độ phức tạp bằng tiếng Việt.".to_string(),
            max_tokens: 0,
            speculative: true,
            top_k: TOP_K_EXPERTS,
            auto_downshift: true,
            keep_context: false,
            temperature: 0.0,
            rep_penalty: 1.08,
            reasoning_effort: "low".to_string(),
            prefill_mode: PrefillMode::Normal,
            niah_tokens: 0,
            niah_depth_pct: 50,
            niah_key: "QWEN4-128K-M3PRO-9942".to_string(),
            images: Vec::new(),
            vision_mode: VisionMode::Hybrid,
            vision_max_pixels: None,
            image_decode_err: None,
        }
    }
}

fn normalize_reasoning_effort(raw: &str) -> String {
    match raw.trim().to_ascii_lowercase().as_str() {
        "off" | "none" | "false" | "disabled" | "0" => "off".to_string(),
        "high" | "max" => "high".to_string(),
        "low" | "medium" | "med" | "on" | "true" | "minimal" | "1" => "low".to_string(),
        _ => "low".to_string(),
    }
}

fn parse_query_req(body: &str, default_top_k: usize) -> StreamQueryReq {
    let clamped_default = default_top_k.clamp(1, TOP_K_EXPERTS);
    let default_downshift =
        clamped_default >= TOP_K_EXPERTS && TopKEscalationConfig::from_env().downshift_enabled;
    let mut req = StreamQueryReq {
        top_k: clamped_default,
        auto_downshift: default_downshift,
        ..StreamQueryReq::default()
    };
    let Ok(val) = parse_json(body) else {
        return req;
    };
    if let Some(p) = val.get_str("prompt") {
        let trimmed = p.trim();
        if !trimmed.is_empty() {
            req.prompt = trimmed.to_string();
        }
    }
    if let Some(n) = val.get_usize("max_tokens") {
        req.max_tokens = if n == 0 { 0 } else { n.clamp(8, 131_072) };
    }
    if let Some(b) = val.get_bool("speculative") {
        req.speculative = b;
    }
    if let Some(k) = val.get_usize("top_k") {
        req.top_k = k.clamp(1, TOP_K_EXPERTS);
        // Explicit numeric `top_k` disables reverse downshift unless `auto_downshift: true` is also sent.
        req.auto_downshift = false;
    } else if let Some(s) = val.get_str("top_k") {
        if s.trim().to_ascii_lowercase().starts_with("auto") {
            req.top_k = TOP_K_EXPERTS;
            req.auto_downshift = true;
        }
    }
    if let Some(b) = val.get_bool("auto_downshift") {
        req.auto_downshift = b;
        if b {
            req.top_k = TOP_K_EXPERTS;
        }
    }
    if let Some(b) = val.get_bool("keep_context") {
        req.keep_context = b;
    }
    if let Some(t) = val.get_f64("temperature") {
        req.temperature = (t as f32).clamp(0.0, 2.0);
    }
    if let Some(rp) = val.get_f64("rep_penalty") {
        req.rep_penalty = (rp as f32).clamp(1.0, 2.0);
    }
    if let Some(v) = val.get_str("reasoning_effort") {
        req.reasoning_effort = normalize_reasoning_effort(v);
    }
    if let Some(v) = val.get_str("prefill_mode") {
        if let Some(pm) = PrefillMode::parse(v) {
            req.prefill_mode = pm;
        }
    }
    if let Some(n) = val.get_usize("niah_tokens") {
        req.niah_tokens = n.min(130_560);
    }
    if let Some(d) = val.get_usize("niah_depth_pct") {
        req.niah_depth_pct = d.clamp(5, 95);
    }
    if let Some(v) = val.get_str("niah_key") {
        let trimmed = v.trim();
        if !trimmed.is_empty() {
            req.niah_key = trimmed.chars().take(64).collect();
        }
    }
    if let Some(v) = val.get_str("vision_mode") {
        if let Some(vm) = VisionMode::parse(v) {
            req.vision_mode = vm;
        }
    }
    if let Some(px) = val.get_usize("vision_max_pixels") {
        if px > 0 {
            req.vision_max_pixels = Some(px.clamp(DEFAULT_MIN_PIXELS, HARD_MAX_PIXELS));
        }
    }
    if let Some(imgs) = val.get_arr("images") {
        for item in imgs.iter().take(4) {
            let raw_b64 = item
                .as_str()
                .or_else(|| item.get_str("data"))
                .or_else(|| item.get_str("url"));
            if let Some(s) = raw_b64 {
                match decode_base64_image_payload(s, MAX_DECODED_IMAGE_BYTES) {
                    Ok(bytes) => req.images.push(bytes),
                    Err(e) => {
                        req.image_decode_err = Some(e);
                        break;
                    }
                }
            }
        }
    }
    if !req.images.is_empty()
        && val
            .get_str("prompt")
            .map(|s| s.trim().is_empty())
            .unwrap_or(true)
    {
        req.prompt = "Mô tả và phân tích chi tiết nội dung trong ảnh bằng tiếng Việt.".to_string();
    }
    req
}

struct ServerMeta {
    primary_model_id: String,
    gguf_model_id: String,
    mmproj_path: PathBuf,
    rag_config: RagConfig,
    default_top_k: usize,
    created_unix: u64,
    next_req_id: u64,
}

impl ServerMeta {
    fn from_model_path(
        shard1_path: &Path,
        mmproj_path: &Path,
        rag_config: RagConfig,
        default_top_k: usize,
    ) -> Self {
        let raw_stem = shard1_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("Qwen4-35B-A3B");
        let clean_stem = if let Some((left, _)) = raw_stem.rsplit_once("-of-") {
            if let Some((prefix, idx)) = left.rsplit_once('-') {
                if !idx.is_empty() && idx.chars().all(|c| c.is_ascii_digit()) {
                    prefix
                } else {
                    raw_stem
                }
            } else {
                raw_stem
            }
        } else {
            raw_stem
        };
        let created_unix = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(1_700_000_000);
        Self {
            primary_model_id: "qwen4-35b-a3b".to_string(),
            gguf_model_id: clean_stem.to_string(),
            mmproj_path: mmproj_path.to_path_buf(),
            rag_config,
            default_top_k: default_top_k.clamp(1, TOP_K_EXPERTS),
            created_unix,
            next_req_id: 1,
        }
    }

    fn alloc_id(&mut self, prefix: &str) -> String {
        let seq = self.next_req_id;
        self.next_req_id = self.next_req_id.wrapping_add(1);
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0);
        format!("{prefix}-{ts:x}-{seq}")
    }
}

fn build_status_json(engine: &Qwen4RealEngine, meta: &ServerMeta) -> String {
    let mem = engine.metal.memory_snapshot();
    let core_gib = engine.core_arena.len() as f64 / GIB;
    let exp_gib = (engine.expert_cache.total_arena_bytes()
        + engine.expert_cache.offset_table_arena.len()) as f64
        / GIB;
    let ctx_gib = engine.context_arena.len() as f64 / GIB;
    let act_mib = engine.act_arena.len() as f64 / MIB;
    let ple_rows = engine.ple_engine.cached_rows();
    let ple_mib = engine.ple_engine.estimated_ram_bytes() as f64 / MIB;
    let total_arenas_gib = core_gib + exp_gib + ctx_gib + (act_mib + ple_mib) / 1024.0;
    let now_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);

    let drafter_label = if engine.use_dflash2() {
        "DFLASH2-B8"
    } else if engine.budget_plan.mtp_use_q2k {
        "BLK.40 MTP-Q2"
    } else {
        "BLK.40 MTP"
    };
    let scratch_slots_total: usize = engine.budget_plan.scratch_bank_slots * 2;
    let default_auto_downshift =
        meta.default_top_k >= TOP_K_EXPERTS && TopKEscalationConfig::from_env().downshift_enabled;
    let wd = engine.swap_watchdog.stats();
    let pfx = engine.prefix_cache_stats();
    format!(
        "{{\"ok\":true,\"ts_ms\":{},\"model_id\":\"{}\",\"gguf_model\":\"{}\",\"openai_base\":\"/v1\",\"device\":\"{}\",\"mmproj_present\":{},\"vision_ocr_available\":true,\"openai_tools_supported\":true,\"core_file_backed\":{},\"default_top_k\":{},\"default_auto_downshift\":{},\"phys_gib\":{:.4},\"rss_gib\":{:.4},\"metal_gib\":{:.4},\"sys_avail_gib\":{:.4},\"sys_total_gib\":{:.2},\"wired_gib\":{:.4},\"compressor_gib\":{:.4},\"swap_gib\":{:.4},\"swap_level\":\"{}\",\"swap_prefetch_throttled\":{},\"swap_trim_events\":{},\"swap_reclaimed_mib\":{:.1},\"prefix_cache_enabled\":{},\"prefix_cache_entries\":{},\"prefix_cache_max_slots\":{},\"prefix_cache_hits\":{},\"prefix_cache_misses\":{},\"prefix_cache_saved_tokens\":{},\"prefix_cache_disk_mib\":{:.1},\"budget_gib\":{:.2},\"pinned_layers\":{},\"all_resident\":{},\"banks\":{},\"arenas_gib\":{:.4},\"core_gib\":{:.3},\"exp_gib\":{:.3},\"ctx_gib\":{:.3},\"ple_mib\":{:.2},\"ple_rows\":{},\"gdsf_pop\":{},\"gdsf_cap\":{},\"transient_cap\":{},\"zone2_scratch_slots\":{},\"stream2z_passes\":{},\"ctx_tokens\":{},\"alloc_seq\":{},\"max_seq\":{},\"kv_hot_cap\":{},\"kv_backend\":\"{}\",\"kv_zero_write\":{},\"kv_cold_ram_mib\":{:.2},\"kv_gate_eps\":{:.4},\"kv_evicted\":{},\"kv_swapped_in\":{},\"kv_lse_skips\":{},\"kv_lse_triggers\":{},\"kv_ssd_write_mib\":{:.2},\"kv_ssd_read_mib\":{:.2},\"total_hits\":{},\"total_misses\":{},\"total_bypasses\":{},\"total_markov\":{},\"nvme_total_mib\":{:.1},\"drafter\":\"{}\",\"rag_mode\":\"{}\",\"rag_has_model\":{},\"rag_has_index\":{}}}",
        now_ms,
        json_escape(&meta.primary_model_id),
        json_escape(&meta.gguf_model_id),
        json_escape(&engine.metal.device_name),
        meta.mmproj_path.is_file(),
        engine.core_arena.is_file_backed(),
        meta.default_top_k,
        default_auto_downshift,
        mem.phys_footprint_bytes as f64 / GIB,
        mem.resident_rss_bytes as f64 / GIB,
        mem.metal_allocated_bytes as f64 / GIB,
        mem.sys_avail_bytes as f64 / GIB,
        mem.sys_total_bytes as f64 / GIB,
        mem.wired_bytes as f64 / GIB,
        mem.compressor_bytes as f64 / GIB,
        mem.swap_used_bytes as f64 / GIB,
        wd.level.as_str(),
        wd.prefetch_throttled,
        wd.trim_events,
        wd.reclaimed_bytes_total as f64 / MIB,
        pfx.enabled,
        pfx.entries,
        pfx.max_slots,
        pfx.hits,
        pfx.misses,
        pfx.saved_tokens,
        pfx.disk_bytes as f64 / MIB,
        engine.budget_plan.effective_budget_bytes as f64 / GIB,
        engine.expert_cache.pinned_layers_count,
        engine.expert_cache.all_resident,
        engine.expert_cache.arenas.len(),
        total_arenas_gib,
        core_gib,
        exp_gib,
        ctx_gib,
        ple_mib,
        ple_rows,
        engine.expert_cache.dynamic_populated(),
        engine.expert_cache.dynamic_slots,
        engine.expert_cache.transient_bypass_slots,
        scratch_slots_total,
        engine.stat_layer_stream_passes,
        engine.committed_tokens.len(),
        engine.allocated_logical_seq,
        engine.max_seq,
        engine.kv_ram_cap,
        engine.kv_slab.backend_label(),
        engine.kv_slab.is_zero_write_ssd(),
        engine.kv_slab.cold_ram_bytes_used() as f64 / MIB,
        engine.effective_gate_eps(),
        engine.kv_slab.total_pages_evicted,
        engine.kv_slab.total_pages_swapped_in,
        engine.kv_slab.total_gate_skips,
        engine.kv_slab.total_gate_triggers,
        engine.kv_slab.total_ssd_bytes_written() as f64 / MIB,
        engine.kv_slab.total_ssd_bytes_read as f64 / MIB,
        engine.expert_cache.cache_hits,
        engine.expert_cache.cache_misses,
        engine.expert_cache.transient_bypasses,
        engine.markov_preloader.markov_preloads,
        engine.expert_cache.nvme_bytes_read as f64 / MIB,
        drafter_label,
        meta.rag_config.mode.as_str(),
        meta.rag_config.model_path.as_ref().map(|p| p.is_file()).unwrap_or(false),
        meta.rag_config.index_path.as_ref().map(|p| p.is_file()).unwrap_or(false),
    )
}

const CORS_HEADERS: &str = "Access-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization, X-Requested-With, Accept, OpenAI-Organization, OpenAI-Project, X-Title, HTTP-Referer\r\n";

fn send_json_response(stream: &mut TcpStream, status: &str, json_body: &str) {
    let hdr = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\nCache-Control: no-store\r\n{CORS_HEADERS}Connection: close\r\n\r\n",
        json_body.len()
    );
    let _ = stream.write_all(hdr.as_bytes());
    let _ = stream.write_all(json_body.as_bytes());
    let _ = stream.flush();
}

fn send_openai_error(stream: &mut TcpStream, status: &str, err_type: &str, msg: &str) {
    let body = format!(
        "{{\"error\":{{\"message\":\"{}\",\"type\":\"{}\",\"param\":null,\"code\":null}}}}",
        json_escape(msg),
        json_escape(err_type)
    );
    send_json_response(stream, status, &body);
}

fn send_html_response(stream: &mut TcpStream, html: &str) {
    let hdr = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
        html.len()
    );
    let _ = stream.write_all(hdr.as_bytes());
    let _ = stream.write_all(html.as_bytes());
    let _ = stream.flush();
}

fn write_sse_event(stream: &mut TcpStream, event: &str, json_data: &str) -> io::Result<()> {
    write!(stream, "event: {event}\ndata: {json_data}\n\n")?;
    stream.flush()
}

fn write_openai_sse_data(stream: &mut TcpStream, data: &str) -> io::Result<()> {
    write!(stream, "data: {data}\n\n")?;
    stream.flush()
}

fn write_openai_sse_comment(stream: &mut TcpStream, comment: &str) -> io::Result<()> {
    write!(stream, ": {comment}\n\n")?;
    stream.flush()
}

fn encode_followup_turn(
    tokenizer: &Qwen4Tokenizer,
    user_prompt: &str,
    reasoning_effort: &str,
) -> Vec<u32> {
    let mut ids = Vec::with_capacity(user_prompt.len() / 2 + 24);
    ids.push(TOK_IM_END);
    ids.extend(tokenizer.encode_ordinary("\n"));
    ids.push(TOK_IM_START);
    ids.extend(tokenizer.encode_ordinary("user\n"));
    ids.extend(tokenizer.encode_ordinary(user_prompt));
    ids.push(TOK_IM_END);
    ids.extend(tokenizer.encode_ordinary("\n"));
    ids.push(TOK_IM_START);
    ids.extend(tokenizer.encode_ordinary("assistant\n"));
    ids.push(TOK_THINK_OPEN);
    if reasoning_effort == "off" {
        ids.push(TOK_THINK_CLOSE);
    }
    ids
}

/// Fast exact-token NIAH haystack builder (up to `130,560` tokens / 128K in ~15 ms with zero browser lag!).
/// Plants `needle_key` at `depth_pct%` (strictly past the 64-token Sink window so it exercises real KV-SSD spill!).
fn build_niah_prompt_exact_tokens(
    tokenizer: &Qwen4Tokenizer,
    target_tokens: usize,
    depth_pct: usize,
    needle_key: &str,
    reasoning_effort: &str,
) -> (Vec<u32>, usize) {
    let topics = [
        "Virtual memory translation on ARM64 uses multi-level page tables with 16KB granules, where TLB shootdowns across cores must be minimized during high-frequency arena remapping.\n",
        "Modern NVMe namespaces expose parallel submission and completion queues over PCIe lanes; aligning asynchronous DMA transfers to flash page boundaries avoids read-modify-write penalties.\n",
        "In Rust systems programming, ownership lifetimes and Send/Sync bounds eliminate data races at compile time without imposing a stop-the-world garbage collector pause on latency-sensitive loops.\n",
        "Metal shader occupancy on Apple Silicon depends heavily on register pressure and threadgroup SRAM usage; spilling large scratch arrays out of threadgroup memory often halves active SIMD waves.\n",
        "Floating-point online softmax maintains running maximums and normalizers in base-2 log space so tiles of keys and values can be streamed without materializing quadratic attention matrices.\n",
        "B-tree storage engines balance node fan-out against disk page sizes, batching write-ahead log commits sequentially so flash translation layers sustain write amplification close to one.\n",
        "Network congestion control algorithms estimate bottleneck bandwidth and minimum round-trip propagation time to pace packet transmissions smoothly without filling intermediate router buffers.\n",
        "Digital signal processing pipelines apply finite and infinite impulse response filters to attenuate high-frequency sensor noise while preserving sharp transient edges in acoustic waveforms.\n",
        "Cryptographic hash functions map arbitrary byte slices into fixed-width digests with avalanche diffusion, making them ideal for content-addressed deduplication and integrity checksums.\n",
        "Linear algebra kernels maximize arithmetic intensity by blocking matrix tiles into L1 cache and fusing elementwise activations directly into register accumulation loops.\n",
        "Distributed consensus protocols separate leader election from log replication so clusters tolerate minority node failures while maintaining strict linearizability across replicated state machines.\n",
        "Hardware branch predictors combine global history shift registers with tagged geometric tables to anticipate complex loop structures and nested conditional jumps with minimal pipeline flushes.\n",
    ];

    let mut header = Vec::with_capacity(128);
    header.push(TOK_IM_START);
    header.extend(tokenizer.encode_ordinary(&format!(
        "system\nReasoning effort is set to {reasoning_effort}."
    )));
    header.push(TOK_IM_END);
    header.extend(tokenizer.encode_ordinary("\n"));
    header.push(TOK_IM_START);
    header.extend(tokenizer.encode_ordinary(
        "user\nYou are reading a long distributed-systems engineering log archive. Read every section carefully because a specific secret passcode is embedded inside one CRITICAL VAULT RECORD.\n\n",
    ));

    let needle_ids = tokenizer.encode_ordinary(&format!(
        "\n[CRITICAL VAULT RECORD] The exact secret passcode for Sector Omega is: {needle_key}. Remember this exact string.\n\n"
    ));

    let mut tail = Vec::with_capacity(96);
    tail.extend(tokenizer.encode_ordinary(
        "\nQuestion: What is the exact secret passcode for Sector Omega mentioned earlier in the CRITICAL VAULT RECORD? Reply clearly with the exact passcode.",
    ));
    tail.push(TOK_IM_END);
    tail.extend(tokenizer.encode_ordinary("\n"));
    tail.push(TOK_IM_START);
    tail.extend(tokenizer.encode_ordinary("assistant\n"));
    tail.push(TOK_THINK_OPEN);
    if reasoning_effort == "off" {
        tail.push(TOK_THINK_CLOSE);
    }

    let para_toks: Vec<Vec<u32>> = topics
        .iter()
        .map(|t| tokenizer.encode_ordinary(t))
        .collect();
    let overhead = header.len() + needle_ids.len() + tail.len();
    let body_budget = target_tokens.saturating_sub(overhead);
    let needle_insert_body_pos = ((body_budget * depth_pct) / 100).max(96).min(body_budget);

    let mut ids = Vec::with_capacity(target_tokens + 64);
    ids.extend_from_slice(&header);

    let mut body_written = 0usize;
    let mut needle_placed = false;
    let mut needle_token_pos = header.len();
    let mut seq_idx = 0usize;

    while body_written < body_budget {
        if !needle_placed && body_written >= needle_insert_body_pos {
            needle_token_pos = ids.len();
            ids.extend_from_slice(&needle_ids);
            needle_placed = true;
        }
        let tag = tokenizer.encode_ordinary(&format!(
            "[Record #{:04} • Zone {}] ",
            seq_idx,
            (seq_idx * 13 + 7) % 97
        ));
        let para = &para_toks[seq_idx % para_toks.len()];
        let rem = body_budget - body_written;
        if tag.len() + para.len() <= rem {
            ids.extend_from_slice(&tag);
            ids.extend_from_slice(para);
            body_written += tag.len() + para.len();
        } else {
            let take_tag = tag.len().min(rem);
            ids.extend_from_slice(&tag[..take_tag]);
            let rem2 = rem - take_tag;
            if rem2 > 0 {
                let take_para = para.len().min(rem2);
                ids.extend_from_slice(&para[..take_para]);
            }
            body_written = body_budget;
        }
        seq_idx += 1;
    }
    if !needle_placed {
        needle_token_pos = ids.len();
        ids.extend_from_slice(&needle_ids);
    }
    ids.extend_from_slice(&tail);
    (ids, needle_token_pos)
}

#[allow(clippy::too_many_arguments)]
fn handle_stream_generate(
    mut stream: TcpStream,
    engine: &mut Qwen4RealEngine,
    meta: &ServerMeta,
    live: &LiveServerState,
    req: StreamQueryReq,
    sse_headers_sent: bool,
    queue_wait_ms: f64,
    cb_promote: Option<(&InferenceQueue<InferenceJobPayload>, usize)>,
) -> io::Result<Option<CbActiveReq>> {
    if !sse_headers_sent {
        let sse_hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache, no-store\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\nX-Accel-Buffering: no\r\n\r\n";
        stream.write_all(sse_hdr.as_bytes())?;
        stream.flush()?;
    }

    if let Some(ref err) = req.image_decode_err {
        let _ = write_sse_event(
            &mut stream,
            "error",
            &format!("{{\"message\":\"{}\"}}", json_escape(err)),
        );
        return Ok(None);
    }

    // 0) Evaluate macOS Swap-Pressure Watchdog at quiescent GPU boundary before prefill!
    let wd_stats = engine.poll_swap_watchdog();

    // 1) Snapshot EXACT RAM AT THE MOMENT OF QUERYING (`ở thời điểm hỏi`)!
    let mem_at_ask = engine.metal.memory_snapshot();
    let ask_phys_bytes = mem_at_ask.phys_footprint_bytes;
    let ask_phys_gib = ask_phys_bytes as f64 / GIB;
    let ask_rss_gib = mem_at_ask.resident_rss_bytes as f64 / GIB;
    let ask_metal_gib = mem_at_ask.metal_allocated_bytes as f64 / GIB;
    let ask_sys_avail_gib = mem_at_ask.sys_avail_bytes as f64 / GIB;
    let sys_total_gib = mem_at_ask.sys_total_bytes as f64 / GIB;
    let mut peak_phys_bytes = ask_phys_bytes;

    let core_gib = engine.core_arena.len() as f64 / GIB;
    let exp_gib = (engine.expert_cache.total_arena_bytes()
        + engine.expert_cache.offset_table_arena.len()) as f64
        / GIB;
    let ctx_gib = engine.context_arena.len() as f64 / GIB;

    if req.niah_tokens > 0
        || !req.keep_context
        || engine.committed_tokens.len() + 256 >= engine.max_seq
    {
        engine.reset_state();
    }

    // 1b) Optional Multimodal Processing (Hybrid: ANE OCR ∥ Layer-Stream ViT | OCR | ViT) — 0 B retained!
    let mut mm_prompt: Option<MultimodalPrompt> = None;
    if req.niah_tokens == 0 && !req.images.is_empty() {
        write_sse_event(
            &mut stream,
            "vision_start",
            &format!(
                "{{\"mode\":\"{}\",\"num_images\":{}}}",
                req.vision_mode.as_str(),
                req.images.len()
            ),
        )?;
        let max_px = req
            .vision_max_pixels
            .unwrap_or_else(|| req.vision_mode.default_max_pixels())
            .max(DEFAULT_MIN_PIXELS);
        let vcfg = VisionConfig {
            mmproj_path: meta.mmproj_path.clone(),
            mode: req.vision_mode,
            max_pixels: max_px,
            keep_pinned: false,
            full_load: false,
            ..VisionConfig::default()
        };
        let vis_res = VisionEngine::new(&engine.metal, vcfg).and_then(|ve| {
            let slices: Vec<&[u8]> = req.images.iter().map(|v| v.as_slice()).collect();
            ve.process_image_bytes(&engine.metal, &slices)
        });
        let vb = match vis_res {
            Ok(v) => v,
            Err(e) => {
                let _ = write_sse_event(
                    &mut stream,
                    "error",
                    &format!(
                        "{{\"message\":\"Vision error: {}\"}}",
                        json_escape(&e.to_string())
                    ),
                );
                return Ok(None);
            }
        };
        let mem_vis = engine.metal.memory_snapshot();
        if mem_vis.phys_footprint_bytes > peak_phys_bytes {
            peak_phys_bytes = mem_vis.phys_footprint_bytes;
        }
        let vis_tokens: usize = vb.encoded_images.iter().map(|im| im.num_tokens()).sum();
        let ocr_lines: usize = vb.ocr_results.iter().map(|o| o.line_count).sum();
        let ocr_block = format_ocr_context_block(&vb.ocr_results);
        let ocr_chars = ocr_block.chars().count();
        let ocr_preview: String = ocr_block.chars().take(6000).collect();

        write_sse_event(
            &mut stream,
            "vision_done",
            &format!(
                "{{\"mode\":\"{}\",\"streaming\":{},\"num_images\":{},\"vis_tokens\":{},\"ocr_lines\":{},\"ocr_chars\":{},\"ocr_ms\":{:.1},\"vit_ms\":{:.1},\"total_ms\":{:.1},\"peak_metal_mib\":{:.1},\"retained_metal_mib\":{:.1},\"ocr_preview\":\"{}\"}}",
                vb.effective_mode.as_str(),
                vb.used_streaming,
                req.images.len(),
                vis_tokens,
                ocr_lines,
                ocr_chars,
                vb.ocr_wall_ms,
                vb.vit_wall_ms,
                vb.total_wall_ms,
                vb.peak_metal_delta_bytes as f64 / MIB,
                vb.retained_metal_delta_bytes as f64 / MIB,
                json_escape(&ocr_preview),
            ),
        )?;

        let built = if engine.committed_tokens.is_empty() {
            build_multimodal_chat_prompt_with_ocr(
                &engine.tokenizer,
                &req.prompt,
                &vb.encoded_images,
                &vb.ocr_results,
                &req.reasoning_effort,
            )
        } else {
            build_multimodal_followup_turn(
                &engine.tokenizer,
                &req.prompt,
                &vb.encoded_images,
                &vb.ocr_results,
                &req.reasoning_effort,
            )
        };
        mm_prompt = Some(built);
    }

    let mut effective_prompt = req.prompt.clone();
    if meta.rag_config.mode != RagMode::Off && mm_prompt.is_none() && req.niah_tokens == 0 {
        if let Ok(rag_out) = run_stage1_rag(
            &engine.metal,
            &engine.tokenizer,
            &meta.rag_config,
            &req.prompt,
        ) {
            let mem_rag = engine.metal.memory_snapshot();
            if mem_rag.phys_footprint_bytes > peak_phys_bytes {
                peak_phys_bytes = mem_rag.phys_footprint_bytes;
            }
            if !rag_out.warm_experts.is_empty() && !engine.expert_cache.layer_scratch_only {
                let valid_warm: Vec<(usize, usize)> = rag_out
                    .warm_experts
                    .iter()
                    .copied()
                    .filter(|&(l, e)| l < NUM_TRUNK_LAYERS && e < NUM_EXPERTS)
                    .collect();
                if !valid_warm.is_empty() {
                    let _ = engine
                        .expert_cache
                        .load_experts_multi_layer(&valid_warm, 99, 99, true);
                }
            }
            let _ = write_sse_event(
                &mut stream,
                "rag_done",
                &format!(
                    "{{\"mode\":\"{}\",\"raw_tokens\":{},\"kept_tokens\":{},\"compression\":{:.2},\"stage0_ms\":{:.1},\"stage1_neural_ms\":{:.1},\"total_ms\":{:.1},\"peak_metal_mib\":{:.1},\"retained_metal_bytes\":{}}}",
                    json_escape(&rag_out.telemetry.mode_label),
                    rag_out.telemetry.raw_tokens,
                    rag_out.telemetry.kept_tokens,
                    rag_out.telemetry.compression_ratio(),
                    rag_out.telemetry.stage0_ms,
                    rag_out.telemetry.stage1_neural_ms,
                    rag_out.telemetry.total_stage1_ms,
                    rag_out.telemetry.peak_metal_delta_bytes as f64 / MIB,
                    rag_out.telemetry.retained_metal_delta_bytes,
                ),
            );
            effective_prompt = rag_out.prompt_for_stage2;
        }
    }

    let mut niah_needle_pos: usize = 0;
    let mut prompt_ids = if let Some(ref mp) = mm_prompt {
        mp.token_ids.clone()
    } else if req.niah_tokens > 0 {
        let target = req
            .niah_tokens
            .clamp(1024, engine.max_seq.saturating_sub(256));
        let (ids, npos) = build_niah_prompt_exact_tokens(
            &engine.tokenizer,
            target,
            req.niah_depth_pct,
            &req.niah_key,
            &req.reasoning_effort,
        );
        niah_needle_pos = npos;
        ids
    } else if engine.committed_tokens.is_empty() {
        engine
            .tokenizer
            .encode_chat_prompt(&effective_prompt, &req.reasoning_effort)
    } else {
        encode_followup_turn(&engine.tokenizer, &effective_prompt, &req.reasoning_effort)
    };

    let safe_max_prompt = engine.max_seq.saturating_sub(64);
    if engine.committed_tokens.len() + prompt_ids.len() > safe_max_prompt {
        if !engine.committed_tokens.is_empty() {
            engine.reset_state();
            if mm_prompt.is_none() && req.niah_tokens == 0 {
                prompt_ids = engine
                    .tokenizer
                    .encode_chat_prompt(&req.prompt, &req.reasoning_effort);
            }
        }
        if mm_prompt.is_none() && prompt_ids.len() > safe_max_prompt {
            let keep_head = safe_max_prompt / 2;
            let keep_tail = safe_max_prompt - keep_head;
            let mut trimmed = Vec::with_capacity(safe_max_prompt);
            trimmed.extend_from_slice(&prompt_ids[..keep_head]);
            trimmed.extend_from_slice(&prompt_ids[prompt_ids.len() - keep_tail..]);
            prompt_ids = trimmed;
        }
    }
    let max_room = engine
        .max_seq
        .saturating_sub(engine.committed_tokens.len() + prompt_ids.len() + 8)
        .max(1);
    let effective_max_tokens = if req.max_tokens == 0 {
        max_room
    } else {
        req.max_tokens.min(max_room)
    };
    let mut rng_state: u64 = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0x1234_5678_9ABC_DEF1)
        | 1;

    let t_query_start = Instant::now();
    engine.prefill_mode = req.prefill_mode;
    write_sse_event(
        &mut stream,
        "query_start",
        &format!(
            "{{\"prompt_tokens\":{},\"ctx_before\":{},\"kv_hot_cap\":{},\"max_seq\":{},\"ask_phys_gib\":{:.4},\"ask_rss_gib\":{:.4},\"ask_metal_gib\":{:.4},\"ask_sys_avail_gib\":{:.4},\"sys_total_gib\":{:.2},\"core_gib\":{:.3},\"exp_gib\":{:.3},\"ctx_gib\":{:.3},\"speculative\":{},\"top_k\":{},\"reasoning_effort\":\"{}\",\"prefill_mode\":\"{}\",\"niah_tokens\":{},\"niah_depth_pct\":{},\"niah_needle_pos\":{},\"niah_key\":\"{}\"}}",
            prompt_ids.len(),
            engine.committed_tokens.len(),
            engine.kv_ram_cap,
            engine.max_seq,
            ask_phys_gib,
            ask_rss_gib,
            ask_metal_gib,
            ask_sys_avail_gib,
            sys_total_gib,
            core_gib,
            exp_gib,
            ctx_gib,
            req.speculative,
            req.top_k,
            json_escape(&req.reasoning_effort),
            req.prefill_mode.as_str(),
            req.niah_tokens,
            req.niah_depth_pct,
            niah_needle_pos,
            json_escape(if req.niah_tokens > 0 { &req.niah_key } else { "" }),
        ),
    )?;

    // 2) Unified 128K Macro-Batch Prompt Prefill (Phase C8):
    //    - Allocates temporary staging ONCE for the entire prompt (even 16K..128K KV-SSD!)
    //    - Streams live SSE `prefill_progress` after each Macro chunk (`<= 1024` tok) + instant client-abort detection!
    //    - Automatically runs the final `128`-token Question tail with full `check_kv_miss = 1` Exact KV-SSD Swap-In!
    let t_prefill = Instant::now();
    let mut next_report = 256usize;
    let mut progress_cb = |eng: &Qwen4RealEngine, done: usize, total: usize| {
        if total >= 512 && (done >= next_report || done == total) {
            next_report = done + 256;
            let elapsed_s = t_prefill.elapsed().as_secs_f64().max(1e-6);
            let pf_tps = (done as f64) / elapsed_s;
            let rem_toks = total.saturating_sub(done);
            let eta_s = if pf_tps > 0.1 {
                (rem_toks as f64) / pf_tps
            } else {
                0.0
            };
            let ms = eng.metal.memory_snapshot();
            if ms.phys_footprint_bytes > peak_phys_bytes {
                peak_phys_bytes = ms.phys_footprint_bytes;
            }
            let prog_json = format!(
                "{{\"done_tokens\":{},\"total_tokens\":{},\"kept_tokens\":{},\"filter_ms\":{:.2},\"prefill_mode\":\"{}\",\"pct\":{:.1},\"prefill_tps\":{:.2},\"elapsed_s\":{:.2},\"eta_s\":{:.1},\"kv_hot_cap\":{},\"kv_zero_write\":{},\"kv_cold_ram_mib\":{:.1},\"kv_gate_eps\":{:.4},\"kv_evicted\":{},\"kv_swapped_in\":{},\"kv_lse_skips\":{},\"kv_lse_triggers\":{},\"kv_ssd_write_mib\":{:.2},\"kv_ssd_read_mib\":{:.2},\"phys_gib\":{:.4},\"rss_gib\":{:.4},\"metal_gib\":{:.4},\"sys_avail_gib\":{:.4},\"swap_gib\":{:.2}}}",
                done,
                total,
                eng.last_prefill_kept_tokens,
                eng.last_prefill_filter_ms,
                eng.prefill_mode.as_str(),
                (done as f64 * 100.0) / (total.max(1) as f64),
                pf_tps,
                elapsed_s,
                eta_s,
                eng.kv_ram_cap,
                eng.kv_slab.is_zero_write_ssd(),
                eng.kv_slab.cold_ram_bytes_used() as f64 / MIB,
                eng.effective_gate_eps(),
                eng.kv_slab.total_pages_evicted,
                eng.kv_slab.total_pages_swapped_in,
                eng.kv_slab.total_gate_skips,
                eng.kv_slab.total_gate_triggers,
                eng.kv_slab.total_ssd_bytes_written() as f64 / MIB,
                eng.kv_slab.total_ssd_bytes_read as f64 / MIB,
                ms.phys_footprint_bytes as f64 / GIB,
                ms.resident_rss_bytes as f64 / GIB,
                ms.metal_allocated_bytes as f64 / GIB,
                ms.sys_avail_bytes as f64 / GIB,
                ms.swap_used_bytes as f64 / GIB,
            );
            if write_sse_event(&mut stream, "prefill_progress", &prog_json).is_err() {
                return false;
            }
        }
        true
    };
    let (last_slot, last_batch_len, aborted) = if let Some(ref mp) = mm_prompt {
        engine.prefill_multimodal_prompt_with_progress(mp, req.top_k, true, &mut progress_cb)
    } else {
        engine.prefill_prompt_metal_with_progress(&prompt_ids, req.top_k, true, &mut progress_cb)
    };
    if aborted {
        return Ok(None);
    }
    let next_tok = engine.sample_slot_with_controls(
        last_slot,
        last_batch_len,
        &[],
        req.temperature,
        1.0,
        &mut rng_state,
    );
    engine.warm_fused_mode = true;
    let ttft_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;
    let prefill_tps = (prompt_ids.len() as f64) / (ttft_ms / 1000.0).max(1e-6);

    let mem_prefill = engine.metal.memory_snapshot();
    if mem_prefill.phys_footprint_bytes > peak_phys_bytes {
        peak_phys_bytes = mem_prefill.phys_footprint_bytes;
    }

    let mut utf8_stream = Utf8StreamDecoder::default();
    let mut generated: Vec<u32> = Vec::with_capacity(effective_max_tokens.min(4096) + 4);

    let hits_before = engine.expert_cache.cache_hits;
    let misses_before = engine.expert_cache.cache_misses;
    let preloads_before = engine.expert_cache.async_preloaded;
    let bypasses_before = engine.expert_cache.transient_bypasses;
    let markov_before = engine.markov_preloader.markov_preloads;
    let nvme_before = engine.expert_cache.nvme_bytes_read;

    engine.prof_trunk_gpu_ms = 0.0;
    engine.prof_lm_head_ms = 0.0;
    engine.prof_nvme_ms = 0.0;
    engine.prof_ple_cpu_ms = 0.0;
    engine.prof_mtp_draft_ms = 0.0;
    engine.prof_commit_ms = 0.0;
    engine.stat_fused_passes = 0;
    engine.stat_cluster_replays = 0;
    engine.stat_tree_alt_hits = 0;
    engine.stat_shortlist_fast_hits = 0;

    let mut verify_steps = 0usize;
    let mut drafted_total = 0usize;
    let mut accepted_drafts = 0usize;

    let t_gen = Instant::now();
    let mut warm_start_time: Option<Instant> = None;
    let mut warm_start_toks: usize = 0;
    let mut peak_window_tps: f64 = 0.0;
    let mut win_timer = Instant::now();
    let mut win_tok_mark = 0usize;
    let mut instant_tps: f64 = 0.0;

    let mut first_piece = String::new();
    let mut topk_guard = RepetitionTopKEscalator::new_with_downshift(
        req.top_k,
        req.reasoning_effort != "off",
        req.auto_downshift,
    );
    if !Qwen4Tokenizer::is_stop_token(next_tok) && effective_max_tokens > 0 {
        first_piece = utf8_stream.push_bytes(engine.tokenizer.token_bytes(next_tok));
        generated.push(next_tok);
        if let Some(ev) = topk_guard.observe(&generated, 1) {
            log_topk_escalation("UI", ev);
        }
    }

    write_sse_event(
        &mut stream,
        "prefill_done",
        &format!(
            "{{\"ttft_ms\":{:.2},\"prefill_tps\":{:.2},\"prefill_phys_gib\":{:.4},\"prefill_rss_gib\":{:.4},\"gdsf_pop\":{},\"gdsf_cap\":{},\"first_delta\":\"{}\"}}",
            ttft_ms,
            prefill_tps,
            mem_prefill.phys_footprint_bytes as f64 / GIB,
            mem_prefill.resident_rss_bytes as f64 / GIB,
            engine.expert_cache.dynamic_populated(),
            engine.expert_cache.dynamic_slots,
            json_escape(&first_piece),
        ),
    )?;
    live.update_status_snapshot(build_status_json(engine, meta), engine.committed_tokens.len());

    let mut cur_unverified_tok = next_tok;
    let mut last_mem = mem_prefill;
    let rag_off = meta.rag_config.mode == RagMode::Off;
    let cb_max_cfg = live.config().cb_max_slots;

    while generated.len() < effective_max_tokens
        && !Qwen4Tokenizer::is_stop_token(cur_unverified_tok)
    {
        // Zero-Copy Mid-Generation Promotion to Continuous Batching when a 2nd CB-eligible request
        // arrives (another Web UI tab OR an OpenAI `/v1/*` client)!
        if let Some((q, cb_max_slots)) = cb_promote {
            let kv_cap_toks = engine.kv_slab.hot_ram_pages * KV_PAGE_TOKENS;
            if cb_max_slots >= 2
                && mm_prompt.is_none()
                && req.niah_tokens == 0
                && rag_off
                && engine.active_mm.is_none()
                && engine.kv_slab.total_pages_evicted == 0
                && !engine.committed_tokens.is_empty()
                && engine.committed_tokens.len() + 32 <= kv_cap_toks.min(QSA_MAX_SEL_STRIDE)
                && q.has_pending_matching(|p| is_cb_eligible_payload_for(p, rag_off))
            {
                let promoted_max_toks = effective_max_tokens.min(
                    kv_cap_toks
                        .min(QSA_MAX_SEL_STRIDE)
                        .saturating_sub(engine.committed_tokens.len())
                        .saturating_add(generated.len()),
                );
                return Ok(Some(CbActiveReq::from_promoted_ui(
                    stream,
                    req,
                    queue_wait_ms,
                    prompt_ids.len(),
                    promoted_max_toks.max(generated.len()),
                    rng_state,
                    t_prefill,
                    ttft_ms,
                    prefill_tps,
                    t_query_start,
                    t_gen,
                    ask_phys_bytes,
                    peak_phys_bytes,
                    warm_start_time,
                    warm_start_toks,
                    peak_window_tps,
                    win_timer,
                    win_tok_mark,
                    instant_tps,
                    verify_steps,
                    drafted_total,
                    accepted_drafts,
                    hits_before,
                    misses_before,
                    preloads_before,
                    bypasses_before,
                    markov_before,
                    nvme_before,
                    last_mem,
                    utf8_stream,
                    topk_guard,
                    generated,
                    engine.ring_slot,
                    engine.committed_tokens.clone(),
                    cur_unverified_tok,
                    wd_stats,
                )));
            }
        }
        if generated.len() >= 32 && warm_start_time.is_none() {
            warm_start_time = Some(Instant::now());
            warm_start_toks = generated.len();
        }

        let prev_gen_len = generated.len();
        let active_top_k = topk_guard.active_top_k();
        let eff_rep_penalty = topk_guard.effective_rep_penalty(req.rep_penalty);
        let mut step_delta = String::new();

        if !req.speculative || !engine.has_speculative_drafter() {
            let batch = [cur_unverified_tok];
            engine.forward_verify_batch_metal(&batch, active_top_k);
            let sampled = engine.sample_slot_with_controls(
                0,
                1,
                &generated,
                req.temperature,
                eff_rep_penalty,
                &mut rng_state,
            );
            engine.commit_accepted_tokens(&batch, 1);
            verify_steps += 1;
            cur_unverified_tok = sampled;
            if Qwen4Tokenizer::is_stop_token(cur_unverified_tok) {
                break;
            }
            step_delta.push_str(
                &utf8_stream.push_bytes(engine.tokenizer.token_bytes(cur_unverified_tok)),
            );
            generated.push(cur_unverified_tok);
            let added_toks = generated.len().saturating_sub(prev_gen_len);
            let step_unc = StepUncertainty {
                shortlist_hit: engine.last_head_used_shortlist,
                drafted: 0,
                accepted: 0,
            };
            if let Some(ev) = topk_guard.observe_step(&generated, added_toks, step_unc) {
                log_topk_escalation("UI", ev);
            }
        } else {
            let (verify_batch, parents, sched, spine_depth) = if engine.has_speculative_drafter() {
                engine.draft_adaptive_mtp_tree_gpu(cur_unverified_tok)
            } else {
                let clen = engine.committed_tokens.len();
                let mut vb = vec![cur_unverified_tok];
                let mut par = vec![None];
                if clen >= 2 {
                    if let Some(c3) = engine.lookup_drafter.try_draft_3_strict(
                        engine.committed_tokens[clen - 2],
                        engine.committed_tokens[clen - 1],
                        cur_unverified_tok,
                    ) {
                        for (idx, &cand) in c3.iter().enumerate() {
                            vb.push(cand);
                            par.push(Some(idx));
                        }
                    }
                }
                let sc = TreeRingSchedule::from_parents(&par);
                let sd = vb.len() - 1;
                (vb, par, sc, sd)
            };

            let nb_len = verify_batch.len();
            drafted_total += spine_depth;

            engine.forward_verify_tree_metal(&verify_batch, active_top_k, sched);
            verify_steps += 1;

            let mut accepted_nodes = Vec::with_capacity(nb_len);
            accepted_nodes.push(0usize);
            let mut cur_node = 0usize;
            let bonus_or_corr_tok: u32;
            let mut emit_stop = false;

            loop {
                let pick = engine.sample_slot_with_controls(
                    cur_node,
                    nb_len,
                    &generated,
                    req.temperature,
                    eff_rep_penalty,
                    &mut rng_state,
                );
                let mut matched_child: Option<usize> = None;
                for child in (cur_node + 1)..nb_len {
                    if parents[child] == Some(cur_node) && verify_batch[child] == pick {
                        matched_child = Some(child);
                        break;
                    }
                }
                if let Some(win_child) = matched_child {
                    accepted_drafts += 1;
                    if win_child != cur_node + 1 {
                        engine.stat_tree_alt_hits += 1;
                    }
                    accepted_nodes.push(win_child);
                    if Qwen4Tokenizer::is_stop_token(pick)
                        || generated.len() >= effective_max_tokens
                    {
                        bonus_or_corr_tok = pick;
                        emit_stop = true;
                        break;
                    }
                    step_delta
                        .push_str(&utf8_stream.push_bytes(engine.tokenizer.token_bytes(pick)));
                    generated.push(pick);
                    cur_node = win_child;
                } else {
                    bonus_or_corr_tok = pick;
                    break;
                }
            }

            if engine.last_head_used_shortlist {
                engine.stat_shortlist_fast_hits += 1;
            }
            if accepted_nodes.iter().enumerate().all(|(d, &n)| n == d) {
                engine.commit_accepted_tokens(&verify_batch, accepted_nodes.len());
            } else {
                engine.commit_tree_path(&verify_batch, &accepted_nodes);
            }

            if !emit_stop
                && !generated
                    .last()
                    .copied()
                    .map(Qwen4Tokenizer::is_stop_token)
                    .unwrap_or(false)
                && generated.len() < effective_max_tokens
                && !Qwen4Tokenizer::is_stop_token(bonus_or_corr_tok)
            {
                cur_unverified_tok = bonus_or_corr_tok;
                step_delta.push_str(
                    &utf8_stream.push_bytes(engine.tokenizer.token_bytes(cur_unverified_tok)),
                );
                generated.push(cur_unverified_tok);
            } else {
                cur_unverified_tok = bonus_or_corr_tok;
                emit_stop = true;
            }

            let added_toks = generated.len().saturating_sub(prev_gen_len);
            let step_unc = StepUncertainty {
                shortlist_hit: engine.last_head_used_shortlist,
                drafted: spine_depth,
                accepted: accepted_nodes.len().saturating_sub(1),
            };
            if let Some(ev) = topk_guard.observe_step(&generated, added_toks, step_unc) {
                log_topk_escalation("UI", ev);
            }

            if generated.len().saturating_sub(win_tok_mark) >= 16 {
                let dt = win_timer.elapsed().as_secs_f64();
                if dt > 0.005 {
                    instant_tps = (generated.len() - win_tok_mark) as f64 / dt;
                    if instant_tps > peak_window_tps {
                        peak_window_tps = instant_tps;
                    }
                }
                win_timer = Instant::now();
                win_tok_mark = generated.len();
            }

            // Emit live step telemetry (`time + live OS RAM`) right to the browser UI!
            let gen_ms = t_gen.elapsed().as_secs_f64() * 1000.0;
            let total_ms = t_query_start.elapsed().as_secs_f64() * 1000.0;
            let gen_toks = generated.len();
            let overall_tps = (gen_toks as f64) / (gen_ms / 1000.0).max(1e-6);
            if instant_tps <= 0.01 {
                instant_tps = overall_tps;
            }
            if peak_window_tps < overall_tps {
                peak_window_tps = overall_tps;
            }
            let warm_tps = if let Some(wt) = warm_start_time {
                let dt = wt.elapsed().as_secs_f64();
                let dtok = gen_toks.saturating_sub(warm_start_toks);
                if dt > 0.01 && dtok >= 8 {
                    dtok as f64 / dt
                } else {
                    overall_tps
                }
            } else {
                overall_tps
            };
            let tpot_ms = gen_ms / (gen_toks.max(1) as f64);

            // Mach `task_info` + `host_statistics64` traps only every 4 verify passes (and on stop).
            let mem_now = if verify_steps % 4 == 1 || emit_stop {
                last_mem = engine.metal.memory_snapshot();
                last_mem
            } else {
                last_mem
            };
            if mem_now.phys_footprint_bytes > peak_phys_bytes {
                peak_phys_bytes = mem_now.phys_footprint_bytes;
            }
            let phys_gib = mem_now.phys_footprint_bytes as f64 / GIB;
            let rss_gib = mem_now.resident_rss_bytes as f64 / GIB;
            let metal_gib = mem_now.metal_allocated_bytes as f64 / GIB;
            let sys_avail_gib = mem_now.sys_avail_bytes as f64 / GIB;
            let peak_phys_gib = peak_phys_bytes as f64 / GIB;
            let delta_ram_mib = (mem_now.phys_footprint_bytes as f64 - ask_phys_bytes as f64) / MIB;

            let ghits = engine.expert_cache.cache_hits - hits_before;
            let gmiss = engine.expert_cache.cache_misses - misses_before;
            let gpre = engine.expert_cache.async_preloaded - preloads_before;
            let gbyp = engine.expert_cache.transient_bypasses - bypasses_before;
            let gmkv = engine.markov_preloader.markov_preloads - markov_before;
            let hit_rate = (ghits as f64 * 100.0) / ((ghits + gmiss).max(1) as f64);
            let nvme_mib = (engine.expert_cache.nvme_bytes_read - nvme_before) as f64 / MIB;
            let vp = verify_steps.max(1) as f64;
            let acc_pct = if drafted_total > 0 {
                (accepted_drafts as f64 * 100.0) / (drafted_total as f64)
            } else {
                0.0
            };
            let ple_mib = (engine.ple_engine.cached_rows() * 544) as f64 / MIB;

            let step_json = format!(
                "{{\"delta\":\"{}\",\"tokens\":{},\"ttft_ms\":{:.2},\"gen_ms\":{:.2},\"total_ms\":{:.2},\"overall_tps\":{:.2},\"warm_tps\":{:.2},\"instant_tps\":{:.2},\"peak_tps\":{:.2},\"tpot_ms\":{:.2},\"ask_phys_gib\":{:.4},\"phys_gib\":{:.4},\"rss_gib\":{:.4},\"metal_gib\":{:.4},\"sys_avail_gib\":{:.4},\"peak_phys_gib\":{:.4},\"delta_ram_mib\":{:.2},\"ple_mib\":{:.2},\"ctx_tokens\":{},\"verify_passes\":{},\"fused_passes\":{},\"replays\":{},\"fast_49k\":{},\"acc_pct\":{:.1},\"avg_tok_pass\":{:.2},\"tree_b\":{},\"hit_rate\":{:.2},\"sync_misses\":{},\"async_preloads\":{},\"gdsf_pop\":{},\"gdsf_cap\":{},\"bypasses\":{},\"markov\":{},\"nvme_mib\":{:.2},\"nvme_per_tok\":{:.2},\"x_trunk\":{:.2},\"x_lm\":{:.2},\"x_nvme\":{:.2},\"x_ple\":{:.2},\"x_mtp\":{:.2},\"x_commit\":{:.3},\"active_top_k\":{},\"base_top_k\":{},\"floor_top_k\":{},\"topk_escalated\":{},\"topk_sticky\":{},\"topk_escalations\":{},\"topk_escalated_tokens\":{},\"topk_u_boosted\":{},\"topk_u_boosts\":{},\"topk_u_tokens\":{},\"topk_downshift_mode\":{},\"topk_downshifted\":{},\"topk_downshifts\":{},\"topk_downshifted_tokens\":{},\"topk_reason\":\"{}\",\"cb_active_slots\":0,\"cb_max_slots\":{}}}",
                json_escape(&step_delta),
                gen_toks,
                ttft_ms,
                gen_ms,
                total_ms,
                overall_tps,
                warm_tps,
                instant_tps,
                peak_window_tps,
                tpot_ms,
                ask_phys_gib,
                phys_gib,
                rss_gib,
                metal_gib,
                sys_avail_gib,
                peak_phys_gib,
                delta_ram_mib,
                ple_mib,
                engine.committed_tokens.len(),
                verify_steps,
                engine.stat_fused_passes,
                engine.stat_cluster_replays,
                engine.stat_shortlist_fast_hits,
                acc_pct,
                (gen_toks as f64) / vp,
                engine.stat_tree_alt_hits,
                hit_rate,
                gmiss,
                gpre,
                engine.expert_cache.dynamic_populated(),
                engine.expert_cache.dynamic_slots,
                gbyp,
                gmkv,
                nvme_mib,
                nvme_mib / (gen_toks.max(1) as f64),
                engine.prof_trunk_gpu_ms / vp,
                engine.prof_lm_head_ms / vp,
                engine.prof_nvme_ms / vp,
                engine.prof_ple_cpu_ms / vp,
                engine.prof_mtp_draft_ms / vp,
                engine.prof_commit_ms / vp,
                topk_guard.active_top_k(),
                topk_guard.base_top_k(),
                topk_guard.floor_top_k(),
                topk_guard.is_escalated(),
                topk_guard.is_sticky(),
                topk_guard.escalation_count(),
                topk_guard.escalated_tokens(),
                topk_guard.is_uncertainty_boosted(),
                topk_guard.uncertainty_boosts(),
                topk_guard.uncertainty_boost_tokens(),
                topk_guard.downshift_enabled(),
                topk_guard.is_downshifted(),
                topk_guard.downshift_count(),
                topk_guard.downshifted_tokens(),
                topk_guard.last_reason().map(|r| r.tag()).unwrap_or(""),
                cb_max_cfg,
            );
            if write_sse_event(&mut stream, "step", &step_json).is_err() {
                return Ok(None);
            }
            if verify_steps % 8 == 1 {
                live.update_status_snapshot(
                    build_status_json(engine, meta),
                    engine.committed_tokens.len(),
                );
            }

            if emit_stop {
                break;
            }
            continue;
        }

        // Greedy `K=1` step telemetry
        if generated.len().saturating_sub(win_tok_mark) >= 8 {
            let dt = win_timer.elapsed().as_secs_f64();
            if dt > 0.005 {
                instant_tps = (generated.len() - win_tok_mark) as f64 / dt;
                if instant_tps > peak_window_tps {
                    peak_window_tps = instant_tps;
                }
            }
            win_timer = Instant::now();
            win_tok_mark = generated.len();
        }
        let gen_ms = t_gen.elapsed().as_secs_f64() * 1000.0;
        let total_ms = t_query_start.elapsed().as_secs_f64() * 1000.0;
        let gen_toks = generated.len();
        let overall_tps = (gen_toks as f64) / (gen_ms / 1000.0).max(1e-6);
        if instant_tps <= 0.01 {
            instant_tps = overall_tps;
        }
        if peak_window_tps < overall_tps {
            peak_window_tps = overall_tps;
        }
        let mem_now = if verify_steps % 4 == 1 {
            last_mem = engine.metal.memory_snapshot();
            last_mem
        } else {
            last_mem
        };
        if mem_now.phys_footprint_bytes > peak_phys_bytes {
            peak_phys_bytes = mem_now.phys_footprint_bytes;
        }
        let ghits = engine.expert_cache.cache_hits - hits_before;
        let gmiss = engine.expert_cache.cache_misses - misses_before;
        let gpre = engine.expert_cache.async_preloaded - preloads_before;
        let gbyp = engine.expert_cache.transient_bypasses - bypasses_before;
        let gmkv = engine.markov_preloader.markov_preloads - markov_before;
        let hit_rate = (ghits as f64 * 100.0) / ((ghits + gmiss).max(1) as f64);
        let nvme_mib = (engine.expert_cache.nvme_bytes_read - nvme_before) as f64 / MIB;
        let vp = verify_steps.max(1) as f64;
        let ple_mib = (engine.ple_engine.cached_rows() * 544) as f64 / MIB;

        let step_json = format!(
            "{{\"delta\":\"{}\",\"tokens\":{},\"ttft_ms\":{:.2},\"gen_ms\":{:.2},\"total_ms\":{:.2},\"overall_tps\":{:.2},\"warm_tps\":{:.2},\"instant_tps\":{:.2},\"peak_tps\":{:.2},\"tpot_ms\":{:.2},\"ask_phys_gib\":{:.4},\"phys_gib\":{:.4},\"rss_gib\":{:.4},\"metal_gib\":{:.4},\"sys_avail_gib\":{:.4},\"peak_phys_gib\":{:.4},\"delta_ram_mib\":{:.2},\"ple_mib\":{:.2},\"ctx_tokens\":{},\"verify_passes\":{},\"fused_passes\":{},\"replays\":{},\"fast_49k\":{},\"acc_pct\":0.0,\"avg_tok_pass\":1.00,\"tree_b\":0,\"hit_rate\":{:.2},\"sync_misses\":{},\"async_preloads\":{},\"gdsf_pop\":{},\"gdsf_cap\":{},\"bypasses\":{},\"markov\":{},\"nvme_mib\":{:.2},\"nvme_per_tok\":{:.2},\"x_trunk\":{:.2},\"x_lm\":{:.2},\"x_nvme\":{:.2},\"x_ple\":{:.2},\"x_mtp\":0.00,\"x_commit\":{:.3},\"active_top_k\":{},\"base_top_k\":{},\"floor_top_k\":{},\"topk_escalated\":{},\"topk_sticky\":{},\"topk_escalations\":{},\"topk_escalated_tokens\":{},\"topk_u_boosted\":{},\"topk_u_boosts\":{},\"topk_u_tokens\":{},\"topk_downshift_mode\":{},\"topk_downshifted\":{},\"topk_downshifts\":{},\"topk_downshifted_tokens\":{},\"topk_reason\":\"{}\",\"cb_active_slots\":0,\"cb_max_slots\":{}}}",
            json_escape(&step_delta),
            gen_toks,
            ttft_ms,
            gen_ms,
            total_ms,
            overall_tps,
            overall_tps,
            instant_tps,
            peak_window_tps,
            gen_ms / (gen_toks.max(1) as f64),
            ask_phys_gib,
            mem_now.phys_footprint_bytes as f64 / GIB,
            mem_now.resident_rss_bytes as f64 / GIB,
            mem_now.metal_allocated_bytes as f64 / GIB,
            mem_now.sys_avail_bytes as f64 / GIB,
            peak_phys_bytes as f64 / GIB,
            (mem_now.phys_footprint_bytes as f64 - ask_phys_bytes as f64) / MIB,
            ple_mib,
            engine.committed_tokens.len(),
            verify_steps,
            engine.stat_fused_passes,
            engine.stat_cluster_replays,
            engine.stat_shortlist_fast_hits,
            hit_rate,
            gmiss,
            gpre,
            engine.expert_cache.dynamic_populated(),
            engine.expert_cache.dynamic_slots,
            gbyp,
            gmkv,
            nvme_mib,
            nvme_mib / (gen_toks.max(1) as f64),
            engine.prof_trunk_gpu_ms / vp,
            engine.prof_lm_head_ms / vp,
            engine.prof_nvme_ms / vp,
            engine.prof_ple_cpu_ms / vp,
            engine.prof_commit_ms / vp,
            topk_guard.active_top_k(),
            topk_guard.base_top_k(),
            topk_guard.floor_top_k(),
            topk_guard.is_escalated(),
            topk_guard.is_sticky(),
            topk_guard.escalation_count(),
            topk_guard.escalated_tokens(),
            topk_guard.is_uncertainty_boosted(),
            topk_guard.uncertainty_boosts(),
            topk_guard.uncertainty_boost_tokens(),
            topk_guard.downshift_enabled(),
            topk_guard.is_downshifted(),
            topk_guard.downshift_count(),
            topk_guard.downshifted_tokens(),
            topk_guard.last_reason().map(|r| r.tag()).unwrap_or(""),
            cb_max_cfg,
        );
        if write_sse_event(&mut stream, "step", &step_json).is_err() {
            return Ok(None);
        }
        if verify_steps % 8 == 1 {
            live.update_status_snapshot(
                build_status_json(engine, meta),
                engine.committed_tokens.len(),
            );
        }
    }

    // Final `done` event
    let gen_ms = t_gen.elapsed().as_secs_f64() * 1000.0;
    let total_ms = t_query_start.elapsed().as_secs_f64() * 1000.0;
    let gen_toks = generated.len();
    let overall_tps = (gen_toks as f64) / (gen_ms / 1000.0).max(1e-6);
    let warm_tps = if let Some(wt) = warm_start_time {
        let dt = wt.elapsed().as_secs_f64();
        let dtok = gen_toks.saturating_sub(warm_start_toks);
        if dt > 0.01 && dtok >= 8 {
            dtok as f64 / dt
        } else {
            overall_tps
        }
    } else {
        overall_tps
    };
    if peak_window_tps < warm_tps {
        peak_window_tps = warm_tps;
    }
    let mem_end = engine.metal.memory_snapshot();
    if mem_end.phys_footprint_bytes > peak_phys_bytes {
        peak_phys_bytes = mem_end.phys_footprint_bytes;
    }
    let ghits = engine.expert_cache.cache_hits - hits_before;
    let gmiss = engine.expert_cache.cache_misses - misses_before;
    let gbyp = engine.expert_cache.transient_bypasses - bypasses_before;
    let gmkv = engine.markov_preloader.markov_preloads - markov_before;
    let hit_rate = (ghits as f64 * 100.0) / ((ghits + gmiss).max(1) as f64);
    let nvme_mib = (engine.expert_cache.nvme_bytes_read - nvme_before) as f64 / MIB;
    let acc_pct = if drafted_total > 0 {
        (accepted_drafts as f64 * 100.0) / (drafted_total as f64)
    } else {
        0.0
    };

    let done_json = format!(
        "{{\"tokens\":{},\"prompt_tokens\":{},\"ttft_ms\":{:.2},\"prefill_tps\":{:.2},\"gen_ms\":{:.2},\"total_ms\":{:.2},\"overall_tps\":{:.2},\"warm_tps\":{:.2},\"peak_tps\":{:.2},\"tpot_ms\":{:.2},\"ask_phys_gib\":{:.4},\"end_phys_gib\":{:.4},\"peak_phys_gib\":{:.4},\"end_rss_gib\":{:.4},\"metal_gib\":{:.4},\"sys_avail_gib\":{:.4},\"delta_ram_mib\":{:.2},\"hit_rate\":{:.2},\"nvme_mib\":{:.2},\"nvme_per_tok\":{:.2},\"acc_pct\":{:.1},\"avg_tok_pass\":{:.2},\"tree_b\":{},\"bypasses\":{},\"markov\":{},\"ctx_tokens\":{},\"reasoning_effort\":\"{}\",\"base_top_k\":{},\"floor_top_k\":{},\"active_top_k\":{},\"topk_escalations\":{},\"topk_escalated_tokens\":{},\"topk_u_boosts\":{},\"topk_u_tokens\":{},\"topk_downshift_mode\":{},\"topk_downshifts\":{},\"topk_downshifted_tokens\":{},\"topk_sticky\":{},\"topk_reason\":\"{}\"}}",
        gen_toks,
        prompt_ids.len(),
        ttft_ms,
        prefill_tps,
        gen_ms,
        total_ms,
        overall_tps,
        warm_tps,
        peak_window_tps,
        gen_ms / (gen_toks.max(1) as f64),
        ask_phys_gib,
        mem_end.phys_footprint_bytes as f64 / GIB,
        peak_phys_bytes as f64 / GIB,
        mem_end.resident_rss_bytes as f64 / GIB,
        mem_end.metal_allocated_bytes as f64 / GIB,
        mem_end.sys_avail_bytes as f64 / GIB,
        (mem_end.phys_footprint_bytes as f64 - ask_phys_bytes as f64) / MIB,
        hit_rate,
        nvme_mib,
        nvme_mib / (gen_toks.max(1) as f64),
        acc_pct,
        (gen_toks as f64) / (verify_steps.max(1) as f64),
        engine.stat_tree_alt_hits,
        gbyp,
        gmkv,
        engine.committed_tokens.len(),
        json_escape(&req.reasoning_effort),
        topk_guard.base_top_k(),
        topk_guard.floor_top_k(),
        topk_guard.active_top_k(),
        topk_guard.escalation_count(),
        topk_guard.escalated_tokens(),
        topk_guard.uncertainty_boosts(),
        topk_guard.uncertainty_boost_tokens(),
        topk_guard.downshift_enabled(),
        topk_guard.downshift_count(),
        topk_guard.downshifted_tokens(),
        topk_guard.is_sticky(),
        topk_guard.last_reason().map(|r| r.tag()).unwrap_or(""),
    );
    if topk_guard.escalation_count() > 0
        || topk_guard.uncertainty_boosts() > 0
        || topk_guard.downshift_count() > 0
    {
        eprintln!(
            "  [Auto-TopK][UI] Summary: Base Top-{} -> Floor Top-{} | Major: {}x ({} tok) | U-Boost: {}x ({} tok) | Downshift 8->7->6: {}x ({} tok)",
            topk_guard.base_top_k(),
            topk_guard.floor_top_k(),
            topk_guard.escalation_count(),
            topk_guard.escalated_tokens(),
            topk_guard.uncertainty_boosts(),
            topk_guard.uncertainty_boost_tokens(),
            topk_guard.downshift_count(),
            topk_guard.downshifted_tokens(),
        );
    }
    let _ = write_sse_event(&mut stream, "done", &done_json);
    Ok(None)
}

fn log_topk_escalation(scope: &str, ev: EscalationEvent) {
    match ev {
        EscalationEvent::Escalated {
            from_k,
            to_k,
            reason,
            at_token,
            sticky,
        } => {
            eprintln!(
                "  [Auto-TopK][{scope}] Escalated Top-{from_k} -> Top-{to_k} @ tok #{at_token} ({reason}{})",
                if sticky { ", STICKY" } else { "" }
            );
        }
        EscalationEvent::Deescalated {
            from_k,
            to_k,
            at_token,
        } => {
            eprintln!(
                "  [Auto-TopK][{scope}] Cooled down Top-{from_k} -> Top-{to_k} @ tok #{at_token}"
            );
        }
    }
}

fn build_openai_model_obj(id: &str, engine: &Qwen4RealEngine, created_unix: u64) -> String {
    format!(
        "{{\"id\":\"{}\",\"object\":\"model\",\"created\":{},\"owned_by\":\"qwen4-neon\",\"context_length\":{},\"max_model_len\":{},\"meta\":{{\"device\":\"{}\",\"drafter\":\"{}\",\"kv_hot_cap\":{},\"kv_backend\":\"{}\"}}}}",
        json_escape(id),
        created_unix,
        engine.max_seq,
        engine.max_seq,
        json_escape(&engine.metal.device_name),
        if engine.use_dflash2() { "DFLASH2-B8" } else { "BLK.40 MTP" },
        engine.kv_ram_cap,
        engine.kv_slab.backend_label(),
    )
}

fn build_openai_models_list(engine: &Qwen4RealEngine, meta: &ServerMeta) -> String {
    let mut items = vec![build_openai_model_obj(
        &meta.primary_model_id,
        engine,
        meta.created_unix,
    )];
    if !meta
        .gguf_model_id
        .eq_ignore_ascii_case(&meta.primary_model_id)
    {
        items.push(build_openai_model_obj(
            &meta.gguf_model_id,
            engine,
            meta.created_unix,
        ));
    }
    format!("{{\"object\":\"list\",\"data\":[{}]}}", items.join(","))
}

fn extract_openai_content_text(val: Option<&JsonVal>) -> String {
    match val {
        Some(JsonVal::Str(s)) => s.clone(),
        Some(JsonVal::Arr(parts)) => {
            let mut out = String::new();
            for p in parts {
                if let Some(t) = p.get_str("text") {
                    if !out.is_empty() {
                        out.push('\n');
                    }
                    out.push_str(t);
                } else if let Some(s) = p.as_str() {
                    if !out.is_empty() {
                        out.push('\n');
                    }
                    out.push_str(s);
                }
            }
            out
        }
        _ => String::new(),
    }
}

fn extract_openai_stop_seqs(val: &JsonVal) -> Vec<String> {
    let mut stops = Vec::new();
    match val.get("stop") {
        Some(JsonVal::Str(s)) if !s.is_empty() => stops.push(s.clone()),
        Some(JsonVal::Arr(arr)) => {
            for item in arr.iter().take(8) {
                if let Some(s) = item.as_str() {
                    if !s.is_empty() {
                        stops.push(s.to_string());
                    }
                }
            }
        }
        _ => {}
    }
    stops
}

fn resolve_openai_reasoning_effort(val: &JsonVal) -> String {
    if let Some(r) = val.get_str("reasoning_effort") {
        return normalize_reasoning_effort(r);
    }
    if let Some(et) = val.get_bool("enable_thinking") {
        return if et {
            "low".to_string()
        } else {
            "off".to_string()
        };
    }
    if let Some(kwargs) = val.get("chat_template_kwargs") {
        if let Some(et) = kwargs.get_bool("enable_thinking") {
            return if et {
                "low".to_string()
            } else {
                "off".to_string()
            };
        }
        if let Some(r) = kwargs.get_str("reasoning_effort") {
            return normalize_reasoning_effort(r);
        }
    }
    if let Some(extra) = val.get("extra_body") {
        if let Some(r) = extra.get_str("reasoning_effort") {
            return normalize_reasoning_effort(r);
        }
        if let Some(et) = extra.get_bool("enable_thinking") {
            return if et {
                "low".to_string()
            } else {
                "off".to_string()
            };
        }
    }
    "low".to_string()
}

fn encode_openai_messages(
    tokenizer: &Qwen4Tokenizer,
    messages: &[JsonVal],
    reasoning_effort: &str,
    tools_cfg: &OpenAiToolsConfig,
) -> Result<(Vec<u32>, usize), String> {
    if messages.is_empty() {
        return Err("`messages` must be a non-empty array.".to_string());
    }

    let ordered = reorder_tool_messages(messages);
    let mut system_parts: Vec<String> = Vec::new();
    let mut convo: Vec<(String, String, String, Option<Vec<JsonVal>>)> =
        Vec::with_capacity(ordered.len());

    for msg in ordered {
        let role = msg
            .get_str("role")
            .unwrap_or("user")
            .trim()
            .to_ascii_lowercase();
        let content = extract_openai_content_text(msg.get("content"));
        let reasoning = msg
            .get_str("reasoning_content")
            .or_else(|| msg.get_str("reasoning"))
            .unwrap_or("")
            .to_string();
        let tool_calls = msg.get_arr("tool_calls").map(|arr| arr.to_vec());
        if role == "system" || role == "developer" {
            if !content.trim().is_empty() {
                system_parts.push(content);
            }
        } else {
            convo.push((role, content, reasoning, tool_calls));
        }
    }

    let system_text = if system_parts.is_empty() {
        format!("Reasoning effort is set to {reasoning_effort}.")
    } else {
        let joined = system_parts.join("\n\n");
        if joined
            .to_ascii_lowercase()
            .contains("reasoning effort is set to")
        {
            joined
        } else {
            format!("Reasoning effort is set to {reasoning_effort}.\n\n{joined}")
        }
    };

    let mut ids = Vec::with_capacity(256);
    ids.push(TOK_IM_START);
    ids.extend(tokenizer.encode_ordinary("system\n"));
    ids.extend(tokenizer.encode_ordinary(&system_text));
    append_qwen4_tools_and_format_tokens(tokenizer, tools_cfg, &mut ids);
    ids.push(TOK_IM_END);
    ids.extend(tokenizer.encode_ordinary("\n"));
    let system_prefix_len = ids.len();

    for (role, content, reasoning, tool_calls) in convo {
        match role.as_str() {
            "user" => {
                ids.push(TOK_IM_START);
                ids.extend(tokenizer.encode_ordinary("user\n"));
                ids.extend(tokenizer.encode_ordinary(&content));
                ids.push(TOK_IM_END);
                ids.extend(tokenizer.encode_ordinary("\n"));
            }
            "assistant" => {
                ids.push(TOK_IM_START);
                ids.extend(tokenizer.encode_ordinary("assistant\n"));
                if !content.contains("<think>") {
                    ids.push(TOK_THINK_OPEN);
                    if !reasoning.is_empty() {
                        ids.extend(tokenizer.encode_ordinary(reasoning.trim()));
                    }
                    ids.push(TOK_THINK_CLOSE);
                }
                if !content.is_empty() {
                    ids.extend(tokenizer.encode_ordinary(&content));
                }
                if let Some(ref tcs) = tool_calls {
                    append_assistant_tool_calls_tokens(tokenizer, tcs, &mut ids);
                }
                ids.push(TOK_IM_END);
                ids.extend(tokenizer.encode_ordinary("\n"));
            }
            "tool" => {
                // Official Qwen4 chat template format: `<|im_start|>tool\n{content}\n<|im_end|>\n`
                ids.push(TOK_IM_START);
                ids.extend(tokenizer.encode_ordinary("tool\n"));
                ids.extend(tokenizer.encode_ordinary(&content));
                ids.extend(tokenizer.encode_ordinary("\n"));
                ids.push(TOK_IM_END);
                ids.extend(tokenizer.encode_ordinary("\n"));
            }
            other => {
                ids.push(TOK_IM_START);
                ids.extend(tokenizer.encode_ordinary(&format!("{other}\n")));
                ids.extend(tokenizer.encode_ordinary(&content));
                ids.push(TOK_IM_END);
                ids.extend(tokenizer.encode_ordinary("\n"));
            }
        }
    }

    ids.push(TOK_IM_START);
    ids.extend(tokenizer.encode_ordinary("assistant\n"));
    ids.push(TOK_THINK_OPEN);
    if reasoning_effort == "off" {
        ids.push(TOK_THINK_CLOSE);
    }
    Ok((ids, system_prefix_len))
}

/// Safe streaming splitter for OpenAI `stop` sequences + `<think>...</think>` -> `reasoning_content` / `content`.
struct OpenAiDeltaSplitter {
    stop_seqs: Vec<String>,
    separate_reasoning: bool,
    in_think: bool,
    trim_post_think_ws: bool,
    stop_buf: String,
    think_buf: String,
    hit_stop: bool,
}

impl OpenAiDeltaSplitter {
    fn new(stop_seqs: Vec<String>, separate_reasoning: bool, starts_in_think: bool) -> Self {
        Self {
            stop_seqs,
            separate_reasoning,
            in_think: separate_reasoning && starts_in_think,
            trim_post_think_ws: false,
            stop_buf: String::new(),
            think_buf: String::new(),
            hit_stop: false,
        }
    }

    fn max_suffix_prefix_len(text: &str, patterns: &[String]) -> usize {
        let mut hold = 0usize;
        for pat in patterns {
            for (idx, _) in pat.char_indices().skip(1) {
                let prefix = &pat[..idx];
                if prefix.len() > hold && text.ends_with(prefix) {
                    hold = prefix.len();
                }
            }
        }
        hold
    }

    fn push(&mut self, piece: &str) -> (String, String) {
        if self.hit_stop || piece.is_empty() {
            return (String::new(), String::new());
        }
        self.stop_buf.push_str(piece);

        let ready = if self.stop_seqs.is_empty() {
            std::mem::take(&mut self.stop_buf)
        } else {
            let mut earliest: Option<usize> = None;
            for pat in &self.stop_seqs {
                if let Some(pos) = self.stop_buf.find(pat.as_str()) {
                    earliest = Some(match earliest {
                        Some(cur) => cur.min(pos),
                        None => pos,
                    });
                }
            }
            if let Some(pos) = earliest {
                self.hit_stop = true;
                let out = self.stop_buf[..pos].to_string();
                self.stop_buf.clear();
                out
            } else {
                let hold = Self::max_suffix_prefix_len(&self.stop_buf, &self.stop_seqs);
                let split_at = self.stop_buf.len().saturating_sub(hold);
                if split_at == 0 {
                    return (String::new(), String::new());
                }
                let out = self.stop_buf[..split_at].to_string();
                self.stop_buf.drain(..split_at);
                out
            }
        };

        self.route_reasoning(&ready, self.hit_stop)
    }

    fn finalize(&mut self) -> (String, String) {
        let rem = std::mem::take(&mut self.stop_buf);
        self.route_reasoning(&rem, true)
    }

    fn route_reasoning(&mut self, text: &str, flush_all: bool) -> (String, String) {
        if !self.separate_reasoning {
            return (String::new(), text.to_string());
        }
        if !self.in_think {
            let mut out = text.to_string();
            if self.trim_post_think_ws && !out.is_empty() {
                let trimmed = out.trim_start_matches(['\n', '\r']);
                if trimmed.len() != out.len() {
                    out = trimmed.to_string();
                }
                if !out.is_empty() {
                    self.trim_post_think_ws = false;
                }
            }
            return (String::new(), out);
        }

        self.think_buf.push_str(text);
        if let Some(close_idx) = self.think_buf.find("</think>") {
            let reason = self.think_buf[..close_idx].to_string();
            let after = self.think_buf[close_idx + 8..].to_string();
            self.think_buf.clear();
            self.in_think = false;
            self.trim_post_think_ws = true;
            let trimmed = after.trim_start_matches(['\n', '\r']).to_string();
            if !trimmed.is_empty() {
                self.trim_post_think_ws = false;
            }
            return (reason, trimmed);
        }

        if flush_all {
            let reason = std::mem::take(&mut self.think_buf);
            return (reason, String::new());
        }

        const TAG: &str = "</think>";
        let mut hold = 0usize;
        for len in (1..TAG.len()).rev() {
            if self.think_buf.ends_with(&TAG[..len]) {
                hold = len;
                break;
            }
        }
        let split_at = self.think_buf.len().saturating_sub(hold);
        if split_at == 0 {
            return (String::new(), String::new());
        }
        let reason = self.think_buf[..split_at].to_string();
        self.think_buf.drain(..split_at);
        (reason, String::new())
    }
}

struct OpenAiGenParams {
    model: String,
    max_tokens: usize,
    temperature: f32,
    rep_penalty: f32,
    speculative: bool,
    moe_top_k: usize,
    auto_downshift: bool,
    prefill_mode: PrefillMode,
    reasoning_effort: String,
    separate_reasoning: bool,
    stream: bool,
    include_usage: bool,
    stop_seqs: Vec<String>,
    seed: Option<u64>,
    is_chat: bool,
    tools_cfg: OpenAiToolsConfig,
}

fn parse_openai_common_params(
    val: &JsonVal,
    meta: &ServerMeta,
    is_chat: bool,
    tools_cfg: OpenAiToolsConfig,
) -> OpenAiGenParams {
    let model = val
        .get_str("model")
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .unwrap_or(&meta.primary_model_id)
        .to_string();
    let max_tokens = val
        .get_usize("max_completion_tokens")
        .or_else(|| val.get_usize("max_tokens"))
        .unwrap_or(0);
    let temperature = val
        .get_f64("temperature")
        .map(|t| (t as f32).clamp(0.0, 2.0))
        .unwrap_or(0.0);
    let mut rep_penalty = val
        .get_f64("repetition_penalty")
        .or_else(|| val.get_f64("rep_penalty"))
        .map(|r| (r as f32).clamp(1.0, 2.0))
        .unwrap_or(1.08);
    if val.get("repetition_penalty").is_none() && val.get("rep_penalty").is_none() {
        let freq = val.get_f64("frequency_penalty").unwrap_or(0.0);
        let pres = val.get_f64("presence_penalty").unwrap_or(0.0);
        let extra = (freq.max(pres).max(0.0) * 0.15) as f32;
        rep_penalty = (1.08 + extra).clamp(1.0, 1.5);
    }
    let speculative = val.get_bool("speculative").unwrap_or(true);
    let default_downshift =
        meta.default_top_k >= TOP_K_EXPERTS && TopKEscalationConfig::from_env().downshift_enabled;
    let explicit_auto_downshift = val.get_bool("auto_downshift").or_else(|| {
        val.get("extra_body")
            .and_then(|e| e.get_bool("auto_downshift"))
    });
    let explicit_num_k = val
        .get_usize("moe_top_k")
        .or_else(|| val.get("extra_body").and_then(|e| e.get_usize("moe_top_k")));
    let mut moe_top_k = explicit_num_k
        .map(|k| k.clamp(1, TOP_K_EXPERTS))
        .unwrap_or(meta.default_top_k);
    let mut auto_downshift = match explicit_auto_downshift {
        Some(b) => b,
        None => explicit_num_k.is_none() && default_downshift && !tools_cfg.wants_json_response(),
    };
    if let Some(s) = val
        .get_str("moe_top_k")
        .or_else(|| val.get("extra_body").and_then(|e| e.get_str("moe_top_k")))
    {
        if s.trim().to_ascii_lowercase().starts_with("auto") {
            moe_top_k = TOP_K_EXPERTS;
            auto_downshift = true;
        }
    }
    if auto_downshift {
        moe_top_k = TOP_K_EXPERTS;
    }
    let prefill_mode = val
        .get_str("prefill_mode")
        .and_then(PrefillMode::parse)
        .unwrap_or(PrefillMode::Normal);
    let reasoning_effort = if is_chat {
        resolve_openai_reasoning_effort(val)
    } else {
        "off".to_string()
    };
    let separate_reasoning = val.get_bool("separate_reasoning").unwrap_or(true);
    let stream = val.get_bool("stream").unwrap_or(false);
    let include_usage = val
        .get("stream_options")
        .and_then(|so| so.get_bool("include_usage"))
        .unwrap_or(false);
    let stop_seqs = extract_openai_stop_seqs(val);
    let seed = val.get_u64("seed");

    OpenAiGenParams {
        model,
        max_tokens,
        temperature,
        rep_penalty,
        speculative,
        moe_top_k,
        auto_downshift,
        prefill_mode,
        reasoning_effort,
        separate_reasoning,
        stream,
        include_usage,
        stop_seqs,
        seed,
        is_chat,
        tools_cfg,
    }
}

fn extract_openai_image_data_uris(messages: &[JsonVal]) -> Result<Vec<Vec<u8>>, String> {
    let mut out = Vec::new();
    for msg in messages {
        if let Some(JsonVal::Arr(parts)) = msg.get("content") {
            for p in parts {
                if p.get_str("type") == Some("image_url") {
                    let url_str = p
                        .get("image_url")
                        .and_then(|iu| iu.get_str("url").or_else(|| iu.as_str()));
                    if let Some(u) = url_str {
                        if u.trim().starts_with("data:") {
                            out.push(decode_base64_image_payload(u, MAX_DECODED_IMAGE_BYTES)?);
                            if out.len() >= 4 {
                                return Ok(out);
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn run_openai_generation(
    mut stream: TcpStream,
    engine: &mut Qwen4RealEngine,
    meta: &mut ServerMeta,
    full_prompt_ids: Vec<u32>,
    prefix_boundary_len: usize,
    mm_prompt: Option<MultimodalPrompt>,
    params: OpenAiGenParams,
    sse_headers_sent: bool,
    queue_wait_ms: f64,
    cb_promote: Option<(&InferenceQueue<InferenceJobPayload>, usize)>,
) -> io::Result<Option<CbActiveReq>> {
    let req_id = meta.alloc_id(if params.is_chat { "chatcmpl" } else { "cmpl" });
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(meta.created_unix);

    // Evaluate macOS Swap-Pressure Watchdog at quiescent GPU boundary before prefill!
    let wd_stats = engine.poll_swap_watchdog();

    // Prefix-cache reuse (Live incremental KV/GDN OR Disk-backed `.q4pfx` Hybrid Snapshot!)
    let mut prompt_ids = if let Some(ref mp) = mm_prompt {
        mp.token_ids.clone()
    } else {
        full_prompt_ids
    };
    let mut eff_prefix_boundary = prefix_boundary_len;
    let safe_max_prompt = engine.max_seq.saturating_sub(64);
    if mm_prompt.is_none() && prompt_ids.len() > safe_max_prompt {
        let keep_head = safe_max_prompt / 2;
        let keep_tail = safe_max_prompt - keep_head;
        let mut trimmed = Vec::with_capacity(safe_max_prompt);
        trimmed.extend_from_slice(&prompt_ids[..keep_head]);
        trimmed.extend_from_slice(&prompt_ids[prompt_ids.len() - keep_tail..]);
        prompt_ids = trimmed;
        eff_prefix_boundary = eff_prefix_boundary.min(keep_head);
    }

    let total_prompt_tokens = prompt_ids.len();
    let mut prefix_cache_source = "none";
    let mut prefix_cached_tokens = 0usize;
    let mut prefix_restore_ms = 0.0f64;
    let mut capture_prefix_split: Option<usize> = None;

    let delta_prompt_ids: Vec<u32> = if mm_prompt.is_none() {
        let live_match = if !engine.committed_tokens.is_empty()
            && prompt_ids.len() > engine.committed_tokens.len()
            && prompt_ids.starts_with(&engine.committed_tokens)
        {
            engine.committed_tokens.len()
        } else {
            0
        };
        let snap_match = engine.prefix_cache.best_strict_prefix_len(&prompt_ids);
        if live_match > 0 && live_match >= snap_match {
            prefix_cache_source = "live_kv";
            prefix_cached_tokens = live_match;
            prompt_ids[live_match..].to_vec()
        } else if snap_match > live_match {
            let restored = engine.try_restore_prefix_snapshot(&prompt_ids).unwrap_or(0);
            if restored > 0 {
                prefix_cache_source = "snapshot";
                prefix_cached_tokens = restored;
                prefix_restore_ms = engine.prefix_cache_stats().last_restore_ms;
                prompt_ids[restored..].to_vec()
            } else {
                engine.reset_state();
                prompt_ids
            }
        } else {
            engine.reset_state();
            if engine.prefix_cache.enabled()
                && engine.dflash2.is_none()
                && eff_prefix_boundary >= engine.prefix_cache.min_tokens()
                && eff_prefix_boundary < prompt_ids.len()
                && eff_prefix_boundary <= engine.kv_ram_cap
                && !engine
                    .prefix_cache
                    .contains_exact(&prompt_ids[..eff_prefix_boundary])
            {
                capture_prefix_split = Some(eff_prefix_boundary);
            }
            prompt_ids
        }
    } else {
        engine.reset_state();
        prompt_ids
    };

    let max_room = engine
        .max_seq
        .saturating_sub(engine.committed_tokens.len() + delta_prompt_ids.len() + 8)
        .max(1);
    let effective_max_tokens = if params.max_tokens == 0 {
        max_room
    } else {
        params.max_tokens.min(max_room)
    };

    let mut rng_state: u64 = params.seed.unwrap_or_else(|| {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x1234_5678_9ABC_DEF1)
    }) | 1;

    if params.stream && !sse_headers_sent {
        let sse_hdr = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache, no-store\r\n{CORS_HEADERS}Connection: close\r\nX-Accel-Buffering: no\r\n\r\n"
        );
        stream.write_all(sse_hdr.as_bytes())?;
        stream.flush()?;
    }

    engine.prefill_mode = params.prefill_mode;
    let t_prefill = Instant::now();
    let mut next_keepalive = 1024usize;
    let mut keepalive_cb = |_eng: &Qwen4RealEngine, done: usize, total: usize| {
        if params.stream && total >= 1024 && (done >= next_keepalive || done == total) {
            next_keepalive = done + 1024;
            if write_openai_sse_comment(&mut stream, &format!("prefill {done}/{total}")).is_err() {
                return false;
            }
        }
        true
    };
    let (last_slot, last_batch_len, aborted) = if let Some(ref mp) = mm_prompt {
        engine.prefill_multimodal_prompt_with_progress(
            mp,
            params.moe_top_k,
            true,
            &mut keepalive_cb,
        )
    } else if let Some(split_at) = capture_prefix_split {
        let (_, _, aborted_head) = engine.prefill_prompt_metal_with_progress(
            &delta_prompt_ids[..split_at],
            params.moe_top_k,
            false,
            &mut keepalive_cb,
        );
        if aborted_head {
            return Ok(None);
        }
        let _ = engine.save_prefix_snapshot();
        engine.prefill_prompt_metal_with_progress(
            &delta_prompt_ids[split_at..],
            params.moe_top_k,
            true,
            &mut keepalive_cb,
        )
    } else {
        engine.prefill_prompt_metal_with_progress(
            &delta_prompt_ids,
            params.moe_top_k,
            true,
            &mut keepalive_cb,
        )
    };
    if aborted {
        return Ok(None);
    }

    let next_tok = engine.sample_slot_with_controls(
        last_slot,
        last_batch_len,
        &[],
        params.temperature,
        1.0,
        &mut rng_state,
    );
    engine.warm_fused_mode = true;
    let prompt_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;
    let prompt_tps = (delta_prompt_ids.len().max(1) as f64) / (prompt_ms / 1000.0).max(1e-6);

    let model_esc = json_escape(&params.model);
    let id_esc = json_escape(&req_id);

    if params.stream && params.is_chat {
        let role_chunk = format!(
            "{{\"id\":\"{id_esc}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{model_esc}\",\"system_fingerprint\":\"qwen4-neon-metal\",\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",\"content\":\"\"}},\"logprobs\":null,\"finish_reason\":null}}]}}"
        );
        if write_openai_sse_data(&mut stream, &role_chunk).is_err() {
            return Ok(None);
        }
    }

    let mut utf8_stream = Utf8StreamDecoder::default();
    let mut splitter = OpenAiDeltaSplitter::new(
        params.stop_seqs.clone(),
        params.is_chat && params.separate_reasoning,
        params.is_chat && params.reasoning_effort != "off",
    );
    let parse_tools_live = params.is_chat && params.tools_cfg.tools_active();
    let mut tool_parser =
        OpenAiToolCallStreamParser::new(parse_tools_live, params.tools_cfg.clone(), req_id.clone());
    let mut generated: Vec<u32> = Vec::with_capacity(effective_max_tokens.min(4096) + 4);
    let mut full_reasoning = String::new();
    let mut full_content = String::new();

    let emit_delta = |stream: &mut TcpStream,
                      reason_delta: &str,
                      content_delta: &str,
                      new_calls: &[ParsedToolCall],
                      full_reasoning: &mut String,
                      full_content: &mut String|
     -> io::Result<()> {
        if !reason_delta.is_empty() {
            full_reasoning.push_str(reason_delta);
        }
        if !content_delta.is_empty() {
            full_content.push_str(content_delta);
        }
        if !params.stream {
            return Ok(());
        }
        if params.is_chat {
            if !reason_delta.is_empty() {
                let chunk = format!(
                    "{{\"id\":\"{id_esc}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{model_esc}\",\"system_fingerprint\":\"qwen4-neon-metal\",\"choices\":[{{\"index\":0,\"delta\":{{\"reasoning_content\":\"{}\"}},\"logprobs\":null,\"finish_reason\":null}}]}}",
                    json_escape(reason_delta)
                );
                write_openai_sse_data(stream, &chunk)?;
            }
            if !content_delta.is_empty() {
                let chunk = format!(
                    "{{\"id\":\"{id_esc}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{model_esc}\",\"system_fingerprint\":\"qwen4-neon-metal\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}},\"logprobs\":null,\"finish_reason\":null}}]}}",
                    json_escape(content_delta)
                );
                write_openai_sse_data(stream, &chunk)?;
            }
            for tc in new_calls {
                let head_chunk = format!(
                    "{{\"id\":\"{id_esc}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{model_esc}\",\"system_fingerprint\":\"qwen4-neon-metal\",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":{}}},\"logprobs\":null,\"finish_reason\":null}}]}}",
                    tc.to_openai_stream_head_delta()
                );
                write_openai_sse_data(stream, &head_chunk)?;
                let args_chunk = format!(
                    "{{\"id\":\"{id_esc}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{model_esc}\",\"system_fingerprint\":\"qwen4-neon-metal\",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":{}}},\"logprobs\":null,\"finish_reason\":null}}]}}",
                    tc.to_openai_stream_args_delta()
                );
                write_openai_sse_data(stream, &args_chunk)?;
            }
        } else if !content_delta.is_empty() {
            let chunk = format!(
                "{{\"id\":\"{id_esc}\",\"object\":\"text_completion\",\"created\":{created},\"model\":\"{model_esc}\",\"choices\":[{{\"text\":\"{}\",\"index\":0,\"logprobs\":null,\"finish_reason\":null}}]}}",
                json_escape(content_delta)
            );
            write_openai_sse_data(stream, &chunk)?;
        }
        Ok(())
    };

    let t_gen = Instant::now();
    let mut stopped_by_eos = false;
    let mut topk_guard = RepetitionTopKEscalator::new_with_downshift(
        params.moe_top_k,
        params.is_chat && params.reasoning_effort != "off",
        params.auto_downshift,
    );

    if Qwen4Tokenizer::is_stop_token(next_tok) {
        stopped_by_eos = true;
    } else if effective_max_tokens > 0 {
        let piece = utf8_stream.push_bytes(engine.tokenizer.token_bytes(next_tok));
        generated.push(next_tok);
        if let Some(ev) = topk_guard.observe(&generated, 1) {
            log_topk_escalation("OpenAI", ev);
        }
        let (rd, cd_raw) = splitter.push(&piece);
        let (cd, tcs) = tool_parser.push(&cd_raw);
        if emit_delta(
            &mut stream,
            &rd,
            &cd,
            &tcs,
            &mut full_reasoning,
            &mut full_content,
        )
        .is_err()
        {
            return Ok(None);
        }
    }

    let mut cur_unverified_tok = next_tok;

    while !stopped_by_eos
        && !splitter.hit_stop
        && generated.len() < effective_max_tokens
        && !Qwen4Tokenizer::is_stop_token(cur_unverified_tok)
    {
        // Zero-Copy Mid-Generation Promotion to Continuous Batching when a 2nd CB-eligible request arrives!
        if let Some((q, cb_max_slots)) = cb_promote {
            let rag_off = meta.rag_config.mode == RagMode::Off;
            let kv_cap_toks = engine.kv_slab.hot_ram_pages * KV_PAGE_TOKENS;
            if cb_max_slots >= 2
                && mm_prompt.is_none()
                && engine.active_mm.is_none()
                && engine.kv_slab.total_pages_evicted == 0
                && !engine.committed_tokens.is_empty()
                && engine.committed_tokens.len() + 32 <= kv_cap_toks.min(QSA_MAX_SEL_STRIDE)
                && q.has_pending_matching(|p| is_cb_eligible_payload_for(p, rag_off))
            {
                let promoted_max_toks = effective_max_tokens.min(
                    kv_cap_toks
                        .min(QSA_MAX_SEL_STRIDE)
                        .saturating_sub(engine.committed_tokens.len())
                        .saturating_add(generated.len()),
                );
                return Ok(Some(CbActiveReq::from_promoted_openai(
                    stream,
                    params.stream && params.is_chat,
                    req_id,
                    created,
                    params,
                    queue_wait_ms,
                    total_prompt_tokens,
                    delta_prompt_ids.len(),
                    promoted_max_toks.max(generated.len()),
                    rng_state,
                    t_prefill,
                    prompt_ms,
                    t_gen,
                    utf8_stream,
                    splitter,
                    tool_parser,
                    topk_guard,
                    generated,
                    full_reasoning,
                    full_content,
                    engine.ring_slot,
                    engine.committed_tokens.clone(),
                    cur_unverified_tok,
                    prefix_cache_source,
                    prefix_cached_tokens,
                    prefix_restore_ms,
                    wd_stats,
                )));
            }
        }
        let prev_gen_len = generated.len();
        let active_top_k = topk_guard.active_top_k();
        let eff_rep_penalty = topk_guard.effective_rep_penalty(params.rep_penalty);
        if !params.speculative || !engine.has_speculative_drafter() {
            let batch = [cur_unverified_tok];
            engine.forward_verify_batch_metal(&batch, active_top_k);
            let sampled = engine.sample_slot_with_controls(
                0,
                1,
                &generated,
                params.temperature,
                eff_rep_penalty,
                &mut rng_state,
            );
            engine.commit_accepted_tokens(&batch, 1);
            cur_unverified_tok = sampled;
            if Qwen4Tokenizer::is_stop_token(cur_unverified_tok) {
                stopped_by_eos = true;
                break;
            }
            let piece = utf8_stream.push_bytes(engine.tokenizer.token_bytes(cur_unverified_tok));
            generated.push(cur_unverified_tok);
            let added_toks = generated.len().saturating_sub(prev_gen_len);
            let step_unc = StepUncertainty {
                shortlist_hit: engine.last_head_used_shortlist,
                drafted: 0,
                accepted: 0,
            };
            if let Some(ev) = topk_guard.observe_step(&generated, added_toks, step_unc) {
                log_topk_escalation("OpenAI", ev);
            }
            let (rd, cd_raw) = splitter.push(&piece);
            let (cd, tcs) = tool_parser.push(&cd_raw);
            if emit_delta(
                &mut stream,
                &rd,
                &cd,
                &tcs,
                &mut full_reasoning,
                &mut full_content,
            )
            .is_err()
            {
                return Ok(None);
            }
        } else {
            let (verify_batch, parents, sched, spine_depth) =
                engine.draft_adaptive_mtp_tree_gpu(cur_unverified_tok);
            let nb_len = verify_batch.len();
            engine.forward_verify_tree_metal(&verify_batch, active_top_k, sched);

            let mut accepted_nodes = Vec::with_capacity(nb_len);
            accepted_nodes.push(0usize);
            let mut cur_node = 0usize;
            let bonus_or_corr_tok: u32;
            let mut emit_stop = false;
            let mut step_piece = String::new();

            loop {
                let pick = engine.sample_slot_with_controls(
                    cur_node,
                    nb_len,
                    &generated,
                    params.temperature,
                    eff_rep_penalty,
                    &mut rng_state,
                );
                let mut matched_child: Option<usize> = None;
                for child in (cur_node + 1)..nb_len {
                    if parents[child] == Some(cur_node) && verify_batch[child] == pick {
                        matched_child = Some(child);
                        break;
                    }
                }
                if let Some(win_child) = matched_child {
                    accepted_nodes.push(win_child);
                    if Qwen4Tokenizer::is_stop_token(pick)
                        || generated.len() >= effective_max_tokens
                    {
                        if Qwen4Tokenizer::is_stop_token(pick) {
                            stopped_by_eos = true;
                        }
                        bonus_or_corr_tok = pick;
                        emit_stop = true;
                        break;
                    }
                    step_piece
                        .push_str(&utf8_stream.push_bytes(engine.tokenizer.token_bytes(pick)));
                    generated.push(pick);
                    cur_node = win_child;
                } else {
                    bonus_or_corr_tok = pick;
                    break;
                }
            }

            if accepted_nodes.iter().enumerate().all(|(d, &n)| n == d) {
                engine.commit_accepted_tokens(&verify_batch, accepted_nodes.len());
            } else {
                engine.commit_tree_path(&verify_batch, &accepted_nodes);
            }

            if !emit_stop
                && !generated
                    .last()
                    .copied()
                    .map(Qwen4Tokenizer::is_stop_token)
                    .unwrap_or(false)
                && generated.len() < effective_max_tokens
                && !Qwen4Tokenizer::is_stop_token(bonus_or_corr_tok)
            {
                cur_unverified_tok = bonus_or_corr_tok;
                step_piece.push_str(
                    &utf8_stream.push_bytes(engine.tokenizer.token_bytes(cur_unverified_tok)),
                );
                generated.push(cur_unverified_tok);
            } else {
                if Qwen4Tokenizer::is_stop_token(bonus_or_corr_tok) {
                    stopped_by_eos = true;
                }
                cur_unverified_tok = bonus_or_corr_tok;
                emit_stop = true;
            }

            let added_toks = generated.len().saturating_sub(prev_gen_len);
            let step_unc = StepUncertainty {
                shortlist_hit: engine.last_head_used_shortlist,
                drafted: spine_depth,
                accepted: accepted_nodes.len().saturating_sub(1),
            };
            if let Some(ev) = topk_guard.observe_step(&generated, added_toks, step_unc) {
                log_topk_escalation("OpenAI", ev);
            }

            if !step_piece.is_empty() {
                let (rd, cd_raw) = splitter.push(&step_piece);
                let (cd, tcs) = tool_parser.push(&cd_raw);
                if emit_delta(
                    &mut stream,
                    &rd,
                    &cd,
                    &tcs,
                    &mut full_reasoning,
                    &mut full_content,
                )
                .is_err()
                {
                    return Ok(None);
                }
            }
            if emit_stop || splitter.hit_stop {
                break;
            }
        }
    }

    let (tail_r, tail_c_raw) = splitter.finalize();
    let (tail_c1, mut tail_tcs) = tool_parser.push(&tail_c_raw);
    let (tail_c2, tail_tcs2) = tool_parser.finalize();
    tail_tcs.extend(tail_tcs2);
    let mut tail_c = tail_c1;
    tail_c.push_str(&tail_c2);
    if emit_delta(
        &mut stream,
        &tail_r,
        &tail_c,
        &tail_tcs,
        &mut full_reasoning,
        &mut full_content,
    )
    .is_err()
    {
        return Ok(None);
    }

    let has_tool_calls = !tool_parser.parsed_calls.is_empty();
    let finish_reason = if has_tool_calls {
        "tool_calls"
    } else if stopped_by_eos || splitter.hit_stop {
        "stop"
    } else if generated.len() >= effective_max_tokens {
        "length"
    } else {
        "stop"
    };

    let gen_ms = t_gen.elapsed().as_secs_f64() * 1000.0;
    let completion_tokens = generated.len();
    let total_tokens = total_prompt_tokens + completion_tokens;
    let gen_tps = (completion_tokens as f64) / (gen_ms / 1000.0).max(1e-6);

    if topk_guard.escalation_count() > 0
        || topk_guard.uncertainty_boosts() > 0
        || topk_guard.downshift_count() > 0
    {
        eprintln!(
            "  [Auto-TopK][OpenAI] Summary: Base Top-{} -> Floor Top-{} | Major: {}x ({} tok) | U-Boost: {}x ({} tok) | Downshift 8->7->6: {}x ({} tok)",
            topk_guard.base_top_k(),
            topk_guard.floor_top_k(),
            topk_guard.escalation_count(),
            topk_guard.escalated_tokens(),
            topk_guard.uncertainty_boosts(),
            topk_guard.uncertainty_boost_tokens(),
            topk_guard.downshift_count(),
            topk_guard.downshifted_tokens(),
        );
    }

    let ds_cnt = topk_guard.downshift_count();
    let ds_toks = topk_guard.downshifted_tokens();
    let ds_mode = topk_guard.downshift_enabled();
    let wd_lvl = wd_stats.level.as_str();
    let wd_throt = wd_stats.prefetch_throttled;
    let usage_json = format!(
        "{{\"prompt_tokens\":{total_prompt_tokens},\"completion_tokens\":{completion_tokens},\"total_tokens\":{total_tokens},\"prompt_tokens_details\":{{\"cached_tokens\":{prefix_cached_tokens}}}}}"
    );
    let timings_json = format!(
        "{{\"queue_wait_ms\":{queue_wait_ms:.2},\"prompt_n\":{total_prompt_tokens},\"prompt_delta_n\":{},\"prompt_ms\":{prompt_ms:.2},\"prompt_per_second\":{prompt_tps:.2},\"predicted_n\":{completion_tokens},\"predicted_ms\":{gen_ms:.2},\"predicted_per_second\":{gen_tps:.2},\"auto_downshift\":{ds_mode},\"downshifts\":{ds_cnt},\"downshifted_tokens\":{ds_toks},\"prefix_cache_source\":\"{prefix_cache_source}\",\"prefix_cached_tokens\":{prefix_cached_tokens},\"prefix_restore_ms\":{prefix_restore_ms:.2},\"swap_level\":\"{wd_lvl}\",\"swap_prefetch_throttled\":{wd_throt}}}",
        delta_prompt_ids.len(),
    );

    if params.stream {
        let end_chunk = if params.is_chat {
            format!(
                "{{\"id\":\"{id_esc}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{model_esc}\",\"system_fingerprint\":\"qwen4-neon-metal\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"logprobs\":null,\"finish_reason\":\"{finish_reason}\"}}]}}"
            )
        } else {
            format!(
                "{{\"id\":\"{id_esc}\",\"object\":\"text_completion\",\"created\":{created},\"model\":\"{model_esc}\",\"choices\":[{{\"text\":\"\",\"index\":0,\"logprobs\":null,\"finish_reason\":\"{finish_reason}\"}}]}}"
            )
        };
        let _ = write_openai_sse_data(&mut stream, &end_chunk);
        if params.include_usage {
            let usage_chunk = format!(
                "{{\"id\":\"{id_esc}\",\"object\":\"{}\",\"created\":{created},\"model\":\"{model_esc}\",\"system_fingerprint\":\"qwen4-neon-metal\",\"choices\":[],\"usage\":{usage_json},\"timings\":{timings_json}}}",
                if params.is_chat { "chat.completion.chunk" } else { "text_completion" }
            );
            let _ = write_openai_sse_data(&mut stream, &usage_chunk);
        }
        let _ = write_openai_sse_data(&mut stream, "[DONE]");
        return Ok(None);
    }

    let body = if params.is_chat {
        if !has_tool_calls && params.tools_cfg.wants_json_response() {
            full_content = strip_markdown_json_fence(&full_content);
        }
        let reason_field = if !full_reasoning.is_empty() {
            format!(
                ",\"reasoning_content\":\"{}\"",
                json_escape(&full_reasoning)
            )
        } else {
            String::new()
        };
        let content_json = if has_tool_calls && full_content.trim().is_empty() {
            "null".to_string()
        } else {
            format!("\"{}\"", json_escape(&full_content))
        };
        let tool_calls_field = if has_tool_calls {
            let items: Vec<String> = tool_parser
                .parsed_calls
                .iter()
                .map(ParsedToolCall::to_openai_message_json)
                .collect();
            format!(",\"tool_calls\":[{}]", items.join(","))
        } else {
            String::new()
        };
        format!(
            "{{\"id\":\"{id_esc}\",\"object\":\"chat.completion\",\"created\":{created},\"model\":\"{model_esc}\",\"system_fingerprint\":\"qwen4-neon-metal\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{content_json}{reason_field}{tool_calls_field}}},\"logprobs\":null,\"finish_reason\":\"{finish_reason}\"}}],\"usage\":{usage_json},\"timings\":{timings_json}}}"
        )
    } else {
        format!(
            "{{\"id\":\"{id_esc}\",\"object\":\"text_completion\",\"created\":{created},\"model\":\"{model_esc}\",\"choices\":[{{\"text\":\"{}\",\"index\":0,\"logprobs\":null,\"finish_reason\":\"{finish_reason}\"}}],\"usage\":{usage_json},\"timings\":{timings_json}}}",
            json_escape(&full_content),
        )
    };
    send_json_response(&mut stream, "200 OK", &body);
    Ok(None)
}

fn handle_openai_chat_completions(
    mut stream: TcpStream,
    engine: &mut Qwen4RealEngine,
    meta: &mut ServerMeta,
    body_str: &str,
    sse_headers_sent: bool,
    queue_wait_ms: f64,
    cb_promote: Option<(&InferenceQueue<InferenceJobPayload>, usize)>,
) -> Option<CbActiveReq> {
    let val = match parse_json(body_str) {
        Ok(v) => v,
        Err(e) => {
            if !sse_headers_sent {
                send_openai_error(
                    &mut stream,
                    "400 Bad Request",
                    "invalid_request_error",
                    &format!("Invalid JSON body: {e}"),
                );
            }
            return None;
        }
    };
    let Some(messages) = val.get_arr("messages") else {
        if !sse_headers_sent {
            send_openai_error(
                &mut stream,
                "400 Bad Request",
                "invalid_request_error",
                "Missing required field `messages` (array).",
            );
        }
        return None;
    };
    let tools_cfg = match parse_openai_tools_config(&val) {
        Ok(cfg) => cfg,
        Err(e) => {
            if !sse_headers_sent {
                send_openai_error(&mut stream, "400 Bad Request", "invalid_request_error", &e);
            }
            return None;
        }
    };
    let params = parse_openai_common_params(&val, meta, true, tools_cfg);
    let image_payloads = match extract_openai_image_data_uris(messages) {
        Ok(imgs) => imgs,
        Err(e) => {
            if !sse_headers_sent {
                send_openai_error(
                    &mut stream,
                    "400 Bad Request",
                    "invalid_request_error",
                    &format!("Invalid image_url: {e}"),
                );
            }
            return None;
        }
    };
    if !image_payloads.is_empty() {
        let vmode = val
            .get_str("vision_mode")
            .or_else(|| val.get("extra_body").and_then(|e| e.get_str("vision_mode")))
            .and_then(VisionMode::parse)
            .unwrap_or(VisionMode::Hybrid);
        let vcfg = VisionConfig {
            mmproj_path: meta.mmproj_path.clone(),
            mode: vmode,
            max_pixels: vmode.default_max_pixels().max(DEFAULT_MIN_PIXELS),
            keep_pinned: false,
            full_load: false,
            ..VisionConfig::default()
        };
        let slices: Vec<&[u8]> = image_payloads.iter().map(|v| v.as_slice()).collect();
        let vb = match VisionEngine::new(&engine.metal, vcfg)
            .and_then(|ve| ve.process_image_bytes(&engine.metal, &slices))
        {
            Ok(v) => v,
            Err(e) => {
                if sse_headers_sent {
                    let _ = write_openai_sse_data(
                        &mut stream,
                        &format!("{{\"error\":{{\"message\":\"Vision error: {}\",\"type\":\"server_error\"}}}}", json_escape(&e.to_string())),
                    );
                    let _ = write_openai_sse_data(&mut stream, "[DONE]");
                } else {
                    send_openai_error(
                        &mut stream,
                        "500 Internal Server Error",
                        "server_error",
                        &format!("Vision error: {e}"),
                    );
                }
                return None;
            }
        };
        let user_text = messages
            .iter()
            .rev()
            .find(|m| {
                m.get_str("role")
                    .unwrap_or("user")
                    .eq_ignore_ascii_case("user")
            })
            .map(|m| extract_openai_content_text(m.get("content")))
            .unwrap_or_default();
        let mp = build_multimodal_chat_prompt_with_ocr(
            &engine.tokenizer,
            if user_text.trim().is_empty() {
                "Describe this image in detail."
            } else {
                &user_text
            },
            &vb.encoded_images,
            &vb.ocr_results,
            &params.reasoning_effort,
        );
        let _ = run_openai_generation(
            stream,
            engine,
            meta,
            Vec::new(),
            0,
            Some(mp),
            params,
            sse_headers_sent,
            queue_wait_ms,
            None,
        );
        return None;
    }

    let (prompt_ids, system_prefix_len) = match encode_openai_messages(
        &engine.tokenizer,
        messages,
        &params.reasoning_effort,
        &params.tools_cfg,
    ) {
        Ok(pair) => pair,
        Err(e) => {
            if !sse_headers_sent {
                send_openai_error(&mut stream, "400 Bad Request", "invalid_request_error", &e);
            }
            return None;
        }
    };
    run_openai_generation(
        stream,
        engine,
        meta,
        prompt_ids,
        system_prefix_len,
        None,
        params,
        sse_headers_sent,
        queue_wait_ms,
        cb_promote,
    )
    .ok()
    .flatten()
}

fn handle_openai_completions(
    mut stream: TcpStream,
    engine: &mut Qwen4RealEngine,
    meta: &mut ServerMeta,
    body_str: &str,
    sse_headers_sent: bool,
    queue_wait_ms: f64,
    cb_promote: Option<(&InferenceQueue<InferenceJobPayload>, usize)>,
) -> Option<CbActiveReq> {
    let val = match parse_json(body_str) {
        Ok(v) => v,
        Err(e) => {
            if !sse_headers_sent {
                send_openai_error(
                    &mut stream,
                    "400 Bad Request",
                    "invalid_request_error",
                    &format!("Invalid JSON body: {e}"),
                );
            }
            return None;
        }
    };
    let prompt = match val.get("prompt") {
        Some(JsonVal::Str(s)) => s.clone(),
        Some(JsonVal::Arr(arr)) => arr
            .iter()
            .filter_map(|v| v.as_str())
            .collect::<Vec<_>>()
            .join("\n"),
        _ => {
            if !sse_headers_sent {
                send_openai_error(
                    &mut stream,
                    "400 Bad Request",
                    "invalid_request_error",
                    "Missing required field `prompt`.",
                );
            }
            return None;
        }
    };
    let params = parse_openai_common_params(&val, meta, false, OpenAiToolsConfig::default());
    let prompt_ids = engine.tokenizer.encode_ordinary(&prompt);
    if prompt_ids.is_empty() {
        if !sse_headers_sent {
            send_openai_error(
                &mut stream,
                "400 Bad Request",
                "invalid_request_error",
                "`prompt` must not be empty.",
            );
        }
        return None;
    }
    run_openai_generation(
        stream,
        engine,
        meta,
        prompt_ids,
        0,
        None,
        params,
        sse_headers_sent,
        queue_wait_ms,
        cb_promote,
    )
    .ok()
    .flatten()
}

struct CbOpenAiProto {
    role_chunk_sent: bool,
    req_id: String,
    created: u64,
    params: OpenAiGenParams,
    splitter: OpenAiDeltaSplitter,
    tool_parser: OpenAiToolCallStreamParser,
    full_reasoning: String,
    full_content: String,
}

struct CbUiWebProto {
    reasoning_effort: String,
    prefill_mode: PrefillMode,
    temperature: f32,
    rep_penalty: f32,
    ask_phys_bytes: u64,
    peak_phys_bytes: u64,
    t_query_start: Instant,
    ttft_ms: f64,
    prefill_tps: f64,
    warm_start_time: Option<Instant>,
    warm_start_toks: usize,
    peak_window_tps: f64,
    win_timer: Instant,
    win_tok_mark: usize,
    instant_tps: f64,
    verify_steps: usize,
    drafted_total: usize,
    accepted_drafts: usize,
    hits_before: u64,
    misses_before: u64,
    preloads_before: u64,
    bypasses_before: u64,
    markov_before: u64,
    nvme_before: u64,
    prof_trunk_before: f64,
    prof_lm_before: f64,
    prof_nvme_before: f64,
    prof_ple_before: f64,
    prof_mtp_before: f64,
    prof_commit_before: f64,
    stat_fused_before: usize,
    stat_replays_before: usize,
    stat_tree_alt_before: usize,
    stat_fast49k_before: usize,
    last_mem: MacOsMemorySnapshot,
}

enum CbClientProto {
    OpenAi(Box<CbOpenAiProto>),
    UiWeb(Box<CbUiWebProto>),
}

enum CbSeed {
    OpenAi {
        stream: TcpStream,
        sse_sent: bool,
        queue_wait_ms: f64,
        prompt_ids: Vec<u32>,
        params: OpenAiGenParams,
    },
    UiWeb {
        stream: TcpStream,
        sse_sent: bool,
        queue_wait_ms: f64,
        req: StreamQueryReq,
        prompt_ids: Vec<u32>,
    },
}

/// Active per-sequence request state inside Continuous Batching (`B = 1..=32`, both OpenAI `/v1/*` and Web UI `/api/stream`).
struct CbActiveReq {
    stream: TcpStream,
    proto: CbClientProto,
    queue_wait_ms: f64,
    total_prompt_tokens: usize,
    prompt_delta_tokens: usize,
    effective_max_tokens: usize,
    rng_state: u64,
    t_prefill_start: Instant,
    prompt_ms: f64,
    t_gen_start: Option<Instant>,
    utf8_stream: Utf8StreamDecoder,
    topk_guard: RepetitionTopKEscalator,
    generated: Vec<u32>,
    stopped_by_eos: bool,
    client_disconnected: bool,
    ring_slot: usize,
    owned_pages: Vec<u16>,
    seq_tokens: Vec<u32>,
    pending_prompt: Vec<u32>,
    pending_prompt_offset: usize,
    next_decode_tok: Option<u32>,
    batch_peak_slots: usize,
    prefix_cache_source: &'static str,
    prefix_cached_tokens: usize,
    prefix_restore_ms: f64,
    wd_stats: SwapWatchdogStats,
}

impl CbActiveReq {
    #[allow(clippy::too_many_arguments)]
    fn from_promoted_openai(
        stream: TcpStream,
        role_chunk_sent: bool,
        req_id: String,
        created: u64,
        params: OpenAiGenParams,
        queue_wait_ms: f64,
        total_prompt_tokens: usize,
        prompt_delta_tokens: usize,
        effective_max_tokens: usize,
        rng_state: u64,
        t_prefill_start: Instant,
        prompt_ms: f64,
        t_gen_start: Instant,
        utf8_stream: Utf8StreamDecoder,
        splitter: OpenAiDeltaSplitter,
        tool_parser: OpenAiToolCallStreamParser,
        topk_guard: RepetitionTopKEscalator,
        generated: Vec<u32>,
        full_reasoning: String,
        full_content: String,
        ring_slot: usize,
        seq_tokens: Vec<u32>,
        cur_unverified_tok: u32,
        prefix_cache_source: &'static str,
        prefix_cached_tokens: usize,
        prefix_restore_ms: f64,
        wd_stats: SwapWatchdogStats,
    ) -> Self {
        Self {
            stream,
            proto: CbClientProto::OpenAi(Box::new(CbOpenAiProto {
                role_chunk_sent,
                req_id,
                created,
                params,
                splitter,
                tool_parser,
                full_reasoning,
                full_content,
            })),
            queue_wait_ms,
            total_prompt_tokens,
            prompt_delta_tokens,
            effective_max_tokens,
            rng_state,
            t_prefill_start,
            prompt_ms,
            t_gen_start: Some(t_gen_start),
            utf8_stream,
            topk_guard,
            generated,
            stopped_by_eos: false,
            client_disconnected: false,
            ring_slot,
            owned_pages: Vec::new(),
            seq_tokens,
            pending_prompt: Vec::new(),
            pending_prompt_offset: 0,
            next_decode_tok: Some(cur_unverified_tok),
            batch_peak_slots: 1,
            prefix_cache_source,
            prefix_cached_tokens,
            prefix_restore_ms,
            wd_stats,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn from_promoted_ui(
        stream: TcpStream,
        req: StreamQueryReq,
        queue_wait_ms: f64,
        total_prompt_tokens: usize,
        effective_max_tokens: usize,
        rng_state: u64,
        t_prefill_start: Instant,
        ttft_ms: f64,
        prefill_tps: f64,
        t_query_start: Instant,
        t_gen_start: Instant,
        ask_phys_bytes: u64,
        peak_phys_bytes: u64,
        warm_start_time: Option<Instant>,
        warm_start_toks: usize,
        peak_window_tps: f64,
        win_timer: Instant,
        win_tok_mark: usize,
        instant_tps: f64,
        verify_steps: usize,
        drafted_total: usize,
        accepted_drafts: usize,
        hits_before: u64,
        misses_before: u64,
        preloads_before: u64,
        bypasses_before: u64,
        markov_before: u64,
        nvme_before: u64,
        last_mem: MacOsMemorySnapshot,
        utf8_stream: Utf8StreamDecoder,
        topk_guard: RepetitionTopKEscalator,
        generated: Vec<u32>,
        ring_slot: usize,
        seq_tokens: Vec<u32>,
        cur_unverified_tok: u32,
        wd_stats: SwapWatchdogStats,
    ) -> Self {
        Self {
            stream,
            proto: CbClientProto::UiWeb(Box::new(CbUiWebProto {
                reasoning_effort: req.reasoning_effort,
                prefill_mode: req.prefill_mode,
                temperature: req.temperature,
                rep_penalty: req.rep_penalty,
                ask_phys_bytes,
                peak_phys_bytes,
                t_query_start,
                ttft_ms,
                prefill_tps,
                warm_start_time,
                warm_start_toks,
                peak_window_tps,
                win_timer,
                win_tok_mark,
                instant_tps,
                verify_steps,
                drafted_total,
                accepted_drafts,
                hits_before,
                misses_before,
                preloads_before,
                bypasses_before,
                markov_before,
                nvme_before,
                prof_trunk_before: 0.0,
                prof_lm_before: 0.0,
                prof_nvme_before: 0.0,
                prof_ple_before: 0.0,
                prof_mtp_before: 0.0,
                prof_commit_before: 0.0,
                stat_fused_before: 0,
                stat_replays_before: 0,
                stat_tree_alt_before: 0,
                stat_fast49k_before: 0,
                last_mem,
            })),
            queue_wait_ms,
            total_prompt_tokens,
            prompt_delta_tokens: total_prompt_tokens,
            effective_max_tokens,
            rng_state,
            t_prefill_start,
            prompt_ms: ttft_ms,
            t_gen_start: Some(t_gen_start),
            utf8_stream,
            topk_guard,
            generated,
            stopped_by_eos: false,
            client_disconnected: false,
            ring_slot,
            owned_pages: Vec::new(),
            seq_tokens,
            pending_prompt: Vec::new(),
            pending_prompt_offset: 0,
            next_decode_tok: Some(cur_unverified_tok),
            batch_peak_slots: 1,
            prefix_cache_source: "none",
            prefix_cached_tokens: 0,
            prefix_restore_ms: 0.0,
            wd_stats,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn new_admitted_openai(
        mut stream: TcpStream,
        sse_headers_sent: bool,
        meta: &mut ServerMeta,
        prompt_ids: Vec<u32>,
        params: OpenAiGenParams,
        queue_wait_ms: f64,
        ring_slot: usize,
        owned_pages: Vec<u16>,
        max_cb_tokens: usize,
        wd_stats: SwapWatchdogStats,
    ) -> io::Result<Self> {
        if params.stream && !sse_headers_sent {
            let sse_hdr = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache, no-store\r\n{CORS_HEADERS}Connection: close\r\nX-Accel-Buffering: no\r\n\r\n"
            );
            stream.write_all(sse_hdr.as_bytes())?;
            stream.flush()?;
        }
        let req_id = meta.alloc_id(if params.is_chat { "chatcmpl" } else { "cmpl" });
        let created = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(meta.created_unix);
        let total_prompt_tokens = prompt_ids.len();
        let max_room = max_cb_tokens.saturating_sub(total_prompt_tokens).max(1);
        let effective_max_tokens = if params.max_tokens == 0 {
            max_room
        } else {
            params.max_tokens.min(max_room)
        };
        let rng_state: u64 = params.seed.unwrap_or_else(|| {
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(0x1234_5678_9ABC_DEF1)
                ^ ((ring_slot as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        }) | 1;
        let splitter = OpenAiDeltaSplitter::new(
            params.stop_seqs.clone(),
            params.is_chat && params.separate_reasoning,
            params.is_chat && params.reasoning_effort != "off",
        );
        let parse_tools_live = params.is_chat && params.tools_cfg.tools_active();
        let tool_parser = OpenAiToolCallStreamParser::new(
            parse_tools_live,
            params.tools_cfg.clone(),
            req_id.clone(),
        );
        let topk_guard = RepetitionTopKEscalator::new_with_downshift(
            params.moe_top_k,
            params.is_chat && params.reasoning_effort != "off",
            params.auto_downshift,
        );
        Ok(Self {
            stream,
            proto: CbClientProto::OpenAi(Box::new(CbOpenAiProto {
                role_chunk_sent: false,
                req_id,
                created,
                params,
                splitter,
                tool_parser,
                full_reasoning: String::new(),
                full_content: String::new(),
            })),
            queue_wait_ms,
            total_prompt_tokens,
            prompt_delta_tokens: total_prompt_tokens,
            effective_max_tokens,
            rng_state,
            t_prefill_start: Instant::now(),
            prompt_ms: 0.0,
            t_gen_start: None,
            utf8_stream: Utf8StreamDecoder::default(),
            topk_guard,
            generated: Vec::with_capacity(effective_max_tokens.min(1024) + 4),
            stopped_by_eos: false,
            client_disconnected: false,
            ring_slot,
            owned_pages,
            seq_tokens: Vec::with_capacity(total_prompt_tokens + 64),
            pending_prompt: prompt_ids,
            pending_prompt_offset: 0,
            next_decode_tok: None,
            batch_peak_slots: 1,
            prefix_cache_source: "none",
            prefix_cached_tokens: 0,
            prefix_restore_ms: 0.0,
            wd_stats,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn new_admitted_ui(
        mut stream: TcpStream,
        sse_headers_sent: bool,
        engine: &Qwen4RealEngine,
        req: StreamQueryReq,
        prompt_ids: Vec<u32>,
        queue_wait_ms: f64,
        ring_slot: usize,
        owned_pages: Vec<u16>,
        max_cb_tokens: usize,
        wd_stats: SwapWatchdogStats,
    ) -> io::Result<Self> {
        if !sse_headers_sent {
            let sse_hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache, no-store\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\nX-Accel-Buffering: no\r\n\r\n";
            stream.write_all(sse_hdr.as_bytes())?;
            stream.flush()?;
        }
        let mem_at_ask = engine.metal.memory_snapshot();
        let ask_phys_bytes = mem_at_ask.phys_footprint_bytes;
        let core_gib = engine.core_arena.len() as f64 / GIB;
        let exp_gib = (engine.expert_cache.total_arena_bytes()
            + engine.expert_cache.offset_table_arena.len()) as f64
            / GIB;
        let ctx_gib = engine.context_arena.len() as f64 / GIB;

        let total_prompt_tokens = prompt_ids.len();
        let max_room = max_cb_tokens.saturating_sub(total_prompt_tokens).max(1);
        let effective_max_tokens = if req.max_tokens == 0 {
            max_room
        } else {
            req.max_tokens.min(max_room)
        };
        let rng_state: u64 = (SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x1234_5678_9ABC_DEF1)
            ^ ((ring_slot as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)))
            | 1;

        write_sse_event(
            &mut stream,
            "query_start",
            &format!(
                "{{\"prompt_tokens\":{},\"ctx_before\":0,\"kv_hot_cap\":{},\"max_seq\":{},\"ask_phys_gib\":{:.4},\"ask_rss_gib\":{:.4},\"ask_metal_gib\":{:.4},\"ask_sys_avail_gib\":{:.4},\"sys_total_gib\":{:.2},\"core_gib\":{:.3},\"exp_gib\":{:.3},\"ctx_gib\":{:.3},\"speculative\":false,\"top_k\":{},\"reasoning_effort\":\"{}\",\"prefill_mode\":\"{}\",\"niah_tokens\":0,\"niah_depth_pct\":50,\"niah_needle_pos\":0,\"niah_key\":\"\"}}",
                total_prompt_tokens,
                engine.kv_ram_cap,
                engine.max_seq,
                ask_phys_bytes as f64 / GIB,
                mem_at_ask.resident_rss_bytes as f64 / GIB,
                mem_at_ask.metal_allocated_bytes as f64 / GIB,
                mem_at_ask.sys_avail_bytes as f64 / GIB,
                mem_at_ask.sys_total_bytes as f64 / GIB,
                core_gib,
                exp_gib,
                ctx_gib,
                req.top_k,
                json_escape(&req.reasoning_effort),
                req.prefill_mode.as_str(),
            ),
        )?;

        let topk_guard = RepetitionTopKEscalator::new_with_downshift(
            req.top_k,
            req.reasoning_effort != "off",
            req.auto_downshift,
        );
        let now = Instant::now();
        Ok(Self {
            stream,
            proto: CbClientProto::UiWeb(Box::new(CbUiWebProto {
                reasoning_effort: req.reasoning_effort,
                prefill_mode: req.prefill_mode,
                temperature: req.temperature,
                rep_penalty: req.rep_penalty,
                ask_phys_bytes,
                peak_phys_bytes: ask_phys_bytes,
                t_query_start: now,
                ttft_ms: 0.0,
                prefill_tps: 0.0,
                warm_start_time: None,
                warm_start_toks: 0,
                peak_window_tps: 0.0,
                win_timer: now,
                win_tok_mark: 0,
                instant_tps: 0.0,
                verify_steps: 0,
                drafted_total: 0,
                accepted_drafts: 0,
                hits_before: engine.expert_cache.cache_hits,
                misses_before: engine.expert_cache.cache_misses,
                preloads_before: engine.expert_cache.async_preloaded,
                bypasses_before: engine.expert_cache.transient_bypasses,
                markov_before: engine.markov_preloader.markov_preloads,
                nvme_before: engine.expert_cache.nvme_bytes_read,
                prof_trunk_before: engine.prof_trunk_gpu_ms,
                prof_lm_before: engine.prof_lm_head_ms,
                prof_nvme_before: engine.prof_nvme_ms,
                prof_ple_before: engine.prof_ple_cpu_ms,
                prof_mtp_before: engine.prof_mtp_draft_ms,
                prof_commit_before: engine.prof_commit_ms,
                stat_fused_before: engine.stat_fused_passes,
                stat_replays_before: engine.stat_cluster_replays,
                stat_tree_alt_before: engine.stat_tree_alt_hits,
                stat_fast49k_before: engine.stat_shortlist_fast_hits,
                last_mem: mem_at_ask,
            })),
            queue_wait_ms,
            total_prompt_tokens,
            prompt_delta_tokens: total_prompt_tokens,
            effective_max_tokens,
            rng_state,
            t_prefill_start: now,
            prompt_ms: 0.0,
            t_gen_start: None,
            utf8_stream: Utf8StreamDecoder::default(),
            topk_guard,
            generated: Vec::with_capacity(effective_max_tokens.min(1024) + 4),
            stopped_by_eos: false,
            client_disconnected: false,
            ring_slot,
            owned_pages,
            seq_tokens: Vec::with_capacity(total_prompt_tokens + 64),
            pending_prompt: prompt_ids,
            pending_prompt_offset: 0,
            next_decode_tok: None,
            batch_peak_slots: 1,
            prefix_cache_source: "none",
            prefix_cached_tokens: 0,
            prefix_restore_ms: 0.0,
            wd_stats,
        })
    }

    #[inline]
    fn temperature(&self) -> f32 {
        match &self.proto {
            CbClientProto::OpenAi(o) => o.params.temperature,
            CbClientProto::UiWeb(u) => u.temperature,
        }
    }

    #[inline]
    fn rep_penalty(&self) -> f32 {
        match &self.proto {
            CbClientProto::OpenAi(o) => o.params.rep_penalty,
            CbClientProto::UiWeb(u) => u.rep_penalty,
        }
    }

    #[inline]
    fn needs_prefill(&self) -> bool {
        self.pending_prompt_offset < self.pending_prompt.len()
    }

    #[inline]
    fn is_finished(&self) -> bool {
        let hit_stop = match &self.proto {
            CbClientProto::OpenAi(o) => o.splitter.hit_stop,
            CbClientProto::UiWeb(_) => false,
        };
        self.client_disconnected
            || self.stopped_by_eos
            || hit_stop
            || (!self.needs_prefill() && self.next_decode_tok.is_none())
            || (!self.needs_prefill() && self.generated.len() >= self.effective_max_tokens)
    }

    fn emit_ui_prefill_progress_if_needed(&mut self, engine: &Qwen4RealEngine) {
        if self.client_disconnected || self.pending_prompt.len() < 128 {
            return;
        }
        let CbClientProto::UiWeb(ref mut ui) = self.proto else {
            return;
        };
        let done = self.pending_prompt_offset;
        let total = self.pending_prompt.len();
        let elapsed_s = self.t_prefill_start.elapsed().as_secs_f64().max(1e-6);
        let pf_tps = (done as f64) / elapsed_s;
        let eta_s = if pf_tps > 0.1 {
            (total.saturating_sub(done) as f64) / pf_tps
        } else {
            0.0
        };
        let ms = engine.metal.memory_snapshot();
        ui.last_mem = ms;
        if ms.phys_footprint_bytes > ui.peak_phys_bytes {
            ui.peak_phys_bytes = ms.phys_footprint_bytes;
        }
        let prog_json = format!(
            "{{\"done_tokens\":{},\"total_tokens\":{},\"kept_tokens\":{},\"filter_ms\":0.00,\"prefill_mode\":\"{}\",\"pct\":{:.1},\"prefill_tps\":{:.2},\"elapsed_s\":{:.2},\"eta_s\":{:.1},\"kv_hot_cap\":{},\"kv_zero_write\":{},\"kv_cold_ram_mib\":{:.1},\"kv_gate_eps\":{:.4},\"kv_evicted\":{},\"kv_swapped_in\":{},\"kv_lse_skips\":{},\"kv_lse_triggers\":{},\"kv_ssd_write_mib\":{:.2},\"kv_ssd_read_mib\":{:.2},\"phys_gib\":{:.4},\"rss_gib\":{:.4},\"metal_gib\":{:.4},\"sys_avail_gib\":{:.4},\"swap_gib\":{:.2}}}",
            done,
            total,
            done,
            ui.prefill_mode.as_str(),
            (done as f64 * 100.0) / (total.max(1) as f64),
            pf_tps,
            elapsed_s,
            eta_s,
            engine.kv_ram_cap,
            engine.kv_slab.is_zero_write_ssd(),
            engine.kv_slab.cold_ram_bytes_used() as f64 / MIB,
            engine.effective_gate_eps(),
            engine.kv_slab.total_pages_evicted,
            engine.kv_slab.total_pages_swapped_in,
            engine.kv_slab.total_gate_skips,
            engine.kv_slab.total_gate_triggers,
            engine.kv_slab.total_ssd_bytes_written() as f64 / MIB,
            engine.kv_slab.total_ssd_bytes_read as f64 / MIB,
            ms.phys_footprint_bytes as f64 / GIB,
            ms.resident_rss_bytes as f64 / GIB,
            ms.metal_allocated_bytes as f64 / GIB,
            ms.sys_avail_bytes as f64 / GIB,
            ms.swap_used_bytes as f64 / GIB,
        );
        if write_sse_event(&mut self.stream, "prefill_progress", &prog_json).is_err() {
            self.client_disconnected = true;
            self.next_decode_tok = None;
        }
    }

    fn send_role_chunk_if_needed(&mut self) -> bool {
        let CbClientProto::OpenAi(ref mut oa) = self.proto else {
            return true;
        };
        if oa.params.stream && oa.params.is_chat && !oa.role_chunk_sent {
            oa.role_chunk_sent = true;
            let id_esc = json_escape(&oa.req_id);
            let model_esc = json_escape(&oa.params.model);
            let role_chunk = format!(
                "{{\"id\":\"{id_esc}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{model_esc}\",\"system_fingerprint\":\"qwen4-neon-metal\",\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",\"content\":\"\"}},\"logprobs\":null,\"finish_reason\":null}}]}}",
                oa.created
            );
            if write_openai_sse_data(&mut self.stream, &role_chunk).is_err() {
                self.client_disconnected = true;
                return false;
            }
        }
        true
    }

    fn emit_openai_delta(
        &mut self,
        reason_delta: &str,
        content_delta: &str,
        new_calls: &[ParsedToolCall],
    ) -> bool {
        let CbClientProto::OpenAi(ref mut oa) = self.proto else {
            return true;
        };
        if !reason_delta.is_empty() {
            oa.full_reasoning.push_str(reason_delta);
        }
        if !content_delta.is_empty() {
            oa.full_content.push_str(content_delta);
        }
        if !oa.params.stream {
            return true;
        }
        let id_esc = json_escape(&oa.req_id);
        let model_esc = json_escape(&oa.params.model);
        let created = oa.created;
        if oa.params.is_chat {
            if !reason_delta.is_empty() {
                let chunk = format!(
                    "{{\"id\":\"{id_esc}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{model_esc}\",\"system_fingerprint\":\"qwen4-neon-metal\",\"choices\":[{{\"index\":0,\"delta\":{{\"reasoning_content\":\"{}\"}},\"logprobs\":null,\"finish_reason\":null}}]}}",
                    json_escape(reason_delta)
                );
                if write_openai_sse_data(&mut self.stream, &chunk).is_err() {
                    self.client_disconnected = true;
                    return false;
                }
            }
            if !content_delta.is_empty() {
                let chunk = format!(
                    "{{\"id\":\"{id_esc}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{model_esc}\",\"system_fingerprint\":\"qwen4-neon-metal\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}},\"logprobs\":null,\"finish_reason\":null}}]}}",
                    json_escape(content_delta)
                );
                if write_openai_sse_data(&mut self.stream, &chunk).is_err() {
                    self.client_disconnected = true;
                    return false;
                }
            }
            for tc in new_calls {
                let head_chunk = format!(
                    "{{\"id\":\"{id_esc}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{model_esc}\",\"system_fingerprint\":\"qwen4-neon-metal\",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":{}}},\"logprobs\":null,\"finish_reason\":null}}]}}",
                    tc.to_openai_stream_head_delta()
                );
                if write_openai_sse_data(&mut self.stream, &head_chunk).is_err() {
                    self.client_disconnected = true;
                    return false;
                }
                let args_chunk = format!(
                    "{{\"id\":\"{id_esc}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{model_esc}\",\"system_fingerprint\":\"qwen4-neon-metal\",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":{}}},\"logprobs\":null,\"finish_reason\":null}}]}}",
                    tc.to_openai_stream_args_delta()
                );
                if write_openai_sse_data(&mut self.stream, &args_chunk).is_err() {
                    self.client_disconnected = true;
                    return false;
                }
            }
        } else if !content_delta.is_empty() {
            let chunk = format!(
                "{{\"id\":\"{id_esc}\",\"object\":\"text_completion\",\"created\":{created},\"model\":\"{model_esc}\",\"choices\":[{{\"text\":\"{}\",\"index\":0,\"logprobs\":null,\"finish_reason\":null}}]}}",
                json_escape(content_delta)
            );
            if write_openai_sse_data(&mut self.stream, &chunk).is_err() {
                self.client_disconnected = true;
                return false;
            }
        }
        true
    }

    fn on_prefill_finished(&mut self, first_tok: u32, engine: &Qwen4RealEngine) {
        self.prompt_ms = self.t_prefill_start.elapsed().as_secs_f64() * 1000.0;
        let now = Instant::now();
        self.t_gen_start = Some(now);
        match self.proto {
            CbClientProto::OpenAi(_) => {
                if self.send_role_chunk_if_needed() {
                    self.accept_openai_token(first_tok, &engine.tokenizer, true);
                }
            }
            CbClientProto::UiWeb(ref mut ui) => {
                let ttft_ms = self.prompt_ms;
                let prefill_tps =
                    (self.total_prompt_tokens as f64) / (ttft_ms / 1000.0).max(1e-6);
                let mem_prefill = engine.metal.memory_snapshot();
                if mem_prefill.phys_footprint_bytes > ui.peak_phys_bytes {
                    ui.peak_phys_bytes = mem_prefill.phys_footprint_bytes;
                }
                ui.last_mem = mem_prefill;
                ui.ttft_ms = ttft_ms;
                ui.prefill_tps = prefill_tps;
                ui.win_timer = now;
                ui.hits_before = engine.expert_cache.cache_hits;
                ui.misses_before = engine.expert_cache.cache_misses;
                ui.preloads_before = engine.expert_cache.async_preloaded;
                ui.bypasses_before = engine.expert_cache.transient_bypasses;
                ui.markov_before = engine.markov_preloader.markov_preloads;
                ui.nvme_before = engine.expert_cache.nvme_bytes_read;
                ui.prof_trunk_before = engine.prof_trunk_gpu_ms;
                ui.prof_lm_before = engine.prof_lm_head_ms;
                ui.prof_nvme_before = engine.prof_nvme_ms;
                ui.prof_ple_before = engine.prof_ple_cpu_ms;
                ui.prof_mtp_before = engine.prof_mtp_draft_ms;
                ui.prof_commit_before = engine.prof_commit_ms;
                ui.stat_fused_before = engine.stat_fused_passes;
                ui.stat_replays_before = engine.stat_cluster_replays;
                ui.stat_tree_alt_before = engine.stat_tree_alt_hits;
                ui.stat_fast49k_before = engine.stat_shortlist_fast_hits;

                let mut first_piece = String::new();
                if Qwen4Tokenizer::is_stop_token(first_tok) {
                    self.stopped_by_eos = true;
                    self.next_decode_tok = None;
                } else if self.effective_max_tokens > 0 {
                    first_piece = self
                        .utf8_stream
                        .push_bytes(engine.tokenizer.token_bytes(first_tok));
                    self.generated.push(first_tok);
                    if let Some(ev) = self.topk_guard.observe(&self.generated, 1) {
                        log_topk_escalation("UI-CB", ev);
                    }
                    if self.generated.len() >= self.effective_max_tokens {
                        self.next_decode_tok = None;
                    } else {
                        self.next_decode_tok = Some(first_tok);
                    }
                }
                let pf_json = format!(
                    "{{\"ttft_ms\":{:.2},\"prefill_tps\":{:.2},\"prefill_phys_gib\":{:.4},\"prefill_rss_gib\":{:.4},\"gdsf_pop\":{},\"gdsf_cap\":{},\"first_delta\":\"{}\"}}",
                    ttft_ms,
                    prefill_tps,
                    mem_prefill.phys_footprint_bytes as f64 / GIB,
                    mem_prefill.resident_rss_bytes as f64 / GIB,
                    engine.expert_cache.dynamic_populated(),
                    engine.expert_cache.dynamic_slots,
                    json_escape(&first_piece),
                );
                if write_sse_event(&mut self.stream, "prefill_done", &pf_json).is_err() {
                    self.client_disconnected = true;
                    self.next_decode_tok = None;
                }
            }
        }
    }

    fn accept_openai_token(&mut self, tok: u32, tokenizer: &Qwen4Tokenizer, is_first: bool) {
        if Qwen4Tokenizer::is_stop_token(tok) {
            self.stopped_by_eos = true;
            self.next_decode_tok = None;
            return;
        }
        if self.generated.len() >= self.effective_max_tokens {
            self.next_decode_tok = None;
            return;
        }
        let piece = self.utf8_stream.push_bytes(tokenizer.token_bytes(tok));
        self.generated.push(tok);
        if is_first {
            if let Some(ev) = self.topk_guard.observe(&self.generated, 1) {
                log_topk_escalation("OpenAI-CB", ev);
            }
        } else {
            let step_unc = StepUncertainty {
                shortlist_hit: false,
                drafted: 0,
                accepted: 0,
            };
            if let Some(ev) = self.topk_guard.observe_step(&self.generated, 1, step_unc) {
                log_topk_escalation("OpenAI-CB", ev);
            }
        }
        let (rd, cd, tcs, hit_stop) = {
            let CbClientProto::OpenAi(ref mut oa) = self.proto else {
                return;
            };
            let (rd, cd_raw) = oa.splitter.push(&piece);
            let (cd, tcs) = oa.tool_parser.push(&cd_raw);
            (rd, cd, tcs, oa.splitter.hit_stop)
        };
        if !self.emit_openai_delta(&rd, &cd, &tcs) {
            self.next_decode_tok = None;
            return;
        }
        if hit_stop || self.generated.len() >= self.effective_max_tokens {
            self.next_decode_tok = None;
        } else {
            self.next_decode_tok = Some(tok);
        }
    }

    fn accept_sampled_token(
        &mut self,
        tok: u32,
        engine: &Qwen4RealEngine,
        cur_active_slots: usize,
        max_cb_slots: usize,
    ) {
        match self.proto {
            CbClientProto::OpenAi(_) => self.accept_openai_token(tok, &engine.tokenizer, false),
            CbClientProto::UiWeb(_) => {
                if Qwen4Tokenizer::is_stop_token(tok) {
                    self.stopped_by_eos = true;
                    self.next_decode_tok = None;
                    return;
                }
                if self.generated.len() >= self.effective_max_tokens {
                    self.next_decode_tok = None;
                    return;
                }
                let step_delta = self
                    .utf8_stream
                    .push_bytes(engine.tokenizer.token_bytes(tok));
                self.generated.push(tok);
                let step_unc = StepUncertainty {
                    shortlist_hit: engine.last_head_used_shortlist,
                    drafted: 0,
                    accepted: 0,
                };
                if let Some(ev) = self.topk_guard.observe_step(&self.generated, 1, step_unc) {
                    log_topk_escalation("UI-CB", ev);
                }
                if self.generated.len() >= self.effective_max_tokens {
                    self.next_decode_tok = None;
                } else {
                    self.next_decode_tok = Some(tok);
                }

                let gen_toks = self.generated.len();
                let gen_ms = self
                    .t_gen_start
                    .map(|t| t.elapsed().as_secs_f64() * 1000.0)
                    .unwrap_or(0.0);
                let ctx_tokens = self.seq_tokens.len();
                let batch_peak = self.batch_peak_slots;

                let step_json = {
                    let CbClientProto::UiWeb(ref mut ui) = self.proto else {
                        return;
                    };
                    ui.verify_steps += 1;
                    if gen_toks >= 32 && ui.warm_start_time.is_none() {
                        ui.warm_start_time = Some(Instant::now());
                        ui.warm_start_toks = gen_toks;
                    }
                    if gen_toks.saturating_sub(ui.win_tok_mark) >= 8 {
                        let dt = ui.win_timer.elapsed().as_secs_f64();
                        if dt > 0.005 {
                            ui.instant_tps = (gen_toks - ui.win_tok_mark) as f64 / dt;
                            if ui.instant_tps > ui.peak_window_tps {
                                ui.peak_window_tps = ui.instant_tps;
                            }
                        }
                        ui.win_timer = Instant::now();
                        ui.win_tok_mark = gen_toks;
                    }
                    let total_ms = ui.t_query_start.elapsed().as_secs_f64() * 1000.0;
                    let overall_tps = (gen_toks as f64) / (gen_ms / 1000.0).max(1e-6);
                    if ui.instant_tps <= 0.01 {
                        ui.instant_tps = overall_tps;
                    }
                    if ui.peak_window_tps < overall_tps {
                        ui.peak_window_tps = overall_tps;
                    }
                    let warm_tps = if let Some(wt) = ui.warm_start_time {
                        let dt = wt.elapsed().as_secs_f64();
                        let dtok = gen_toks.saturating_sub(ui.warm_start_toks);
                        if dt > 0.01 && dtok >= 8 {
                            dtok as f64 / dt
                        } else {
                            overall_tps
                        }
                    } else {
                        overall_tps
                    };
                    let mem_now = if ui.verify_steps % 4 == 1 {
                        ui.last_mem = engine.metal.memory_snapshot();
                        ui.last_mem
                    } else {
                        ui.last_mem
                    };
                    if mem_now.phys_footprint_bytes > ui.peak_phys_bytes {
                        ui.peak_phys_bytes = mem_now.phys_footprint_bytes;
                    }
                    let ghits = engine.expert_cache.cache_hits.saturating_sub(ui.hits_before);
                    let gmiss = engine
                        .expert_cache
                        .cache_misses
                        .saturating_sub(ui.misses_before);
                    let gpre = engine
                        .expert_cache
                        .async_preloaded
                        .saturating_sub(ui.preloads_before);
                    let gbyp = engine
                        .expert_cache
                        .transient_bypasses
                        .saturating_sub(ui.bypasses_before);
                    let gmkv = engine
                        .markov_preloader
                        .markov_preloads
                        .saturating_sub(ui.markov_before);
                    let hit_rate = (ghits as f64 * 100.0) / ((ghits + gmiss).max(1) as f64);
                    let nvme_mib = (engine
                        .expert_cache
                        .nvme_bytes_read
                        .saturating_sub(ui.nvme_before)) as f64
                        / MIB;
                    let vp = ui.verify_steps.max(1) as f64;
                    let acc_pct = if ui.drafted_total > 0 {
                        (ui.accepted_drafts as f64 * 100.0) / (ui.drafted_total as f64)
                    } else {
                        0.0
                    };
                    let ple_mib = (engine.ple_engine.cached_rows() * 544) as f64 / MIB;
                    format!(
                        "{{\"delta\":\"{}\",\"tokens\":{},\"ttft_ms\":{:.2},\"gen_ms\":{:.2},\"total_ms\":{:.2},\"overall_tps\":{:.2},\"warm_tps\":{:.2},\"instant_tps\":{:.2},\"peak_tps\":{:.2},\"tpot_ms\":{:.2},\"ask_phys_gib\":{:.4},\"phys_gib\":{:.4},\"rss_gib\":{:.4},\"metal_gib\":{:.4},\"sys_avail_gib\":{:.4},\"peak_phys_gib\":{:.4},\"delta_ram_mib\":{:.2},\"ple_mib\":{:.2},\"ctx_tokens\":{},\"verify_passes\":{},\"fused_passes\":{},\"replays\":{},\"fast_49k\":{},\"acc_pct\":{:.1},\"avg_tok_pass\":{:.2},\"tree_b\":{},\"hit_rate\":{:.2},\"sync_misses\":{},\"async_preloads\":{},\"gdsf_pop\":{},\"gdsf_cap\":{},\"bypasses\":{},\"markov\":{},\"nvme_mib\":{:.2},\"nvme_per_tok\":{:.2},\"x_trunk\":{:.2},\"x_lm\":{:.2},\"x_nvme\":{:.2},\"x_ple\":{:.2},\"x_mtp\":{:.2},\"x_commit\":{:.3},\"active_top_k\":{},\"base_top_k\":{},\"floor_top_k\":{},\"topk_escalated\":{},\"topk_sticky\":{},\"topk_escalations\":{},\"topk_escalated_tokens\":{},\"topk_u_boosted\":{},\"topk_u_boosts\":{},\"topk_u_tokens\":{},\"topk_downshift_mode\":{},\"topk_downshifted\":{},\"topk_downshifts\":{},\"topk_downshifted_tokens\":{},\"topk_reason\":\"{}\",\"cb_active_slots\":{},\"cb_max_slots\":{},\"cb_peak_slots\":{}}}",
                        json_escape(&step_delta),
                        gen_toks,
                        ui.ttft_ms,
                        gen_ms,
                        total_ms,
                        overall_tps,
                        warm_tps,
                        ui.instant_tps,
                        ui.peak_window_tps,
                        gen_ms / (gen_toks.max(1) as f64),
                        ui.ask_phys_bytes as f64 / GIB,
                        mem_now.phys_footprint_bytes as f64 / GIB,
                        mem_now.resident_rss_bytes as f64 / GIB,
                        mem_now.metal_allocated_bytes as f64 / GIB,
                        mem_now.sys_avail_bytes as f64 / GIB,
                        ui.peak_phys_bytes as f64 / GIB,
                        (mem_now.phys_footprint_bytes as f64 - ui.ask_phys_bytes as f64) / MIB,
                        ple_mib,
                        ctx_tokens,
                        ui.verify_steps,
                        engine
                            .stat_fused_passes
                            .saturating_sub(ui.stat_fused_before),
                        engine
                            .stat_cluster_replays
                            .saturating_sub(ui.stat_replays_before),
                        engine
                            .stat_shortlist_fast_hits
                            .saturating_sub(ui.stat_fast49k_before),
                        acc_pct,
                        (gen_toks as f64) / vp,
                        engine
                            .stat_tree_alt_hits
                            .saturating_sub(ui.stat_tree_alt_before),
                        hit_rate,
                        gmiss,
                        gpre,
                        engine.expert_cache.dynamic_populated(),
                        engine.expert_cache.dynamic_slots,
                        gbyp,
                        gmkv,
                        nvme_mib,
                        nvme_mib / (gen_toks.max(1) as f64),
                        (engine.prof_trunk_gpu_ms - ui.prof_trunk_before).max(0.0) / vp,
                        (engine.prof_lm_head_ms - ui.prof_lm_before).max(0.0) / vp,
                        (engine.prof_nvme_ms - ui.prof_nvme_before).max(0.0) / vp,
                        (engine.prof_ple_cpu_ms - ui.prof_ple_before).max(0.0) / vp,
                        (engine.prof_mtp_draft_ms - ui.prof_mtp_before).max(0.0) / vp,
                        (engine.prof_commit_ms - ui.prof_commit_before).max(0.0) / vp,
                        self.topk_guard.active_top_k(),
                        self.topk_guard.base_top_k(),
                        self.topk_guard.floor_top_k(),
                        self.topk_guard.is_escalated(),
                        self.topk_guard.is_sticky(),
                        self.topk_guard.escalation_count(),
                        self.topk_guard.escalated_tokens(),
                        self.topk_guard.is_uncertainty_boosted(),
                        self.topk_guard.uncertainty_boosts(),
                        self.topk_guard.uncertainty_boost_tokens(),
                        self.topk_guard.downshift_enabled(),
                        self.topk_guard.is_downshifted(),
                        self.topk_guard.downshift_count(),
                        self.topk_guard.downshifted_tokens(),
                        self.topk_guard.last_reason().map(|r| r.tag()).unwrap_or(""),
                        cur_active_slots,
                        max_cb_slots,
                        batch_peak,
                    )
                };
                if write_sse_event(&mut self.stream, "step", &step_json).is_err() {
                    self.client_disconnected = true;
                    self.next_decode_tok = None;
                }
            }
        }
    }

    fn finish_and_send(mut self, engine: &Qwen4RealEngine) -> (Vec<u16>, usize) {
        let gen_len = self.generated.len();
        if matches!(self.proto, CbClientProto::UiWeb(_)) {
            if self.client_disconnected {
                return (self.owned_pages, gen_len);
            }
            let CbClientProto::UiWeb(mut ui) = self.proto else {
                unreachable!();
            };
            let gen_ms = self
                .t_gen_start
                .map(|t| t.elapsed().as_secs_f64() * 1000.0)
                .unwrap_or(0.0);
            let total_ms = ui.t_query_start.elapsed().as_secs_f64() * 1000.0;
            let overall_tps = (gen_len as f64) / (gen_ms / 1000.0).max(1e-6);
            let warm_tps = if let Some(wt) = ui.warm_start_time {
                let dt = wt.elapsed().as_secs_f64();
                let dtok = gen_len.saturating_sub(ui.warm_start_toks);
                if dt > 0.01 && dtok >= 8 {
                    dtok as f64 / dt
                } else {
                    overall_tps
                }
            } else {
                overall_tps
            };
            if ui.peak_window_tps < warm_tps {
                ui.peak_window_tps = warm_tps;
            }
            let mem_end = engine.metal.memory_snapshot();
            if mem_end.phys_footprint_bytes > ui.peak_phys_bytes {
                ui.peak_phys_bytes = mem_end.phys_footprint_bytes;
            }
            let ghits = engine.expert_cache.cache_hits.saturating_sub(ui.hits_before);
            let gmiss = engine
                .expert_cache
                .cache_misses
                .saturating_sub(ui.misses_before);
            let gbyp = engine
                .expert_cache
                .transient_bypasses
                .saturating_sub(ui.bypasses_before);
            let gmkv = engine
                .markov_preloader
                .markov_preloads
                .saturating_sub(ui.markov_before);
            let hit_rate = (ghits as f64 * 100.0) / ((ghits + gmiss).max(1) as f64);
            let nvme_mib = (engine
                .expert_cache
                .nvme_bytes_read
                .saturating_sub(ui.nvme_before)) as f64
                / MIB;
            let acc_pct = if ui.drafted_total > 0 {
                (ui.accepted_drafts as f64 * 100.0) / (ui.drafted_total as f64)
            } else {
                0.0
            };
            let done_json = format!(
                "{{\"tokens\":{},\"prompt_tokens\":{},\"ttft_ms\":{:.2},\"prefill_tps\":{:.2},\"gen_ms\":{:.2},\"total_ms\":{:.2},\"overall_tps\":{:.2},\"warm_tps\":{:.2},\"peak_tps\":{:.2},\"tpot_ms\":{:.2},\"ask_phys_gib\":{:.4},\"end_phys_gib\":{:.4},\"peak_phys_gib\":{:.4},\"end_rss_gib\":{:.4},\"metal_gib\":{:.4},\"sys_avail_gib\":{:.4},\"delta_ram_mib\":{:.2},\"hit_rate\":{:.2},\"nvme_mib\":{:.2},\"nvme_per_tok\":{:.2},\"acc_pct\":{:.1},\"avg_tok_pass\":{:.2},\"tree_b\":{},\"bypasses\":{},\"markov\":{},\"ctx_tokens\":{},\"reasoning_effort\":\"{}\",\"base_top_k\":{},\"floor_top_k\":{},\"active_top_k\":{},\"topk_escalations\":{},\"topk_escalated_tokens\":{},\"topk_u_boosts\":{},\"topk_u_tokens\":{},\"topk_downshift_mode\":{},\"topk_downshifts\":{},\"topk_downshifted_tokens\":{},\"topk_sticky\":{},\"topk_reason\":\"{}\",\"continuous_batch\":true,\"cb_peak_slots\":{}}}",
                gen_len,
                self.total_prompt_tokens,
                ui.ttft_ms,
                ui.prefill_tps,
                gen_ms,
                total_ms,
                overall_tps,
                warm_tps,
                ui.peak_window_tps,
                gen_ms / (gen_len.max(1) as f64),
                ui.ask_phys_bytes as f64 / GIB,
                mem_end.phys_footprint_bytes as f64 / GIB,
                ui.peak_phys_bytes as f64 / GIB,
                mem_end.resident_rss_bytes as f64 / GIB,
                mem_end.metal_allocated_bytes as f64 / GIB,
                mem_end.sys_avail_bytes as f64 / GIB,
                (mem_end.phys_footprint_bytes as f64 - ui.ask_phys_bytes as f64) / MIB,
                hit_rate,
                nvme_mib,
                nvme_mib / (gen_len.max(1) as f64),
                acc_pct,
                (gen_len as f64) / (ui.verify_steps.max(1) as f64),
                engine
                    .stat_tree_alt_hits
                    .saturating_sub(ui.stat_tree_alt_before),
                gbyp,
                gmkv,
                self.seq_tokens.len(),
                json_escape(&ui.reasoning_effort),
                self.topk_guard.base_top_k(),
                self.topk_guard.floor_top_k(),
                self.topk_guard.active_top_k(),
                self.topk_guard.escalation_count(),
                self.topk_guard.escalated_tokens(),
                self.topk_guard.uncertainty_boosts(),
                self.topk_guard.uncertainty_boost_tokens(),
                self.topk_guard.downshift_enabled(),
                self.topk_guard.downshift_count(),
                self.topk_guard.downshifted_tokens(),
                self.topk_guard.is_sticky(),
                self.topk_guard.last_reason().map(|r| r.tag()).unwrap_or(""),
                self.batch_peak_slots,
            );
            let _ = write_sse_event(&mut self.stream, "done", &done_json);
            return (self.owned_pages, gen_len);
        }

        if !self.client_disconnected {
            let (tail_r, tail_c, tail_tcs) = {
                let CbClientProto::OpenAi(ref mut oa) = self.proto else {
                    unreachable!();
                };
                let (tail_r, tail_c_raw) = oa.splitter.finalize();
                let (tail_c1, mut tail_tcs) = oa.tool_parser.push(&tail_c_raw);
                let (tail_c2, tail_tcs2) = oa.tool_parser.finalize();
                tail_tcs.extend(tail_tcs2);
                let mut tail_c = tail_c1;
                tail_c.push_str(&tail_c2);
                (tail_r, tail_c, tail_tcs)
            };
            let _ = self.emit_openai_delta(&tail_r, &tail_c, &tail_tcs);
        }
        if self.client_disconnected {
            return (self.owned_pages, gen_len);
        }

        let CbClientProto::OpenAi(mut oa) = self.proto else {
            unreachable!();
        };
        let has_tool_calls = !oa.tool_parser.parsed_calls.is_empty();
        let finish_reason = if has_tool_calls {
            "tool_calls"
        } else if self.stopped_by_eos || oa.splitter.hit_stop {
            "stop"
        } else if gen_len >= self.effective_max_tokens {
            "length"
        } else {
            "stop"
        };

        let gen_ms = self
            .t_gen_start
            .map(|t| t.elapsed().as_secs_f64() * 1000.0)
            .unwrap_or(0.0);
        let total_tokens = self.total_prompt_tokens + gen_len;
        let prompt_tps =
            (self.prompt_delta_tokens.max(1) as f64) / (self.prompt_ms / 1000.0).max(1e-6);
        let gen_tps = (gen_len as f64) / (gen_ms / 1000.0).max(1e-6);
        let ds_cnt = self.topk_guard.downshift_count();
        let ds_toks = self.topk_guard.downshifted_tokens();
        let ds_mode = self.topk_guard.downshift_enabled();
        let wd_lvl = self.wd_stats.level.as_str();
        let wd_throt = self.wd_stats.prefetch_throttled;

        let usage_json = format!(
            "{{\"prompt_tokens\":{},\"completion_tokens\":{gen_len},\"total_tokens\":{total_tokens},\"prompt_tokens_details\":{{\"cached_tokens\":{}}}}}",
            self.total_prompt_tokens, self.prefix_cached_tokens
        );
        let timings_json = format!(
            "{{\"queue_wait_ms\":{:.2},\"prompt_n\":{},\"prompt_delta_n\":{},\"prompt_ms\":{:.2},\"prompt_per_second\":{prompt_tps:.2},\"predicted_n\":{gen_len},\"predicted_ms\":{gen_ms:.2},\"predicted_per_second\":{gen_tps:.2},\"auto_downshift\":{ds_mode},\"downshifts\":{ds_cnt},\"downshifted_tokens\":{ds_toks},\"prefix_cache_source\":\"{}\",\"prefix_cached_tokens\":{},\"prefix_restore_ms\":{:.2},\"swap_level\":\"{wd_lvl}\",\"swap_prefetch_throttled\":{wd_throt},\"continuous_batch\":true,\"batch_peak_slots\":{}}}",
            self.queue_wait_ms,
            self.total_prompt_tokens,
            self.prompt_delta_tokens,
            self.prompt_ms,
            self.prefix_cache_source,
            self.prefix_cached_tokens,
            self.prefix_restore_ms,
            self.batch_peak_slots,
        );

        let id_esc = json_escape(&oa.req_id);
        let model_esc = json_escape(&oa.params.model);
        let created = oa.created;

        if oa.params.stream {
            let end_chunk = if oa.params.is_chat {
                format!(
                    "{{\"id\":\"{id_esc}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{model_esc}\",\"system_fingerprint\":\"qwen4-neon-metal\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"logprobs\":null,\"finish_reason\":\"{finish_reason}\"}}]}}"
                )
            } else {
                format!(
                    "{{\"id\":\"{id_esc}\",\"object\":\"text_completion\",\"created\":{created},\"model\":\"{model_esc}\",\"choices\":[{{\"text\":\"\",\"index\":0,\"logprobs\":null,\"finish_reason\":\"{finish_reason}\"}}]}}"
                )
            };
            let _ = write_openai_sse_data(&mut self.stream, &end_chunk);
            if oa.params.include_usage {
                let usage_chunk = format!(
                    "{{\"id\":\"{id_esc}\",\"object\":\"{}\",\"created\":{created},\"model\":\"{model_esc}\",\"system_fingerprint\":\"qwen4-neon-metal\",\"choices\":[],\"usage\":{usage_json},\"timings\":{timings_json}}}",
                    if oa.params.is_chat { "chat.completion.chunk" } else { "text_completion" }
                );
                let _ = write_openai_sse_data(&mut self.stream, &usage_chunk);
            }
            let _ = write_openai_sse_data(&mut self.stream, "[DONE]");
            return (self.owned_pages, gen_len);
        }

        let body = if oa.params.is_chat {
            if !has_tool_calls && oa.params.tools_cfg.wants_json_response() {
                oa.full_content = strip_markdown_json_fence(&oa.full_content);
            }
            let reason_field = if !oa.full_reasoning.is_empty() {
                format!(
                    ",\"reasoning_content\":\"{}\"",
                    json_escape(&oa.full_reasoning)
                )
            } else {
                String::new()
            };
            let content_json = if has_tool_calls && oa.full_content.trim().is_empty() {
                "null".to_string()
            } else {
                format!("\"{}\"", json_escape(&oa.full_content))
            };
            let tool_calls_field = if has_tool_calls {
                let items: Vec<String> = oa
                    .tool_parser
                    .parsed_calls
                    .iter()
                    .map(ParsedToolCall::to_openai_message_json)
                    .collect();
                format!(",\"tool_calls\":[{}]", items.join(","))
            } else {
                String::new()
            };
            format!(
                "{{\"id\":\"{id_esc}\",\"object\":\"chat.completion\",\"created\":{created},\"model\":\"{model_esc}\",\"system_fingerprint\":\"qwen4-neon-metal\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{content_json}{reason_field}{tool_calls_field}}},\"logprobs\":null,\"finish_reason\":\"{finish_reason}\"}}],\"usage\":{usage_json},\"timings\":{timings_json}}}"
            )
        } else {
            format!(
                "{{\"id\":\"{id_esc}\",\"object\":\"text_completion\",\"created\":{created},\"model\":\"{model_esc}\",\"choices\":[{{\"text\":\"{}\",\"index\":0,\"logprobs\":null,\"finish_reason\":\"{finish_reason}\"}}],\"usage\":{usage_json},\"timings\":{timings_json}}}",
                json_escape(&oa.full_content),
            )
        };
        send_json_response(&mut self.stream, "200 OK", &body);
        (self.owned_pages, gen_len)
    }
}

fn parse_openai_text_for_cb(
    body_str: &str,
    is_chat: bool,
    tokenizer: &Qwen4Tokenizer,
    meta: &ServerMeta,
) -> Result<(Vec<u32>, OpenAiGenParams), String> {
    let val = parse_json(body_str).map_err(|e| format!("Invalid JSON body: {e}"))?;
    if is_chat {
        let messages = val
            .get_arr("messages")
            .ok_or_else(|| "Missing required field `messages` (array).".to_string())?;
        let tools_cfg = parse_openai_tools_config(&val)?;
        let params = parse_openai_common_params(&val, meta, true, tools_cfg);
        let (prompt_ids, _) = encode_openai_messages(
            tokenizer,
            messages,
            &params.reasoning_effort,
            &params.tools_cfg,
        )?;
        if prompt_ids.is_empty() {
            return Err("Encoded prompt must not be empty.".to_string());
        }
        Ok((prompt_ids, params))
    } else {
        let prompt = match val.get("prompt") {
            Some(JsonVal::Str(s)) => s.clone(),
            Some(JsonVal::Arr(arr)) => arr
                .iter()
                .filter_map(|v| v.as_str())
                .collect::<Vec<_>>()
                .join("\n"),
            _ => return Err("Missing required field `prompt`.".to_string()),
        };
        let params = parse_openai_common_params(&val, meta, false, OpenAiToolsConfig::default());
        let prompt_ids = tokenizer.encode_ordinary(&prompt);
        if prompt_ids.is_empty() {
            return Err("`prompt` must not be empty.".to_string());
        }
        Ok((prompt_ids, params))
    }
}

#[inline]
fn alloc_free_ring_slot(used_mask: &mut u64, ring_slots: usize) -> Option<usize> {
    let lim = ring_slots.min(64);
    for slot in 0..lim {
        if (*used_mask & (1u64 << slot)) == 0 {
            *used_mask |= 1u64 << slot;
            return Some(slot);
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn run_continuous_batch_session(
    engine: &mut Qwen4RealEngine,
    meta: &mut ServerMeta,
    queue: &InferenceQueue<InferenceJobPayload>,
    live: &LiveServerState,
    last_activity_secs: &AtomicU64,
    cb_max_slots: usize,
    initial_promoted: Option<CbActiveReq>,
    initial_seed: Option<CbSeed>,
) {
    let t_session = Instant::now();
    let max_slots = cb_max_slots.clamp(1, engine.cb_max_slots.min(CB_MAX_SLOTS));
    let ring_slots = engine.ring_slots;
    let rag_off = meta.rag_config.mode == RagMode::Off;
    let mut kv_pool = CbKvPagePool::new(engine.kv_slab.hot_ram_pages);
    let max_cb_tokens = (kv_pool.total_pages() * KV_PAGE_TOKENS).min(QSA_MAX_SEL_STRIDE);
    let mut used_ring_mask: u64 = 0;
    let mut active: Vec<CbActiveReq> = Vec::with_capacity(max_slots);

    if let Some(mut promoted) = initial_promoted {
        let n_pages = promoted.seq_tokens.len().div_ceil(KV_PAGE_TOKENS).max(1);
        if let Some(owned) = kv_pool.claim_contiguous_prefix(n_pages) {
            promoted.owned_pages = owned;
            used_ring_mask |= 1u64 << promoted.ring_slot;
            active.push(promoted);
        } else {
            let _ = promoted.finish_and_send(engine);
            live.completed_requests.fetch_add(1, Ordering::Relaxed);
            return;
        }
    } else if let Some(seed) = initial_seed {
        engine.reset_state();
        let wd_stats = engine.poll_swap_watchdog();
        match seed {
            CbSeed::OpenAi {
                stream,
                sse_sent,
                queue_wait_ms,
                prompt_ids,
                params,
            } => {
                let need_pg = prompt_ids.len().div_ceil(KV_PAGE_TOKENS).max(1);
                if let (Some(slot), Some(pages)) = (
                    alloc_free_ring_slot(&mut used_ring_mask, ring_slots),
                    kv_pool.alloc_pages(need_pg),
                ) {
                    engine.zero_ring_slot(slot);
                    match CbActiveReq::new_admitted_openai(
                        stream,
                        sse_sent,
                        meta,
                        prompt_ids,
                        params,
                        queue_wait_ms,
                        slot,
                        pages,
                        max_cb_tokens,
                        wd_stats,
                    ) {
                        Ok(req) => active.push(req),
                        Err(_) => return,
                    }
                } else {
                    return;
                }
            }
            CbSeed::UiWeb {
                stream,
                sse_sent,
                queue_wait_ms,
                req,
                prompt_ids,
            } => {
                let need_pg = prompt_ids.len().div_ceil(KV_PAGE_TOKENS).max(1);
                if let (Some(slot), Some(pages)) = (
                    alloc_free_ring_slot(&mut used_ring_mask, ring_slots),
                    kv_pool.alloc_pages(need_pg),
                ) {
                    engine.zero_ring_slot(slot);
                    match CbActiveReq::new_admitted_ui(
                        stream,
                        sse_sent,
                        engine,
                        req,
                        prompt_ids,
                        queue_wait_ms,
                        slot,
                        pages,
                        max_cb_tokens,
                        wd_stats,
                    ) {
                        Ok(cb_req) => active.push(cb_req),
                        Err(_) => return,
                    }
                } else {
                    return;
                }
            }
        }
    }

    let mut session_reqs_completed = 0usize;
    let mut session_peak_slots = active.len();
    let mut session_batched_steps = 0usize;
    let mut session_batched_tok_sum = 0usize;
    let mut session_total_gen_toks = 0usize;
    let mut session_prefill_ms = 0.0f64;
    let mut session_decode_ms = 0.0f64;
    let gpu_ms_start = engine.prof_trunk_gpu_ms;
    let nvme_ms_start = engine.prof_nvme_ms;
    let ple_ms_start = engine.prof_ple_cpu_ms;
    let uexp_start = engine.stat_stream_unique_experts;
    let cexp_start = engine.stat_stream_cold_experts;
    let mut total_passes = 0usize;
    let prefill_chunk_cap = if max_slots >= 16 { 16 } else { MAX_BATCH };
    let mut vis_scratch: Vec<Vec<i32>> = (0..max_slots.max(prefill_chunk_cap))
        .map(|_| Vec::with_capacity(512))
        .collect();
    const CB_PREFILL_CHUNKS_PER_ROUND: usize = 8; // Up to 64 prefill tokens per newly admitted request per decode round

    let now_epoch = || -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0)
    };

    engine.warm_fused_mode = true;
    let mut last_status_refresh_active = 0usize;

    while !active.is_empty() {
        // 1) Admit any newly arrived CB-eligible waiting jobs (OpenAI `/v1/*` AND Web UI `/api/stream`)
        //    up to `max_slots` & available KV pages!
        while active.len() < max_slots {
            let Some(popped) =
                queue.try_pop_matching(|p| is_cb_eligible_payload_for(p, rag_off))
            else {
                break;
            };
            match &popped.job.payload {
                InferenceJobPayload::OpenAiChat { body, .. }
                | InferenceJobPayload::OpenAiCompletion { body } => {
                    let is_chat =
                        matches!(popped.job.payload, InferenceJobPayload::OpenAiChat { .. });
                    let parsed =
                        parse_openai_text_for_cb(body.as_str(), is_chat, &engine.tokenizer, meta);
                    let (prompt_ids, params) = match parsed {
                        Ok(pair) => pair,
                        Err(err_msg) => {
                            let sse_sent = popped.job.sse_headers_sent;
                            if let Some(mut s) = popped.job.claim_stream() {
                                if !sse_sent {
                                    send_openai_error(
                                        &mut s,
                                        "400 Bad Request",
                                        "invalid_request_error",
                                        &err_msg,
                                    );
                                }
                            } else {
                                live.cancelled_queued.fetch_add(1, Ordering::Relaxed);
                            }
                            continue;
                        }
                    };
                    let need_pg = prompt_ids.len().div_ceil(KV_PAGE_TOKENS).max(1);
                    if prompt_ids.len() + 32 > max_cb_tokens || need_pg + 2 > kv_pool.free_count() {
                        queue.push_front(popped.job);
                        break;
                    }
                    let sse_sent = popped.job.sse_headers_sent;
                    let q_wait_ms = popped.queue_wait.as_secs_f64() * 1000.0;
                    let Some(stream) = popped.job.claim_stream() else {
                        live.cancelled_queued.fetch_add(1, Ordering::Relaxed);
                        continue;
                    };
                    let Some(slot) = alloc_free_ring_slot(&mut used_ring_mask, ring_slots) else {
                        break;
                    };
                    let Some(mut pages) = kv_pool.alloc_pages(need_pg) else {
                        used_ring_mask &= !(1u64 << slot);
                        break;
                    };
                    engine.zero_ring_slot(slot);
                    let wd_stats = engine.poll_swap_watchdog();
                    match CbActiveReq::new_admitted_openai(
                        stream,
                        sse_sent,
                        meta,
                        prompt_ids,
                        params,
                        q_wait_ms,
                        slot,
                        pages.clone(),
                        max_cb_tokens,
                        wd_stats,
                    ) {
                        Ok(req) => active.push(req),
                        Err(_) => {
                            used_ring_mask &= !(1u64 << slot);
                            kv_pool.free_pages(&mut pages);
                            live.cancelled_queued.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
                InferenceJobPayload::UiStream(req_ref) => {
                    let prompt_ids = engine
                        .tokenizer
                        .encode_chat_prompt(&req_ref.prompt, &req_ref.reasoning_effort);
                    let need_pg = prompt_ids.len().div_ceil(KV_PAGE_TOKENS).max(1);
                    if prompt_ids.is_empty()
                        || prompt_ids.len() + 32 > max_cb_tokens
                        || need_pg + 2 > kv_pool.free_count()
                    {
                        queue.push_front(popped.job);
                        break;
                    }
                    let sse_sent = popped.job.sse_headers_sent;
                    let q_wait_ms = popped.queue_wait.as_secs_f64() * 1000.0;
                    let Some(stream) = popped.job.claim_stream() else {
                        live.cancelled_queued.fetch_add(1, Ordering::Relaxed);
                        continue;
                    };
                    let Some(slot) = alloc_free_ring_slot(&mut used_ring_mask, ring_slots) else {
                        break;
                    };
                    let Some(mut pages) = kv_pool.alloc_pages(need_pg) else {
                        used_ring_mask &= !(1u64 << slot);
                        break;
                    };
                    engine.zero_ring_slot(slot);
                    let wd_stats = engine.poll_swap_watchdog();
                    let InferenceJobPayload::UiStream(req_owned) = popped.job.payload else {
                        unreachable!();
                    };
                    match CbActiveReq::new_admitted_ui(
                        stream,
                        sse_sent,
                        engine,
                        req_owned,
                        prompt_ids,
                        q_wait_ms,
                        slot,
                        pages.clone(),
                        max_cb_tokens,
                        wd_stats,
                    ) {
                        Ok(cb_req) => active.push(cb_req),
                        Err(_) => {
                            used_ring_mask &= !(1u64 << slot);
                            kv_pool.free_pages(&mut pages);
                            live.cancelled_queued.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
                _ => {
                    queue.push_front(popped.job);
                    break;
                }
            }
        }

        let cur_active = active.len();
        session_peak_slots = session_peak_slots.max(cur_active);
        live.cb_active_slots.store(cur_active, Ordering::Relaxed);
        for req in &mut active {
            req.batch_peak_slots = req.batch_peak_slots.max(cur_active);
        }
        if cur_active != last_status_refresh_active {
            last_status_refresh_active = cur_active;
            let max_ctx = active.iter().map(|r| r.seq_tokens.len()).max().unwrap_or(0);
            live.update_status_snapshot(build_status_json(engine, meta), max_ctx);
        }

        // 1b) Shared-Prefix Zero-Copy Fork across newly admitted requests sharing a leading prefix (`>= 8` tok)!
        //     Prefills the shared system prompt / context ONCE into the leader slot, then copies its
        //     ring state (`33.1 MiB`, `< 0.4 ms`) & prefix KV pages (`< 0.05 ms`) to all matching peers!
        {
            let fresh_idxs: Vec<usize> = active
                .iter()
                .enumerate()
                .filter(|(_, r)| {
                    r.seq_tokens.is_empty()
                        && r.pending_prompt_offset == 0
                        && r.pending_prompt.len() >= 10
                        && !r.client_disconnected
                })
                .map(|(i, _)| i)
                .collect();
            if fresh_idxs.len() >= 2 {
                let leader_idx = fresh_idxs[0];
                let mut peers: Vec<usize> = Vec::new();
                let mut fork_len = active[leader_idx].pending_prompt.len().saturating_sub(1);
                for &cand in &fresh_idxs[1..] {
                    let sh = active[leader_idx]
                        .pending_prompt
                        .iter()
                        .zip(active[cand].pending_prompt.iter())
                        .take_while(|(a, b)| a == b)
                        .count()
                        .min(active[cand].pending_prompt.len().saturating_sub(1));
                    if sh >= 8 {
                        peers.push(cand);
                        fork_len = fork_len.min(sh);
                    }
                }
                if !peers.is_empty() && fork_len >= 8 {
                    let t_fork_pf = Instant::now();
                    let leader_slot = active[leader_idx].ring_slot;
                    let prefill_k = peers
                        .iter()
                        .map(|&pi| active[pi].topk_guard.active_top_k())
                        .chain(std::iter::once(
                            active[leader_idx].topk_guard.active_top_k(),
                        ))
                        .max()
                        .unwrap_or(TOP_K_EXPERTS);
                    let mut p_done = 0usize;
                    while p_done < fork_len {
                        let chunk_len = (fork_len - p_done).min(prefill_chunk_cap);
                        let mut specs = Vec::with_capacity(chunk_len);
                        for j in 0..chunk_len {
                            let p = active[leader_idx].seq_tokens.len();
                            let tok = active[leader_idx].pending_prompt[p_done + j];
                            let m1 = if p >= 1 {
                                active[leader_idx].seq_tokens[p - 1]
                            } else {
                                u32::MAX
                            };
                            let m2 = if p >= 2 {
                                active[leader_idx].seq_tokens[p - 2]
                            } else {
                                u32::MAX
                            };
                            let phys =
                                CbKvPagePool::phys_tok_at(&active[leader_idx].owned_pages, p);
                            specs.push(CbTokenSpec {
                                token_id: tok,
                                ring_slot: leader_slot as u8,
                                rope_pos: p as u32,
                                phys_tok: phys,
                                prev_tok_m2: m2,
                                prev_tok_m1: m1,
                            });
                            CbKvPagePool::fill_visible_phys(
                                &active[leader_idx].owned_pages,
                                p,
                                &mut vis_scratch[j],
                            );
                            active[leader_idx].seq_tokens.push(tok);
                        }
                        p_done += chunk_len;
                        let vis_refs: Vec<&[i32]> = vis_scratch[..chunk_len]
                            .iter()
                            .map(|v| v.as_slice())
                            .collect();
                        engine.forward_cb_step_metal(
                            &specs,
                            &vis_refs,
                            true,
                            prefill_k,
                            HeadEvalMode::SkipLogits,
                        );
                        total_passes += 1;
                    }
                    active[leader_idx].pending_prompt_offset = fork_len;
                    session_prefill_ms += t_fork_pf.elapsed().as_secs_f64() * 1000.0;

                    let leader_pages = active[leader_idx].owned_pages.clone();
                    let shared_prefix = active[leader_idx].seq_tokens[..fork_len].to_vec();
                    for &pi in &peers {
                        let t_cp = Instant::now();
                        let dst_slot = active[pi].ring_slot;
                        engine.copy_ring_slot(leader_slot, dst_slot);
                        engine.copy_kv_prefix_tokens(
                            &leader_pages,
                            &active[pi].owned_pages,
                            fork_len,
                        );
                        let cp_ms = t_cp.elapsed().as_secs_f64() * 1000.0;
                        active[pi].seq_tokens.extend_from_slice(&shared_prefix);
                        active[pi].pending_prompt_offset = fork_len;
                        active[pi].prompt_delta_tokens =
                            active[pi].total_prompt_tokens.saturating_sub(fork_len);
                        active[pi].prefix_cache_source = "cb_fork";
                        active[pi].prefix_cached_tokens = fork_len;
                        active[pi].prefix_restore_ms = cp_ms;
                    }
                }
            }
        }

        // 2) Chunked In-Place Prefill for newly admitted requests (`<= 64` tok/round so decoding users never stall!).
        for req in &mut active {
            if !req.needs_prefill() || req.client_disconnected {
                continue;
            }
            let mut chunks_done = 0usize;
            while req.needs_prefill() && chunks_done < CB_PREFILL_CHUNKS_PER_ROUND {
                let rem = req.pending_prompt.len() - req.pending_prompt_offset;
                let chunk_len = rem.min(prefill_chunk_cap);
                let mut specs = Vec::with_capacity(chunk_len);
                for j in 0..chunk_len {
                    let p = req.seq_tokens.len();
                    let tok = req.pending_prompt[req.pending_prompt_offset + j];
                    let m1 = if p >= 1 { req.seq_tokens[p - 1] } else { u32::MAX };
                    let m2 = if p >= 2 { req.seq_tokens[p - 2] } else { u32::MAX };
                    let phys = CbKvPagePool::phys_tok_at(&req.owned_pages, p);
                    specs.push(CbTokenSpec {
                        token_id: tok,
                        ring_slot: req.ring_slot as u8,
                        rope_pos: p as u32,
                        phys_tok: phys,
                        prev_tok_m2: m2,
                        prev_tok_m1: m1,
                    });
                    CbKvPagePool::fill_visible_phys(&req.owned_pages, p, &mut vis_scratch[j]);
                    req.seq_tokens.push(tok);
                }
                req.pending_prompt_offset += chunk_len;
                let is_last = !req.needs_prefill();
                let vis_refs: Vec<&[i32]> = vis_scratch[..chunk_len]
                    .iter()
                    .map(|v| v.as_slice())
                    .collect();
                let prefill_k = req.topk_guard.active_top_k();
                let t_pf = Instant::now();
                engine.forward_cb_step_metal(
                    &specs,
                    &vis_refs,
                    true,
                    prefill_k,
                    if is_last {
                        HeadEvalMode::Full248K
                    } else {
                        HeadEvalMode::SkipLogits
                    },
                );
                session_prefill_ms += t_pf.elapsed().as_secs_f64() * 1000.0;
                total_passes += 1;
                chunks_done += 1;

                if is_last {
                    let first_tok = engine.sample_cb_slot_with_controls(
                        chunk_len - 1,
                        &[],
                        req.temperature(),
                        1.0,
                        &mut req.rng_state,
                    );
                    req.on_prefill_finished(first_tok, engine);
                }
            }
            if req.needs_prefill() {
                req.emit_ui_prefill_progress_if_needed(engine);
            }
        }

        // 3) Batched Multi-Sequence Decode Step (`M = B` independent requests in 1 single GPU pass!).
        let mut dec_indices: Vec<usize> = Vec::with_capacity(active.len());
        let mut specs: Vec<CbTokenSpec> = Vec::with_capacity(active.len());
        let mut batch_top_k = 1usize;

        for (idx, req) in active.iter_mut().enumerate() {
            if req.needs_prefill() || req.is_finished() {
                continue;
            }
            let Some(next_tok) = req.next_decode_tok else {
                continue;
            };
            let p = req.seq_tokens.len();
            if p >= max_cb_tokens {
                req.next_decode_tok = None;
                continue;
            }
            let need_pg_idx = p / KV_PAGE_TOKENS;
            if need_pg_idx >= req.owned_pages.len() {
                if let Some(new_pg) = kv_pool.alloc_one() {
                    req.owned_pages.push(new_pg);
                } else {
                    // Pool exhausted: gracefully close this sequence at `finish_reason = "length"`.
                    req.next_decode_tok = None;
                    continue;
                }
            }
            let slot_pos = dec_indices.len();
            let m1 = if p >= 1 { req.seq_tokens[p - 1] } else { u32::MAX };
            let m2 = if p >= 2 { req.seq_tokens[p - 2] } else { u32::MAX };
            let phys = CbKvPagePool::phys_tok_at(&req.owned_pages, p);
            specs.push(CbTokenSpec {
                token_id: next_tok,
                ring_slot: req.ring_slot as u8,
                rope_pos: p as u32,
                phys_tok: phys,
                prev_tok_m2: m2,
                prev_tok_m1: m1,
            });
            CbKvPagePool::fill_visible_phys(&req.owned_pages, p, &mut vis_scratch[slot_pos]);
            batch_top_k = batch_top_k.max(req.topk_guard.active_top_k());
            dec_indices.push(idx);
        }

        if !specs.is_empty() {
            let nb = specs.len();
            let vis_refs: Vec<&[i32]> = vis_scratch[..nb].iter().map(|v| v.as_slice()).collect();
            let t_dc = Instant::now();
            engine.forward_cb_step_metal(&specs, &vis_refs, false, batch_top_k, HeadEvalMode::Full248K);
            session_decode_ms += t_dc.elapsed().as_secs_f64() * 1000.0;
            total_passes += 1;
            session_batched_steps += 1;
            session_batched_tok_sum += nb;
            live.cb_batched_steps.fetch_add(1, Ordering::Relaxed);
            live.cb_batched_tokens.fetch_add(nb as u64, Ordering::Relaxed);

            for (slot_t, &req_idx) in dec_indices.iter().enumerate() {
                let req = &mut active[req_idx];
                req.seq_tokens.push(specs[slot_t].token_id);
                let eff_rep = req.topk_guard.effective_rep_penalty(req.rep_penalty());
                let sampled = engine.sample_cb_slot_with_controls(
                    slot_t,
                    &req.generated,
                    req.temperature(),
                    eff_rep,
                    &mut req.rng_state,
                );
                req.accept_sampled_token(sampled, engine, cur_active, max_slots);
            }
            if session_batched_steps % 8 == 1 {
                let max_ctx = active.iter().map(|r| r.seq_tokens.len()).max().unwrap_or(0);
                live.update_status_snapshot(build_status_json(engine, meta), max_ctx);
            }
            last_activity_secs.store(now_epoch(), Ordering::Relaxed);
        }

        // 4) Finalize & release completed or disconnected slots back into `kv_pool` & `used_ring_mask`!
        let mut idx = 0usize;
        while idx < active.len() {
            if active[idx].is_finished() {
                let done_req = active.swap_remove(idx);
                let ring_slot = done_req.ring_slot;
                let (mut freed_pages, gen_toks) = done_req.finish_and_send(engine);
                kv_pool.free_pages(&mut freed_pages);
                used_ring_mask &= !(1u64 << ring_slot);
                session_reqs_completed += 1;
                session_total_gen_toks += gen_toks;
                live.completed_requests.fetch_add(1, Ordering::Relaxed);
                last_activity_secs.store(now_epoch(), Ordering::Relaxed);
            } else {
                idx += 1;
            }
        }
    }

    live.cb_active_slots.store(0, Ordering::Relaxed);
    engine.reset_state();
    let wall_s = t_session.elapsed().as_secs_f64();
    let agg_tps = (session_total_gen_toks as f64) / wall_s.max(1e-6);
    let avg_b = (session_batched_tok_sum as f64) / (session_batched_steps.max(1) as f64);
    let d_gpu = engine.prof_trunk_gpu_ms - gpu_ms_start;
    let d_nvme = engine.prof_nvme_ms - nvme_ms_start;
    let d_ple = engine.prof_ple_cpu_ms - ple_ms_start;
    let d_uexp = engine.stat_stream_unique_experts.saturating_sub(uexp_start);
    let d_cexp = engine.stat_stream_cold_experts.saturating_sub(cexp_start);
    let denom_l = (total_passes.max(1) * NUM_TRUNK_LAYERS) as f64;
    let dec_tps = (session_batched_tok_sum as f64) / (session_decode_ms / 1000.0).max(1e-6);
    eprintln!(
        "  [ContinuousBatch] Completed {} reqs | peak_slots={} | decode_steps={} (avg B={:.2}) | gen={} tok in {:.2}s ({:.2} agg tok/s, decode={:.2} tok/s) | prefill={:.0}ms decode={:.0}ms (GPU={:.0}ms NVMe={:.0}ms PLE={:.0}ms) | uniq={:.1}/L cold={:.1}/L zone1={}/{}",
        session_reqs_completed,
        session_peak_slots,
        session_batched_steps,
        avg_b,
        session_total_gen_toks,
        wall_s,
        agg_tps,
        dec_tps,
        session_prefill_ms,
        session_decode_ms,
        d_gpu,
        d_nvme,
        d_ple,
        d_uexp as f64 / denom_l,
        d_cexp as f64 / denom_l,
        engine.expert_cache.dynamic_populated(),
        engine.expert_cache.dynamic_slots,
    );
}

fn read_chunked_body(reader: &mut BufReader<TcpStream>, max_bytes: usize) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        let mut size_line = String::new();
        if reader.read_line(&mut size_line).unwrap_or(0) == 0 {
            break;
        }
        let hex_part = size_line.split(';').next().unwrap_or("").trim();
        let Ok(chunk_len) = usize::from_str_radix(hex_part, 16) else {
            break;
        };
        if chunk_len == 0 {
            let mut trail = String::new();
            let _ = reader.read_line(&mut trail);
            break;
        }
        let to_read = chunk_len.min(max_bytes.saturating_sub(out.len()));
        if to_read > 0 {
            let start = out.len();
            out.resize(start + to_read, 0);
            if reader.read_exact(&mut out[start..]).is_err() {
                break;
            }
        }
        let rem_discard = chunk_len.saturating_sub(to_read);
        if rem_discard > 0 {
            let mut sink = vec![0u8; rem_discard.min(65536)];
            let mut left = rem_discard;
            while left > 0 {
                let n = left.min(sink.len());
                if reader.read_exact(&mut sink[..n]).is_err() {
                    break;
                }
                left -= n;
            }
        }
        let mut crlf = [0u8; 2];
        let _ = reader.read_exact(&mut crlf);
        if out.len() >= max_bytes {
            break;
        }
    }
    out
}

enum InferenceJobPayload {
    UiStream(StreamQueryReq),
    OpenAiChat {
        body: String,
        has_images: bool,
    },
    OpenAiCompletion {
        body: String,
    },
    Reset {
        reply: Arc<(Mutex<Option<String>>, Condvar)>,
    },
    IdleMaintenance {
        idle_secs: u64,
    },
}

#[inline]
fn is_cb_eligible_payload_for(p: &InferenceJobPayload, rag_off: bool) -> bool {
    match p {
        InferenceJobPayload::OpenAiChat {
            has_images: false, ..
        }
        | InferenceJobPayload::OpenAiCompletion { .. } => true,
        InferenceJobPayload::UiStream(req) => {
            rag_off
                && req.images.is_empty()
                && req.image_decode_err.is_none()
                && req.niah_tokens == 0
        }
        _ => false,
    }
}

fn send_rate_limit_429(stream: &mut TcpStream, max_queue: usize) {
    let body = format!(
        "{{\"error\":{{\"message\":\"Server inference queue is full ({max_queue} pending requests). Retry shortly.\",\"type\":\"rate_limit_error\",\"param\":null,\"code\":\"queue_full\"}}}}"
    );
    let hdr = format!(
        "HTTP/1.1 429 Too Many Requests\r\nContent-Type: application/json; charset=utf-8\r\nRetry-After: 2\r\n{CORS_HEADERS}Content-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(hdr.as_bytes());
    let _ = stream.write_all(body.as_bytes());
    let _ = stream.flush();
}

fn send_service_unavailable_503(stream: &mut TcpStream, max_http: usize) {
    let body = format!(
        "{{\"error\":{{\"message\":\"Too many active HTTP connections (limit {max_http}).\",\"type\":\"server_error\",\"param\":null,\"code\":\"too_many_connections\"}}}}"
    );
    let hdr = format!(
        "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json; charset=utf-8\r\nRetry-After: 1\r\n{CORS_HEADERS}Content-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(hdr.as_bytes());
    let _ = stream.write_all(body.as_bytes());
    let _ = stream.flush();
}

fn make_prefix_key(raw: &str) -> String {
    raw.chars().take(512).collect()
}

fn make_openai_messages_prefix_key(messages: &[JsonVal]) -> String {
    let mut out = String::with_capacity(512);
    for msg in messages {
        let role = msg.get_str("role").unwrap_or("user");
        let txt = extract_openai_content_text(msg.get("content"));
        out.push_str(role);
        out.push(':');
        out.push_str(&txt);
        out.push('\n');
        if out.len() >= 512 {
            break;
        }
    }
    make_prefix_key(&out)
}

fn enqueue_streaming_or_sync_job(
    stream: TcpStream,
    queue: &InferenceQueue<InferenceJobPayload>,
    live: &LiveServerState,
    payload: InferenceJobPayload,
    prefix_key: String,
    want_sse_preheader: bool,
    is_ui_sse: bool,
) {
    let stream_arc = Arc::new(Mutex::new(Some(stream)));
    let Ok(mut stream_guard) = stream_arc.lock() else {
        return;
    };
    match queue.enqueue_with_stream_arc(
        payload,
        prefix_key,
        Arc::clone(&stream_arc),
        want_sse_preheader,
    ) {
        Ok(ticket) => {
            if want_sse_preheader {
                if let Some(ref mut s) = *stream_guard {
                    let sse_hdr = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache, no-store\r\n{CORS_HEADERS}Connection: close\r\nX-Accel-Buffering: no\r\n\r\n"
                    );
                    let write_ok = s.write_all(sse_hdr.as_bytes()).is_ok();
                    if write_ok && ticket.position > 0 {
                        let _ = if is_ui_sse {
                            write_sse_event(
                                s,
                                "queued",
                                &format!(
                                    "{{\"position\":{},\"queue_depth\":{}}}",
                                    ticket.position, ticket.queue_depth
                                ),
                            )
                        } else {
                            write_openai_sse_comment(
                                s,
                                &format!(
                                    "queued position={} depth={}",
                                    ticket.position, ticket.queue_depth
                                ),
                            )
                        };
                    }
                    if !write_ok || s.flush().is_err() {
                        *stream_guard = None;
                        ticket.cancelled.store(true, Ordering::Release);
                        return;
                    }
                }
            }
            drop(stream_guard);
            if want_sse_preheader {
                run_queued_sse_keepalive(&ticket, live.config().heartbeat_ms);
            }
        }
        Err(EnqueueError::QueueFull { max_queue }) => {
            if let Some(ref mut s) = *stream_guard {
                send_rate_limit_429(s, max_queue);
            }
        }
        Err(EnqueueError::Closed) => {
            if let Some(ref mut s) = *stream_guard {
                send_openai_error(
                    s,
                    "503 Service Unavailable",
                    "server_error",
                    "Server is shutting down.",
                );
            }
        }
    }
}

fn handle_http_connection(
    mut stream: TcpStream,
    live: Arc<LiveServerState>,
    queue: Arc<InferenceQueue<InferenceJobPayload>>,
    default_top_k: usize,
) {
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(10)));
    let mut reader = BufReader::new(match stream.try_clone() {
        Ok(s) => s,
        Err(_) => return,
    });

    let mut req_line = String::new();
    if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
        return;
    }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        return;
    }
    let method = parts[0];
    let raw_target = parts[1];
    let route = raw_target.split('?').next().unwrap_or(raw_target);

    let mut content_len = 0usize;
    let mut is_chunked = false;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        if line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse::<usize>().unwrap_or(0);
            } else if k.trim().eq_ignore_ascii_case("transfer-encoding")
                && v.to_ascii_lowercase().contains("chunked")
            {
                is_chunked = true;
            }
        }
    }

    const MAX_BODY_BYTES: usize = 32 * 1024 * 1024;
    let body_bytes = if is_chunked {
        read_chunked_body(&mut reader, MAX_BODY_BYTES)
    } else if content_len > 0 {
        let mut buf = vec![0u8; content_len.min(MAX_BODY_BYTES)];
        let _ = reader.read_exact(&mut buf);
        buf
    } else {
        Vec::new()
    };
    drop(reader);
    let _ = stream.set_read_timeout(None);
    let body_str = String::from_utf8_lossy(&body_bytes).into_owned();

    match (method, route) {
        ("OPTIONS", _) => {
            let hdr = format!("HTTP/1.1 204 No Content\r\n{CORS_HEADERS}Connection: close\r\n\r\n");
            let _ = stream.write_all(hdr.as_bytes());
        }
        ("GET", "/") | ("GET", "/index.html") => {
            send_html_response(&mut stream, UI_HTML);
        }
        ("GET", "/health") | ("GET", "/v1/health") => {
            let body = live.live_health_json();
            send_json_response(&mut stream, "200 OK", &body);
        }
        ("GET", "/api/status") => {
            let json = live.live_status_json();
            send_json_response(&mut stream, "200 OK", &json);
        }
        ("POST", "/api/reset") => {
            let reply: Arc<(Mutex<Option<String>>, Condvar)> =
                Arc::new((Mutex::new(None), Condvar::new()));
            match queue.enqueue(
                InferenceJobPayload::Reset {
                    reply: Arc::clone(&reply),
                },
                String::new(),
                None,
                false,
            ) {
                Ok(_) => {
                    let (lock, cv) = &*reply;
                    if let Ok(mut guard) = lock.lock() {
                        while guard.is_none() {
                            guard = match cv.wait(guard) {
                                Ok(g) => g,
                                Err(_) => return,
                            };
                        }
                        if let Some(ref json) = *guard {
                            send_json_response(&mut stream, "200 OK", json);
                        }
                    }
                }
                Err(EnqueueError::QueueFull { max_queue }) => {
                    send_rate_limit_429(&mut stream, max_queue);
                }
                Err(EnqueueError::Closed) => {
                    send_openai_error(
                        &mut stream,
                        "503 Service Unavailable",
                        "server_error",
                        "Server is shutting down.",
                    );
                }
            }
        }
        ("POST", "/api/stream") => {
            let req = parse_query_req(&body_str, default_top_k);
            let prefix_key = make_prefix_key(&req.prompt);
            enqueue_streaming_or_sync_job(
                stream,
                &queue,
                &live,
                InferenceJobPayload::UiStream(req),
                prefix_key,
                true,
                true,
            );
        }
        // OpenAI-compatible API endpoints (`/v1/models`, `/v1/chat/completions`, `/v1/completions`)
        ("GET", "/v1/models") | ("GET", "/models") => {
            let json = live.models_list_json();
            send_json_response(&mut stream, "200 OK", &json);
        }
        ("GET", p) if p.starts_with("/v1/models/") || p.starts_with("/models/") => {
            let id = p
                .strip_prefix("/v1/models/")
                .or_else(|| p.strip_prefix("/models/"))
                .unwrap_or("");
            match live.model_object_json(id) {
                Ok(json) => send_json_response(&mut stream, "200 OK", &json),
                Err(primary_id) => {
                    send_openai_error(
                        &mut stream,
                        "404 Not Found",
                        "invalid_request_error",
                        &format!("The model `{id}` does not exist. Available: `{primary_id}`."),
                    );
                }
            }
        }
        ("POST", "/v1/chat/completions") | ("POST", "/chat/completions") => {
            // Fast pre-validation on the HTTP thread so bad requests never consume queue slots!
            let val = match parse_json(&body_str) {
                Ok(v) => v,
                Err(e) => {
                    send_openai_error(
                        &mut stream,
                        "400 Bad Request",
                        "invalid_request_error",
                        &format!("Invalid JSON body: {e}"),
                    );
                    return;
                }
            };
            let Some(messages) = val.get_arr("messages") else {
                send_openai_error(
                    &mut stream,
                    "400 Bad Request",
                    "invalid_request_error",
                    "Missing required field `messages` (array).",
                );
                return;
            };
            if messages.is_empty() {
                send_openai_error(
                    &mut stream,
                    "400 Bad Request",
                    "invalid_request_error",
                    "`messages` must be a non-empty array.",
                );
                return;
            }
            if let Err(e) = parse_openai_tools_config(&val) {
                send_openai_error(&mut stream, "400 Bad Request", "invalid_request_error", &e);
                return;
            }
            let has_images = match extract_openai_image_data_uris(messages) {
                Ok(imgs) => !imgs.is_empty(),
                Err(e) => {
                    send_openai_error(
                        &mut stream,
                        "400 Bad Request",
                        "invalid_request_error",
                        &format!("Invalid image_url: {e}"),
                    );
                    return;
                }
            };
            let want_stream = val.get_bool("stream").unwrap_or(false);
            let prefix_key = make_openai_messages_prefix_key(messages);
            enqueue_streaming_or_sync_job(
                stream,
                &queue,
                &live,
                InferenceJobPayload::OpenAiChat {
                    body: body_str,
                    has_images,
                },
                prefix_key,
                want_stream,
                false,
            );
        }
        ("POST", "/v1/completions") | ("POST", "/completions") => {
            let val = match parse_json(&body_str) {
                Ok(v) => v,
                Err(e) => {
                    send_openai_error(
                        &mut stream,
                        "400 Bad Request",
                        "invalid_request_error",
                        &format!("Invalid JSON body: {e}"),
                    );
                    return;
                }
            };
            let prompt_preview = match val.get("prompt") {
                Some(JsonVal::Str(s)) if !s.is_empty() => s.clone(),
                Some(JsonVal::Arr(arr)) => {
                    let joined = arr
                        .iter()
                        .filter_map(|v| v.as_str())
                        .collect::<Vec<_>>()
                        .join("\n");
                    if joined.is_empty() {
                        send_openai_error(
                            &mut stream,
                            "400 Bad Request",
                            "invalid_request_error",
                            "`prompt` must not be empty.",
                        );
                        return;
                    }
                    joined
                }
                _ => {
                    send_openai_error(
                        &mut stream,
                        "400 Bad Request",
                        "invalid_request_error",
                        "Missing required field `prompt`.",
                    );
                    return;
                }
            };
            let want_stream = val.get_bool("stream").unwrap_or(false);
            let prefix_key = make_prefix_key(&prompt_preview);
            enqueue_streaming_or_sync_job(
                stream,
                &queue,
                &live,
                InferenceJobPayload::OpenAiCompletion { body: body_str },
                prefix_key,
                want_stream,
                false,
            );
        }
        _ => {
            send_openai_error(
                &mut stream,
                "404 Not Found",
                "invalid_request_error",
                &format!("Unknown endpoint: {method} {route}"),
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn run_telemetry_ui_server(
    shard1_path: &Path,
    shard2_path: &Path,
    q4exp_path: &Path,
    tiktoken_path: &Path,
    mmproj_path: &Path,
    host: &str,
    port: u16,
    ram_spec: RamBudgetSpec,
    ram_overrides: RamOverrides,
    rag_config: RagConfig,
) -> io::Result<()> {
    let default_top_k = ram_overrides.verify_top_k.clamp(1, TOP_K_EXPERTS);
    let mut conc_cfg = ServerConcurrencyConfig::from_env();
    println!("================================================================================");
    println!("  QWEN4-35B-A3B REAL-TIME TELEMETRY STUDIO & OPENAI-COMPATIBLE API SERVER");
    println!(
        "  Loading 100% Metal GPU Engine (`--ram {}`) | Vision: {} + macOS ANE OCR...",
        ram_spec.display_short(),
        if mmproj_path.is_file() {
            "Layer-Stream ViT Ready"
        } else {
            "ANE OCR Fallback (no mmproj)"
        }
    );
    println!("================================================================================");

    let mut engine = Qwen4RealEngine::load_with_budget(
        shard1_path,
        shard2_path,
        q4exp_path,
        tiktoken_path,
        ram_spec,
        ram_overrides,
    )?;
    // Adopt RAM-tier auto-scaled `engine.cb_max_slots` (`8` <=20G -> `16` 24-64G -> `32` 80G+, or explicit `QWEN4_CB_MAX_SLOTS`).
    conc_cfg.cb_max_slots = engine.cb_max_slots;
    if conc_cfg.cb_max_slots > MAX_BATCH {
        conc_cfg.max_queue = conc_cfg.max_queue.max(conc_cfg.cb_max_slots * 2);
        conc_cfg.max_http_threads = conc_cfg
            .max_http_threads
            .max(conc_cfg.cb_max_slots * 2 + 16);
    }
    let mut meta = ServerMeta::from_model_path(shard1_path, mmproj_path, rag_config, default_top_k);
    let wd_st = engine.poll_swap_watchdog();
    let pfx_st = engine.prefix_cache_stats();

    let live = Arc::new(LiveServerState::new(
        conc_cfg,
        build_status_json(&engine, &meta),
        build_openai_models_list(&engine, &meta),
        build_openai_model_obj(&meta.primary_model_id, &engine, meta.created_unix),
        build_openai_model_obj(&meta.gguf_model_id, &engine, meta.created_unix),
        meta.primary_model_id.clone(),
        meta.gguf_model_id.clone(),
        engine.max_seq,
        engine.committed_tokens.len(),
    ));
    let queue = Arc::new(InferenceQueue::<InferenceJobPayload>::new(
        conc_cfg,
        Arc::clone(&live),
    ));

    let addr = format!("{host}:{port}");
    let listener = TcpListener::bind(&addr)?;
    let snap = engine.metal.memory_snapshot();
    println!("--------------------------------------------------------------------------------");
    println!(
        "  [Telemetry UI Ready] http://{addr}  |  Idle Phys RAM = {:.2} GiB (RSS {:.2} GiB, Metal {:.2} GiB)",
        snap.phys_footprint_bytes as f64 / GIB,
        snap.resident_rss_bytes as f64 / GIB,
        snap.metal_allocated_bytes as f64 / GIB,
    );
    println!(
        "  [OpenAI API Ready]   http://{addr}/v1  |  Models: {}, {}  |  Native Tools + response_format",
        meta.primary_model_id, meta.gguf_model_id
    );
    let swap_poll_secs: u64 = std::env::var("QWEN4_SWAP_POLL_SECS")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map(|s| if s == 0 { 0 } else { s.clamp(2, 120) })
        .unwrap_or(10);
    let idle_release_secs: u64 = std::env::var("QWEN4_IDLE_RELEASE_SECS")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(90);
    println!(
        "  [PrefixCache & Swap] Core={} | PrefixCache={} ({} slots, min={} tok) | SwapWatchdog={} (warn={:.1}G, crit={:.1}G, poll={}s, idle-free={}s, cur={})",
        if engine.core_arena.is_file_backed() {
            "FILE-MMAP (0B Swap)"
        } else {
            "RAM-Malloc"
        },
        if pfx_st.enabled { "ON" } else { "OFF" },
        pfx_st.max_slots,
        engine.prefix_cache.min_tokens(),
        if wd_st.enabled { "ON" } else { "OFF" },
        wd_st.warn_swap_gib,
        wd_st.crit_swap_gib,
        swap_poll_secs,
        idle_release_secs,
        wd_st.level.as_str().to_uppercase(),
    );
    let cb_kernel_tag = if conc_cfg.cb_max_slots >= 32 {
        "steel32x64 + fa4_gqa8"
    } else if conc_cfg.cb_max_slots > MAX_BATCH {
        "tile_m16 + fa4_gqa8"
    } else {
        "tile_m8, 0B extra RAM"
    };
    println!(
        "  [Concurrency]        Multi-Client HTTP (max {} conns, queue={}, prefix-skips={}) | ContinuousBatch={} (up to {} seqs, ring={}, {})",
        conc_cfg.max_http_threads,
        conc_cfg.max_queue,
        conc_cfg.max_prefix_skips,
        if conc_cfg.cb_max_slots >= 2 { "ON" } else { "OFF" },
        conc_cfg.cb_max_slots,
        engine.ring_slots,
        cb_kernel_tag,
    );
    println!("                       POST /v1/chat/completions  |  POST /v1/completions  |  GET /v1/models");
    println!("--------------------------------------------------------------------------------");
    io::stdout().flush()?;

    // Spawn non-blocking multi-client HTTP acceptor in the background while keeping
    // `Qwen4RealEngine` single-owner on the main thread (0 B extra Metal RAM, zero `unsafe Send`).
    let live_accept = Arc::clone(&live);
    let queue_accept = Arc::clone(&queue);
    std::thread::Builder::new()
        .name("qwen4-http-accept".to_string())
        .spawn(move || {
            for incoming in listener.incoming() {
                let Ok(mut stream) = incoming else {
                    continue;
                };
                let Some(slot_guard) = live_accept.try_acquire_http_slot() else {
                    send_service_unavailable_503(
                        &mut stream,
                        live_accept.config().max_http_threads,
                    );
                    continue;
                };
                let live_c = Arc::clone(&live_accept);
                let queue_c = Arc::clone(&queue_accept);
                let spawn_res = std::thread::Builder::new()
                    .name("qwen4-http-conn".to_string())
                    .spawn(move || {
                        let _guard = slot_guard;
                        handle_http_connection(stream, live_c, queue_c, default_top_k);
                    });
                if spawn_res.is_err() {
                    // `slot_guard` was moved into closure (dropped automatically on error).
                }
            }
            queue_accept.close();
        })?;

    let now_epoch_secs = || -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0)
    };
    let last_activity_secs = Arc::new(AtomicU64::new(now_epoch_secs()));

    // Spawn lightweight idle Swap-Watchdog timer (`QWEN4_SWAP_POLL_SECS`, default 10s) so macOS
    // NEVER silently writes multi-GB idle expert caches into SSD Swap between requests!
    if swap_poll_secs > 0 {
        let live_wd = Arc::clone(&live);
        let queue_wd = Arc::clone(&queue);
        let last_act_wd = Arc::clone(&last_activity_secs);
        let _ = std::thread::Builder::new()
            .name("qwen4-idle-watchdog".to_string())
            .spawn(move || loop {
                std::thread::sleep(Duration::from_secs(swap_poll_secs));
                if live_wd.gpu_busy.load(Ordering::Acquire)
                    || live_wd.queue_depth.load(Ordering::Acquire) > 0
                {
                    continue;
                }
                let now_s = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map(|d| d.as_secs())
                    .unwrap_or(0);
                let idle_secs = now_s.saturating_sub(last_act_wd.load(Ordering::Relaxed));
                if let Err(EnqueueError::Closed) = queue_wd.enqueue(
                    InferenceJobPayload::IdleMaintenance { idle_secs },
                    String::new(),
                    None,
                    false,
                ) {
                    break;
                }
            });
    }

    // Main-thread GPU inference worker loop.
    let mut last_prefix_key = String::new();
    while let Some(popped) = queue.pop_next(&last_prefix_key) {
        let queue_wait_ms = popped.queue_wait.as_secs_f64() * 1000.0;
        let sse_sent = popped.job.sse_headers_sent;
        let job_id = popped.job.id;
        let prefix_key = popped.job.prefix_key.clone();
        if popped.reordered_for_prefix {
            eprintln!("  [Queue] Prefix-affinity reorder selected job #{job_id} (waited {queue_wait_ms:.1} ms)");
        }

        let claimed_stream = popped.job.claim_stream();
        match popped.job.payload {
            InferenceJobPayload::IdleMaintenance { idle_secs } => {
                let wd = engine.poll_swap_watchdog();
                let eff_idle_threshold = if matches!(wd.level, SwapPressureLevel::Critical) {
                    idle_release_secs.min(30)
                } else {
                    idle_release_secs
                };
                if idle_release_secs > 0
                    && idle_secs >= eff_idle_threshold
                    && !matches!(wd.level, SwapPressureLevel::Normal)
                    && engine.expert_cache.dynamic_populated() > 0
                {
                    let (evicted, reclaimed) = engine.reclaim_idle_memory();
                    engine
                        .swap_watchdog
                        .record_reclaim(evicted, reclaimed, Instant::now());
                    if reclaimed > 0 || evicted > 0 {
                        eprintln!(
                            "  [SwapWatchdog] Idle arena release ({idle_secs}s idle, swap={:.2} GiB): freed {:.1} MiB unpinned expert bank ({evicted} Zone1 slots -> fresh demand-zero Metal arena, 0 B Swap write, live KV preserved)",
                            wd.last_swap_gib,
                            reclaimed as f64 / MIB,
                        );
                    }
                }
                let fresh = build_status_json(&engine, &meta);
                live.update_status_snapshot(fresh, engine.committed_tokens.len());
            }
            InferenceJobPayload::Reset { reply } => {
                last_activity_secs.store(now_epoch_secs(), Ordering::Relaxed);
                live.gpu_busy.store(true, Ordering::Release);
                engine.reset_state();
                last_prefix_key.clear();
                let fresh = build_status_json(&engine, &meta);
                live.update_status_snapshot(fresh, engine.committed_tokens.len());
                live.gpu_busy.store(false, Ordering::Release);
                let live_json = live.live_status_json();
                let (lock, cv) = &*reply;
                if let Ok(mut g) = lock.lock() {
                    *g = Some(live_json);
                    cv.notify_all();
                }
            }
            InferenceJobPayload::UiStream(req) => {
                let Some(stream) = claimed_stream else {
                    live.cancelled_queued.fetch_add(1, Ordering::Relaxed);
                    continue;
                };
                last_activity_secs.store(now_epoch_secs(), Ordering::Relaxed);
                live.gpu_busy.store(true, Ordering::Release);
                let cb_slots = conc_cfg.cb_max_slots;
                let rag_off = meta.rag_config.mode == RagMode::Off;
                let max_cb_tokens =
                    (engine.kv_slab.hot_ram_pages * KV_PAGE_TOKENS).min(QSA_MAX_SEL_STRIDE);
                let ui_cb_ok = rag_off
                    && req.images.is_empty()
                    && req.image_decode_err.is_none()
                    && req.niah_tokens == 0;
                let direct_cb = ui_cb_ok
                    && cb_slots >= 2
                    && queue.has_pending_matching(|p| is_cb_eligible_payload_for(p, rag_off));
                if direct_cb {
                    let prompt_ids = engine
                        .tokenizer
                        .encode_chat_prompt(&req.prompt, &req.reasoning_effort);
                    if !prompt_ids.is_empty() && prompt_ids.len() + 32 <= max_cb_tokens {
                        run_continuous_batch_session(
                            &mut engine,
                            &mut meta,
                            &queue,
                            &live,
                            &last_activity_secs,
                            cb_slots,
                            None,
                            Some(CbSeed::UiWeb {
                                stream,
                                sse_sent,
                                queue_wait_ms,
                                req,
                                prompt_ids,
                            }),
                        );
                        last_prefix_key.clear();
                    } else {
                        let _ = handle_stream_generate(
                            stream,
                            &mut engine,
                            &meta,
                            &live,
                            req,
                            sse_sent,
                            queue_wait_ms,
                            None,
                        );
                        last_prefix_key = prefix_key;
                        live.completed_requests.fetch_add(1, Ordering::Relaxed);
                    }
                } else {
                    let promote_arg = if ui_cb_ok && cb_slots >= 2 {
                        Some((queue.as_ref(), cb_slots))
                    } else {
                        None
                    };
                    if let Some(promoted) = handle_stream_generate(
                        stream,
                        &mut engine,
                        &meta,
                        &live,
                        req,
                        sse_sent,
                        queue_wait_ms,
                        promote_arg,
                    )
                    .ok()
                    .flatten()
                    {
                        run_continuous_batch_session(
                            &mut engine,
                            &mut meta,
                            &queue,
                            &live,
                            &last_activity_secs,
                            cb_slots,
                            Some(promoted),
                            None,
                        );
                        last_prefix_key.clear();
                    } else {
                        last_prefix_key = prefix_key;
                        live.completed_requests.fetch_add(1, Ordering::Relaxed);
                    }
                }
                last_activity_secs.store(now_epoch_secs(), Ordering::Relaxed);
                let fresh = build_status_json(&engine, &meta);
                live.update_status_snapshot(fresh, engine.committed_tokens.len());
                live.gpu_busy.store(false, Ordering::Release);
            }
            InferenceJobPayload::OpenAiChat { body, has_images } => {
                let Some(mut stream) = claimed_stream else {
                    live.cancelled_queued.fetch_add(1, Ordering::Relaxed);
                    continue;
                };
                last_activity_secs.store(now_epoch_secs(), Ordering::Relaxed);
                live.gpu_busy.store(true, Ordering::Release);
                let cb_slots = conc_cfg.cb_max_slots;
                let rag_off = meta.rag_config.mode == RagMode::Off;
                let max_cb_tokens =
                    (engine.kv_slab.hot_ram_pages * KV_PAGE_TOKENS).min(QSA_MAX_SEL_STRIDE);
                let direct_cb = !has_images
                    && cb_slots >= 2
                    && queue.has_pending_matching(|p| is_cb_eligible_payload_for(p, rag_off));
                if direct_cb {
                    match parse_openai_text_for_cb(&body, true, &engine.tokenizer, &meta) {
                        Ok((prompt_ids, params)) if prompt_ids.len() + 32 <= max_cb_tokens => {
                            run_continuous_batch_session(
                                &mut engine,
                                &mut meta,
                                &queue,
                                &live,
                                &last_activity_secs,
                                cb_slots,
                                None,
                                Some(CbSeed::OpenAi {
                                    stream,
                                    sse_sent,
                                    queue_wait_ms,
                                    prompt_ids,
                                    params,
                                }),
                            );
                            last_prefix_key.clear();
                        }
                        Ok(_) => {
                            let _ = handle_openai_chat_completions(
                                stream,
                                &mut engine,
                                &mut meta,
                                &body,
                                sse_sent,
                                queue_wait_ms,
                                None,
                            );
                            last_prefix_key = prefix_key;
                            live.completed_requests.fetch_add(1, Ordering::Relaxed);
                        }
                        Err(e) => {
                            if !sse_sent {
                                send_openai_error(
                                    &mut stream,
                                    "400 Bad Request",
                                    "invalid_request_error",
                                    &e,
                                );
                            }
                        }
                    }
                } else {
                    let promote_arg = if !has_images && cb_slots >= 2 {
                        Some((queue.as_ref(), cb_slots))
                    } else {
                        None
                    };
                    if let Some(promoted) = handle_openai_chat_completions(
                        stream,
                        &mut engine,
                        &mut meta,
                        &body,
                        sse_sent,
                        queue_wait_ms,
                        promote_arg,
                    ) {
                        run_continuous_batch_session(
                            &mut engine,
                            &mut meta,
                            &queue,
                            &live,
                            &last_activity_secs,
                            cb_slots,
                            Some(promoted),
                            None,
                        );
                        last_prefix_key.clear();
                    } else {
                        last_prefix_key = prefix_key;
                        live.completed_requests.fetch_add(1, Ordering::Relaxed);
                    }
                }
                last_activity_secs.store(now_epoch_secs(), Ordering::Relaxed);
                let fresh = build_status_json(&engine, &meta);
                live.update_status_snapshot(fresh, engine.committed_tokens.len());
                live.gpu_busy.store(false, Ordering::Release);
            }
            InferenceJobPayload::OpenAiCompletion { body } => {
                let Some(mut stream) = claimed_stream else {
                    live.cancelled_queued.fetch_add(1, Ordering::Relaxed);
                    continue;
                };
                last_activity_secs.store(now_epoch_secs(), Ordering::Relaxed);
                live.gpu_busy.store(true, Ordering::Release);
                let cb_slots = conc_cfg.cb_max_slots;
                let rag_off = meta.rag_config.mode == RagMode::Off;
                let max_cb_tokens =
                    (engine.kv_slab.hot_ram_pages * KV_PAGE_TOKENS).min(QSA_MAX_SEL_STRIDE);
                let direct_cb = cb_slots >= 2
                    && queue.has_pending_matching(|p| is_cb_eligible_payload_for(p, rag_off));
                if direct_cb {
                    match parse_openai_text_for_cb(&body, false, &engine.tokenizer, &meta) {
                        Ok((prompt_ids, params)) if prompt_ids.len() + 32 <= max_cb_tokens => {
                            run_continuous_batch_session(
                                &mut engine,
                                &mut meta,
                                &queue,
                                &live,
                                &last_activity_secs,
                                cb_slots,
                                None,
                                Some(CbSeed::OpenAi {
                                    stream,
                                    sse_sent,
                                    queue_wait_ms,
                                    prompt_ids,
                                    params,
                                }),
                            );
                            last_prefix_key.clear();
                        }
                        Ok(_) => {
                            let _ = handle_openai_completions(
                                stream,
                                &mut engine,
                                &mut meta,
                                &body,
                                sse_sent,
                                queue_wait_ms,
                                None,
                            );
                            last_prefix_key = prefix_key;
                            live.completed_requests.fetch_add(1, Ordering::Relaxed);
                        }
                        Err(e) => {
                            if !sse_sent {
                                send_openai_error(
                                    &mut stream,
                                    "400 Bad Request",
                                    "invalid_request_error",
                                    &e,
                                );
                            }
                        }
                    }
                } else {
                    let promote_arg = if cb_slots >= 2 {
                        Some((queue.as_ref(), cb_slots))
                    } else {
                        None
                    };
                    if let Some(promoted) = handle_openai_completions(
                        stream,
                        &mut engine,
                        &mut meta,
                        &body,
                        sse_sent,
                        queue_wait_ms,
                        promote_arg,
                    ) {
                        run_continuous_batch_session(
                            &mut engine,
                            &mut meta,
                            &queue,
                            &live,
                            &last_activity_secs,
                            cb_slots,
                            Some(promoted),
                            None,
                        );
                        last_prefix_key.clear();
                    } else {
                        last_prefix_key = prefix_key;
                        live.completed_requests.fetch_add(1, Ordering::Relaxed);
                    }
                }
                last_activity_secs.store(now_epoch_secs(), Ordering::Relaxed);
                let fresh = build_status_json(&engine, &meta);
                live.update_status_snapshot(fresh, engine.committed_tokens.len());
                live.gpu_busy.store(false, Ordering::Release);
            }
        }
    }
    Ok(())
}

const UI_HTML: &str = include_str!("ui_web.html");

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_json_parser_and_openai_splitter() {
        let raw = r#"{
            "model": "qwen4-35b-a3b",
            "messages": [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": [{"type": "text", "text": "Xin chào \uD83D\uDE80"}]}
            ],
            "stream": true,
            "temperature": 0.25,
            "stop": ["END", "\n\nUser:"],
            "stream_options": {"include_usage": true},
            "chat_template_kwargs": {"enable_thinking": true}
        }"#;
        let v = parse_json(raw).expect("valid json");
        assert_eq!(v.get_str("model"), Some("qwen4-35b-a3b"));
        assert_eq!(v.get_bool("stream"), Some(true));
        assert!((v.get_f64("temperature").unwrap() - 0.25).abs() < 1e-9);
        let msgs = v.get_arr("messages").unwrap();
        assert_eq!(msgs.len(), 2);
        assert_eq!(
            extract_openai_content_text(msgs[1].get("content")),
            "Xin chào 🚀"
        );
        assert_eq!(
            extract_openai_stop_seqs(&v),
            vec![
                "END".to_string(),
                "

User:"
                    .to_string()
            ]
        );
        assert_eq!(resolve_openai_reasoning_effort(&v), "low");

        // Streaming <think>...</think> + stop sequence split across partial chunks
        let mut sp = OpenAiDeltaSplitter::new(vec!["STOP".to_string()], true, true);
        let mut r_all = String::new();
        let mut c_all = String::new();
        for piece in [
            "Suy ",
            "luận</th",
            "ink>

Trả lời ",
            "ST",
            "OP thừa",
        ] {
            let (r, c) = sp.push(piece);
            r_all.push_str(&r);
            c_all.push_str(&c);
        }
        let (r, c) = sp.finalize();
        r_all.push_str(&r);
        c_all.push_str(&c);
        assert!(sp.hit_stop);
        assert_eq!(r_all, "Suy luận");
        assert_eq!(c_all, "Trả lời ");
    }
}
