//! Compact streaming `.q4trace` (`Q4TR0001`) collector & layer-indexed reader for self-supervised
//! `ExpertTrajectoryPredictor` training.
//!
//! Stores per-token normalized pre-MoE hidden states `h_l` in per-row `INT8` (`f16` scale + 2048 `i8`
//! = `2,050 B`, cosine `> 0.9999`) alongside exact Top-8 expert IDs and softmax probabilities (`24 B`).
//! Chunk-level offsets let the trainer stream ONE layer `(h_l, top8_{l+1}, top8_{l+2})` at a time
//! using `< 140 MiB` RAM even for 16,384+ multi-domain samples!

use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

use crate::quant_neon::{f32_to_f16, read_f16_le};

use super::super::config::{HIDDEN_SIZE, NUM_EXPERTS, NUM_TRUNK_LAYERS, TOP_K_EXPERTS};

pub const Q4TRACE_MAGIC: &[u8; 8] = b"Q4TR0001";
const HEADER_BYTES: u64 = 32;

/// Compact per-sample routing target (`24` bytes on disk).
#[derive(Clone, Copy, Debug)]
pub struct SampleTop8 {
    pub eids: [u8; TOP_K_EXPERTS],
    pub probs_f16: [u16; TOP_K_EXPERTS],
}

impl Default for SampleTop8 {
    fn default() -> Self {
        Self {
            eids: [0u8; TOP_K_EXPERTS],
            probs_f16: [0u16; TOP_K_EXPERTS],
        }
    }
}

/// Quantizes a 2048-dim FP32 hidden row into symmetric per-row INT8 (`f16` scale + 2048 `i8`).
pub fn quantize_hidden_row_i8(src: &[f32; HIDDEN_SIZE], dst_i8: &mut [i8; HIDDEN_SIZE]) -> u16 {
    let mut amax = 0.0f32;
    for &v in src.iter() {
        let av = v.abs();
        if av > amax {
            amax = av;
        }
    }
    if amax < 1e-12f32 {
        dst_i8.fill(0);
        return 0;
    }
    let scale = amax / 127.0f32;
    let scale_f16 = f32_to_f16(scale);
    let eff_scale = f16_bits_to_f32(scale_f16);
    let inv = if eff_scale > 1e-12f32 {
        1.0f32 / eff_scale
    } else {
        0.0f32
    };
    for (d, &v) in dst_i8.iter_mut().zip(src.iter()) {
        *d = (v * inv).round().clamp(-127.0, 127.0) as i8;
    }
    scale_f16
}

/// Dequantizes a per-row INT8 hidden row back to FP32.
pub fn dequantize_hidden_row_i8(scale_f16: u16, src_i8: &[i8; HIDDEN_SIZE], dst: &mut [f32]) {
    debug_assert_eq!(dst.len(), HIDDEN_SIZE);
    let sc = f16_bits_to_f32(scale_f16);
    for (d, &q) in dst.iter_mut().zip(src_i8.iter()) {
        *d = (q as f32) * sc;
    }
}

#[inline]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let bytes = bits.to_le_bytes();
    read_f16_le(&bytes, 0)
}

/// Streaming `.q4trace` writer attached during `collect-trace` prefill runs.
/// Buffers one chunk (`<= 256` strided samples) per layer in RAM and flushes immediately after Layer 39.
pub struct TraceCollector {
    writer: BufWriter<File>,
    stride: usize,
    max_samples: usize,
    total_samples: usize,
    num_chunks: usize,
    active_doc_id: u32,
    active_chunk_samples: usize,
    // Per-layer staging for the current chunk: `[40]` layers
    cur_h_scales: Vec<Vec<u16>>,
    cur_h_i8: Vec<Vec<i8>>,
    cur_top8: Vec<Vec<SampleTop8>>,
}

impl TraceCollector {
    pub fn create(path: impl AsRef<Path>, stride: usize, max_samples: usize) -> io::Result<Self> {
        let f = File::create(path)?;
        let mut writer = BufWriter::new(f);
        // Reserve 32-byte header (patched on `finish()`).
        writer.write_all(&[0u8; HEADER_BYTES as usize])?;
        Ok(Self {
            writer,
            stride: stride.max(1),
            max_samples,
            total_samples: 0,
            num_chunks: 0,
            active_doc_id: 0,
            active_chunk_samples: 0,
            cur_h_scales: vec![Vec::new(); NUM_TRUNK_LAYERS],
            cur_h_i8: vec![Vec::new(); NUM_TRUNK_LAYERS],
            cur_top8: vec![Vec::new(); NUM_TRUNK_LAYERS],
        })
    }

    #[inline]
    pub fn stride(&self) -> usize {
        self.stride
    }

    #[inline]
    pub fn remaining_budget(&self) -> usize {
        self.max_samples.saturating_sub(self.total_samples)
    }

    #[inline]
    pub fn is_full(&self) -> bool {
        self.total_samples >= self.max_samples
    }

    #[inline]
    pub fn total_samples(&self) -> usize {
        self.total_samples
    }

    #[inline]
    pub fn num_chunks(&self) -> usize {
        self.num_chunks
    }

    /// Starts a new chunk for document `doc_id` with `n_batch` tokens; returns how many strided samples will be recorded.
    pub fn begin_chunk(&mut self, doc_id: u32, n_batch: usize) -> usize {
        let rem = self.remaining_budget();
        let planned = n_batch.div_ceil(self.stride).min(rem);
        self.active_doc_id = doc_id;
        self.active_chunk_samples = planned;
        for l in 0..NUM_TRUNK_LAYERS {
            self.cur_h_scales[l].clear();
            self.cur_h_i8[l].clear();
            self.cur_top8[l].clear();
        }
        planned
    }

    /// Records Layer `il`'s strided pre-MoE normalized `cur_half` (`f16` rows in `macro_act`) and Top-8 routing.
    pub fn record_layer_from_f16(
        &mut self,
        il: usize,
        cur_half_u16: &[u16],
        tok_top8: &[[(u16, f32); TOP_K_EXPERTS]],
    ) {
        if self.active_chunk_samples == 0 || il >= NUM_TRUNK_LAYERS {
            return;
        }
        let n_take = self.active_chunk_samples;
        let stride = self.stride;
        self.cur_h_scales[il].reserve(n_take);
        self.cur_h_i8[il].reserve(n_take * HIDDEN_SIZE);
        self.cur_top8[il].reserve(n_take);

        let mut h_f32 = [0.0f32; HIDDEN_SIZE];
        let mut h_i8 = [0i8; HIDDEN_SIZE];
        for s_idx in 0..n_take {
            let tok = s_idx * stride;
            if tok >= tok_top8.len() {
                break;
            }
            let h_src = &cur_half_u16[tok * HIDDEN_SIZE..(tok + 1) * HIDDEN_SIZE];
            for (d, &hb) in h_f32.iter_mut().zip(h_src.iter()) {
                *d = f16_bits_to_f32(hb);
            }
            let sc = quantize_hidden_row_i8(&h_f32, &mut h_i8);
            self.cur_h_scales[il].push(sc);
            self.cur_h_i8[il].extend_from_slice(&h_i8);

            let mut sample = SampleTop8::default();
            for (k, &(eid, prob)) in tok_top8[tok].iter().enumerate() {
                sample.eids[k] = if eid < NUM_EXPERTS as u16 {
                    eid as u8
                } else {
                    0
                };
                sample.probs_f16[k] = f32_to_f16(prob);
            }
            self.cur_top8[il].push(sample);
        }
    }

    /// Variant for non-`Zone2ActiveTiled` macro-prefill paths where only raw `router_logits` are available.
    pub fn record_layer_from_f16_and_logits(
        &mut self,
        il: usize,
        cur_half_u16: &[u16],
        router_logits: &[f32],
        n_batch: usize,
    ) {
        if self.active_chunk_samples == 0 || il >= NUM_TRUNK_LAYERS {
            return;
        }
        let n_take = self.active_chunk_samples;
        let stride = self.stride;
        self.cur_h_scales[il].reserve(n_take);
        self.cur_h_i8[il].reserve(n_take * HIDDEN_SIZE);
        self.cur_top8[il].reserve(n_take);

        let mut h_f32 = [0.0f32; HIDDEN_SIZE];
        let mut h_i8 = [0i8; HIDDEN_SIZE];
        for s_idx in 0..n_take {
            let tok = s_idx * stride;
            if tok >= n_batch {
                break;
            }
            let h_src = &cur_half_u16[tok * HIDDEN_SIZE..(tok + 1) * HIDDEN_SIZE];
            for (d, &hb) in h_f32.iter_mut().zip(h_src.iter()) {
                *d = f16_bits_to_f32(hb);
            }
            let sc = quantize_hidden_row_i8(&h_f32, &mut h_i8);
            self.cur_h_scales[il].push(sc);
            self.cur_h_i8[il].extend_from_slice(&h_i8);

            let row = &router_logits[tok * NUM_EXPERTS..(tok + 1) * NUM_EXPERTS];
            let mut top_e = [0u16; TOP_K_EXPERTS];
            let mut top_v = [f32::NEG_INFINITY; TOP_K_EXPERTS];
            for (eid, &v) in row.iter().enumerate() {
                if v > top_v[TOP_K_EXPERTS - 1] {
                    let mut p = TOP_K_EXPERTS - 1;
                    while p > 0 && v > top_v[p - 1] {
                        top_v[p] = top_v[p - 1];
                        top_e[p] = top_e[p - 1];
                        p -= 1;
                    }
                    top_v[p] = v;
                    top_e[p] = eid as u16;
                }
            }
            let max_v = top_v[0];
            let mut sum = 0.0f32;
            let mut probs = [0.0f32; TOP_K_EXPERTS];
            for k in 0..TOP_K_EXPERTS {
                probs[k] = (top_v[k] - max_v).exp();
                sum += probs[k];
            }
            let inv = 1.0f32 / sum.max(1e-20);
            let mut sample = SampleTop8::default();
            for k in 0..TOP_K_EXPERTS {
                sample.eids[k] = top_e[k] as u8;
                sample.probs_f16[k] = f32_to_f16(probs[k] * inv);
            }
            self.cur_top8[il].push(sample);
        }
    }

    /// Flushes all 40 layers of the active chunk to disk cleanly.
    pub fn end_chunk(&mut self) -> io::Result<()> {
        let n = self.cur_h_scales[0].len();
        if n == 0 {
            self.active_chunk_samples = 0;
            return Ok(());
        }
        for l in 0..NUM_TRUNK_LAYERS {
            if self.cur_h_scales[l].len() != n {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "TraceCollector layer {l} sample count mismatch ({} != {n})",
                        self.cur_h_scales[l].len()
                    ),
                ));
            }
        }
        let per_layer_bytes =
            (n as u64) * ((2 + HIDDEN_SIZE + TOP_K_EXPERTS + TOP_K_EXPERTS * 2) as u64);
        let chunk_payload_bytes = per_layer_bytes * (NUM_TRUNK_LAYERS as u64);
        self.writer.write_all(&(n as u32).to_le_bytes())?;
        self.writer.write_all(&self.active_doc_id.to_le_bytes())?;
        self.writer.write_all(&chunk_payload_bytes.to_le_bytes())?;

        for l in 0..NUM_TRUNK_LAYERS {
            for &sc in &self.cur_h_scales[l] {
                self.writer.write_all(&sc.to_le_bytes())?;
            }
            // SAFETY: `i8` and `u8` have identical size (`1`) and alignment (`1`).
            let i8_bytes: &[u8] = unsafe {
                core::slice::from_raw_parts(
                    self.cur_h_i8[l].as_ptr() as *const u8,
                    self.cur_h_i8[l].len(),
                )
            };
            self.writer.write_all(i8_bytes)?;
            for s in &self.cur_top8[l] {
                self.writer.write_all(&s.eids)?;
                for &p in &s.probs_f16 {
                    self.writer.write_all(&p.to_le_bytes())?;
                }
            }
        }
        self.total_samples += n;
        self.num_chunks += 1;
        self.active_chunk_samples = 0;
        Ok(())
    }

    /// Patches the 32-byte `.q4trace` header with final `total_samples` and `num_chunks`.
    pub fn finish(mut self) -> io::Result<(usize, usize)> {
        self.writer.flush()?;
        let mut f = self.writer.into_inner().map_err(|e| e.into_error())?;
        f.seek(SeekFrom::Start(0))?;
        f.write_all(Q4TRACE_MAGIC)?;
        f.write_all(&(NUM_TRUNK_LAYERS as u32).to_le_bytes())?;
        f.write_all(&(HIDDEN_SIZE as u32).to_le_bytes())?;
        f.write_all(&(NUM_EXPERTS as u32).to_le_bytes())?;
        f.write_all(&(self.total_samples as u32).to_le_bytes())?;
        f.write_all(&(self.num_chunks as u32).to_le_bytes())?;
        f.write_all(&0u32.to_le_bytes())?;
        f.flush()?;
        Ok((self.total_samples, self.num_chunks))
    }
}

/// Chunk metadata index for O(1) random-access reading of any single layer across the `.q4trace` file.
#[derive(Clone, Copy, Debug)]
pub struct TraceChunkMeta {
    pub samples: usize,
    pub doc_id: u32,
    pub payload_offset: u64,
    pub per_layer_bytes: u64,
}

/// Indexed `.q4trace` reader that loads only ONE layer's `(X_l, Y_{l+1}, Y_{l+2})` into RAM at a time.
pub struct TraceReader {
    file: BufReader<File>,
    pub num_layers: usize,
    pub hidden_size: usize,
    pub num_experts: usize,
    pub total_samples: usize,
    pub chunks: Vec<TraceChunkMeta>,
}

impl TraceReader {
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        let f = File::open(path.as_ref())?;
        let mut r = BufReader::new(f);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != Q4TRACE_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Invalid .q4trace magic in {}", path.as_ref().display()),
            ));
        }
        let num_layers = read_u32(&mut r)? as usize;
        let hidden_size = read_u32(&mut r)? as usize;
        let num_experts = read_u32(&mut r)? as usize;
        let total_samples = read_u32(&mut r)? as usize;
        let num_chunks = read_u32(&mut r)? as usize;
        let _reserved = read_u32(&mut r)?;

        let mut chunks = Vec::with_capacity(num_chunks);
        let mut pos = HEADER_BYTES;
        for _ in 0..num_chunks {
            r.seek(SeekFrom::Start(pos))?;
            let samples = read_u32(&mut r)? as usize;
            let doc_id = read_u32(&mut r)?;
            let payload_bytes = read_u64(&mut r)?;
            let payload_offset = pos + 16;
            let per_layer_bytes = payload_bytes / (num_layers.max(1) as u64);
            chunks.push(TraceChunkMeta {
                samples,
                doc_id,
                payload_offset,
                per_layer_bytes,
            });
            pos = payload_offset + payload_bytes;
        }

        Ok(Self {
            file: r,
            num_layers,
            hidden_size,
            num_experts,
            total_samples,
            chunks,
        })
    }

    /// Loads FP32 hidden states `X_l` (`[N, 2048]`) for Layer `layer_idx` across the specified chunk indices.
    pub fn load_layer_hidden_f32(
        &mut self,
        layer_idx: usize,
        chunk_indices: &[usize],
    ) -> io::Result<Vec<f32>> {
        let total_n: usize = chunk_indices
            .iter()
            .map(|&ci| self.chunks[ci].samples)
            .sum();
        let mut out = vec![0.0f32; total_n * HIDDEN_SIZE];
        let mut row_cursor = 0usize;
        let mut raw_i8 = vec![0u8; HIDDEN_SIZE];
        let mut i8_row = [0i8; HIDDEN_SIZE];

        for &ci in chunk_indices {
            let cm = self.chunks[ci];
            let layer_off = cm.payload_offset + (layer_idx as u64) * cm.per_layer_bytes;
            self.file.seek(SeekFrom::Start(layer_off))?;
            let mut scales_raw = vec![0u8; cm.samples * 2];
            self.file.read_exact(&mut scales_raw)?;
            for s in 0..cm.samples {
                let sc_bits = u16::from_le_bytes([scales_raw[2 * s], scales_raw[2 * s + 1]]);
                self.file.read_exact(&mut raw_i8)?;
                for (d, &b) in i8_row.iter_mut().zip(raw_i8.iter()) {
                    *d = b as i8;
                }
                dequantize_hidden_row_i8(
                    sc_bits,
                    &i8_row,
                    &mut out[row_cursor * HIDDEN_SIZE..(row_cursor + 1) * HIDDEN_SIZE],
                );
                row_cursor += 1;
            }
        }
        Ok(out)
    }

    /// Loads ONLY the compact Top-8 routing targets (`24 B/sample`) for Layer `layer_idx` across `chunk_indices`.
    pub fn load_layer_top8(
        &mut self,
        layer_idx: usize,
        chunk_indices: &[usize],
    ) -> io::Result<Vec<SampleTop8>> {
        let total_n: usize = chunk_indices
            .iter()
            .map(|&ci| self.chunks[ci].samples)
            .sum();
        let mut out = Vec::with_capacity(total_n);
        let mut rec_buf = [0u8; TOP_K_EXPERTS + TOP_K_EXPERTS * 2];

        for &ci in chunk_indices {
            let cm = self.chunks[ci];
            let layer_off = cm.payload_offset + (layer_idx as u64) * cm.per_layer_bytes;
            let top8_off = layer_off + (cm.samples as u64) * ((2 + HIDDEN_SIZE) as u64);
            self.file.seek(SeekFrom::Start(top8_off))?;
            for _ in 0..cm.samples {
                self.file.read_exact(&mut rec_buf)?;
                let mut sample = SampleTop8::default();
                sample.eids.copy_from_slice(&rec_buf[..TOP_K_EXPERTS]);
                for k in 0..TOP_K_EXPERTS {
                    let o = TOP_K_EXPERTS + 2 * k;
                    sample.probs_f16[k] = u16::from_le_bytes([rec_buf[o], rec_buf[o + 1]]);
                }
                out.push(sample);
            }
        }
        Ok(out)
    }
}

fn read_u32(r: &mut impl Read) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64(r: &mut impl Read) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

/// Recursively discovers text/code source files from user-provided corpus paths,
/// strictly excluding held-out benchmark evaluation files (`humaneval`, `mbpp`, `vi_systems_bench`).
fn discover_corpus_files(inputs: &[std::path::PathBuf]) -> Vec<std::path::PathBuf> {
    const ALLOWED_EXTS: &[&str] = &[
        "rs", "metal", "h", "c", "m", "md", "txt", "py", "jsonl", "json", "toml", "swift",
    ];
    const EXCLUDED_SUBSTRINGS: &[&str] = &["humaneval", "mbpp", "vi_systems_bench", "gsm8k"];

    let mut out = Vec::new();
    let mut stack: Vec<std::path::PathBuf> = inputs.to_vec();
    while let Some(p) = stack.pop() {
        let lower_name = p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if EXCLUDED_SUBSTRINGS.iter().any(|ex| lower_name.contains(ex)) {
            continue;
        }
        if p.is_dir() {
            if let Ok(rd) = std::fs::read_dir(&p) {
                let mut entries: Vec<_> = rd.filter_map(|e| e.ok()).map(|e| e.path()).collect();
                entries.sort();
                for child in entries.into_iter().rev() {
                    stack.push(child);
                }
            }
        } else if p.is_file() {
            let ext = p
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if ALLOWED_EXTS.contains(&ext.as_str()) {
                out.push(p);
            }
        }
    }
    out
}

/// Runs self-supervised trace collection over a multi-domain corpus using Macro Prefill (`Exact Top-8`)
/// and writes a compact `.q4trace` file for `train-predictor`.
#[allow(clippy::too_many_arguments)]
pub fn run_collect_trace_corpus(
    shard1_path: &Path,
    shard2_path: &Path,
    q4exp_path: &Path,
    tiktoken_path: &Path,
    corpus_paths: &[std::path::PathBuf],
    out_trace_path: &Path,
    max_samples: usize,
    stride: usize,
    ram_spec: crate::memory_budget::RamBudgetSpec,
    ram_overrides: crate::memory_budget::RamOverrides,
) -> io::Result<(usize, usize)> {
    use std::time::Instant;
    let t0 = Instant::now();
    let files = discover_corpus_files(corpus_paths);
    if files.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            "No valid corpus files found in --corpus paths",
        ));
    }

    let mut engine = super::super::Qwen4RealEngine::load_with_budget(
        shard1_path,
        shard2_path,
        q4exp_path,
        tiktoken_path,
        ram_spec,
        ram_overrides,
    )?;
    engine.prefill_mode = super::super::config::PrefillMode::Normal;
    engine.trace_collector = Some(TraceCollector::create(out_trace_path, stride, max_samples)?);

    println!(
        "  [Trace Collect] Discovered {} clean corpus files (held-out benchmarks excluded) | target={} samples (stride={})",
        files.len(),
        max_samples,
        stride.max(1),
    );

    let mut doc_id = 0u32;
    let mut total_raw_tokens = 0usize;
    let max_doc_tokens = 2048usize;
    // Cap per-file raw tokens so every domain file in `--corpus` gets balanced representation!
    let target_raw_total = max_samples.saturating_mul(stride.max(1));
    let per_file_token_cap =
        ((target_raw_total * 3) / (files.len().max(1) * 2)).max(max_doc_tokens);

    for file_path in &files {
        if engine
            .trace_collector
            .as_ref()
            .map(|tc| tc.is_full())
            .unwrap_or(true)
        {
            break;
        }
        let Ok(mut text) = std::fs::read_to_string(file_path) else {
            continue;
        };
        if text.trim().len() < 128 {
            continue;
        }
        // For WikiText2 test file, strictly cap to the first 70% so the tail stays completely unseen!
        if file_path
            .file_name()
            .and_then(|s| s.to_str())
            .map(|n| n.contains("wikitext"))
            .unwrap_or(false)
        {
            let cut = (text.len() * 7) / 10;
            let safe_cut = text.floor_char_boundary(cut);
            text.truncate(safe_cut);
        }

        let tokens = engine.tokenizer.encode_ordinary(&text);
        if tokens.len() < 64 {
            continue;
        }
        let capped_tokens = &tokens[..tokens.len().min(per_file_token_cap)];
        // Process in <= 2048-token windows so `CompactActiveTiled` macro-prefill runs at peak throughput.
        for window in capped_tokens.chunks(max_doc_tokens) {
            if window.len() < 64 {
                continue;
            }
            if engine
                .trace_collector
                .as_ref()
                .map(|tc| tc.is_full())
                .unwrap_or(true)
            {
                break;
            }
            engine.reset_state();
            engine.trace_active_doc_id = doc_id;
            let _ = engine.prefill_prompt_metal(window, TOP_K_EXPERTS, false);
            total_raw_tokens += window.len();
            doc_id += 1;

            if let Some(ref tc) = engine.trace_collector {
                if doc_id.is_multiple_of(4) || tc.is_full() {
                    println!(
                        "  [Trace Collect] doc #{:03} ({}) | samples={}/{} ({} chunks) | raw_toks={} | {:.1}s ({:.1} tok/s)",
                        doc_id,
                        file_path
                            .file_name()
                            .and_then(|s| s.to_str())
                            .unwrap_or("?"),
                        tc.total_samples(),
                        max_samples,
                        tc.num_chunks(),
                        total_raw_tokens,
                        t0.elapsed().as_secs_f64(),
                        total_raw_tokens as f64 / t0.elapsed().as_secs_f64().max(1e-3),
                    );
                }
            }
        }
    }

    let tc = engine
        .trace_collector
        .take()
        .expect("TraceCollector missing");
    let (tot_samples, n_chunks) = tc.finish()?;
    let bytes_on_disk = std::fs::metadata(out_trace_path)
        .map(|m| m.len())
        .unwrap_or(0);
    println!(
        "  [Trace Done]    Saved `{}`: {} samples across {} chunks ({:.1} MiB) in {:.1}s!",
        out_trace_path.display(),
        tot_samples,
        n_chunks,
        bytes_on_disk as f64 / (1024.0 * 1024.0),
        t0.elapsed().as_secs_f64(),
    );
    Ok((tot_samples, n_chunks))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_trace_int8_roundtrip_cosine_and_io() {
        let mut h = [0.0f32; HIDDEN_SIZE];
        for (i, v) in h.iter_mut().enumerate() {
            *v = ((i as f32) * 0.031).sin() * 1.7 + ((i as f32) * 0.11).cos() * 0.4;
        }
        let mut q = [0i8; HIDDEN_SIZE];
        let sc = quantize_hidden_row_i8(&h, &mut q);
        let mut rec = [0.0f32; HIDDEN_SIZE];
        dequantize_hidden_row_i8(sc, &q, &mut rec);
        let mut dot = 0.0f64;
        let mut n1 = 0.0f64;
        let mut n2 = 0.0f64;
        for i in 0..HIDDEN_SIZE {
            dot += (h[i] as f64) * (rec[i] as f64);
            n1 += (h[i] as f64) * (h[i] as f64);
            n2 += (rec[i] as f64) * (rec[i] as f64);
        }
        let cos = dot / (n1.sqrt() * n2.sqrt());
        assert!(
            cos > 0.9999,
            "INT8 hidden roundtrip cosine too low: {cos:.6}"
        );

        // Verify full chunk write + layer-indexed read roundtrip.
        let tmp = std::env::temp_dir().join("qwen4_test_trace_roundtrip.q4trace");
        let mut col = TraceCollector::create(&tmp, 2, 16).expect("create trace");
        let planned = col.begin_chunk(7, 4);
        assert_eq!(planned, 2);
        let h_f16: Vec<u16> = (0..4 * HIDDEN_SIZE)
            .map(|i| f32_to_f16(((i as f32) * 0.01).sin()))
            .collect();
        let top8 = vec![[(3u16, 0.4f32); TOP_K_EXPERTS]; 4];
        for l in 0..NUM_TRUNK_LAYERS {
            col.record_layer_from_f16(l, &h_f16, &top8);
        }
        col.end_chunk().expect("end chunk");
        let (tot, n_ch) = col.finish().expect("finish trace");
        assert_eq!((tot, n_ch), (2, 1));

        let mut reader = TraceReader::open(&tmp).expect("open trace");
        assert_eq!(reader.total_samples, 2);
        assert_eq!(reader.chunks.len(), 1);
        assert_eq!(reader.chunks[0].doc_id, 7);
        let x5 = reader.load_layer_hidden_f32(5, &[0]).expect("load X5");
        let y6 = reader.load_layer_top8(6, &[0]).expect("load Y6");
        assert_eq!(x5.len(), 2 * HIDDEN_SIZE);
        assert_eq!(y6.len(), 2);
        assert_eq!(y6[0].eids[0], 3);
        let _ = std::fs::remove_file(&tmp);
    }
}
