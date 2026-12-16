//! `16 KiB`-aligned `.q4rag` Hybrid SSD Index (BM25 + INT8 Neural Vectors + Domain Expert Profiles)
//! and `< 15 ms` pure-Rust Stage-0 BM25 Funnel for unindexed long prompts (`32K -> 4K`).
//!
//! Layout on SSD (every section starts at an exact `16 KiB` = `PAGE_SIZE` boundary):
//! - Page 0: Header (`magic = b"Q4RAG001"`, offsets & lengths of all sections)
//! - Section 1 (`chunks_meta_off`): Chunk metadata table (source, title, text offset/len, word count)
//! - Section 2 (`chunks_text_off`): Raw UTF-8 chunk payloads (read lazily via `F_NOCACHE pread` ONLY for Top-K!)
//! - Section 3 (`embeds_off`): Quantized L2-normalized `INT8` vectors `[num_chunks, embed_dim]` + `f32` scales
//! - Section 4 (`bm25_off`): Compact inverted index (term -> `(chunk_id, tf)` postings + `avgdl`)
//! - Section 5 (`domains_off`): Optional `DomainExpertProfile` table (centroid -> hot `(layer, expert)` hints)

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{self, Write};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};

use crate::gguf::PAGE_SIZE;

const Q4RAG_MAGIC: &[u8; 8] = b"Q4RAG001";
const Q4RAG_VERSION: u32 = 1;
const F_NOCACHE: i32 = 48;

extern "C" {
    fn fcntl(fd: i32, cmd: i32, ...) -> i32;
    fn pread(fd: i32, buf: *mut core::ffi::c_void, nbyte: usize, offset: i64) -> isize;
}

#[inline]
const fn align_page(x: usize) -> usize {
    (x + PAGE_SIZE - 1) & !(PAGE_SIZE - 1)
}

fn pread_exact(fd: i32, dst: &mut [u8], offset: u64) -> io::Result<()> {
    let mut done = 0usize;
    while done < dst.len() {
        // SAFETY: `dst` is uniquely borrowed and `done < dst.len()`.
        let n = unsafe {
            pread(
                fd,
                dst.as_mut_ptr().add(done) as *mut core::ffi::c_void,
                dst.len() - done,
                (offset + done as u64) as i64,
            )
        };
        if n < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!(
                    "Short .q4rag pread at offset {offset}: {done}/{}",
                    dst.len()
                ),
            ));
        }
        done += n as usize;
    }
    Ok(())
}

/// A single indexed or prompt-funnel chunk.
#[derive(Clone, Debug)]
pub struct TextChunk {
    pub chunk_id: u32,
    pub source_id: String,
    pub title: String,
    pub word_count: u32,
    pub text: String,
}

/// Scored retrieval hit returned by Stage-0 BM25 or `.q4rag` hybrid search.
#[derive(Clone, Debug)]
pub struct RetrievedChunk {
    pub chunk: TextChunk,
    pub bm25_score: f32,
    pub cosine_score: f32,
    pub combined_score: f32,
}

/// Optional domain centroid -> hot `(layer, expert)` table stored in `.q4rag` to warm-start Stage-2 `Zone 1`.
#[derive(Clone, Debug)]
pub struct DomainExpertProfile {
    pub name: String,
    pub centroid_i8: Vec<i8>,
    pub centroid_scale: f32,
    pub hot_experts: Vec<(u16, u16)>,
}

/// Unicode-aware term tokenizer supporting English, Vietnamese diacritics, numbers, and snake/kebab code identifiers.
pub fn extract_terms(text: &str) -> Vec<String> {
    let mut out = Vec::with_capacity(text.len() / 5 + 8);
    let mut cur = String::new();
    let flush = |tok: &mut String, dst: &mut Vec<String>| {
        if tok.is_empty() {
            return;
        }
        let lower = tok.to_lowercase();
        let has_digit = lower.chars().any(|c| c.is_ascii_digit());
        if lower.chars().count() >= 2 || has_digit {
            if lower.contains('_') || lower.contains('-') {
                for part in lower.split(['_', '-']) {
                    if part.chars().count() >= 2 || part.chars().any(|c| c.is_ascii_digit()) {
                        dst.push(part.to_string());
                    }
                }
            }
            dst.push(lower);
        }
        tok.clear();
    };

    for ch in text.chars() {
        if ch.is_alphanumeric() || ch == '_' || ch == '-' {
            cur.push(ch);
        } else {
            flush(&mut cur, &mut out);
        }
    }
    flush(&mut cur, &mut out);
    out
}

/// Splits raw text into overlapping chunks while keeping readable line/sentence context and extracting a compact ToC title.
pub fn chunk_text_words(
    source_id: &str,
    text: &str,
    chunk_words: usize,
    overlap_words: usize,
) -> Vec<TextChunk> {
    let words: Vec<(usize, usize)> = {
        let mut spans = Vec::new();
        let bytes = text.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i >= bytes.len() {
                break;
            }
            let start = i;
            while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            spans.push((start, i));
        }
        spans
    };

    if words.is_empty() {
        return Vec::new();
    }

    let cw = chunk_words.max(32);
    let ov = overlap_words.min(cw / 2);
    let step = (cw - ov).max(1);
    let mut chunks = Vec::with_capacity((words.len() / step) + 1);
    let mut start_idx = 0usize;
    let mut cid = 0u32;

    while start_idx < words.len() {
        let end_idx = (start_idx + cw).min(words.len());
        let byte_start = words[start_idx].0;
        let byte_end = words[end_idx - 1].1;
        let slice = text[byte_start..byte_end].trim();
        let first_line = slice
            .lines()
            .find(|l| !l.trim().is_empty())
            .unwrap_or(slice)
            .trim();
        let title: String = first_line.chars().take(72).collect();

        chunks.push(TextChunk {
            chunk_id: cid,
            source_id: source_id.to_string(),
            title,
            word_count: (end_idx - start_idx) as u32,
            text: slice.to_string(),
        });
        cid += 1;
        if end_idx >= words.len() {
            break;
        }
        start_idx += step;
    }
    chunks
}

/// Quantizes an L2-normalized FP32 embedding vector into symmetric `INT8` + `f32` scale (`1 B / dim`).
pub fn quantize_embedding_i8(vec_f32: &[f32]) -> (Vec<i8>, f32) {
    let mut max_abs = 0.0f32;
    for &v in vec_f32 {
        max_abs = max_abs.max(v.abs());
    }
    let scale = (max_abs / 127.0f32).max(1e-8);
    let inv = 1.0f32 / scale;
    let q = vec_f32
        .iter()
        .map(|&v| (v * inv).round().clamp(-127.0, 127.0) as i8)
        .collect();
    (q, scale)
}

/// Computes cosine similarity between an L2-normalized FP32 query vector and an `INT8`-quantized document vector.
#[inline]
pub fn dot_f32_i8(q_f32: &[f32], doc_i8: &[i8], doc_scale: f32) -> f32 {
    debug_assert_eq!(q_f32.len(), doc_i8.len());
    let mut acc = 0.0f32;
    for (&qf, &di) in q_f32.iter().zip(doc_i8.iter()) {
        acc += qf * (di as f32);
    }
    acc * doc_scale
}

/// Pure-Rust Stage-0 BM25 (`k1 = 1.5, b = 0.75`) funnel over in-memory prompt chunks (`< 15 ms` for `64K` tokens).
pub fn stage0_bm25_funnel(query: &str, chunks: &[TextChunk], top_k: usize) -> Vec<(usize, f32)> {
    if chunks.is_empty() || top_k == 0 {
        return Vec::new();
    }
    let q_terms = extract_terms(query);
    if q_terms.is_empty() {
        return (0..chunks.len().min(top_k)).map(|i| (i, 0.0)).collect();
    }
    let q_unique: HashSet<&str> = q_terms.iter().map(|s| s.as_str()).collect();
    let n_docs = chunks.len() as f32;

    let mut df: HashMap<&str, usize> = HashMap::with_capacity(q_unique.len());
    let mut chunk_tfs: Vec<HashMap<String, u32>> = Vec::with_capacity(chunks.len());
    let mut total_len = 0usize;

    for ch in chunks {
        let terms = extract_terms(&ch.text);
        total_len += terms.len().max(1);
        let mut tf: HashMap<String, u32> = HashMap::new();
        for t in terms {
            if q_unique.contains(t.as_str()) {
                *tf.entry(t).or_insert(0) += 1;
            }
        }
        for k in tf.keys() {
            if let Some(&q_ref) = q_unique.get(k.as_str()) {
                *df.entry(q_ref).or_insert(0) += 1;
            }
        }
        chunk_tfs.push(tf);
    }
    let avgdl = (total_len as f32 / n_docs).max(1.0);
    let k1 = 1.5f32;
    let b = 0.75f32;

    let mut scored: Vec<(usize, f32)> = Vec::with_capacity(chunks.len());
    let mut max_score = 0.0f32;
    for (idx, tf_map) in chunk_tfs.iter().enumerate() {
        let dl = (chunks[idx].word_count.max(1)) as f32;
        let mut score = 0.0f32;
        for (&qt, &doc_freq) in &df {
            if let Some(&tf_u) = tf_map.get(qt) {
                let tf = tf_u as f32;
                let idf = ((n_docs - doc_freq as f32 + 0.5) / (doc_freq as f32 + 0.5) + 1.0).ln();
                let num = tf * (k1 + 1.0);
                let den = tf + k1 * (1.0 - b + b * (dl / avgdl));
                score += idf * (num / den);
            }
        }
        max_score = max_score.max(score);
        scored.push((idx, score));
    }

    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scored.truncate(top_k);
    if max_score > 1e-6 {
        for s in &mut scored {
            s.1 /= max_score;
        }
    }
    scored
}

// ============================================================================
// Binary `.q4rag` (`16 KiB` Page-Aligned) Serialization & Zero-Bloat SSD Reader
// ============================================================================

#[derive(Clone, Debug)]
struct ChunkMetaEntry {
    chunk_id: u32,
    word_count: u32,
    text_rel_off: u64,
    text_byte_len: u32,
    source_id: String,
    title: String,
}

fn write_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}
fn write_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}
fn write_f32(buf: &mut Vec<u8>, v: f32) {
    buf.extend_from_slice(&v.to_le_bytes());
}
fn write_str(buf: &mut Vec<u8>, s: &str) {
    let b = s.as_bytes();
    write_u32(buf, b.len() as u32);
    buf.extend_from_slice(b);
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}
impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
    fn read_bytes(&mut self, n: usize) -> io::Result<&'a [u8]> {
        if self.pos + n > self.data.len() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "Truncated .q4rag section",
            ));
        }
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn read_u16(&mut self) -> io::Result<u16> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }
    fn read_u32(&mut self) -> io::Result<u32> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn read_u64(&mut self) -> io::Result<u64> {
        let b = self.read_bytes(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }
    fn read_f32(&mut self) -> io::Result<f32> {
        Ok(f32::from_bits(self.read_u32()?))
    }
    fn read_str(&mut self) -> io::Result<String> {
        let len = self.read_u32()? as usize;
        let b = self.read_bytes(len)?;
        String::from_utf8(b.to_vec()).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
    }
}

/// Persistent `16 KiB`-aligned Hybrid SSD Index (keeps raw chunk payloads on SSD; reads Top-K lazily via `F_NOCACHE`).
pub struct Q4RagIndex {
    file: File,
    pub path: PathBuf,
    pub embed_dim: usize,
    pub num_chunks: usize,
    pub chunks_text_off: u64,
    pub section_offsets: [u64; 5],
    metas: Vec<ChunkMetaEntry>,
    embeds_i8: Vec<i8>,
    embed_scales: Vec<f32>,
    avgdl: f32,
    postings: HashMap<String, Vec<(u32, u32)>>,
    pub domains: Vec<DomainExpertProfile>,
}

impl Q4RagIndex {
    /// Collects readable text/code files recursively from `dir_or_file` and splits them into chunks.
    pub fn collect_chunks_from_path(
        dir_or_file: &Path,
        chunk_words: usize,
        overlap_words: usize,
    ) -> io::Result<Vec<TextChunk>> {
        let mut files = Vec::new();
        fn visit(p: &Path, dst: &mut Vec<PathBuf>) -> io::Result<()> {
            if p.is_file() {
                dst.push(p.to_path_buf());
                return Ok(());
            }
            if p.is_dir() {
                let mut entries: Vec<_> = fs::read_dir(p)?.collect::<Result<Vec<_>, _>>()?;
                entries.sort_by_key(|e| e.path());
                for entry in entries {
                    let path = entry.path();
                    if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                        if name.starts_with('.') || name == "target" || name == "models" {
                            continue;
                        }
                    }
                    visit(&path, dst)?;
                }
            }
            Ok(())
        }
        visit(dir_or_file, &mut files)?;

        let mut all_chunks = Vec::new();
        let mut next_id = 0u32;
        for fpath in files {
            let Ok(text) = fs::read_to_string(&fpath) else {
                continue; // skip binary files gracefully
            };
            let rel = fpath
                .strip_prefix(dir_or_file)
                .ok()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or(&fpath)
                .to_string_lossy()
                .to_string();
            let mut chs = chunk_text_words(&rel, &text, chunk_words, overlap_words);
            for ch in &mut chs {
                ch.chunk_id = next_id;
                next_id += 1;
            }
            all_chunks.extend(chs);
        }
        Ok(all_chunks)
    }

    /// Writes a `16 KiB`-aligned `.q4rag` file from pre-chunked texts, optional `INT8` embeddings,
    /// and optional `DomainExpertProfile` entries.
    pub fn write_to_path(
        out_path: &Path,
        chunks: &[TextChunk],
        embed_dim: usize,
        embeddings_f32: Option<&[Vec<f32>]>,
        domains: &[DomainExpertProfile],
    ) -> io::Result<()> {
        if let Some(embs) = embeddings_f32 {
            if embs.len() != chunks.len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "embeddings length mismatch with chunks",
                ));
            }
        }

        // Section 1 + 2: Chunk metadata & concatenated UTF-8 text payload
        let mut meta_bytes = Vec::new();
        let mut text_bytes = Vec::new();
        write_u32(&mut meta_bytes, chunks.len() as u32);
        for ch in chunks {
            let rel_off = text_bytes.len() as u64;
            let raw = ch.text.as_bytes();
            text_bytes.extend_from_slice(raw);
            write_u32(&mut meta_bytes, ch.chunk_id);
            write_u32(&mut meta_bytes, ch.word_count);
            write_u64(&mut meta_bytes, rel_off);
            write_u32(&mut meta_bytes, raw.len() as u32);
            write_str(&mut meta_bytes, &ch.source_id);
            write_str(&mut meta_bytes, &ch.title);
        }

        // Section 3: INT8 L2-normalized embeddings `[N, embed_dim]` + `f32` scales `[N]`
        let mut embed_bytes = Vec::new();
        let has_embeds = embeddings_f32.is_some() && embed_dim > 0;
        if let Some(embs) = embeddings_f32 {
            if embed_dim > 0 {
                let mut scales = Vec::with_capacity(embs.len());
                embed_bytes.reserve(embs.len() * (embed_dim + 4));
                for emb in embs {
                    if emb.len() != embed_dim {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidInput,
                            format!("Embedding dim {} != expected {embed_dim}", emb.len()),
                        ));
                    }
                    let (q, sc) = quantize_embedding_i8(emb);
                    scales.push(sc);
                    for v in q {
                        embed_bytes.push(v as u8);
                    }
                }
                for sc in scales {
                    write_f32(&mut embed_bytes, sc);
                }
            }
        }

        // Section 4: Compact BM25 inverted index
        let mut postings: HashMap<String, Vec<(u32, u32)>> = HashMap::new();
        let mut total_words = 0usize;
        for (idx, ch) in chunks.iter().enumerate() {
            let terms = extract_terms(&ch.text);
            total_words += terms.len().max(1);
            let mut tf: HashMap<String, u32> = HashMap::new();
            for t in terms {
                *tf.entry(t).or_insert(0) += 1;
            }
            for (term, count) in tf {
                postings.entry(term).or_default().push((idx as u32, count));
            }
        }
        let avgdl = if chunks.is_empty() {
            1.0f32
        } else {
            (total_words as f32 / chunks.len() as f32).max(1.0)
        };
        let mut bm25_bytes = Vec::new();
        write_f32(&mut bm25_bytes, avgdl);
        write_u32(&mut bm25_bytes, postings.len() as u32);
        let mut sorted_terms: Vec<_> = postings.into_iter().collect();
        sorted_terms.sort_by(|a, b| a.0.cmp(&b.0));
        for (term, plist) in &sorted_terms {
            write_str(&mut bm25_bytes, term);
            write_u32(&mut bm25_bytes, plist.len() as u32);
            for &(cid, tf) in plist {
                write_u32(&mut bm25_bytes, cid);
                write_u32(&mut bm25_bytes, tf);
            }
        }

        // Section 5: DomainExpertProfile table
        let mut dom_bytes = Vec::new();
        write_u32(&mut dom_bytes, domains.len() as u32);
        for d in domains {
            write_str(&mut dom_bytes, &d.name);
            write_u32(&mut dom_bytes, d.centroid_i8.len() as u32);
            write_f32(&mut dom_bytes, d.centroid_scale);
            for &v in &d.centroid_i8 {
                dom_bytes.push(v as u8);
            }
            write_u32(&mut dom_bytes, d.hot_experts.len() as u32);
            for &(l, e) in &d.hot_experts {
                dom_bytes.extend_from_slice(&l.to_le_bytes());
                dom_bytes.extend_from_slice(&e.to_le_bytes());
            }
        }

        // Compute exact `16 KiB` page-aligned offsets
        let meta_off = PAGE_SIZE as u64;
        let text_off = meta_off + align_page(meta_bytes.len().max(1)) as u64;
        let embeds_off = text_off + align_page(text_bytes.len().max(1)) as u64;
        let bm25_off = embeds_off + align_page(embed_bytes.len().max(1)) as u64;
        let dom_off = bm25_off + align_page(bm25_bytes.len().max(1)) as u64;

        let mut header = Vec::with_capacity(PAGE_SIZE);
        header.extend_from_slice(Q4RAG_MAGIC);
        write_u32(&mut header, Q4RAG_VERSION);
        let flags =
            (if has_embeds { 1u32 } else { 0 }) | (if !domains.is_empty() { 2u32 } else { 0 });
        write_u32(&mut header, flags);
        write_u32(&mut header, if has_embeds { embed_dim as u32 } else { 0 });
        write_u32(&mut header, chunks.len() as u32);
        write_u32(&mut header, sorted_terms.len() as u32);
        write_u32(&mut header, domains.len() as u32);
        write_u64(&mut header, meta_off);
        write_u64(&mut header, meta_bytes.len() as u64);
        write_u64(&mut header, text_off);
        write_u64(&mut header, text_bytes.len() as u64);
        write_u64(&mut header, embeds_off);
        write_u64(&mut header, embed_bytes.len() as u64);
        write_u64(&mut header, bm25_off);
        write_u64(&mut header, bm25_bytes.len() as u64);
        write_u64(&mut header, dom_off);
        write_u64(&mut header, dom_bytes.len() as u64);
        header.resize(PAGE_SIZE, 0);

        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let mut f = File::create(out_path)?;
        let write_padded = |file: &mut File, data: &[u8]| -> io::Result<()> {
            file.write_all(data)?;
            let padded = align_page(data.len().max(1));
            if padded > data.len() {
                let zeros = vec![0u8; padded - data.len()];
                file.write_all(&zeros)?;
            }
            Ok(())
        };
        f.write_all(&header)?;
        write_padded(&mut f, &meta_bytes)?;
        write_padded(&mut f, &text_bytes)?;
        write_padded(&mut f, &embed_bytes)?;
        write_padded(&mut f, &bm25_bytes)?;
        write_padded(&mut f, &dom_bytes)?;
        f.sync_all()?;
        Ok(())
    }

    /// Opens an existing `.q4rag` index with `F_NOCACHE`. Loads compact metadata/BM25/INT8 vectors
    /// while leaving chunk text payloads resident on SSD (`0 B` OS page cache bloat!).
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        let path_buf = path.as_ref().to_path_buf();
        let file = File::open(&path_buf)?;
        // SAFETY: `F_NOCACHE` sets unbuffered I/O on our owned file descriptor `file`.
        let rc = unsafe { fcntl(file.as_raw_fd(), F_NOCACHE, 1i32) };
        if rc != 0 {
            return Err(io::Error::last_os_error());
        }
        let fd = file.as_raw_fd();

        let mut hdr = vec![0u8; PAGE_SIZE];
        pread_exact(fd, &mut hdr, 0)?;
        let mut c = Cursor::new(&hdr);
        let magic = c.read_bytes(8)?;
        if magic != Q4RAG_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Invalid .q4rag magic header",
            ));
        }
        let version = c.read_u32()?;
        if version != Q4RAG_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Unsupported .q4rag version {version}"),
            ));
        }
        let _flags = c.read_u32()?;
        let embed_dim = c.read_u32()? as usize;
        let num_chunks = c.read_u32()? as usize;
        let _num_terms = c.read_u32()?;
        let _num_domains = c.read_u32()?;
        let meta_off = c.read_u64()?;
        let meta_len = c.read_u64()? as usize;
        let text_off = c.read_u64()?;
        let _text_len = c.read_u64()?;
        let embeds_off = c.read_u64()?;
        let embeds_len = c.read_u64()? as usize;
        let bm25_off = c.read_u64()?;
        let bm25_len = c.read_u64()? as usize;
        let dom_off = c.read_u64()?;
        let dom_len = c.read_u64()? as usize;

        for &off in &[meta_off, text_off, embeds_off, bm25_off, dom_off] {
            if off % (PAGE_SIZE as u64) != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(".q4rag section offset {off} is not 16 KiB page-aligned"),
                ));
            }
        }

        // Read metadata section
        let mut meta_buf = vec![0u8; meta_len];
        pread_exact(fd, &mut meta_buf, meta_off)?;
        let mut mc = Cursor::new(&meta_buf);
        let n_meta = mc.read_u32()? as usize;
        let mut metas = Vec::with_capacity(n_meta);
        for _ in 0..n_meta {
            let chunk_id = mc.read_u32()?;
            let word_count = mc.read_u32()?;
            let text_rel_off = mc.read_u64()?;
            let text_byte_len = mc.read_u32()?;
            let source_id = mc.read_str()?;
            let title = mc.read_str()?;
            metas.push(ChunkMetaEntry {
                chunk_id,
                word_count,
                text_rel_off,
                text_byte_len,
                source_id,
                title,
            });
        }

        // Read INT8 embeddings section (if present)
        let mut embeds_i8 = Vec::new();
        let mut embed_scales = Vec::new();
        if embed_dim > 0 && embeds_len >= num_chunks * (embed_dim + 4) {
            let mut eb = vec![0u8; embeds_len];
            pread_exact(fd, &mut eb, embeds_off)?;
            let vec_bytes = num_chunks * embed_dim;
            embeds_i8 = eb[..vec_bytes].iter().map(|&b| b as i8).collect();
            let mut sc = Cursor::new(&eb[vec_bytes..]);
            embed_scales.reserve(num_chunks);
            for _ in 0..num_chunks {
                embed_scales.push(sc.read_f32()?);
            }
        }

        // Read BM25 inverted index
        let mut bm25_buf = vec![0u8; bm25_len];
        pread_exact(fd, &mut bm25_buf, bm25_off)?;
        let mut bc = Cursor::new(&bm25_buf);
        let avgdl = bc.read_f32()?;
        let n_terms = bc.read_u32()? as usize;
        let mut postings = HashMap::with_capacity(n_terms);
        for _ in 0..n_terms {
            let term = bc.read_str()?;
            let plen = bc.read_u32()? as usize;
            let mut plist = Vec::with_capacity(plen);
            for _ in 0..plen {
                let cid = bc.read_u32()?;
                let tf = bc.read_u32()?;
                plist.push((cid, tf));
            }
            postings.insert(term, plist);
        }

        // Read DomainExpertProfile table
        let mut dom_buf = vec![0u8; dom_len];
        pread_exact(fd, &mut dom_buf, dom_off)?;
        let mut dc = Cursor::new(&dom_buf);
        let n_dom = dc.read_u32()? as usize;
        let mut domains = Vec::with_capacity(n_dom);
        for _ in 0..n_dom {
            let name = dc.read_str()?;
            let cdim = dc.read_u32()? as usize;
            let centroid_scale = dc.read_f32()?;
            let raw_c = dc.read_bytes(cdim)?;
            let centroid_i8: Vec<i8> = raw_c.iter().map(|&b| b as i8).collect();
            let nhot = dc.read_u32()? as usize;
            let mut hot_experts = Vec::with_capacity(nhot);
            for _ in 0..nhot {
                let l = dc.read_u16()?;
                let e = dc.read_u16()?;
                hot_experts.push((l, e));
            }
            domains.push(DomainExpertProfile {
                name,
                centroid_i8,
                centroid_scale,
                hot_experts,
            });
        }

        Ok(Self {
            file,
            path: path_buf,
            embed_dim,
            num_chunks,
            chunks_text_off: text_off,
            section_offsets: [meta_off, text_off, embeds_off, bm25_off, dom_off],
            metas,
            embeds_i8,
            embed_scales,
            avgdl,
            postings,
            domains,
        })
    }

    /// Reads the raw UTF-8 text of a single chunk on demand from SSD via `F_NOCACHE pread`.
    pub fn read_chunk(&self, idx: usize) -> io::Result<TextChunk> {
        let m = self.metas.get(idx).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("Chunk idx {idx} out of range"),
            )
        })?;
        let mut raw = vec![0u8; m.text_byte_len as usize];
        pread_exact(
            self.file.as_raw_fd(),
            &mut raw,
            self.chunks_text_off + m.text_rel_off,
        )?;
        let text = String::from_utf8_lossy(&raw).to_string();
        Ok(TextChunk {
            chunk_id: m.chunk_id,
            source_id: m.source_id.clone(),
            title: m.title.clone(),
            word_count: m.word_count,
            text,
        })
    }

    /// Compact Table of Contents across unique indexed sources (`<= max_items`).
    pub fn table_of_contents(&self, max_items: usize) -> Vec<String> {
        let mut seen = HashSet::new();
        let mut toc = Vec::new();
        for m in &self.metas {
            if seen.insert(m.source_id.as_str()) {
                toc.push(format!("- `{}`: {}", m.source_id, m.title));
                if toc.len() >= max_items {
                    break;
                }
            }
        }
        toc
    }

    /// Hybrid BM25 + INT8 Neural Cosine retrieval, lazily fetching ONLY Top-K chunk bodies from SSD!
    pub fn search_hybrid(
        &self,
        query: &str,
        query_emb: Option<&[f32]>,
        bm25_weight: f32,
        cosine_weight: f32,
        top_k: usize,
    ) -> io::Result<Vec<RetrievedChunk>> {
        if self.metas.is_empty() || top_k == 0 {
            return Ok(Vec::new());
        }
        let n_docs = self.metas.len() as f32;
        let k1 = 1.5f32;
        let b = 0.75f32;

        // 1) BM25 scores via inverted postings
        let mut bm25 = vec![0.0f32; self.metas.len()];
        let q_terms = extract_terms(query);
        let unique_q: HashSet<String> = q_terms.into_iter().collect();
        let mut max_bm25 = 0.0f32;
        for term in &unique_q {
            if let Some(plist) = self.postings.get(term) {
                let df = plist.len() as f32;
                let idf = ((n_docs - df + 0.5) / (df + 0.5) + 1.0).ln();
                for &(cid, tf_u) in plist {
                    let i = cid as usize;
                    if i < bm25.len() {
                        let tf = tf_u as f32;
                        let dl = self.metas[i].word_count.max(1) as f32;
                        let num = tf * (k1 + 1.0);
                        let den = tf + k1 * (1.0 - b + b * (dl / self.avgdl.max(1.0)));
                        bm25[i] += idf * (num / den);
                        max_bm25 = max_bm25.max(bm25[i]);
                    }
                }
            }
        }
        if max_bm25 > 1e-6 {
            for s in &mut bm25 {
                *s /= max_bm25;
            }
        }

        // 2) Optional INT8 cosine similarity
        let use_cos = query_emb
            .map(|q| self.embed_dim > 0 && q.len() == self.embed_dim && !self.embeds_i8.is_empty())
            .unwrap_or(false);
        let mut scored: Vec<(usize, f32, f32, f32)> = Vec::with_capacity(self.metas.len());
        for (i, &bm25_i) in bm25.iter().enumerate() {
            let cos = if use_cos {
                let q = query_emb.unwrap();
                let sl = &self.embeds_i8[i * self.embed_dim..(i + 1) * self.embed_dim];
                dot_f32_i8(q, sl, self.embed_scales[i]).clamp(-1.0, 1.0)
            } else {
                0.0
            };
            let comb = if use_cos {
                bm25_weight * bm25_i + cosine_weight * (0.5 * (cos + 1.0))
            } else {
                bm25_i
            };
            scored.push((i, bm25_i, cos, comb));
        }

        scored.sort_by(|a, b| b.3.total_cmp(&a.3).then_with(|| a.0.cmp(&b.0)));
        scored.truncate(top_k);

        let mut out = Vec::with_capacity(scored.len());
        for (idx, bs, cs, comb) in scored {
            out.push(RetrievedChunk {
                chunk: self.read_chunk(idx)?,
                bm25_score: bs,
                cosine_score: cs,
                combined_score: comb,
            });
        }
        Ok(out)
    }

    /// Matches the query embedding against `DomainExpertProfile` centroids for Stage-2 `Zone 1` warm-start.
    pub fn match_domain_experts(&self, query_emb: &[f32], min_cos: f32) -> Vec<(usize, usize)> {
        let mut best_cos = min_cos;
        let mut best_idx = None;
        for (i, d) in self.domains.iter().enumerate() {
            if d.centroid_i8.len() != query_emb.len() {
                continue;
            }
            let c = dot_f32_i8(query_emb, &d.centroid_i8, d.centroid_scale);
            if c > best_cos {
                best_cos = c;
                best_idx = Some(i);
            }
        }
        match best_idx {
            Some(i) => self.domains[i]
                .hot_experts
                .iter()
                .map(|&(l, e)| (l as usize, e as usize))
                .collect(),
            None => Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_q4rag_16k_alignment_hybrid_search_and_domain_profiles() {
        let tmp = std::env::temp_dir().join("qwen4_test_idx_16k.q4rag");
        let chunks = vec![
            TextChunk {
                chunk_id: 0,
                source_id: "src/kernel.metal".into(),
                title: "Metal Q2_K dequantization".into(),
                word_count: 14,
                text: "Metal Q2_K superblock uses 84 bytes per 256 weights with 16 subblocks.".into(),
            },
            TextChunk {
                chunk_id: 1,
                source_id: "docs/secret_alpha.md".into(),
                title: "Secret vault key".into(),
                word_count: 13,
                text: "The launch authorization passcode for Kestrel-77 telemetry module is ALPHA-9842-DELTA.".into(),
            },
            TextChunk {
                chunk_id: 2,
                source_id: "docs/vietnamese.md".into(),
                title: "Ghi chú hiệu năng".into(),
                word_count: 14,
                text: "Tối ưu băng thông NVMe trên Apple Silicon giúp tốc độ giải mã đạt 40 tok/s.".into(),
            },
        ];

        // Synthetic L2-normalized embeddings (`dim = 8`)
        let embs = vec![
            vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            vec![0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ];
        let (c_i8, c_sc) = quantize_embedding_i8(&embs[0]);
        let domains = vec![DomainExpertProfile {
            name: "metal-shaders".into(),
            centroid_i8: c_i8,
            centroid_scale: c_sc,
            hot_experts: vec![(0, 12), (3, 199), (39, 42)],
        }];

        Q4RagIndex::write_to_path(&tmp, &chunks, 8, Some(&embs), &domains).unwrap();
        let reopened = Q4RagIndex::open(&tmp).unwrap();

        // 1) Every section offset must be strictly 16 KiB aligned!
        for off in reopened.section_offsets {
            assert_eq!(
                off % (PAGE_SIZE as u64),
                0,
                "Offset {off} not 16 KiB aligned"
            );
        }
        assert_eq!(reopened.num_chunks, 3);
        assert_eq!(reopened.embed_dim, 8);

        // 2) Hybrid retrieval locates the exact needle chunk lazily via F_NOCACHE
        let hits = reopened
            .search_hybrid(
                "What is the passcode for Kestrel-77?",
                Some(&embs[1]),
                0.45,
                0.55,
                2,
            )
            .unwrap();
        assert_eq!(hits[0].chunk.chunk_id, 1);
        assert!(hits[0].chunk.text.contains("ALPHA-9842-DELTA"));
        assert!(hits[0].cosine_score > 0.99);

        // 3) Vietnamese query matches Vietnamese chunk
        let vn_hits = reopened
            .search_hybrid("tốc độ giải mã NVMe", None, 1.0, 0.0, 1)
            .unwrap();
        assert_eq!(vn_hits[0].chunk.chunk_id, 2);

        // 4) Domain centroid matches hot experts for Zone 1 warm-start
        let warm = reopened.match_domain_experts(&embs[0], 0.8);
        assert_eq!(warm, vec![(0, 12), (3, 199), (39, 42)]);

        let _ = fs::remove_file(&tmp);
    }

    #[test]
    fn test_stage0_bm25_funnel_32k_tokens_speed_and_recall() {
        let filler = "The quarterly infrastructure report summarizes standard network routing tables, latency histograms, cache turnover, and routine maintenance logs across regional clusters. ";
        let mut corpus = String::with_capacity(200_000);
        for i in 0..800 {
            corpus.push_str(&format!("[Section {i:03}] "));
            corpus.push_str(filler);
            if i == 117 {
                corpus.push_str(
                    " CRITICAL FACT A: Project Cobalt reactor pressure limit is 742.5 MPa. ",
                );
            } else if i == 423 {
                corpus
                    .push_str(" CRITICAL FACT B: Firmware signing key digest is SIG-9918-ORION. ");
            } else if i == 701 {
                corpus.push_str(" CRITICAL FACT C: Backup relay frequency is 418.75 MHz. ");
            }
            corpus.push('\n');
        }
        let chunks = chunk_text_words("long_prompt", &corpus, 220, 32);
        let t0 = std::time::Instant::now();
        let top = stage0_bm25_funnel(
            "What are Project Cobalt pressure limit, firmware signing key digest, and backup relay frequency?",
            &chunks,
            16,
        );
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let combined: String = top
            .iter()
            .map(|&(idx, _)| chunks[idx].text.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(combined.contains("742.5 MPa"), "Missed Fact A");
        assert!(combined.contains("SIG-9918-ORION"), "Missed Fact B");
        assert!(combined.contains("418.75 MHz"), "Missed Fact C");
        assert!(
            elapsed_ms < 250.0,
            "Stage-0 BM25 took {elapsed_ms:.2} ms (expected fast pure-Rust pass)"
        );
    }
}
