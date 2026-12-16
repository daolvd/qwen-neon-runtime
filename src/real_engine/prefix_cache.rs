//! Hybrid Gated-DeltaNet + QSA Prefix State Snapshot Cache (`.q4pfx`).
//!
//! Snapshots the exact recurrent + paged KV state (`30 × 1 MiB` FP16 GDN states +
//! `30 × 96 KiB` GDN conv + `288 KiB` PLE conv + active `[0..N]` 10-layer INT8 QSA KV +
//! `blk.40` MTP sliding KV + Lightning Indexer raw/pool/IIR + `H_LAST_COMMITTED`) to
//! PID-scoped temporary disk files so repeated `system + tools` prompts and agentic
//! branches restore in ~15–25 ms with **0 B permanent Unified Memory overhead**.

use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::dflash2_neon::StrataPromptLookupDrafter;
use crate::fa4_neon::Int8Group64Head256;
use crate::io_cache::KV_NUM_TRUNK_QSA;

use super::config::{
    GDN_CONV_SLOT_BYTES, GDN_STATE_SLOT_BYTES, HC_DIM, IDX_HEAD_DIM, IDX_RAW_RING_SLOTS,
    MTP_KV_SLIDING_CAP, NUM_QSA_TOTAL, PLE_CONV_SLOT_BYTES, QSA_KV_HEADS, RING_SLOTS,
};
use super::layout::{act_off, DECODE_ACT_LAYOUT};
use super::Qwen4RealEngine;

const PFX_MAGIC: &[u8; 8] = b"Q4PFX001";
const MTP_IDX_POOL_BLOCKS: usize = 512;

/// Runtime configuration for [`PrefixStateCache`] (all values overridable via env vars).
#[derive(Debug, Clone)]
pub struct PrefixCacheConfig {
    pub enabled: bool,
    pub max_slots: usize,
    pub min_tokens: usize,
    pub cache_dir: PathBuf,
    owns_cache_dir: bool,
}

impl Default for PrefixCacheConfig {
    fn default() -> Self {
        let dir = std::env::temp_dir().join(format!("qwen4_prefix_cache_{}", std::process::id()));
        Self {
            enabled: true,
            max_slots: 4,
            min_tokens: 64,
            cache_dir: dir,
            owns_cache_dir: true,
        }
    }
}

impl PrefixCacheConfig {
    /// Reads optional overrides from `QWEN4_PREFIX_CACHE*` environment variables.
    pub fn from_env() -> Self {
        let mut cfg = Self::default();
        if let Ok(v) = std::env::var("QWEN4_PREFIX_CACHE") {
            let s = v.trim().to_ascii_lowercase();
            cfg.enabled = !matches!(s.as_str(), "0" | "false" | "off" | "no");
        }
        if let Ok(v) = std::env::var("QWEN4_PREFIX_CACHE_SLOTS") {
            if let Ok(n) = v.trim().parse::<usize>() {
                cfg.max_slots = n.min(16);
                if cfg.max_slots == 0 {
                    cfg.enabled = false;
                }
            }
        }
        if let Ok(v) = std::env::var("QWEN4_PREFIX_CACHE_MIN_TOKENS") {
            if let Ok(n) = v.trim().parse::<usize>() {
                cfg.min_tokens = n.clamp(16, 65_536);
            }
        }
        if let Ok(v) = std::env::var("QWEN4_PREFIX_CACHE_DIR") {
            let trimmed = v.trim();
            if !trimmed.is_empty() {
                cfg.cache_dir = PathBuf::from(trimmed);
                cfg.owns_cache_dir = false;
            }
        }
        cfg
    }
}

#[derive(Debug, Clone)]
struct PrefixSlotEntry {
    tokens: Vec<u32>,
    path: PathBuf,
    file_bytes: u64,
    last_used_seq: u64,
}

/// Snapshot telemetry exposed via `/api/status` and OpenAI `timings`.
#[derive(Debug, Clone, Copy, Default)]
pub struct PrefixCacheStats {
    pub enabled: bool,
    pub entries: usize,
    pub max_slots: usize,
    pub disk_bytes: u64,
    pub hits: u64,
    pub misses: u64,
    pub saves: u64,
    pub saved_tokens: u64,
    pub last_restore_ms: f64,
    pub last_save_ms: f64,
}

/// Disk-backed LRU index of exact hybrid GDN+QSA prefix snapshots (`0 B` permanent GPU RAM).
pub struct PrefixStateCache {
    cfg: PrefixCacheConfig,
    entries: Vec<PrefixSlotEntry>,
    access_seq: u64,
    next_file_id: u64,
    hits: u64,
    misses: u64,
    saves: u64,
    saved_tokens: u64,
    last_restore_ms: f64,
    last_save_ms: f64,
}

impl PrefixStateCache {
    pub fn new(cfg: PrefixCacheConfig) -> Self {
        Self {
            cfg,
            entries: Vec::new(),
            access_seq: 0,
            next_file_id: 1,
            hits: 0,
            misses: 0,
            saves: 0,
            saved_tokens: 0,
            last_restore_ms: 0.0,
            last_save_ms: 0.0,
        }
    }

    pub fn from_env() -> Self {
        Self::new(PrefixCacheConfig::from_env())
    }

    #[inline]
    pub fn enabled(&self) -> bool {
        self.cfg.enabled && self.cfg.max_slots > 0
    }

    #[inline]
    pub fn min_tokens(&self) -> usize {
        self.cfg.min_tokens
    }

    pub fn stats(&self) -> PrefixCacheStats {
        let disk_bytes: u64 = self.entries.iter().map(|e| e.file_bytes).sum();
        PrefixCacheStats {
            enabled: self.enabled(),
            entries: self.entries.len(),
            max_slots: self.cfg.max_slots,
            disk_bytes,
            hits: self.hits,
            misses: self.misses,
            saves: self.saves,
            saved_tokens: self.saved_tokens,
            last_restore_ms: self.last_restore_ms,
            last_save_ms: self.last_save_ms,
        }
    }

    /// Returns true if an entry with the exact token sequence already exists.
    pub fn contains_exact(&self, tokens: &[u32]) -> bool {
        self.entries.iter().any(|e| e.tokens.as_slice() == tokens)
    }

    /// Returns the token length of the longest cached strict prefix of `prompt_ids` (`0` if none).
    pub fn best_strict_prefix_len(&self, prompt_ids: &[u32]) -> usize {
        if !self.enabled() {
            return 0;
        }
        self.find_longest_strict_prefix(prompt_ids)
            .map(|(_, len)| len)
            .unwrap_or(0)
    }

    /// Finds the index & token length of the longest strict prefix of `prompt_ids`.
    fn find_longest_strict_prefix(&self, prompt_ids: &[u32]) -> Option<(usize, usize)> {
        let mut best: Option<(usize, usize)> = None;
        for (idx, entry) in self.entries.iter().enumerate() {
            let len = entry.tokens.len();
            if len > 0
                && prompt_ids.len() > len
                && prompt_ids[..len] == entry.tokens[..]
                && best.map(|(_, bl)| len > bl).unwrap_or(true)
            {
                best = Some((idx, len));
            }
        }
        best
    }

    fn alloc_slot_path(&mut self) -> io::Result<PathBuf> {
        fs::create_dir_all(&self.cfg.cache_dir)?;
        let fid = self.next_file_id;
        self.next_file_id = self.next_file_id.wrapping_add(1).max(1);
        Ok(self.cfg.cache_dir.join(format!("slot_{fid}.q4pfx")))
    }

    fn evict_if_full(&mut self) {
        while self.entries.len() >= self.cfg.max_slots && !self.entries.is_empty() {
            if let Some((victim_idx, _)) = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_used_seq)
            {
                let removed = self.entries.remove(victim_idx);
                let _ = fs::remove_file(&removed.path);
            } else {
                break;
            }
        }
    }

    /// Clears all snapshot files managed by this cache instance.
    pub fn clear(&mut self) {
        for entry in self.entries.drain(..) {
            let _ = fs::remove_file(&entry.path);
        }
    }
}

impl Drop for PrefixStateCache {
    fn drop(&mut self) {
        self.clear();
        if self.cfg.owns_cache_dir {
            let _ = fs::remove_dir_all(&self.cfg.cache_dir);
        }
    }
}

fn write_u64_le<W: Write>(w: &mut W, v: u64) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn read_u64_le<R: Read>(r: &mut R) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

#[derive(Debug, Clone, Copy)]
struct SnapshotHeader {
    n_tokens: usize,
    kv_ram_cap: usize,
    n_blocks: usize,
    qsa_kv_part_bytes: usize,
    qsa_kv_mtp_bytes: usize,
    qsa_idx_raw_bytes: usize,
    qsa_idx_pool_layer_bytes: usize,
    qsa_idx_mtp_pool_bytes: usize,
    qsa_iir_layer_bytes: usize,
}

impl SnapshotHeader {
    fn write_to<W: Write>(&self, w: &mut W) -> io::Result<()> {
        w.write_all(PFX_MAGIC)?;
        write_u64_le(w, self.n_tokens as u64)?;
        write_u64_le(w, self.kv_ram_cap as u64)?;
        write_u64_le(w, self.n_blocks as u64)?;
        write_u64_le(w, self.qsa_kv_part_bytes as u64)?;
        write_u64_le(w, self.qsa_kv_mtp_bytes as u64)?;
        write_u64_le(w, self.qsa_idx_raw_bytes as u64)?;
        write_u64_le(w, self.qsa_idx_pool_layer_bytes as u64)?;
        write_u64_le(w, self.qsa_idx_mtp_pool_bytes as u64)?;
        write_u64_le(w, self.qsa_iir_layer_bytes as u64)?;
        Ok(())
    }

    fn read_from<R: Read>(r: &mut R) -> io::Result<Self> {
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != PFX_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Invalid .q4pfx magic header",
            ));
        }
        Ok(Self {
            n_tokens: read_u64_le(r)? as usize,
            kv_ram_cap: read_u64_le(r)? as usize,
            n_blocks: read_u64_le(r)? as usize,
            qsa_kv_part_bytes: read_u64_le(r)? as usize,
            qsa_kv_mtp_bytes: read_u64_le(r)? as usize,
            qsa_idx_raw_bytes: read_u64_le(r)? as usize,
            qsa_idx_pool_layer_bytes: read_u64_le(r)? as usize,
            qsa_idx_mtp_pool_bytes: read_u64_le(r)? as usize,
            qsa_iir_layer_bytes: read_u64_le(r)? as usize,
        })
    }
}

impl Qwen4RealEngine {
    /// Returns telemetry for the disk-backed hybrid prefix snapshot cache.
    pub fn prefix_cache_stats(&self) -> PrefixCacheStats {
        self.prefix_cache.stats()
    }

    /// Saves the currently committed `[0..N]` engine state (GDN + conv + PLE + QSA KV + MTP KV +
    /// Indexer + `H_LAST_COMMITTED`) to the disk-backed prefix cache (`0 B` permanent GPU RAM).
    /// Returns `Ok(true)` if a new snapshot was written, `Ok(false)` if skipped/already cached.
    pub fn save_prefix_snapshot(&mut self) -> io::Result<bool> {
        if !self.prefix_cache.enabled() {
            return Ok(false);
        }
        let n_tokens = self.committed_tokens.len();
        if n_tokens < self.prefix_cache.min_tokens()
            || n_tokens > self.kv_ram_cap
            || self.kv_slab.total_pages_evicted > 0
            || self.active_mm.is_some()
            || self.rope_pos_delta != 0
            || self.dflash2.is_some()
        {
            return Ok(false);
        }
        if let Some(pos) = self
            .prefix_cache
            .entries
            .iter()
            .position(|e| e.tokens.as_slice() == self.committed_tokens.as_slice())
        {
            self.prefix_cache.access_seq += 1;
            self.prefix_cache.entries[pos].last_used_seq = self.prefix_cache.access_seq;
            return Ok(false);
        }

        // Quiesce background prefetch and flush any pending MTP KV pairs before reading GPU arenas.
        self.expert_cache.quiesce_async_prefetch();
        if !self.pending_mtp_kv.is_empty() {
            if let Some(mtp) = self.mtp.clone() {
                let drained: Vec<_> = self.pending_mtp_kv.drain(..).collect();
                self.flush_mtp_pairs_in(&DECODE_ACT_LAYOUT, &mtp, &drained);
            } else {
                self.pending_mtp_kv.clear();
            }
        }

        let t0 = Instant::now();
        let kv_cell_bytes = core::mem::size_of::<Int8Group64Head256>();
        let per_part_full = self.kv_ram_cap * QSA_KV_HEADS * kv_cell_bytes;
        let qsa_kv_part_bytes = n_tokens * QSA_KV_HEADS * kv_cell_bytes;
        let qsa_kv_mtp_bytes = 2 * MTP_KV_SLIDING_CAP * QSA_KV_HEADS * kv_cell_bytes;
        let qsa_idx_raw_bytes = NUM_QSA_TOTAL * IDX_RAW_RING_SLOTS * IDX_HEAD_DIM * 4;
        let n_blocks = n_tokens.div_ceil(4);
        let qsa_idx_pool_layer_bytes = n_blocks * IDX_HEAD_DIM * 2;
        let qsa_idx_mtp_pool_bytes = MTP_IDX_POOL_BLOCKS * IDX_HEAD_DIM * 2;
        let qsa_iir_layer_bytes = n_blocks * 2;

        let hdr = SnapshotHeader {
            n_tokens,
            kv_ram_cap: self.kv_ram_cap,
            n_blocks,
            qsa_kv_part_bytes,
            qsa_kv_mtp_bytes,
            qsa_idx_raw_bytes,
            qsa_idx_pool_layer_bytes,
            qsa_idx_mtp_pool_bytes,
            qsa_iir_layer_bytes,
        };

        self.prefix_cache.evict_if_full();
        let path = self.prefix_cache.alloc_slot_path()?;
        let write_res = (|| -> io::Result<u64> {
            let file = File::create(&path)?;
            let mut w = BufWriter::with_capacity(1024 * 1024, file);
            hdr.write_to(&mut w)?;

            for &tok in &self.committed_tokens {
                w.write_all(&tok.to_le_bytes())?;
            }
            // `H_LAST_COMMITTED` (`32 KiB`)
            w.write_all(
                self.act_arena
                    .slice_at(act_off::H_LAST_COMMITTED as usize, HC_DIM * 4),
            )?;

            // Active `ring_slot` of 30 GDN recurrent states + 30 conv histories + 1 PLE conv ring
            let cur_slot = self.ring_slot % RING_SLOTS;
            for g in 0..30 {
                let (s_base, _) = self.gdn_ring_offsets(g);
                let s_off = s_base + cur_slot * GDN_STATE_SLOT_BYTES;
                w.write_all(self.context_arena.slice_at(s_off, GDN_STATE_SLOT_BYTES))?;
            }
            for g in 0..30 {
                let (_, c_base) = self.gdn_ring_offsets(g);
                let c_off = c_base + cur_slot * GDN_CONV_SLOT_BYTES;
                w.write_all(self.context_arena.slice_at(c_off, GDN_CONV_SLOT_BYTES))?;
            }
            let ple_off = self.ple_ring_base + cur_slot * PLE_CONV_SLOT_BYTES;
            w.write_all(self.context_arena.slice_at(ple_off, PLE_CONV_SLOT_BYTES))?;

            // 10-layer QSA Hot KV (`K[0..N]` + `V[0..N]`)
            for q in 0..KV_NUM_TRUNK_QSA {
                let k_base = self.qsa_kv_base + q * 2 * per_part_full;
                let v_base = k_base + per_part_full;
                w.write_all(self.context_arena.slice_at(k_base, qsa_kv_part_bytes))?;
                w.write_all(self.context_arena.slice_at(v_base, qsa_kv_part_bytes))?;
            }

            // `blk.40` MTP sliding KV (`~2.04 MiB`) + Lightning Indexer raw ring (`2.75 MiB`)
            w.write_all(
                self.context_arena
                    .slice_at(self.qsa_kv_mtp_base, qsa_kv_mtp_bytes),
            )?;
            w.write_all(
                self.context_arena
                    .slice_at(self.qsa_idx_raw_base, qsa_idx_raw_bytes),
            )?;

            // Per-layer Lightning Indexer pooled keys (`[0..n_blocks]`) + trailing 512-block MTP pool
            let alloc_pool_layer_bytes = self.allocated_logical_blocks * IDX_HEAD_DIM * 2;
            for q in 0..KV_NUM_TRUNK_QSA {
                let off = self.qsa_idx_pool_base + q * alloc_pool_layer_bytes;
                w.write_all(self.context_arena.slice_at(off, qsa_idx_pool_layer_bytes))?;
            }
            let mtp_pool_off = self.qsa_idx_pool_base + KV_NUM_TRUNK_QSA * alloc_pool_layer_bytes;
            w.write_all(
                self.context_arena
                    .slice_at(mtp_pool_off, qsa_idx_mtp_pool_bytes),
            )?;

            // Per-layer IIR scores (`[0..n_blocks]`)
            let alloc_iir_layer_bytes = self.allocated_logical_blocks * 2;
            for q in 0..KV_NUM_TRUNK_QSA {
                let off = self.qsa_iir_base + q * alloc_iir_layer_bytes;
                w.write_all(self.context_arena.slice_at(off, qsa_iir_layer_bytes))?;
            }

            w.flush()?;
            Ok(fs::metadata(&path)?.len())
        })();

        match write_res {
            Ok(file_bytes) => {
                let save_ms = t0.elapsed().as_secs_f64() * 1000.0;
                self.prefix_cache.access_seq += 1;
                self.prefix_cache.saves += 1;
                self.prefix_cache.last_save_ms = save_ms;
                self.prefix_cache.entries.push(PrefixSlotEntry {
                    tokens: self.committed_tokens.clone(),
                    path,
                    file_bytes,
                    last_used_seq: self.prefix_cache.access_seq,
                });
                eprintln!(
                    "  [PrefixCache] Saved {n_tokens} tok snapshot ({:.1} MiB) in {save_ms:.1} ms ({}/{} slots)",
                    file_bytes as f64 / (1024.0 * 1024.0),
                    self.prefix_cache.entries.len(),
                    self.prefix_cache.cfg.max_slots,
                );
                Ok(true)
            }
            Err(e) => {
                let _ = fs::remove_file(&path);
                Err(e)
            }
        }
    }

    /// Attempts to restore the longest matching cached strict prefix of `prompt_ids`.
    /// Returns the number of restored tokens (`0` on cache miss or if disabled).
    pub fn try_restore_prefix_snapshot(&mut self, prompt_ids: &[u32]) -> io::Result<usize> {
        if !self.prefix_cache.enabled() || self.dflash2.is_some() {
            return Ok(0);
        }
        let Some((slot_idx, matched_len)) =
            self.prefix_cache.find_longest_strict_prefix(prompt_ids)
        else {
            self.prefix_cache.misses += 1;
            return Ok(0);
        };
        let path = self.prefix_cache.entries[slot_idx].path.clone();
        let expected_tokens = self.prefix_cache.entries[slot_idx].tokens.clone();

        let t0 = Instant::now();
        let res = self.restore_prefix_snapshot_from_path(&path, &expected_tokens);
        match res {
            Ok(restored) => {
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                self.prefix_cache.access_seq += 1;
                self.prefix_cache.entries[slot_idx].last_used_seq = self.prefix_cache.access_seq;
                self.prefix_cache.hits += 1;
                self.prefix_cache.saved_tokens += restored as u64;
                self.prefix_cache.last_restore_ms = ms;
                eprintln!(
                    "  [PrefixCache] HIT restored {restored} / {} prompt tok in {ms:.1} ms (delta {} tok)",
                    prompt_ids.len(),
                    prompt_ids.len().saturating_sub(restored),
                );
                debug_assert_eq!(restored, matched_len);
                Ok(restored)
            }
            Err(e) => {
                // Evict corrupt/missing entry and reset cleanly so caller falls back to full prefill.
                eprintln!("  [PrefixCache] Restore failed ({e}); falling back to full prefill.");
                let removed = self.prefix_cache.entries.remove(slot_idx);
                let _ = fs::remove_file(&removed.path);
                self.reset_state();
                self.prefix_cache.misses += 1;
                Ok(0)
            }
        }
    }

    fn restore_prefix_snapshot_from_path(
        &mut self,
        path: &Path,
        expected_tokens: &[u32],
    ) -> io::Result<usize> {
        let file = File::open(path)?;
        let mut r = BufReader::with_capacity(1024 * 1024, file);
        let hdr = SnapshotHeader::read_from(&mut r)?;

        let kv_cell_bytes = core::mem::size_of::<Int8Group64Head256>();
        let exp_kv_part = hdr.n_tokens * QSA_KV_HEADS * kv_cell_bytes;
        let exp_mtp_kv = 2 * MTP_KV_SLIDING_CAP * QSA_KV_HEADS * kv_cell_bytes;
        let exp_idx_raw = NUM_QSA_TOTAL * IDX_RAW_RING_SLOTS * IDX_HEAD_DIM * 4;
        let exp_n_blocks = hdr.n_tokens.div_ceil(4);
        if hdr.n_tokens != expected_tokens.len()
            || hdr.kv_ram_cap != self.kv_ram_cap
            || hdr.n_tokens > self.kv_ram_cap
            || hdr.n_blocks != exp_n_blocks
            || hdr.qsa_kv_part_bytes != exp_kv_part
            || hdr.qsa_kv_mtp_bytes != exp_mtp_kv
            || hdr.qsa_idx_raw_bytes != exp_idx_raw
            || hdr.qsa_idx_pool_layer_bytes != exp_n_blocks * IDX_HEAD_DIM * 2
            || hdr.qsa_idx_mtp_pool_bytes != MTP_IDX_POOL_BLOCKS * IDX_HEAD_DIM * 2
            || hdr.qsa_iir_layer_bytes != exp_n_blocks * 2
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Snapshot geometry mismatch with live engine",
            ));
        }

        let mut stored_tokens = vec![0u32; hdr.n_tokens];
        for slot in &mut stored_tokens {
            let mut b = [0u8; 4];
            r.read_exact(&mut b)?;
            *slot = u32::from_le_bytes(b);
        }
        if stored_tokens != expected_tokens {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Snapshot token payload mismatch",
            ));
        }

        // Reset clean base tables (`ring_slot = 0`, 1-to-1 hot page table `pt[p] = p`, zero cold RAM).
        self.reset_state();
        self.ensure_context_capacity(hdr.n_tokens + 64);

        // Restore `H_LAST_COMMITTED`
        r.read_exact(
            self.act_arena
                .mut_slice_at(act_off::H_LAST_COMMITTED as usize, HC_DIM * 4),
        )?;

        // Restore 30 GDN states + 30 GDN convs + 1 PLE conv into normalized `ring_slot = 0`.
        for g in 0..30 {
            let (s_base, _) = self.gdn_ring_offsets(g);
            r.read_exact(
                self.context_arena
                    .mut_slice_at(s_base, GDN_STATE_SLOT_BYTES),
            )?;
        }
        for g in 0..30 {
            let (_, c_base) = self.gdn_ring_offsets(g);
            r.read_exact(self.context_arena.mut_slice_at(c_base, GDN_CONV_SLOT_BYTES))?;
        }
        let ple_base = self.ple_ring_base;
        r.read_exact(
            self.context_arena
                .mut_slice_at(ple_base, PLE_CONV_SLOT_BYTES),
        )?;

        // Restore 10-layer QSA Hot KV (`K[0..N]` + `V[0..N]`)
        let per_part_full = self.kv_ram_cap * QSA_KV_HEADS * kv_cell_bytes;
        for q in 0..KV_NUM_TRUNK_QSA {
            let k_base = self.qsa_kv_base + q * 2 * per_part_full;
            let v_base = k_base + per_part_full;
            r.read_exact(
                self.context_arena
                    .mut_slice_at(k_base, hdr.qsa_kv_part_bytes),
            )?;
            r.read_exact(
                self.context_arena
                    .mut_slice_at(v_base, hdr.qsa_kv_part_bytes),
            )?;
        }

        // Restore `blk.40` MTP sliding KV + Lightning Indexer raw ring
        r.read_exact(
            self.context_arena
                .mut_slice_at(self.qsa_kv_mtp_base, hdr.qsa_kv_mtp_bytes),
        )?;
        r.read_exact(
            self.context_arena
                .mut_slice_at(self.qsa_idx_raw_base, hdr.qsa_idx_raw_bytes),
        )?;

        // Restore per-layer Lightning Indexer pooled keys + trailing 512-block MTP pool
        let alloc_pool_layer_bytes = self.allocated_logical_blocks * IDX_HEAD_DIM * 2;
        for q in 0..KV_NUM_TRUNK_QSA {
            let off = self.qsa_idx_pool_base + q * alloc_pool_layer_bytes;
            r.read_exact(
                self.context_arena
                    .mut_slice_at(off, hdr.qsa_idx_pool_layer_bytes),
            )?;
        }
        let mtp_pool_off = self.qsa_idx_pool_base + KV_NUM_TRUNK_QSA * alloc_pool_layer_bytes;
        r.read_exact(
            self.context_arena
                .mut_slice_at(mtp_pool_off, hdr.qsa_idx_mtp_pool_bytes),
        )?;

        // Restore per-layer IIR scores
        let alloc_iir_layer_bytes = self.allocated_logical_blocks * 2;
        for q in 0..KV_NUM_TRUNK_QSA {
            let off = self.qsa_iir_base + q * alloc_iir_layer_bytes;
            r.read_exact(
                self.context_arena
                    .mut_slice_at(off, hdr.qsa_iir_layer_bytes),
            )?;
        }

        self.ring_slot = 0;
        self.committed_tokens = stored_tokens;
        self.markov_preloader
            .observe_tokens_phase(&self.committed_tokens, false);
        self.lookup_drafter = StrataPromptLookupDrafter::new();
        self.lookup_drafter.ingest_tokens(&self.committed_tokens);
        self.mtp_cached_pos0 = None;
        self.pending_mtp_kv.clear();
        self.pending_warm_misses.clear();
        self.rope_pos_delta = 0;
        self.active_mm = None;
        Ok(hdr.n_tokens)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn longest_strict_prefix_selects_deepest_match_and_ignores_exact_equal() {
        let mut cache = PrefixStateCache::new(PrefixCacheConfig {
            enabled: true,
            max_slots: 4,
            min_tokens: 2,
            cache_dir: std::env::temp_dir().join("q4pfx_unit_test_dummy"),
            owns_cache_dir: false,
        });
        cache.entries.push(PrefixSlotEntry {
            tokens: vec![1, 2, 3],
            path: PathBuf::from("/nonexistent/1"),
            file_bytes: 100,
            last_used_seq: 1,
        });
        cache.entries.push(PrefixSlotEntry {
            tokens: vec![1, 2, 3, 4, 5],
            path: PathBuf::from("/nonexistent/2"),
            file_bytes: 200,
            last_used_seq: 2,
        });

        assert_eq!(
            cache.find_longest_strict_prefix(&[1, 2, 3, 4, 5, 6]),
            Some((1, 5))
        );
        // Exact length equal to entry 2 must fall back to shorter strict prefix entry 1
        assert_eq!(
            cache.find_longest_strict_prefix(&[1, 2, 3, 4, 5]),
            Some((0, 3))
        );
        // Exact length equal to entry 1 has no strict prefix
        assert_eq!(cache.find_longest_strict_prefix(&[1, 2, 3]), None);
    }

    #[test]
    fn snapshot_header_roundtrip_is_exact() {
        let hdr = SnapshotHeader {
            n_tokens: 1024,
            kv_ram_cap: 4096,
            n_blocks: 256,
            qsa_kv_part_bytes: 532_480,
            qsa_kv_mtp_bytes: 2_138_240,
            qsa_idx_raw_bytes: 2_883_584,
            qsa_idx_pool_layer_bytes: 65_536,
            qsa_idx_mtp_pool_bytes: 131_072,
            qsa_iir_layer_bytes: 512,
        };
        let mut buf = Vec::new();
        hdr.write_to(&mut buf).unwrap();
        let dec = SnapshotHeader::read_from(&mut buf.as_slice()).unwrap();
        assert_eq!(dec.n_tokens, hdr.n_tokens);
        assert_eq!(dec.kv_ram_cap, hdr.kv_ram_cap);
        assert_eq!(dec.n_blocks, hdr.n_blocks);
        assert_eq!(dec.qsa_kv_part_bytes, hdr.qsa_kv_part_bytes);
        assert_eq!(dec.qsa_iir_layer_bytes, hdr.qsa_iir_layer_bytes);
    }
}
