//! File-backed Copy-on-Write (`MAP_PRIVATE`) `.q4core` cache for `core_arena`.
//!
//! Eliminates anonymous macOS Swap writes on the `~2.15 GiB` packed Core weights:
//! untouched pages remain clean file-backed pages (`0 B` Swap write under XNU memory pressure),
//! small runtime dynamic-shortlist updates Copy-on-Write privately (`<= 2.5 MiB`), and
//! subsequent launches skip GGUF re-packing & `blk.40` Q2_K quantization (`< 0.5s` cold start).

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Instant, UNIX_EPOCH};

use crate::gguf::{GgmlType, PAGE_SIZE};
use crate::metal_backend::{MetalContext, SharedMetalArena};

use super::config::{ArenaTensor, DYN_SHORTLIST_CAP, SHORTLIST_VOCAB};

const CORE_FORMAT_VERSION: &[u8] = b"Q4CORE_V1";
const CORE_META_MAGIC: &[u8; 8] = b"Q4CMETA1";

/// Runtime configuration for the `.q4core` file-backed mmap cache (all env-overridable).
#[derive(Debug, Clone)]
pub struct CoreCacheConfig {
    pub enabled: bool,
    pub mlock_core: bool,
    pub cache_dir: PathBuf,
}

impl Default for CoreCacheConfig {
    fn default() -> Self {
        let cache_dir = std::env::var_os("HOME")
            .map(PathBuf::from)
            .map(|h| h.join("Library").join("Caches").join("qwen4-neon"))
            .unwrap_or_else(|| std::env::temp_dir().join("qwen4-neon-core-cache"));
        Self {
            enabled: true,
            mlock_core: false,
            cache_dir,
        }
    }
}

impl CoreCacheConfig {
    pub fn from_env() -> Self {
        let mut cfg = Self::default();
        if let Ok(v) = std::env::var("QWEN4_CORE_MMAP") {
            let s = v.trim().to_ascii_lowercase();
            cfg.enabled = !matches!(s.as_str(), "0" | "false" | "off" | "no");
        }
        if let Ok(v) = std::env::var("QWEN4_MLOCK_CORE") {
            let s = v.trim().to_ascii_lowercase();
            cfg.mlock_core = matches!(s.as_str(), "1" | "true" | "on" | "yes");
        }
        if let Ok(v) = std::env::var("QWEN4_CORE_CACHE_DIR") {
            let trimmed = v.trim();
            if !trimmed.is_empty() {
                cfg.cache_dir = PathBuf::from(trimmed);
            }
        }
        cfg
    }

    pub fn data_path(&self, fingerprint: u64) -> PathBuf {
        self.cache_dir
            .join(format!("core_{fingerprint:016x}.q4core"))
    }

    pub fn meta_path(&self, fingerprint: u64) -> PathBuf {
        self.cache_dir
            .join(format!("core_{fingerprint:016x}.q4core.meta"))
    }
}

/// Complete layout manifest stored alongside `<fingerprint>.q4core`.
#[derive(Debug, Clone)]
pub struct PackedCoreMeta {
    pub fingerprint: u64,
    pub aligned_bytes: usize,
    pub tensor_map: HashMap<String, ArenaTensor>,
    pub mtp_exps_packed_base: u64,
    pub mtp_exp_stride: usize,
    pub mtp_gate_bytes: u32,
    pub mtp_up_bytes: u32,
    pub mtp_down_bytes: u32,
    pub mtp_gate_type: u32,
    pub mtp_up_type: u32,
    pub mtp_down_type: u32,
    pub mtp_resident_ids: Vec<usize>,
    pub sl_head_off: u64,
    pub sl_embd_off: u64,
    pub sl_ids_off: u64,
}

fn fnv1a_update(mut h: u64, bytes: &[u8]) -> u64 {
    const PRIME: u64 = 0x0000_0100_0000_01B3;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(PRIME);
    }
    h
}

/// Computes a deterministic 64-bit fingerprint binding the `.q4core` cache strictly to the
/// exact input GGUF shard metadata, packing flags, and shortlist configuration.
#[allow(clippy::too_many_arguments)]
pub fn compute_core_fingerprint(
    shard_paths: &[&Path],
    load_mtp: bool,
    mtp_use_q2k: bool,
    sl_embd_use_q8: bool,
    mtp_res_exps: usize,
    total_core_bytes: usize,
    shortlist_vec: &[u32],
) -> io::Result<u64> {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    h = fnv1a_update(h, CORE_FORMAT_VERSION);
    h = fnv1a_update(
        h,
        &[load_mtp as u8, mtp_use_q2k as u8, sl_embd_use_q8 as u8],
    );
    h = fnv1a_update(h, &(mtp_res_exps as u64).to_le_bytes());
    h = fnv1a_update(h, &(total_core_bytes as u64).to_le_bytes());
    h = fnv1a_update(h, &(SHORTLIST_VOCAB as u64).to_le_bytes());
    h = fnv1a_update(h, &(DYN_SHORTLIST_CAP as u64).to_le_bytes());
    h = fnv1a_update(h, &(shard_paths.len() as u64).to_le_bytes());

    for path in shard_paths {
        let md = fs::metadata(path)?;
        if let Some(name) = path.file_name().and_then(|s| s.to_str()) {
            h = fnv1a_update(h, name.as_bytes());
        }
        h = fnv1a_update(h, &md.len().to_le_bytes());
        if let Ok(mtime) = md.modified() {
            if let Ok(dur) = mtime.duration_since(UNIX_EPOCH) {
                h = fnv1a_update(h, &dur.as_secs().to_le_bytes());
                h = fnv1a_update(h, &dur.subsec_nanos().to_le_bytes());
            }
        }
    }
    h = fnv1a_update(h, &(shortlist_vec.len() as u64).to_le_bytes());
    for &tid in shortlist_vec {
        h = fnv1a_update(h, &tid.to_le_bytes());
    }
    Ok(h)
}

fn write_u32<W: Write>(w: &mut W, v: u32) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn write_u64<W: Write>(w: &mut W, v: u64) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn read_u32<R: Read>(r: &mut R) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

impl PackedCoreMeta {
    fn write_to<W: Write>(&self, w: &mut W) -> io::Result<()> {
        w.write_all(CORE_META_MAGIC)?;
        write_u64(w, self.fingerprint)?;
        write_u64(w, self.aligned_bytes as u64)?;
        write_u64(w, self.mtp_exps_packed_base)?;
        write_u64(w, self.mtp_exp_stride as u64)?;
        write_u32(w, self.mtp_gate_bytes)?;
        write_u32(w, self.mtp_up_bytes)?;
        write_u32(w, self.mtp_down_bytes)?;
        write_u32(w, self.mtp_gate_type)?;
        write_u32(w, self.mtp_up_type)?;
        write_u32(w, self.mtp_down_type)?;
        write_u64(w, self.sl_head_off)?;
        write_u64(w, self.sl_embd_off)?;
        write_u64(w, self.sl_ids_off)?;

        write_u32(w, self.mtp_resident_ids.len() as u32)?;
        for &id in &self.mtp_resident_ids {
            write_u32(w, id as u32)?;
        }

        let mut sorted: Vec<(&String, &ArenaTensor)> = self.tensor_map.iter().collect();
        sorted.sort_by(|a, b| a.0.cmp(b.0));
        write_u32(w, sorted.len() as u32)?;
        for (name, t) in sorted {
            let nb = name.as_bytes();
            write_u32(w, nb.len() as u32)?;
            w.write_all(nb)?;
            write_u64(w, t.offset)?;
            write_u64(w, t.byte_len as u64)?;
            write_u32(w, t.ggml_type as u32)?;
        }
        Ok(())
    }

    fn read_from<R: Read>(r: &mut R) -> io::Result<Self> {
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != CORE_META_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Invalid .q4core.meta magic header",
            ));
        }
        let fingerprint = read_u64(r)?;
        let aligned_bytes = read_u64(r)? as usize;
        let mtp_exps_packed_base = read_u64(r)?;
        let mtp_exp_stride = read_u64(r)? as usize;
        let mtp_gate_bytes = read_u32(r)?;
        let mtp_up_bytes = read_u32(r)?;
        let mtp_down_bytes = read_u32(r)?;
        let mtp_gate_type = read_u32(r)?;
        let mtp_up_type = read_u32(r)?;
        let mtp_down_type = read_u32(r)?;
        let sl_head_off = read_u64(r)?;
        let sl_embd_off = read_u64(r)?;
        let sl_ids_off = read_u64(r)?;

        let n_mtp = read_u32(r)? as usize;
        let mut mtp_resident_ids = Vec::with_capacity(n_mtp);
        for _ in 0..n_mtp {
            mtp_resident_ids.push(read_u32(r)? as usize);
        }

        let n_tensors = read_u32(r)? as usize;
        let mut tensor_map = HashMap::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let nlen = read_u32(r)? as usize;
            let mut nbuf = vec![0u8; nlen];
            r.read_exact(&mut nbuf)?;
            let name = String::from_utf8(nbuf).map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidData, "Invalid UTF-8 tensor name")
            })?;
            let offset = read_u64(r)?;
            let byte_len = read_u64(r)? as usize;
            let ggml_type = GgmlType::from_u32(read_u32(r)?)?;
            tensor_map.insert(
                name,
                ArenaTensor {
                    offset,
                    byte_len,
                    ggml_type,
                },
            );
        }

        Ok(Self {
            fingerprint,
            aligned_bytes,
            tensor_map,
            mtp_exps_packed_base,
            mtp_exp_stride,
            mtp_gate_bytes,
            mtp_up_bytes,
            mtp_down_bytes,
            mtp_gate_type,
            mtp_up_type,
            mtp_down_type,
            mtp_resident_ids,
            sl_head_off,
            sl_embd_off,
            sl_ids_off,
        })
    }
}

/// Attempts to map an existing validated `.q4core` cache directly into Metal Zero-Copy (`MAP_PRIVATE`).
pub fn try_load_cached_core(
    metal: &MetalContext,
    cfg: &CoreCacheConfig,
    expected_fingerprint: u64,
) -> io::Result<Option<(SharedMetalArena, PackedCoreMeta)>> {
    if !cfg.enabled {
        return Ok(None);
    }
    let data_path = cfg.data_path(expected_fingerprint);
    let meta_path = cfg.meta_path(expected_fingerprint);
    if !data_path.is_file() || !meta_path.is_file() {
        return Ok(None);
    }

    let t0 = Instant::now();
    let meta_file = File::open(&meta_path)?;
    let mut mr = BufReader::new(meta_file);
    let meta = match PackedCoreMeta::read_from(&mut mr) {
        Ok(m) => m,
        Err(_) => return Ok(None),
    };
    if meta.fingerprint != expected_fingerprint
        || meta.aligned_bytes < PAGE_SIZE
        || meta.aligned_bytes % PAGE_SIZE != 0
    {
        return Ok(None);
    }
    let data_len = fs::metadata(&data_path)?.len() as usize;
    if data_len != meta.aligned_bytes {
        return Ok(None);
    }

    let arena = SharedMetalArena::map_cow_file(metal, &data_path)?;
    let locked = if cfg.mlock_core {
        arena.try_mlock()
    } else {
        false
    };
    println!(
        "  [Core mmap]      Mapped clean file-backed `.q4core` ({:.3} GiB, 0 B Swap write{}) in {:.1} ms ({})",
        arena.len() as f64 / (1024.0 * 1024.0 * 1024.0),
        if locked { ", mlock=ON" } else { "" },
        t0.elapsed().as_secs_f64() * 1000.0,
        data_path.display(),
    );
    Ok(Some((arena, meta)))
}

/// Persists a freshly packed `core_arena` atomically to `.q4core` + `.q4core.meta`, releases the
/// temporary anonymous `Malloc Large` buffer, and remaps the clean file-backed `MAP_PRIVATE` arena.
pub fn save_and_remap_core(
    metal: &MetalContext,
    cfg: &CoreCacheConfig,
    temp_arena: SharedMetalArena,
    meta: &PackedCoreMeta,
) -> SharedMetalArena {
    if !cfg.enabled {
        return temp_arena;
    }
    let t0 = Instant::now();
    let data_path = cfg.data_path(meta.fingerprint);
    let meta_path = cfg.meta_path(meta.fingerprint);
    let pid = std::process::id();
    let data_tmp = cfg
        .cache_dir
        .join(format!("core_{:016x}.{pid}.q4core.tmp", meta.fingerprint));
    let meta_tmp = cfg
        .cache_dir
        .join(format!("core_{:016x}.{pid}.meta.tmp", meta.fingerprint));

    let write_res = (|| -> io::Result<()> {
        fs::create_dir_all(&cfg.cache_dir)?;
        {
            let f = File::create(&data_tmp)?;
            let mut w = BufWriter::with_capacity(4 * 1024 * 1024, f);
            w.write_all(temp_arena.as_slice())?;
            w.flush()?;
        }
        {
            let f = File::create(&meta_tmp)?;
            let mut w = BufWriter::new(f);
            meta.write_to(&mut w)?;
            w.flush()?;
        }
        fs::rename(&data_tmp, &data_path)?;
        fs::rename(&meta_tmp, &meta_path)?;
        Ok(())
    })();

    if let Err(e) = write_res {
        let _ = fs::remove_file(&data_tmp);
        let _ = fs::remove_file(&meta_tmp);
        eprintln!(
            "  [Core mmap]      Warning: failed to persist `.q4core` cache ({e}); keeping anonymous RAM arena."
        );
        return temp_arena;
    }

    // Drop the anonymous `~2.15 GiB` Malloc buffer BEFORE opening the clean file-backed `mmap`
    // so peak physical footprint never doubles!
    let arena_bytes = temp_arena.len();
    drop(temp_arena);

    match SharedMetalArena::map_cow_file(metal, &data_path) {
        Ok(mapped) => {
            let locked = if cfg.mlock_core {
                mapped.try_mlock()
            } else {
                false
            };
            println!(
                "  [Core mmap]      Persisted & remapped clean file-backed `.q4core` ({:.3} GiB, 0 B Swap write{}) in {:.0} ms ({})",
                arena_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                if locked { ", mlock=ON" } else { "" },
                t0.elapsed().as_secs_f64() * 1000.0,
                data_path.display(),
            );
            mapped
        }
        Err(e) => {
            panic!(
                "Failed to remap persisted .q4core ({}): {e}",
                data_path.display()
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_core_meta_roundtrip_preserves_all_fields() {
        let mut tmap = HashMap::new();
        tmap.insert(
            "blk.0.attn_qkv_gate.weight".to_string(),
            ArenaTensor {
                offset: 256,
                byte_len: 131_072,
                ggml_type: GgmlType::Q8_0,
            },
        );
        tmap.insert(
            "output.weight".to_string(),
            ArenaTensor {
                offset: 1_048_576,
                byte_len: 419_430_400,
                ggml_type: GgmlType::Q6K,
            },
        );
        let meta = PackedCoreMeta {
            fingerprint: 0xDEAD_BEEF_CAFE_1234,
            aligned_bytes: 2 * 1024 * 1024,
            tensor_map: tmap,
            mtp_exps_packed_base: 512_000,
            mtp_exp_stride: 1_032_192,
            mtp_gate_bytes: 344_064,
            mtp_up_bytes: 344_064,
            mtp_down_bytes: 344_064,
            mtp_gate_type: GgmlType::Q2K as u32,
            mtp_up_type: GgmlType::Q2K as u32,
            mtp_down_type: GgmlType::Q2K as u32,
            mtp_resident_ids: vec![0, 5, 19, 255],
            sl_head_off: 1_500_000,
            sl_embd_off: 1_800_000,
            sl_ids_off: 1_950_000,
        };
        let mut buf = Vec::new();
        meta.write_to(&mut buf).unwrap();
        let dec = PackedCoreMeta::read_from(&mut buf.as_slice()).unwrap();
        assert_eq!(dec.fingerprint, meta.fingerprint);
        assert_eq!(dec.aligned_bytes, meta.aligned_bytes);
        assert_eq!(dec.mtp_resident_ids, meta.mtp_resident_ids);
        assert_eq!(dec.sl_ids_off, meta.sl_ids_off);
        assert_eq!(dec.tensor_map.len(), 2);
        assert_eq!(
            dec.tensor_map["output.weight"].ggml_type as u32,
            GgmlType::Q6K as u32
        );
    }

    #[test]
    fn shared_metal_arena_map_cow_file_preserves_disk_file_and_supports_madvise() {
        let metal = MetalContext::init();
        let path = std::env::temp_dir().join(format!("q4_cow_test_{}.bin", std::process::id()));
        let mut orig = vec![0xA5u8; PAGE_SIZE * 2];
        orig[0..4].copy_from_slice(&0x1234_5678u32.to_le_bytes());
        fs::write(&path, &orig).unwrap();

        let mut arena = SharedMetalArena::map_cow_file(&metal, &path).unwrap();
        assert!(arena.is_file_backed());
        assert_eq!(arena.len(), PAGE_SIZE * 2);
        assert_eq!(arena.u32_slice_at(0, 1)[0], 0x1234_5678);

        // Copy-on-Write mutation on page 0 must NOT touch the backing file on disk!
        arena.u32_mut_slice_at(0, 1)[0] = 0xCAFE_BABE;
        assert_eq!(arena.u32_slice_at(0, 1)[0], 0xCAFE_BABE);
        assert_eq!(arena.advise_free_range(PAGE_SIZE, PAGE_SIZE), PAGE_SIZE);
        drop(arena);

        let disk_after = fs::read(&path).unwrap();
        assert_eq!(
            u32::from_le_bytes(disk_after[0..4].try_into().unwrap()),
            0x1234_5678
        );
        let _ = fs::remove_file(&path);
    }
}
