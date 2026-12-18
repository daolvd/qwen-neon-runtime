#![allow(dead_code)]

use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};

pub const PAGE_SIZE: usize = 16_384;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Q8K = 15,
    IQ2XXS = 16,
    IQ2XS = 17,
    IQ3XXS = 18,
    IQ1S = 19,
    IQ4NL = 20,
    IQ3S = 21,
    IQ2S = 22,
    IQ4XS = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    IQ1M = 29,
    BF16 = 30,
    Q2_0 = 42,
}

impl GgmlType {
    pub fn from_u32(v: u32) -> io::Result<Self> {
        let t = match v {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            9 => Self::Q8_1,
            10 => Self::Q2K,
            11 => Self::Q3K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            15 => Self::Q8K,
            16 => Self::IQ2XXS,
            17 => Self::IQ2XS,
            18 => Self::IQ3XXS,
            19 => Self::IQ1S,
            20 => Self::IQ4NL,
            21 => Self::IQ3S,
            22 => Self::IQ2S,
            23 => Self::IQ4XS,
            24 => Self::I8,
            25 => Self::I16,
            26 => Self::I32,
            27 => Self::I64,
            28 => Self::F64,
            29 => Self::IQ1M,
            30 => Self::BF16,
            42 => Self::Q2_0,
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Unsupported GGML type id: {v}"),
                ))
            }
        };
        Ok(t)
    }

    /// Returns `(block_bytes, block_elements)` for exact byte-size calculation.
    pub const fn block_geometry(self) -> (usize, usize) {
        match self {
            Self::F32 | Self::I32 => (4, 1),
            Self::F16 | Self::BF16 | Self::I16 => (2, 1),
            Self::F64 | Self::I64 => (8, 1),
            Self::I8 => (1, 1),
            Self::Q4_0 | Self::IQ4NL => (18, 32),
            Self::Q2_0 => (18, 64),
            Self::Q4_1 => (20, 32),
            Self::Q5_0 => (22, 32),
            Self::Q5_1 => (24, 32),
            Self::Q8_0 => (34, 32),
            Self::Q8_1 => (36, 32),
            Self::Q2K => (84, 256),
            Self::Q3K | Self::IQ3S => (110, 256),
            Self::Q4K => (144, 256),
            Self::Q5K => (176, 256),
            Self::Q6K => (210, 256),
            Self::Q8K => (292, 256),
            Self::IQ2XXS => (66, 256),
            Self::IQ2XS => (74, 256),
            Self::IQ3XXS => (98, 256),
            Self::IQ1S => (50, 256),
            Self::IQ2S => (82, 256),
            Self::IQ4XS => (136, 256),
            Self::IQ1M => (56, 256),
        }
    }

    pub const fn row_bytes(self, n_cols: usize) -> usize {
        let (bb, be) = self.block_geometry();
        (n_cols / be) * bb
    }
}

#[derive(Debug, Clone)]
pub enum MetadataValue {
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    String(String),
    ArrayLen(usize),
    U64Array(Vec<u64>),
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<usize>,
    pub ggml_type: GgmlType,
    pub rel_offset: u64,
    pub abs_offset: u64,
    pub byte_len: usize,
}

impl TensorInfo {
    pub fn num_elements(&self) -> usize {
        self.dims.iter().copied().product()
    }
}

extern "C" {
    fn mmap(
        addr: *mut core::ffi::c_void,
        len: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut core::ffi::c_void;
    fn munmap(addr: *mut core::ffi::c_void, len: usize) -> i32;
    fn pread(fd: i32, buf: *mut core::ffi::c_void, nbyte: usize, offset: i64) -> isize;
}

const PROT_READ: i32 = 0x01;
const MAP_SHARED: i32 = 0x0001;
const MAP_FAILED_ISIZE: isize = -1;

pub struct MmapRegion {
    ptr: *const u8,
    len: usize,
}

unsafe impl Send for MmapRegion {}
unsafe impl Sync for MmapRegion {}

impl MmapRegion {
    pub fn map_file(file: &File) -> io::Result<Self> {
        let len = file.metadata()?.len() as usize;
        if len == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Cannot mmap empty file",
            ));
        }
        let raw = unsafe {
            mmap(
                core::ptr::null_mut(),
                len,
                PROT_READ,
                MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        if raw as isize == MAP_FAILED_ISIZE {
            return Err(io::Error::last_os_error());
        }
        Ok(Self {
            ptr: raw as *const u8,
            len,
        })
    }

    #[inline]
    pub fn slice(&self, offset: usize, byte_len: usize) -> &[u8] {
        assert!(offset + byte_len <= self.len, "Mmap slice out of bounds");
        unsafe { core::slice::from_raw_parts(self.ptr.add(offset), byte_len) }
    }
}

impl Drop for MmapRegion {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            unsafe {
                munmap(self.ptr as *mut core::ffi::c_void, self.len);
            }
        }
    }
}

pub struct GgufFile {
    pub path: PathBuf,
    pub file: File,
    pub version: u32,
    pub alignment: usize,
    pub data_start: u64,
    pub kv: HashMap<String, MetadataValue>,
    pub tensors: HashMap<String, TensorInfo>,
    pub tensor_order: Vec<String>,
}

fn read_u8(r: &mut impl Read) -> io::Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}
fn read_u16(r: &mut impl Read) -> io::Result<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}
fn read_u32(r: &mut impl Read) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}
fn read_i32(r: &mut impl Read) -> io::Result<i32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(i32::from_le_bytes(b))
}
fn read_u64(r: &mut impl Read) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}
fn read_i64(r: &mut impl Read) -> io::Result<i64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(i64::from_le_bytes(b))
}
fn read_f32(r: &mut impl Read) -> io::Result<f32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(f32::from_le_bytes(b))
}
fn read_f64(r: &mut impl Read) -> io::Result<f64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(f64::from_le_bytes(b))
}
fn read_string(r: &mut impl Read) -> io::Result<String> {
    let len = read_u64(r)? as usize;
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn skip_or_parse_val(
    r: &mut impl Read,
    vtype: u32,
    keep_arrays: bool,
) -> io::Result<MetadataValue> {
    match vtype {
        0 | 1 => Ok(MetadataValue::U32(read_u8(r)? as u32)),
        2 | 3 => Ok(MetadataValue::U32(read_u16(r)? as u32)),
        4 => Ok(MetadataValue::U32(read_u32(r)?)),
        5 => Ok(MetadataValue::I32(read_i32(r)?)),
        6 => Ok(MetadataValue::F32(read_f32(r)?)),
        7 => Ok(MetadataValue::Bool(read_u8(r)? != 0)),
        8 => Ok(MetadataValue::String(read_string(r)?)),
        9 => {
            let atype = read_u32(r)?;
            let alen = read_u64(r)? as usize;
            if keep_arrays && alen <= 64 && matches!(atype, 4 | 5 | 10 | 11) {
                let mut out = Vec::with_capacity(alen);
                for _ in 0..alen {
                    let v = match atype {
                        4 => read_u32(r)? as u64,
                        5 => read_i32(r)? as u64,
                        10 => read_u64(r)?,
                        11 => read_i64(r)? as u64,
                        _ => 0,
                    };
                    out.push(v);
                }
                Ok(MetadataValue::U64Array(out))
            } else {
                for _ in 0..alen {
                    let _ = skip_or_parse_val(r, atype, false)?;
                }
                Ok(MetadataValue::ArrayLen(alen))
            }
        }
        10 => Ok(MetadataValue::U64(read_u64(r)?)),
        11 => Ok(MetadataValue::I64(read_i64(r)?)),
        12 => Ok(MetadataValue::F64(read_f64(r)?)),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Unknown GGUF value type {vtype}"),
        )),
    }
}

impl GgufFile {
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path)?;
        let mut reader = io::BufReader::with_capacity(256 * 1024, &file);

        let mut magic = [0u8; 4];
        reader.read_exact(&mut magic)?;
        if &magic != b"GGUF" {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Invalid GGUF magic",
            ));
        }
        let version = read_u32(&mut reader)?;
        let n_tensors = read_u64(&mut reader)? as usize;
        let n_kv = read_u64(&mut reader)? as usize;

        let mut kv = HashMap::with_capacity(n_kv);
        for _ in 0..n_kv {
            let k = read_string(&mut reader)?;
            let vt = read_u32(&mut reader)?;
            let keep = k.contains("ple.") || k.contains("rope.") || k.contains("recurrent");
            let val = skip_or_parse_val(&mut reader, vt, keep)?;
            kv.insert(k, val);
        }

        let alignment = match kv.get("general.alignment") {
            Some(MetadataValue::U32(a)) => *a as usize,
            Some(MetadataValue::U64(a)) => *a as usize,
            _ => 32,
        };

        let mut raw_tensors = Vec::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = read_string(&mut reader)?;
            let n_dims = read_u32(&mut reader)? as usize;
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(read_u64(&mut reader)? as usize);
            }
            let ggml_type = GgmlType::from_u32(read_u32(&mut reader)?)?;
            let rel_offset = read_u64(&mut reader)?;
            let n_elems: usize = dims.iter().copied().product();
            let (bb, be) = ggml_type.block_geometry();
            let byte_len = (n_elems / be) * bb;
            raw_tensors.push((name, dims, ggml_type, rel_offset, byte_len));
        }

        let header_pos = reader.stream_position()?;
        let data_start =
            ((header_pos + alignment as u64 - 1) / alignment as u64) * alignment as u64;

        let mut tensors = HashMap::with_capacity(n_tensors);
        let mut tensor_order = Vec::with_capacity(n_tensors);
        for (name, dims, ggml_type, rel_offset, byte_len) in raw_tensors {
            tensor_order.push(name.clone());
            tensors.insert(
                name.clone(),
                TensorInfo {
                    name,
                    dims,
                    ggml_type,
                    rel_offset,
                    abs_offset: data_start + rel_offset,
                    byte_len,
                },
            );
        }

        Ok(Self {
            path,
            file,
            version,
            alignment,
            data_start,
            kv,
            tensors,
            tensor_order,
        })
    }

    pub fn read_tensor_bytes(&self, name: &str) -> io::Result<Vec<u8>> {
        let info = self.tensors.get(name).ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, format!("Tensor not found: {name}"))
        })?;
        let mut out = vec![0u8; info.byte_len];
        let n = unsafe {
            pread(
                self.file.as_raw_fd(),
                out.as_mut_ptr() as *mut core::ffi::c_void,
                info.byte_len,
                info.abs_offset as i64,
            )
        };
        if n != info.byte_len as isize {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!(
                    "Short pread for tensor {name}: got {n} of {}",
                    info.byte_len
                ),
            ));
        }
        Ok(out)
    }
}

/// Discovers sibling GGUF shards (`*-00001-of-0000N.gguf` .. `*-0000N-of-0000N.gguf`) in the same directory.
pub fn discover_gguf_shards(primary: impl AsRef<Path>) -> Vec<PathBuf> {
    let primary = primary.as_ref();
    let mut out: Vec<PathBuf> = vec![primary.to_path_buf()];
    let Some(fname) = primary.file_name().and_then(|s| s.to_str()) else {
        return out;
    };
    let Some(stem) = fname.strip_suffix(".gguf") else {
        return out;
    };
    let Some((left, total_str)) = stem.rsplit_once("-of-") else {
        return out;
    };
    let Some((prefix, idx_str)) = left.rsplit_once('-') else {
        return out;
    };
    let Ok(total) = total_str.parse::<usize>() else {
        return out;
    };
    if total == 0
        || total > 64
        || idx_str.is_empty()
        || !idx_str.chars().all(|c| c.is_ascii_digit())
    {
        return out;
    }
    let width = idx_str.len();
    let parent = primary.parent().unwrap_or_else(|| Path::new("."));
    let primary_canon = std::fs::canonicalize(primary).ok();
    for k in 1..=total {
        let cand = parent.join(format!("{prefix}-{k:0width$}-of-{total:0width$}.gguf"));
        if cand.exists() {
            let cand_canon = std::fs::canonicalize(&cand).ok();
            let dup = out.iter().any(|p| {
                p == &cand || (cand_canon.is_some() && std::fs::canonicalize(p).ok() == cand_canon)
            }) || (primary_canon.is_some() && cand_canon == primary_canon);
            if !dup {
                out.push(cand);
            }
        }
    }
    out
}

/// Multi-Shard GGUF container supporting 1-shard, 2-shard, or N-shard `Q4_K_M`/`IQ3_XXS` models seamlessly!
pub struct MultiShardGguf {
    pub shards: Vec<GgufFile>,
    pub tensor_to_shard: HashMap<String, usize>,
    pub tensor_order: Vec<(usize, String)>,
}

impl MultiShardGguf {
    pub fn open_with_extra(
        primary: impl AsRef<Path>,
        extra_shard: Option<&Path>,
    ) -> io::Result<Self> {
        extern "C" {
            fn fcntl(fd: i32, cmd: i32, ...) -> i32;
        }
        const F_NOCACHE: i32 = 48;

        let mut paths = discover_gguf_shards(primary.as_ref());
        if let Some(extra) = extra_shard {
            if extra.exists() {
                let extra_canon = std::fs::canonicalize(extra).ok();
                let dup = paths.iter().any(|p| {
                    p == extra
                        || (extra_canon.is_some() && std::fs::canonicalize(p).ok() == extra_canon)
                });
                if !dup {
                    paths.push(extra.to_path_buf());
                }
            }
        }

        let mut shards = Vec::with_capacity(paths.len());
        let mut tensor_to_shard = HashMap::new();
        let mut tensor_order = Vec::new();
        for p in paths {
            let gf = GgufFile::open(&p)?;
            unsafe {
                fcntl(gf.file.as_raw_fd(), F_NOCACHE, 1i32);
            }
            let sidx = shards.len();
            for name in &gf.tensor_order {
                if !tensor_to_shard.contains_key(name) {
                    tensor_to_shard.insert(name.clone(), sidx);
                    tensor_order.push((sidx, name.clone()));
                }
            }
            shards.push(gf);
        }
        Ok(Self {
            shards,
            tensor_to_shard,
            tensor_order,
        })
    }

    pub fn contains_key(&self, name: &str) -> bool {
        self.tensor_to_shard.contains_key(name)
    }

    pub fn get_tensor(&self, name: &str) -> Option<(usize, &TensorInfo)> {
        let &sidx = self.tensor_to_shard.get(name)?;
        let info = self.shards[sidx].tensors.get(name)?;
        Some((sidx, info))
    }

    pub fn read_tensor_bytes(&self, name: &str) -> io::Result<Vec<u8>> {
        let &sidx = self.tensor_to_shard.get(name).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::NotFound,
                format!(
                    "Tensor not found across {} shards: {name}",
                    self.shards.len()
                ),
            )
        })?;
        self.shards[sidx].read_tensor_bytes(name)
    }
}

/// Header descriptor for each layer in our 16KB-aligned `.q4exp` container.
/// Ensures 1 expert (`gate + up + down` contiguous) = 1 single 16KB-aligned `pread(F_NOCACHE)`.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct Q4ExpLayerMeta {
    pub layer_base_offset: u64,
    pub aligned_expert_stride: u32,
    pub raw_expert_bytes: u32,
    pub gate_bytes: u32,
    pub up_bytes: u32,
    pub down_bytes: u32,
    pub gate_type: u32,
    pub up_type: u32,
    pub down_type: u32,
}

pub const Q4EXP_MAGIC: &[u8; 8] = b"Q4EXP001";

#[derive(Debug, Clone)]
pub struct Q4ExpHeader {
    pub num_layers: usize,
    pub num_experts: usize,
    pub hidden_size: usize,
    pub inter_size: usize,
    pub layers: Vec<Q4ExpLayerMeta>,
}

impl Q4ExpHeader {
    pub fn write_to(&self, f: &mut File) -> io::Result<()> {
        f.seek(SeekFrom::Start(0))?;
        let mut header_page = vec![0u8; PAGE_SIZE];
        let mut cur = io::Cursor::new(&mut header_page[..]);
        cur.write_all(Q4EXP_MAGIC)?;
        cur.write_all(&(self.num_layers as u32).to_le_bytes())?;
        cur.write_all(&(self.num_experts as u32).to_le_bytes())?;
        cur.write_all(&(self.hidden_size as u32).to_le_bytes())?;
        cur.write_all(&(self.inter_size as u32).to_le_bytes())?;
        for m in &self.layers {
            cur.write_all(&m.layer_base_offset.to_le_bytes())?;
            cur.write_all(&m.aligned_expert_stride.to_le_bytes())?;
            cur.write_all(&m.raw_expert_bytes.to_le_bytes())?;
            cur.write_all(&m.gate_bytes.to_le_bytes())?;
            cur.write_all(&m.up_bytes.to_le_bytes())?;
            cur.write_all(&m.down_bytes.to_le_bytes())?;
            cur.write_all(&m.gate_type.to_le_bytes())?;
            cur.write_all(&m.up_type.to_le_bytes())?;
            cur.write_all(&m.down_type.to_le_bytes())?;
        }
        f.write_all(&header_page)
    }

    pub fn read_from(path: impl AsRef<Path>) -> io::Result<Self> {
        let mut f = File::open(path)?;
        let mut page = [0u8; PAGE_SIZE];
        f.read_exact(&mut page)?;
        let mut cur = io::Cursor::new(&page[..]);
        let mut magic = [0u8; 8];
        cur.read_exact(&mut magic)?;
        if &magic != Q4EXP_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Bad Q4EXP magic",
            ));
        }
        let num_layers = read_u32(&mut cur)? as usize;
        let num_experts = read_u32(&mut cur)? as usize;
        let hidden_size = read_u32(&mut cur)? as usize;
        let inter_size = read_u32(&mut cur)? as usize;
        let mut layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            layers.push(Q4ExpLayerMeta {
                layer_base_offset: read_u64(&mut cur)?,
                aligned_expert_stride: read_u32(&mut cur)?,
                raw_expert_bytes: read_u32(&mut cur)?,
                gate_bytes: read_u32(&mut cur)?,
                up_bytes: read_u32(&mut cur)?,
                down_bytes: read_u32(&mut cur)?,
                gate_type: read_u32(&mut cur)?,
                up_type: read_u32(&mut cur)?,
                down_type: read_u32(&mut cur)?,
            });
        }
        Ok(Self {
            num_layers,
            num_experts,
            hidden_size,
            inter_size,
            layers,
        })
    }
}

/// Streaming Multi-Shard GGUF -> 16KB-aligned `.q4exp` repacker (`< 400 MB` peak RAM).
/// Automatically discovers all sibling shards (`*-00001-of-0000N.gguf` .. `0000N`) for `IQ3_XXS`, `Q4_K_M`, etc.!
pub fn repack_gguf_experts_to_q4exp(
    gguf_path: impl AsRef<Path>,
    out_path: impl AsRef<Path>,
    num_layers: usize,
    num_experts: usize,
) -> io::Result<Q4ExpHeader> {
    extern "C" {
        fn fcntl(fd: i32, cmd: i32, ...) -> i32;
    }
    const F_NOCACHE: i32 = 48;

    let multi = MultiShardGguf::open_with_extra(gguf_path.as_ref(), None)?;
    if multi.shards.len() > 1 {
        println!(
            "  [Repack] Auto-discovered {} GGUF shards for multi-shard expert extraction.",
            multi.shards.len()
        );
    }
    let mut out = OpenOptions::new()
        .create(true)
        .truncate(true)
        .read(true)
        .write(true)
        .open(out_path)?;
    unsafe {
        fcntl(out.as_raw_fd(), F_NOCACHE, 1i32);
    }

    let mut cur_offset = PAGE_SIZE as u64; // Reserve first 16KB page for header
    let mut layers_meta = Vec::with_capacity(num_layers);

    out.seek(SeekFrom::Start(cur_offset))?;
    for l in 0..num_layers {
        let gate_name = format!("blk.{l}.ffn_gate_exps.weight");
        let up_name = format!("blk.{l}.ffn_up_exps.weight");
        let down_name = format!("blk.{l}.ffn_down_exps.weight");

        let (_, g_info) = multi.get_tensor(&gate_name).ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, format!("Missing {gate_name}"))
        })?;
        let (_, u_info) = multi
            .get_tensor(&up_name)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("Missing {up_name}")))?;
        let (_, d_info) = multi.get_tensor(&down_name).ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, format!("Missing {down_name}"))
        })?;

        let gate_per_exp = g_info.byte_len / num_experts;
        let up_per_exp = u_info.byte_len / num_experts;
        let down_per_exp = d_info.byte_len / num_experts;
        let raw_exp = gate_per_exp + up_per_exp + down_per_exp;
        let aligned_stride = ((raw_exp + PAGE_SIZE - 1) / PAGE_SIZE) * PAGE_SIZE;

        let gate_all = multi.read_tensor_bytes(&gate_name)?;
        let up_all = multi.read_tensor_bytes(&up_name)?;
        let down_all = multi.read_tensor_bytes(&down_name)?;

        let mut slot_buf = vec![0u8; aligned_stride];
        for e in 0..num_experts {
            slot_buf.fill(0);
            let g_src = &gate_all[e * gate_per_exp..(e + 1) * gate_per_exp];
            let u_src = &up_all[e * up_per_exp..(e + 1) * up_per_exp];
            let d_src = &down_all[e * down_per_exp..(e + 1) * down_per_exp];
            slot_buf[0..gate_per_exp].copy_from_slice(g_src);
            slot_buf[gate_per_exp..gate_per_exp + up_per_exp].copy_from_slice(u_src);
            slot_buf[gate_per_exp + up_per_exp..raw_exp].copy_from_slice(d_src);
            out.write_all(&slot_buf)?;
        }

        layers_meta.push(Q4ExpLayerMeta {
            layer_base_offset: cur_offset,
            aligned_expert_stride: aligned_stride as u32,
            raw_expert_bytes: raw_exp as u32,
            gate_bytes: gate_per_exp as u32,
            up_bytes: up_per_exp as u32,
            down_bytes: down_per_exp as u32,
            gate_type: g_info.ggml_type as u32,
            up_type: u_info.ggml_type as u32,
            down_type: d_info.ggml_type as u32,
        });
        cur_offset += (aligned_stride * num_experts) as u64;
    }

    let hdr = Q4ExpHeader {
        num_layers,
        num_experts,
        hidden_size: 2048,
        inter_size: 512,
        layers: layers_meta,
    };
    hdr.write_to(&mut out)?;
    out.sync_all()?;
    Ok(hdr)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_discover_gguf_shards_and_q4km_dequant_rows() {
        // 1) Multi-shard discovery pattern on synthetic temp dir
        let dir = std::env::temp_dir().join("qwen4_c12_shard_test");
        let _ = std::fs::create_dir_all(&dir);
        let s1 = dir.join("Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf");
        let s2 = dir.join("Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf");
        let s3 = dir.join("Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf");
        let _ = std::fs::write(&s1, b"");
        let _ = std::fs::write(&s2, b"");
        let _ = std::fs::write(&s3, b"");
        let found = discover_gguf_shards(&s1);
        assert_eq!(
            found.len(),
            3,
            "Expected 3 discovered shards, got {:?}",
            found
        );
        let _ = std::fs::remove_dir_all(&dir);

        // 2) Verify `dequant_row_f32` matches `dot_quant_row_neon` & exact formulas for `Q4_0`, `Q8_0`, `IQ4_NL`, `Q4_K`, `Q6_K`, `BF16`!
        let mut x_f32 = [0.0f32; 256];
        for (i, v) in x_f32.iter_mut().enumerate() {
            *v = ((i as f32) - 128.0) * 0.01;
        }
        let mut x_q8 = [crate::quant_neon::ActQ8Block {
            qs: [0; 32],
            d: 0.0,
            sum_q: 0,
        }; 8];
        crate::quant_neon::quantize_row_q8(&x_f32, &mut x_q8);
        // Reconstruct exact dequantized `x_q8` so `dot(dequant(row), x_exact)` is BIT-EXACT against `dot_quant_row_neon`!
        let mut x_exact = [0.0f32; 256];
        for b in 0..8 {
            for j in 0..32 {
                x_exact[b * 32 + j] = (x_q8[b].qs[j] as f32) * x_q8[b].d;
            }
        }

        // BF16 round-trip
        let mut bf_raw = vec![0u8; 512];
        for i in 0..256 {
            let b = crate::quant_neon::f32_to_bf16(x_f32[i]).to_le_bytes();
            bf_raw[2 * i] = b[0];
            bf_raw[2 * i + 1] = b[1];
        }
        let mut bf_out = [0.0f32; 256];
        crate::quant_neon::dequant_row_f32(GgmlType::BF16, &bf_raw, &mut bf_out);
        for i in 0..256 {
            assert!((bf_out[i] - x_f32[i]).abs() < 0.02, "BF16 mismatch at {i}");
        }

        // Q4_0 / Q8_0 / IQ4_NL / IQ4_XS / Q4_K / Q5_K / Q6_K dot consistency (`dot(dequant(row), x) ≈ dot_quant_row_neon(row, x_q8)`)
        for &gtype in &[
            GgmlType::Q2_0,
            GgmlType::Q4_0,
            GgmlType::Q8_0,
            GgmlType::IQ4NL,
            GgmlType::IQ4XS,
            GgmlType::Q2K,
            GgmlType::Q3K,
            GgmlType::Q4K,
            GgmlType::Q5K,
            GgmlType::Q6K,
        ] {
            let rb = gtype.row_bytes(256);
            let mut raw = vec![0u8; rb];
            for (i, b) in raw.iter_mut().enumerate() {
                *b = ((i * 53 + 17) & 0xFF) as u8;
            }
            // Write valid finite f16 scales (`0x3800 = 0.5`) at block scale offsets so no NaN/Inf!
            match gtype {
                GgmlType::Q2_0 => {
                    for b in 0..4 {
                        raw[b * 18] = 0x00;
                        raw[b * 18 + 1] = 0x38;
                    }
                }
                GgmlType::Q4_0 | GgmlType::IQ4NL => {
                    for b in 0..8 {
                        raw[b * 18] = 0x00;
                        raw[b * 18 + 1] = 0x38;
                    }
                }
                GgmlType::Q8_0 => {
                    for b in 0..8 {
                        raw[b * 34] = 0x00;
                        raw[b * 34 + 1] = 0x34;
                    }
                }
                GgmlType::IQ4XS => {
                    raw[0] = 0x00;
                    raw[1] = 0x34;
                }
                GgmlType::Q2K => {
                    raw[80] = 0x00;
                    raw[81] = 0x34;
                    raw[82] = 0x00;
                    raw[83] = 0x30;
                }
                GgmlType::Q3K => {
                    raw[108] = 0x00;
                    raw[109] = 0x34;
                }
                GgmlType::Q4K | GgmlType::Q5K => {
                    raw[0] = 0x00;
                    raw[1] = 0x34;
                    raw[2] = 0x00;
                    raw[3] = 0x30;
                }
                GgmlType::Q6K => {
                    raw[208] = 0x00;
                    raw[209] = 0x34;
                }
                _ => {}
            }
            let mut w_f32 = [0.0f32; 256];
            crate::quant_neon::dequant_row_f32(gtype, &raw, &mut w_f32);
            let dot_ref: f32 = w_f32.iter().zip(x_exact.iter()).map(|(a, b)| a * b).sum();
            let dot_q8 = crate::quant_neon::dot_quant_row_neon(gtype, &raw, &x_exact, &x_q8);
            let rel = (dot_ref - dot_q8).abs() / dot_ref.abs().max(1.0);
            assert!(
                rel < 1e-4,
                "{gtype:?} dequant mismatch: ref={dot_ref}, q8={dot_q8}, rel={rel}"
            );
        }
    }
}
