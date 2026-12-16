//! Zero-copy `F_NOCACHE` loaders for `mmproj-F16.gguf` (`Qwen4-35B-A3B` Vision Tower + `qwen3vl_merger`).
//!
//! Provides two loading modes with identical numerical output:
//! 1. [`StreamingVisionSource`]: Double-buffered Layer-Streaming (~74 MiB peak RAM, 0 B repack,
//!    0 B SSD write), overlapping 4-thread NVMe `pread(F_NOCACHE)` with Apple Metal GPU execution.
//! 2. [`VisionWeights`]: Full-resident loader (~846 MiB Metal arena) for `keep_pinned = true`
//!    on high-RAM machines and CPU FP32 reference verification (`verify-vision`).
//!
//! Reads ALL architecture hyperparameters dynamically from GGUF metadata (zero hardcoded dims).

use std::collections::HashMap;
use std::fs::File;
use std::io;
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::time::Instant;

use crate::gguf::{GgmlType, GgufFile, MetadataValue, PAGE_SIZE};
use crate::metal_backend::{MetalContext, SharedMetalArena};
use crate::quant_neon::f16_to_f32;

use super::preprocess::f32_to_f16_bits;

const ALIGN_METAL: usize = 256;
const F_NOCACHE: i32 = 48;

extern "C" {
    fn fcntl(fd: i32, cmd: i32, ...) -> i32;
    fn pread(fd: i32, buf: *mut core::ffi::c_void, nbyte: usize, offset: i64) -> isize;
}

#[inline]
const fn align_up(x: usize, a: usize) -> usize {
    (x + a - 1) & !(a - 1)
}

/// Reads exactly `len` bytes from `fd` starting at `offset` into `dst`, retrying short reads and `EINTR`.
///
/// # Safety
/// `dst` must point to a valid writable allocation of at least `len` bytes that is not concurrently
/// read or written by any other CPU thread or GPU command buffer.
unsafe fn pread_exact_raw(fd: i32, dst: *mut u8, len: usize, offset: u64) -> io::Result<()> {
    let mut done = 0usize;
    while done < len {
        // SAFETY: Caller guarantees `[dst .. dst + len)` is uniquely writable; `done < len`.
        let n = unsafe {
            pread(
                fd,
                dst.add(done) as *mut core::ffi::c_void,
                len - done,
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
                format!("Short pread at offset {offset}: got {done} of {len} bytes"),
            ));
        }
        done += n as usize;
    }
    Ok(())
}

/// Vision tower hyperparameters parsed dynamically from `mmproj-F16.gguf` KV metadata.
#[derive(Clone, Debug)]
pub struct VisionModelSpec {
    pub num_layers: usize,
    pub embed_dim: usize,
    pub ffn_dim: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub patch_size: usize,
    pub spatial_merge_size: usize,
    pub projection_dim: usize,
    pub image_size: usize,
    pub pos_grid_side: usize,
    pub ln_eps: f32,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
}

#[derive(Clone, Copy, Debug)]
pub struct VitTensorRef {
    pub offset: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct VitBlockWeights {
    pub ln1_w: VitTensorRef,
    pub ln1_b: VitTensorRef,
    pub attn_qkv_w: VitTensorRef,
    pub attn_qkv_b: VitTensorRef,
    pub attn_out_w: VitTensorRef,
    pub attn_out_b: VitTensorRef,
    pub ln2_w: VitTensorRef,
    pub ln2_b: VitTensorRef,
    pub ffn_up_w: VitTensorRef,
    pub ffn_up_b: VitTensorRef,
    pub ffn_down_w: VitTensorRef,
    pub ffn_down_b: VitTensorRef,
}

/// Byte offsets of `post_ln` and `qwen3vl_merger` tensors inside a Metal weight/staging arena.
#[derive(Clone, Copy, Debug)]
pub struct VitMergerRefs {
    pub post_ln_w: VitTensorRef,
    pub post_ln_b: VitTensorRef,
    pub mm0_w: VitTensorRef,
    pub mm0_b: VitTensorRef,
    pub mm2_w: VitTensorRef,
    pub mm2_b: VitTensorRef,
}

#[derive(Clone, Copy, Debug)]
struct DiskTensorSpan {
    abs_offset: u64,
    byte_len: usize,
}

struct StreamingLayerMeta {
    /// Pre-packed 256B-aligned small tensors (`~58 KiB`) kept in RAM and copied into the active slot.
    small_blob: Vec<u8>,
    ln1_w_off: usize,
    ln1_b_off: usize,
    attn_qkv_b_off: usize,
    attn_out_b_off: usize,
    ln2_w_off: usize,
    ln2_b_off: usize,
    ffn_up_b_off: usize,
    ffn_down_b_off: usize,
    attn_qkv_w: DiskTensorSpan,
    attn_out_w: DiskTensorSpan,
    ffn_up_w: DiskTensorSpan,
    ffn_down_w: DiskTensorSpan,
}

struct StreamingMergerMeta {
    small_blob: Vec<u8>,
    post_ln_w_off: usize,
    post_ln_b_off: usize,
    mm0_b_off: usize,
    mm2_b_off: usize,
    mm0_w: DiskTensorSpan,
    mm2_w: DiskTensorSpan,
}

/// Lightweight streaming handle to `mmproj-F16.gguf` (`~13.5 MiB` resident before staging).
/// Streams 4 large F16 matrices per layer into a `~60–64 MiB` double-buffered `SharedMetalArena`
/// via parallel `F_NOCACHE` `pread` overlapped with Apple Metal GPU execution (`0 B` SSD writes).
pub struct StreamingVisionSource {
    pub spec: VisionModelSpec,
    file: File,
    /// Small Metal arena (`~1.8 MiB`) holding `patch_w_sum` and `patch_b` for step-0 patch embed.
    pub small_arena: SharedMetalArena,
    pub patch_w_sum: VitTensorRef,
    pub patch_b: VitTensorRef,
    /// Learned `pos_grid_side x pos_grid_side` (`48x48`) `F32` position embedding table (`~10.1 MiB`).
    pub pos_embd_f32: Vec<f32>,
    layers: Vec<StreamingLayerMeta>,
    merger: StreamingMergerMeta,
    /// Size in bytes of one ping-pong layer slot (rounded up to `PAGE_SIZE`).
    pub slot_bytes: usize,
    /// Total bytes needed when reusing the staging arena for `post_ln` + `mm.0` + `mm.2`.
    pub merger_total_bytes: usize,
    /// Required byte size of the unified staging `SharedMetalArena` (`max(2 * slot_bytes, merger_total_bytes)`).
    pub staging_bytes: usize,
    pub open_ms: f64,
}

/// Complete `mmproj-F16.gguf` weights packed 256B-aligned in a single Zero-Copy `SharedMetalArena`.
pub struct VisionWeights {
    pub spec: VisionModelSpec,
    pub weight_arena: SharedMetalArena,
    /// Pre-summed temporal `Conv3D(t=2)` static-image patch matrix: `w0 + w1` in `F16 [embed_dim, 3*P*P]`.
    pub patch_w_sum: VitTensorRef,
    pub patch_b: VitTensorRef,
    /// Learned `pos_grid_side x pos_grid_side` (`48x48 = 2304`) `F32` position embedding table in RAM
    /// for exact sub-millisecond bilinear interpolation (`ALIGN_CORNERS`).
    pub pos_embd_f32: Vec<f32>,
    pub blocks: Vec<VitBlockWeights>,
    pub post_ln_w: VitTensorRef,
    pub post_ln_b: VitTensorRef,
    pub mm0_w: VitTensorRef,
    pub mm0_b: VitTensorRef,
    pub mm2_w: VitTensorRef,
    pub mm2_b: VitTensorRef,
    pub load_ms: f64,
}

fn kv_usize(gguf: &GgufFile, key: &str, default: usize) -> usize {
    match gguf.kv.get(key) {
        Some(MetadataValue::U32(v)) => *v as usize,
        Some(MetadataValue::I32(v)) if *v >= 0 => *v as usize,
        Some(MetadataValue::U64(v)) => *v as usize,
        _ => default,
    }
}

fn kv_f32(gguf: &GgufFile, key: &str, default: f32) -> f32 {
    match gguf.kv.get(key) {
        Some(MetadataValue::F32(v)) => *v,
        Some(MetadataValue::F64(v)) => *v as f32,
        _ => default,
    }
}

struct CommonVisionPrelude {
    spec: VisionModelSpec,
    pos_embd_f32: Vec<f32>,
    patch_sum_bytes: Vec<u8>,
}

fn parse_vision_prelude(gguf: &GgufFile) -> io::Result<CommonVisionPrelude> {
    let num_layers = kv_usize(gguf, "clip.vision.block_count", 27);
    let embed_dim = kv_usize(gguf, "clip.vision.embedding_length", 1152);
    let ffn_dim = kv_usize(gguf, "clip.vision.feed_forward_length", 4304);
    let num_heads = kv_usize(gguf, "clip.vision.attention.head_count", 16);
    let patch_size = kv_usize(gguf, "clip.vision.patch_size", 16);
    let spatial_merge_size = kv_usize(gguf, "clip.vision.spatial_merge_size", 2);
    let projection_dim = kv_usize(gguf, "clip.vision.projection_dim", 2048);
    let image_size = kv_usize(gguf, "clip.vision.image_size", 768);
    let ln_eps = kv_f32(gguf, "clip.vision.attention.layer_norm_epsilon", 1e-6);

    if embed_dim % num_heads != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "Invalid vision dims: embed_dim={embed_dim} not divisible by num_heads={num_heads}"
            ),
        ));
    }
    let head_dim = embed_dim / num_heads;

    let pos_info = gguf.tensors.get("v.position_embd.weight").ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "mmproj missing `v.position_embd.weight`",
        )
    })?;
    let n_pos_rows = *pos_info.dims.get(1).unwrap_or(&2304);
    let pos_grid_side = (n_pos_rows as f64).sqrt().round() as usize;
    if pos_grid_side * pos_grid_side != n_pos_rows {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Non-square position embedding table: {n_pos_rows} rows"),
        ));
    }

    let spec = VisionModelSpec {
        num_layers,
        embed_dim,
        ffn_dim,
        num_heads,
        head_dim,
        patch_size,
        spatial_merge_size,
        projection_dim,
        image_size,
        pos_grid_side,
        ln_eps,
        image_mean: [0.5, 0.5, 0.5],
        image_std: [0.5, 0.5, 0.5],
    };

    // 1) Read & decode `v.position_embd.weight` into FP32 CPU table (`10.1 MiB` for 2304x1152)
    let pos_raw = gguf.read_tensor_bytes("v.position_embd.weight")?;
    let pos_elems = n_pos_rows * embed_dim;
    let mut pos_embd_f32 = vec![0.0f32; pos_elems];
    match pos_info.ggml_type {
        GgmlType::F32 => {
            for (i, dst) in pos_embd_f32.iter_mut().enumerate() {
                let o = i * 4;
                *dst = f32::from_le_bytes([
                    pos_raw[o],
                    pos_raw[o + 1],
                    pos_raw[o + 2],
                    pos_raw[o + 3],
                ]);
            }
        }
        GgmlType::F16 => {
            for (i, dst) in pos_embd_f32.iter_mut().enumerate() {
                *dst = f16_to_f32(u16::from_le_bytes([pos_raw[2 * i], pos_raw[2 * i + 1]]));
            }
        }
        other => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Unsupported v.position_embd.weight type {other:?}"),
            ));
        }
    }

    // 2) Pre-sum temporal `v.patch_embd.weight` + `v.patch_embd.weight.1` -> single `F16` matrix `[embed_dim, 3*P*P]`
    let pw0_info = gguf.tensors.get("v.patch_embd.weight").ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "mmproj missing `v.patch_embd.weight`",
        )
    })?;
    let pw0_raw = gguf.read_tensor_bytes("v.patch_embd.weight")?;
    let pw1_raw = gguf.read_tensor_bytes("v.patch_embd.weight.1").ok();
    let patch_elems = pw0_info.num_elements();
    let mut patch_sum_bytes = vec![0u8; patch_elems * 2];
    for i in 0..patch_elems {
        let v0 = match pw0_info.ggml_type {
            GgmlType::F16 => f16_to_f32(u16::from_le_bytes([pw0_raw[2 * i], pw0_raw[2 * i + 1]])),
            GgmlType::F32 => f32::from_le_bytes([
                pw0_raw[4 * i],
                pw0_raw[4 * i + 1],
                pw0_raw[4 * i + 2],
                pw0_raw[4 * i + 3],
            ]),
            other => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Unsupported v.patch_embd.weight type {other:?}"),
                ));
            }
        };
        let v1 = if let Some(ref r1) = pw1_raw {
            let t1 = gguf.tensors["v.patch_embd.weight.1"].ggml_type;
            match t1 {
                GgmlType::F16 => f16_to_f32(u16::from_le_bytes([r1[2 * i], r1[2 * i + 1]])),
                GgmlType::F32 => {
                    f32::from_le_bytes([r1[4 * i], r1[4 * i + 1], r1[4 * i + 2], r1[4 * i + 3]])
                }
                _ => 0.0,
            }
        } else {
            0.0
        };
        let h = f32_to_f16_bits(v0 + v1).to_le_bytes();
        patch_sum_bytes[2 * i] = h[0];
        patch_sum_bytes[2 * i + 1] = h[1];
    }

    Ok(CommonVisionPrelude {
        spec,
        pos_embd_f32,
        patch_sum_bytes,
    })
}

/// Computes exact bilinearly interpolated `pos_embd` (`ALIGN_CORNERS`, `48x48 -> grid_h x grid_w`)
/// directly into `dst_f32` (`[num_patches, embed_dim]`) in `2x2` merge-block-major order.
pub fn interpolate_pos_embd_table_into(
    table: &[f32],
    spec: &VisionModelSpec,
    grid_h: usize,
    grid_w: usize,
    pos_hw: &[u32],
    dst_f32: &mut [f32],
) {
    let d = spec.embed_dim;
    let side = spec.pos_grid_side;
    let num_patches = grid_h * grid_w;
    debug_assert_eq!(pos_hw.len(), num_patches * 2);
    debug_assert_eq!(dst_f32.len(), num_patches * d);

    let scale_h = if grid_h > 1 {
        (side - 1) as f32 / (grid_h - 1) as f32
    } else {
        0.0f32
    };
    let scale_w = if grid_w > 1 {
        (side - 1) as f32 / (grid_w - 1) as f32
    } else {
        0.0f32
    };

    for tok in 0..num_patches {
        let gy = pos_hw[tok * 2] as f32;
        let gx = pos_hw[tok * 2 + 1] as f32;
        let hy = gy * scale_h;
        let hx = gx * scale_w;
        let y0 = (hy.floor() as usize).min(side - 1);
        let x0 = (hx.floor() as usize).min(side - 1);
        let y1 = (y0 + 1).min(side - 1);
        let x1 = (x0 + 1).min(side - 1);
        let wy = hy - (y0 as f32);
        let wx = hx - (x0 as f32);

        let w00 = (1.0 - wy) * (1.0 - wx);
        let w01 = (1.0 - wy) * wx;
        let w10 = wy * (1.0 - wx);
        let w11 = wy * wx;

        let r00 = &table[(y0 * side + x0) * d..(y0 * side + x0 + 1) * d];
        let r01 = &table[(y0 * side + x1) * d..(y0 * side + x1 + 1) * d];
        let r10 = &table[(y1 * side + x0) * d..(y1 * side + x0 + 1) * d];
        let r11 = &table[(y1 * side + x1) * d..(y1 * side + x1 + 1) * d];
        let out = &mut dst_f32[tok * d..(tok + 1) * d];
        for j in 0..d {
            out[j] = w00 * r00[j] + w01 * r01[j] + w10 * r10[j] + w11 * r11[j];
        }
    }
}

fn pack_aligned_blob(gguf: &GgufFile, names: &[String]) -> io::Result<(Vec<u8>, Vec<usize>)> {
    let mut offsets = Vec::with_capacity(names.len());
    let mut total = 0usize;
    for name in names {
        let info = gguf.tensors.get(name).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Missing required mmproj tensor `{name}`"),
            )
        })?;
        offsets.push(total);
        total = align_up(total + info.byte_len, ALIGN_METAL);
    }
    let mut blob = vec![0u8; total];
    let fd = gguf.file.as_raw_fd();
    for (name, &off) in names.iter().zip(offsets.iter()) {
        let info = &gguf.tensors[name];
        // SAFETY: `off + info.byte_len <= blob.len()` by construction and `blob` is uniquely owned here.
        unsafe {
            pread_exact_raw(
                fd,
                blob.as_mut_ptr().add(off),
                info.byte_len,
                info.abs_offset,
            )?;
        }
    }
    Ok((blob, offsets))
}

fn require_span(gguf: &GgufFile, name: &str) -> io::Result<DiskTensorSpan> {
    let info = gguf.tensors.get(name).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Missing required mmproj tensor `{name}`"),
        )
    })?;
    Ok(DiskTensorSpan {
        abs_offset: info.abs_offset,
        byte_len: info.byte_len,
    })
}

impl StreamingVisionSource {
    /// Opens `mmproj-F16.gguf` in ultra-lightweight Layer-Stream mode (`~13.5 MiB` total RAM before staging).
    /// Reads only metadata, `pos_embd`, `patch_embd`, and small LN/bias vectors; the `~832 MiB` of large
    /// F16 projection matrices are streamed layer-by-layer on demand with `F_NOCACHE`.
    pub fn open(metal: &MetalContext, mmproj_path: impl AsRef<Path>) -> io::Result<Self> {
        let t0 = Instant::now();
        let gguf = GgufFile::open(mmproj_path.as_ref())?;
        // SAFETY: `gguf.file` is an open file descriptor; `F_NOCACHE` bypasses OS page cache.
        unsafe {
            fcntl(gguf.file.as_raw_fd(), F_NOCACHE, 1i32);
        }

        let prelude = parse_vision_prelude(&gguf)?;
        let spec = prelude.spec;

        // Pack `patch_w_sum` + `v.patch_embd.bias` into a tiny `~1.8 MiB` Metal arena.
        let patch_b_raw = gguf.read_tensor_bytes("v.patch_embd.bias")?;
        let patch_b_off = align_up(prelude.patch_sum_bytes.len(), ALIGN_METAL);
        let small_total = align_up(patch_b_off + patch_b_raw.len(), ALIGN_METAL);
        let mut small_arena = SharedMetalArena::new_uninit(metal, small_total + PAGE_SIZE);
        small_arena
            .mut_slice_at(0, prelude.patch_sum_bytes.len())
            .copy_from_slice(&prelude.patch_sum_bytes);
        small_arena
            .mut_slice_at(patch_b_off, patch_b_raw.len())
            .copy_from_slice(&patch_b_raw);
        let patch_w_sum = VitTensorRef { offset: 0 };
        let patch_b = VitTensorRef {
            offset: patch_b_off as u64,
        };

        // Pre-pack small LN/bias tensors per layer in RAM (~58 KiB/layer) and record disk spans of 4 large F16 mats.
        let mut layers = Vec::with_capacity(spec.num_layers);
        let mut max_layer_bytes = 0usize;
        for il in 0..spec.num_layers {
            let small_names = vec![
                format!("v.blk.{il}.ln1.weight"),
                format!("v.blk.{il}.ln1.bias"),
                format!("v.blk.{il}.attn_qkv.bias"),
                format!("v.blk.{il}.attn_out.bias"),
                format!("v.blk.{il}.ln2.weight"),
                format!("v.blk.{il}.ln2.bias"),
                format!("v.blk.{il}.ffn_up.bias"),
                format!("v.blk.{il}.ffn_down.bias"),
            ];
            let (small_blob, offs) = pack_aligned_blob(&gguf, &small_names)?;
            let attn_qkv_w = require_span(&gguf, &format!("v.blk.{il}.attn_qkv.weight"))?;
            let attn_out_w = require_span(&gguf, &format!("v.blk.{il}.attn_out.weight"))?;
            let ffn_up_w = require_span(&gguf, &format!("v.blk.{il}.ffn_up.weight"))?;
            let ffn_down_w = require_span(&gguf, &format!("v.blk.{il}.ffn_down.weight"))?;

            let mut cur = align_up(small_blob.len(), ALIGN_METAL);
            cur = align_up(cur + attn_qkv_w.byte_len, ALIGN_METAL);
            cur = align_up(cur + attn_out_w.byte_len, ALIGN_METAL);
            cur = align_up(cur + ffn_up_w.byte_len, ALIGN_METAL);
            cur = align_up(cur + ffn_down_w.byte_len, ALIGN_METAL);
            max_layer_bytes = max_layer_bytes.max(cur);

            layers.push(StreamingLayerMeta {
                small_blob,
                ln1_w_off: offs[0],
                ln1_b_off: offs[1],
                attn_qkv_b_off: offs[2],
                attn_out_b_off: offs[3],
                ln2_w_off: offs[4],
                ln2_b_off: offs[5],
                ffn_up_b_off: offs[6],
                ffn_down_b_off: offs[7],
                attn_qkv_w,
                attn_out_w,
                ffn_up_w,
                ffn_down_w,
            });
        }

        // Pre-pack merger small tensors (`post_ln_w/b`, `mm.0.bias`, `mm.2.bias`) + disk spans of `mm.0.weight`/`mm.2.weight`.
        let merger_small_names = vec![
            "v.post_ln.weight".to_string(),
            "v.post_ln.bias".to_string(),
            "mm.0.bias".to_string(),
            "mm.2.bias".to_string(),
        ];
        let (merger_blob, moffs) = pack_aligned_blob(&gguf, &merger_small_names)?;
        let mm0_w = require_span(&gguf, "mm.0.weight")?;
        let mm2_w = require_span(&gguf, "mm.2.weight")?;

        let mut mcur = align_up(merger_blob.len(), ALIGN_METAL);
        mcur = align_up(mcur + mm0_w.byte_len, ALIGN_METAL);
        mcur = align_up(mcur + mm2_w.byte_len, ALIGN_METAL);
        let merger_total_bytes = align_up(mcur, PAGE_SIZE);

        let slot_bytes = align_up(max_layer_bytes, PAGE_SIZE);
        let staging_bytes =
            align_up((2 * slot_bytes).max(merger_total_bytes), PAGE_SIZE) + PAGE_SIZE;

        Ok(Self {
            spec,
            file: gguf.file,
            small_arena,
            patch_w_sum,
            patch_b,
            pos_embd_f32: prelude.pos_embd_f32,
            layers,
            merger: StreamingMergerMeta {
                small_blob: merger_blob,
                post_ln_w_off: moffs[0],
                post_ln_b_off: moffs[1],
                mm0_b_off: moffs[2],
                mm2_b_off: moffs[3],
                mm0_w,
                mm2_w,
            },
            slot_bytes,
            merger_total_bytes,
            staging_bytes,
            open_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    pub fn interpolate_pos_embd_into(
        &self,
        grid_h: usize,
        grid_w: usize,
        pos_hw: &[u32],
        dst_f32: &mut [f32],
    ) {
        interpolate_pos_embd_table_into(
            &self.pos_embd_f32,
            &self.spec,
            grid_h,
            grid_w,
            pos_hw,
            dst_f32,
        );
    }

    /// Streams layer `il` (`58 KiB` LN/bias `memcpy` + 4 parallel `F_NOCACHE` `pread`s for `qkv`/`out`/`up`/`down`)
    /// into `[slot_base .. slot_base + self.slot_bytes)` of the staging Metal arena.
    ///
    /// # Safety
    /// `staging_ptr` must point to a live `SharedMetalArena` of at least `staging_len` bytes,
    /// `slot_base + self.slot_bytes <= staging_len`, and the GPU must NOT currently be reading
    /// from `[slot_base .. slot_base + self.slot_bytes)`.
    pub unsafe fn preload_layer_into_slot(
        &self,
        il: usize,
        slot_base: usize,
        staging_ptr: *mut u8,
        staging_len: usize,
    ) -> io::Result<VitBlockWeights> {
        let meta = &self.layers[il];
        debug_assert!(slot_base % ALIGN_METAL == 0);
        debug_assert!(slot_base + self.slot_bytes <= staging_len);

        let small_len = meta.small_blob.len();
        // SAFETY: Caller guarantees `[slot_base .. slot_base + self.slot_bytes)` is uniquely writable.
        unsafe {
            core::ptr::copy_nonoverlapping(
                meta.small_blob.as_ptr(),
                staging_ptr.add(slot_base),
                small_len,
            );
        }

        let mut cur = slot_base + align_up(small_len, ALIGN_METAL);
        let qkv_off = cur;
        cur = align_up(cur + meta.attn_qkv_w.byte_len, ALIGN_METAL);
        let out_off = cur;
        cur = align_up(cur + meta.attn_out_w.byte_len, ALIGN_METAL);
        let up_off = cur;
        cur = align_up(cur + meta.ffn_up_w.byte_len, ALIGN_METAL);
        let dn_off = cur;
        let end_off = align_up(cur + meta.ffn_down_w.byte_len, ALIGN_METAL);
        debug_assert!(end_off <= slot_base + self.slot_bytes);
        debug_assert!(end_off <= staging_len);

        let fd = self.file.as_raw_fd();
        let base_addr = staging_ptr as usize;
        let jobs = [
            (qkv_off, meta.attn_qkv_w),
            (out_off, meta.attn_out_w),
            (up_off, meta.ffn_up_w),
            (dn_off, meta.ffn_down_w),
        ];

        // Parallel 4-thread `pread(F_NOCACHE)` saturating NVMe queue depth without OS page-cache bloat.
        let mut results: [io::Result<()>; 4] = [Ok(()), Ok(()), Ok(()), Ok(())];
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(4);
            for (dst_off, span) in jobs {
                handles.push(s.spawn(move || {
                    // SAFETY: The 4 target regions inside `[slot_base .. slot_base + slot_bytes)` are pairwise disjoint.
                    unsafe {
                        pread_exact_raw(
                            fd,
                            (base_addr + dst_off) as *mut u8,
                            span.byte_len,
                            span.abs_offset,
                        )
                    }
                }));
            }
            for (i, h) in handles.into_iter().enumerate() {
                results[i] = h
                    .join()
                    .map_err(|_| io::Error::other("NVMe pread worker thread panicked"))
                    .and_then(|inner| inner);
            }
        });
        for r in results {
            r?;
        }

        Ok(VitBlockWeights {
            ln1_w: VitTensorRef {
                offset: (slot_base + meta.ln1_w_off) as u64,
            },
            ln1_b: VitTensorRef {
                offset: (slot_base + meta.ln1_b_off) as u64,
            },
            attn_qkv_w: VitTensorRef {
                offset: qkv_off as u64,
            },
            attn_qkv_b: VitTensorRef {
                offset: (slot_base + meta.attn_qkv_b_off) as u64,
            },
            attn_out_w: VitTensorRef {
                offset: out_off as u64,
            },
            attn_out_b: VitTensorRef {
                offset: (slot_base + meta.attn_out_b_off) as u64,
            },
            ln2_w: VitTensorRef {
                offset: (slot_base + meta.ln2_w_off) as u64,
            },
            ln2_b: VitTensorRef {
                offset: (slot_base + meta.ln2_b_off) as u64,
            },
            ffn_up_w: VitTensorRef {
                offset: up_off as u64,
            },
            ffn_up_b: VitTensorRef {
                offset: (slot_base + meta.ffn_up_b_off) as u64,
            },
            ffn_down_w: VitTensorRef {
                offset: dn_off as u64,
            },
            ffn_down_b: VitTensorRef {
                offset: (slot_base + meta.ffn_down_b_off) as u64,
            },
        })
    }

    /// Reuses the entire `~60–64 MiB` staging arena after the last ViT block finishes to stream
    /// `mm.0.weight` (4 parallel chunks) + `mm.2.weight` (2 parallel chunks) + `post_ln`/biases.
    ///
    /// # Safety
    /// `staging_ptr` must point to a live `SharedMetalArena` of at least `staging_len >= self.merger_total_bytes`
    /// bytes, and the GPU must be completely idle with respect to this staging arena.
    pub unsafe fn preload_merger_into_arena(
        &self,
        staging_ptr: *mut u8,
        staging_len: usize,
    ) -> io::Result<VitMergerRefs> {
        let m = &self.merger;
        debug_assert!(self.merger_total_bytes <= staging_len);

        let small_len = m.small_blob.len();
        // SAFETY: Caller guarantees the entire staging arena is idle and uniquely writable.
        unsafe {
            core::ptr::copy_nonoverlapping(m.small_blob.as_ptr(), staging_ptr, small_len);
        }

        let mm0_off = align_up(small_len, ALIGN_METAL);
        let mm2_off = align_up(mm0_off + m.mm0_w.byte_len, ALIGN_METAL);
        debug_assert!(align_up(mm2_off + m.mm2_w.byte_len, ALIGN_METAL) <= staging_len);

        // Split `mm.0.weight` (~40.5 MiB) into 4 chunks and `mm.2.weight` (~18 MiB) into 2 chunks for parallel NVMe I/O.
        let mut chunks: Vec<(usize, u64, usize)> = Vec::with_capacity(6);
        let split_into = |chunks: &mut Vec<(usize, u64, usize)>,
                          dst_base: usize,
                          span: DiskTensorSpan,
                          parts: usize| {
            let per = align_up(span.byte_len.div_ceil(parts), PAGE_SIZE);
            let mut rel = 0usize;
            while rel < span.byte_len {
                let len = (span.byte_len - rel).min(per);
                chunks.push((dst_base + rel, span.abs_offset + rel as u64, len));
                rel += len;
            }
        };
        split_into(&mut chunks, mm0_off, m.mm0_w, 4);
        split_into(&mut chunks, mm2_off, m.mm2_w, 2);

        let fd = self.file.as_raw_fd();
        let base_addr = staging_ptr as usize;
        let mut results: Vec<io::Result<()>> = Vec::with_capacity(chunks.len());
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(chunks.len());
            for (dst_off, file_off, len) in chunks {
                handles.push(s.spawn(move || {
                    // SAFETY: All chunk destination ranges inside `[0 .. staging_len)` are pairwise disjoint.
                    unsafe { pread_exact_raw(fd, (base_addr + dst_off) as *mut u8, len, file_off) }
                }));
            }
            for h in handles {
                let r = h
                    .join()
                    .map_err(|_| io::Error::other("NVMe merger pread thread panicked"))
                    .and_then(|inner| inner);
                results.push(r);
            }
        });
        for r in results {
            r?;
        }

        Ok(VitMergerRefs {
            post_ln_w: VitTensorRef {
                offset: m.post_ln_w_off as u64,
            },
            post_ln_b: VitTensorRef {
                offset: m.post_ln_b_off as u64,
            },
            mm0_w: VitTensorRef {
                offset: mm0_off as u64,
            },
            mm0_b: VitTensorRef {
                offset: m.mm0_b_off as u64,
            },
            mm2_w: VitTensorRef {
                offset: mm2_off as u64,
            },
            mm2_b: VitTensorRef {
                offset: m.mm2_b_off as u64,
            },
        })
    }
}

impl VisionWeights {
    /// Loads `mmproj-F16.gguf` from disk using `F_NOCACHE` direct `pread` (`0 B` SSD writes, zero page-cache pollution).
    pub fn load(metal: &MetalContext, mmproj_path: impl AsRef<Path>) -> io::Result<Self> {
        let t0 = Instant::now();
        let gguf = GgufFile::open(mmproj_path.as_ref())?;
        // SAFETY: `gguf.file` is an open file descriptor; `F_NOCACHE` disables OS page-cache caching.
        unsafe {
            fcntl(gguf.file.as_raw_fd(), F_NOCACHE, 1i32);
        }

        let prelude = parse_vision_prelude(&gguf)?;
        let spec = prelude.spec;
        let num_layers = spec.num_layers;

        // 3) Compute exact arena size for all GPU tensors (aligned to 256 B)
        let mut total_bytes = align_up(prelude.patch_sum_bytes.len(), ALIGN_METAL);
        for name in &gguf.tensor_order {
            if matches!(
                name.as_str(),
                "v.position_embd.weight" | "v.patch_embd.weight" | "v.patch_embd.weight.1"
            ) {
                continue;
            }
            let info = &gguf.tensors[name];
            total_bytes += align_up(info.byte_len, ALIGN_METAL);
        }

        let mut weight_arena = SharedMetalArena::new_uninit(metal, total_bytes + PAGE_SIZE);
        let mut cursor = 0usize;

        let patch_w_sum = VitTensorRef {
            offset: cursor as u64,
        };
        weight_arena
            .mut_slice_at(cursor, prelude.patch_sum_bytes.len())
            .copy_from_slice(&prelude.patch_sum_bytes);
        cursor += align_up(prelude.patch_sum_bytes.len(), ALIGN_METAL);

        let fd = gguf.file.as_raw_fd();
        let mut tmap: HashMap<String, VitTensorRef> = HashMap::with_capacity(gguf.tensors.len());
        for name in &gguf.tensor_order {
            if matches!(
                name.as_str(),
                "v.position_embd.weight" | "v.patch_embd.weight" | "v.patch_embd.weight.1"
            ) {
                continue;
            }
            let info = &gguf.tensors[name];
            // SAFETY: `cursor + info.byte_len <= weight_arena.len()` by upfront size accounting.
            unsafe {
                pread_exact_raw(
                    fd,
                    weight_arena.as_mut_ptr().add(cursor),
                    info.byte_len,
                    info.abs_offset,
                )?;
            }
            tmap.insert(
                name.clone(),
                VitTensorRef {
                    offset: cursor as u64,
                },
            );
            cursor += align_up(info.byte_len, ALIGN_METAL);
        }

        let req = |name: &str| -> io::Result<VitTensorRef> {
            tmap.get(name).copied().ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Missing required mmproj tensor `{name}`"),
                )
            })
        };

        let mut blocks = Vec::with_capacity(num_layers);
        for il in 0..num_layers {
            blocks.push(VitBlockWeights {
                ln1_w: req(&format!("v.blk.{il}.ln1.weight"))?,
                ln1_b: req(&format!("v.blk.{il}.ln1.bias"))?,
                attn_qkv_w: req(&format!("v.blk.{il}.attn_qkv.weight"))?,
                attn_qkv_b: req(&format!("v.blk.{il}.attn_qkv.bias"))?,
                attn_out_w: req(&format!("v.blk.{il}.attn_out.weight"))?,
                attn_out_b: req(&format!("v.blk.{il}.attn_out.bias"))?,
                ln2_w: req(&format!("v.blk.{il}.ln2.weight"))?,
                ln2_b: req(&format!("v.blk.{il}.ln2.bias"))?,
                ffn_up_w: req(&format!("v.blk.{il}.ffn_up.weight"))?,
                ffn_up_b: req(&format!("v.blk.{il}.ffn_up.bias"))?,
                ffn_down_w: req(&format!("v.blk.{il}.ffn_down.weight"))?,
                ffn_down_b: req(&format!("v.blk.{il}.ffn_down.bias"))?,
            });
        }

        Ok(Self {
            spec,
            weight_arena,
            patch_w_sum,
            patch_b: req("v.patch_embd.bias")?,
            pos_embd_f32: prelude.pos_embd_f32,
            blocks,
            post_ln_w: req("v.post_ln.weight")?,
            post_ln_b: req("v.post_ln.bias")?,
            mm0_w: req("mm.0.weight")?,
            mm0_b: req("mm.0.bias")?,
            mm2_w: req("mm.2.weight")?,
            mm2_b: req("mm.2.bias")?,
            load_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    /// Computes exact bilinearly interpolated `pos_embd` (`ALIGN_CORNERS`, `48x48 -> grid_h x grid_w`)
    /// directly into `dst_f32` (`[num_patches, embed_dim]`) in `2x2` merge-block-major order.
    pub fn interpolate_pos_embd_into(
        &self,
        grid_h: usize,
        grid_w: usize,
        pos_hw: &[u32],
        dst_f32: &mut [f32],
    ) {
        interpolate_pos_embd_table_into(
            &self.pos_embd_f32,
            &self.spec,
            grid_h,
            grid_w,
            pos_hw,
            dst_f32,
        );
    }
}
