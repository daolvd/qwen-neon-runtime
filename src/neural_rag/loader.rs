//! Ephemeral `F_NOCACHE` Double-Buffered Layer-Streaming loader for `Qwen3.5-4B` GGUF.
//!
//! Never loads the full 2.7 GiB model or `token_embd.weight` (`~400 MiB`) into RAM:
//! - Reads `token_embd` rows on demand via `pread(F_NOCACHE)` (`0 MiB` table in RAM).
//! - Streams layers `0..truncate_layers` through two Ping-Pong `SharedMetalArena` slots
//!   (`2 × ~75 MiB`), overlapping parallel NVMe `pread` of layer `L + 1` with Metal GPU
//!   execution of layer `L`.
//! - Reads ONLY the 2 target rows (`Yes`, `No`) from `output.weight` / `token_embd.weight`
//!   for Cross-Encoder reranking (`0 MiB` LM Head in RAM).
//! - Releases 100% of staging Metal memory on `Drop` (`retained_metal_delta == 0 B`).

use std::fs::File;
use std::io;
use std::os::unix::io::AsRawFd;
use std::path::Path;

use crate::gguf::{GgmlType, GgufFile, TensorInfo, PAGE_SIZE};
use crate::metal_backend::{MetalContext, SharedMetalArena};
use crate::quant_neon::{dequant_row_f32, io_parallel_for, io_pool_concurrency};

use super::config::{Qwen35LayerKind, Qwen35ModelSpec};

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

/// # Safety
/// `dst` must point to a valid writable allocation of at least `len` bytes not concurrently accessed.
unsafe fn pread_exact_raw(fd: i32, dst: *mut u8, len: usize, offset: u64) -> io::Result<()> {
    let mut done = 0usize;
    while done < len {
        // SAFETY: Caller guarantees `[dst .. dst + len)` is exclusively writable and `done < len`.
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
                format!("Short pread at offset {offset}: read {done} of {len} bytes"),
            ));
        }
        done += n as usize;
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
pub struct Qwen35TensorRef {
    pub offset: u64,
    pub byte_len: usize,
    pub ggml_type: GgmlType,
}

#[derive(Clone, Copy, Debug)]
struct DiskSpan {
    abs_offset: u64,
    byte_len: usize,
    ggml_type: GgmlType,
    is_f32_norm: bool,
    n_elems: usize,
}

impl DiskSpan {
    fn from_info(info: &TensorInfo, is_f32_norm: bool) -> Self {
        Self {
            abs_offset: info.abs_offset,
            byte_len: info.byte_len,
            ggml_type: info.ggml_type,
            is_f32_norm,
            n_elems: info.num_elements(),
        }
    }

    fn staged_bytes(&self) -> usize {
        if self.is_f32_norm {
            self.n_elems * 4
        } else {
            self.byte_len
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum LayerSubRefs {
    Gdn {
        /// Fused `[hidden -> 12288]` if present, otherwise `qkv_split` + `gate_split`.
        qkv_gate_fused: Option<Qwen35TensorRef>,
        qkv_split: Option<Qwen35TensorRef>,
        gate_split: Option<Qwen35TensorRef>,
        /// Fused `[hidden -> 64]` if present, otherwise `beta_split` + `alpha_split`.
        ba_fused: Option<Qwen35TensorRef>,
        beta_split: Option<Qwen35TensorRef>,
        alpha_split: Option<Qwen35TensorRef>,
        conv1d: Qwen35TensorRef,
        dt_bias: Qwen35TensorRef,
        ssm_a: Qwen35TensorRef,
        ssm_norm: Qwen35TensorRef,
        ssm_out: Qwen35TensorRef,
    },
    GatedGqa {
        attn_q: Qwen35TensorRef,
        attn_k: Qwen35TensorRef,
        attn_v: Qwen35TensorRef,
        attn_q_norm: Qwen35TensorRef,
        attn_k_norm: Qwen35TensorRef,
        attn_output: Qwen35TensorRef,
    },
}

/// Complete resolved tensor offsets inside an active layer staging `SharedMetalArena`.
#[derive(Clone, Copy, Debug)]
pub struct StagedLayerRefs {
    pub attn_norm: Qwen35TensorRef,
    pub post_attn_norm: Qwen35TensorRef,
    pub sub: LayerSubRefs,
    pub ffn_gate: Qwen35TensorRef,
    pub ffn_up: Qwen35TensorRef,
    pub ffn_down: Qwen35TensorRef,
}

struct LayerPlan {
    entries: Vec<(DiskSpan, usize)>, // (disk span, dst offset inside staging slot)
    refs: StagedLayerRefs,
    total_bytes: usize,
}

/// Ephemeral Double-Buffered `F_NOCACHE` streaming source for any `Qwen3.5` GGUF model.
pub struct StreamingQwen35Source {
    pub spec: Qwen35ModelSpec,
    fd_pool: Vec<File>,
    tok_embd_abs: u64,
    tok_embd_type: GgmlType,
    tok_embd_row_bytes: usize,
    out_head_abs: u64,
    out_head_type: GgmlType,
    out_head_row_bytes: usize,
    output_norm_f32: Vec<f32>,
    layer_plans: Vec<LayerPlan>,
    pub max_layer_bytes: usize,
}

impl StreamingQwen35Source {
    pub fn open(gguf_path: impl AsRef<Path>) -> io::Result<Self> {
        let gguf = GgufFile::open(gguf_path.as_ref())?;
        let spec = Qwen35ModelSpec::from_gguf(&gguf)?;

        let n_fds = io_pool_concurrency().clamp(4, 8);
        let mut fd_pool = Vec::with_capacity(n_fds);
        for _ in 0..n_fds {
            let f = File::open(gguf_path.as_ref())?;
            // SAFETY: `F_NOCACHE` sets unbuffered direct I/O on owned file descriptor `f`.
            let rc = unsafe { fcntl(f.as_raw_fd(), F_NOCACHE, 1i32) };
            if rc != 0 {
                return Err(io::Error::last_os_error());
            }
            fd_pool.push(f);
        }

        let tok_info = gguf.tensors.get("token_embd.weight").ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "Missing token_embd.weight")
        })?;
        let tok_embd_abs = tok_info.abs_offset;
        let tok_embd_type = tok_info.ggml_type;
        let tok_embd_row_bytes = tok_embd_type.row_bytes(spec.hidden_size);

        let out_info = gguf.tensors.get("output.weight").unwrap_or(tok_info);
        let out_head_abs = out_info.abs_offset;
        let out_head_type = out_info.ggml_type;
        let out_head_row_bytes = out_head_type.row_bytes(spec.hidden_size);

        let out_norm_info = gguf.tensors.get("output_norm.weight").ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "Missing output_norm.weight")
        })?;
        let mut norm_raw = vec![0u8; out_norm_info.byte_len];
        // SAFETY: `norm_raw` is uniquely owned with exact `out_norm_info.byte_len` capacity.
        unsafe {
            pread_exact_raw(
                fd_pool[0].as_raw_fd(),
                norm_raw.as_mut_ptr(),
                norm_raw.len(),
                out_norm_info.abs_offset,
            )?;
        }
        let mut output_norm_f32 = vec![0.0f32; spec.hidden_size];
        dequant_row_f32(out_norm_info.ggml_type, &norm_raw, &mut output_norm_f32);

        let mut layer_plans = Vec::with_capacity(spec.num_layers);
        let mut max_layer_bytes = PAGE_SIZE;

        for il in 0..spec.num_layers {
            let mut entries: Vec<(DiskSpan, usize)> = Vec::with_capacity(16);
            let mut cursor = 0usize;
            let mut push_tensor = |name: &str, is_f32_norm: bool| -> io::Result<Qwen35TensorRef> {
                let info = gguf.tensors.get(name).ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("Missing Qwen3.5 tensor `{name}`"),
                    )
                })?;
                let span = DiskSpan::from_info(info, is_f32_norm);
                let dst_off = cursor;
                let staged_len = span.staged_bytes();
                let eff_type = if is_f32_norm {
                    GgmlType::F32
                } else {
                    info.ggml_type
                };
                entries.push((span, dst_off));
                cursor = align_up(cursor + staged_len, ALIGN_METAL);
                Ok(Qwen35TensorRef {
                    offset: dst_off as u64,
                    byte_len: staged_len,
                    ggml_type: eff_type,
                })
            };

            let attn_norm = push_tensor(&format!("blk.{il}.attn_norm.weight"), true)?;
            let post_attn_norm =
                push_tensor(&format!("blk.{il}.post_attention_norm.weight"), true)?;

            let sub = match spec.layer_kinds[il] {
                Qwen35LayerKind::Gdn => {
                    let fused_qkvz_name = format!("blk.{il}.attn_qkv_gate.weight");
                    let (qkv_gate_fused, qkv_split, gate_split) =
                        if gguf.tensors.contains_key(&fused_qkvz_name) {
                            (Some(push_tensor(&fused_qkvz_name, false)?), None, None)
                        } else {
                            (
                                None,
                                Some(push_tensor(&format!("blk.{il}.attn_qkv.weight"), false)?),
                                Some(push_tensor(&format!("blk.{il}.attn_gate.weight"), false)?),
                            )
                        };
                    let fused_ba_name = format!("blk.{il}.ssm_beta_alpha.weight");
                    let (ba_fused, beta_split, alpha_split) =
                        if gguf.tensors.contains_key(&fused_ba_name) {
                            (Some(push_tensor(&fused_ba_name, false)?), None, None)
                        } else {
                            (
                                None,
                                Some(push_tensor(&format!("blk.{il}.ssm_beta.weight"), false)?),
                                Some(push_tensor(&format!("blk.{il}.ssm_alpha.weight"), false)?),
                            )
                        };
                    let conv1d = push_tensor(&format!("blk.{il}.ssm_conv1d.weight"), true)?;
                    let dt_bias = push_tensor(&format!("blk.{il}.ssm_dt.bias"), true)?;
                    let ssm_a = push_tensor(&format!("blk.{il}.ssm_a"), true)?;
                    let ssm_norm = push_tensor(&format!("blk.{il}.ssm_norm.weight"), true)?;
                    let ssm_out = push_tensor(&format!("blk.{il}.ssm_out.weight"), false)?;
                    LayerSubRefs::Gdn {
                        qkv_gate_fused,
                        qkv_split,
                        gate_split,
                        ba_fused,
                        beta_split,
                        alpha_split,
                        conv1d,
                        dt_bias,
                        ssm_a,
                        ssm_norm,
                        ssm_out,
                    }
                }
                Qwen35LayerKind::GatedGqa => {
                    let attn_q = push_tensor(&format!("blk.{il}.attn_q.weight"), false)?;
                    let attn_k = push_tensor(&format!("blk.{il}.attn_k.weight"), false)?;
                    let attn_v = push_tensor(&format!("blk.{il}.attn_v.weight"), false)?;
                    let attn_q_norm = push_tensor(&format!("blk.{il}.attn_q_norm.weight"), true)?;
                    let attn_k_norm = push_tensor(&format!("blk.{il}.attn_k_norm.weight"), true)?;
                    let attn_output = push_tensor(&format!("blk.{il}.attn_output.weight"), false)?;
                    LayerSubRefs::GatedGqa {
                        attn_q,
                        attn_k,
                        attn_v,
                        attn_q_norm,
                        attn_k_norm,
                        attn_output,
                    }
                }
            };

            let ffn_gate = push_tensor(&format!("blk.{il}.ffn_gate.weight"), false)?;
            let ffn_up = push_tensor(&format!("blk.{il}.ffn_up.weight"), false)?;
            let ffn_down = push_tensor(&format!("blk.{il}.ffn_down.weight"), false)?;

            let total_bytes = align_up(cursor, PAGE_SIZE);
            max_layer_bytes = max_layer_bytes.max(total_bytes);
            layer_plans.push(LayerPlan {
                entries,
                refs: StagedLayerRefs {
                    attn_norm,
                    post_attn_norm,
                    sub,
                    ffn_gate,
                    ffn_up,
                    ffn_down,
                },
                total_bytes,
            });
        }

        Ok(Self {
            spec,
            fd_pool,
            tok_embd_abs,
            tok_embd_type,
            tok_embd_row_bytes,
            out_head_abs,
            out_head_type,
            out_head_row_bytes,
            output_norm_f32,
            layer_plans,
            max_layer_bytes,
        })
    }

    /// Allocates 2 Ping-Pong `SharedMetalArena` slots (`2 * max_layer_bytes`) for overlapped streaming.
    pub fn alloc_ping_pong_arenas(&self, metal: &MetalContext) -> [SharedMetalArena; 2] {
        [
            SharedMetalArena::new_uninit(metal, self.max_layer_bytes),
            SharedMetalArena::new_uninit(metal, self.max_layer_bytes),
        ]
    }

    pub fn output_norm_weights(&self) -> &[f32] {
        &self.output_norm_f32
    }

    /// Reads layer `il` weights directly from SSD via parallel `F_NOCACHE` `pread` into `dst_arena`,
    /// converting any F16/BF16 norm/conv tensors into F32 on the fly.
    pub fn load_layer_into_arena(
        &self,
        il: usize,
        dst_arena: &mut SharedMetalArena,
    ) -> io::Result<StagedLayerRefs> {
        let plan = &self.layer_plans[il];
        assert!(dst_arena.len() >= plan.total_bytes);
        let dst_base = dst_arena.as_mut_ptr() as usize;
        let entries = &plan.entries;
        let fds: Vec<i32> = self.fd_pool.iter().map(|f| f.as_raw_fd()).collect();

        let err_flag = std::sync::atomic::AtomicBool::new(false);
        io_parallel_for(entries.len(), |idx| {
            let (span, dst_off) = entries[idx];
            let fd = fds[idx % fds.len()];
            let dst_ptr = (dst_base + dst_off) as *mut u8;
            if !span.is_f32_norm || span.ggml_type == GgmlType::F32 {
                // SAFETY: Each `entries[idx]` owns a disjoint 256B-aligned span inside `dst_arena`.
                if unsafe { pread_exact_raw(fd, dst_ptr, span.byte_len, span.abs_offset) }.is_err()
                {
                    err_flag.store(true, std::sync::atomic::Ordering::Relaxed);
                }
            } else {
                let mut raw = vec![0u8; span.byte_len];
                // SAFETY: `raw` is thread-local owned with length `span.byte_len`.
                if unsafe { pread_exact_raw(fd, raw.as_mut_ptr(), raw.len(), span.abs_offset) }
                    .is_err()
                {
                    err_flag.store(true, std::sync::atomic::Ordering::Relaxed);
                    return;
                }
                // SAFETY: Disjoint 256B-aligned `f32` destination region in `dst_arena`.
                let dst_f32 =
                    unsafe { core::slice::from_raw_parts_mut(dst_ptr as *mut f32, span.n_elems) };
                dequant_row_f32(span.ggml_type, &raw, dst_f32);
            }
        });
        if err_flag.load(std::sync::atomic::Ordering::Relaxed) {
            return Err(io::Error::other(format!(
                "Failed streaming Qwen3.5 layer {il} weights via F_NOCACHE pread"
            )));
        }
        Ok(plan.refs)
    }

    /// On-demand `F_NOCACHE` `pread` of token embedding rows (`0 MiB` embedding table in RAM!).
    pub fn fetch_token_embeddings_into(
        &self,
        token_ids: &[u32],
        dst_f32: &mut [f32],
    ) -> io::Result<()> {
        let h = self.spec.hidden_size;
        assert_eq!(dst_f32.len(), token_ids.len() * h);
        let rb = self.tok_embd_row_bytes;
        let fds: Vec<i32> = self.fd_pool.iter().map(|f| f.as_raw_fd()).collect();
        let dst_addr = dst_f32.as_mut_ptr() as usize;
        let err_flag = std::sync::atomic::AtomicBool::new(false);

        io_parallel_for(token_ids.len(), |i| {
            let tid = (token_ids[i] as usize).min(self.spec.vocab_size.saturating_sub(1));
            let file_off = self.tok_embd_abs + (tid as u64) * (rb as u64);
            let fd = fds[i % fds.len()];
            let mut raw = vec![0u8; rb];
            // SAFETY: `raw` is owned with exact length `rb`.
            if unsafe { pread_exact_raw(fd, raw.as_mut_ptr(), rb, file_off) }.is_err() {
                err_flag.store(true, std::sync::atomic::Ordering::Relaxed);
                return;
            }
            // SAFETY: Disjoint per-token row slice `[i*h .. (i+1)*h)` inside `dst_f32`.
            let out_row =
                unsafe { core::slice::from_raw_parts_mut((dst_addr as *mut f32).add(i * h), h) };
            dequant_row_f32(self.tok_embd_type, &raw, out_row);
        });
        if err_flag.load(std::sync::atomic::Ordering::Relaxed) {
            return Err(io::Error::other("Failed reading Qwen3.5 token_embd rows"));
        }
        Ok(())
    }

    /// Reads a single output-head row (`Yes` or `No`) on demand from `output.weight` / `token_embd.weight`!
    pub fn fetch_output_row_f32(&self, token_id: u32) -> io::Result<Vec<f32>> {
        let tid = (token_id as usize).min(self.spec.vocab_size.saturating_sub(1));
        let rb = self.out_head_row_bytes;
        let file_off = self.out_head_abs + (tid as u64) * (rb as u64);
        let mut raw = vec![0u8; rb];
        // SAFETY: `raw` is exclusively owned with length `rb`.
        unsafe {
            pread_exact_raw(self.fd_pool[0].as_raw_fd(), raw.as_mut_ptr(), rb, file_off)?;
        }
        let mut out = vec![0.0f32; self.spec.hidden_size];
        dequant_row_f32(self.out_head_type, &raw, &mut out);
        Ok(out)
    }
}
