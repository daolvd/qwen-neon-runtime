//! Safe Metal GPU 27-Layer ViT + `qwen3vl_merger` execution engine + CPU FP32 reference verifier.

use core::ffi::c_void;
use std::ffi::CString;
use std::io;
use std::time::Instant;

use crate::fa4_neon::LOG2_E;
use crate::gguf::PAGE_SIZE;
use crate::metal_backend::{
    MetalContext, Qwen4MetalBufOpaque, Qwen4MetalCtxOpaque, SharedMetalArena,
};
use crate::quant_neon::{f16_to_f32, neon_parallel_for};

use super::loader::{
    StreamingVisionSource, VisionModelSpec, VisionWeights, VitBlockWeights, VitMergerRefs,
    VitTensorRef,
};
use super::mrope::EncodedImage;
use super::preprocess::PreprocessedImage;

const ALIGN_METAL: usize = 256;

#[inline]
const fn align_up(x: usize, a: usize) -> usize {
    (x + a - 1) & !(a - 1)
}

#[repr(C)]
pub struct Qwen4VisionMetalOpaque {
    _private: [u8; 0],
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
struct VitGemmParams {
    w_byte_offset: u64,
    bias_byte_offset: u64,
    x_byte_offset: u32,
    y_byte_offset: u32,
    res_byte_offset: u32,
    m_rows: u32,
    k_in: u32,
    n_out: u32,
    flags: u32,
    pad0: u32,
}
const _: () = assert!(core::mem::size_of::<VitGemmParams>() == 48);

#[derive(Clone, Copy, Debug)]
#[repr(C)]
struct VitLayerNormParams {
    w_byte_offset: u64,
    b_byte_offset: u64,
    x_byte_offset: u32,
    y_byte_offset: u32,
    n_rows: u32,
    dim: u32,
    eps: f32,
    pad0: u32,
}
const _: () = assert!(core::mem::size_of::<VitLayerNormParams>() == 40);

#[derive(Clone, Copy, Debug)]
#[repr(C)]
struct VitRope2DParams {
    qkv_byte_offset: u32,
    q_out_byte_offset: u32,
    k_out_byte_offset: u32,
    v_out_byte_offset: u32,
    pos_hw_byte_offset: u32,
    n_patches: u32,
    num_heads: u32,
    head_dim: u32,
}
const _: () = assert!(core::mem::size_of::<VitRope2DParams>() == 32);

#[derive(Clone, Copy, Debug)]
#[repr(C)]
struct VitAttnParams {
    q_byte_offset: u32,
    k_byte_offset: u32,
    v_byte_offset: u32,
    out_byte_offset: u32,
    n_patches: u32,
    num_heads: u32,
    scale_log2: f32,
    pad0: u32,
}
const _: () = assert!(core::mem::size_of::<VitAttnParams>() == 32);

extern "C" {
    fn qwen4_vision_metal_init(
        base_ctx: *mut Qwen4MetalCtxOpaque,
        metallib_path: *const i8,
    ) -> *mut Qwen4VisionMetalOpaque;
    fn qwen4_vision_metal_free(v: *mut Qwen4VisionMetalOpaque);
    fn qwen4_vision_begin_batch(v: *mut Qwen4VisionMetalOpaque);
    fn qwen4_vision_submit_async(v: *mut Qwen4VisionMetalOpaque);
    fn qwen4_vision_wait_inflight(v: *mut Qwen4VisionMetalOpaque) -> f64;
    fn qwen4_vision_commit_and_wait(v: *mut Qwen4VisionMetalOpaque) -> f64;
    fn qwen4_vision_encode_gemm(
        v: *mut Qwen4VisionMetalOpaque,
        weight_buf: *mut Qwen4MetalBufOpaque,
        act_buf: *mut Qwen4MetalBufOpaque,
        params_ptr: *const c_void,
        params_len: usize,
        m_rows: u32,
        n_out: u32,
    );
    fn qwen4_vision_encode_layernorm(
        v: *mut Qwen4VisionMetalOpaque,
        weight_buf: *mut Qwen4MetalBufOpaque,
        act_buf: *mut Qwen4MetalBufOpaque,
        params_ptr: *const c_void,
        params_len: usize,
        n_rows: u32,
    );
    fn qwen4_vision_encode_rope2d(
        v: *mut Qwen4VisionMetalOpaque,
        act_buf: *mut Qwen4MetalBufOpaque,
        params_ptr: *const c_void,
        params_len: usize,
        n_patches: u32,
        num_heads: u32,
    );
    fn qwen4_vision_encode_flash_attn(
        v: *mut Qwen4VisionMetalOpaque,
        act_buf: *mut Qwen4MetalBufOpaque,
        params_ptr: *const c_void,
        params_len: usize,
        n_patches: u32,
        num_heads: u32,
    );
}

/// Safe RAII wrapper around the `qwen4_vision.metallib` Metal pipeline states.
pub struct VisionMetalPipeline {
    raw: *mut Qwen4VisionMetalOpaque,
}

// SAFETY: `VisionMetalPipeline` holds immutable `MTLComputePipelineState` handles and is accessed serially.
unsafe impl Send for VisionMetalPipeline {}
unsafe impl Sync for VisionMetalPipeline {}

#[derive(Clone, Copy, Debug)]
struct VitActLayout {
    n_patches: usize,
    n_merged: usize,
    patch_dim: usize,
    embed_dim: usize,
    ffn_dim: usize,
    merge_dim: usize,
    out_dim: usize,
    patches_off: u32,
    pos_hw_off: u32,
    residual_off: u32,
    x_norm_off: u32,
    qkv_or_ffn_off: u32,
    q_h_off: u32,
    k_h_off: u32,
    v_h_off: u32,
    attn_out_off: u32,
    mm_out_off: u32,
    total_bytes: usize,
}

impl VitActLayout {
    fn compute(spec: &VisionModelSpec, prep: &PreprocessedImage) -> Self {
        let n = prep.num_patches;
        let d = spec.embed_dim;
        let ffn = spec.ffn_dim;
        let n_merged = prep.merged_h * prep.merged_w;
        let merge_dim = d * spec.spatial_merge_size * spec.spatial_merge_size;
        let out_dim = spec.projection_dim;
        let patch_dim = 3 * spec.patch_size * spec.patch_size;

        let mut off = 0usize;
        let patches_off = off as u32;
        off = align_up(off + n * patch_dim * 2, ALIGN_METAL);
        let pos_hw_off = off as u32;
        off = align_up(off + n * 2 * 4, ALIGN_METAL);
        let residual_off = off as u32;
        off = align_up(off + n * d * 4, ALIGN_METAL);
        let x_norm_off = off as u32;
        off = align_up(off + n * d * 2, ALIGN_METAL);
        let qkv_or_ffn_off = off as u32;
        let union_elems = (n * 3 * d).max(n * ffn).max(n_merged * merge_dim);
        off = align_up(off + union_elems * 2, ALIGN_METAL);
        let q_h_off = off as u32;
        off = align_up(off + n * d * 2, ALIGN_METAL);
        let k_h_off = off as u32;
        off = align_up(off + n * d * 2, ALIGN_METAL);
        let v_h_off = off as u32;
        off = align_up(off + n * d * 2, ALIGN_METAL);
        let attn_out_off = off as u32;
        off = align_up(off + n * d * 2, ALIGN_METAL);
        let mm_out_off = off as u32;
        off = align_up(off + n_merged * out_dim * 4, ALIGN_METAL);

        Self {
            n_patches: n,
            n_merged,
            patch_dim,
            embed_dim: d,
            ffn_dim: ffn,
            merge_dim,
            out_dim,
            patches_off,
            pos_hw_off,
            residual_off,
            x_norm_off,
            qkv_or_ffn_off,
            q_h_off,
            k_h_off,
            v_h_off,
            attn_out_off,
            mm_out_off,
            total_bytes: off,
        }
    }

    fn populate_inputs(
        &self,
        act_arena: &mut SharedMetalArena,
        prep: &PreprocessedImage,
        interp_pos: impl FnOnce(&mut [f32]),
    ) {
        let patch_bytes = self.n_patches * self.patch_dim * 2;
        let dst_p = act_arena.mut_slice_at(self.patches_off as usize, patch_bytes);
        // SAFETY: `prep.patches_f16` is a contiguous `[u16]` of exact length `n_patches * patch_dim`.
        let src_p = unsafe {
            core::slice::from_raw_parts(prep.patches_f16.as_ptr() as *const u8, patch_bytes)
        };
        dst_p.copy_from_slice(src_p);
        act_arena
            .u32_mut_slice_at(self.pos_hw_off as usize, self.n_patches * 2)
            .copy_from_slice(&prep.pos_hw);
        let res_slice =
            act_arena.f32_mut_slice_at(self.residual_off as usize, self.n_patches * self.embed_dim);
        interp_pos(res_slice);
    }
}

impl VisionMetalPipeline {
    pub fn init(metal: &MetalContext) -> io::Result<Self> {
        let lib_path = env!("QWEN4_VISION_METALLIB_PATH");
        let c_path = CString::new(lib_path).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidInput, "Invalid vision metallib path")
        })?;
        // SAFETY: `metal.raw` is a live `Qwen4MetalCtx*`, and `c_path` is a valid NUL-terminated path.
        let raw = unsafe { qwen4_vision_metal_init(metal.raw, c_path.as_ptr()) };
        if raw.is_null() {
            return Err(io::Error::other(format!(
                "Failed initializing Metal Vision pipelines from {lib_path}"
            )));
        }
        Ok(Self { raw })
    }

    /// # Safety
    /// All offsets in `patch_w_sum`, `patch_b`, and `lay` must lie strictly inside `wb` and `ab`.
    unsafe fn encode_patch_embed(
        &self,
        wb: *mut Qwen4MetalBufOpaque,
        ab: *mut Qwen4MetalBufOpaque,
        lay: &VitActLayout,
        patch_w_sum: VitTensorRef,
        patch_b: VitTensorRef,
    ) {
        let p_emb = VitGemmParams {
            w_byte_offset: patch_w_sum.offset,
            bias_byte_offset: patch_b.offset,
            x_byte_offset: lay.patches_off,
            y_byte_offset: lay.residual_off,
            res_byte_offset: lay.residual_off,
            m_rows: lay.n_patches as u32,
            k_in: lay.patch_dim as u32,
            n_out: lay.embed_dim as u32,
            flags: 1 | 2 | 4, // has_bias | has_res_f32 (pos_embd) | out_f32
            pad0: 0,
        };
        // SAFETY: Caller guarantees buffer bounds and initialized `self.raw`.
        unsafe {
            qwen4_vision_encode_gemm(
                self.raw,
                wb,
                ab,
                (&p_emb as *const VitGemmParams) as *const c_void,
                core::mem::size_of::<VitGemmParams>(),
                lay.n_patches as u32,
                lay.embed_dim as u32,
            );
        }
    }

    /// # Safety
    /// All offsets in `blk` and `lay` must lie strictly inside `wb` and `ab`.
    unsafe fn encode_vit_block(
        &self,
        wb: *mut Qwen4MetalBufOpaque,
        ab: *mut Qwen4MetalBufOpaque,
        spec: &VisionModelSpec,
        lay: &VitActLayout,
        blk: &VitBlockWeights,
        scale_log2: f32,
    ) {
        let n = lay.n_patches as u32;
        let d = lay.embed_dim as u32;
        let ffn = lay.ffn_dim as u32;

        // SAFETY: Caller guarantees buffer bounds and initialized `self.raw`.
        unsafe {
            // a) LayerNorm 1 (`FP32 -> FP16`)
            let p_ln1 = VitLayerNormParams {
                w_byte_offset: blk.ln1_w.offset,
                b_byte_offset: blk.ln1_b.offset,
                x_byte_offset: lay.residual_off,
                y_byte_offset: lay.x_norm_off,
                n_rows: n,
                dim: d,
                eps: spec.ln_eps,
                pad0: 0,
            };
            qwen4_vision_encode_layernorm(
                self.raw,
                wb,
                ab,
                (&p_ln1 as *const VitLayerNormParams) as *const c_void,
                core::mem::size_of::<VitLayerNormParams>(),
                n,
            );

            // b) Fused QKV projection (`[N, 1152] -> [N, 3456]` FP16)
            let p_qkv = VitGemmParams {
                w_byte_offset: blk.attn_qkv_w.offset,
                bias_byte_offset: blk.attn_qkv_b.offset,
                x_byte_offset: lay.x_norm_off,
                y_byte_offset: lay.qkv_or_ffn_off,
                res_byte_offset: 0,
                m_rows: n,
                k_in: d,
                n_out: 3 * d,
                flags: 1, // has_bias, out_f16
                pad0: 0,
            };
            qwen4_vision_encode_gemm(
                self.raw,
                wb,
                ab,
                (&p_qkv as *const VitGemmParams) as *const c_void,
                core::mem::size_of::<VitGemmParams>(),
                n,
                3 * d,
            );

            // c) Split Q/K/V + 2D Vision Axial RoPE -> `[16, N, 72]` FP16
            let p_rope = VitRope2DParams {
                qkv_byte_offset: lay.qkv_or_ffn_off,
                q_out_byte_offset: lay.q_h_off,
                k_out_byte_offset: lay.k_h_off,
                v_out_byte_offset: lay.v_h_off,
                pos_hw_byte_offset: lay.pos_hw_off,
                n_patches: n,
                num_heads: spec.num_heads as u32,
                head_dim: spec.head_dim as u32,
            };
            qwen4_vision_encode_rope2d(
                self.raw,
                ab,
                (&p_rope as *const VitRope2DParams) as *const c_void,
                core::mem::size_of::<VitRope2DParams>(),
                n,
                spec.num_heads as u32,
            );

            // d) Bidirectional Hardware `simd8x8` FlashAttention (`head_dim = 72`) -> `[N, 1152]` FP16
            let p_attn = VitAttnParams {
                q_byte_offset: lay.q_h_off,
                k_byte_offset: lay.k_h_off,
                v_byte_offset: lay.v_h_off,
                out_byte_offset: lay.attn_out_off,
                n_patches: n,
                num_heads: spec.num_heads as u32,
                scale_log2,
                pad0: 0,
            };
            qwen4_vision_encode_flash_attn(
                self.raw,
                ab,
                (&p_attn as *const VitAttnParams) as *const c_void,
                core::mem::size_of::<VitAttnParams>(),
                n,
                spec.num_heads as u32,
            );

            // e) Attn Output Proj + Fused Residual Add (`FP32`)
            let p_o = VitGemmParams {
                w_byte_offset: blk.attn_out_w.offset,
                bias_byte_offset: blk.attn_out_b.offset,
                x_byte_offset: lay.attn_out_off,
                y_byte_offset: lay.residual_off,
                res_byte_offset: lay.residual_off,
                m_rows: n,
                k_in: d,
                n_out: d,
                flags: 1 | 2 | 4, // has_bias | has_res_f32 | out_f32
                pad0: 0,
            };
            qwen4_vision_encode_gemm(
                self.raw,
                wb,
                ab,
                (&p_o as *const VitGemmParams) as *const c_void,
                core::mem::size_of::<VitGemmParams>(),
                n,
                d,
            );

            // f) LayerNorm 2 (`FP32 -> FP16`)
            let p_ln2 = VitLayerNormParams {
                w_byte_offset: blk.ln2_w.offset,
                b_byte_offset: blk.ln2_b.offset,
                x_byte_offset: lay.residual_off,
                y_byte_offset: lay.x_norm_off,
                n_rows: n,
                dim: d,
                eps: spec.ln_eps,
                pad0: 0,
            };
            qwen4_vision_encode_layernorm(
                self.raw,
                wb,
                ab,
                (&p_ln2 as *const VitLayerNormParams) as *const c_void,
                core::mem::size_of::<VitLayerNormParams>(),
                n,
            );

            // g) FFN Up + Bias + `GELU_tanh` (`[N, 1152] -> [N, 4304]` FP16)
            let p_up = VitGemmParams {
                w_byte_offset: blk.ffn_up_w.offset,
                bias_byte_offset: blk.ffn_up_b.offset,
                x_byte_offset: lay.x_norm_off,
                y_byte_offset: lay.qkv_or_ffn_off,
                res_byte_offset: 0,
                m_rows: n,
                k_in: d,
                n_out: ffn,
                flags: 1 | (1 << 3), // has_bias | gelu_tanh, out_f16
                pad0: 0,
            };
            qwen4_vision_encode_gemm(
                self.raw,
                wb,
                ab,
                (&p_up as *const VitGemmParams) as *const c_void,
                core::mem::size_of::<VitGemmParams>(),
                n,
                ffn,
            );

            // h) FFN Down + Bias + Fused Residual Add (`[N, 4304] -> [N, 1152]` FP32)
            let p_dn = VitGemmParams {
                w_byte_offset: blk.ffn_down_w.offset,
                bias_byte_offset: blk.ffn_down_b.offset,
                x_byte_offset: lay.qkv_or_ffn_off,
                y_byte_offset: lay.residual_off,
                res_byte_offset: lay.residual_off,
                m_rows: n,
                k_in: ffn,
                n_out: d,
                flags: 1 | 2 | 4, // has_bias | has_res_f32 | out_f32
                pad0: 0,
            };
            qwen4_vision_encode_gemm(
                self.raw,
                wb,
                ab,
                (&p_dn as *const VitGemmParams) as *const c_void,
                core::mem::size_of::<VitGemmParams>(),
                n,
                d,
            );
        }
    }

    /// # Safety
    /// All offsets in `merger` and `lay` must lie strictly inside `wb` and `ab`.
    unsafe fn encode_merger(
        &self,
        wb: *mut Qwen4MetalBufOpaque,
        ab: *mut Qwen4MetalBufOpaque,
        spec: &VisionModelSpec,
        lay: &VitActLayout,
        merger: &VitMergerRefs,
    ) {
        let n = lay.n_patches as u32;
        let d = lay.embed_dim as u32;
        let n_merged = lay.n_merged as u32;
        let merge_dim = lay.merge_dim as u32;
        let out_dim = lay.out_dim as u32;

        // SAFETY: Caller guarantees buffer bounds and initialized `self.raw`.
        unsafe {
            let p_post = VitLayerNormParams {
                w_byte_offset: merger.post_ln_w.offset,
                b_byte_offset: merger.post_ln_b.offset,
                x_byte_offset: lay.residual_off,
                y_byte_offset: lay.x_norm_off,
                n_rows: n,
                dim: d,
                eps: spec.ln_eps,
                pad0: 0,
            };
            qwen4_vision_encode_layernorm(
                self.raw,
                wb,
                ab,
                (&p_post as *const VitLayerNormParams) as *const c_void,
                core::mem::size_of::<VitLayerNormParams>(),
                n,
            );

            let p_mm0 = VitGemmParams {
                w_byte_offset: merger.mm0_w.offset,
                bias_byte_offset: merger.mm0_b.offset,
                x_byte_offset: lay.x_norm_off,
                y_byte_offset: lay.qkv_or_ffn_off,
                res_byte_offset: 0,
                m_rows: n_merged,
                k_in: merge_dim,
                n_out: merge_dim,
                flags: 1 | (2 << 3), // has_bias | gelu_exact, out_f16
                pad0: 0,
            };
            qwen4_vision_encode_gemm(
                self.raw,
                wb,
                ab,
                (&p_mm0 as *const VitGemmParams) as *const c_void,
                core::mem::size_of::<VitGemmParams>(),
                n_merged,
                merge_dim,
            );

            let p_mm2 = VitGemmParams {
                w_byte_offset: merger.mm2_w.offset,
                bias_byte_offset: merger.mm2_b.offset,
                x_byte_offset: lay.qkv_or_ffn_off,
                y_byte_offset: lay.mm_out_off,
                res_byte_offset: 0,
                m_rows: n_merged,
                k_in: merge_dim,
                n_out: out_dim,
                flags: 1 | 4, // has_bias | out_f32
                pad0: 0,
            };
            qwen4_vision_encode_gemm(
                self.raw,
                wb,
                ab,
                (&p_mm2 as *const VitGemmParams) as *const c_void,
                core::mem::size_of::<VitGemmParams>(),
                n_merged,
                out_dim,
            );
        }
    }

    /// Runs the full 27-layer ViT + `qwen3vl_merger` on Apple Metal GPU in a single fused command buffer
    /// using full-resident [`VisionWeights`], returning `[merged_h * merged_w, 2048]` embeddings (`0 B` SSD writes).
    pub fn encode_image_metal(
        &self,
        metal: &MetalContext,
        weights: &VisionWeights,
        prep: &PreprocessedImage,
        preprocess_ms: f64,
    ) -> EncodedImage {
        let t_wall = Instant::now();
        let spec = &weights.spec;
        let lay = VitActLayout::compute(spec, prep);
        let mut act_arena = SharedMetalArena::new_uninit(metal, lay.total_bytes + PAGE_SIZE);
        lay.populate_inputs(&mut act_arena, prep, |res_slice| {
            weights.interpolate_pos_embd_into(prep.grid_h, prep.grid_w, &prep.pos_hw, res_slice);
        });

        let wb = weights.weight_arena.mtl_handle();
        let ab = act_arena.mtl_handle();
        let scale_log2 = (1.0f32 / (spec.head_dim as f32).sqrt()) * LOG2_E;
        let merger = VitMergerRefs {
            post_ln_w: weights.post_ln_w,
            post_ln_b: weights.post_ln_b,
            mm0_w: weights.mm0_w,
            mm0_b: weights.mm0_b,
            mm2_w: weights.mm2_w,
            mm2_b: weights.mm2_b,
        };

        // SAFETY: All buffer offsets are strictly inside `weights.weight_arena` and `act_arena`.
        unsafe {
            qwen4_vision_begin_batch(self.raw);
            self.encode_patch_embed(wb, ab, &lay, weights.patch_w_sum, weights.patch_b);
            for blk in &weights.blocks {
                self.encode_vit_block(wb, ab, spec, &lay, blk, scale_log2);
            }
            self.encode_merger(wb, ab, spec, &lay, &merger);
        }

        // SAFETY: `self.raw` is a valid initialized `VisionMetalPipeline`.
        let vit_gpu_ms = unsafe { qwen4_vision_commit_and_wait(self.raw) };

        let out_flat = act_arena.f32_slice_at(lay.mm_out_off as usize, lay.n_merged * lay.out_dim);
        let mut embeddings = vec![[0.0f32; 2048]; lay.n_merged];
        for (i, dst) in embeddings.iter_mut().enumerate() {
            dst.copy_from_slice(&out_flat[i * lay.out_dim..(i + 1) * lay.out_dim]);
        }

        EncodedImage {
            orig_w: prep.orig_w,
            orig_h: prep.orig_h,
            resized_w: prep.resized_w,
            resized_h: prep.resized_h,
            merged_h: prep.merged_h,
            merged_w: prep.merged_w,
            embeddings,
            preprocess_ms,
            vit_gpu_ms,
            vit_wall_ms: t_wall.elapsed().as_secs_f64() * 1000.0,
        }
    }

    /// Runs Double-Buffered Layer-Streaming ViT + `qwen3vl_merger` across 1..M images in Layer-First order:
    /// - Allocates only **one `~60–64 MiB` ping-pong staging `SharedMetalArena`** (instead of `846 MiB`)!
    /// - Overlaps 4-thread `F_NOCACHE` NVMe `pread` of layer `il + 1` with Apple Metal GPU compute of layer `il`.
    /// - For multi-image batches (`M > 1`), reads `mmproj-F16.gguf` from disk **only ONCE** across all images.
    /// - Drops staging & activation arenas immediately before return (`0 B` Vision RAM retained, `0 B` SSD writes).
    ///
    /// Returns `(encoded_images, peak_metal_allocated_bytes)`.
    pub fn encode_images_streaming(
        &self,
        metal: &MetalContext,
        src: &StreamingVisionSource,
        preps: &[PreprocessedImage],
        prep_ms: &[f64],
    ) -> io::Result<(Vec<EncodedImage>, u64)> {
        if preps.is_empty() {
            return Ok((Vec::new(), metal.memory_snapshot().metal_allocated_bytes));
        }

        let t_wall = Instant::now();
        let spec = &src.spec;
        let num_layers = spec.num_layers;
        let scale_log2 = (1.0f32 / (spec.head_dim as f32).sqrt()) * LOG2_E;

        // 1) Allocate ephemeral activation arenas for all images in the batch and populate patches + pos_embd.
        let mut layouts: Vec<VitActLayout> = Vec::with_capacity(preps.len());
        let mut act_arenas: Vec<SharedMetalArena> = Vec::with_capacity(preps.len());
        for prep in preps {
            let lay = VitActLayout::compute(spec, prep);
            let mut arena = SharedMetalArena::new_uninit(metal, lay.total_bytes + PAGE_SIZE);
            lay.populate_inputs(&mut arena, prep, |res_slice| {
                src.interpolate_pos_embd_into(prep.grid_h, prep.grid_w, &prep.pos_hw, res_slice);
            });
            layouts.push(lay);
            act_arenas.push(arena);
        }

        // 2) Allocate single `~60–64 MiB` unified double-buffered staging arena (reused for merger at the end).
        let mut staging_arena = SharedMetalArena::new_uninit(metal, src.staging_bytes);
        let peak_metal_bytes = metal.memory_snapshot().metal_allocated_bytes;
        let staging_ptr = staging_arena.as_mut_ptr();
        let staging_len = staging_arena.len();
        let staging_mtl = staging_arena.mtl_handle();
        let small_mtl = src.small_arena.mtl_handle();

        let mut total_gpu_ms = 0.0f64;

        // 3) Step 0: Submit `patch_embd` on GPU for all images using `small_arena` WHILE CPU streams layer 0 into slot 0!
        // SAFETY: `small_arena` and each `act_arena` are live; GPU does not touch `staging_arena` during patch_embd.
        unsafe {
            qwen4_vision_begin_batch(self.raw);
            for (lay, arena) in layouts.iter().zip(act_arenas.iter()) {
                self.encode_patch_embed(
                    small_mtl,
                    arena.mtl_handle(),
                    lay,
                    src.patch_w_sum,
                    src.patch_b,
                );
            }
            qwen4_vision_submit_async(self.raw);
        }

        if num_layers > 0 {
            // SAFETY: GPU is reading `small_arena`, not `staging_arena`, so slot 0 is uniquely writable.
            let mut cur_blk =
                unsafe { src.preload_layer_into_slot(0, 0, staging_ptr, staging_len) };
            let cur_blk_val = match cur_blk {
                Ok(b) => b,
                Err(e) => {
                    // SAFETY: Always drain inflight GPU command buffer before dropping arenas on error.
                    unsafe {
                        let _ = qwen4_vision_wait_inflight(self.raw);
                    }
                    return Err(e);
                }
            };
            cur_blk = Ok(cur_blk_val);

            // 4) Double-buffered 27-layer ping-pong loop: GPU computes `slot[il & 1]` while CPU preloads `slot[(il+1) & 1]`.
            for il in 0..num_layers {
                let blk = cur_blk?;
                // Wait for previous batch (`patch_embd` or layer `il - 1` on slot `(il - 1) & 1`).
                // SAFETY: `self.raw` is initialized and owns the inflight command buffer.
                total_gpu_ms += unsafe { qwen4_vision_wait_inflight(self.raw) };

                // Encode layer `il` for ALL images (Layer-First -> single disk pass for multi-image batches!).
                // SAFETY: `blk` points strictly inside `slot[il & 1]` of `staging_arena` which is fully populated.
                unsafe {
                    qwen4_vision_begin_batch(self.raw);
                    for (lay, arena) in layouts.iter().zip(act_arenas.iter()) {
                        self.encode_vit_block(
                            staging_mtl,
                            arena.mtl_handle(),
                            spec,
                            lay,
                            &blk,
                            scale_log2,
                        );
                    }
                    qwen4_vision_submit_async(self.raw);
                }

                // Overlap CPU/NVMe streaming of layer `il + 1` into the opposite idle slot `(il + 1) & 1`!
                if il + 1 < num_layers {
                    let next_slot_base = ((il + 1) & 1) * src.slot_bytes;
                    // SAFETY: Previous `wait_inflight` finished the batch that used `next_slot_base`;
                    // current inflight batch only reads `slot[il & 1]`, strictly disjoint from `next_slot_base`.
                    cur_blk = unsafe {
                        src.preload_layer_into_slot(
                            il + 1,
                            next_slot_base,
                            staging_ptr,
                            staging_len,
                        )
                    };
                    if let Err(e) = cur_blk {
                        // SAFETY: Drain inflight GPU work before returning error and dropping arenas.
                        unsafe {
                            let _ = qwen4_vision_wait_inflight(self.raw);
                        }
                        return Err(e);
                    }
                } else {
                    cur_blk = Ok(blk);
                }
            }
        }

        // Wait for the last ViT layer (or patch_embd if 0 layers) before reusing `staging_arena` for merger!
        // SAFETY: `self.raw` is initialized.
        total_gpu_ms += unsafe { qwen4_vision_wait_inflight(self.raw) };

        // 5) Reuse the same `~60–64 MiB` staging arena to stream `mm.0.weight` + `mm.2.weight` + `post_ln`/biases.
        // SAFETY: GPU is completely idle on `staging_arena` after `wait_inflight`.
        let merger = unsafe { src.preload_merger_into_arena(staging_ptr, staging_len)? };

        // SAFETY: `merger` offsets lie strictly inside `staging_arena` and all `act_arenas` are live.
        unsafe {
            qwen4_vision_begin_batch(self.raw);
            for (lay, arena) in layouts.iter().zip(act_arenas.iter()) {
                self.encode_merger(staging_mtl, arena.mtl_handle(), spec, lay, &merger);
            }
        }
        // SAFETY: `self.raw` is initialized.
        total_gpu_ms += unsafe { qwen4_vision_commit_and_wait(self.raw) };

        let wall_ms = t_wall.elapsed().as_secs_f64() * 1000.0;
        let per_img_gpu_ms = total_gpu_ms / (preps.len() as f64);

        let mut encoded = Vec::with_capacity(preps.len());
        for (i, ((prep, lay), arena)) in preps
            .iter()
            .zip(layouts.iter())
            .zip(act_arenas.iter())
            .enumerate()
        {
            let out_flat = arena.f32_slice_at(lay.mm_out_off as usize, lay.n_merged * lay.out_dim);
            let mut embeddings = vec![[0.0f32; 2048]; lay.n_merged];
            for (r, dst) in embeddings.iter_mut().enumerate() {
                dst.copy_from_slice(&out_flat[r * lay.out_dim..(r + 1) * lay.out_dim]);
            }
            encoded.push(EncodedImage {
                orig_w: prep.orig_w,
                orig_h: prep.orig_h,
                resized_w: prep.resized_w,
                resized_h: prep.resized_h,
                merged_h: prep.merged_h,
                merged_w: prep.merged_w,
                embeddings,
                preprocess_ms: prep_ms.get(i).copied().unwrap_or(0.0),
                vit_gpu_ms: per_img_gpu_ms,
                vit_wall_ms: wall_ms,
            });
        }

        // `staging_arena` and `act_arenas` drop right here -> 0 B retained!
        Ok((encoded, peak_metal_bytes))
    }
}

impl Drop for VisionMetalPipeline {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: `self.raw` was allocated by `qwen4_vision_metal_init` and is freed exactly once.
            unsafe { qwen4_vision_metal_free(self.raw) };
            self.raw = core::ptr::null_mut();
        }
    }
}

/// Exact FP32 CPU Reference implementation of the complete 27-layer Qwen4 ViT + `qwen3vl_merger`
/// for numerical parity validation (`verify-vision`) on small test images (`e.g. 64x64` = 16 patches).
pub fn encode_image_cpu_f32_ref(
    weights: &VisionWeights,
    prep: &PreprocessedImage,
) -> Vec<[f32; 2048]> {
    let spec = &weights.spec;
    let n = prep.num_patches;
    let d = spec.embed_dim;
    let ffn = spec.ffn_dim;
    let h_cnt = spec.num_heads;
    let hd = spec.head_dim;
    let patch_dim = 3 * spec.patch_size * spec.patch_size;
    let n_merged = prep.merged_h * prep.merged_w;
    let merge_dim = d * spec.spatial_merge_size * spec.spatial_merge_size;
    let out_dim = spec.projection_dim;

    let read_f16_mat = |tref: super::loader::VitTensorRef, rows: usize, cols: usize| -> Vec<f32> {
        let raw = weights
            .weight_arena
            .slice_at(tref.offset as usize, rows * cols * 2);
        let mut out = vec![0.0f32; rows * cols];
        for i in 0..(rows * cols) {
            out[i] = f16_to_f32(u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]));
        }
        out
    };
    let read_f32_vec = |tref: super::loader::VitTensorRef, len: usize| -> &[f32] {
        weights.weight_arena.f32_slice_at(tref.offset as usize, len)
    };

    let linear = |x: &[f32], w: &[f32], b: &[f32], m: usize, k: usize, n_out: usize| -> Vec<f32> {
        let mut y = vec![0.0f32; m * n_out];
        let y_addr = y.as_mut_ptr() as usize;
        neon_parallel_for(m, |r| {
            let xr = &x[r * k..(r + 1) * k];
            for c in 0..n_out {
                let wr = &w[c * k..(c + 1) * k];
                let mut acc = b[c];
                for j in 0..k {
                    acc += xr[j] * wr[j];
                }
                // SAFETY: Each `(r, c)` is unique across parallel `r`.
                unsafe {
                    *(y_addr as *mut f32).add(r * n_out + c) = acc;
                }
            }
        });
        y
    };

    let layernorm = |x: &[f32], w: &[f32], b: &[f32], m: usize, dim: usize, eps: f32| -> Vec<f32> {
        let mut y = vec![0.0f32; m * dim];
        for r in 0..m {
            let xr = &x[r * dim..(r + 1) * dim];
            let mean: f32 = xr.iter().sum::<f32>() / (dim as f32);
            let var: f32 = xr.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / (dim as f32);
            let inv = 1.0f32 / (var + eps).sqrt();
            let yr = &mut y[r * dim..(r + 1) * dim];
            for j in 0..dim {
                yr[j] = (xr[j] - mean) * inv * w[j] + b[j];
            }
        }
        y
    };

    let gelu_tanh = |v: f32| -> f32 {
        let c = 0.7978845608f32 * (v + 0.044715f32 * v * v * v);
        0.5f32 * v * (1.0f32 + c.clamp(-10.0, 10.0).tanh())
    };
    let gelu_exact = |v: f32| -> f32 {
        let s = if v < 0.0 { -1.0f32 } else { 1.0f32 };
        let ax = (v * std::f32::consts::FRAC_1_SQRT_2).abs();
        let t = 1.0f32 / (1.0f32 + 0.3275911f32 * ax);
        let poly = (((((1.061405429f32 * t - 1.453152027f32) * t) + 1.421413741f32) * t
            - 0.284496736f32)
            * t
            + 0.254829592f32)
            * t;
        let erf_v = s * (1.0f32 - poly * (-ax * ax).exp());
        0.5f32 * v * (1.0f32 + erf_v)
    };

    // 1) Patch embed + bilinear pos_embd
    let x_patch: Vec<f32> = prep.patches_f16.iter().map(|&h| f16_to_f32(h)).collect();
    let w_patch = read_f16_mat(weights.patch_w_sum, d, patch_dim);
    let b_patch = read_f32_vec(weights.patch_b, d);
    let mut h_state = linear(&x_patch, &w_patch, b_patch, n, patch_dim, d);
    let mut pos_e = vec![0.0f32; n * d];
    weights.interpolate_pos_embd_into(prep.grid_h, prep.grid_w, &prep.pos_hw, &mut pos_e);
    for i in 0..(n * d) {
        h_state[i] += pos_e[i];
    }

    let inv_freq: [f32; 18] =
        core::array::from_fn(|i| 1.0f32 / 10000.0f32.powf((2 * i) as f32 / 36.0));
    let scale = 1.0f32 / (hd as f32).sqrt();

    // 2) 27 Transformer Blocks
    for blk in &weights.blocks {
        let xn = layernorm(
            &h_state,
            read_f32_vec(blk.ln1_w, d),
            read_f32_vec(blk.ln1_b, d),
            n,
            d,
            spec.ln_eps,
        );
        let w_qkv = read_f16_mat(blk.attn_qkv_w, 3 * d, d);
        let b_qkv = read_f32_vec(blk.attn_qkv_b, 3 * d);
        let qkv = linear(&xn, &w_qkv, b_qkv, n, d, 3 * d);

        let mut q_h = vec![0.0f32; h_cnt * n * hd];
        let mut k_h = vec![0.0f32; h_cnt * n * hd];
        let mut v_h = vec![0.0f32; h_cnt * n * hd];
        for tok in 0..n {
            let hy = prep.pos_hw[tok * 2] as f32;
            let wx = prep.pos_hw[tok * 2 + 1] as f32;
            for h in 0..h_cnt {
                let dst_base = (h * n + tok) * hd;
                for j in 0..36 {
                    let coord = if j < 18 { hy } else { wx };
                    let ang = coord * inv_freq[j % 18];
                    let (s, c) = ang.sin_cos();
                    let q0 = qkv[tok * 3 * d + h * hd + j];
                    let q1 = qkv[tok * 3 * d + h * hd + j + 36];
                    q_h[dst_base + j] = q0 * c - q1 * s;
                    q_h[dst_base + j + 36] = q1 * c + q0 * s;

                    let k0 = qkv[tok * 3 * d + d + h * hd + j];
                    let k1 = qkv[tok * 3 * d + d + h * hd + j + 36];
                    k_h[dst_base + j] = k0 * c - k1 * s;
                    k_h[dst_base + j + 36] = k1 * c + k0 * s;

                    v_h[dst_base + j] = qkv[tok * 3 * d + 2 * d + h * hd + j];
                    v_h[dst_base + j + 36] = qkv[tok * 3 * d + 2 * d + h * hd + j + 36];
                }
            }
        }

        let mut attn_out = vec![0.0f32; n * d];
        for h in 0..h_cnt {
            for qi in 0..n {
                let qr = &q_h[(h * n + qi) * hd..(h * n + qi + 1) * hd];
                let mut scores = vec![0.0f32; n];
                let mut m_max = f32::NEG_INFINITY;
                for ki in 0..n {
                    let kr = &k_h[(h * n + ki) * hd..(h * n + ki + 1) * hd];
                    let s: f32 = qr.iter().zip(kr.iter()).map(|(a, b)| a * b).sum::<f32>() * scale;
                    scores[ki] = s;
                    if s > m_max {
                        m_max = s;
                    }
                }
                let mut l_sum = 0.0f32;
                for s in &mut scores {
                    *s = (*s - m_max).exp();
                    l_sum += *s;
                }
                let inv_l = 1.0f32 / l_sum;
                let dst = &mut attn_out[qi * d + h * hd..qi * d + (h + 1) * hd];
                for ki in 0..n {
                    let p = scores[ki] * inv_l;
                    let vr = &v_h[(h * n + ki) * hd..(h * n + ki + 1) * hd];
                    for j in 0..hd {
                        dst[j] += p * vr[j];
                    }
                }
            }
        }

        let w_o = read_f16_mat(blk.attn_out_w, d, d);
        let b_o = read_f32_vec(blk.attn_out_b, d);
        let o_proj = linear(&attn_out, &w_o, b_o, n, d, d);
        for i in 0..(n * d) {
            h_state[i] += o_proj[i];
        }

        let xn2 = layernorm(
            &h_state,
            read_f32_vec(blk.ln2_w, d),
            read_f32_vec(blk.ln2_b, d),
            n,
            d,
            spec.ln_eps,
        );
        let w_up = read_f16_mat(blk.ffn_up_w, ffn, d);
        let b_up = read_f32_vec(blk.ffn_up_b, ffn);
        let mut up_act = linear(&xn2, &w_up, b_up, n, d, ffn);
        for v in &mut up_act {
            *v = gelu_tanh(*v);
        }
        let w_dn = read_f16_mat(blk.ffn_down_w, d, ffn);
        let b_dn = read_f32_vec(blk.ffn_down_b, d);
        let dn_out = linear(&up_act, &w_dn, b_dn, n, ffn, d);
        for i in 0..(n * d) {
            h_state[i] += dn_out[i];
        }
    }

    // 3) Post-LN + `qwen3vl_merger`
    let post = layernorm(
        &h_state,
        read_f32_vec(weights.post_ln_w, d),
        read_f32_vec(weights.post_ln_b, d),
        n,
        d,
        spec.ln_eps,
    );
    let w_mm0 = read_f16_mat(weights.mm0_w, merge_dim, merge_dim);
    let b_mm0 = read_f32_vec(weights.mm0_b, merge_dim);
    let mut mm0 = linear(&post, &w_mm0, b_mm0, n_merged, merge_dim, merge_dim);
    for v in &mut mm0 {
        *v = gelu_exact(*v);
    }
    let w_mm2 = read_f16_mat(weights.mm2_w, out_dim, merge_dim);
    let b_mm2 = read_f32_vec(weights.mm2_b, out_dim);
    let mm2 = linear(&mm0, &w_mm2, b_mm2, n_merged, merge_dim, out_dim);

    let mut out = vec![[0.0f32; 2048]; n_merged];
    for (i, dst) in out.iter_mut().enumerate() {
        dst.copy_from_slice(&mm2[i * out_dim..(i + 1) * out_dim]);
    }
    out
}
