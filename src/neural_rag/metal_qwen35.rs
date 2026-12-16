//! Metal 3.1 + CPU FP32 Reference execution backend for `Qwen3.5-4B` Double-Buffered Layer-Stream.
//!
//! Executes `encode_sequence_hidden_metal` across `0..truncate_layers` by overlapping:
//! - Metal GPU (`qwen4_verify.metallib` QGEMM + GDN + `qwen35_rag.metallib` RMSNorm/SwiGLU/GatedGQA)
//!   on `Ping-Pong Slot[il & 1]`, with
//! - Parallel `F_NOCACHE` `pread` of Layer `il + 1` into `Ping-Pong Slot[(il + 1) & 1]`.
//!
//! All staging arenas are strictly scope-bound (`retained_metal_delta == 0 B` upon return).

use std::ffi::{c_void, CString};
use std::io;
use std::mem::size_of;

use crate::gguf::GgmlType;
use crate::metal_backend::{
    GdnConvPrepParams, GdnParams, MetalContext, QGemmParams, SharedMetalArena,
};
use crate::quant_neon::{dequant_row_f32, dot_f32_neon};

use super::loader::{LayerSubRefs, StagedLayerRefs, StreamingQwen35Source};

const QWEN35_RAG_METALLIB_PATH: &str = env!("QWEN35_RAG_METALLIB_PATH");
const ALIGN_VEC: usize = 256;

#[inline]
const fn align256(x: usize) -> usize {
    (x + ALIGN_VEC - 1) & !(ALIGN_VEC - 1)
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct Qwen35RmsNormParams {
    x_byte_offset: u32,
    add_byte_offset: u32,
    out_byte_offset: u32,
    w_byte_offset: u32,
    dim: u32,
    n_batch: u32,
    has_add: u32,
    eps: f32,
}
const _: () = assert!(size_of::<Qwen35RmsNormParams>() == 32);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct Qwen35ElemwiseParams {
    a_byte_offset: u32,
    b_byte_offset: u32,
    out_byte_offset: u32,
    count: u32,
}
const _: () = assert!(size_of::<Qwen35ElemwiseParams>() == 16);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct Qwen35PackPairParams {
    a_byte_offset: u32,
    b_byte_offset: u32,
    out_byte_offset: u32,
    dim_a: u32,
    dim_b: u32,
    n_batch: u32,
}
const _: () = assert!(size_of::<Qwen35PackPairParams>() == 24);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct Qwen35GqaPrepParams {
    q_raw_byte_offset: u32,
    k_raw_byte_offset: u32,
    q_out_byte_offset: u32,
    gate_out_byte_offset: u32,
    k_out_byte_offset: u32,
    q_norm_w_byte_offset: u32,
    k_norm_w_byte_offset: u32,
    n_batch: u32,
    n_q_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    rope_dims: u32,
    rope_theta: f32,
    rms_eps: f32,
}
const _: () = assert!(size_of::<Qwen35GqaPrepParams>() == 56);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct Qwen35GqaAttnParams {
    q_byte_offset: u32,
    gate_byte_offset: u32,
    k_byte_offset: u32,
    v_byte_offset: u32,
    out_byte_offset: u32,
    n_batch: u32,
    n_q_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    scale: f32,
}
const _: () = assert!(size_of::<Qwen35GqaAttnParams>() == 40);

extern "C" {
    fn qwen35_rag_metal_init(base_ctx: *mut c_void, metallib_path: *const i8) -> *mut c_void;
    fn qwen35_rag_metal_free(r: *mut c_void);
    fn qwen35_rag_encode_rmsnorm(
        r: *mut c_void,
        base_ctx: *mut c_void,
        w_buf: *mut c_void,
        act_buf: *mut c_void,
        params_ptr: *const c_void,
        params_len: usize,
        n_batch: u32,
    );
    fn qwen35_rag_encode_swiglu_mul(
        r: *mut c_void,
        base_ctx: *mut c_void,
        act_buf: *mut c_void,
        params_ptr: *const c_void,
        params_len: usize,
        count: u32,
    );
    fn qwen35_rag_encode_residual_add(
        r: *mut c_void,
        base_ctx: *mut c_void,
        act_buf: *mut c_void,
        params_ptr: *const c_void,
        params_len: usize,
        count: u32,
    );
    fn qwen35_rag_encode_mul_elemwise(
        r: *mut c_void,
        base_ctx: *mut c_void,
        act_buf: *mut c_void,
        params_ptr: *const c_void,
        params_len: usize,
        count: u32,
    );
    fn qwen35_rag_encode_pack_pair(
        r: *mut c_void,
        base_ctx: *mut c_void,
        act_buf: *mut c_void,
        params_ptr: *const c_void,
        params_len: usize,
        total_dim: u32,
        n_batch: u32,
    );
    fn qwen35_rag_encode_gqa_rope_prep(
        r: *mut c_void,
        base_ctx: *mut c_void,
        w_buf: *mut c_void,
        act_buf: *mut c_void,
        params_ptr: *const c_void,
        params_len: usize,
        total_heads: u32,
        n_batch: u32,
        head_dim: u32,
    );
    fn qwen35_rag_encode_gqa_causal_attn(
        r: *mut c_void,
        base_ctx: *mut c_void,
        act_buf: *mut c_void,
        params_ptr: *const c_void,
        params_len: usize,
        n_q_heads: u32,
        n_batch: u32,
        head_dim: u32,
    );
}

/// Safe RAII handle to the `qwen35_rag.metallib` pipeline states.
pub struct Qwen35RagMetal {
    raw: *mut c_void,
}

impl Qwen35RagMetal {
    pub fn init(metal: &MetalContext) -> io::Result<Self> {
        let c_path = CString::new(QWEN35_RAG_METALLIB_PATH)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
        // SAFETY: `metal.raw_handle()` is a live `Qwen4MetalCtx*` and `c_path` is a valid NUL-terminated path.
        let raw =
            unsafe { qwen35_rag_metal_init(metal.raw_handle() as *mut c_void, c_path.as_ptr()) };
        if raw.is_null() {
            return Err(io::Error::other(
                "Failed initializing Qwen35RagMetal pipelines",
            ));
        }
        Ok(Self { raw })
    }

    fn encode_rmsnorm(
        &self,
        metal: &MetalContext,
        w_arena: &SharedMetalArena,
        act: &SharedMetalArena,
        p: &Qwen35RmsNormParams,
    ) {
        // SAFETY: `self.raw`, `metal.raw_handle()`, `w_arena`, `act` are valid live Metal objects.
        unsafe {
            qwen35_rag_encode_rmsnorm(
                self.raw,
                metal.raw_handle() as *mut c_void,
                w_arena.mtl_handle() as *mut c_void,
                act.mtl_handle() as *mut c_void,
                p as *const _ as *const c_void,
                size_of::<Qwen35RmsNormParams>(),
                p.n_batch,
            );
        }
    }

    fn encode_swiglu_mul(
        &self,
        metal: &MetalContext,
        act: &SharedMetalArena,
        p: &Qwen35ElemwiseParams,
    ) {
        // SAFETY: All Metal handles and params pointer are valid for the duration of the FFI call.
        unsafe {
            qwen35_rag_encode_swiglu_mul(
                self.raw,
                metal.raw_handle() as *mut c_void,
                act.mtl_handle() as *mut c_void,
                p as *const _ as *const c_void,
                size_of::<Qwen35ElemwiseParams>(),
                p.count,
            );
        }
    }

    fn encode_residual_add(
        &self,
        metal: &MetalContext,
        act: &SharedMetalArena,
        p: &Qwen35ElemwiseParams,
    ) {
        // SAFETY: All Metal handles and params pointer are valid for the duration of the FFI call.
        unsafe {
            qwen35_rag_encode_residual_add(
                self.raw,
                metal.raw_handle() as *mut c_void,
                act.mtl_handle() as *mut c_void,
                p as *const _ as *const c_void,
                size_of::<Qwen35ElemwiseParams>(),
                p.count,
            );
        }
    }

    fn encode_mul_elemwise(
        &self,
        metal: &MetalContext,
        act: &SharedMetalArena,
        p: &Qwen35ElemwiseParams,
    ) {
        // SAFETY: All Metal handles and params pointer are valid for the duration of the FFI call.
        unsafe {
            qwen35_rag_encode_mul_elemwise(
                self.raw,
                metal.raw_handle() as *mut c_void,
                act.mtl_handle() as *mut c_void,
                p as *const _ as *const c_void,
                size_of::<Qwen35ElemwiseParams>(),
                p.count,
            );
        }
    }

    fn encode_pack_pair(
        &self,
        metal: &MetalContext,
        act: &SharedMetalArena,
        p: &Qwen35PackPairParams,
    ) {
        // SAFETY: All Metal handles and params pointer are valid for the duration of the FFI call.
        unsafe {
            qwen35_rag_encode_pack_pair(
                self.raw,
                metal.raw_handle() as *mut c_void,
                act.mtl_handle() as *mut c_void,
                p as *const _ as *const c_void,
                size_of::<Qwen35PackPairParams>(),
                p.dim_a + p.dim_b,
                p.n_batch,
            );
        }
    }

    fn encode_gqa_rope_prep(
        &self,
        metal: &MetalContext,
        w_arena: &SharedMetalArena,
        act: &SharedMetalArena,
        p: &Qwen35GqaPrepParams,
    ) {
        // SAFETY: All Metal handles and params pointer are valid for the duration of the FFI call.
        unsafe {
            qwen35_rag_encode_gqa_rope_prep(
                self.raw,
                metal.raw_handle() as *mut c_void,
                w_arena.mtl_handle() as *mut c_void,
                act.mtl_handle() as *mut c_void,
                p as *const _ as *const c_void,
                size_of::<Qwen35GqaPrepParams>(),
                p.n_q_heads + p.n_kv_heads,
                p.n_batch,
                p.head_dim,
            );
        }
    }

    fn encode_gqa_causal_attn(
        &self,
        metal: &MetalContext,
        act: &SharedMetalArena,
        p: &Qwen35GqaAttnParams,
    ) {
        // SAFETY: All Metal handles and params pointer are valid for the duration of the FFI call.
        unsafe {
            qwen35_rag_encode_gqa_causal_attn(
                self.raw,
                metal.raw_handle() as *mut c_void,
                act.mtl_handle() as *mut c_void,
                p as *const _ as *const c_void,
                size_of::<Qwen35GqaAttnParams>(),
                p.n_q_heads,
                p.n_batch,
                p.head_dim,
            );
        }
    }
}

impl Drop for Qwen35RagMetal {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: `self.raw` was allocated by `qwen35_rag_metal_init` and is freed once.
            unsafe { qwen35_rag_metal_free(self.raw) };
            self.raw = core::ptr::null_mut();
        }
    }
}

/// Disjoint-union activation arena layout for one sequence pass (`<= 512` tokens -> `~40 MiB`).
struct Qwen35ActOffsets {
    x_hidden: u32, // [B, H]
    x_norm: u32,   // [B, H]
    sub_out: u32,  // [B, H]
    // Branch A: GDN
    gdn_qkvz: u32,      // [B, 12288]
    gdn_qkv_tmp: u32,   // [B, 8192]
    gdn_z_tmp: u32,     // [B, 4096]
    gdn_ba: u32,        // [B, 64]
    gdn_beta_tmp: u32,  // [B, 32]
    gdn_alpha_tmp: u32, // [B, 32]
    gdn_conv_raw: u32,  // [B, 8192]
    gdn_q_l2: u32,      // [B, 2048]
    gdn_k_l2: u32,      // [B, 2048]
    gdn_v: u32,         // [B, 4096]
    gdn_z: u32,         // [B, 4096]
    gdn_decay: u32,     // [B, 32]
    gdn_beta: u32,      // [B, 32]
    gdn_raw_out: u32,   // [B, 4096]
    gdn_gated_out: u32, // [B, 4096]
    // Branch B: Gated GQA
    gqa_q_raw: u32, // [B, n_q * 2 * hd]
    gqa_k_raw: u32, // [B, n_kv * hd]
    gqa_v: u32,     // [B, n_kv * hd]
    gqa_q: u32,     // [B, n_q * hd]
    gqa_gate: u32,  // [B, n_q * hd]
    gqa_k: u32,     // [B, n_kv * hd]
    gqa_out: u32,   // [B, n_q * hd]
    // Branch C: Dense SwiGLU FFN
    ffn_gate: u32, // [B, I]
    ffn_up: u32,   // [B, I]
    total_bytes: usize,
}

impl Qwen35ActOffsets {
    fn build(b: usize, hidden: usize, inter: usize, n_q: usize, n_kv: usize, hd: usize) -> Self {
        let mut cur = 0usize;
        let mut alloc = |n_f32: usize| -> u32 {
            let off = cur as u32;
            cur = align256(cur + n_f32 * 4);
            off
        };
        let x_hidden = alloc(b * hidden);
        let x_norm = alloc(b * hidden);
        let sub_out = alloc(b * hidden);
        let union_base = cur;

        // Branch A: GDN
        let mut cg = union_base;
        let mut ag = |n_f32: usize| -> u32 {
            let o = cg as u32;
            cg = align256(cg + n_f32 * 4);
            o
        };
        let gdn_qkvz = ag(b * 12288);
        let gdn_qkv_tmp = ag(b * 8192);
        let gdn_z_tmp = ag(b * 4096);
        let gdn_ba = ag(b * 64);
        let gdn_beta_tmp = ag(b * 32);
        let gdn_alpha_tmp = ag(b * 32);
        let gdn_conv_raw = ag(b * 8192);
        let gdn_q_l2 = ag(b * 2048);
        let gdn_k_l2 = ag(b * 2048);
        let gdn_v = ag(b * 4096);
        let gdn_z = ag(b * 4096);
        let gdn_decay = ag(b * 32);
        let gdn_beta = ag(b * 32);
        let gdn_raw_out = ag(b * 4096);
        let gdn_gated_out = ag(b * 4096);

        // Branch B: Gated GQA
        let mut ca = union_base;
        let mut aa = |n_f32: usize| -> u32 {
            let o = ca as u32;
            ca = align256(ca + n_f32 * 4);
            o
        };
        let gqa_q_raw = aa(b * n_q * 2 * hd);
        let gqa_k_raw = aa(b * n_kv * hd);
        let gqa_v = aa(b * n_kv * hd);
        let gqa_q = aa(b * n_q * hd);
        let gqa_gate = aa(b * n_q * hd);
        let gqa_k = aa(b * n_kv * hd);
        let gqa_out = aa(b * n_q * hd);

        // Branch C: Dense SwiGLU FFN
        let mut cf = union_base;
        let mut af = |n_f32: usize| -> u32 {
            let o = cf as u32;
            cf = align256(cf + n_f32 * 4);
            o
        };
        let ffn_gate = af(b * inter);
        let ffn_up = af(b * inter);

        let total_bytes = align256(cg.max(ca).max(cf));
        Self {
            x_hidden,
            x_norm,
            sub_out,
            gdn_qkvz,
            gdn_qkv_tmp,
            gdn_z_tmp,
            gdn_ba,
            gdn_beta_tmp,
            gdn_alpha_tmp,
            gdn_conv_raw,
            gdn_q_l2,
            gdn_k_l2,
            gdn_v,
            gdn_z,
            gdn_decay,
            gdn_beta,
            gdn_raw_out,
            gdn_gated_out,
            gqa_q_raw,
            gqa_k_raw,
            gqa_v,
            gqa_q,
            gqa_gate,
            gqa_k,
            gqa_out,
            ffn_gate,
            ffn_up,
            total_bytes,
        }
    }
}

struct EncodeLayerCtx<'a> {
    metal: &'a MetalContext,
    rag: &'a Qwen35RagMetal,
    w_arena: &'a SharedMetalArena,
    act: &'a SharedMetalArena,
    gdn_state_arena: &'a SharedMetalArena,
    gdn_conv_off: u64,
    off: &'a Qwen35ActOffsets,
    refs: &'a StagedLayerRefs,
    spec: &'a super::config::Qwen35ModelSpec,
    n_batch: usize,
}

fn encode_layer_on_metal(c: &EncodeLayerCtx<'_>) {
    let metal = c.metal;
    let rag = c.rag;
    let w_arena = c.w_arena;
    let act = c.act;
    let gdn_state_arena = c.gdn_state_arena;
    let gdn_conv_off = c.gdn_conv_off;
    let off = c.off;
    let refs = c.refs;
    let spec = c.spec;
    let n_batch = c.n_batch;
    let nb = n_batch as u32;
    let h = spec.hidden_size;
    let inter = spec.intermediate_size;
    let qgemm = |w_off: u64, w_ty: GgmlType, x_off: u32, y_off: u32, n_in: usize, n_out: usize| {
        metal.encode_qgemm(
            w_arena,
            act,
            &QGemmParams {
                w_byte_offset: w_off,
                x_byte_offset: x_off,
                y_byte_offset: y_off,
                ggml_type: w_ty as u32,
                n_in: n_in as u32,
                n_out: n_out as u32,
                n_batch: nb,
                accumulate: 0,
                alpha: 1.0,
                miss_info_byte_offset: u32::MAX,
                pad0: 0,
            },
        );
    };

    // 1) Pre-attention RMSNorm (`x_hidden -> x_norm`)
    rag.encode_rmsnorm(
        metal,
        w_arena,
        act,
        &Qwen35RmsNormParams {
            x_byte_offset: off.x_hidden,
            add_byte_offset: 0,
            out_byte_offset: off.x_norm,
            w_byte_offset: refs.attn_norm.offset as u32,
            dim: h as u32,
            n_batch: nb,
            has_add: 0,
            eps: spec.rms_norm_eps,
        },
    );

    // 2) Sublayer: GDN or Gated GQA -> `sub_out`
    match refs.sub {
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
        } => {
            if let Some(fused) = qkv_gate_fused {
                qgemm(
                    fused.offset,
                    fused.ggml_type,
                    off.x_norm,
                    off.gdn_qkvz,
                    h,
                    12288,
                );
            } else {
                let qkv = qkv_split.unwrap();
                let z = gate_split.unwrap();
                qgemm(
                    qkv.offset,
                    qkv.ggml_type,
                    off.x_norm,
                    off.gdn_qkv_tmp,
                    h,
                    8192,
                );
                qgemm(z.offset, z.ggml_type, off.x_norm, off.gdn_z_tmp, h, 4096);
                rag.encode_pack_pair(
                    metal,
                    act,
                    &Qwen35PackPairParams {
                        a_byte_offset: off.gdn_qkv_tmp,
                        b_byte_offset: off.gdn_z_tmp,
                        out_byte_offset: off.gdn_qkvz,
                        dim_a: 8192,
                        dim_b: 4096,
                        n_batch: nb,
                    },
                );
            }
            if let Some(fused) = ba_fused {
                qgemm(fused.offset, fused.ggml_type, off.x_norm, off.gdn_ba, h, 64);
            } else {
                let b_t = beta_split.unwrap();
                let a_t = alpha_split.unwrap();
                qgemm(
                    b_t.offset,
                    b_t.ggml_type,
                    off.x_norm,
                    off.gdn_beta_tmp,
                    h,
                    32,
                );
                qgemm(
                    a_t.offset,
                    a_t.ggml_type,
                    off.x_norm,
                    off.gdn_alpha_tmp,
                    h,
                    32,
                );
                rag.encode_pack_pair(
                    metal,
                    act,
                    &Qwen35PackPairParams {
                        a_byte_offset: off.gdn_beta_tmp,
                        b_byte_offset: off.gdn_alpha_tmp,
                        out_byte_offset: off.gdn_ba,
                        dim_a: 32,
                        dim_b: 32,
                        n_batch: nb,
                    },
                );
            }

            metal.encode_gdn_conv_prep(
                w_arena,
                act,
                gdn_state_arena,
                gdn_conv_off as usize,
                &GdnConvPrepParams {
                    qkvz_byte_offset: off.gdn_qkvz,
                    ba_byte_offset: off.gdn_ba,
                    conv_raw_byte_offset: off.gdn_conv_raw,
                    q_l2_byte_offset: off.gdn_q_l2,
                    k_l2_byte_offset: off.gdn_k_l2,
                    v_out_byte_offset: off.gdn_v,
                    z_out_byte_offset: off.gdn_z,
                    decay_out_byte_offset: off.gdn_decay,
                    beta_out_byte_offset: off.gdn_beta,
                    align_pad: 0,
                    conv_w_core_offset: conv1d.offset,
                    dt_bias_core_offset: dt_bias.offset,
                    ssm_a_core_offset: ssm_a.offset,
                    n_batch: nb,
                    base_slot: 0,
                    ring_slots: 2,
                    parent_packed: 0xFFFF_FFFE,
                },
            );
            metal.encode_gdn_recurrence(
                w_arena,
                act,
                gdn_state_arena,
                0,
                &GdnParams {
                    q_byte_offset: off.gdn_q_l2,
                    k_byte_offset: off.gdn_k_l2,
                    v_byte_offset: off.gdn_v,
                    decay_byte_offset: off.gdn_decay,
                    beta_byte_offset: off.gdn_beta,
                    z_byte_offset: off.gdn_z,
                    raw_out_byte_offset: off.gdn_raw_out,
                    gated_out_byte_offset: off.gdn_gated_out,
                    ssm_norm_core_offset: ssm_norm.offset,
                    n_batch: nb,
                    base_slot: 0,
                    ring_slots: 2,
                    parent_packed: 0xFFFF_FFFE,
                    wy_a_inv_byte_offset: 0,
                    wy_w_byte_offset: 0,
                    wy_u_byte_offset: 0,
                    pad0: 0,
                },
            );
            // Qwen3.5 GDN uses `silu(z) = z * sigmoid(z)` output gate (the ONE difference from Qwen4's `sigmoid(z)`!).
            rag.encode_mul_elemwise(
                metal,
                act,
                &Qwen35ElemwiseParams {
                    a_byte_offset: off.gdn_gated_out,
                    b_byte_offset: off.gdn_z,
                    out_byte_offset: off.gdn_gated_out,
                    count: (n_batch * 4096) as u32,
                },
            );
            qgemm(
                ssm_out.offset,
                ssm_out.ggml_type,
                off.gdn_gated_out,
                off.sub_out,
                4096,
                h,
            );
        }
        LayerSubRefs::GatedGqa {
            attn_q,
            attn_k,
            attn_v,
            attn_q_norm,
            attn_k_norm,
            attn_output,
        } => {
            let n_q = spec.n_q_heads;
            let n_kv = spec.n_kv_heads;
            let hd = spec.head_dim;
            qgemm(
                attn_q.offset,
                attn_q.ggml_type,
                off.x_norm,
                off.gqa_q_raw,
                h,
                n_q * 2 * hd,
            );
            qgemm(
                attn_k.offset,
                attn_k.ggml_type,
                off.x_norm,
                off.gqa_k_raw,
                h,
                n_kv * hd,
            );
            qgemm(
                attn_v.offset,
                attn_v.ggml_type,
                off.x_norm,
                off.gqa_v,
                h,
                n_kv * hd,
            );
            rag.encode_gqa_rope_prep(
                metal,
                w_arena,
                act,
                &Qwen35GqaPrepParams {
                    q_raw_byte_offset: off.gqa_q_raw,
                    k_raw_byte_offset: off.gqa_k_raw,
                    q_out_byte_offset: off.gqa_q,
                    gate_out_byte_offset: off.gqa_gate,
                    k_out_byte_offset: off.gqa_k,
                    q_norm_w_byte_offset: attn_q_norm.offset as u32,
                    k_norm_w_byte_offset: attn_k_norm.offset as u32,
                    n_batch: nb,
                    n_q_heads: n_q as u32,
                    n_kv_heads: n_kv as u32,
                    head_dim: hd as u32,
                    rope_dims: spec.rope_dims as u32,
                    rope_theta: spec.rope_theta,
                    rms_eps: spec.rms_norm_eps,
                },
            );
            rag.encode_gqa_causal_attn(
                metal,
                act,
                &Qwen35GqaAttnParams {
                    q_byte_offset: off.gqa_q,
                    gate_byte_offset: off.gqa_gate,
                    k_byte_offset: off.gqa_k,
                    v_byte_offset: off.gqa_v,
                    out_byte_offset: off.gqa_out,
                    n_batch: nb,
                    n_q_heads: n_q as u32,
                    n_kv_heads: n_kv as u32,
                    head_dim: hd as u32,
                    scale: 1.0f32 / (hd as f32).sqrt(),
                },
            );
            qgemm(
                attn_output.offset,
                attn_output.ggml_type,
                off.gqa_out,
                off.sub_out,
                n_q * hd,
                h,
            );
        }
    }

    // 3) Fused Residual Add (`x_hidden += sub_out`) + Post-Attention RMSNorm (`-> x_norm`)
    rag.encode_rmsnorm(
        metal,
        w_arena,
        act,
        &Qwen35RmsNormParams {
            x_byte_offset: off.x_hidden,
            add_byte_offset: off.sub_out,
            out_byte_offset: off.x_norm,
            w_byte_offset: refs.post_attn_norm.offset as u32,
            dim: h as u32,
            n_batch: nb,
            has_add: 1,
            eps: spec.rms_norm_eps,
        },
    );

    // 4) Dense SwiGLU FFN (`gate + up -> silu(gate)*up -> down -> x_hidden += sub_out`)
    qgemm(
        refs.ffn_gate.offset,
        refs.ffn_gate.ggml_type,
        off.x_norm,
        off.ffn_gate,
        h,
        inter,
    );
    qgemm(
        refs.ffn_up.offset,
        refs.ffn_up.ggml_type,
        off.x_norm,
        off.ffn_up,
        h,
        inter,
    );
    rag.encode_swiglu_mul(
        metal,
        act,
        &Qwen35ElemwiseParams {
            a_byte_offset: off.ffn_gate,
            b_byte_offset: off.ffn_up,
            out_byte_offset: off.ffn_gate,
            count: (n_batch * inter) as u32,
        },
    );
    qgemm(
        refs.ffn_down.offset,
        refs.ffn_down.ggml_type,
        off.ffn_gate,
        off.sub_out,
        inter,
        h,
    );
    rag.encode_residual_add(
        metal,
        act,
        &Qwen35ElemwiseParams {
            a_byte_offset: off.x_hidden,
            b_byte_offset: off.sub_out,
            out_byte_offset: off.x_hidden,
            count: (n_batch * h) as u32,
        },
    );
}

/// Runs Double-Buffered Layer-Streaming forward pass across `0..truncate_layers` on Metal GPU,
/// returning the RMS-normalized final-token hidden vector `[hidden_size]` (plus peak Metal bytes delta).
pub fn encode_last_hidden_metal(
    metal: &MetalContext,
    rag: &Qwen35RagMetal,
    source: &StreamingQwen35Source,
    token_ids: &[u32],
    truncate_layers: usize,
) -> io::Result<(Vec<f32>, u64)> {
    assert!(!token_ids.is_empty());
    let spec = &source.spec;
    let n_layers = truncate_layers.clamp(1, spec.num_layers);
    let n_batch = token_ids.len();
    let h = spec.hidden_size;

    let base_alloc = metal.memory_snapshot().metal_allocated_bytes;

    // Ephemeral allocations: dropped at function exit -> `0 B` retained!
    let mut ping_pong = source.alloc_ping_pong_arenas(metal);
    let off = Qwen35ActOffsets::build(
        n_batch,
        h,
        spec.intermediate_size,
        spec.n_q_heads,
        spec.n_kv_heads,
        spec.head_dim,
    );
    let mut act = SharedMetalArena::new(metal, off.total_bytes);
    // Reusable GDN state buffer: `2 slots * 1 MiB (S) + 2 slots * 96 KiB (conv)` = `2.2 MiB`!
    let gdn_s_bytes = 2 * 32 * 128 * 128 * 2;
    let gdn_conv_off = align256(gdn_s_bytes) as u64;
    let gdn_conv_bytes = 2 * 3 * 8192 * 4;
    let mut gdn_state = SharedMetalArena::new(metal, (gdn_conv_off as usize) + gdn_conv_bytes);

    let peak_alloc = metal.memory_snapshot().metal_allocated_bytes;
    let peak_delta = peak_alloc.saturating_sub(base_alloc);

    // 1) Fetch token embeddings on demand (`0 MiB` embedding table in RAM!).
    source.fetch_token_embeddings_into(
        token_ids,
        act.f32_mut_slice_at(off.x_hidden as usize, n_batch * h),
    )?;

    // 2) Preload Layer 0 into Ping-Pong Slot 0, then overlap Layer `il` GPU with Layer `il + 1` NVMe!
    let mut cur_refs = source.load_layer_into_arena(0, &mut ping_pong[0])?;
    for il in 0..n_layers {
        let cur_slot = il & 1;
        let next_slot = (il + 1) & 1;
        if matches!(cur_refs.sub, LayerSubRefs::Gdn { .. }) {
            // Reset single-layer ephemeral GDN state before launching Layer `il` (`2.2 MiB` zero).
            gdn_state.as_mut_slice().fill(0);
        }

        metal.begin_batch();
        encode_layer_on_metal(&EncodeLayerCtx {
            metal,
            rag,
            w_arena: &ping_pong[cur_slot],
            act: &act,
            gdn_state_arena: &gdn_state,
            gdn_conv_off,
            off: &off,
            refs: &cur_refs,
            spec,
            n_batch,
        });
        metal.submit_async();

        let next_refs = if il + 1 < n_layers {
            Some(source.load_layer_into_arena(il + 1, &mut ping_pong[next_slot])?)
        } else {
            None
        };
        let _gpu_ms = metal.wait_inflight();
        if let Some(nr) = next_refs {
            cur_refs = nr;
        }
    }

    // 3) Apply final `output_norm` to the last token row on CPU (`2560` floats = `< 2 µs`).
    let last_raw = act.f32_slice_at(off.x_hidden as usize + (n_batch - 1) * h * 4, h);
    let mut ss = 0.0f32;
    for &v in last_raw {
        ss += v * v;
    }
    let inv_rms = 1.0f32 / (ss / (h as f32) + spec.rms_norm_eps).sqrt();
    let out_w = source.output_norm_weights();
    let mut normed = vec![0.0f32; h];
    for d in 0..h {
        normed[d] = last_raw[d] * inv_rms * out_w[d];
    }

    drop(gdn_state);
    drop(act);
    drop(ping_pong);
    Ok((normed, peak_delta))
}

/// Layer-Outer, Sequence-Inner Double-Buffered Streaming across `0..truncate_layers`!
/// Reads each `Qwen3.5-4B` layer (`~67 MiB`) from SSD **ONCE** per group of up to `group_cap`
/// sequences instead of once per sequence (`8x–16x` less NVMe I/O for Cross-Encoder reranking
/// and `.q4rag` neural embedding indexing), while keeping `Peak Metal Delta <= 220 MiB` and
/// `Retained = 0 B`!
pub fn encode_many_last_hiddens_metal(
    metal: &MetalContext,
    rag: &Qwen35RagMetal,
    source: &StreamingQwen35Source,
    sequences: &[Vec<u32>],
    truncate_layers: usize,
) -> io::Result<(Vec<Vec<f32>>, u64)> {
    if sequences.is_empty() {
        return Ok((Vec::new(), 0));
    }
    if sequences.len() == 1 {
        let (v, pk) = encode_last_hidden_metal(metal, rag, source, &sequences[0], truncate_layers)?;
        return Ok((vec![v], pk));
    }
    let spec = &source.spec;
    let n_layers = truncate_layers.clamp(1, spec.num_layers);
    let h = spec.hidden_size;
    let base_alloc = metal.memory_snapshot().metal_allocated_bytes;

    // Process in groups of up to `16` sequences so CPU hidden-state staging stays `<= 45 MiB`
    // while cutting SSD reads by up to `16x`!
    const GROUP_CAP: usize = 16;
    let mut all_out: Vec<Vec<f32>> = Vec::with_capacity(sequences.len());
    let mut peak_delta = 0u64;

    let mut ping_pong = source.alloc_ping_pong_arenas(metal);
    let gdn_s_bytes = 2 * 32 * 128 * 128 * 2;
    let gdn_conv_off = align256(gdn_s_bytes) as u64;
    let gdn_conv_bytes = 2 * 3 * 8192 * 4;
    let mut gdn_state = SharedMetalArena::new(metal, (gdn_conv_off as usize) + gdn_conv_bytes);

    let max_b_global = sequences.iter().map(|s| s.len().max(1)).max().unwrap_or(1);
    let off = Qwen35ActOffsets::build(
        max_b_global,
        h,
        spec.intermediate_size,
        spec.n_q_heads,
        spec.n_kv_heads,
        spec.head_dim,
    );
    let mut act = SharedMetalArena::new(metal, off.total_bytes);
    let cur_delta = metal
        .memory_snapshot()
        .metal_allocated_bytes
        .saturating_sub(base_alloc);
    peak_delta = peak_delta.max(cur_delta);

    for group in sequences.chunks(GROUP_CAP) {
        let mut hiddens: Vec<Vec<f32>> = Vec::with_capacity(group.len());
        for seq in group {
            assert!(!seq.is_empty());
            let mut emb = vec![0.0f32; seq.len() * h];
            source.fetch_token_embeddings_into(seq, &mut emb)?;
            hiddens.push(emb);
        }

        let mut cur_refs = source.load_layer_into_arena(0, &mut ping_pong[0])?;
        for il in 0..n_layers {
            let cur_slot = il & 1;
            let next_slot = (il + 1) & 1;
            let is_gdn = matches!(cur_refs.sub, LayerSubRefs::Gdn { .. });

            // Run sequences `0..group.len()-1` synchronously on `ping_pong[cur_slot]`,
            // then overlap the LAST sequence's GPU execution with NVMe preload of Layer `il + 1`!
            let last_idx = group.len() - 1;
            for (si, seq_h) in hiddens.iter_mut().enumerate() {
                let nb = group[si].len();
                let n_f32 = nb * h;
                if is_gdn {
                    gdn_state.as_mut_slice().fill(0);
                }
                act.f32_mut_slice_at(off.x_hidden as usize, n_f32)
                    .copy_from_slice(seq_h);
                metal.begin_batch();
                encode_layer_on_metal(&EncodeLayerCtx {
                    metal,
                    rag,
                    w_arena: &ping_pong[cur_slot],
                    act: &act,
                    gdn_state_arena: &gdn_state,
                    gdn_conv_off,
                    off: &off,
                    refs: &cur_refs,
                    spec,
                    n_batch: nb,
                });
                metal.submit_async();

                if si == last_idx {
                    let next_refs = if il + 1 < n_layers {
                        Some(source.load_layer_into_arena(il + 1, &mut ping_pong[next_slot])?)
                    } else {
                        None
                    };
                    let _gpu_ms = metal.wait_inflight();
                    seq_h.copy_from_slice(act.f32_slice_at(off.x_hidden as usize, n_f32));
                    if let Some(nr) = next_refs {
                        cur_refs = nr;
                    }
                } else {
                    let _gpu_ms = metal.wait_inflight();
                    seq_h.copy_from_slice(act.f32_slice_at(off.x_hidden as usize, n_f32));
                }
            }
        }

        let out_w = source.output_norm_weights();
        for (si, seq_h) in hiddens.iter().enumerate() {
            let nb = group[si].len();
            let last_raw = &seq_h[(nb - 1) * h..nb * h];
            let mut ss = 0.0f32;
            for &v in last_raw {
                ss += v * v;
            }
            let inv_rms = 1.0f32 / (ss / (h as f32) + spec.rms_norm_eps).sqrt();
            let mut normed = vec![0.0f32; h];
            for d in 0..h {
                normed[d] = last_raw[d] * inv_rms * out_w[d];
            }
            all_out.push(normed);
        }
    }

    drop(act);
    drop(gdn_state);
    drop(ping_pong);
    Ok((all_out, peak_delta))
}

/// Computes an L2-normalized Last-Token Causal Embedding `[hidden_size]` using `Qwen3.5-4B` Layer-Stream.
pub fn encode_causal_embedding_metal(
    metal: &MetalContext,
    rag: &Qwen35RagMetal,
    source: &StreamingQwen35Source,
    token_ids: &[u32],
    truncate_layers: usize,
) -> io::Result<(Vec<f32>, u64)> {
    let (mut v, peak) = encode_last_hidden_metal(metal, rag, source, token_ids, truncate_layers)?;
    let norm = dot_f32_neon(&v, &v).sqrt().max(1e-12);
    for x in &mut v {
        *x /= norm;
    }
    Ok((v, peak))
}

/// Computes Cross-Encoder `P(Yes | query, chunk)` using ONLY the 2 output rows (`yes_row`, `no_row`)!
pub fn score_yes_no_from_hidden(normed_hidden: &[f32], yes_row: &[f32], no_row: &[f32]) -> f32 {
    let l_yes = dot_f32_neon(normed_hidden, yes_row);
    let l_no = dot_f32_neon(normed_hidden, no_row);
    let diff = (l_yes - l_no).clamp(-40.0, 40.0);
    1.0f32 / (1.0f32 + (-diff).exp())
}

// ============================================================================
// Pure CPU FP32 Reference (`verify-rag` Numerical Parity Oracle!)
// ============================================================================

fn cpu_matvec_quant(
    arena: &SharedMetalArena,
    tref: super::loader::Qwen35TensorRef,
    x: &[f32],
    n_in: usize,
    n_out: usize,
    n_batch: usize,
) -> Vec<f32> {
    let row_b = tref.ggml_type.row_bytes(n_in);
    let raw = arena.slice_at(tref.offset as usize, row_b * n_out);
    let mut w_row = vec![0.0f32; n_in];
    let mut y = vec![0.0f32; n_batch * n_out];
    for r in 0..n_out {
        dequant_row_f32(tref.ggml_type, &raw[r * row_b..(r + 1) * row_b], &mut w_row);
        for t in 0..n_batch {
            let mut acc = 0.0f64;
            let xt = &x[t * n_in..(t + 1) * n_in];
            for d in 0..n_in {
                acc += (w_row[d] as f64) * (xt[d] as f64);
            }
            y[t * n_out + r] = acc as f32;
        }
    }
    y
}

fn cpu_rmsnorm(x: &[f32], w: &[f32], dim: usize, n_batch: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; n_batch * dim];
    for t in 0..n_batch {
        let row = &x[t * dim..(t + 1) * dim];
        let ss: f64 = row.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let inv = (1.0 / (ss / (dim as f64) + eps as f64).sqrt()) as f32;
        for d in 0..dim {
            out[t * dim + d] = row[d] * inv * w[d];
        }
    }
    out
}

/// Bit-exact CPU FP32 reference pass for `verify-rag` (`cos >= 0.9999` vs Metal GPU!).
pub fn encode_last_hidden_cpu_ref(
    metal: &MetalContext,
    source: &StreamingQwen35Source,
    token_ids: &[u32],
    truncate_layers: usize,
) -> io::Result<Vec<f32>> {
    let spec = &source.spec;
    let n_layers = truncate_layers.clamp(1, spec.num_layers);
    let b = token_ids.len();
    let h = spec.hidden_size;
    let inter = spec.intermediate_size;

    let mut x = vec![0.0f32; b * h];
    source.fetch_token_embeddings_into(token_ids, &mut x)?;
    let mut stage = SharedMetalArena::new_uninit(metal, source.max_layer_bytes);

    for il in 0..n_layers {
        let refs = source.load_layer_into_arena(il, &mut stage)?;
        let w_an = stage
            .f32_slice_at(refs.attn_norm.offset as usize, h)
            .to_vec();
        let xn = cpu_rmsnorm(&x, &w_an, h, b, spec.rms_norm_eps);

        let sub_out = match refs.sub {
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
            } => {
                let qkvz = if let Some(f) = qkv_gate_fused {
                    cpu_matvec_quant(&stage, f, &xn, h, 12288, b)
                } else {
                    let qkv = cpu_matvec_quant(&stage, qkv_split.unwrap(), &xn, h, 8192, b);
                    let z = cpu_matvec_quant(&stage, gate_split.unwrap(), &xn, h, 4096, b);
                    let mut p = vec![0.0f32; b * 12288];
                    for t in 0..b {
                        p[t * 12288..t * 12288 + 8192]
                            .copy_from_slice(&qkv[t * 8192..(t + 1) * 8192]);
                        p[t * 12288 + 8192..(t + 1) * 12288]
                            .copy_from_slice(&z[t * 4096..(t + 1) * 4096]);
                    }
                    p
                };
                let ba = if let Some(f) = ba_fused {
                    cpu_matvec_quant(&stage, f, &xn, h, 64, b)
                } else {
                    let bt = cpu_matvec_quant(&stage, beta_split.unwrap(), &xn, h, 32, b);
                    let at = cpu_matvec_quant(&stage, alpha_split.unwrap(), &xn, h, 32, b);
                    let mut p = vec![0.0f32; b * 64];
                    for t in 0..b {
                        p[t * 64..t * 64 + 32].copy_from_slice(&bt[t * 32..(t + 1) * 32]);
                        p[t * 64 + 32..(t + 1) * 64].copy_from_slice(&at[t * 32..(t + 1) * 32]);
                    }
                    p
                };
                let conv_w = stage.f32_slice_at(conv1d.offset as usize, 4 * 8192);
                let dt_b = stage.f32_slice_at(dt_bias.offset as usize, 32);
                let sa = stage.f32_slice_at(ssm_a.offset as usize, 32);
                let sn = stage.f32_slice_at(ssm_norm.offset as usize, 128);

                let mut conv_out = vec![0.0f32; b * 8192];
                for c in 0..8192 {
                    let (mut h0, mut h1, mut h2) = (0.0f32, 0.0f32, 0.0f32);
                    let w0 = conv_w[c * 4];
                    let w1 = conv_w[c * 4 + 1];
                    let w2 = conv_w[c * 4 + 2];
                    let w3 = conv_w[c * 4 + 3];
                    for t in 0..b {
                        let xc = qkvz[t * 12288 + c];
                        let y = w0 * h0 + w1 * h1 + w2 * h2 + w3 * xc;
                        conv_out[t * 8192 + c] = y / (1.0 + (-y).exp());
                        h0 = h1;
                        h1 = h2;
                        h2 = xc;
                    }
                }
                let mut s_state = vec![0.0f32; 32 * 128 * 128];
                let mut gated = vec![0.0f32; b * 4096];
                let q_scale = 1.0f32 / 128.0f32.sqrt();
                for t in 0..b {
                    let mut q_l2 = vec![0.0f32; 16 * 128];
                    let mut k_l2 = vec![0.0f32; 16 * 128];
                    for kh in 0..16 {
                        let qs = &conv_out[t * 8192 + kh * 128..t * 8192 + (kh + 1) * 128];
                        let qn: f32 = qs.iter().map(|&v| v * v).sum::<f32>() + 1e-6;
                        let qi = 1.0 / qn.sqrt();
                        for d in 0..128 {
                            q_l2[kh * 128 + d] = qs[d] * qi;
                        }
                        let ks =
                            &conv_out[t * 8192 + 2048 + kh * 128..t * 8192 + 2048 + (kh + 1) * 128];
                        let kn: f32 = ks.iter().map(|&v| v * v).sum::<f32>() + 1e-6;
                        let ki = 1.0 / kn.sqrt();
                        for d in 0..128 {
                            k_l2[kh * 128 + d] = ks[d] * ki;
                        }
                    }
                    for vh in 0..32 {
                        let kh = vh & 15;
                        let raw_b = ba[t * 64 + vh];
                        let raw_a = ba[t * 64 + 32 + vh] + dt_b[vh];
                        let sp = if raw_a > 20.0 {
                            raw_a
                        } else if raw_a < -20.0 {
                            raw_a.exp()
                        } else {
                            (1.0 + raw_a.exp()).ln()
                        };
                        let bet = 1.0 / (1.0 + (-raw_b).exp());
                        let dec = (sp * sa[vh]).exp();
                        let mut raw_h = [0.0f32; 128];
                        for j in 0..128 {
                            let s_row =
                                &mut s_state[(vh * 128 + j) * 128..(vh * 128 + j + 1) * 128];
                            let mut dot_sk = 0.0f32;
                            for d in 0..128 {
                                s_row[d] *= dec;
                                dot_sk += s_row[d] * k_l2[kh * 128 + d];
                            }
                            let vj = conv_out[t * 8192 + 4096 + vh * 128 + j];
                            let delta = (vj - dot_sk) * bet;
                            let mut out_j = 0.0f32;
                            for d in 0..128 {
                                s_row[d] += delta * k_l2[kh * 128 + d];
                                out_j += s_row[d] * q_l2[kh * 128 + d];
                            }
                            raw_h[j] = out_j * q_scale;
                        }
                        let ss: f32 = raw_h.iter().map(|&v| v * v).sum::<f32>() / 128.0 + 1e-6;
                        let inv_r = 1.0 / ss.sqrt();
                        for j in 0..128 {
                            let zv = qkvz[t * 12288 + 8192 + vh * 128 + j];
                            let silu_z = zv / (1.0 + (-zv).exp());
                            gated[t * 4096 + vh * 128 + j] = raw_h[j] * inv_r * sn[j] * silu_z;
                        }
                    }
                }
                cpu_matvec_quant(&stage, ssm_out, &gated, 4096, h, b)
            }
            LayerSubRefs::GatedGqa {
                attn_q,
                attn_k,
                attn_v,
                attn_q_norm,
                attn_k_norm,
                attn_output,
            } => {
                let n_q = spec.n_q_heads;
                let n_kv = spec.n_kv_heads;
                let hd = spec.head_dim;
                let q_raw = cpu_matvec_quant(&stage, attn_q, &xn, h, n_q * 2 * hd, b);
                let k_raw = cpu_matvec_quant(&stage, attn_k, &xn, h, n_kv * hd, b);
                let v_all = cpu_matvec_quant(&stage, attn_v, &xn, h, n_kv * hd, b);
                let qw = stage.f32_slice_at(attn_q_norm.offset as usize, hd).to_vec();
                let kw = stage.f32_slice_at(attn_k_norm.offset as usize, hd).to_vec();

                let mut q_all = vec![0.0f32; b * n_q * hd];
                let mut g_all = vec![0.0f32; b * n_q * hd];
                let mut k_all = vec![0.0f32; b * n_kv * hd];
                let half_r = spec.rope_dims / 2;
                let apply_rope = |vec: &mut [f32], pos: usize| {
                    for i in 0..half_r {
                        let freq = spec
                            .rope_theta
                            .powf(-2.0 * (i as f32) / (spec.rope_dims as f32));
                        let ang = (pos as f32) * freq;
                        let (s, c) = ang.sin_cos();
                        let x0 = vec[i];
                        let x1 = vec[i + half_r];
                        vec[i] = x0 * c - x1 * s;
                        vec[i + half_r] = x0 * s + x1 * c;
                    }
                };
                for t in 0..b {
                    for qh in 0..n_q {
                        let src = &q_raw[(t * n_q + qh) * 2 * hd..(t * n_q + qh + 1) * 2 * hd];
                        let q_sl = &mut q_all[(t * n_q + qh) * hd..(t * n_q + qh + 1) * hd];
                        let g_sl = &mut g_all[(t * n_q + qh) * hd..(t * n_q + qh + 1) * hd];
                        let ss: f32 = src[..hd].iter().map(|&v| v * v).sum::<f32>() / (hd as f32)
                            + spec.rms_norm_eps;
                        let inv = 1.0 / ss.sqrt();
                        for d in 0..hd {
                            q_sl[d] = src[d] * inv * qw[d];
                            g_sl[d] = src[hd + d];
                        }
                        apply_rope(q_sl, t);
                    }
                    for kvh in 0..n_kv {
                        let src = &k_raw[(t * n_kv + kvh) * hd..(t * n_kv + kvh + 1) * hd];
                        let k_sl = &mut k_all[(t * n_kv + kvh) * hd..(t * n_kv + kvh + 1) * hd];
                        let ss: f32 = src.iter().map(|&v| v * v).sum::<f32>() / (hd as f32)
                            + spec.rms_norm_eps;
                        let inv = 1.0 / ss.sqrt();
                        for d in 0..hd {
                            k_sl[d] = src[d] * inv * kw[d];
                        }
                        apply_rope(k_sl, t);
                    }
                }
                let mut attn_out = vec![0.0f32; b * n_q * hd];
                let scale = 1.0f32 / (hd as f32).sqrt();
                let ratio = n_q / n_kv;
                for t in 0..b {
                    for qh in 0..n_q {
                        let kvh = qh / ratio;
                        let qv = &q_all[(t * n_q + qh) * hd..(t * n_q + qh + 1) * hd];
                        let gv = &g_all[(t * n_q + qh) * hd..(t * n_q + qh + 1) * hd];
                        let mut scores = vec![0.0f32; t + 1];
                        let mut mx = f32::NEG_INFINITY;
                        for s in 0..=t {
                            let kv = &k_all[(s * n_kv + kvh) * hd..(s * n_kv + kvh + 1) * hd];
                            let sc = dot_f32_neon(qv, kv) * scale;
                            scores[s] = sc;
                            mx = mx.max(sc);
                        }
                        let mut denom = 0.0f32;
                        for sc in &mut scores {
                            *sc = (*sc - mx).exp();
                            denom += *sc;
                        }
                        let dst = &mut attn_out[(t * n_q + qh) * hd..(t * n_q + qh + 1) * hd];
                        for s in 0..=t {
                            let w = scores[s] / denom.max(1e-20);
                            let vv = &v_all[(s * n_kv + kvh) * hd..(s * n_kv + kvh + 1) * hd];
                            for d in 0..hd {
                                dst[d] += w * vv[d];
                            }
                        }
                        for d in 0..hd {
                            dst[d] *= 1.0 / (1.0 + (-gv[d]).exp());
                        }
                    }
                }
                cpu_matvec_quant(&stage, attn_output, &attn_out, n_q * hd, h, b)
            }
        };

        for i in 0..(b * h) {
            x[i] += sub_out[i];
        }
        let w_pn = stage
            .f32_slice_at(refs.post_attn_norm.offset as usize, h)
            .to_vec();
        let xn2 = cpu_rmsnorm(&x, &w_pn, h, b, spec.rms_norm_eps);
        let mut fg = cpu_matvec_quant(&stage, refs.ffn_gate, &xn2, h, inter, b);
        let fu = cpu_matvec_quant(&stage, refs.ffn_up, &xn2, h, inter, b);
        for i in 0..(b * inter) {
            fg[i] = (fg[i] / (1.0 + (-fg[i]).exp())) * fu[i];
        }
        let fdown = cpu_matvec_quant(&stage, refs.ffn_down, &fg, inter, h, b);
        for i in 0..(b * h) {
            x[i] += fdown[i];
        }
    }

    let last = &x[(b - 1) * h..b * h];
    let ss: f64 = last.iter().map(|&v| (v as f64) * (v as f64)).sum();
    let inv = (1.0 / (ss / (h as f64) + spec.rms_norm_eps as f64).sqrt()) as f32;
    let out_w = source.output_norm_weights();
    Ok((0..h).map(|d| last[d] * inv * out_w[d]).collect())
}
