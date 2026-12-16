#![allow(dead_code)]

use core::ffi::c_void;
use std::fs::File;
use std::io;
use std::os::unix::io::AsRawFd;
use std::path::Path;

const PROT_READ: i32 = 1;
const MAP_PRIVATE: i32 = 2;
const MADV_WILLNEED: i32 = 3;

extern "C" {
    fn mmap(
        addr: *mut c_void,
        len: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> i32;
    fn madvise(addr: *mut c_void, len: usize, advice: i32) -> i32;
}

use crate::gguf::{GgmlType, GgufFile};
use crate::metal_backend::{
    DFlash2Conv2TapParams, DFlash2DraftQkParams, DFlash2ElemParams, DFlash2InjectKvParams,
    DFlash2RmsNormParams, DFlash2SwaGqaParams, DFlash2TopK16Params, HcStreamMeanParams,
    MetalContext, QGemmParams, SharedMetalArena,
};

pub const DFLASH2_DEFAULT_PATH: &str = "models/dflash-Qwen4-35B-A3B-Q4_K_M.gguf";
pub const DFLASH2_NUM_LAYERS: usize = 5;
pub const DFLASH2_TARGET_LAYERS: [usize; 5] = [20, 24, 28, 32, 36];
pub const DFLASH2_HIDDEN: usize = 2048;
pub const DFLASH2_FEAT_DIM: usize = DFLASH2_NUM_LAYERS * DFLASH2_HIDDEN; // 10240
pub const DFLASH2_FFN: usize = 6144;
pub const DFLASH2_Q_HEADS: usize = 16;
pub const DFLASH2_KV_HEADS: usize = 2;
pub const DFLASH2_HEAD_DIM: usize = 128;
pub const DFLASH2_CONV_PROJ: usize = 512; // 2 sides * 2 taps * 128 groups
pub const DFLASH2_SWA_WINDOW: usize = 2048;
pub const DFLASH2_BLOCK_SIZE: usize = 8;
pub const DFLASH2_MASK_TOKEN_ID: u32 = 248077;
pub const DFLASH2_SELECTOR_RANK: usize = 256;
pub const DFLASH2_SELECTOR_TOP_K: usize = 16;
pub const DFLASH2_VOCAB_SIZE: usize = 248320;
pub const DFLASH2_INJECT_CHUNK: usize = 64;

#[derive(Clone, Copy, Debug)]
struct PackedTensor {
    offset: u64,
    ggml_type: GgmlType,
    nbytes: usize,
}

#[derive(Clone, Copy, Debug)]
struct DFlash2LayerWeights {
    attn_norm: PackedTensor,
    attn_conv_base: PackedTensor,
    attn_conv_proj: PackedTensor,
    attn_q: PackedTensor,
    attn_k: PackedTensor,
    attn_v: PackedTensor,
    attn_q_norm: PackedTensor,
    attn_k_norm: PackedTensor,
    attn_output: PackedTensor,
    ffn_norm: PackedTensor,
    ffn_conv_base: PackedTensor,
    ffn_conv_proj: PackedTensor,
    ffn_gate: PackedTensor,
    ffn_up: PackedTensor,
    ffn_down: PackedTensor,
}

#[derive(Clone, Copy, Debug)]
struct DFlash2ActLayout {
    feat_in: u32,       // [64, 10240] f32 (2.50 MiB)
    inp_g: u32,         // [64, 2048]  f32 (0.50 MiB) — also holds `inp_l` [8, 2048] during draft
    k_raw: u32,         // [64, 256]   f32 (64 KiB)
    v_raw: u32,         // [64, 256]   f32 (64 KiB)
    x_norm: u32,        // [8, 2048]   f32 (64 KiB)
    conv_dyn: u32,      // [8, 512]    f32 (16 KiB)
    x_conv: u32,        // [8, 2048]   f32 (64 KiB)
    q_buf: u32,         // [8, 2048]   f32 (64 KiB)
    attn_out: u32,      // [8, 2048]   f32 (64 KiB)
    proj_out: u32,      // [8, 2048]   f32 (64 KiB)
    ffn_gate: u32,      // [8, 6144]   f32 (192 KiB)
    ffn_up: u32,        // [8, 6144]   f32 (192 KiB)
    ffn_inter: u32,     // [8, 6144]   f32 (192 KiB)
    h_out: u32,         // [8, 2048]   f32 (64 KiB)
    selector_gate: u32, // [8, 256]    f32 (8 KiB)
    logits: u32,        // [7, 248320] f32 (6.63 MiB)
    topk_ids: u32,      // [7, 16]     u32 (448 B)
    topk_vals: u32,     // [7, 16]     f32 (448 B)
    total_bytes: usize,
}

impl DFlash2ActLayout {
    fn build() -> Self {
        let mut cur: usize = 0;
        let mut alloc = |bytes: usize| -> u32 {
            cur = (cur + 63) & !63;
            let off = cur as u32;
            cur += bytes;
            off
        };
        let feat_in = alloc(DFLASH2_INJECT_CHUNK * DFLASH2_FEAT_DIM * 4);
        let inp_g = alloc(DFLASH2_INJECT_CHUNK * DFLASH2_HIDDEN * 4);
        let k_raw = alloc(DFLASH2_INJECT_CHUNK * (DFLASH2_KV_HEADS * DFLASH2_HEAD_DIM) * 4);
        let v_raw = alloc(DFLASH2_INJECT_CHUNK * (DFLASH2_KV_HEADS * DFLASH2_HEAD_DIM) * 4);
        let x_norm = alloc(DFLASH2_BLOCK_SIZE * DFLASH2_HIDDEN * 4);
        let conv_dyn = alloc(DFLASH2_BLOCK_SIZE * DFLASH2_CONV_PROJ * 4);
        let x_conv = alloc(DFLASH2_BLOCK_SIZE * DFLASH2_HIDDEN * 4);
        let q_buf = alloc(DFLASH2_BLOCK_SIZE * (DFLASH2_Q_HEADS * DFLASH2_HEAD_DIM) * 4);
        let attn_out = alloc(DFLASH2_BLOCK_SIZE * (DFLASH2_Q_HEADS * DFLASH2_HEAD_DIM) * 4);
        let proj_out = alloc(DFLASH2_BLOCK_SIZE * DFLASH2_HIDDEN * 4);
        let ffn_gate = alloc(DFLASH2_BLOCK_SIZE * DFLASH2_FFN * 4);
        let ffn_up = alloc(DFLASH2_BLOCK_SIZE * DFLASH2_FFN * 4);
        let ffn_inter = alloc(DFLASH2_BLOCK_SIZE * DFLASH2_FFN * 4);
        let h_out = alloc(DFLASH2_BLOCK_SIZE * DFLASH2_HIDDEN * 4);
        let selector_gate = alloc(DFLASH2_BLOCK_SIZE * DFLASH2_SELECTOR_RANK * 4);
        let logits = alloc((DFLASH2_BLOCK_SIZE - 1) * DFLASH2_VOCAB_SIZE * 4);
        let topk_ids = alloc((DFLASH2_BLOCK_SIZE - 1) * DFLASH2_SELECTOR_TOP_K * 4);
        let topk_vals = alloc((DFLASH2_BLOCK_SIZE - 1) * DFLASH2_SELECTOR_TOP_K * 4);
        Self {
            feat_in,
            inp_g,
            k_raw,
            v_raw,
            x_norm,
            conv_dyn,
            x_conv,
            q_buf,
            attn_out,
            proj_out,
            ffn_gate,
            ffn_up,
            ffn_inter,
            h_out,
            selector_gate,
            logits,
            topk_ids,
            topk_vals,
            total_bytes: (cur + 63) & !63,
        }
    }
}

/// Read-only zero-copy `mmap` over `models/dflash-Qwen4-35B-A3B-Q4_K_M.gguf` so the two 34 MiB
/// Pairwise Path Selector codebooks (`selector_predecessor`, `selector_successor`) cost ~0 MiB of
/// active Metal GPU RAM and only touch ~17 KiB/draft in the CPU page cache!
struct ReadOnlyMmap {
    ptr: *const u8,
    len: usize,
}

unsafe impl Send for ReadOnlyMmap {}
unsafe impl Sync for ReadOnlyMmap {}

impl ReadOnlyMmap {
    fn open(file: &File) -> io::Result<Self> {
        let len = file.metadata()?.len() as usize;
        if len == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Empty DFlash2 GGUF file",
            ));
        }
        let ptr = unsafe {
            mmap(
                core::ptr::null_mut(),
                len,
                PROT_READ,
                MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr == usize::MAX as *mut c_void {
            return Err(io::Error::last_os_error());
        }
        Ok(Self {
            ptr: ptr as *const u8,
            len,
        })
    }

    #[inline]
    fn slice(&self, offset: usize, len: usize) -> &[u8] {
        debug_assert!(offset + len <= self.len);
        unsafe { core::slice::from_raw_parts(self.ptr.add(offset), len) }
    }

    fn advise_willneed(&self, offset: usize, len: usize) {
        if offset >= self.len || len == 0 {
            return;
        }
        let page = 16384usize;
        let aligned_off = offset & !(page - 1);
        let end = (offset + len).min(self.len);
        if end > aligned_off {
            unsafe {
                madvise(
                    self.ptr.add(aligned_off) as *mut c_void,
                    end - aligned_off,
                    MADV_WILLNEED,
                );
            }
        }
    }
}

impl Drop for ReadOnlyMmap {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            unsafe {
                munmap(self.ptr as *mut c_void, self.len);
            }
        }
    }
}

/// Full-Fidelity `DFlash2` (`Df2_Hf`) Metal GPU Block-8 Speculative Drafter.
///
/// Exact match to `Qwen/Qwen4-35B-A3B` DFlash2 architecture:
/// - Target features: `hc_stream_mean(res_hc)` at trunk layers `[20, 24, 28, 32, 36]` (`10240`-dim)
/// - Context fusion: `RMSNorm(fc * concat_10240, enc.output_norm)` -> FP16 SWA-2048 Ring KV Cache
/// - 5 Dense Causal SWA-2048 GQA (`16Q:2KV`, `head_dim=128`) layers with pre/post 2-tap
///   `GroupedDynamicCausalConv` (`kernel=2, group=16, n_groups=128`) & NeoX M-RoPE (`freq_base=1e7`)
/// - Pairwise Path Selector (`rank=256`, `top_k=16`) walking `[anchor_tok, MASK×7]` in `< 20 µs` on CPU
pub struct DFlash2MetalDrafter {
    weight_arena: SharedMetalArena,
    kv_ring_arena: SharedMetalArena, // 10.0 MiB exact: [2][5][2048][2][128] FP16
    act_arena: SharedMetalArena,     // ~11.2 MiB scratch for inject (<=64) & draft (<=8)
    act: DFlash2ActLayout,

    fc: PackedTensor,
    enc_output_norm: PackedTensor,
    output_norm: PackedTensor,
    selector_hidden: PackedTensor,
    layers: [DFlash2LayerWeights; DFLASH2_NUM_LAYERS],

    selector_mmap: ReadOnlyMmap,
    selector_prev_off: usize,
    selector_next_off: usize,
    selector_row_bytes: usize, // 144 B (Q4_K for rank=256)

    pub block_size: usize,
    pub mask_token_id: u32,
    pub causal: bool,
    pub ctx_len: usize,

    // Telemetry
    pub stat_draft_calls: usize,
    pub stat_inject_tokens: usize,
    pub prof_inject_ms: f64,
    pub prof_draft_gpu_ms: f64,
    pub prof_selector_ms: f64,
}

impl DFlash2MetalDrafter {
    pub fn load<P: AsRef<Path>>(path: P, metal: &MetalContext) -> io::Result<Self> {
        let gguf = GgufFile::open(&path)?;
        let file = File::open(&path)?;
        let selector_mmap = ReadOnlyMmap::open(&file)?;

        let mut names_to_pack: Vec<String> = Vec::with_capacity(80);
        names_to_pack.push("enc.output_norm.weight".to_string());
        names_to_pack.push("fc.weight".to_string());
        names_to_pack.push("output_norm.weight".to_string());
        names_to_pack.push("selector_hidden.weight".to_string());
        for il in 0..DFLASH2_NUM_LAYERS {
            for suffix in [
                "attn_norm.weight",
                "attn_conv_base",
                "attn_conv_proj.weight",
                "attn_q.weight",
                "attn_k.weight",
                "attn_v.weight",
                "attn_q_norm.weight",
                "attn_k_norm.weight",
                "attn_output.weight",
                "ffn_norm.weight",
                "ffn_conv_base",
                "ffn_conv_proj.weight",
                "ffn_gate.weight",
                "ffn_up.weight",
                "ffn_down.weight",
            ] {
                names_to_pack.push(format!("blk.{il}.{suffix}"));
            }
        }

        // Compute total 64-byte-aligned dense weight arena size.
        let mut total_w_bytes: usize = 0;
        let mut plan: Vec<(&str, u64, usize, GgmlType, u64)> =
            Vec::with_capacity(names_to_pack.len());
        for name in &names_to_pack {
            let info = gguf.tensors.get(name.as_str()).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("DFlash2 GGUF missing required tensor `{name}`"),
                )
            })?;
            total_w_bytes = (total_w_bytes + 63) & !63;
            let dst_off = total_w_bytes as u64;
            plan.push((
                name.as_str(),
                info.abs_offset,
                info.byte_len,
                info.ggml_type,
                dst_off,
            ));
            total_w_bytes += info.byte_len;
        }

        let mut weight_arena = SharedMetalArena::new_uninit(metal, total_w_bytes);
        let mut map = std::collections::HashMap::<String, PackedTensor>::with_capacity(plan.len());
        for (name, file_off, nbytes, ggml_type, dst_off) in plan {
            let src = selector_mmap.slice(file_off as usize, nbytes);
            unsafe {
                core::ptr::copy_nonoverlapping(
                    src.as_ptr(),
                    weight_arena.as_mut_ptr().add(dst_off as usize),
                    nbytes,
                );
            }
            map.insert(
                name.to_string(),
                PackedTensor {
                    offset: dst_off,
                    ggml_type,
                    nbytes,
                },
            );
        }

        let get_t = |name: &str| -> PackedTensor {
            *map.get(name)
                .unwrap_or_else(|| panic!("DFlash2 packed tensor missing: {name}"))
        };

        let layers: [DFlash2LayerWeights; DFLASH2_NUM_LAYERS] =
            std::array::from_fn(|il| DFlash2LayerWeights {
                attn_norm: get_t(&format!("blk.{il}.attn_norm.weight")),
                attn_conv_base: get_t(&format!("blk.{il}.attn_conv_base")),
                attn_conv_proj: get_t(&format!("blk.{il}.attn_conv_proj.weight")),
                attn_q: get_t(&format!("blk.{il}.attn_q.weight")),
                attn_k: get_t(&format!("blk.{il}.attn_k.weight")),
                attn_v: get_t(&format!("blk.{il}.attn_v.weight")),
                attn_q_norm: get_t(&format!("blk.{il}.attn_q_norm.weight")),
                attn_k_norm: get_t(&format!("blk.{il}.attn_k_norm.weight")),
                attn_output: get_t(&format!("blk.{il}.attn_output.weight")),
                ffn_norm: get_t(&format!("blk.{il}.ffn_norm.weight")),
                ffn_conv_base: get_t(&format!("blk.{il}.ffn_conv_base")),
                ffn_conv_proj: get_t(&format!("blk.{il}.ffn_conv_proj.weight")),
                ffn_gate: get_t(&format!("blk.{il}.ffn_gate.weight")),
                ffn_up: get_t(&format!("blk.{il}.ffn_up.weight")),
                ffn_down: get_t(&format!("blk.{il}.ffn_down.weight")),
            });

        let sel_prev = gguf
            .tensors
            .get("selector_predecessor.weight")
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "DFlash2 GGUF missing `selector_predecessor.weight`",
                )
            })?;
        let sel_next = gguf
            .tensors
            .get("selector_successor.weight")
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "DFlash2 GGUF missing `selector_successor.weight`",
                )
            })?;
        if sel_prev.ggml_type != GgmlType::Q4K || sel_next.ggml_type != GgmlType::Q4K {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "DFlash2 selector tables expected Q4_K, got {:?} / {:?}",
                    sel_prev.ggml_type, sel_next.ggml_type
                ),
            ));
        }

        // Asynchronously warm read-only page-cache pages for the two 34 MiB selector codebooks
        // (`0` SSD writes, `0` wired Metal RAM -> eliminates 1–15 ms cold-page-fault latency!)
        selector_mmap.advise_willneed(sel_prev.abs_offset as usize, sel_prev.byte_len);
        selector_mmap.advise_willneed(sel_next.abs_offset as usize, sel_next.byte_len);

        // Exact 10.0 MiB FP16 SWA-2048 Ring KV Cache: `[2 (K,V)][5 layers][2048 slots][2 KV heads][128 dim]`
        let kv_ring_bytes =
            2 * DFLASH2_NUM_LAYERS * DFLASH2_SWA_WINDOW * DFLASH2_KV_HEADS * DFLASH2_HEAD_DIM * 2;
        let kv_ring_arena = SharedMetalArena::new(metal, kv_ring_bytes);

        let act = DFlash2ActLayout::build();
        let act_arena = SharedMetalArena::new(metal, act.total_bytes);

        let fc = get_t("fc.weight");
        let selector_hidden = get_t("selector_hidden.weight");
        let mut dflash_types: Vec<u32> = Vec::with_capacity(8);
        let push_dt = |vec: &mut Vec<u32>, t: u32| {
            if !vec.contains(&t) {
                vec.push(t);
            }
        };
        push_dt(&mut dflash_types, fc.ggml_type as u32);
        push_dt(&mut dflash_types, selector_hidden.ggml_type as u32);
        for lw in &layers {
            push_dt(&mut dflash_types, lw.attn_conv_proj.ggml_type as u32);
            push_dt(&mut dflash_types, lw.attn_q.ggml_type as u32);
            push_dt(&mut dflash_types, lw.attn_k.ggml_type as u32);
            push_dt(&mut dflash_types, lw.attn_v.ggml_type as u32);
            push_dt(&mut dflash_types, lw.attn_output.ggml_type as u32);
            push_dt(&mut dflash_types, lw.ffn_conv_proj.ggml_type as u32);
            push_dt(&mut dflash_types, lw.ffn_gate.ggml_type as u32);
            push_dt(&mut dflash_types, lw.ffn_up.ggml_type as u32);
            push_dt(&mut dflash_types, lw.ffn_down.ggml_type as u32);
        }
        metal.prewarm_quant_specs(&dflash_types, &[], &[], false);

        Ok(Self {
            weight_arena,
            kv_ring_arena,
            act_arena,
            act,
            fc,
            enc_output_norm: get_t("enc.output_norm.weight"),
            output_norm: get_t("output_norm.weight"),
            selector_hidden,
            layers,
            selector_mmap,
            selector_prev_off: sel_prev.abs_offset as usize,
            selector_next_off: sel_next.abs_offset as usize,
            selector_row_bytes: GgmlType::Q4K.row_bytes(DFLASH2_SELECTOR_RANK), // 144 B
            block_size: DFLASH2_BLOCK_SIZE,
            mask_token_id: DFLASH2_MASK_TOKEN_ID,
            causal: true,
            ctx_len: 0,
            stat_draft_calls: 0,
            stat_inject_tokens: 0,
            prof_inject_ms: 0.0,
            prof_draft_gpu_ms: 0.0,
            prof_selector_ms: 0.0,
        })
    }

    #[inline]
    pub fn total_metal_bytes(&self) -> usize {
        self.weight_arena.len() + self.kv_ring_arena.len() + self.act_arena.len()
    }

    #[inline]
    pub fn reset_state(&mut self) {
        self.ctx_len = 0;
        self.stat_draft_calls = 0;
        self.stat_inject_tokens = 0;
        self.prof_inject_ms = 0.0;
        self.prof_draft_gpu_ms = 0.0;
        self.prof_selector_ms = 0.0;
    }

    #[inline]
    pub fn feat_in_arena(&self) -> &SharedMetalArena {
        &self.act_arena
    }

    #[inline]
    pub fn feat_in_byte_offset(&self) -> u32 {
        self.act.feat_in
    }

    /// Maps trunk layer index `il ∈ 0..40` to DFlash2 target feature slot `0..5` (for `[20, 24, 28, 32, 36]`).
    #[inline]
    pub fn target_feat_slot(trunk_layer_idx: usize) -> Option<u32> {
        match trunk_layer_idx {
            20 => Some(0),
            24 => Some(1),
            28 => Some(2),
            32 => Some(3),
            36 => Some(4),
            _ => None,
        }
    }

    /// Encodes `hc_stream_mean` extraction from `res_hc` directly into `self.act_arena.feat_in`
    /// (for Decode `n_batch <= 8` or B=64 Prefill `n_batch <= 64`).
    #[inline]
    pub fn encode_extract_into_self(
        &self,
        metal: &MetalContext,
        trunk_act_arena: &SharedMetalArena,
        res_hc_byte_offset: u32,
        src_tok_start: usize,
        n_tok_copy: usize,
        dst_tok_start: usize,
        trunk_layer_idx: usize,
    ) {
        if let Some(feat_idx) = Self::target_feat_slot(trunk_layer_idx) {
            if n_tok_copy == 0 {
                return;
            }
            debug_assert!(dst_tok_start + n_tok_copy <= DFLASH2_INJECT_CHUNK);
            metal.encode_hc_stream_mean(
                trunk_act_arena,
                &self.act_arena,
                &HcStreamMeanParams {
                    res_hc_byte_offset,
                    dst_byte_offset: self.act.feat_in,
                    src_tok_start: src_tok_start as u32,
                    n_tok_copy: n_tok_copy as u32,
                    dst_tok_start: dst_tok_start as u32,
                    feat_idx,
                    n_feat_layers: DFLASH2_NUM_LAYERS as u32,
                    pad0: 0,
                },
            );
        }
    }

    /// Encodes `hc_stream_mean` extraction into an external temporary Macro-Prefill feature buffer.
    #[inline]
    pub fn encode_extract_into_buf(
        metal: &MetalContext,
        trunk_act_arena: &SharedMetalArena,
        res_hc_byte_offset: u32,
        dst_arena: &SharedMetalArena,
        dst_byte_offset: u32,
        src_tok_start: usize,
        n_tok_copy: usize,
        dst_tok_start: usize,
        trunk_layer_idx: usize,
    ) {
        if let Some(feat_idx) = Self::target_feat_slot(trunk_layer_idx) {
            if n_tok_copy == 0 {
                return;
            }
            metal.encode_hc_stream_mean(
                trunk_act_arena,
                dst_arena,
                &HcStreamMeanParams {
                    res_hc_byte_offset,
                    dst_byte_offset,
                    src_tok_start: src_tok_start as u32,
                    n_tok_copy: n_tok_copy as u32,
                    dst_tok_start: dst_tok_start as u32,
                    feat_idx,
                    n_feat_layers: DFLASH2_NUM_LAYERS as u32,
                    pad0: 0,
                },
            );
        }
    }

    #[inline]
    fn encode_dflash_qgemm(
        &self,
        metal: &MetalContext,
        w: PackedTensor,
        x_off: u32,
        y_off: u32,
        n_in: usize,
        n_out: usize,
        n_batch: usize,
    ) {
        metal.encode_qgemm(
            &self.weight_arena,
            &self.act_arena,
            &QGemmParams {
                w_byte_offset: w.offset,
                x_byte_offset: x_off,
                y_byte_offset: y_off,
                ggml_type: w.ggml_type as u32,
                n_in: n_in as u32,
                n_out: n_out as u32,
                n_batch: n_batch as u32,
                accumulate: 0,
                alpha: 1.0,
                miss_info_byte_offset: 0,
                pad0: 0,
            },
        );
    }

    /// Encodes context KV injection directly from features already residing in `self.act_arena.feat_in[0..n_tok]`
    /// (caller must have `metal.begin_batch()` active, or call `inject_from_self_sync`).
    pub fn encode_inject_from_self(
        &mut self,
        metal: &MetalContext,
        start_pos: usize,
        n_tok: usize,
    ) {
        if n_tok == 0 {
            return;
        }
        debug_assert!(n_tok <= DFLASH2_INJECT_CHUNK);
        // 1) Fuse `[n_tok, 10240] -> [n_tok, 2048]` via `fc.weight` + `enc.output_norm`
        self.encode_dflash_qgemm(
            metal,
            self.fc,
            self.act.feat_in,
            self.act.inp_g,
            DFLASH2_FEAT_DIM,
            DFLASH2_HIDDEN,
            n_tok,
        );
        metal.encode_dflash2_rmsnorm(
            &self.weight_arena,
            &self.act_arena,
            &DFlash2RmsNormParams {
                w_byte_offset: self.enc_output_norm.offset,
                src_byte_offset: self.act.inp_g,
                dst_byte_offset: self.act.inp_g,
                dim: DFLASH2_HIDDEN as u32,
                n_batch: n_tok as u32,
            },
        );

        // 2) Project `K`, `V` for all 5 DFlash2 layers and store FP16 into SWA-2048 Ring KV Cache
        for il in 0..DFLASH2_NUM_LAYERS {
            let lw = self.layers[il];
            metal.begin_concurrent();
            self.encode_dflash_qgemm(
                metal,
                lw.attn_k,
                self.act.inp_g,
                self.act.k_raw,
                DFLASH2_HIDDEN,
                DFLASH2_KV_HEADS * DFLASH2_HEAD_DIM,
                n_tok,
            );
            self.encode_dflash_qgemm(
                metal,
                lw.attn_v,
                self.act.inp_g,
                self.act.v_raw,
                DFLASH2_HIDDEN,
                DFLASH2_KV_HEADS * DFLASH2_HEAD_DIM,
                n_tok,
            );
            metal.end_concurrent();
            metal.encode_dflash2_inject_kv(
                &self.weight_arena,
                &self.act_arena,
                &self.kv_ring_arena,
                &DFlash2InjectKvParams {
                    k_norm_byte_offset: lw.attn_k_norm.offset,
                    k_raw_byte_offset: self.act.k_raw,
                    v_raw_byte_offset: self.act.v_raw,
                    start_pos: start_pos as u32,
                    layer_idx: il as u32,
                    n_batch: n_tok as u32,
                    pad0: 0,
                },
            );
        }

        let end_pos = start_pos + n_tok;
        if end_pos > self.ctx_len {
            self.ctx_len = end_pos;
        }
        self.stat_inject_tokens += n_tok;
    }

    /// Injects features stored in an external slice/arena (`[n_total, 10240]` f32) in `<= 64`-token chunks,
    /// keeping only the most recent `DFLASH2_SWA_WINDOW` (2,048) positions.
    pub fn inject_from_external_arena_sync(
        &mut self,
        metal: &MetalContext,
        src_arena: &SharedMetalArena,
        src_byte_offset: usize,
        start_pos: usize,
        n_total: usize,
    ) {
        if n_total == 0 {
            return;
        }
        // Only last `DFLASH2_SWA_WINDOW` tokens can ever survive in the SWA-2048 ring!
        let skip = n_total.saturating_sub(DFLASH2_SWA_WINDOW);
        let row_bytes = DFLASH2_FEAT_DIM * 4;
        let mut off = skip;
        while off < n_total {
            let chunk = (n_total - off).min(DFLASH2_INJECT_CHUNK);
            unsafe {
                core::ptr::copy_nonoverlapping(
                    src_arena.as_ptr().add(src_byte_offset + off * row_bytes),
                    self.act_arena.as_mut_ptr().add(self.act.feat_in as usize),
                    chunk * row_bytes,
                );
            }
            metal.begin_batch();
            self.encode_inject_from_self(metal, start_pos + off, chunk);
            self.prof_inject_ms += metal.commit_and_wait();
            off += chunk;
        }
    }

    /// Synchronously injects the `n_tok` (`<= 64`) features already written into `self.act_arena.feat_in`.
    pub fn inject_from_self_sync(&mut self, metal: &MetalContext, start_pos: usize, n_tok: usize) {
        if n_tok == 0 {
            return;
        }
        metal.begin_batch();
        self.encode_inject_from_self(metal, start_pos, n_tok);
        self.prof_inject_ms += metal.commit_and_wait();
    }

    /// Launches a full DFlash2 Block-`block_size` (`2..=8`) forward pass + LM Head + Top-16 +
    /// `selector_hidden` ASYNCHRONOUSLY on Metal GPU (`metal.commit_async()`).
    ///
    /// While Metal GPU computes the 5 DFlash2 layers + LM Head, the caller can overlap
    /// CPU Path-Aware BG-NVMe Expert Preloading before calling `finish_draft_selector_walk()`!
    ///
    /// Note: if `pending_inject_n > 0`, ALSO fuses the injection of the `pending_inject_n`
    /// just-accepted tokens residing at `self.act_arena.feat_in[0..pending_inject_n]` into the
    /// EXACT SAME async GPU command buffer (`0` extra GPU roundtrips!).
    pub fn launch_draft_block_async(
        &mut self,
        metal: &MetalContext,
        core_arena: &SharedMetalArena,
        lm_head_offset: u64,
        lm_head_type: GgmlType,
        lm_head_vocab: usize,
        shortlist_ids_core_offset: u64,
        use_shortlist: bool,
        anchor_embd: &[f32; DFLASH2_HIDDEN],
        mask_embd: &[f32; DFLASH2_HIDDEN],
        pending_inject_start_pos: usize,
        pending_inject_n: usize,
        pos0: usize,
        block_size: usize,
    ) {
        let bsz = block_size.clamp(2, DFLASH2_BLOCK_SIZE);
        let n_draft = bsz - 1;

        // Wait: if `pending_inject_n > 0`, `encode_inject_from_self` uses `self.act.inp_g`!
        // So write `[anchor_embd, mask_embd × (bsz-1)]` into `self.act.h_out` first, OR write directly
        // into `self.act.inp_g` only when `pending_inject_n == 0`! Even cleaner: use `self.act.h_out`
        // as the initial `inp_l` ping-pong slot (NEVER touched by `encode_inject_from_self`!).
        unsafe {
            let dst = self.act_arena.as_mut_ptr().add(self.act.h_out as usize) as *mut f32;
            core::ptr::copy_nonoverlapping(anchor_embd.as_ptr(), dst, DFLASH2_HIDDEN);
            for t in 1..bsz {
                core::ptr::copy_nonoverlapping(
                    mask_embd.as_ptr(),
                    dst.add(t * DFLASH2_HIDDEN),
                    DFLASH2_HIDDEN,
                );
            }
        }

        metal.begin_batch();

        // Optional fused context KV injection of the just-accepted tokens in the same GPU command buffer!
        if pending_inject_n > 0 {
            self.encode_inject_from_self(metal, pending_inject_start_pos, pending_inject_n);
        }

        // `inp_l` starts in `self.act.h_out`; move/ping-pong via `self.act.inp_g` cleanly after layer 0.
        // Better: copy `h_out -> inp_g`? No, just track `cur_in = h_out` for layer 0, write residual into `inp_g`,
        // then subsequent layers read `inp_g` and write into `inp_g` (since `add_residual` reads `cur_in` & `proj_out`,
        // `cur_in` can alias `dst` element-wise!).
        let mut cur_in = self.act.h_out;
        let cur_work = self.act.inp_g;

        for il in 0..DFLASH2_NUM_LAYERS {
            let lw = self.layers[il];

            // 1) Attn RMSNorm
            metal.encode_dflash2_rmsnorm(
                &self.weight_arena,
                &self.act_arena,
                &DFlash2RmsNormParams {
                    w_byte_offset: lw.attn_norm.offset,
                    src_byte_offset: cur_in,
                    dst_byte_offset: self.act.x_norm,
                    dim: DFLASH2_HIDDEN as u32,
                    n_batch: bsz as u32,
                },
            );

            // 2) Pre-Attn GroupedDynamicCausalConv (`side = 0`)
            self.encode_dflash_qgemm(
                metal,
                lw.attn_conv_proj,
                self.act.x_norm,
                self.act.conv_dyn,
                DFLASH2_HIDDEN,
                DFLASH2_CONV_PROJ,
                bsz,
            );
            metal.encode_dflash2_conv_2tap(
                &self.weight_arena,
                &self.act_arena,
                &DFlash2Conv2TapParams {
                    base_byte_offset: lw.attn_conv_base.offset,
                    src_byte_offset: self.act.x_norm,
                    dyn_byte_offset: self.act.conv_dyn,
                    dst_byte_offset: self.act.x_conv,
                    side: 0,
                    n_batch: bsz as u32,
                    pad0: 0,
                },
            );

            // 3) Q, K, V projections concurrently
            metal.begin_concurrent();
            self.encode_dflash_qgemm(
                metal,
                lw.attn_q,
                self.act.x_conv,
                self.act.q_buf,
                DFLASH2_HIDDEN,
                DFLASH2_Q_HEADS * DFLASH2_HEAD_DIM,
                bsz,
            );
            self.encode_dflash_qgemm(
                metal,
                lw.attn_k,
                self.act.x_conv,
                self.act.k_raw,
                DFLASH2_HIDDEN,
                DFLASH2_KV_HEADS * DFLASH2_HEAD_DIM,
                bsz,
            );
            self.encode_dflash_qgemm(
                metal,
                lw.attn_v,
                self.act.x_conv,
                self.act.v_raw,
                DFLASH2_HIDDEN,
                DFLASH2_KV_HEADS * DFLASH2_HEAD_DIM,
                bsz,
            );
            metal.end_concurrent();

            // 4) Q/K per-head RMSNorm + NeoX RoPE (`pos0 .. pos0+bsz-1`)
            metal.encode_dflash2_draft_qk(
                &self.weight_arena,
                &self.act_arena,
                &DFlash2DraftQkParams {
                    q_norm_byte_offset: lw.attn_q_norm.offset,
                    k_norm_byte_offset: lw.attn_k_norm.offset,
                    q_byte_offset: self.act.q_buf,
                    k_byte_offset: self.act.k_raw,
                    start_pos: pos0 as u32,
                    n_batch: bsz as u32,
                },
            );

            // 5) Causal SWA-2048 GQA (`16Q:2KV`, `head_dim=128`) over FP16 Ring KV + Draft Block K/V
            metal.encode_dflash2_swa_gqa(
                &self.act_arena,
                &self.kv_ring_arena,
                &DFlash2SwaGqaParams {
                    q_byte_offset: self.act.q_buf,
                    k_blk_byte_offset: self.act.k_raw,
                    v_blk_byte_offset: self.act.v_raw,
                    out_byte_offset: self.act.attn_out,
                    pos0: pos0 as u32,
                    ctx_len: self.ctx_len as u32,
                    layer_idx: il as u32,
                    n_batch: bsz as u32,
                    causal: u32::from(self.causal),
                    pad0: 0,
                },
            );

            // 6) Output projection + Post-Attn GroupedDynamicCausalConv (`side = 1`) + Residual
            self.encode_dflash_qgemm(
                metal,
                lw.attn_output,
                self.act.attn_out,
                self.act.proj_out,
                DFLASH2_HIDDEN,
                DFLASH2_HIDDEN,
                bsz,
            );
            metal.encode_dflash2_conv_2tap(
                &self.weight_arena,
                &self.act_arena,
                &DFlash2Conv2TapParams {
                    base_byte_offset: lw.attn_conv_base.offset,
                    src_byte_offset: self.act.proj_out,
                    dyn_byte_offset: self.act.conv_dyn,
                    dst_byte_offset: self.act.x_conv,
                    side: 1,
                    n_batch: bsz as u32,
                    pad0: 0,
                },
            );
            metal.encode_dflash2_add_residual(
                &self.act_arena,
                &DFlash2ElemParams {
                    a_byte_offset: cur_in,
                    b_byte_offset: self.act.x_conv,
                    dst_byte_offset: cur_work,
                    stride_floats: DFLASH2_HIDDEN as u32,
                    n_batch: bsz as u32,
                    pad0: 0,
                },
            );
            cur_in = cur_work;

            // 7) FFN RMSNorm + Pre-FFN GroupedDynamicCausalConv (`side = 0`)
            metal.encode_dflash2_rmsnorm(
                &self.weight_arena,
                &self.act_arena,
                &DFlash2RmsNormParams {
                    w_byte_offset: lw.ffn_norm.offset,
                    src_byte_offset: cur_in,
                    dst_byte_offset: self.act.x_norm,
                    dim: DFLASH2_HIDDEN as u32,
                    n_batch: bsz as u32,
                },
            );
            self.encode_dflash_qgemm(
                metal,
                lw.ffn_conv_proj,
                self.act.x_norm,
                self.act.conv_dyn,
                DFLASH2_HIDDEN,
                DFLASH2_CONV_PROJ,
                bsz,
            );
            metal.encode_dflash2_conv_2tap(
                &self.weight_arena,
                &self.act_arena,
                &DFlash2Conv2TapParams {
                    base_byte_offset: lw.ffn_conv_base.offset,
                    src_byte_offset: self.act.x_norm,
                    dyn_byte_offset: self.act.conv_dyn,
                    dst_byte_offset: self.act.x_conv,
                    side: 0,
                    n_batch: bsz as u32,
                    pad0: 0,
                },
            );

            // 8) SwiGLU FFN (`gate`, `up` concurrent -> `silu_mul` -> `down`)
            metal.begin_concurrent();
            self.encode_dflash_qgemm(
                metal,
                lw.ffn_gate,
                self.act.x_conv,
                self.act.ffn_gate,
                DFLASH2_HIDDEN,
                DFLASH2_FFN,
                bsz,
            );
            self.encode_dflash_qgemm(
                metal,
                lw.ffn_up,
                self.act.x_conv,
                self.act.ffn_up,
                DFLASH2_HIDDEN,
                DFLASH2_FFN,
                bsz,
            );
            metal.end_concurrent();
            metal.encode_dflash2_silu_mul(
                &self.act_arena,
                &DFlash2ElemParams {
                    a_byte_offset: self.act.ffn_gate,
                    b_byte_offset: self.act.ffn_up,
                    dst_byte_offset: self.act.ffn_inter,
                    stride_floats: DFLASH2_FFN as u32,
                    n_batch: bsz as u32,
                    pad0: 0,
                },
            );
            self.encode_dflash_qgemm(
                metal,
                lw.ffn_down,
                self.act.ffn_inter,
                self.act.proj_out,
                DFLASH2_FFN,
                DFLASH2_HIDDEN,
                bsz,
            );

            // 9) Post-FFN GroupedDynamicCausalConv (`side = 1`) + Residual
            metal.encode_dflash2_conv_2tap(
                &self.weight_arena,
                &self.act_arena,
                &DFlash2Conv2TapParams {
                    base_byte_offset: lw.ffn_conv_base.offset,
                    src_byte_offset: self.act.proj_out,
                    dyn_byte_offset: self.act.conv_dyn,
                    dst_byte_offset: self.act.x_conv,
                    side: 1,
                    n_batch: bsz as u32,
                    pad0: 0,
                },
            );
            metal.encode_dflash2_add_residual(
                &self.act_arena,
                &DFlash2ElemParams {
                    a_byte_offset: cur_in,
                    b_byte_offset: self.act.x_conv,
                    dst_byte_offset: cur_in,
                    stride_floats: DFLASH2_HIDDEN as u32,
                    n_batch: bsz as u32,
                    pad0: 0,
                },
            );
        }

        // 10) Final `output_norm` on positions `1..bsz` (skip position 0 = anchor!)
        let mask_in_off = cur_in + (DFLASH2_HIDDEN * 4) as u32;
        metal.encode_dflash2_rmsnorm(
            &self.weight_arena,
            &self.act_arena,
            &DFlash2RmsNormParams {
                w_byte_offset: self.output_norm.offset,
                src_byte_offset: mask_in_off,
                dst_byte_offset: self.act.h_out,
                dim: DFLASH2_HIDDEN as u32,
                n_batch: n_draft as u32,
            },
        );

        // 11) Run `selector_hidden` (`[n_draft, 256]`) AND shared target `lm_head` (`[n_draft, V]`) concurrently!
        metal.begin_concurrent();
        self.encode_dflash_qgemm(
            metal,
            self.selector_hidden,
            self.act.h_out,
            self.act.selector_gate,
            DFLASH2_HIDDEN,
            DFLASH2_SELECTOR_RANK,
            n_draft,
        );
        metal.encode_qgemm(
            core_arena,
            &self.act_arena,
            &QGemmParams {
                w_byte_offset: lm_head_offset,
                x_byte_offset: self.act.h_out,
                y_byte_offset: self.act.logits,
                ggml_type: lm_head_type as u32,
                n_in: DFLASH2_HIDDEN as u32,
                n_out: lm_head_vocab as u32,
                n_batch: n_draft as u32,
                accumulate: 0,
                alpha: 1.0,
                miss_info_byte_offset: 0,
                pad0: 0,
            },
        );
        metal.end_concurrent();

        // 12) Exact 1-Pass GPU Top-16 per draft position (`0..n_draft`)
        metal.encode_dflash2_topk16(
            core_arena,
            &self.act_arena,
            &DFlash2TopK16Params {
                shortlist_ids_core_offset,
                logits_byte_offset: self.act.logits,
                out_ids_byte_offset: self.act.topk_ids,
                out_vals_byte_offset: self.act.topk_vals,
                n_vocab: lm_head_vocab as u32,
                n_rows: n_draft as u32,
                use_shortlist: u32::from(use_shortlist),
            },
        );

        metal.submit_async();
        self.stat_draft_calls += 1;
    }

    /// Waits for the async DFlash2 GPU command buffer, then runs the `< 20 µs` exact Pairwise Path
    /// Selector walk over Top-16 candidates on CPU using zero-copy `mmap` Q4_K codebooks!
    pub fn finish_draft_selector_walk(
        &mut self,
        metal: &MetalContext,
        anchor_tok: u32,
        block_size: usize,
        p_min: f32,
    ) -> (Vec<u32>, f64) {
        let gpu_ms = metal.wait_inflight();
        self.prof_draft_gpu_ms += gpu_ms;

        let t0 = std::time::Instant::now();
        let n_draft = block_size.clamp(2, DFLASH2_BLOCK_SIZE) - 1;
        let top_k = DFLASH2_SELECTOR_TOP_K;
        let rank = DFLASH2_SELECTOR_RANK;

        let topk_ids = unsafe {
            core::slice::from_raw_parts(
                self.act_arena.as_ptr().add(self.act.topk_ids as usize) as *const u32,
                n_draft * top_k,
            )
        };
        let topk_vals = unsafe {
            core::slice::from_raw_parts(
                self.act_arena.as_ptr().add(self.act.topk_vals as usize) as *const f32,
                n_draft * top_k,
            )
        };
        let gates = unsafe {
            core::slice::from_raw_parts(
                self.act_arena.as_ptr().add(self.act.selector_gate as usize) as *const f32,
                n_draft * rank,
            )
        };

        let mut draft = Vec::with_capacity(n_draft);
        let mut prev_tok = anchor_tok;
        let mut pred_vec = [0.0f32; DFLASH2_SELECTOR_RANK];
        let mut cond_vec = [0.0f32; DFLASH2_SELECTOR_RANK];
        let mut scores = [0.0f32; DFLASH2_SELECTOR_TOP_K];

        for i in 0..n_draft {
            let cands = &topk_ids[i * top_k..(i + 1) * top_k];
            let unaries = &topk_vals[i * top_k..(i + 1) * top_k];

            let prev_id = (prev_tok as usize).min(DFLASH2_VOCAB_SIZE - 1);
            let prev_row = self.selector_mmap.slice(
                self.selector_prev_off + prev_id * self.selector_row_bytes,
                self.selector_row_bytes,
            );
            dequant_q4k_256(prev_row, &mut pred_vec);

            let gate_row = &gates[i * rank..(i + 1) * rank];
            for j in 0..rank {
                cond_vec[j] = pred_vec[j] * gate_row[j];
            }

            let mut best_k = 0usize;
            let mut best_score = f32::NEG_INFINITY;
            for k in 0..top_k {
                let cid = (cands[k] as usize).min(DFLASH2_VOCAB_SIZE - 1);
                let succ_row = self.selector_mmap.slice(
                    self.selector_next_off + cid * self.selector_row_bytes,
                    self.selector_row_bytes,
                );
                let pair_dot = dot_q4k_256_f32(succ_row, &cond_vec);
                let s = unaries[k] + pair_dot;
                scores[k] = s;
                if s > best_score {
                    best_score = s;
                    best_k = k;
                }
            }

            if p_min > 0.0 {
                let mut sum_exp = 0.0f32;
                for &s in &scores {
                    sum_exp += (s - best_score).exp();
                }
                if 1.0 / sum_exp < p_min {
                    break;
                }
            }

            let chosen = cands[best_k];
            draft.push(chosen);
            prev_tok = chosen;
        }

        let sel_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.prof_selector_ms += sel_ms;
        (draft, gpu_ms)
    }
}

#[inline(always)]
fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;
    let out_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127u32 - 14u32;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(out_bits)
}

#[inline(always)]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Bit-exact single-block GGML `Q4_K` (`144 B`) dequantizer into `[f32; 256]`.
#[inline]
pub fn dequant_q4k_256(block: &[u8], out: &mut [f32; 256]) {
    debug_assert_eq!(block.len(), 144);
    let d = f16_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let dmin = f16_bits_to_f32(u16::from_le_bytes([block[2], block[3]]));
    let sc_bytes = &block[4..16];
    let qs = &block[16..144];
    for chunk in 0..4 {
        let (sc0, m0) = get_scale_min_k4(chunk * 2, sc_bytes);
        let (sc1, m1) = get_scale_min_k4(chunk * 2 + 1, sc_bytes);
        let d0 = d * (sc0 as f32);
        let min0 = dmin * (m0 as f32);
        let d1 = d * (sc1 as f32);
        let min1 = dmin * (m1 as f32);
        let q = &qs[chunk * 32..chunk * 32 + 32];
        let base = chunk * 64;
        for l in 0..32 {
            let b = q[l];
            out[base + l] = d0 * ((b & 0x0F) as f32) - min0;
            out[base + 32 + l] = d1 * ((b >> 4) as f32) - min1;
        }
    }
}

/// Fused bit-exact single-block GGML `Q4_K` (`144 B`) dot product against `[f32; 256]` (zero scratch!).
#[inline]
pub fn dot_q4k_256_f32(block: &[u8], x: &[f32; 256]) -> f32 {
    debug_assert_eq!(block.len(), 144);
    let d = f16_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let dmin = f16_bits_to_f32(u16::from_le_bytes([block[2], block[3]]));
    let sc_bytes = &block[4..16];
    let qs = &block[16..144];
    let mut total = 0.0f32;
    for chunk in 0..4 {
        let (sc0, m0) = get_scale_min_k4(chunk * 2, sc_bytes);
        let (sc1, m1) = get_scale_min_k4(chunk * 2 + 1, sc_bytes);
        let d0 = d * (sc0 as f32);
        let min0 = dmin * (m0 as f32);
        let d1 = d * (sc1 as f32);
        let min1 = dmin * (m1 as f32);
        let q = &qs[chunk * 32..chunk * 32 + 32];
        let base = chunk * 64;
        let mut s0 = 0.0f32;
        let mut xsum0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut xsum1 = 0.0f32;
        for l in 0..32 {
            let b = q[l];
            let xl0 = x[base + l];
            let xl1 = x[base + 32 + l];
            s0 += ((b & 0x0F) as f32) * xl0;
            xsum0 += xl0;
            s1 += ((b >> 4) as f32) * xl1;
            xsum1 += xl1;
        }
        total += (d0 * s0 - min0 * xsum0) + (d1 * s1 - min1 * xsum1);
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dflash2_metal_kernels_cpu_parity() {
        let metal = MetalContext::init();

        // 1) Test `qwen4_hc_stream_mean`
        let mut src_arena = SharedMetalArena::new(&metal, 128 * 1024);
        let dst_arena = SharedMetalArena::new(&metal, 128 * 1024);
        let n_batch = 3usize;
        unsafe {
            let p = src_arena.as_mut_ptr() as *mut f32;
            for tok in 0..n_batch {
                for s in 0..4 {
                    for d in 0..DFLASH2_HIDDEN {
                        *p.add((tok * 4 + s) * DFLASH2_HIDDEN + d) =
                            (tok as f32) * 0.5 + (s as f32) * 1.25 + (d as f32) * 0.001;
                    }
                }
            }
        }
        metal.begin_batch();
        metal.encode_hc_stream_mean(
            &src_arena,
            &dst_arena,
            &HcStreamMeanParams {
                res_hc_byte_offset: 0,
                dst_byte_offset: 0,
                src_tok_start: 1,
                n_tok_copy: 2,
                dst_tok_start: 0,
                feat_idx: 2,
                n_feat_layers: 5,
                pad0: 0,
            },
        );
        metal.commit_and_wait();
        unsafe {
            let out = dst_arena.as_ptr() as *const f32;
            for ti in 0..2 {
                let tok = 1 + ti;
                for d in 0..DFLASH2_HIDDEN {
                    let expected = (tok as f32) * 0.5 + 1.875 + (d as f32) * 0.001;
                    let got = *out.add((ti * 5 + 2) * DFLASH2_HIDDEN + d);
                    assert!(
                        (got - expected).abs() < 1e-5,
                        "hc_stream_mean mismatch at ti={ti} d={d}: got={got} expected={expected}"
                    );
                }
            }
        }

        // 2) Test `qwen4_dflash2_conv_2tap` exact parity against CPU reference
        let mut w_arena = SharedMetalArena::new(&metal, 64 * 1024);
        let mut a_arena = SharedMetalArena::new(&metal, 256 * 1024);
        let bsz = 4usize;
        let src_off = 0u32;
        let dyn_off = (bsz * 2048 * 4) as u32;
        let dst_off = dyn_off + (bsz * 512 * 4) as u32;
        unsafe {
            let base = w_arena.as_mut_ptr() as *mut f32;
            for i in 0..(2 * 2 * 2048) {
                *base.add(i) = ((i as f32 * 0.013).sin()) * 0.5 + 0.25;
            }
            let src = a_arena.as_mut_ptr().add(src_off as usize) as *mut f32;
            for i in 0..(bsz * 2048) {
                *src.add(i) = ((i as f32 * 0.037).cos()) * 1.1;
            }
            let dyn_p = a_arena.as_mut_ptr().add(dyn_off as usize) as *mut f32;
            for i in 0..(bsz * 512) {
                *dyn_p.add(i) = ((i as f32 * 0.071).sin()) * 0.3;
            }
        }
        for side in 0..2u32 {
            metal.begin_batch();
            metal.encode_dflash2_conv_2tap(
                &w_arena,
                &a_arena,
                &DFlash2Conv2TapParams {
                    base_byte_offset: 0,
                    src_byte_offset: src_off,
                    dyn_byte_offset: dyn_off,
                    dst_byte_offset: dst_off,
                    side,
                    n_batch: bsz as u32,
                    pad0: 0,
                },
            );
            metal.commit_and_wait();
            unsafe {
                let base = w_arena.as_ptr() as *const f32;
                let src = a_arena.as_ptr().add(src_off as usize) as *const f32;
                let dyn_p = a_arena.as_ptr().add(dyn_off as usize) as *const f32;
                let dst = a_arena.as_ptr().add(dst_off as usize) as *const f32;
                for t in 0..bsz {
                    for d in 0..2048 {
                        let g = d / 16;
                        let s = side as usize;
                        let w0 = *dyn_p.add(t * 512 + s * 256 + g) + *base.add(s * 4096 + d);
                        let mut exp = w0 * *src.add(t * 2048 + d);
                        if t > 0 {
                            let w1 = *dyn_p.add(t * 512 + s * 256 + 128 + g)
                                + *base.add(s * 4096 + 2048 + d);
                            exp += w1 * *src.add((t - 1) * 2048 + d);
                        }
                        let got = *dst.add(t * 2048 + d);
                        assert!(
                            (got - exp).abs() < 1e-5,
                            "conv_2tap mismatch side={side} t={t} d={d}: got={got} exp={exp}"
                        );
                    }
                }
            }
        }

        // 3) Test `qwen4_dflash2_topk16` exact Top-16 parity (including clustered maxima on same thread lane!)
        let core_dummy = SharedMetalArena::new(&metal, 64 * 1024);
        let n_vocab = 2048usize;
        let n_rows = 3usize;
        let logits_off = 0u32;
        let ids_off = (n_rows * n_vocab * 4) as u32;
        let vals_off = ids_off + (n_rows * 16 * 4) as u32;
        let mut expected_top16 = vec![Vec::<(u32, f32)>::new(); n_rows];
        unsafe {
            let lp = a_arena.as_mut_ptr() as *mut f32;
            for r in 0..n_rows {
                let mut row_pairs = Vec::with_capacity(n_vocab);
                for v in 0..n_vocab {
                    // Put all top-16 winners on `v % 64 == 7` (same GPU thread!) to stress-test exactness!
                    let val = if v % 64 == 7 && v / 64 < 16 {
                        100.0 + (v / 64) as f32 + (r as f32) * 0.1
                    } else {
                        ((v as f32 * 0.17 + r as f32).sin()) * 2.0
                    };
                    *lp.add(r * n_vocab + v) = val;
                    row_pairs.push((v as u32, val));
                }
                row_pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
                row_pairs.truncate(16);
                expected_top16[r] = row_pairs;
            }
        }
        metal.begin_batch();
        metal.encode_dflash2_topk16(
            &core_dummy,
            &a_arena,
            &DFlash2TopK16Params {
                shortlist_ids_core_offset: 0,
                logits_byte_offset: logits_off,
                out_ids_byte_offset: ids_off,
                out_vals_byte_offset: vals_off,
                n_vocab: n_vocab as u32,
                n_rows: n_rows as u32,
                use_shortlist: 0,
            },
        );
        metal.commit_and_wait();
        unsafe {
            let g_ids = a_arena.as_ptr().add(ids_off as usize) as *const u32;
            let g_vals = a_arena.as_ptr().add(vals_off as usize) as *const f32;
            for r in 0..n_rows {
                for k in 0..16 {
                    let (eid, eval) = expected_top16[r][k];
                    let gid = *g_ids.add(r * 16 + k);
                    let gval = *g_vals.add(r * 16 + k);
                    assert_eq!(gid, eid, "topk16 id mismatch row={r} k={k}");
                    assert!(
                        (gval - eval).abs() < 1e-5,
                        "topk16 val mismatch row={r} k={k}"
                    );
                }
            }
        }

        // 4) Smoke-test loading the real `models/dflash-Qwen4-35B-A3B-Q4_K_M.gguf` if present
        if Path::new(DFLASH2_DEFAULT_PATH).exists() {
            let d = DFlash2MetalDrafter::load(DFLASH2_DEFAULT_PATH, &metal)
                .expect("Failed to load real DFlash2 GGUF");
            assert_eq!(d.block_size, 8);
            assert_eq!(d.mask_token_id, 248077);
            assert!(d.total_metal_bytes() < 200 * 1024 * 1024);
            // Verify `dequant_q4k_256` matches `dot_q4k_256_f32` on real selector_predecessor row 42!
            let row42 = d.selector_mmap.slice(d.selector_prev_off + 42 * 144, 144);
            let mut w = [0.0f32; 256];
            let mut x = [0.0f32; 256];
            dequant_q4k_256(row42, &mut w);
            for i in 0..256 {
                x[i] = ((i as f32) * 0.11).cos();
            }
            let ref_dot: f32 = w.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
            let fast_dot = dot_q4k_256_f32(row42, &x);
            assert!(
                (ref_dot - fast_dot).abs() < 1e-4,
                "dot_q4k_256_f32 mismatch: ref={ref_dot} fast={fast_dot}"
            );

            // 4b) Verify Metal `encode_qgemm` on REAL `Q4_K` (`fc.weight` 10240->2048 & `blk.0.attn_k` 2048->256)
            //     across ALL dispatch paths: `n_batch = 1` (k4), `7` (k8), `8` (k8), `16` (simd8x8), `48` (steel32x64)!
            let mut qa = SharedMetalArena::new(&metal, 4 * 1024 * 1024);
            let x_off = 0u32;
            let y_off = (48 * 10240 * 4) as u32;
            let mut x_host = vec![0.0f32; 48 * 10240];
            for i in 0..x_host.len() {
                x_host[i] = ((i as f32 * 0.017).sin()) * 0.25;
            }
            unsafe {
                core::ptr::copy_nonoverlapping(
                    x_host.as_ptr(),
                    qa.as_mut_ptr() as *mut f32,
                    x_host.len(),
                );
            }
            for &nb in &[1usize, 4, 7, 8, 16, 48] {
                metal.begin_batch();
                metal.encode_qgemm(
                    &d.weight_arena,
                    &qa,
                    &QGemmParams {
                        w_byte_offset: d.fc.offset,
                        x_byte_offset: x_off,
                        y_byte_offset: y_off,
                        ggml_type: d.fc.ggml_type as u32,
                        n_in: 10240,
                        n_out: 2048,
                        n_batch: nb as u32,
                        accumulate: 0,
                        alpha: 1.0,
                        miss_info_byte_offset: 0,
                        pad0: 0,
                    },
                );
                metal.commit_and_wait();
                // Compare rows 0, 17, 2047 across tokens 0 and nb-1 against exact CPU `dequant_q4k_256`!
                let row_bytes = 40 * 144;
                for &r in &[0usize, 17, 2047] {
                    let w_row = unsafe {
                        core::slice::from_raw_parts(
                            d.weight_arena
                                .as_ptr()
                                .add(d.fc.offset as usize + r * row_bytes),
                            row_bytes,
                        )
                    };
                    let mut wf = vec![0.0f32; 10240];
                    for sb in 0..40 {
                        let mut tmp = [0.0f32; 256];
                        dequant_q4k_256(&w_row[sb * 144..(sb + 1) * 144], &mut tmp);
                        wf[sb * 256..(sb + 1) * 256].copy_from_slice(&tmp);
                    }
                    for &t in &[0usize, nb - 1] {
                        let expected: f32 = (0..10240).map(|k| wf[k] * x_host[t * 10240 + k]).sum();
                        let got = unsafe {
                            *(qa.as_ptr().add(y_off as usize) as *const f32).add(t * 2048 + r)
                        };
                        assert!(
                            (got - expected).abs() < 2e-2,
                            "Q4_K QGEMM mismatch nb={nb} t={t} r={r}: got={got} expected={expected}"
                        );
                    }
                }
            }
        }

        // 5) Test `qwen4_dflash2_inject_kv` + `qwen4_dflash2_draft_qk_norm_rope` + `qwen4_dflash2_swa_gqa`
        //    against exact CPU FP32 reference across context wrap-around (`start_pos = 2046`, 5 ctx + 4 draft)!
        let mut w2 = SharedMetalArena::new(&metal, 64 * 1024);
        let mut a2 = SharedMetalArena::new(&metal, 256 * 1024);
        let kv2 = SharedMetalArena::new(&metal, 10 * 1024 * 1024);
        let qn_off = 0u64;
        let kn_off = 512u64;
        let mut qn_cpu = [0.0f32; 128];
        let mut kn_cpu = [0.0f32; 128];
        for i in 0..128 {
            qn_cpu[i] = 0.8 + 0.3 * ((i as f32) * 0.13).sin();
            kn_cpu[i] = 0.9 + 0.25 * ((i as f32) * 0.19).cos();
        }
        unsafe {
            core::ptr::copy_nonoverlapping(qn_cpu.as_ptr(), w2.as_mut_ptr() as *mut f32, 128);
            core::ptr::copy_nonoverlapping(
                kn_cpu.as_ptr(),
                w2.as_mut_ptr().add(kn_off as usize) as *mut f32,
                128,
            );
        }

        let rms_rope = |x: &mut [f32; 128], w: &[f32; 128], pos: usize| {
            let ss: f32 = x.iter().map(|v| v * v).sum();
            let inv = 1.0f32 / (ss / 128.0f32 + 1e-6f32).sqrt();
            for i in 0..128 {
                x[i] = (x[i] * inv) * w[i];
            }
            for i in 0..64 {
                let freq = (10_000_000.0f64).powf(-2.0 * (i as f64) / 128.0) as f32;
                let ang = (pos as f32) * freq;
                let (s, c) = ang.sin_cos();
                let x0 = x[i];
                let x1 = x[i + 64];
                x[i] = x0 * c - x1 * s;
                x[i + 64] = x0 * s + x1 * c;
            }
        };

        let ctx_start = 2046usize;
        let n_ctx_inj = 5usize; // positions 2046, 2047, 2048, 2049, 2050 (tests ring wrap at 2048!)
        let pos0 = ctx_start + n_ctx_inj; // 2051
        let n_blk = 4usize;
        let layer_idx = 3usize;

        let mut ctx_k_cpu = vec![[[0.0f32; 128]; 2]; n_ctx_inj];
        let mut ctx_v_cpu = vec![[[0.0f32; 128]; 2]; n_ctx_inj];
        let k_inj_off = 0u32;
        let v_inj_off = (n_ctx_inj * 256 * 4) as u32;
        unsafe {
            let kp = a2.as_mut_ptr().add(k_inj_off as usize) as *mut f32;
            let vp = a2.as_mut_ptr().add(v_inj_off as usize) as *mut f32;
            for t in 0..n_ctx_inj {
                for h in 0..2 {
                    for d in 0..128 {
                        let kv = ((t * 17 + h * 7 + d) as f32 * 0.05).sin();
                        let vv = ((t * 11 + h * 5 + d) as f32 * 0.07).cos();
                        *kp.add(t * 256 + h * 128 + d) = kv;
                        *vp.add(t * 256 + h * 128 + d) = vv;
                        ctx_k_cpu[t][h][d] = kv;
                        ctx_v_cpu[t][h][d] = vv;
                    }
                    rms_rope(&mut ctx_k_cpu[t][h], &kn_cpu, ctx_start + t);
                }
            }
        }
        metal.begin_batch();
        metal.encode_dflash2_inject_kv(
            &w2,
            &a2,
            &kv2,
            &DFlash2InjectKvParams {
                k_norm_byte_offset: kn_off,
                k_raw_byte_offset: k_inj_off,
                v_raw_byte_offset: v_inj_off,
                start_pos: ctx_start as u32,
                layer_idx: layer_idx as u32,
                n_batch: n_ctx_inj as u32,
                pad0: 0,
            },
        );
        metal.commit_and_wait();

        let q_off = 32768u32;
        let kb_off = q_off + (n_blk * 2048 * 4) as u32;
        let vb_off = kb_off + (n_blk * 256 * 4) as u32;
        let out_off = vb_off + (n_blk * 256 * 4) as u32;
        let mut q_cpu = vec![[[0.0f32; 128]; 16]; n_blk];
        let mut kb_cpu = vec![[[0.0f32; 128]; 2]; n_blk];
        let mut vb_cpu = vec![[[0.0f32; 128]; 2]; n_blk];
        unsafe {
            let qp = a2.as_mut_ptr().add(q_off as usize) as *mut f32;
            let kp = a2.as_mut_ptr().add(kb_off as usize) as *mut f32;
            let vp = a2.as_mut_ptr().add(vb_off as usize) as *mut f32;
            for t in 0..n_blk {
                for h in 0..16 {
                    for d in 0..128 {
                        let qv = ((t * 23 + h * 13 + d) as f32 * 0.03).sin();
                        *qp.add((t * 16 + h) * 128 + d) = qv;
                        q_cpu[t][h][d] = qv;
                    }
                    rms_rope(&mut q_cpu[t][h], &qn_cpu, pos0 + t);
                }
                for h in 0..2 {
                    for d in 0..128 {
                        let kv = ((t * 31 + h * 3 + d) as f32 * 0.04).cos();
                        let vv = ((t * 19 + h * 9 + d) as f32 * 0.06).sin();
                        *kp.add((t * 2 + h) * 128 + d) = kv;
                        *vp.add((t * 2 + h) * 128 + d) = vv;
                        kb_cpu[t][h][d] = kv;
                        vb_cpu[t][h][d] = vv;
                    }
                    rms_rope(&mut kb_cpu[t][h], &kn_cpu, pos0 + t);
                }
            }
        }
        metal.begin_batch();
        metal.encode_dflash2_draft_qk(
            &w2,
            &a2,
            &DFlash2DraftQkParams {
                q_norm_byte_offset: qn_off,
                k_norm_byte_offset: kn_off,
                q_byte_offset: q_off,
                k_byte_offset: kb_off,
                start_pos: pos0 as u32,
                n_batch: n_blk as u32,
            },
        );
        metal.encode_dflash2_swa_gqa(
            &a2,
            &kv2,
            &DFlash2SwaGqaParams {
                q_byte_offset: q_off,
                k_blk_byte_offset: kb_off,
                v_blk_byte_offset: vb_off,
                out_byte_offset: out_off,
                pos0: pos0 as u32,
                ctx_len: pos0 as u32,
                layer_idx: layer_idx as u32,
                n_batch: n_blk as u32,
                causal: 1,
                pad0: 0,
            },
        );
        metal.commit_and_wait();

        // Wait: ring_min = pos0 - 2048 = 3, swa_min = q_pos + 1 - 2048 = 4..7,
        // and only `ctx_start..pos0` (`2046..2051`) were injected — wait: positions `< 2046` in `kv2` are zero!
        // Include those zero slots in the exact CPU reference for `p_start..ctx_start`!
        let scale = 1.0f32 / (128.0f32).sqrt();
        unsafe {
            let gp = a2.as_ptr().add(out_off as usize) as *const f32;
            for t in 0..n_blk {
                let q_pos = pos0 + t;
                let p_start = (pos0 - 2048).max(q_pos + 1 - 2048);
                for qh in 0..16 {
                    let kvh = qh / 8;
                    let mut scores = Vec::new();
                    let mut vs = Vec::<[f32; 128]>::new();
                    for p in p_start..pos0 {
                        if p >= ctx_start {
                            let ci = p - ctx_start;
                            let dot: f32 = (0..128)
                                .map(|d| q_cpu[t][qh][d] * ctx_k_cpu[ci][kvh][d])
                                .sum();
                            scores.push(dot * scale);
                            vs.push(ctx_v_cpu[ci][kvh]);
                        } else {
                            scores.push(0.0);
                            vs.push([0.0; 128]);
                        }
                    }
                    for j in 0..=t {
                        let dot: f32 = (0..128).map(|d| q_cpu[t][qh][d] * kb_cpu[j][kvh][d]).sum();
                        scores.push(dot * scale);
                        vs.push(vb_cpu[j][kvh]);
                    }
                    let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let exps: Vec<f32> = scores.iter().map(|&s| (s - mx).exp()).collect();
                    let sum_e: f32 = exps.iter().sum();
                    for d in 0..128 {
                        let expected: f32 = exps
                            .iter()
                            .enumerate()
                            .map(|(idx, &e)| (e / sum_e) * vs[idx][d])
                            .sum();
                        let got = *gp.add((t * 16 + qh) * 128 + d);
                        assert!(
                            (got - expected).abs() < 2e-3,
                            "swa_gqa mismatch t={t} qh={qh} d={d}: got={got} expected={expected}"
                        );
                    }
                }
            }
        }
    }

    fn dequant_q6k_256(block: &[u8], out: &mut [f32; 256]) {
        debug_assert_eq!(block.len(), 210);
        let ql = &block[0..128];
        let qh = &block[128..192];
        let sc = &block[192..208];
        let d = f16_bits_to_f32(u16::from_le_bytes([block[208], block[209]]));
        for n in 0..2 {
            let ql_n = &ql[n * 64..(n + 1) * 64];
            let qh_n = &qh[n * 32..(n + 1) * 32];
            let sc_n = &sc[n * 8..(n + 1) * 8];
            let base = n * 128;
            for l in 0..32 {
                let is = l / 16;
                let q1 = (((ql_n[l] & 0x0F) | (((qh_n[l] >> 0) & 3) << 4)) as i8) - 32;
                let q2 = (((ql_n[l + 32] & 0x0F) | (((qh_n[l] >> 2) & 3) << 4)) as i8) - 32;
                let q3 = (((ql_n[l] >> 4) | (((qh_n[l] >> 4) & 3) << 4)) as i8) - 32;
                let q4 = (((ql_n[l + 32] >> 4) | (((qh_n[l] >> 6) & 3) << 4)) as i8) - 32;
                out[base + l] = d * (sc_n[is] as i8 as f32) * (q1 as f32);
                out[base + l + 32] = d * (sc_n[is + 2] as i8 as f32) * (q2 as f32);
                out[base + l + 64] = d * (sc_n[is + 4] as i8 as f32) * (q3 as f32);
                out[base + l + 96] = d * (sc_n[is + 6] as i8 as f32) * (q4 as f32);
            }
        }
    }

    fn cpu_qmatvec(
        arena: &SharedMetalArena,
        pt: PackedTensor,
        x: &[f32],
        n_in: usize,
        n_out: usize,
        n_batch: usize,
    ) -> Vec<f32> {
        let row_bytes = pt.ggml_type.row_bytes(n_in);
        let n_sb = n_in / 256;
        let sb_bytes = row_bytes / n_sb;
        let mut y = vec![0.0f32; n_batch * n_out];
        let mut w_row = vec![0.0f32; n_in];
        for r in 0..n_out {
            let raw = unsafe {
                core::slice::from_raw_parts(
                    arena.as_ptr().add(pt.offset as usize + r * row_bytes),
                    row_bytes,
                )
            };
            for sb in 0..n_sb {
                let mut tmp = [0.0f32; 256];
                match pt.ggml_type {
                    GgmlType::Q4K => {
                        dequant_q4k_256(&raw[sb * sb_bytes..(sb + 1) * sb_bytes], &mut tmp)
                    }
                    GgmlType::Q6K => {
                        dequant_q6k_256(&raw[sb * sb_bytes..(sb + 1) * sb_bytes], &mut tmp)
                    }
                    other => panic!("unsupported test weight type {:?}", other),
                }
                w_row[sb * 256..(sb + 1) * 256].copy_from_slice(&tmp);
            }
            for b in 0..n_batch {
                let xb = &x[b * n_in..(b + 1) * n_in];
                let mut s = 0.0f64;
                for k in 0..n_in {
                    s += (w_row[k] as f64) * (xb[k] as f64);
                }
                y[b * n_out + r] = s as f32;
            }
        }
        y
    }

    fn cpu_f32_slice(arena: &SharedMetalArena, pt: PackedTensor, len: usize) -> Vec<f32> {
        unsafe {
            core::slice::from_raw_parts(arena.as_ptr().add(pt.offset as usize) as *const f32, len)
                .to_vec()
        }
    }

    fn cpu_rmsnorm(x: &[f32], w: &[f32], dim: usize, n_batch: usize) -> Vec<f32> {
        let mut y = vec![0.0f32; n_batch * dim];
        for b in 0..n_batch {
            let xb = &x[b * dim..(b + 1) * dim];
            let ss: f64 = xb.iter().map(|&v| (v as f64) * (v as f64)).sum();
            let inv = 1.0f64 / (ss / (dim as f64) + 1e-6f64).sqrt();
            for i in 0..dim {
                y[b * dim + i] = ((xb[i] as f64) * inv * (w[i] as f64)) as f32;
            }
        }
        y
    }

    fn cpu_conv2tap(
        src: &[f32],
        dyn_w: &[f32],
        base: &[f32],
        side: usize,
        n_batch: usize,
    ) -> Vec<f32> {
        let mut dst = vec![0.0f32; n_batch * DFLASH2_HIDDEN];
        for t in 0..n_batch {
            for d in 0..DFLASH2_HIDDEN {
                let g = d >> 4;
                let w0 = dyn_w[t * 512 + side * 256 + g] + base[side * 4096 + d];
                let mut acc = w0 * src[t * DFLASH2_HIDDEN + d];
                if t > 0 {
                    let w1 = dyn_w[t * 512 + side * 256 + 128 + g] + base[side * 4096 + 2048 + d];
                    acc += w1 * src[(t - 1) * DFLASH2_HIDDEN + d];
                }
                dst[t * DFLASH2_HIDDEN + d] = acc;
            }
        }
        dst
    }

    fn cpu_head_rms_rope(vec: &mut [f32], w: &[f32], pos: usize) {
        let ss: f64 = vec.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let inv = 1.0f64 / (ss / 128.0f64 + 1e-6f64).sqrt();
        for i in 0..128 {
            vec[i] = ((vec[i] as f64) * inv * (w[i] as f64)) as f32;
        }
        for i in 0..64 {
            let freq = (10_000_000.0f64).powf(-2.0 * (i as f64) / 128.0);
            let ang = (pos as f64) * freq;
            let (s, c) = ang.sin_cos();
            let x0 = vec[i] as f64;
            let x1 = vec[i + 64] as f64;
            vec[i] = (x0 * c - x1 * s) as f32;
            vec[i + 64] = (x0 * s + x1 * c) as f32;
        }
    }

    #[test]
    fn test_dflash2_full_5layer_cpu_parity() {
        if !Path::new(DFLASH2_DEFAULT_PATH).exists() {
            return;
        }
        let metal = MetalContext::init();
        let mut d = DFlash2MetalDrafter::load(DFLASH2_DEFAULT_PATH, &metal).unwrap();

        let n_ctx = 6usize;
        let bsz = 8usize;
        let n_draft = bsz - 1;

        // 1) Synthetic context features [n_ctx, 10240]
        let mut feat_cpu = vec![0.0f32; n_ctx * DFLASH2_FEAT_DIM];
        for i in 0..feat_cpu.len() {
            feat_cpu[i] = ((i as f32 * 0.0131).sin() + (i as f32 * 0.0073).cos()) * 0.35;
        }
        unsafe {
            core::ptr::copy_nonoverlapping(
                feat_cpu.as_ptr(),
                d.act_arena.as_mut_ptr().add(d.act.feat_in as usize) as *mut f32,
                feat_cpu.len(),
            );
        }
        d.inject_from_self_sync(&metal, 0, n_ctx);

        // CPU inject reference
        let fc_out = cpu_qmatvec(
            &d.weight_arena,
            d.fc,
            &feat_cpu,
            DFLASH2_FEAT_DIM,
            DFLASH2_HIDDEN,
            n_ctx,
        );
        let enc_w = cpu_f32_slice(&d.weight_arena, d.enc_output_norm, DFLASH2_HIDDEN);
        let inp_g_cpu = cpu_rmsnorm(&fc_out, &enc_w, DFLASH2_HIDDEN, n_ctx);
        let inp_g_gpu = unsafe {
            core::slice::from_raw_parts(
                d.act_arena.as_ptr().add(d.act.inp_g as usize) as *const f32,
                n_ctx * DFLASH2_HIDDEN,
            )
        };
        let max_g_err = inp_g_cpu
            .iter()
            .zip(inp_g_gpu.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("[DFLASH2 FULL PARITY] inp_g max_abs_err = {:.6}", max_g_err);
        assert!(max_g_err < 1e-2, "inp_g mismatch: {max_g_err}");

        let mut ctx_k = vec![vec![0.0f32; n_ctx * 256]; DFLASH2_NUM_LAYERS];
        let mut ctx_v = vec![vec![0.0f32; n_ctx * 256]; DFLASH2_NUM_LAYERS];
        for il in 0..DFLASH2_NUM_LAYERS {
            let lw = d.layers[il];
            let mut k_raw = cpu_qmatvec(
                &d.weight_arena,
                lw.attn_k,
                &inp_g_cpu,
                DFLASH2_HIDDEN,
                256,
                n_ctx,
            );
            let v_raw = cpu_qmatvec(
                &d.weight_arena,
                lw.attn_v,
                &inp_g_cpu,
                DFLASH2_HIDDEN,
                256,
                n_ctx,
            );
            let kn_w = cpu_f32_slice(&d.weight_arena, lw.attn_k_norm, 128);
            for t in 0..n_ctx {
                for h in 0..2 {
                    cpu_head_rms_rope(
                        &mut k_raw[t * 256 + h * 128..t * 256 + (h + 1) * 128],
                        &kn_w,
                        t,
                    );
                }
            }
            // Compare GPU kv_ring FP16 against CPU!
            let kv_u16 = unsafe {
                core::slice::from_raw_parts(
                    d.kv_ring_arena.as_ptr() as *const u16,
                    2 * DFLASH2_NUM_LAYERS * DFLASH2_SWA_WINDOW * 256,
                )
            };
            let mut max_k_err = 0.0f32;
            let mut max_v_err = 0.0f32;
            for t in 0..n_ctx {
                let base_h = (il * DFLASH2_SWA_WINDOW + t) * 256;
                let v_base_h = 5 * DFLASH2_SWA_WINDOW * 256 + base_h;
                for j in 0..256 {
                    let kg = f16_bits_to_f32(kv_u16[base_h + j]);
                    let vg = f16_bits_to_f32(kv_u16[v_base_h + j]);
                    max_k_err = max_k_err.max((kg - k_raw[t * 256 + j]).abs());
                    max_v_err = max_v_err.max((vg - v_raw[t * 256 + j]).abs());
                }
            }
            eprintln!(
                "[DFLASH2 FULL PARITY] L{il} inject_kv max_k_err={:.5} max_v_err={:.5} (v_type={:?})",
                max_k_err, max_v_err, lw.attn_v.ggml_type
            );
            assert!(
                max_k_err < 3e-2 && max_v_err < 3e-2,
                "L{il} inject_kv mismatch"
            );
            ctx_k[il] = k_raw;
            ctx_v[il] = v_raw;
        }

        // 2) Synthetic anchor + mask embeddings [bsz=8, 2048]
        let mut anchor = [0.0f32; DFLASH2_HIDDEN];
        let mut mask = [0.0f32; DFLASH2_HIDDEN];
        for i in 0..DFLASH2_HIDDEN {
            anchor[i] = ((i as f32 * 0.023).sin()) * 0.4;
            mask[i] = ((i as f32 * 0.041).cos()) * 0.4;
        }
        // Dummy tiny Q4_K lm_head (256 rows -> 256 vocab)
        let dummy_v = 256usize;
        let dummy_core =
            SharedMetalArena::new(&metal, dummy_v * GgmlType::Q4K.row_bytes(DFLASH2_HIDDEN));
        d.launch_draft_block_async(
            &metal,
            &dummy_core,
            0,
            GgmlType::Q4K,
            dummy_v,
            0,
            false,
            &anchor,
            &mask,
            0,
            0,
            n_ctx,
            bsz,
        );
        let _ = metal.wait_inflight();

        // CPU 5-layer reference
        let mut cur = vec![0.0f32; bsz * DFLASH2_HIDDEN];
        cur[0..DFLASH2_HIDDEN].copy_from_slice(&anchor);
        for t in 1..bsz {
            cur[t * DFLASH2_HIDDEN..(t + 1) * DFLASH2_HIDDEN].copy_from_slice(&mask);
        }
        let scale = 1.0f64 / (128.0f64).sqrt();
        for il in 0..DFLASH2_NUM_LAYERS {
            let lw = d.layers[il];
            let an_w = cpu_f32_slice(&d.weight_arena, lw.attn_norm, DFLASH2_HIDDEN);
            let x_norm = cpu_rmsnorm(&cur, &an_w, DFLASH2_HIDDEN, bsz);
            let conv_dyn = cpu_qmatvec(
                &d.weight_arena,
                lw.attn_conv_proj,
                &x_norm,
                DFLASH2_HIDDEN,
                512,
                bsz,
            );
            let a_base = cpu_f32_slice(&d.weight_arena, lw.attn_conv_base, 2 * 2 * DFLASH2_HIDDEN);
            let x_conv = cpu_conv2tap(&x_norm, &conv_dyn, &a_base, 0, bsz);

            let mut q = cpu_qmatvec(
                &d.weight_arena,
                lw.attn_q,
                &x_conv,
                DFLASH2_HIDDEN,
                2048,
                bsz,
            );
            let mut k = cpu_qmatvec(
                &d.weight_arena,
                lw.attn_k,
                &x_conv,
                DFLASH2_HIDDEN,
                256,
                bsz,
            );
            let v = cpu_qmatvec(
                &d.weight_arena,
                lw.attn_v,
                &x_conv,
                DFLASH2_HIDDEN,
                256,
                bsz,
            );
            let qn_w = cpu_f32_slice(&d.weight_arena, lw.attn_q_norm, 128);
            let kn_w = cpu_f32_slice(&d.weight_arena, lw.attn_k_norm, 128);
            for t in 0..bsz {
                for h in 0..16 {
                    cpu_head_rms_rope(
                        &mut q[(t * 16 + h) * 128..(t * 16 + h + 1) * 128],
                        &qn_w,
                        n_ctx + t,
                    );
                }
                for h in 0..2 {
                    cpu_head_rms_rope(
                        &mut k[(t * 2 + h) * 128..(t * 2 + h + 1) * 128],
                        &kn_w,
                        n_ctx + t,
                    );
                }
            }

            let mut attn_out = vec![0.0f32; bsz * 2048];
            for t in 0..bsz {
                for qh in 0..16 {
                    let kvh = qh / 8;
                    let qv = &q[(t * 16 + qh) * 128..(t * 16 + qh + 1) * 128];
                    let n_tot = n_ctx + t + 1;
                    let mut scores = vec![0.0f64; n_tot];
                    for idx in 0..n_tot {
                        let kv = if idx < n_ctx {
                            &ctx_k[il][(idx * 2 + kvh) * 128..(idx * 2 + kvh + 1) * 128]
                        } else {
                            let j = idx - n_ctx;
                            &k[(j * 2 + kvh) * 128..(j * 2 + kvh + 1) * 128]
                        };
                        let mut dot = 0.0f64;
                        for dd in 0..128 {
                            dot += (qv[dd] as f64) * (kv[dd] as f64);
                        }
                        scores[idx] = dot * scale;
                    }
                    let mx = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let exps: Vec<f64> = scores.iter().map(|&s| (s - mx).exp()).collect();
                    let sum_e: f64 = exps.iter().sum();
                    for dd in 0..128 {
                        let mut o = 0.0f64;
                        for idx in 0..n_tot {
                            let vv = if idx < n_ctx {
                                ctx_v[il][(idx * 2 + kvh) * 128 + dd]
                            } else {
                                v[((idx - n_ctx) * 2 + kvh) * 128 + dd]
                            };
                            o += (exps[idx] / sum_e) * (vv as f64);
                        }
                        attn_out[(t * 16 + qh) * 128 + dd] = o as f32;
                    }
                }
            }

            let proj = cpu_qmatvec(&d.weight_arena, lw.attn_output, &attn_out, 2048, 2048, bsz);
            let post_a = cpu_conv2tap(&proj, &conv_dyn, &a_base, 1, bsz);
            for i in 0..cur.len() {
                cur[i] += post_a[i];
            }

            let fn_w = cpu_f32_slice(&d.weight_arena, lw.ffn_norm, DFLASH2_HIDDEN);
            let fn_norm = cpu_rmsnorm(&cur, &fn_w, DFLASH2_HIDDEN, bsz);
            let f_dyn = cpu_qmatvec(
                &d.weight_arena,
                lw.ffn_conv_proj,
                &fn_norm,
                DFLASH2_HIDDEN,
                512,
                bsz,
            );
            let f_base = cpu_f32_slice(&d.weight_arena, lw.ffn_conv_base, 2 * 2 * DFLASH2_HIDDEN);
            let f_conv = cpu_conv2tap(&fn_norm, &f_dyn, &f_base, 0, bsz);
            let fg = cpu_qmatvec(
                &d.weight_arena,
                lw.ffn_gate,
                &f_conv,
                2048,
                DFLASH2_FFN,
                bsz,
            );
            let fu = cpu_qmatvec(&d.weight_arena, lw.ffn_up, &f_conv, 2048, DFLASH2_FFN, bsz);
            let mut fi = vec![0.0f32; bsz * DFLASH2_FFN];
            for i in 0..fi.len() {
                fi[i] = (fg[i] / (1.0 + (-fg[i]).exp())) * fu[i];
            }
            let fd = cpu_qmatvec(&d.weight_arena, lw.ffn_down, &fi, DFLASH2_FFN, 2048, bsz);
            let post_f = cpu_conv2tap(&fd, &f_dyn, &f_base, 1, bsz);
            for i in 0..cur.len() {
                cur[i] += post_f[i];
            }
        }

        let out_w = cpu_f32_slice(&d.weight_arena, d.output_norm, DFLASH2_HIDDEN);
        let h_out_cpu = cpu_rmsnorm(&cur[DFLASH2_HIDDEN..], &out_w, DFLASH2_HIDDEN, n_draft);
        let gate_cpu = cpu_qmatvec(
            &d.weight_arena,
            d.selector_hidden,
            &h_out_cpu,
            DFLASH2_HIDDEN,
            DFLASH2_SELECTOR_RANK,
            n_draft,
        );

        let h_out_gpu = unsafe {
            core::slice::from_raw_parts(
                d.act_arena.as_ptr().add(d.act.h_out as usize) as *const f32,
                n_draft * DFLASH2_HIDDEN,
            )
        };
        let gate_gpu = unsafe {
            core::slice::from_raw_parts(
                d.act_arena.as_ptr().add(d.act.selector_gate as usize) as *const f32,
                n_draft * DFLASH2_SELECTOR_RANK,
            )
        };

        let mut dot_h = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        let mut max_h = 0.0f32;
        for (&a, &b) in h_out_cpu.iter().zip(h_out_gpu.iter()) {
            dot_h += (a as f64) * (b as f64);
            na += (a as f64) * (a as f64);
            nb += (b as f64) * (b as f64);
            max_h = max_h.max((a - b).abs());
        }
        let cos_h = dot_h / (na.sqrt() * nb.sqrt());
        let max_gate = gate_cpu
            .iter()
            .zip(gate_gpu.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!(
            "[DFLASH2 FULL 5-LAYER PARITY] h_out cos={:.8} max_abs={:.5} | selector_gate max_abs={:.5}",
            cos_h, max_h, max_gate
        );
        assert!(
            cos_h > 0.9999 && max_h < 0.05 && max_gate < 0.05,
            "5-layer parity failed: cos={cos_h} max_h={max_h} max_gate={max_gate}"
        );
    }
}
