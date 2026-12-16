#![allow(dead_code, clippy::too_many_arguments)]

use core::ffi::c_void;
use std::ffi::{CStr, CString};

use crate::gguf::PAGE_SIZE;

#[repr(C)]
pub struct Qwen4MetalCtxOpaque {
    _priv: [u8; 0],
}

#[repr(C)]
pub struct Qwen4MetalBufOpaque {
    _priv: [u8; 0],
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct QGemmParams {
    pub w_byte_offset: u64,
    pub x_byte_offset: u32,
    pub y_byte_offset: u32,
    pub ggml_type: u32,
    pub n_in: u32,
    pub n_out: u32,
    pub n_batch: u32,
    pub accumulate: u32,
    pub alpha: f32,
    pub miss_info_byte_offset: u32,
    pub pad0: u32,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct ClusterMissInfo {
    pub first_miss_layer: u32,
    pub missing_bitmap: [u32; 40 * 8],
    pub used_bitmap: [u32; 40 * 8],
    pub high_mass_bitmap: [u32; 40 * 8],
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct GpuRouterParams {
    pub logits_byte_offset: u32,
    pub unique_tasks_byte_offset: u32,
    pub unique_count_byte_offset: u32,
    pub miss_info_byte_offset: u32,
    pub layer_idx: u32,
    pub table_base_idx: u32,
    pub mandatory_k: u32,
    pub n_batch: u32,
    pub check_miss: u32,
    pub min_gate_mass: f32,
    pub inter_size: u32,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct UniqueMoeLayerParams {
    pub x_byte_offset: u32,
    pub inter_byte_offset: u32,
    pub y_byte_offset: u32,
    pub unique_tasks_byte_offset: u32,
    pub unique_count_byte_offset: u32,
    pub hidden_size: u32,
    pub inter_size: u32,
    pub gate_bytes: u32,
    pub up_bytes: u32,
    pub down_bytes: u32,
    pub gate_type: u32,
    pub up_type: u32,
    pub down_type: u32,
    pub n_batch: u32,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct MacroMoeParams {
    pub x_byte_offset: u32,
    pub inter_half_byte_offset: u32,
    pub pair_out_half_byte_offset: u32,
    pub y_byte_offset: u32,
    pub descs_byte_offset: u32,
    pub pairs_byte_offset: u32,
    pub tok_pair_idx_byte_offset: u32,
    pub num_active_experts: u32,
    pub hidden_size: u32,
    pub inter_size: u32,
    pub gate_bytes: u32,
    pub up_bytes: u32,
    pub down_bytes: u32,
    pub gate_type: u32,
    pub up_type: u32,
    pub down_type: u32,
    pub n_batch: u32,
    pub flags: u32, // bit0 = x_is_half_at_x_offset, bit1 = turbo_fp16_acc
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct ConvertHalfParams {
    pub src_byte_offset: u32,
    pub dst_byte_offset: u32,
    pub n_vec4: u32,
    pub pad0: u32,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct GdnParams {
    pub q_byte_offset: u32,
    pub k_byte_offset: u32,
    pub v_byte_offset: u32,
    pub decay_byte_offset: u32,
    pub beta_byte_offset: u32,
    pub z_byte_offset: u32,
    pub raw_out_byte_offset: u32,
    pub gated_out_byte_offset: u32,
    pub ssm_norm_core_offset: u64,
    pub n_batch: u32,
    pub base_slot: u32,
    pub ring_slots: u32,
    pub parent_packed: u32,
    pub wy_a_inv_byte_offset: u32,
    pub wy_w_byte_offset: u32,
    pub wy_u_byte_offset: u32,
    pub pad0: u32,
}

pub const KV_CEILING_CONTEXT_TOKENS: usize = 1_048_576;
pub const KV_MISS_WORDS: usize = (KV_CEILING_CONTEXT_TOKENS / 16) / 32; // 2,048 u32 words = 65,536 pages

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct KvMissInfo {
    pub first_miss_qsa_layer: u32,
    pub gate_skips: u32,
    pub gate_triggers: u32,
    pub pad0: u32,
    pub miss_page_bitmap: [u32; KV_MISS_WORDS],
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct QsaGpuPrepParams {
    pub q_full_byte_offset: u32,
    pub k_raw_byte_offset: u32,
    pub v_raw_byte_offset: u32,
    pub idx_q_byte_offset: u32,
    pub idx_k_byte_offset: u32,
    pub q_roped_byte_offset: u32,
    pub gate_out_byte_offset: u32,
    pub sel_idx_byte_offset: u32,
    pub sel_cnt_byte_offset: u32,
    pub idx_scores_byte_offset: u32,
    pub q_norm_core_offset: u64,
    pub k_norm_core_offset: u64,
    pub idx_q_norm_core_offset: u64,
    pub idx_k_norm_core_offset: u64,
    pub anc_masks_packed: u64,
    pub pos_depths_packed: u32,
    pub start_pos: u32,
    pub max_sel: u32,
    pub n_batch: u32,
    pub flags: u32,
    pub trunk_layer_idx: u32,
    pub miss_info_byte_offset: u32,
    pub kv_miss_byte_offset: u32,
    pub max_logical_blocks: u32,
    pub gate_eps: f32,
    pub gate_alpha: f32,
    pub mrope_aux: u32,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct Fa4QsaParams {
    pub q_byte_offset: u32,
    pub gate_byte_offset: u32,
    pub sel_idx_byte_offset: u32,
    pub sel_cnt_byte_offset: u32,
    pub out_byte_offset: u32,
    pub max_sel: u32,
    pub n_batch: u32,
    pub kq_scale_log2: f32,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct PleGpuParams {
    pub res_hc_byte_offset: u32,
    pub ple_key_byte_offset: u32,
    pub ple_val_byte_offset: u32,
    pub norm_c_byte_offset: u32,
    pub norm_key_core_offset: u64,
    pub norm_qry_core_offset: u64,
    pub norm_conv_core_offset: u64,
    pub conv1d_core_offset: u64,
    pub n_batch: u32,
    pub base_slot: u32,
    pub ring_slots: u32,
    pub parent_packed: u32,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct MtpGpuStepParams {
    pub step0_emb_byte_offset: u32,
    pub h_buf_byte_offset: u32,
    pub eh_out_byte_offset: u32,
    pub picked_idx_byte_offset: u32,
    pub enorm_core_offset: u64,
    pub hnorm_core_offset: u64,
    pub shortlist_embd_core_offset: u64,
    pub step_idx: u32,
    pub pad0: u32,
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub struct MtpStepDraftSlot {
    pub top1_tok_id: u32,
    pub top2_tok_id: u32,
    pub top1_logit: f32,
    pub margin: f32,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct MtpArgmaxParams {
    pub logits_byte_offset: u32,
    pub picked_idx_byte_offset: u32,
    pub draft_toks_out_byte_offset: u32,
    pub res_hc_src_byte_offset: u32,
    pub h_buf_dst_byte_offset: u32,
    pub align_pad: u32,
    pub shortlist_ids_core_offset: u64,
    pub n_vocab_shortlist: u32,
    pub step_idx: u32,
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub struct ArgmaxResultSlot {
    pub token_id: u32,
    pub is_full_vocab: u32,
    pub max_logit: f32,
    pub margin: f32,
    pub z_max: f32,
    pub mean_logit: f32,
    pub std_logit: f32,
    pub pad0: u32,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct FullArgmaxParams {
    pub logits_byte_offset: u32,
    pub out_slots_byte_offset: u32,
    pub vocab_size: u32,
    pub n_batch: u32,
    pub is_full_vocab: u32,
    pub logits_row_stride: u32,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct HcCombineParams {
    pub res_hc_byte_offset: u32,
    pub sub_out_byte_offset: u32,
    pub inject_byte_offset: u32,
    pub n_batch: u32,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct GdnConvPrepParams {
    pub qkvz_byte_offset: u32,
    pub ba_byte_offset: u32,
    pub conv_raw_byte_offset: u32,
    pub q_l2_byte_offset: u32,
    pub k_l2_byte_offset: u32,
    pub v_out_byte_offset: u32,
    pub z_out_byte_offset: u32,
    pub decay_out_byte_offset: u32,
    pub beta_out_byte_offset: u32,
    pub align_pad: u32,
    pub conv_w_core_offset: u64,
    pub dt_bias_core_offset: u64,
    pub ssm_a_core_offset: u64,
    pub n_batch: u32,
    pub base_slot: u32,
    pub ring_slots: u32,
    pub parent_packed: u32,
}

#[derive(Clone, Copy, Debug)]
#[repr(C, align(16))]
pub struct UniqueMoeTaskLayout {
    pub tok_weights_lo: [f32; 4],
    pub tok_weights_hi: [f32; 4],
    pub slot_byte_offset: u64,
    pub active_mask: u32,
    pub pad0: u32,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct HcCombineSnapNormParams {
    pub res_hc_byte_offset: u32,
    pub sub_out_byte_offset: u32,
    pub inject_byte_offset: u32,
    pub snap_dst_byte_offset: u32,
    pub xn_out_byte_offset: u32,
    pub flags: u32, // bit0 = has_combine, bit1 = has_snap, bit2 = has_norm
    pub w_norm_core_offset: u64,
    pub n_batch: u32,
    pub pad0: u32,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct HcDownSiluSplitParams {
    pub w_down_core_offset: u64,
    pub xn_byte_offset: u32,
    pub lo_silu_byte_offset: u32,
    pub inject_byte_offset: u32,
    pub ggml_type: u32,
    pub has_inject: u32,
    pub n_batch: u32,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct HcUpCollapseParams {
    pub w_up_core_offset: u64,
    pub lo_silu_byte_offset: u32,
    pub xn_byte_offset: u32,
    pub mixed_out_byte_offset: u32,
    pub ggml_type: u32,
    pub n_batch: u32,
    pub pad0: u32,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct ShexpGateUpSiluParams {
    pub w_gate_core_offset: u64,
    pub w_up_core_offset: u64,
    pub x_byte_offset: u32,
    pub inter_out_byte_offset: u32,
    pub gate_type: u32,
    pub up_type: u32,
    pub inter_size: u32,
    pub n_batch: u32,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct ShexpDownGatedParams {
    pub w_down_core_offset: u64,
    pub inter_byte_offset: u32,
    pub sh_logit_byte_offset: u32,
    pub y_out_byte_offset: u32,
    pub down_type: u32,
    pub hidden_size: u32,
    pub n_batch: u32,
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub struct PrefillMoeExpertDesc {
    pub slot_byte_offset: u64,
    pub pair_offset: u32,
    pub pair_count: u32,
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub struct PrefillMoePair {
    pub tok_idx: u32,
    pub weight: f32,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct GpuRouterB64Params {
    pub logits_byte_offset: u32,
    pub small_descs_byte_offset: u32,
    pub large_descs_byte_offset: u32,
    pub pairs_byte_offset: u32,
    pub counts_byte_offset: u32,
    pub miss_info_byte_offset: u32,
    pub layer_idx: u32,
    pub table_base_idx: u32,
    pub mandatory_k: u32,
    pub n_batch: u32,
    pub check_miss: u32,
    pub min_gate_mass: f32,
    pub cold_mask: [u32; 8],
    pub inter_size: u32,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct PrefillMoeB64Params {
    pub x_byte_offset: u32,
    pub inter_byte_offset: u32,
    pub y_byte_offset: u32,
    pub small_descs_byte_offset: u32,
    pub large_descs_byte_offset: u32,
    pub pairs_byte_offset: u32,
    pub counts_byte_offset: u32,
    pub hidden_size: u32,
    pub inter_size: u32,
    pub gate_bytes: u32,
    pub up_bytes: u32,
    pub down_bytes: u32,
    pub gate_type: u32,
    pub up_type: u32,
    pub down_type: u32,
    pub n_batch: u32,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct HcStreamMeanParams {
    pub res_hc_byte_offset: u32,
    pub dst_byte_offset: u32,
    pub src_tok_start: u32,
    pub n_tok_copy: u32,
    pub dst_tok_start: u32,
    pub feat_idx: u32,
    pub n_feat_layers: u32,
    pub pad0: u32,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct DFlash2RmsNormParams {
    pub w_byte_offset: u64,
    pub src_byte_offset: u32,
    pub dst_byte_offset: u32,
    pub dim: u32,
    pub n_batch: u32,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct DFlash2Conv2TapParams {
    pub base_byte_offset: u64,
    pub src_byte_offset: u32,
    pub dyn_byte_offset: u32,
    pub dst_byte_offset: u32,
    pub side: u32,
    pub n_batch: u32,
    pub pad0: u32,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct DFlash2InjectKvParams {
    pub k_norm_byte_offset: u64,
    pub k_raw_byte_offset: u32,
    pub v_raw_byte_offset: u32,
    pub start_pos: u32,
    pub layer_idx: u32,
    pub n_batch: u32,
    pub pad0: u32,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct DFlash2DraftQkParams {
    pub q_norm_byte_offset: u64,
    pub k_norm_byte_offset: u64,
    pub q_byte_offset: u32,
    pub k_byte_offset: u32,
    pub start_pos: u32,
    pub n_batch: u32,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct DFlash2SwaGqaParams {
    pub q_byte_offset: u32,
    pub k_blk_byte_offset: u32,
    pub v_blk_byte_offset: u32,
    pub out_byte_offset: u32,
    pub pos0: u32,
    pub ctx_len: u32,
    pub layer_idx: u32,
    pub n_batch: u32,
    pub causal: u32,
    pub pad0: u32,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct DFlash2ElemParams {
    pub a_byte_offset: u32,
    pub b_byte_offset: u32,
    pub dst_byte_offset: u32,
    pub stride_floats: u32,
    pub n_batch: u32,
    pub pad0: u32,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct DFlash2TopK16Params {
    pub shortlist_ids_core_offset: u64,
    pub logits_byte_offset: u32,
    pub out_ids_byte_offset: u32,
    pub out_vals_byte_offset: u32,
    pub n_vocab: u32,
    pub n_rows: u32,
    pub use_shortlist: u32,
}

const _: () = {
    assert!(core::mem::size_of::<QGemmParams>() == 48);
    assert!(core::mem::size_of::<HcStreamMeanParams>() == 32);
    assert!(core::mem::size_of::<DFlash2RmsNormParams>() == 24);
    assert!(core::mem::size_of::<DFlash2Conv2TapParams>() == 32);
    assert!(core::mem::size_of::<DFlash2InjectKvParams>() == 32);
    assert!(core::mem::size_of::<DFlash2DraftQkParams>() == 32);
    assert!(core::mem::size_of::<DFlash2SwaGqaParams>() == 40);
    assert!(core::mem::size_of::<DFlash2ElemParams>() == 24);
    assert!(core::mem::size_of::<DFlash2TopK16Params>() == 32);
    assert!(core::mem::size_of::<ArgmaxResultSlot>() == 32);
    assert!(core::mem::size_of::<FullArgmaxParams>() == 24);
    assert!(core::mem::size_of::<GdnParams>() == 72);
    assert!(core::mem::size_of::<GdnConvPrepParams>() == 80);
    assert!(core::mem::size_of::<PleGpuParams>() == 64);
    assert!(core::mem::size_of::<QsaGpuPrepParams>() == 128);
    assert!(core::mem::size_of::<UniqueMoeTaskLayout>() == 48);
    assert!(core::mem::size_of::<PrefillMoeExpertDesc>() == 16);
    assert!(core::mem::size_of::<PrefillMoePair>() == 8);
    assert!(core::mem::size_of::<GpuRouterB64Params>() == 84);
    assert!(core::mem::size_of::<PrefillMoeB64Params>() == 64);
    assert!(core::mem::size_of::<MtpStepDraftSlot>() == 16);
    assert!(core::mem::size_of::<HcCombineSnapNormParams>() == 40);
    assert!(core::mem::size_of::<HcDownSiluSplitParams>() == 32);
    assert!(core::mem::size_of::<HcUpCollapseParams>() == 32);
    assert!(core::mem::size_of::<ShexpGateUpSiluParams>() == 40);
    assert!(core::mem::size_of::<ShexpDownGatedParams>() == 32);
    assert!(core::mem::size_of::<MacroMoeParams>() == 72);
    assert!(core::mem::size_of::<ConvertHalfParams>() == 16);
    assert!(core::mem::size_of::<ClusterMissInfo>() == 3844);
    assert!(core::mem::size_of::<GpuRouterParams>() == 44);
    assert!(core::mem::size_of::<UniqueMoeLayerParams>() == 56);
    assert!(core::mem::size_of::<KvMissInfo>() == 8208);
    assert!(core::mem::size_of::<Fa4QsaParams>() == 32);
    assert!(core::mem::size_of::<MtpGpuStepParams>() == 48);
    assert!(core::mem::size_of::<MtpArgmaxParams>() == 40);
    assert!(core::mem::size_of::<HcCombineParams>() == 16);
    assert!(core::mem::size_of::<GpuCopyFloatsParams>() == 16);
};

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct GpuCopyFloatsParams {
    pub src_byte_offset: u32,
    pub dst_byte_offset: u32,
    pub n_vec4: u32,
    pub pad0: u32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct MacOsMemorySnapshot {
    pub phys_footprint_bytes: u64,
    pub resident_rss_bytes: u64,
    pub metal_allocated_bytes: u64,
    pub sys_avail_bytes: u64,
    pub sys_total_bytes: u64,
    pub wired_bytes: u64,
    pub compressor_bytes: u64,
    pub swap_used_bytes: u64,
}

#[derive(Clone, Debug)]
pub struct DeviceProfile {
    pub device_name: String,
    pub sys_total_bytes: u64,
    pub max_buffer_bytes: u64,
    pub recommended_working_set_bytes: u64,
    pub p_cores: usize,
    pub e_cores: usize,
    pub logical_cpus: usize,
}

extern "C" {
    fn posix_memalign(memptr: *mut *mut c_void, alignment: usize, size: usize) -> i32;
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
    fn mlock(addr: *const c_void, len: usize) -> i32;
    fn free(ptr: *mut c_void);

    fn qwen4_metal_init(metallib_path: *const i8) -> *mut Qwen4MetalCtxOpaque;
    fn qwen4_metal_free(ctx: *mut Qwen4MetalCtxOpaque);
    fn qwen4_metal_device_info(
        ctx: *mut Qwen4MetalCtxOpaque,
        name_out: *mut i8,
        name_cap: usize,
        max_buf_out: *mut u64,
        rec_ws_out: *mut u64,
    );

    fn qwen4_metal_buf_nocopy(
        ctx: *mut Qwen4MetalCtxOpaque,
        aligned_ptr: *mut c_void,
        aligned_len: usize,
    ) -> *mut Qwen4MetalBufOpaque;
    fn qwen4_metal_buf_free(b: *mut Qwen4MetalBufOpaque);
    fn qwen4_metal_buf_set_purgeable(b: *mut Qwen4MetalBufOpaque, state: u32) -> u32;

    fn qwen4_metal_begin_batch(ctx: *mut Qwen4MetalCtxOpaque);
    fn qwen4_metal_begin_concurrent(ctx: *mut Qwen4MetalCtxOpaque);
    fn qwen4_metal_end_concurrent(ctx: *mut Qwen4MetalCtxOpaque);
    fn qwen4_metal_submit_async(ctx: *mut Qwen4MetalCtxOpaque);
    fn qwen4_metal_wait_inflight(ctx: *mut Qwen4MetalCtxOpaque) -> f64;
    fn qwen4_metal_commit_and_wait(ctx: *mut Qwen4MetalCtxOpaque) -> f64;

    fn qwen4_metal_encode_qgemm(
        ctx: *mut Qwen4MetalCtxOpaque,
        weight_buf: *mut Qwen4MetalBufOpaque,
        act_buf: *mut Qwen4MetalBufOpaque,
        params_ptr: *const c_void,
        params_len: usize,
        n_out: u32,
    );
    fn qwen4_metal_encode_gpu_routed_moe(
        ctx: *mut Qwen4MetalCtxOpaque,
        expert_buf: *mut Qwen4MetalBufOpaque,
        act_buf: *mut Qwen4MetalBufOpaque,
        offset_table_buf: *mut Qwen4MetalBufOpaque,
        router_params_ptr: *const c_void,
        router_params_len: usize,
        moe_params_ptr: *const c_void,
        moe_params_len: usize,
        hidden_size: u32,
        inter_size: u32,
    );
    fn qwen4_metal_encode_macro_moe(
        ctx: *mut Qwen4MetalCtxOpaque,
        expert_buf: *mut Qwen4MetalBufOpaque,
        act_buf: *mut Qwen4MetalBufOpaque,
        params_ptr: *const c_void,
        params_len: usize,
    );
    fn qwen4_metal_encode_convert_f32_to_half4(
        ctx: *mut Qwen4MetalCtxOpaque,
        act_buf: *mut Qwen4MetalBufOpaque,
        params_ptr: *const c_void,
        params_len: usize,
    );
    fn qwen4_metal_encode_hc_combine(
        ctx: *mut Qwen4MetalCtxOpaque,
        act_buf: *mut Qwen4MetalBufOpaque,
        params_ptr: *const c_void,
        params_len: usize,
        n_batch: u32,
    );
    fn qwen4_metal_encode_gdn_conv_prep(
        ctx: *mut Qwen4MetalCtxOpaque,
        weight_buf: *mut Qwen4MetalBufOpaque,
        act_buf: *mut Qwen4MetalBufOpaque,
        context_buf: *mut Qwen4MetalBufOpaque,
        conv_ring_off: usize,
        params_ptr: *const c_void,
        params_len: usize,
        n_batch: u32,
    );
    fn qwen4_metal_encode_gdn_recurrence(
        ctx: *mut Qwen4MetalCtxOpaque,
        weight_buf: *mut Qwen4MetalBufOpaque,
        act_buf: *mut Qwen4MetalBufOpaque,
        context_buf: *mut Qwen4MetalBufOpaque,
        s_ring_off: usize,
        params_ptr: *const c_void,
        params_len: usize,
        n_batch: u32,
    );
    fn qwen4_metal_encode_qsa_gpu_prep(
        ctx: *mut Qwen4MetalCtxOpaque,
        weight_buf: *mut Qwen4MetalBufOpaque,
        act_buf: *mut Qwen4MetalBufOpaque,
        context_buf: *mut Qwen4MetalBufOpaque,
        k_layer_off: usize,
        v_layer_off: usize,
        idx_raw_k_off: usize,
        idx_pool_k_off: usize,
        iir_state_off: usize,
        page_table_off: usize,
        cold_page_table_off: usize,
        params_ptr: *const c_void,
        params_len: usize,
        n_batch: u32,
    );
    fn qwen4_metal_encode_qsa_kv_write_only(
        ctx: *mut Qwen4MetalCtxOpaque,
        weight_buf: *mut Qwen4MetalBufOpaque,
        act_buf: *mut Qwen4MetalBufOpaque,
        context_buf: *mut Qwen4MetalBufOpaque,
        k_layer_off: usize,
        v_layer_off: usize,
        idx_raw_k_off: usize,
        page_table_off: usize,
        params_ptr: *const c_void,
        params_len: usize,
        n_batch: u32,
    );
    fn qwen4_metal_encode_fa4_qsa(
        ctx: *mut Qwen4MetalCtxOpaque,
        act_buf: *mut Qwen4MetalBufOpaque,
        context_buf: *mut Qwen4MetalBufOpaque,
        cold_kv_buf: *mut Qwen4MetalBufOpaque,
        k_layer_off: usize,
        v_layer_off: usize,
        params_ptr: *const c_void,
        params_len: usize,
        n_batch: u32,
    );
    fn qwen4_metal_encode_ple_gpu(
        ctx: *mut Qwen4MetalCtxOpaque,
        weight_buf: *mut Qwen4MetalBufOpaque,
        act_buf: *mut Qwen4MetalBufOpaque,
        context_buf: *mut Qwen4MetalBufOpaque,
        ple_ring_off: usize,
        params_ptr: *const c_void,
        params_len: usize,
        n_batch: u32,
    );
    fn qwen4_metal_encode_mtp_eh_prep(
        ctx: *mut Qwen4MetalCtxOpaque,
        weight_buf: *mut Qwen4MetalBufOpaque,
        act_buf: *mut Qwen4MetalBufOpaque,
        params_ptr: *const c_void,
        params_len: usize,
    );
    fn qwen4_metal_encode_mtp_argmax(
        ctx: *mut Qwen4MetalCtxOpaque,
        weight_buf: *mut Qwen4MetalBufOpaque,
        act_buf: *mut Qwen4MetalBufOpaque,
        params_ptr: *const c_void,
        params_len: usize,
    );
    fn qwen4_metal_encode_full_argmax(
        ctx: *mut Qwen4MetalCtxOpaque,
        act_buf: *mut Qwen4MetalBufOpaque,
        params_ptr: *const c_void,
        params_len: usize,
        n_batch: u32,
    );
    fn qwen4_metal_encode_copy_vec4(
        ctx: *mut Qwen4MetalCtxOpaque,
        act_buf: *mut Qwen4MetalBufOpaque,
        params_ptr: *const c_void,
        params_len: usize,
        n_vec4: u32,
    );
    fn qwen4_metal_encode_gpu_router_only(
        ctx: *mut Qwen4MetalCtxOpaque,
        act_buf: *mut Qwen4MetalBufOpaque,
        offset_table_buf: *mut Qwen4MetalBufOpaque,
        router_params_ptr: *const c_void,
        router_params_len: usize,
    );
    fn qwen4_metal_encode_unique_moe_exec_only(
        ctx: *mut Qwen4MetalCtxOpaque,
        expert_buf: *mut Qwen4MetalBufOpaque,
        act_buf: *mut Qwen4MetalBufOpaque,
        moe_params_ptr: *const c_void,
        moe_params_len: usize,
        hidden_size: u32,
        inter_size: u32,
        max_unique_tasks: u32,
    );
    fn qwen4_metal_encode_gpu_router_b64(
        ctx: *mut Qwen4MetalCtxOpaque,
        act_buf: *mut Qwen4MetalBufOpaque,
        offset_table_buf: *mut Qwen4MetalBufOpaque,
        router_params_ptr: *const c_void,
        router_params_len: usize,
    );
    fn qwen4_metal_encode_prefill_moe_b64(
        ctx: *mut Qwen4MetalCtxOpaque,
        expert_buf: *mut Qwen4MetalBufOpaque,
        act_buf: *mut Qwen4MetalBufOpaque,
        moe_params_ptr: *const c_void,
        moe_params_len: usize,
        hidden_size: u32,
        inter_size: u32,
    );
    fn qwen4_metal_prewarm_quant_specs(
        ctx: *mut Qwen4MetalCtxOpaque,
        single_types: *const u32,
        n_single: u32,
        moe_pairs: *const u32,
        n_moe_pairs: u32,
        shexp_pairs: *const u32,
        n_shexp_pairs: u32,
        enable_turbo_fp16: u32,
    );
    fn qwen4_metal_encode_hc_combine_snap_norm(
        ctx: *mut Qwen4MetalCtxOpaque,
        weight_buf: *mut Qwen4MetalBufOpaque,
        act_buf: *mut Qwen4MetalBufOpaque,
        params_ptr: *const c_void,
        params_len: usize,
        n_batch: u32,
    );
    fn qwen4_metal_encode_hc_down_silu_split(
        ctx: *mut Qwen4MetalCtxOpaque,
        weight_buf: *mut Qwen4MetalBufOpaque,
        act_buf: *mut Qwen4MetalBufOpaque,
        params_ptr: *const c_void,
        params_len: usize,
        ggml_type: u32,
        has_inject: u32,
    );
    fn qwen4_metal_encode_hc_up_collapse(
        ctx: *mut Qwen4MetalCtxOpaque,
        weight_buf: *mut Qwen4MetalBufOpaque,
        act_buf: *mut Qwen4MetalBufOpaque,
        params_ptr: *const c_void,
        params_len: usize,
        ggml_type: u32,
    );
    fn qwen4_metal_encode_shexp_gate_up_silu_fused(
        ctx: *mut Qwen4MetalCtxOpaque,
        weight_buf: *mut Qwen4MetalBufOpaque,
        act_buf: *mut Qwen4MetalBufOpaque,
        params_ptr: *const c_void,
        params_len: usize,
        gate_type: u32,
        up_type: u32,
        inter_size: u32,
    );
    fn qwen4_metal_encode_shexp_down_gated(
        ctx: *mut Qwen4MetalCtxOpaque,
        weight_buf: *mut Qwen4MetalBufOpaque,
        act_buf: *mut Qwen4MetalBufOpaque,
        params_ptr: *const c_void,
        params_len: usize,
        down_type: u32,
        hidden_size: u32,
    );
    fn qwen4_macos_hw_profile(
        sys_total_out: *mut u64,
        p_cores_out: *mut u32,
        e_cores_out: *mut u32,
        logical_cpus_out: *mut u32,
    );
    fn qwen4_macos_memory_snapshot(
        ctx: *mut Qwen4MetalCtxOpaque,
        phys_footprint_out: *mut u64,
        resident_rss_out: *mut u64,
        metal_allocated_out: *mut u64,
        sys_avail_out: *mut u64,
        sys_total_out: *mut u64,
        wired_out: *mut u64,
        compressor_out: *mut u64,
        swap_used_out: *mut u64,
    );
    fn qwen4_metal_encode_hc_stream_mean(
        ctx: *mut Qwen4MetalCtxOpaque,
        act_buf: *mut Qwen4MetalBufOpaque,
        dst_buf: *mut Qwen4MetalBufOpaque,
        params_ptr: *const c_void,
        params_len: usize,
        n_tok_copy: u32,
    );
    fn qwen4_metal_encode_dflash2_rmsnorm(
        ctx: *mut Qwen4MetalCtxOpaque,
        weight_buf: *mut Qwen4MetalBufOpaque,
        act_buf: *mut Qwen4MetalBufOpaque,
        params_ptr: *const c_void,
        params_len: usize,
        n_batch: u32,
    );
    fn qwen4_metal_encode_dflash2_conv_2tap(
        ctx: *mut Qwen4MetalCtxOpaque,
        weight_buf: *mut Qwen4MetalBufOpaque,
        act_buf: *mut Qwen4MetalBufOpaque,
        params_ptr: *const c_void,
        params_len: usize,
        n_batch: u32,
    );
    fn qwen4_metal_encode_dflash2_inject_kv(
        ctx: *mut Qwen4MetalCtxOpaque,
        weight_buf: *mut Qwen4MetalBufOpaque,
        act_buf: *mut Qwen4MetalBufOpaque,
        kv_ring_buf: *mut Qwen4MetalBufOpaque,
        params_ptr: *const c_void,
        params_len: usize,
        n_batch: u32,
    );
    fn qwen4_metal_encode_dflash2_draft_qk(
        ctx: *mut Qwen4MetalCtxOpaque,
        weight_buf: *mut Qwen4MetalBufOpaque,
        act_buf: *mut Qwen4MetalBufOpaque,
        params_ptr: *const c_void,
        params_len: usize,
        n_batch: u32,
    );
    fn qwen4_metal_encode_dflash2_swa_gqa(
        ctx: *mut Qwen4MetalCtxOpaque,
        act_buf: *mut Qwen4MetalBufOpaque,
        kv_ring_buf: *mut Qwen4MetalBufOpaque,
        params_ptr: *const c_void,
        params_len: usize,
        n_batch: u32,
    );
    fn qwen4_metal_encode_dflash2_silu_mul(
        ctx: *mut Qwen4MetalCtxOpaque,
        act_buf: *mut Qwen4MetalBufOpaque,
        params_ptr: *const c_void,
        params_len: usize,
        stride_floats: u32,
        n_batch: u32,
    );
    fn qwen4_metal_encode_dflash2_add_residual(
        ctx: *mut Qwen4MetalCtxOpaque,
        act_buf: *mut Qwen4MetalBufOpaque,
        params_ptr: *const c_void,
        params_len: usize,
        stride_floats: u32,
        n_batch: u32,
    );
    fn qwen4_metal_encode_dflash2_topk16(
        ctx: *mut Qwen4MetalCtxOpaque,
        core_buf: *mut Qwen4MetalBufOpaque,
        act_buf: *mut Qwen4MetalBufOpaque,
        params_ptr: *const c_void,
        params_len: usize,
        n_rows: u32,
    );
}

/// macOS Darwin `<sys/mman.h>` constants verified against Apple SDK headers.
const DARWIN_PROT_READ: i32 = 1;
const DARWIN_PROT_WRITE: i32 = 2;
const DARWIN_MAP_PRIVATE: i32 = 2;
const DARWIN_MAP_ANON: i32 = 0x1000;
const DARWIN_MADV_WILLNEED: i32 = 3;
const DARWIN_MADV_FREE: i32 = 5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ArenaBacking {
    Malloc,
    MmapAnon,
    MmapFile,
}

/// Safe wrapper over Apple Metal `MTLPurgeableState` values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum MetalPurgeableState {
    KeepCurrent = 1,
    NonVolatile = 2,
    Volatile = 3,
    Empty = 4,
}

impl MetalPurgeableState {
    fn from_raw(v: u32) -> Self {
        match v {
            2 => Self::NonVolatile,
            3 => Self::Volatile,
            4 => Self::Empty,
            _ => Self::KeepCurrent,
        }
    }
}

/// 16KB-page-aligned Apple Unified Memory Arena shared Zero-Copy (`newBufferWithBytesNoCopy:`)
/// between ARM64 NEON CPU threads, NVMe `pread(F_NOCACHE)` DMA workers, and the 14-core Metal GPU!
pub struct SharedMetalArena {
    ptr: *mut u8,
    aligned_len: usize,
    mtl_buf: *mut Qwen4MetalBufOpaque,
    backing: ArenaBacking,
}

unsafe impl Send for SharedMetalArena {}
unsafe impl Sync for SharedMetalArena {}

impl SharedMetalArena {
    pub fn new(ctx: &MetalContext, min_bytes: usize) -> Self {
        let aligned_len = ((min_bytes.max(PAGE_SIZE) + PAGE_SIZE - 1) / PAGE_SIZE) * PAGE_SIZE;
        let mut raw: *mut c_void = core::ptr::null_mut();
        let rc = unsafe { posix_memalign(&mut raw, PAGE_SIZE, aligned_len) };
        assert_eq!(rc, 0, "posix_memalign(16384, {aligned_len}) failed");
        unsafe {
            core::ptr::write_bytes(raw as *mut u8, 0, aligned_len);
        }
        let mtl_buf = unsafe { qwen4_metal_buf_nocopy(ctx.raw, raw, aligned_len) };
        assert!(
            !mtl_buf.is_null(),
            "MTLDevice newBufferWithBytesNoCopy failed"
        );
        Self {
            ptr: raw as *mut u8,
            aligned_len,
            mtl_buf,
            backing: ArenaBacking::Malloc,
        }
    }

    /// Allocates a 16KB-page-aligned Metal buffer via `posix_memalign` WITHOUT a single-threaded
    /// `memset(0)` pass (`0 ms` page-fault stall on repeated prefills while `Metal Alloc` drops immediately on `Drop`).
    pub fn new_uninit(ctx: &MetalContext, min_bytes: usize) -> Self {
        let aligned_len = ((min_bytes.max(PAGE_SIZE) + PAGE_SIZE - 1) / PAGE_SIZE) * PAGE_SIZE;
        let mut raw: *mut c_void = core::ptr::null_mut();
        let rc = unsafe { posix_memalign(&mut raw, PAGE_SIZE, aligned_len) };
        assert_eq!(rc, 0, "posix_memalign(16384, {aligned_len}) failed");
        let mtl_buf = unsafe { qwen4_metal_buf_nocopy(ctx.raw, raw, aligned_len) };
        assert!(
            !mtl_buf.is_null(),
            "MTLDevice newBufferWithBytesNoCopy failed"
        );
        Self {
            ptr: raw as *mut u8,
            aligned_len,
            mtl_buf,
            backing: ArenaBacking::Malloc,
        }
    }

    /// Allocates a 16 KiB-aligned demand-zero anonymous VM region directly via
    /// `mmap(MAP_PRIVATE | MAP_ANON)` (bypassing macOS `libmalloc`'s `Malloc Large` cache!) and
    /// binds it Zero-Copy into Apple Metal.
    ///
    /// On `Drop`, `qwen4_metal_buf_free` + `munmap` immediately destroys the XNU VM object so
    /// 100% of physical RAM and swap slots return to macOS instantaneously with zero heap retention.
    pub fn new_anon_mmap(ctx: &MetalContext, min_bytes: usize) -> Self {
        let aligned_len = ((min_bytes.max(PAGE_SIZE) + PAGE_SIZE - 1) / PAGE_SIZE) * PAGE_SIZE;
        // SAFETY: Anonymous private mapping (`fd = -1`, `offset = 0`) of page-multiple length `aligned_len`.
        let raw = unsafe {
            mmap(
                core::ptr::null_mut(),
                aligned_len,
                DARWIN_PROT_READ | DARWIN_PROT_WRITE,
                DARWIN_MAP_PRIVATE | DARWIN_MAP_ANON,
                -1,
                0,
            )
        };
        let map_failed = usize::MAX as *mut c_void;
        assert!(
            raw != map_failed && !raw.is_null(),
            "mmap(MAP_ANON, {aligned_len}) failed: {}",
            std::io::Error::last_os_error()
        );
        assert_eq!(
            (raw as usize) % PAGE_SIZE,
            0,
            "mmap(MAP_ANON) returned non-16KiB-aligned address"
        );
        // SAFETY: `raw` is 16 KiB-aligned, mapped for `aligned_len`, and unmapped only after `mtl_buf` is freed.
        let mtl_buf = unsafe { qwen4_metal_buf_nocopy(ctx.raw, raw, aligned_len) };
        assert!(
            !mtl_buf.is_null(),
            "MTLDevice newBufferWithBytesNoCopy failed on MAP_ANON"
        );
        Self {
            ptr: raw as *mut u8,
            aligned_len,
            mtl_buf,
            backing: ArenaBacking::MmapAnon,
        }
    }

    /// Maps an existing 16 KiB-aligned backing file with `mmap(PROT_READ | PROT_WRITE, MAP_PRIVATE)`
    /// and binds it Zero-Copy into Apple Metal (`newBufferWithBytesNoCopy:`).
    ///
    /// Untouched pages remain **clean file-backed pages** that macOS XNU NEVER writes to Swap
    /// (`0 B` swap write under memory pressure), while small runtime writes (such as dynamic
    /// shortlist rows) Copy-on-Write privately without mutating the backing file on disk.
    pub fn map_cow_file(ctx: &MetalContext, path: &std::path::Path) -> std::io::Result<Self> {
        use std::os::unix::io::AsRawFd;

        let file = std::fs::File::open(path)?;
        let len = file.metadata()?.len() as usize;
        if len < PAGE_SIZE || len % PAGE_SIZE != 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "Backing file {} length ({len}) must be a non-zero multiple of {PAGE_SIZE}",
                    path.display()
                ),
            ));
        }
        // SAFETY: `file.as_raw_fd()` is a valid open read-only FD, `len` is a positive page multiple,
        // `MAP_PRIVATE` never modifies the underlying file on disk.
        let raw = unsafe {
            mmap(
                core::ptr::null_mut(),
                len,
                DARWIN_PROT_READ | DARWIN_PROT_WRITE,
                DARWIN_MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        let map_failed = usize::MAX as *mut c_void;
        if raw == map_failed || raw.is_null() {
            return Err(std::io::Error::last_os_error());
        }
        if (raw as usize) % PAGE_SIZE != 0 {
            // SAFETY: `raw` was returned by `mmap` with length `len`.
            unsafe { munmap(raw, len) };
            return Err(std::io::Error::new(
                std::io::ErrorKind::Other,
                "mmap returned non-16KiB-aligned address",
            ));
        }
        // SAFETY: `raw` is 16 KiB-aligned, mapped for `len` bytes, and stays mapped until `Drop` frees `mtl_buf` first.
        let mtl_buf = unsafe { qwen4_metal_buf_nocopy(ctx.raw, raw, len) };
        if mtl_buf.is_null() {
            // SAFETY: `raw` was returned by `mmap` with length `len`.
            unsafe { munmap(raw, len) };
            return Err(std::io::Error::new(
                std::io::ErrorKind::Other,
                format!(
                    "MTLDevice newBufferWithBytesNoCopy failed for mmap {}",
                    path.display()
                ),
            ));
        }
        Ok(Self {
            ptr: raw as *mut u8,
            aligned_len: len,
            mtl_buf,
            backing: ArenaBacking::MmapFile,
        })
    }

    #[inline]
    pub fn is_file_backed(&self) -> bool {
        self.backing == ArenaBacking::MmapFile
    }

    /// Hints to XNU VM that this arena will be read soon (`madvise(..., MADV_WILLNEED)`).
    pub fn advise_willneed(&self) {
        if self.aligned_len >= PAGE_SIZE {
            // SAFETY: `[self.ptr, self.ptr + self.aligned_len)` is a valid page-aligned mapping.
            unsafe {
                madvise(
                    self.ptr as *mut c_void,
                    self.aligned_len,
                    DARWIN_MADV_WILLNEED,
                );
            }
        }
    }

    /// Opt-in `mlock` to wire backing pages in physical RAM (only when user requests `QWEN4_MLOCK_CORE=1`).
    pub fn try_mlock(&self) -> bool {
        if self.aligned_len == 0 {
            return false;
        }
        // SAFETY: `[self.ptr, self.ptr + self.aligned_len)` is a valid page-aligned mapping owned by `self`.
        unsafe { mlock(self.ptr as *const c_void, self.aligned_len) == 0 }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.aligned_len
    }

    /// Advises macOS XNU VM (`madvise(..., MADV_FREE)`) that the 16 KiB-aligned sub-range
    /// `[byte_offset .. byte_offset + byte_len]` holds disposable cache bytes and may be reclaimed
    /// immediately under memory/swap pressure without paging to swap.
    ///
    /// Caller must ensure no in-flight GPU command buffer or reader expects preserved contents
    /// inside this sub-range until it is overwritten again.
    pub fn advise_free_range(&self, byte_offset: usize, byte_len: usize) -> usize {
        if byte_len < PAGE_SIZE || byte_offset >= self.aligned_len {
            return 0;
        }
        let clamped_end = byte_offset.saturating_add(byte_len).min(self.aligned_len);
        let start = (byte_offset + PAGE_SIZE - 1) & !(PAGE_SIZE - 1);
        let end = clamped_end & !(PAGE_SIZE - 1);
        if end <= start {
            return 0;
        }
        let advise_len = end - start;
        // SAFETY: `self.ptr` is 16 KiB-aligned (`posix_memalign(PAGE_SIZE, self.aligned_len)`),
        // `start` and `advise_len` are exact multiples of `PAGE_SIZE` within `[0, self.aligned_len]`.
        // `MADV_FREE` keeps the virtual mapping valid and merely allows XNU to discard physical pages.
        let rc = unsafe {
            madvise(
                self.ptr.add(start) as *mut c_void,
                advise_len,
                DARWIN_MADV_FREE,
            )
        };
        if rc == 0 {
            advise_len
        } else {
            0
        }
    }

    /// Transitions the underlying `MTLBuffer`'s purgeable state (`NonVolatile` / `Volatile` / `Empty`).
    pub fn set_purgeable(&self, state: MetalPurgeableState) -> MetalPurgeableState {
        // SAFETY: `self.mtl_buf` is a live `Qwen4MetalBuf` owned by `self` until `Drop`.
        let prev = unsafe { qwen4_metal_buf_set_purgeable(self.mtl_buf, state as u32) };
        MetalPurgeableState::from_raw(prev)
    }

    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        unsafe { core::slice::from_raw_parts(self.ptr, self.aligned_len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { core::slice::from_raw_parts_mut(self.ptr, self.aligned_len) }
    }

    #[inline]
    pub fn slice_at(&self, byte_offset: usize, byte_len: usize) -> &[u8] {
        debug_assert!(byte_offset + byte_len <= self.aligned_len);
        unsafe { core::slice::from_raw_parts(self.ptr.add(byte_offset), byte_len) }
    }

    #[inline]
    pub fn mut_slice_at(&mut self, byte_offset: usize, byte_len: usize) -> &mut [u8] {
        debug_assert!(byte_offset + byte_len <= self.aligned_len);
        unsafe { core::slice::from_raw_parts_mut(self.ptr.add(byte_offset), byte_len) }
    }

    #[inline]
    pub fn f32_slice_at(&self, byte_offset: usize, n_floats: usize) -> &[f32] {
        debug_assert!(byte_offset + n_floats * 4 <= self.aligned_len);
        debug_assert_eq!(byte_offset % 4, 0);
        unsafe { core::slice::from_raw_parts(self.ptr.add(byte_offset) as *const f32, n_floats) }
    }

    #[inline]
    pub fn f32_mut_slice_at(&mut self, byte_offset: usize, n_floats: usize) -> &mut [f32] {
        debug_assert!(byte_offset + n_floats * 4 <= self.aligned_len);
        debug_assert_eq!(byte_offset % 4, 0);
        unsafe { core::slice::from_raw_parts_mut(self.ptr.add(byte_offset) as *mut f32, n_floats) }
    }

    #[inline]
    pub fn i16_slice_at(&self, byte_offset: usize, n_i16s: usize) -> &[i16] {
        debug_assert!(byte_offset + n_i16s * 2 <= self.aligned_len);
        debug_assert_eq!(byte_offset % 2, 0);
        unsafe { core::slice::from_raw_parts(self.ptr.add(byte_offset) as *const i16, n_i16s) }
    }

    #[inline]
    pub fn i16_mut_slice_at(&mut self, byte_offset: usize, n_i16s: usize) -> &mut [i16] {
        debug_assert!(byte_offset + n_i16s * 2 <= self.aligned_len);
        debug_assert_eq!(byte_offset % 2, 0);
        unsafe { core::slice::from_raw_parts_mut(self.ptr.add(byte_offset) as *mut i16, n_i16s) }
    }

    #[inline]
    pub fn u16_slice_at(&self, byte_offset: usize, n_u16s: usize) -> &[u16] {
        debug_assert!(byte_offset + n_u16s * 2 <= self.aligned_len);
        debug_assert_eq!(byte_offset % 2, 0);
        unsafe { core::slice::from_raw_parts(self.ptr.add(byte_offset) as *const u16, n_u16s) }
    }

    #[inline]
    pub fn u16_mut_slice_at(&mut self, byte_offset: usize, n_u16s: usize) -> &mut [u16] {
        debug_assert!(byte_offset + n_u16s * 2 <= self.aligned_len);
        debug_assert_eq!(byte_offset % 2, 0);
        unsafe { core::slice::from_raw_parts_mut(self.ptr.add(byte_offset) as *mut u16, n_u16s) }
    }

    #[inline]
    pub fn i32_slice_at(&self, byte_offset: usize, n_ints: usize) -> &[i32] {
        debug_assert!(byte_offset + n_ints * 4 <= self.aligned_len);
        debug_assert_eq!(byte_offset % 4, 0);
        // SAFETY: `self.ptr` is page-aligned (`16 KiB`), `byte_offset` is 4-byte aligned,
        // and `[byte_offset, byte_offset + n_ints * 4)` lies within `self.aligned_len`.
        unsafe { core::slice::from_raw_parts(self.ptr.add(byte_offset) as *const i32, n_ints) }
    }

    #[inline]
    pub fn i32_mut_slice_at(&mut self, byte_offset: usize, n_ints: usize) -> &mut [i32] {
        debug_assert!(byte_offset + n_ints * 4 <= self.aligned_len);
        debug_assert_eq!(byte_offset % 4, 0);
        unsafe { core::slice::from_raw_parts_mut(self.ptr.add(byte_offset) as *mut i32, n_ints) }
    }

    #[inline]
    pub fn u32_slice_at(&self, byte_offset: usize, n_uints: usize) -> &[u32] {
        debug_assert!(byte_offset + n_uints * 4 <= self.aligned_len);
        debug_assert_eq!(byte_offset % 4, 0);
        unsafe { core::slice::from_raw_parts(self.ptr.add(byte_offset) as *const u32, n_uints) }
    }

    #[inline]
    pub fn u32_mut_slice_at(&mut self, byte_offset: usize, n_uints: usize) -> &mut [u32] {
        debug_assert!(byte_offset + n_uints * 4 <= self.aligned_len);
        debug_assert_eq!(byte_offset % 4, 0);
        unsafe { core::slice::from_raw_parts_mut(self.ptr.add(byte_offset) as *mut u32, n_uints) }
    }

    #[inline]
    pub fn u64_slice_at(&self, byte_offset: usize, n_u64s: usize) -> &[u64] {
        debug_assert!(byte_offset + n_u64s * 8 <= self.aligned_len);
        debug_assert_eq!(byte_offset % 8, 0);
        unsafe { core::slice::from_raw_parts(self.ptr.add(byte_offset) as *const u64, n_u64s) }
    }

    #[inline]
    pub fn u64_mut_slice_at(&mut self, byte_offset: usize, n_u64s: usize) -> &mut [u64] {
        debug_assert!(byte_offset + n_u64s * 8 <= self.aligned_len);
        debug_assert_eq!(byte_offset % 8, 0);
        unsafe { core::slice::from_raw_parts_mut(self.ptr.add(byte_offset) as *mut u64, n_u64s) }
    }

    #[inline]
    pub fn mtl_handle(&self) -> *mut Qwen4MetalBufOpaque {
        self.mtl_buf
    }
}

impl Drop for SharedMetalArena {
    fn drop(&mut self) {
        if !self.mtl_buf.is_null() {
            unsafe { qwen4_metal_buf_free(self.mtl_buf) };
            self.mtl_buf = core::ptr::null_mut();
        }
        if !self.ptr.is_null() {
            match self.backing {
                ArenaBacking::Malloc => {
                    // SAFETY: `self.ptr` was allocated by `posix_memalign` and `mtl_buf` is already released.
                    unsafe { free(self.ptr as *mut c_void) };
                }
                ArenaBacking::MmapAnon | ArenaBacking::MmapFile => {
                    // SAFETY: `self.ptr` was mapped by `mmap` with length `self.aligned_len` and `mtl_buf` is already released.
                    unsafe { munmap(self.ptr as *mut c_void, self.aligned_len) };
                }
            }
            self.ptr = core::ptr::null_mut();
        }
    }
}

pub struct MetalContext {
    pub raw: *mut Qwen4MetalCtxOpaque,
    pub device_name: String,
    pub max_buffer_bytes: u64,
    pub recommended_working_set_bytes: u64,
}

unsafe impl Send for MetalContext {}
unsafe impl Sync for MetalContext {}

pub fn host_hw_profile() -> (u64, usize, usize, usize) {
    let mut mem = 0u64;
    let mut p_cores = 0u32;
    let mut e_cores = 0u32;
    let mut logical = 0u32;
    unsafe {
        qwen4_macos_hw_profile(&mut mem, &mut p_cores, &mut e_cores, &mut logical);
    }
    (
        mem,
        (p_cores as usize).max(1),
        e_cores as usize,
        (logical as usize).max(1),
    )
}

impl MetalContext {
    pub fn init() -> Self {
        let metallib_path = env!("QWEN4_METALLIB_PATH");
        let c_path = CString::new(metallib_path).expect("Invalid metallib CString");
        let raw = unsafe { qwen4_metal_init(c_path.as_ptr()) };
        assert!(
            !raw.is_null(),
            "Failed to initialize Apple Metal GPU context from {metallib_path}"
        );

        let mut name_buf = [0i8; 128];
        let mut max_buf = 0u64;
        let mut rec_ws = 0u64;
        unsafe {
            qwen4_metal_device_info(
                raw,
                name_buf.as_mut_ptr(),
                name_buf.len(),
                &mut max_buf,
                &mut rec_ws,
            );
        }
        let device_name = unsafe { CStr::from_ptr(name_buf.as_ptr()) }
            .to_string_lossy()
            .into_owned();

        Self {
            raw,
            device_name,
            max_buffer_bytes: max_buf,
            recommended_working_set_bytes: rec_ws,
        }
    }

    #[inline]
    pub fn begin_batch(&self) {
        unsafe { qwen4_metal_begin_batch(self.raw) };
    }

    #[inline]
    pub fn begin_concurrent(&self) {
        unsafe { qwen4_metal_begin_concurrent(self.raw) };
    }

    #[inline]
    pub fn end_concurrent(&self) {
        unsafe { qwen4_metal_end_concurrent(self.raw) };
    }

    /// Non-blocking submission: immediately starts the 14-core Metal GPU while CPU + NVMe preload run in parallel!
    #[inline]
    pub fn submit_async(&self) {
        unsafe { qwen4_metal_submit_async(self.raw) };
    }

    /// Waits for the in-flight Metal command buffer submitted by `submit_async()` and returns GPU hardware ms.
    #[inline]
    pub fn wait_inflight(&self) -> f64 {
        unsafe { qwen4_metal_wait_inflight(self.raw) }
    }

    /// Commits all encoded Metal dispatches in the active command buffer, waits for GPU completion,
    /// and returns hardware GPU execution time in milliseconds (`GPUEndTime - GPUStartTime`).
    #[inline]
    pub fn commit_and_wait(&self) -> f64 {
        unsafe { qwen4_metal_commit_and_wait(self.raw) }
    }

    #[inline]
    pub fn encode_qgemm(
        &self,
        weight_arena: &SharedMetalArena,
        act_arena: &SharedMetalArena,
        params: &QGemmParams,
    ) {
        unsafe {
            qwen4_metal_encode_qgemm(
                self.raw,
                weight_arena.mtl_handle(),
                act_arena.mtl_handle(),
                params as *const _ as *const c_void,
                core::mem::size_of::<QGemmParams>(),
                params.n_out,
            );
        }
    }

    #[inline]
    pub fn encode_gpu_routed_moe(
        &self,
        expert_arena: &SharedMetalArena,
        act_arena: &SharedMetalArena,
        offset_table_arena: &SharedMetalArena,
        router_params: &GpuRouterParams,
        moe_params: &UniqueMoeLayerParams,
    ) {
        unsafe {
            qwen4_metal_encode_gpu_routed_moe(
                self.raw,
                expert_arena.mtl_handle(),
                act_arena.mtl_handle(),
                offset_table_arena.mtl_handle(),
                router_params as *const _ as *const c_void,
                core::mem::size_of::<GpuRouterParams>(),
                moe_params as *const _ as *const c_void,
                core::mem::size_of::<UniqueMoeLayerParams>(),
                moe_params.hidden_size,
                moe_params.inter_size,
            );
        }
    }

    #[inline]
    pub fn encode_hc_combine(&self, act_arena: &SharedMetalArena, params: &HcCombineParams) {
        unsafe {
            qwen4_metal_encode_hc_combine(
                self.raw,
                act_arena.mtl_handle(),
                params as *const _ as *const c_void,
                core::mem::size_of::<HcCombineParams>(),
                params.n_batch,
            );
        }
    }

    #[inline]
    pub fn encode_gdn_conv_prep(
        &self,
        weight_arena: &SharedMetalArena,
        act_arena: &SharedMetalArena,
        context_arena: &SharedMetalArena,
        conv_ring_off: usize,
        params: &GdnConvPrepParams,
    ) {
        unsafe {
            qwen4_metal_encode_gdn_conv_prep(
                self.raw,
                weight_arena.mtl_handle(),
                act_arena.mtl_handle(),
                context_arena.mtl_handle(),
                conv_ring_off,
                params as *const _ as *const c_void,
                core::mem::size_of::<GdnConvPrepParams>(),
                params.n_batch,
            );
        }
    }

    #[inline]
    pub fn encode_gdn_recurrence(
        &self,
        weight_arena: &SharedMetalArena,
        act_arena: &SharedMetalArena,
        context_arena: &SharedMetalArena,
        s_ring_off: usize,
        params: &GdnParams,
    ) {
        unsafe {
            qwen4_metal_encode_gdn_recurrence(
                self.raw,
                weight_arena.mtl_handle(),
                act_arena.mtl_handle(),
                context_arena.mtl_handle(),
                s_ring_off,
                params as *const _ as *const c_void,
                core::mem::size_of::<GdnParams>(),
                params.n_batch,
            );
        }
    }

    #[inline]
    pub fn encode_qsa_gpu_prep(
        &self,
        weight_arena: &SharedMetalArena,
        act_arena: &SharedMetalArena,
        context_arena: &SharedMetalArena,
        k_layer_off: usize,
        v_layer_off: usize,
        idx_raw_k_off: usize,
        idx_pool_k_off: usize,
        iir_state_off: usize,
        page_table_off: usize,
        cold_page_table_off: usize,
        params: &QsaGpuPrepParams,
    ) {
        unsafe {
            qwen4_metal_encode_qsa_gpu_prep(
                self.raw,
                weight_arena.mtl_handle(),
                act_arena.mtl_handle(),
                context_arena.mtl_handle(),
                k_layer_off,
                v_layer_off,
                idx_raw_k_off,
                idx_pool_k_off,
                iir_state_off,
                page_table_off,
                cold_page_table_off,
                params as *const _ as *const c_void,
                core::mem::size_of::<QsaGpuPrepParams>(),
                params.n_batch,
            );
        }
    }

    #[inline]
    pub fn encode_qsa_kv_write_only(
        &self,
        weight_arena: &SharedMetalArena,
        act_arena: &SharedMetalArena,
        context_arena: &SharedMetalArena,
        k_layer_off: usize,
        v_layer_off: usize,
        idx_raw_k_off: usize,
        page_table_off: usize,
        params: &QsaGpuPrepParams,
    ) {
        unsafe {
            qwen4_metal_encode_qsa_kv_write_only(
                self.raw,
                weight_arena.mtl_handle(),
                act_arena.mtl_handle(),
                context_arena.mtl_handle(),
                k_layer_off,
                v_layer_off,
                idx_raw_k_off,
                page_table_off,
                params as *const _ as *const c_void,
                core::mem::size_of::<QsaGpuPrepParams>(),
                params.n_batch,
            );
        }
    }

    #[inline]
    pub fn encode_fa4_qsa(
        &self,
        act_arena: &SharedMetalArena,
        context_arena: &SharedMetalArena,
        cold_kv_arena: &SharedMetalArena,
        k_layer_off: usize,
        v_layer_off: usize,
        params: &Fa4QsaParams,
    ) {
        unsafe {
            qwen4_metal_encode_fa4_qsa(
                self.raw,
                act_arena.mtl_handle(),
                context_arena.mtl_handle(),
                cold_kv_arena.mtl_handle(),
                k_layer_off,
                v_layer_off,
                params as *const _ as *const c_void,
                core::mem::size_of::<Fa4QsaParams>(),
                params.n_batch,
            );
        }
    }

    #[inline]
    pub fn encode_ple_gpu(
        &self,
        weight_arena: &SharedMetalArena,
        act_arena: &SharedMetalArena,
        context_arena: &SharedMetalArena,
        ple_ring_off: usize,
        params: &PleGpuParams,
    ) {
        unsafe {
            qwen4_metal_encode_ple_gpu(
                self.raw,
                weight_arena.mtl_handle(),
                act_arena.mtl_handle(),
                context_arena.mtl_handle(),
                ple_ring_off,
                params as *const _ as *const c_void,
                core::mem::size_of::<PleGpuParams>(),
                params.n_batch,
            );
        }
    }

    #[inline]
    pub fn encode_mtp_eh_prep(
        &self,
        weight_arena: &SharedMetalArena,
        act_arena: &SharedMetalArena,
        params: &MtpGpuStepParams,
    ) {
        unsafe {
            qwen4_metal_encode_mtp_eh_prep(
                self.raw,
                weight_arena.mtl_handle(),
                act_arena.mtl_handle(),
                params as *const _ as *const c_void,
                core::mem::size_of::<MtpGpuStepParams>(),
            );
        }
    }

    #[inline]
    pub fn encode_mtp_argmax(
        &self,
        weight_arena: &SharedMetalArena,
        act_arena: &SharedMetalArena,
        params: &MtpArgmaxParams,
    ) {
        unsafe {
            qwen4_metal_encode_mtp_argmax(
                self.raw,
                weight_arena.mtl_handle(),
                act_arena.mtl_handle(),
                params as *const _ as *const c_void,
                core::mem::size_of::<MtpArgmaxParams>(),
            );
        }
    }

    #[inline]
    pub fn encode_full_argmax(&self, act_arena: &SharedMetalArena, params: &FullArgmaxParams) {
        unsafe {
            qwen4_metal_encode_full_argmax(
                self.raw,
                act_arena.mtl_handle(),
                params as *const _ as *const c_void,
                core::mem::size_of::<FullArgmaxParams>(),
                params.n_batch,
            );
        }
    }

    #[inline]
    pub fn encode_copy_vec4(&self, act_arena: &SharedMetalArena, params: &GpuCopyFloatsParams) {
        unsafe {
            qwen4_metal_encode_copy_vec4(
                self.raw,
                act_arena.mtl_handle(),
                params as *const _ as *const c_void,
                core::mem::size_of::<GpuCopyFloatsParams>(),
                params.n_vec4,
            );
        }
    }

    #[inline]
    pub fn encode_gpu_router_only(
        &self,
        act_arena: &SharedMetalArena,
        offset_table_arena: &SharedMetalArena,
        router_params: &GpuRouterParams,
    ) {
        unsafe {
            qwen4_metal_encode_gpu_router_only(
                self.raw,
                act_arena.mtl_handle(),
                offset_table_arena.mtl_handle(),
                router_params as *const _ as *const c_void,
                core::mem::size_of::<GpuRouterParams>(),
            );
        }
    }

    #[inline]
    pub fn encode_unique_moe_exec_only(
        &self,
        expert_arena: &SharedMetalArena,
        act_arena: &SharedMetalArena,
        moe_params: &UniqueMoeLayerParams,
        max_unique_tasks: u32,
    ) {
        unsafe {
            qwen4_metal_encode_unique_moe_exec_only(
                self.raw,
                expert_arena.mtl_handle(),
                act_arena.mtl_handle(),
                moe_params as *const _ as *const c_void,
                core::mem::size_of::<UniqueMoeLayerParams>(),
                moe_params.hidden_size,
                moe_params.inter_size,
                max_unique_tasks,
            );
        }
    }

    #[inline]
    pub fn encode_gpu_router_b64(
        &self,
        act_arena: &SharedMetalArena,
        offset_table_arena: &SharedMetalArena,
        router_params: &GpuRouterB64Params,
    ) {
        unsafe {
            qwen4_metal_encode_gpu_router_b64(
                self.raw,
                act_arena.mtl_handle(),
                offset_table_arena.mtl_handle(),
                router_params as *const _ as *const c_void,
                core::mem::size_of::<GpuRouterB64Params>(),
            );
        }
    }

    #[inline]
    pub fn encode_prefill_moe_b64(
        &self,
        expert_arena: &SharedMetalArena,
        act_arena: &SharedMetalArena,
        moe_params: &PrefillMoeB64Params,
    ) {
        unsafe {
            qwen4_metal_encode_prefill_moe_b64(
                self.raw,
                expert_arena.mtl_handle(),
                act_arena.mtl_handle(),
                moe_params as *const _ as *const c_void,
                core::mem::size_of::<PrefillMoeB64Params>(),
                moe_params.hidden_size,
                moe_params.inter_size,
            );
        }
    }

    #[inline]
    pub fn encode_hc_combine_snap_norm(
        &self,
        weight_arena: &SharedMetalArena,
        act_arena: &SharedMetalArena,
        params: &HcCombineSnapNormParams,
    ) {
        unsafe {
            qwen4_metal_encode_hc_combine_snap_norm(
                self.raw,
                weight_arena.mtl_handle(),
                act_arena.mtl_handle(),
                params as *const _ as *const c_void,
                core::mem::size_of::<HcCombineSnapNormParams>(),
                params.n_batch,
            );
        }
    }

    #[inline]
    pub fn encode_hc_down_silu_split(
        &self,
        weight_arena: &SharedMetalArena,
        act_arena: &SharedMetalArena,
        params: &HcDownSiluSplitParams,
    ) {
        unsafe {
            qwen4_metal_encode_hc_down_silu_split(
                self.raw,
                weight_arena.mtl_handle(),
                act_arena.mtl_handle(),
                params as *const _ as *const c_void,
                core::mem::size_of::<HcDownSiluSplitParams>(),
                params.ggml_type,
                params.has_inject,
            );
        }
    }

    #[inline]
    pub fn encode_hc_up_collapse(
        &self,
        weight_arena: &SharedMetalArena,
        act_arena: &SharedMetalArena,
        params: &HcUpCollapseParams,
    ) {
        unsafe {
            qwen4_metal_encode_hc_up_collapse(
                self.raw,
                weight_arena.mtl_handle(),
                act_arena.mtl_handle(),
                params as *const _ as *const c_void,
                core::mem::size_of::<HcUpCollapseParams>(),
                params.ggml_type,
            );
        }
    }

    #[inline]
    pub fn encode_shexp_gate_up_silu_fused(
        &self,
        weight_arena: &SharedMetalArena,
        act_arena: &SharedMetalArena,
        params: &ShexpGateUpSiluParams,
    ) {
        unsafe {
            qwen4_metal_encode_shexp_gate_up_silu_fused(
                self.raw,
                weight_arena.mtl_handle(),
                act_arena.mtl_handle(),
                params as *const _ as *const c_void,
                core::mem::size_of::<ShexpGateUpSiluParams>(),
                params.gate_type,
                params.up_type,
                params.inter_size,
            );
        }
    }

    #[inline]
    pub fn encode_shexp_down_gated(
        &self,
        weight_arena: &SharedMetalArena,
        act_arena: &SharedMetalArena,
        params: &ShexpDownGatedParams,
    ) {
        unsafe {
            qwen4_metal_encode_shexp_down_gated(
                self.raw,
                weight_arena.mtl_handle(),
                act_arena.mtl_handle(),
                params as *const _ as *const c_void,
                core::mem::size_of::<ShexpDownGatedParams>(),
                params.down_type,
                params.hidden_size,
            );
        }
    }

    #[inline]
    pub fn encode_macro_moe(
        &self,
        expert_arena: &SharedMetalArena,
        act_arena: &SharedMetalArena,
        params: &MacroMoeParams,
    ) {
        unsafe {
            qwen4_metal_encode_macro_moe(
                self.raw,
                expert_arena.mtl_handle(),
                act_arena.mtl_handle(),
                params as *const _ as *const c_void,
                core::mem::size_of::<MacroMoeParams>(),
            );
        }
    }

    #[inline]
    pub fn encode_convert_f32_to_half4(
        &self,
        act_arena: &SharedMetalArena,
        params: &ConvertHalfParams,
    ) {
        unsafe {
            qwen4_metal_encode_convert_f32_to_half4(
                self.raw,
                act_arena.mtl_handle(),
                params as *const _ as *const c_void,
                core::mem::size_of::<ConvertHalfParams>(),
            );
        }
    }

    #[inline]
    pub fn encode_hc_stream_mean(
        &self,
        act_arena: &SharedMetalArena,
        dst_arena: &SharedMetalArena,
        params: &HcStreamMeanParams,
    ) {
        unsafe {
            qwen4_metal_encode_hc_stream_mean(
                self.raw,
                act_arena.mtl_handle(),
                dst_arena.mtl_handle(),
                params as *const _ as *const c_void,
                core::mem::size_of::<HcStreamMeanParams>(),
                params.n_tok_copy,
            );
        }
    }

    #[inline]
    pub fn encode_dflash2_rmsnorm(
        &self,
        weight_arena: &SharedMetalArena,
        act_arena: &SharedMetalArena,
        params: &DFlash2RmsNormParams,
    ) {
        unsafe {
            qwen4_metal_encode_dflash2_rmsnorm(
                self.raw,
                weight_arena.mtl_handle(),
                act_arena.mtl_handle(),
                params as *const _ as *const c_void,
                core::mem::size_of::<DFlash2RmsNormParams>(),
                params.n_batch,
            );
        }
    }

    #[inline]
    pub fn encode_dflash2_conv_2tap(
        &self,
        weight_arena: &SharedMetalArena,
        act_arena: &SharedMetalArena,
        params: &DFlash2Conv2TapParams,
    ) {
        unsafe {
            qwen4_metal_encode_dflash2_conv_2tap(
                self.raw,
                weight_arena.mtl_handle(),
                act_arena.mtl_handle(),
                params as *const _ as *const c_void,
                core::mem::size_of::<DFlash2Conv2TapParams>(),
                params.n_batch,
            );
        }
    }

    #[inline]
    pub fn encode_dflash2_inject_kv(
        &self,
        weight_arena: &SharedMetalArena,
        act_arena: &SharedMetalArena,
        kv_ring_arena: &SharedMetalArena,
        params: &DFlash2InjectKvParams,
    ) {
        unsafe {
            qwen4_metal_encode_dflash2_inject_kv(
                self.raw,
                weight_arena.mtl_handle(),
                act_arena.mtl_handle(),
                kv_ring_arena.mtl_handle(),
                params as *const _ as *const c_void,
                core::mem::size_of::<DFlash2InjectKvParams>(),
                params.n_batch,
            );
        }
    }

    #[inline]
    pub fn encode_dflash2_draft_qk(
        &self,
        weight_arena: &SharedMetalArena,
        act_arena: &SharedMetalArena,
        params: &DFlash2DraftQkParams,
    ) {
        unsafe {
            qwen4_metal_encode_dflash2_draft_qk(
                self.raw,
                weight_arena.mtl_handle(),
                act_arena.mtl_handle(),
                params as *const _ as *const c_void,
                core::mem::size_of::<DFlash2DraftQkParams>(),
                params.n_batch,
            );
        }
    }

    #[inline]
    pub fn encode_dflash2_swa_gqa(
        &self,
        act_arena: &SharedMetalArena,
        kv_ring_arena: &SharedMetalArena,
        params: &DFlash2SwaGqaParams,
    ) {
        unsafe {
            qwen4_metal_encode_dflash2_swa_gqa(
                self.raw,
                act_arena.mtl_handle(),
                kv_ring_arena.mtl_handle(),
                params as *const _ as *const c_void,
                core::mem::size_of::<DFlash2SwaGqaParams>(),
                params.n_batch,
            );
        }
    }

    #[inline]
    pub fn encode_dflash2_silu_mul(
        &self,
        act_arena: &SharedMetalArena,
        params: &DFlash2ElemParams,
    ) {
        unsafe {
            qwen4_metal_encode_dflash2_silu_mul(
                self.raw,
                act_arena.mtl_handle(),
                params as *const _ as *const c_void,
                core::mem::size_of::<DFlash2ElemParams>(),
                params.stride_floats,
                params.n_batch,
            );
        }
    }

    #[inline]
    pub fn encode_dflash2_add_residual(
        &self,
        act_arena: &SharedMetalArena,
        params: &DFlash2ElemParams,
    ) {
        unsafe {
            qwen4_metal_encode_dflash2_add_residual(
                self.raw,
                act_arena.mtl_handle(),
                params as *const _ as *const c_void,
                core::mem::size_of::<DFlash2ElemParams>(),
                params.stride_floats,
                params.n_batch,
            );
        }
    }

    #[inline]
    pub fn encode_dflash2_topk16(
        &self,
        core_arena: &SharedMetalArena,
        act_arena: &SharedMetalArena,
        params: &DFlash2TopK16Params,
    ) {
        unsafe {
            qwen4_metal_encode_dflash2_topk16(
                self.raw,
                core_arena.mtl_handle(),
                act_arena.mtl_handle(),
                params as *const _ as *const c_void,
                core::mem::size_of::<DFlash2TopK16Params>(),
                params.n_rows,
            );
        }
    }

    pub fn prewarm_quant_specs(
        &self,
        single_types: &[u32],
        moe_pairs: &[(u32, u32)],
        shexp_pairs: &[(u32, u32)],
        enable_turbo_fp16: bool,
    ) {
        let mut flat_moe: Vec<u32> = Vec::with_capacity(moe_pairs.len() * 2);
        for &(g, u) in moe_pairs {
            flat_moe.push(g);
            flat_moe.push(u);
        }
        let mut flat_shexp: Vec<u32> = Vec::with_capacity(shexp_pairs.len() * 2);
        for &(g, u) in shexp_pairs {
            flat_shexp.push(g);
            flat_shexp.push(u);
        }
        // SAFETY: self.raw is a valid non-null Qwen4MetalCtx initialized in MetalContext::new,
        // and all pointer/length pairs point to initialized contiguous u32 slices for the duration of this FFI call.
        unsafe {
            qwen4_metal_prewarm_quant_specs(
                self.raw,
                single_types.as_ptr(),
                single_types.len() as u32,
                flat_moe.as_ptr(),
                moe_pairs.len() as u32,
                flat_shexp.as_ptr(),
                shexp_pairs.len() as u32,
                if enable_turbo_fp16 { 1 } else { 0 },
            );
        }
    }

    pub fn device_profile(&self) -> DeviceProfile {
        let (sys_total_bytes, p_cores, e_cores, logical_cpus) = host_hw_profile();
        DeviceProfile {
            device_name: self.device_name.clone(),
            sys_total_bytes,
            max_buffer_bytes: self.max_buffer_bytes,
            recommended_working_set_bytes: self.recommended_working_set_bytes,
            p_cores,
            e_cores,
            logical_cpus,
        }
    }

    #[inline]
    pub(crate) fn raw_handle(&self) -> *mut Qwen4MetalCtxOpaque {
        self.raw
    }

    #[inline]
    pub fn memory_snapshot(&self) -> MacOsMemorySnapshot {
        let mut snap = MacOsMemorySnapshot::default();
        unsafe {
            qwen4_macos_memory_snapshot(
                self.raw,
                &mut snap.phys_footprint_bytes,
                &mut snap.resident_rss_bytes,
                &mut snap.metal_allocated_bytes,
                &mut snap.sys_avail_bytes,
                &mut snap.sys_total_bytes,
                &mut snap.wired_bytes,
                &mut snap.compressor_bytes,
                &mut snap.swap_used_bytes,
            );
        }
        snap
    }
}

impl Drop for MetalContext {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { qwen4_metal_free(self.raw) };
            self.raw = core::ptr::null_mut();
        }
    }
}
