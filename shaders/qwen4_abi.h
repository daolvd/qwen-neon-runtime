#ifndef QWEN4_ABI_H
#define QWEN4_ABI_H

#ifdef __METAL_VERSION__
  #include <metal_stdlib>
  #define Q4_ATOMIC_U32 metal::atomic_uint
  #define Q4_FLOAT4     metal::float4
  #define Q4_ALIGN16    alignas(16)
  #define Q4_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#else
  #include <stdint.h>
  typedef struct __attribute__((aligned(16))) {
      float x;
      float y;
      float z;
      float w;
  } q4_float4_t;
  #define Q4_ATOMIC_U32 uint32_t
  #define Q4_FLOAT4     q4_float4_t
  #define Q4_ALIGN16    __attribute__((aligned(16)))
  #define Q4_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#endif

// ============================================================================
// Shared Rust <-> Obj-C <-> Metal 3.1 ABI Structs (Keep 100% synced with src/metal_backend.rs)
// ============================================================================

struct QGemmParams {
    uint64_t w_byte_offset;
    uint32_t x_byte_offset;
    uint32_t y_byte_offset;
    uint32_t ggml_type;
    uint32_t n_in;
    uint32_t n_out;
    uint32_t n_batch;               // 1..8 (or up to 1024+)
    uint32_t accumulate;            // bit0 = y += alpha*(W@x), bit1 = skip_on_miss, bit2 = turbo_fp16_acc, bit3 = x_is_half4
    float    alpha;
    uint32_t miss_info_byte_offset; // Dynamic ClusterMissInfo offset
    uint32_t pad0;
};

struct ConvertHalfParams {
    uint32_t src_byte_offset;
    uint32_t dst_byte_offset;
    uint32_t n_vec4;
    uint32_t pad0;
};

// Exact 48-byte zero-padding-hole layout (align 16) shared byte-for-byte between Metal, Obj-C & Rust
struct Q4_ALIGN16 UniqueMoeTask {
    Q4_FLOAT4 tok_weights_lo;  // weights for tokens 0..3 (offset 0..16)
    Q4_FLOAT4 tok_weights_hi;  // weights for tokens 4..7 (offset 16..32)
    uint64_t  slot_byte_offset;// expert byte offset in arena (offset 32..40)
    uint32_t  active_mask;     // 8-bit mask: bit b = 1 iff token b routed to this expert (offset 40..44)
    uint32_t  pad0;            // expert_id (offset 44..48)
};

struct ClusterMissInfo {
    Q4_ATOMIC_U32 first_miss_layer;         // 0xFFFFFFFF if no mandatory cold miss
    Q4_ATOMIC_U32 missing_bitmap[40 * 8];   // 256-bit bitmap per layer of minimal epsilon-KL required cold experts
    Q4_ATOMIC_U32 used_bitmap[40 * 8];      // 256-bit bitmap per layer of GPU-routed resident experts
    Q4_ATOMIC_U32 high_mass_bitmap[40 * 8]; // 256-bit bitmap per layer of heavy-gate (p >= 0.18) experts
};

struct GpuRouterParams {
    uint32_t logits_byte_offset;        // [n_batch, 256]
    uint32_t unique_tasks_byte_offset;  // [64] UniqueMoeTask in act_arena
    uint32_t unique_count_byte_offset;  // [16] uint32 in act_arena (counts + indirect args)
    uint32_t miss_info_byte_offset;     // ClusterMissInfo in act_arena
    uint32_t layer_idx;                 // 0..39 (or 40 for blk.40 MTP)
    uint32_t table_base_idx;            // layer_idx * 256
    uint32_t mandatory_k;               // 4 (or 8 on full-pinned layers)
    uint32_t n_batch;                   // 1..8
    uint32_t check_miss;                // 1 = record cold misses if resident gate mass < min_gate_mass
    float    min_gate_mass;
    uint32_t inter_size;                // Parameterized FFN intermediate dim for indirect dispatch X grid
};

struct UniqueMoeLayerParams {
    uint32_t x_byte_offset;
    uint32_t inter_byte_offset;
    uint32_t y_byte_offset;
    uint32_t unique_tasks_byte_offset;
    uint32_t unique_count_byte_offset;
    uint32_t hidden_size;
    uint32_t inter_size;
    uint32_t gate_bytes;
    uint32_t up_bytes;
    uint32_t down_bytes;
    uint32_t gate_type;
    uint32_t up_type;
    uint32_t down_type;
    uint32_t n_batch;
};

struct PrefillMoeExpertDesc {
    uint64_t slot_byte_offset; // 0..8
    uint32_t pair_offset;      // 8..12
    uint32_t pair_count;       // 12..16
};

struct PrefillMoePair {
    uint32_t tok_idx; // 0..4
    float    weight;  // 4..8
};

struct GpuRouterB64Params {
    uint32_t logits_byte_offset;       // [n_batch, 256]
    uint32_t small_descs_byte_offset;  // [256] PrefillMoeExpertDesc (cnt = 1..8)
    uint32_t large_descs_byte_offset;  // [64]  PrefillMoeExpertDesc (cnt = 9..64)
    uint32_t pairs_byte_offset;        // [512] PrefillMoePair
    uint32_t counts_byte_offset;       // [16] uint32 ([0]=small_cnt, [1]=large_cnt, +16/+32 indirect args)
    uint32_t miss_info_byte_offset;    // ClusterMissInfo
    uint32_t layer_idx;                // 0..39
    uint32_t table_base_idx;           // layer_idx * 256
    uint32_t mandatory_k;              // 4..8
    uint32_t n_batch;                  // 1..64
    uint32_t check_miss;               // 0 = full resident, 1 = split-phase resident + miss discovery, 2 = split-phase cold_mask only
    float    min_gate_mass;
    uint32_t cold_mask[8];             // 256-bit mask of newly loaded cold experts (used when check_miss == 2)
    uint32_t inter_size;               // Parameterized FFN intermediate dim for indirect dispatch X grid
};

struct PrefillMoeB64Params {
    uint32_t x_byte_offset;
    uint32_t inter_byte_offset;
    uint32_t y_byte_offset;
    uint32_t small_descs_byte_offset;
    uint32_t large_descs_byte_offset;
    uint32_t pairs_byte_offset;
    uint32_t counts_byte_offset;
    uint32_t hidden_size;
    uint32_t inter_size;
    uint32_t gate_bytes;
    uint32_t up_bytes;
    uint32_t down_bytes;
    uint32_t gate_type;
    uint32_t up_type;
    uint32_t down_type;
    uint32_t n_batch;
};

struct MacroMoeParams {
    uint32_t x_byte_offset;
    uint32_t inter_half_byte_offset;
    uint32_t pair_out_half_byte_offset;
    uint32_t y_byte_offset;
    uint32_t descs_byte_offset;
    uint32_t pairs_byte_offset;
    uint32_t tok_pair_idx_byte_offset;
    uint32_t num_active_experts;
    uint32_t hidden_size;
    uint32_t inter_size;
    uint32_t gate_bytes;
    uint32_t up_bytes;
    uint32_t down_bytes;
    uint32_t gate_type;
    uint32_t up_type;
    uint32_t down_type;
    uint32_t n_batch;
    uint32_t flags; // bit0 = x_is_half_at_x_offset, bit1 = turbo_fp16_acc
};

struct GdnParams {
    uint32_t q_byte_offset;
    uint32_t k_byte_offset;
    uint32_t v_byte_offset;
    uint32_t decay_byte_offset;
    uint32_t beta_byte_offset;
    uint32_t z_byte_offset;
    uint32_t raw_out_byte_offset;
    uint32_t gated_out_byte_offset;
    uint64_t ssm_norm_core_offset;
    uint32_t n_batch;
    uint32_t base_slot;     // s_0 in Z_R
    uint32_t ring_slots;    // R (e.g. 5 or 9)
    uint32_t parent_packed; // 4-bit parent nibble per node t (0xF = committed root s_0, 0xFFFFFFFE = linear)
    uint32_t wy_a_inv_byte_offset; // [n_chunks, 32, 32, 32] f32 (`0` when Chunkwise WY disabled)
    uint32_t wy_w_byte_offset;     // [n_batch, 32, 128] half4
    uint32_t wy_u_byte_offset;     // [n_batch, 32, 128] half4
    uint32_t pad0;
};

struct Int8Group64Head256Metal {
    int8_t qs[256];
    float  scales[4];
};

#define Q4_MAX_CONTEXT_TOKENS 1048576u
#define Q4_MAX_KV_PAGES       (Q4_MAX_CONTEXT_TOKENS / 16u) // 65,536 pages
#define Q4_KV_MISS_WORDS      (Q4_MAX_KV_PAGES / 32u)       // 2,048 u32 words (8 KiB)

struct KvMissInfo {
    Q4_ATOMIC_U32 first_miss_qsa_layer;
    Q4_ATOMIC_U32 gate_skips;
    Q4_ATOMIC_U32 gate_triggers;
    Q4_ATOMIC_U32 pad0;
    Q4_ATOMIC_U32 miss_page_bitmap[Q4_KV_MISS_WORDS];
};

struct QsaGpuPrepParams {
    uint32_t q_full_byte_offset;
    uint32_t k_raw_byte_offset;
    uint32_t v_raw_byte_offset;
    uint32_t idx_q_byte_offset;
    uint32_t idx_k_byte_offset;
    uint32_t q_roped_byte_offset;
    uint32_t gate_out_byte_offset;
    uint32_t sel_idx_byte_offset;
    uint32_t sel_cnt_byte_offset;
    uint32_t idx_scores_byte_offset;
    uint64_t q_norm_core_offset;
    uint64_t k_norm_core_offset;
    uint64_t idx_q_norm_core_offset;
    uint64_t idx_k_norm_core_offset;
    uint64_t anc_masks_packed;
    uint32_t pos_depths_packed;
    uint32_t start_pos;
    uint32_t max_sel;
    uint32_t n_batch;
    uint32_t flags;
    uint32_t trunk_layer_idx;
    uint32_t miss_info_byte_offset;
    uint32_t kv_miss_byte_offset;
    uint32_t max_logical_blocks;
    float    gate_eps;
    float    gate_alpha;
    uint32_t mrope_aux;
};

struct Fa4QsaParams {
    uint32_t q_byte_offset;
    uint32_t gate_byte_offset;
    uint32_t sel_idx_byte_offset;
    uint32_t sel_cnt_byte_offset;
    uint32_t out_byte_offset;
    uint32_t max_sel;
    uint32_t n_batch;
    float    kq_scale_log2;
};

struct PleGpuParams {
    uint32_t res_hc_byte_offset;
    uint32_t ple_key_byte_offset;
    uint32_t ple_val_byte_offset;
    uint32_t norm_c_byte_offset;
    uint64_t norm_key_core_offset;
    uint64_t norm_qry_core_offset;
    uint64_t norm_conv_core_offset;
    uint64_t conv1d_core_offset;
    uint32_t n_batch;
    uint32_t base_slot;
    uint32_t ring_slots;
    uint32_t parent_packed;
};

struct MtpGpuStepParams {
    uint32_t step0_emb_byte_offset;
    uint32_t h_buf_byte_offset;
    uint32_t eh_out_byte_offset;
    uint32_t picked_idx_byte_offset;
    uint64_t enorm_core_offset;
    uint64_t hnorm_core_offset;
    uint64_t shortlist_embd_core_offset;
    uint32_t step_idx;
    uint32_t pad0;
};

struct MtpStepDraftSlot {
    uint32_t top1_tok_id;
    uint32_t top2_tok_id;
    float    top1_logit;
    float    margin;
};

struct MtpArgmaxParams {
    uint32_t logits_byte_offset;
    uint32_t picked_idx_byte_offset;
    uint32_t draft_toks_out_byte_offset;
    uint32_t res_hc_src_byte_offset;
    uint32_t h_buf_dst_byte_offset;
    uint32_t align_pad;
    uint64_t shortlist_ids_core_offset;
    uint32_t n_vocab_shortlist;
    uint32_t step_idx;
};

struct ArgmaxResultSlot {
    uint32_t token_id;
    uint32_t is_full_vocab;
    float    max_logit;
    float    margin;
    float    z_max;
    float    mean_logit;
    float    std_logit;
    uint32_t pad0;
};

struct FullArgmaxParams {
    uint32_t logits_byte_offset;
    uint32_t out_slots_byte_offset;
    uint32_t vocab_size;
    uint32_t n_batch;
    uint32_t is_full_vocab;
    uint32_t logits_row_stride;
};

struct HcCombineParams {
    uint32_t res_hc_byte_offset;
    uint32_t sub_out_byte_offset;
    uint32_t inject_byte_offset;
    uint32_t n_batch;
};

struct GdnConvPrepParams {
    uint32_t qkvz_byte_offset;
    uint32_t ba_byte_offset;
    uint32_t conv_raw_byte_offset;
    uint32_t q_l2_byte_offset;
    uint32_t k_l2_byte_offset;
    uint32_t v_out_byte_offset;
    uint32_t z_out_byte_offset;
    uint32_t decay_out_byte_offset;
    uint32_t beta_out_byte_offset;
    uint32_t align_pad;
    uint64_t conv_w_core_offset;
    uint64_t dt_bias_core_offset;
    uint64_t ssm_a_core_offset;
    uint32_t n_batch;
    uint32_t base_slot;
    uint32_t ring_slots;
    uint32_t parent_packed;
};

struct GpuCopyFloatsParams {
    uint32_t src_byte_offset;
    uint32_t dst_byte_offset;
    uint32_t n_vec4;
    uint32_t pad0;
};

struct HcCombineSnapNormParams {
    uint32_t res_hc_byte_offset;
    uint32_t sub_out_byte_offset;
    uint32_t inject_byte_offset;
    uint32_t snap_dst_byte_offset;
    uint32_t xn_out_byte_offset;
    uint32_t flags;
    uint64_t w_norm_core_offset;
    uint32_t n_batch;
    uint32_t pad0;
};

struct HcDownSiluSplitParams {
    uint64_t w_down_core_offset;
    uint32_t xn_byte_offset;
    uint32_t lo_silu_byte_offset;
    uint32_t inject_byte_offset;
    uint32_t ggml_type;
    uint32_t has_inject;
    uint32_t n_batch;
};

struct HcUpCollapseParams {
    uint64_t w_up_core_offset;
    uint32_t lo_silu_byte_offset;
    uint32_t xn_byte_offset;
    uint32_t mixed_out_byte_offset;
    uint32_t ggml_type;
    uint32_t n_batch;
    uint32_t pad0;
};

struct ShexpGateUpSiluParams {
    uint64_t w_gate_core_offset;
    uint64_t w_up_core_offset;
    uint32_t x_byte_offset;
    uint32_t inter_out_byte_offset;
    uint32_t gate_type;
    uint32_t up_type;
    uint32_t inter_size;
    uint32_t n_batch;
};

struct ShexpDownGatedParams {
    uint64_t w_down_core_offset;
    uint32_t inter_byte_offset;
    uint32_t sh_logit_byte_offset;
    uint32_t y_out_byte_offset;
    uint32_t down_type;
    uint32_t hidden_size;
    uint32_t n_batch;
};

struct HcStreamMeanParams {
    uint32_t res_hc_byte_offset;
    uint32_t dst_byte_offset;
    uint32_t src_tok_start;
    uint32_t n_tok_copy;
    uint32_t dst_tok_start;
    uint32_t feat_idx;
    uint32_t n_feat_layers;
    uint32_t pad0;
};

struct DFlash2RmsNormParams {
    uint64_t w_byte_offset;
    uint32_t src_byte_offset;
    uint32_t dst_byte_offset;
    uint32_t dim;
    uint32_t n_batch;
};

struct DFlash2Conv2TapParams {
    uint64_t base_byte_offset;
    uint32_t src_byte_offset;
    uint32_t dyn_byte_offset;
    uint32_t dst_byte_offset;
    uint32_t side;
    uint32_t n_batch;
    uint32_t pad0;
};

struct DFlash2InjectKvParams {
    uint64_t k_norm_byte_offset;
    uint32_t k_raw_byte_offset;
    uint32_t v_raw_byte_offset;
    uint32_t start_pos;
    uint32_t layer_idx;
    uint32_t n_batch;
    uint32_t pad0;
};

struct DFlash2DraftQkParams {
    uint64_t q_norm_byte_offset;
    uint64_t k_norm_byte_offset;
    uint32_t q_byte_offset;
    uint32_t k_byte_offset;
    uint32_t start_pos;
    uint32_t n_batch;
};

struct DFlash2SwaGqaParams {
    uint32_t q_byte_offset;
    uint32_t k_blk_byte_offset;
    uint32_t v_blk_byte_offset;
    uint32_t out_byte_offset;
    uint32_t pos0;
    uint32_t ctx_len;
    uint32_t layer_idx;
    uint32_t n_batch;
    uint32_t causal;
    uint32_t pad0;
};

struct DFlash2ElemParams {
    uint32_t a_byte_offset;
    uint32_t b_byte_offset;
    uint32_t dst_byte_offset;
    uint32_t stride_floats;
    uint32_t n_batch;
    uint32_t pad0;
};

struct DFlash2TopK16Params {
    uint64_t shortlist_ids_core_offset;
    uint32_t logits_byte_offset;
    uint32_t out_ids_byte_offset;
    uint32_t out_vals_byte_offset;
    uint32_t n_vocab;
    uint32_t n_rows;
    uint32_t use_shortlist;
};

// Compile-time ABI size assertions across Obj-C & Metal 3.1 (must match src/metal_backend.rs)
Q4_STATIC_ASSERT(sizeof(struct QGemmParams)             == 48,   "QGemmParams ABI size mismatch");
Q4_STATIC_ASSERT(sizeof(struct ConvertHalfParams)       == 16,   "ConvertHalfParams ABI size mismatch");
Q4_STATIC_ASSERT(sizeof(struct UniqueMoeTask)           == 48,   "UniqueMoeTask ABI size mismatch");
Q4_STATIC_ASSERT(sizeof(struct ClusterMissInfo)         == 3844, "ClusterMissInfo ABI size mismatch");
Q4_STATIC_ASSERT(sizeof(struct GpuRouterParams)         == 44,   "GpuRouterParams ABI size mismatch");
Q4_STATIC_ASSERT(sizeof(struct UniqueMoeLayerParams)    == 56,   "UniqueMoeLayerParams ABI size mismatch");
Q4_STATIC_ASSERT(sizeof(struct PrefillMoeExpertDesc)    == 16,   "PrefillMoeExpertDesc ABI size mismatch");
Q4_STATIC_ASSERT(sizeof(struct PrefillMoePair)          == 8,    "PrefillMoePair ABI size mismatch");
Q4_STATIC_ASSERT(sizeof(struct GpuRouterB64Params)      == 84,   "GpuRouterB64Params ABI size mismatch");
Q4_STATIC_ASSERT(sizeof(struct PrefillMoeB64Params)     == 64,   "PrefillMoeB64Params ABI size mismatch");
Q4_STATIC_ASSERT(sizeof(struct MacroMoeParams)          == 72,   "MacroMoeParams ABI size mismatch");
Q4_STATIC_ASSERT(sizeof(struct GdnParams)               == 72,   "GdnParams ABI size mismatch");
Q4_STATIC_ASSERT(sizeof(struct Int8Group64Head256Metal) == 272,  "Int8Group64Head256Metal ABI size mismatch");
Q4_STATIC_ASSERT(sizeof(struct KvMissInfo)              == 8208, "KvMissInfo ABI size mismatch");
Q4_STATIC_ASSERT(sizeof(struct QsaGpuPrepParams)        == 128,  "QsaGpuPrepParams ABI size mismatch");
Q4_STATIC_ASSERT(sizeof(struct Fa4QsaParams)            == 32,   "Fa4QsaParams ABI size mismatch");
Q4_STATIC_ASSERT(sizeof(struct PleGpuParams)            == 64,   "PleGpuParams ABI size mismatch");
Q4_STATIC_ASSERT(sizeof(struct MtpGpuStepParams)        == 48,   "MtpGpuStepParams ABI size mismatch");
Q4_STATIC_ASSERT(sizeof(struct MtpStepDraftSlot)        == 16,   "MtpStepDraftSlot ABI size mismatch");
Q4_STATIC_ASSERT(sizeof(struct MtpArgmaxParams)         == 40,   "MtpArgmaxParams ABI size mismatch");
Q4_STATIC_ASSERT(sizeof(struct ArgmaxResultSlot)        == 32,   "ArgmaxResultSlot ABI size mismatch");
Q4_STATIC_ASSERT(sizeof(struct FullArgmaxParams)        == 24,   "FullArgmaxParams ABI size mismatch");
Q4_STATIC_ASSERT(sizeof(struct HcCombineParams)         == 16,   "HcCombineParams ABI size mismatch");
Q4_STATIC_ASSERT(sizeof(struct GdnConvPrepParams)       == 80,   "GdnConvPrepParams ABI size mismatch");
Q4_STATIC_ASSERT(sizeof(struct GpuCopyFloatsParams)     == 16,   "GpuCopyFloatsParams ABI size mismatch");
Q4_STATIC_ASSERT(sizeof(struct HcCombineSnapNormParams) == 40,   "HcCombineSnapNormParams ABI size mismatch");
Q4_STATIC_ASSERT(sizeof(struct HcDownSiluSplitParams)   == 32,   "HcDownSiluSplitParams ABI size mismatch");
Q4_STATIC_ASSERT(sizeof(struct HcUpCollapseParams)      == 32,   "HcUpCollapseParams ABI size mismatch");
Q4_STATIC_ASSERT(sizeof(struct ShexpGateUpSiluParams)   == 40,   "ShexpGateUpSiluParams ABI size mismatch");
Q4_STATIC_ASSERT(sizeof(struct ShexpDownGatedParams)    == 32,   "ShexpDownGatedParams ABI size mismatch");
Q4_STATIC_ASSERT(sizeof(struct HcStreamMeanParams)      == 32,   "HcStreamMeanParams ABI size mismatch");
Q4_STATIC_ASSERT(sizeof(struct DFlash2RmsNormParams)    == 24,   "DFlash2RmsNormParams ABI size mismatch");
Q4_STATIC_ASSERT(sizeof(struct DFlash2Conv2TapParams)   == 32,   "DFlash2Conv2TapParams ABI size mismatch");
Q4_STATIC_ASSERT(sizeof(struct DFlash2InjectKvParams)   == 32,   "DFlash2InjectKvParams ABI size mismatch");
Q4_STATIC_ASSERT(sizeof(struct DFlash2DraftQkParams)    == 32,   "DFlash2DraftQkParams ABI size mismatch");
Q4_STATIC_ASSERT(sizeof(struct DFlash2SwaGqaParams)     == 40,   "DFlash2SwaGqaParams ABI size mismatch");
Q4_STATIC_ASSERT(sizeof(struct DFlash2ElemParams)       == 24,   "DFlash2ElemParams ABI size mismatch");
Q4_STATIC_ASSERT(sizeof(struct DFlash2TopK16Params)     == 32,   "DFlash2TopK16Params ABI size mismatch");

#endif // QWEN4_ABI_H
