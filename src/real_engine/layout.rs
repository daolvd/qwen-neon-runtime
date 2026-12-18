//! Zero-magic-address affine Metal activation arena layouts for Decode, B=64 Prefill,
//! and Super-Chunk Layer-First Macro Prefill.

use crate::gguf::PAGE_SIZE;
use crate::io_cache::KV_MAX_LOGICAL_BLOCKS;
use crate::metal_backend::{
    ArgmaxResultSlot, ClusterMissInfo, KvMissInfo, MtpStepDraftSlot, PrefillMoeExpertDesc,
    PrefillMoePair, SharedMetalArena, UniqueMoeTaskLayout,
};

use super::config::{
    GDN_CONV_DIM, GDN_HEAD_DIM, GDN_V_HEADS, HC_DIM, HC_LOW_RANK, HC_STREAMS, HIDDEN_SIZE,
    IDX_HEAD_DIM, IDX_Q_HEADS, INTER_SIZE, MAX_BATCH, NUM_EXPERTS, NUM_TRUNK_LAYERS,
    PREFILL_MAX_BATCH, QSA_HEAD_DIM, QSA_KV_HEADS, QSA_Q_HEADS, TOP_K_EXPERTS, VOCAB_SIZE,
};

/// ============================================================================
/// B0: Zero-Magic-Address Affine Arena Algebra (`\Phi(B)` Prefix-Sum + Disjoint Union `\sqcup`)
/// ============================================================================
pub const ALIGN_METAL_VEC: usize = 256;
pub const MAX_UNIQUE_MOE_TASKS: usize = 64; // Supports full 8-token x Top-8 worst-case unique fan-out (`0` dropped tasks!)
pub const QSA_MAX_SEL_STRIDE: usize = 4096;
/// Number of lookback `(T, H, W, 0)` rows prepended before `start_pos` inside `pos_thw` buffers
/// so `qwen4_qsa_idx_pool_b4` (`bi >= -8`, `first_p >= start_pos - 11`) always resolves exact 3D M-RoPE.
pub const POS_THW_LOOKBACK: usize = 12;

#[inline]
pub const fn align_up_pow2(x: usize, align: usize) -> usize {
    (x + (align - 1)) & !(align - 1)
}

/// Typed 2D Affine Buffer View `\psi_V(r, c) = base + (r * row_elems + c) * sizeof(T)` inside a `SharedMetalArena`.
pub struct ArenaBuf<T> {
    base: u32,
    rows: u32,
    row_elems: u32,
    _ty: core::marker::PhantomData<T>,
}

impl<T> Clone for ArenaBuf<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for ArenaBuf<T> {}

impl<T> ArenaBuf<T> {
    #[inline]
    pub const fn from_parts(base: u32, rows: u32, row_elems: u32) -> Self {
        Self {
            base,
            rows,
            row_elems,
            _ty: core::marker::PhantomData,
        }
    }

    #[inline]
    pub const fn offset(&self) -> u32 {
        self.base
    }

    #[inline]
    pub const fn rows(&self) -> usize {
        self.rows as usize
    }

    #[inline]
    pub const fn row_elems(&self) -> usize {
        self.row_elems as usize
    }

    #[inline]
    pub const fn elem_count(&self) -> usize {
        (self.rows as usize) * (self.row_elems as usize)
    }

    #[inline]
    pub const fn byte_len(&self) -> usize {
        self.elem_count() * core::mem::size_of::<T>()
    }

    #[inline]
    pub const fn aligned_end(&self) -> usize {
        (self.base as usize) + align_up_pow2(self.byte_len(), ALIGN_METAL_VEC)
    }

    /// Affine row address `\psi_V(r, 0)`.
    #[inline]
    pub fn row_offset(&self, row: usize) -> u32 {
        debug_assert!(
            row < self.rows as usize,
            "ArenaBuf::row_offset OOB: row={} >= rows={}",
            row,
            self.rows
        );
        let byte_delta = row * (self.row_elems as usize) * core::mem::size_of::<T>();
        self.base + (byte_delta as u32)
    }

    /// Functorial row-subview projection `subrows(V, r0, count)`.
    #[inline]
    pub fn subrows(&self, r0: usize, count: usize) -> Self {
        debug_assert!(
            r0 + count <= self.rows as usize,
            "ArenaBuf::subrows OOB: r0={} + count={} > rows={}",
            r0,
            count,
            self.rows
        );
        let byte_delta = r0 * (self.row_elems as usize) * core::mem::size_of::<T>();
        Self::from_parts(
            self.base + (byte_delta as u32),
            count as u32,
            self.row_elems,
        )
    }
}

impl<T: Copy> ArenaBuf<T> {
    #[inline]
    pub fn slice<'a>(&self, arena: &'a SharedMetalArena) -> &'a [T] {
        let total_bytes = self.byte_len();
        debug_assert!((self.base as usize) + total_bytes <= arena.len());
        unsafe {
            core::slice::from_raw_parts(
                arena.as_ptr().add(self.base as usize) as *const T,
                self.elem_count(),
            )
        }
    }

    #[inline]
    pub fn mut_slice<'a>(&self, arena: &'a mut SharedMetalArena) -> &'a mut [T] {
        let total_bytes = self.byte_len();
        debug_assert!((self.base as usize) + total_bytes <= arena.len());
        unsafe {
            core::slice::from_raw_parts_mut(
                arena.as_mut_ptr().add(self.base as usize) as *mut T,
                self.elem_count(),
            )
        }
    }

    #[inline]
    pub fn row_slice<'a>(&self, arena: &'a SharedMetalArena, row: usize) -> &'a [T] {
        let sub = self.subrows(row, 1);
        sub.slice(arena)
    }

    #[inline]
    pub fn row_mut_slice<'a>(&self, arena: &'a mut SharedMetalArena, row: usize) -> &'a mut [T] {
        let sub = self.subrows(row, 1);
        sub.mut_slice(arena)
    }

    #[inline]
    pub fn at(&self, arena: &SharedMetalArena, row: usize) -> T {
        self.row_slice(arena, row)[0]
    }
}

#[derive(Clone, Copy)]
struct ConstBump {
    cursor: usize,
}

impl ConstBump {
    const fn new(start: usize) -> Self {
        Self {
            cursor: align_up_pow2(start, ALIGN_METAL_VEC),
        }
    }

    const fn alloc<T>(&mut self, rows: usize, row_elems: usize) -> ArenaBuf<T> {
        let off = self.cursor;
        let bytes = rows * row_elems * core::mem::size_of::<T>();
        let step = if bytes == 0 {
            ALIGN_METAL_VEC
        } else {
            align_up_pow2(bytes, ALIGN_METAL_VEC)
        };
        self.cursor = off + step;
        ArenaBuf::from_parts(off as u32, rows as u32, row_elems as u32)
    }
}

/// Complete Parametric Activation Arena Layout `\Phi(B)` generated purely by compile-time prefix-sum + disjoint-lifetime union!
#[derive(Clone, Copy)]
pub struct ActLayout {
    pub max_batch: usize,
    // Persistent Trunk & Cross-Layer Buffers
    pub res_hc: ArenaBuf<f32>,
    pub hc_xn: ArenaBuf<f32>,
    pub hc_lo_inj: ArenaBuf<f32>,
    pub hc_lo_silu: ArenaBuf<f32>,
    pub hc_inject: ArenaBuf<f32>,
    pub hc_gate: ArenaBuf<f32>,
    pub cur_2048: ArenaBuf<f32>,
    pub sub_out: ArenaBuf<f32>,
    pub ple_emb: ArenaBuf<f32>,
    pub pos_thw: ArenaBuf<u32>,
    pub cluster_miss_info: ArenaBuf<ClusterMissInfo>,
    pub qsa_kv_miss_info: ArenaBuf<KvMissInfo>,

    // Disjoint Branch 1: GDN Sublayer Scratch
    pub gdn_qkvz: ArenaBuf<f32>,
    pub gdn_ba: ArenaBuf<f32>,
    pub gdn_conv_raw: ArenaBuf<f32>,
    pub gdn_q_l2: ArenaBuf<f32>,
    pub gdn_k_l2: ArenaBuf<f32>,
    pub gdn_v: ArenaBuf<f32>,
    pub gdn_z: ArenaBuf<f32>,
    pub gdn_decay: ArenaBuf<f32>,
    pub gdn_beta: ArenaBuf<f32>,
    pub gdn_raw_out: ArenaBuf<f32>,
    pub gdn_gated_out: ArenaBuf<f32>,
    pub gdn_wy_a_inv: ArenaBuf<f32>,
    pub gdn_wy_w: ArenaBuf<u16>,
    pub gdn_wy_u: ArenaBuf<u16>,

    // Disjoint Branch 2: QSA Sublayer Scratch
    pub qsa_q_full: ArenaBuf<f32>,
    pub qsa_k_raw: ArenaBuf<f32>,
    pub qsa_v_raw: ArenaBuf<f32>,
    pub qsa_idx_q: ArenaBuf<f32>,
    pub qsa_idx_k: ArenaBuf<f32>,
    pub qsa_q_roped: ArenaBuf<f32>,
    pub qsa_gate: ArenaBuf<f32>,
    pub qsa_gated_out: ArenaBuf<f32>,
    pub qsa_sel_cnt: ArenaBuf<u32>,
    pub qsa_sel_idx: ArenaBuf<i32>,
    pub qsa_idx_scores: ArenaBuf<f32>,

    // Disjoint Branch 3: FFN + Shared Expert + Unique-MoE Scratch
    pub router_logits: ArenaBuf<f32>,
    pub shexp_logit: ArenaBuf<f32>,
    pub shexp_gate: ArenaBuf<f32>,
    pub shexp_up: ArenaBuf<f32>,
    pub shexp_inter: ArenaBuf<f32>,
    pub moe_inter: ArenaBuf<f32>,
    pub unique_moe_tasks: ArenaBuf<UniqueMoeTaskLayout>,
    pub unique_moe_count: ArenaBuf<u32>,
    pub prefill_moe_descs: ArenaBuf<PrefillMoeExpertDesc>,
    pub prefill_moe_large_descs: ArenaBuf<PrefillMoeExpertDesc>,
    pub prefill_moe_pairs: ArenaBuf<PrefillMoePair>,
    pub ffn_out: ArenaBuf<f32>,

    // Disjoint Branch 4: Layer-1 PLE Gate/Conv Scratch
    pub ple_key: ArenaBuf<f32>,
    pub ple_val: ArenaBuf<f32>,
    pub ple_norm_c: ArenaBuf<f32>,

    // Native `blk.40` MTP Chaining Workspaces
    pub mtp_step0_emb: ArenaBuf<f32>,
    pub mtp_h_buf: ArenaBuf<f32>,
    pub mtp_eh_in: ArenaBuf<f32>,
    pub mtp_picked_idx: ArenaBuf<u32>,
    pub mtp_draft_toks: ArenaBuf<MtpStepDraftSlot>,
    pub mtp_short_logits: ArenaBuf<f32>,
    pub mtp_adv_h_buf: ArenaBuf<f32>,

    // Argmax (`ArgmaxResultSlot`) + Residual Snapshots + Final Logits
    pub verify_argmax: ArenaBuf<ArgmaxResultSlot>,
    pub h_nextn_snaps: ArenaBuf<f32>,
    pub h_last_committed: ArenaBuf<f32>,
    pub lookahead_res_hc: ArenaBuf<f32>,
    pub layer_entry_res_hc: ArenaBuf<f32>,
    pub logits_out: ArenaBuf<f32>,
    pub total_bytes: usize,
}

pub const fn build_act_layout_ext(
    b: usize,
    max_uniq_moe: usize,
    layer_wise_prefill: bool,
) -> ActLayout {
    let mut p = ConstBump::new(0);
    // Pin `h_last_committed`, `cluster_miss_info`, and `qsa_kv_miss_info` at identical root offsets (`0..`)
    // across BOTH `DECODE_ACT_LAYOUT` (`B=8`) and `PREFILL_ACT_LAYOUT` (`B=64`) (`0` transition copies!):
    let h_last_committed = p.alloc::<f32>(1, HC_DIM);
    let cluster_miss_info = p.alloc::<ClusterMissInfo>(1, 1);
    let qsa_kv_miss_info = p.alloc::<KvMissInfo>(1, 1);

    let res_hc = p.alloc::<f32>(b, HC_DIM);
    let hc_xn = p.alloc::<f32>(b, HC_DIM);
    let hc_lo_inj = p.alloc::<f32>(
        if layer_wise_prefill { 1 } else { b },
        HC_LOW_RANK + HC_STREAMS,
    );
    let hc_lo_silu = p.alloc::<f32>(b, HC_LOW_RANK);
    let hc_inject = p.alloc::<f32>(b, HC_STREAMS);
    let hc_gate = p.alloc::<f32>(if layer_wise_prefill { 1 } else { b }, HC_DIM);
    let cur_2048 = p.alloc::<f32>(b, HIDDEN_SIZE);
    let sub_out = p.alloc::<f32>(b, HIDDEN_SIZE);
    let ple_emb = p.alloc::<f32>(b, HIDDEN_SIZE);
    let pos_thw = p.alloc::<u32>(b + POS_THW_LOOKBACK, 4);

    // Disjoint-lifetime union `\sqcup` across GDN, QSA, FFN+MoE, and Layer-1 PLE internal scratch!
    let union_base = p.cursor;

    let mut b_gdn = ConstBump::new(union_base);
    let gdn_qkvz = b_gdn.alloc::<f32>(b, 12288);
    let gdn_ba = b_gdn.alloc::<f32>(b, 64);
    let gdn_conv_raw = b_gdn.alloc::<f32>(b, GDN_CONV_DIM);
    let gdn_q_l2 = b_gdn.alloc::<f32>(b, HIDDEN_SIZE);
    let gdn_k_l2 = b_gdn.alloc::<f32>(b, HIDDEN_SIZE);
    let gdn_v = b_gdn.alloc::<f32>(b, 4096);
    let gdn_z = b_gdn.alloc::<f32>(b, 4096);
    let gdn_decay = b_gdn.alloc::<f32>(b, GDN_V_HEADS);
    let gdn_beta = b_gdn.alloc::<f32>(b, GDN_V_HEADS);
    let gdn_raw_out = b_gdn.alloc::<f32>(b, 4096);
    let gdn_gated_out = b_gdn.alloc::<f32>(b, 4096);
    // Chunkwise WY (C=32) scratch allocated inside Disjoint Union `b_gdn` slack (< `b_qsa`, 0 extra bytes!)
    let (gdn_wy_a_inv, gdn_wy_w, gdn_wy_u) = if layer_wise_prefill {
        let wy_chunks = (b + 31) / 32;
        (
            b_gdn.alloc::<f32>(wy_chunks * GDN_V_HEADS, 32 * 32),
            b_gdn.alloc::<u16>(b * GDN_V_HEADS, GDN_HEAD_DIM),
            b_gdn.alloc::<u16>(b * GDN_V_HEADS, GDN_HEAD_DIM),
        )
    } else {
        (
            b_gdn.alloc::<f32>(1, 1),
            b_gdn.alloc::<u16>(1, 1),
            b_gdn.alloc::<u16>(1, 1),
        )
    };

    let mut b_qsa = ConstBump::new(union_base);
    let qsa_q_full = b_qsa.alloc::<f32>(b, QSA_Q_HEADS * QSA_HEAD_DIM * 2);
    let qsa_k_raw = b_qsa.alloc::<f32>(b, QSA_KV_HEADS * QSA_HEAD_DIM);
    let qsa_v_raw = b_qsa.alloc::<f32>(b, QSA_KV_HEADS * QSA_HEAD_DIM);
    let qsa_idx_q = b_qsa.alloc::<f32>(b, IDX_Q_HEADS * IDX_HEAD_DIM);
    let qsa_idx_k = b_qsa.alloc::<f32>(b, IDX_HEAD_DIM);
    let qsa_q_roped = b_qsa.alloc::<f32>(b, QSA_Q_HEADS * QSA_HEAD_DIM);
    let qsa_gate = b_qsa.alloc::<f32>(b, QSA_Q_HEADS * QSA_HEAD_DIM);
    let qsa_gated_out = b_qsa.alloc::<f32>(b, QSA_Q_HEADS * QSA_HEAD_DIM);
    let qsa_sel_cnt = b_qsa.alloc::<u32>(b, 1);
    let qsa_sel_idx = b_qsa.alloc::<i32>(b, QSA_MAX_SEL_STRIDE);

    let mut b_ffn = ConstBump::new(union_base);
    let router_logits = b_ffn.alloc::<f32>(b, NUM_EXPERTS);
    let shexp_logit = b_ffn.alloc::<f32>(b, 1);
    let shexp_gate = b_ffn.alloc::<f32>(if layer_wise_prefill { 1 } else { b }, INTER_SIZE);
    let shexp_up = b_ffn.alloc::<f32>(if layer_wise_prefill { 1 } else { b }, INTER_SIZE);
    let shexp_inter = b_ffn.alloc::<f32>(b, INTER_SIZE);
    let moe_inter = b_ffn.alloc::<f32>(
        if layer_wise_prefill {
            b * TOP_K_EXPERTS
        } else {
            max_uniq_moe * b
        },
        INTER_SIZE,
    );
    let unique_moe_tasks =
        b_ffn.alloc::<UniqueMoeTaskLayout>(if layer_wise_prefill { 1 } else { max_uniq_moe }, 1);
    // `[0]`=unique/small cnt, `[1]`=large cnt, `[4..7]` & `[8..11]`=MTLDispatchThreadgroupsIndirectArguments (16 u32s = 64 B, 0 extra bytes inside 256B align!)
    let unique_moe_count = b_ffn.alloc::<u32>(16, 1);
    let prefill_moe_descs =
        b_ffn.alloc::<PrefillMoeExpertDesc>(if layer_wise_prefill { NUM_EXPERTS } else { 1 }, 1);
    let prefill_moe_large_descs =
        b_ffn.alloc::<PrefillMoeExpertDesc>(if layer_wise_prefill { 64 } else { 1 }, 1);
    let prefill_moe_pairs = b_ffn.alloc::<PrefillMoePair>(
        if layer_wise_prefill {
            b * TOP_K_EXPERTS
        } else {
            1
        },
        1,
    );
    let ffn_out = b_ffn.alloc::<f32>(b, HIDDEN_SIZE);

    let mut b_ple = ConstBump::new(union_base);
    let ple_key = b_ple.alloc::<f32>(b, HC_DIM);
    let ple_val = b_ple.alloc::<f32>(b, HIDDEN_SIZE);
    let ple_norm_c = b_ple.alloc::<f32>(b, HC_DIM);

    let mut union_end = b_gdn.cursor;
    if b_qsa.cursor > union_end {
        union_end = b_qsa.cursor;
    }
    if b_ffn.cursor > union_end {
        union_end = b_ffn.cursor;
    }
    if b_ple.cursor > union_end {
        union_end = b_ple.cursor;
    }

    let mut post = ConstBump::new(union_end);
    // `mtp_step0_emb` reserves `b + 1` rows in Decode so `0..b` hold pending KV chunks and row `b` (`MAX_BATCH`) holds `step0_emb`!
    // Layer-wise Prefill never runs MTP steps, so reserving `1` row avoids wasting >6 MiB in `PREFILL_ACT_LAYOUT`.
    let mtp_b = if layer_wise_prefill {
        1
    } else if b >= 8 {
        b + 1
    } else {
        9
    };
    let mtp_step0_emb = post.alloc::<f32>(mtp_b, HIDDEN_SIZE);
    let mtp_h_buf = post.alloc::<f32>(1, HC_DIM);
    let mtp_eh_in = post.alloc::<f32>(mtp_b * HC_STREAMS, 4096);
    let mtp_picked_idx = post.alloc::<u32>(8, 1);
    let mtp_draft_toks = post.alloc::<MtpStepDraftSlot>(8, 1);
    let mtp_short_logits = post.alloc::<f32>(1, 65536);
    let mtp_adv_h_buf = post.alloc::<f32>(mtp_b, HC_DIM);

    let verify_argmax = post.alloc::<ArgmaxResultSlot>(b, 1);
    let h_nextn_snaps = post.alloc::<f32>(b, HC_DIM);
    let lookahead_res_hc = post.alloc::<f32>(b, HC_DIM);
    let layer_entry_res_hc = if layer_wise_prefill {
        post.alloc::<f32>(1, HC_DIM)
    } else {
        post.alloc::<f32>(NUM_TRUNK_LAYERS, b * HC_DIM)
    };
    let logits_out = post.alloc::<f32>(if layer_wise_prefill { 1 } else { b }, VOCAB_SIZE);
    let fixed_end = align_up_pow2(post.cursor, ALIGN_METAL_VEC);
    // Growable tail: placed at fixed_end here, then normalized to shared `ACT_ARENA_SCORES_BASE`
    // so both `DECODE_ACT_LAYOUT` and `PREFILL_ACT_LAYOUT` can resize `act_arena` dynamically (`4K -> 1M`).
    let qsa_idx_scores = ArenaBuf::<f32>::from_parts(fixed_end as u32, b as u32, 1024);
    let total_bytes = align_up_pow2(fixed_end, PAGE_SIZE);

    ActLayout {
        max_batch: b,
        res_hc,
        hc_xn,
        hc_lo_inj,
        hc_lo_silu,
        hc_inject,
        hc_gate,
        cur_2048,
        sub_out,
        ple_emb,
        pos_thw,
        cluster_miss_info,
        qsa_kv_miss_info,
        gdn_qkvz,
        gdn_ba,
        gdn_conv_raw,
        gdn_q_l2,
        gdn_k_l2,
        gdn_v,
        gdn_z,
        gdn_decay,
        gdn_beta,
        gdn_raw_out,
        gdn_gated_out,
        gdn_wy_a_inv,
        gdn_wy_w,
        gdn_wy_u,
        qsa_q_full,
        qsa_k_raw,
        qsa_v_raw,
        qsa_idx_q,
        qsa_idx_k,
        qsa_q_roped,
        qsa_gate,
        qsa_gated_out,
        qsa_sel_cnt,
        qsa_sel_idx,
        qsa_idx_scores,
        router_logits,
        shexp_logit,
        shexp_gate,
        shexp_up,
        shexp_inter,
        moe_inter,
        unique_moe_tasks,
        unique_moe_count,
        prefill_moe_descs,
        prefill_moe_large_descs,
        prefill_moe_pairs,
        ffn_out,
        ple_key,
        ple_val,
        ple_norm_c,
        mtp_step0_emb,
        mtp_h_buf,
        mtp_eh_in,
        mtp_picked_idx,
        mtp_draft_toks,
        mtp_short_logits,
        mtp_adv_h_buf,
        verify_argmax,
        h_nextn_snaps,
        h_last_committed,
        lookahead_res_hc,
        layer_entry_res_hc,
        logits_out,
        total_bytes,
    }
}

pub const fn build_act_layout(b: usize, max_uniq_moe: usize) -> ActLayout {
    build_act_layout_ext(b, max_uniq_moe, false)
}

const DECODE_ACT_RAW: ActLayout = build_act_layout_ext(MAX_BATCH, MAX_UNIQUE_MOE_TASKS, false);
const PREFILL_ACT_RAW: ActLayout =
    build_act_layout_ext(PREFILL_MAX_BATCH, MAX_UNIQUE_MOE_TASKS, true);

/// Shared byte offset where the dynamically growable `qsa_idx_scores` tail begins inside `act_arena`.
/// All fixed buffers in BOTH `DECODE_ACT_LAYOUT` and `PREFILL_ACT_LAYOUT` lie strictly before this offset.
pub const ACT_ARENA_SCORES_BASE: usize =
    if PREFILL_ACT_RAW.qsa_idx_scores.offset() > DECODE_ACT_RAW.qsa_idx_scores.offset() {
        PREFILL_ACT_RAW.qsa_idx_scores.offset() as usize
    } else {
        DECODE_ACT_RAW.qsa_idx_scores.offset() as usize
    };

const fn with_shared_scores_base(mut l: ActLayout, scores_base: usize) -> ActLayout {
    l.qsa_idx_scores = ArenaBuf::from_parts(scores_base as u32, l.max_batch as u32, 1024);
    l.total_bytes = align_up_pow2(scores_base, PAGE_SIZE);
    l
}

pub const DECODE_ACT_LAYOUT: ActLayout =
    with_shared_scores_base(DECODE_ACT_RAW, ACT_ARENA_SCORES_BASE);
pub const PREFILL_ACT_LAYOUT: ActLayout =
    with_shared_scores_base(PREFILL_ACT_RAW, ACT_ARENA_SCORES_BASE);

/// Computes the exact `16 KiB`-aligned `act_arena` byte size needed for `allocated_logical_blocks`
/// (`4K` tok = `1,024` blocks -> `+0.25 MiB`; `128K` = `32,768` -> `+8 MiB`; `1M` = `262,144` -> `+64 MiB`).
#[inline]
pub const fn act_arena_bytes_for_blocks(allocated_logical_blocks: usize) -> usize {
    let blocks = if allocated_logical_blocks < 256 {
        256
    } else {
        allocated_logical_blocks
    };
    align_up_pow2(
        ACT_ARENA_SCORES_BASE + PREFILL_MAX_BATCH * blocks * core::mem::size_of::<f32>(),
        PAGE_SIZE,
    )
}

/// Computes `act_arena` byte size accounting for RAM-scaled Continuous Batching (`cb_max_slots`):
/// - When `cb_max_slots <= MAX_BATCH` (`8`): returns `act_arena_bytes_for_blocks` (`0 B` extra!).
/// - When `cb_max_slots > MAX_BATCH` (`9..=32`): ensures the shared `ACT_ARENA_SCORES_BASE` tail
///   (unused by CB since QSA Lightning Indexer is skipped) can hold `cb_max_slots × VOCAB_SIZE` FP32
///   logits in one single `tile_m16` / `steel32x64` LM Head sweep!
#[inline]
pub const fn act_arena_bytes_for_blocks_and_cb(
    allocated_logical_blocks: usize,
    cb_max_slots: usize,
) -> usize {
    let base = act_arena_bytes_for_blocks(allocated_logical_blocks);
    if cb_max_slots <= MAX_BATCH {
        return base;
    }
    let cb_req = align_up_pow2(
        ACT_ARENA_SCORES_BASE + cb_max_slots * VOCAB_SIZE * core::mem::size_of::<f32>(),
        PAGE_SIZE,
    );
    if cb_req > base {
        cb_req
    } else {
        base
    }
}

/// Legacy default `act_arena` byte size sized for `KV_MAX_LOGICAL_BLOCKS` (`128K`).
pub const ACT_ARENA_TOTAL_BYTES: usize = act_arena_bytes_for_blocks(KV_MAX_LOGICAL_BLOCKS);

/// Dynamic Macro-Batch Prefill Activation Layout (`B = 192..=1024`):
/// - Keeps persistent cross-stage buffers (`res_hc`, `hc_xn`, `cur_2048`, `sub_out`, `ffn_out`, `router_logits`, ...)
///   completely disjoint from sub-batched union scratch (`GDN <= 256`, `QSA <= 64`, `PLE <= 256`, `MoE` FP16 full `B`).
/// - Total size at `B = 1024`: `~140 MiB` (allocated transiently for prefill and dropped immediately before Decode!).
pub(super) enum MacroStagingMode {
    None,
    Zone2ActiveTiled,
    Single(SharedMetalArena),
    Double([SharedMetalArena; 2]),
}

#[derive(Default)]
pub(super) struct MacroStageProf {
    pub(super) gpu_moe_ms: f64,
    pub(super) gpu_hc_attn_ms: f64,
    pub(super) gpu_ple_ms: f64,
    pub(super) gpu_gdn_gemm_ms: f64,
    pub(super) gpu_gdn_rec_ms: f64,
    pub(super) gpu_qsa_gemm_ms: f64,
    pub(super) gpu_qsa_fa4_ms: f64,
    pub(super) gpu_hc_ffn_ms: f64,
    pub(super) gpu_shexp_ms: f64,
    pub(super) cpu_csr_ms: f64,
    pub(super) cpu_warm_seed_ms: f64,
    pub(super) nvme_raw_ms: f64,
}

pub(super) const MAX_MOE_PAIRS_PASS: usize = 16_640; // `~81.25 MiB` scratch (`inter_half + pair_out_half`), fits `M=4096` Top-8 in 2 passes & Top-4 in 1 pass!
pub(super) const MAX_MOE_PASSES: usize = 4;

#[derive(Clone, Copy)]
pub(super) struct MacroMoePassDesc {
    pub(super) descs_byte_offset: u32,
    pub(super) pairs_byte_offset: u32,
    pub(super) tok_pair_idx_byte_offset: u32,
    pub(super) num_work_tiles: u32,
}

#[derive(Clone, Copy)]
pub(super) struct MacroActLayout {
    pub(super) max_batch: usize,
    pub(super) step1_sub: usize,
    pub(super) gdn_sub: usize,
    pub(super) qsa_sub: usize,
    pub(super) ple_sub: usize,
    pub(super) moe_pass_cap: usize,
    pub(super) n_moe_passes_cap: usize,
    pub(super) descs_per_pass_cap: usize,
    // Persistent cross-stage buffers (OUTSIDE disjoint union — scales to `M <= 4,096` in `~212 MiB`!)
    pub(super) cluster_miss_info: ArenaBuf<ClusterMissInfo>,
    pub(super) qsa_kv_miss_info: ArenaBuf<KvMissInfo>,
    pub(super) res_hc: ArenaBuf<f32>,        // [b, HC_DIM]
    pub(super) cur_half: ArenaBuf<u16>, // [b, HIDDEN_SIZE] (`half4` pre-converted for Router + all MoE passes!)
    pub(super) ffn_out: ArenaBuf<f32>,  // [b, HIDDEN_SIZE]
    pub(super) hc_inject: ArenaBuf<f32>, // [b, HC_STREAMS]
    pub(super) ple_emb: ArenaBuf<f32>,  // [b, HIDDEN_SIZE]
    pub(super) router_logits: ArenaBuf<f32>, // [b, NUM_EXPERTS]
    pub(super) pos_thw: ArenaBuf<u32>,  // [b + POS_THW_LOOKBACK, 4] (T, H, W, 0) M-RoPE table
    // Disjoint Union Branch A: Step 1 Sub-Batch (`step1_sub = b.min(1024)` -> `~91 MiB` total!)
    pub(super) hc_xn: ArenaBuf<f32>,        // [step1_sub, HC_DIM]
    pub(super) hc_lo_silu: ArenaBuf<f32>,   // [step1_sub, HC_LOW_RANK]
    pub(super) cur_sub: ArenaBuf<f32>,      // [step1_sub, HIDDEN_SIZE]
    pub(super) cur_half_sub: ArenaBuf<u16>, // [step1_sub, HIDDEN_SIZE]
    pub(super) sub_out: ArenaBuf<f32>,      // [step1_sub, HIDDEN_SIZE]
    pub(super) shexp_logit: ArenaBuf<f32>,  // [step1_sub, 1]
    pub(super) shexp_inter: ArenaBuf<f32>,  // [step1_sub, INTER_SIZE]
    // Nested Disjoint Sub-Union A1: GDN (`gdn_sub = step1_sub.min(256)`)
    pub(super) gdn_qkvz: ArenaBuf<f32>,
    pub(super) gdn_ba: ArenaBuf<f32>,
    pub(super) gdn_conv_raw: ArenaBuf<f32>,
    pub(super) gdn_q_l2: ArenaBuf<f32>,
    pub(super) gdn_k_l2: ArenaBuf<f32>,
    pub(super) gdn_v: ArenaBuf<f32>,
    pub(super) gdn_z: ArenaBuf<f32>,
    pub(super) gdn_decay: ArenaBuf<f32>,
    pub(super) gdn_beta: ArenaBuf<f32>,
    pub(super) gdn_raw_out: ArenaBuf<f32>,
    pub(super) gdn_gated_out: ArenaBuf<f32>,
    pub(super) gdn_wy_a_inv: ArenaBuf<f32>,
    pub(super) gdn_wy_w: ArenaBuf<u16>,
    pub(super) gdn_wy_u: ArenaBuf<u16>,
    // Nested Disjoint Sub-Union A2: QSA (`qsa_sub = step1_sub.min(112)`)
    pub(super) qsa_q_full: ArenaBuf<f32>,
    pub(super) qsa_k_raw: ArenaBuf<f32>,
    pub(super) qsa_v_raw: ArenaBuf<f32>,
    pub(super) qsa_idx_q: ArenaBuf<f32>,
    pub(super) qsa_idx_k: ArenaBuf<f32>,
    pub(super) qsa_q_roped: ArenaBuf<f32>,
    pub(super) qsa_gate: ArenaBuf<f32>,
    pub(super) qsa_gated_out: ArenaBuf<f32>,
    pub(super) qsa_sel_cnt: ArenaBuf<u32>,
    pub(super) qsa_sel_idx: ArenaBuf<i32>,
    pub(super) qsa_idx_scores: ArenaBuf<f32>,
    // Nested Disjoint Sub-Union A3: Layer-1 PLE (`ple_sub = step1_sub.min(256)`)
    pub(super) ple_key: ArenaBuf<f32>,
    pub(super) ple_val: ArenaBuf<f32>,
    pub(super) ple_norm_c: ArenaBuf<f32>,
    // Disjoint Union Branch B: Windowed Multi-Pass Macro MoE (`<= 82 MiB` EVEN AT `M = 4,096`!)
    pub(super) moe_inter_half: ArenaBuf<u16>,
    pub(super) moe_pair_out_half: ArenaBuf<u16>,
    pub(super) moe_descs: ArenaBuf<PrefillMoeExpertDesc>, // [n_moe_passes_cap * descs_per_pass_cap]
    pub(super) moe_pairs: ArenaBuf<PrefillMoePair>,       // [n_moe_passes_cap * moe_pass_cap]
    pub(super) tok_pair_idx: ArenaBuf<i32>,               // [n_moe_passes_cap * b, TOP_K_EXPERTS]
    pub(super) total_bytes: usize,
}

impl MacroActLayout {
    pub(super) fn build(b: usize, allocated_logical_blocks: usize) -> Self {
        let idx_score_blocks = allocated_logical_blocks.max(256);
        let step1_sub = b.min(512); // 8 MiB FP16 `hc_xn` fits 100% inside M3 Pro 24 MiB SLC with 2x fewer loop syncs!
        let gdn_sub = step1_sub.min(256);
        let qsa_sub = step1_sub.min(256); // <= 500 so `512`-slot `idx_raw_k_buf` ring NEVER wraps & cleanly aligns with 128-tok Steel QGEMM!
        let ple_sub = step1_sub.min(256);
        let moe_pass_cap = (b * TOP_K_EXPERTS).min(MAX_MOE_PAIRS_PASS).max(1);
        let n_moe_passes_cap = if b * TOP_K_EXPERTS <= moe_pass_cap {
            1
        } else {
            ((b * TOP_K_EXPERTS) / moe_pass_cap + 2).clamp(2, MAX_MOE_PASSES)
        };
        let descs_per_pass_cap = NUM_EXPERTS + (moe_pass_cap / 128) + 16;

        let mut p = ConstBump::new(0);
        let cluster_miss_info = p.alloc::<ClusterMissInfo>(1, 1);
        let qsa_kv_miss_info = p.alloc::<KvMissInfo>(1, 1);
        let res_hc = p.alloc::<f32>(b, HC_DIM);
        let cur_half = p.alloc::<u16>(b, HIDDEN_SIZE);
        let ffn_out = p.alloc::<f32>(b, HIDDEN_SIZE);
        let hc_inject = p.alloc::<f32>(b, HC_STREAMS);
        let ple_emb = p.alloc::<f32>(b, HIDDEN_SIZE);
        let router_logits = p.alloc::<f32>(b, NUM_EXPERTS);
        let pos_thw = p.alloc::<u32>(b + POS_THW_LOOKBACK, 4);

        let union_base = p.cursor;

        // Branch A: Step 1 sub-batch (`step1_sub <= 1024`)
        let mut b_step1 = ConstBump::new(union_base);
        let hc_xn = b_step1.alloc::<f32>(step1_sub, HC_DIM);
        let hc_lo_silu = b_step1.alloc::<f32>(step1_sub, HC_LOW_RANK);
        let cur_sub = b_step1.alloc::<f32>(step1_sub, HIDDEN_SIZE);
        let cur_half_sub = b_step1.alloc::<u16>(step1_sub, HIDDEN_SIZE);
        let sub_out = b_step1.alloc::<f32>(step1_sub, HIDDEN_SIZE);
        let shexp_logit = b_step1.alloc::<f32>(step1_sub, 1);
        let shexp_inter = b_step1.alloc::<f32>(step1_sub, INTER_SIZE);

        let sublayer_base = b_step1.cursor;

        let mut b_gdn = ConstBump::new(sublayer_base);
        let gdn_qkvz = b_gdn.alloc::<f32>(gdn_sub, 12288);
        let gdn_ba = b_gdn.alloc::<f32>(gdn_sub, 64);
        let gdn_conv_raw = b_gdn.alloc::<f32>(gdn_sub, GDN_CONV_DIM);
        let gdn_q_l2 = b_gdn.alloc::<f32>(gdn_sub, HIDDEN_SIZE);
        let gdn_k_l2 = b_gdn.alloc::<f32>(gdn_sub, HIDDEN_SIZE);
        let gdn_v = b_gdn.alloc::<f32>(gdn_sub, 4096);
        let gdn_z = b_gdn.alloc::<f32>(gdn_sub, 4096);
        let gdn_decay = b_gdn.alloc::<f32>(gdn_sub, GDN_V_HEADS);
        let gdn_beta = b_gdn.alloc::<f32>(gdn_sub, GDN_V_HEADS);
        let gdn_raw_out = b_gdn.alloc::<f32>(gdn_sub, 4096);
        let gdn_gated_out = b_gdn.alloc::<f32>(gdn_sub, 4096);
        let wy_chunks = (gdn_sub + 31) / 32;
        let gdn_wy_a_inv = b_gdn.alloc::<f32>(wy_chunks * GDN_V_HEADS, 32 * 32);
        let gdn_wy_w = b_gdn.alloc::<u16>(gdn_sub * GDN_V_HEADS, GDN_HEAD_DIM);
        let gdn_wy_u = b_gdn.alloc::<u16>(gdn_sub * GDN_V_HEADS, GDN_HEAD_DIM);

        let mut b_qsa = ConstBump::new(sublayer_base);
        let qsa_q_full = b_qsa.alloc::<f32>(qsa_sub, QSA_Q_HEADS * QSA_HEAD_DIM * 2);
        let qsa_k_raw = b_qsa.alloc::<f32>(qsa_sub, QSA_KV_HEADS * QSA_HEAD_DIM);
        let qsa_v_raw = b_qsa.alloc::<f32>(qsa_sub, QSA_KV_HEADS * QSA_HEAD_DIM);
        let qsa_idx_q = b_qsa.alloc::<f32>(qsa_sub, IDX_Q_HEADS * IDX_HEAD_DIM);
        let qsa_idx_k = b_qsa.alloc::<f32>(qsa_sub, IDX_HEAD_DIM);
        let qsa_q_roped = b_qsa.alloc::<f32>(qsa_sub, QSA_Q_HEADS * QSA_HEAD_DIM);
        let qsa_gate = b_qsa.alloc::<f32>(qsa_sub, QSA_Q_HEADS * QSA_HEAD_DIM);
        let qsa_gated_out = b_qsa.alloc::<f32>(qsa_sub, QSA_Q_HEADS * QSA_HEAD_DIM);
        let qsa_sel_cnt = b_qsa.alloc::<u32>(qsa_sub, 1);
        let qsa_sel_idx = b_qsa.alloc::<i32>(qsa_sub, QSA_MAX_SEL_STRIDE);
        let qsa_idx_scores = b_qsa.alloc::<f32>(qsa_sub, idx_score_blocks);

        let mut b_ple = ConstBump::new(sublayer_base);
        let ple_key = b_ple.alloc::<f32>(ple_sub, HC_DIM);
        let ple_val = b_ple.alloc::<f32>(ple_sub, HIDDEN_SIZE);
        let ple_norm_c = b_ple.alloc::<f32>(ple_sub, HC_DIM);

        let step1_end = b_gdn.cursor.max(b_qsa.cursor).max(b_ple.cursor);

        // Branch B: Windowed Multi-Pass Macro MoE (`<= 16,640` pairs/pass -> `<= 82 MiB`!)
        let mut b_moe = ConstBump::new(union_base);
        let moe_inter_half = b_moe.alloc::<u16>(moe_pass_cap, INTER_SIZE);
        let moe_pair_out_half = b_moe.alloc::<u16>(moe_pass_cap, HIDDEN_SIZE);
        let moe_descs =
            b_moe.alloc::<PrefillMoeExpertDesc>(n_moe_passes_cap * descs_per_pass_cap, 1);
        let moe_pairs = b_moe.alloc::<PrefillMoePair>(n_moe_passes_cap * moe_pass_cap, 1);
        let tok_pair_idx = b_moe.alloc::<i32>(n_moe_passes_cap * b, TOP_K_EXPERTS);

        let union_end = step1_end.max(b_moe.cursor);
        let total_bytes = align_up_pow2(union_end, PAGE_SIZE);

        Self {
            max_batch: b,
            step1_sub,
            gdn_sub,
            qsa_sub,
            ple_sub,
            moe_pass_cap,
            n_moe_passes_cap,
            descs_per_pass_cap,
            cluster_miss_info,
            qsa_kv_miss_info,
            res_hc,
            cur_half,
            ffn_out,
            hc_inject,
            ple_emb,
            router_logits,
            pos_thw,
            hc_xn,
            hc_lo_silu,
            cur_sub,
            cur_half_sub,
            sub_out,
            shexp_logit,
            shexp_inter,
            gdn_qkvz,
            gdn_ba,
            gdn_conv_raw,
            gdn_q_l2,
            gdn_k_l2,
            gdn_v,
            gdn_z,
            gdn_decay,
            gdn_beta,
            gdn_raw_out,
            gdn_gated_out,
            gdn_wy_a_inv,
            gdn_wy_w,
            gdn_wy_u,
            qsa_q_full,
            qsa_k_raw,
            qsa_v_raw,
            qsa_idx_q,
            qsa_idx_k,
            qsa_q_roped,
            qsa_gate,
            qsa_gated_out,
            qsa_sel_cnt,
            qsa_sel_idx,
            qsa_idx_scores,
            ple_key,
            ple_val,
            ple_norm_c,
            moe_inter_half,
            moe_pair_out_half,
            moe_descs,
            moe_pairs,
            tok_pair_idx,
            total_bytes,
        }
    }
}

const _: () = {
    assert!(
        DECODE_ACT_LAYOUT.h_last_committed.offset() == 0
            && PREFILL_ACT_LAYOUT.h_last_committed.offset() == 0
    );
    assert!(
        DECODE_ACT_LAYOUT.cluster_miss_info.offset()
            == PREFILL_ACT_LAYOUT.cluster_miss_info.offset()
    );
    assert!(
        DECODE_ACT_LAYOUT.qsa_kv_miss_info.offset() == PREFILL_ACT_LAYOUT.qsa_kv_miss_info.offset()
    );
    assert!(DECODE_ACT_LAYOUT.res_hc.aligned_end() <= DECODE_ACT_LAYOUT.hc_xn.offset() as usize);
    assert!(
        DECODE_ACT_LAYOUT.qsa_kv_miss_info.aligned_end()
            <= DECODE_ACT_LAYOUT.res_hc.offset() as usize
    );
    assert!(DECODE_ACT_LAYOUT.ple_emb.aligned_end() <= DECODE_ACT_LAYOUT.pos_thw.offset() as usize);
    assert!(
        DECODE_ACT_LAYOUT.pos_thw.aligned_end() <= DECODE_ACT_LAYOUT.gdn_qkvz.offset() as usize
    );
    assert!(
        DECODE_ACT_LAYOUT.gdn_gated_out.aligned_end()
            <= DECODE_ACT_LAYOUT.mtp_step0_emb.offset() as usize
    );
    assert!(
        PREFILL_ACT_LAYOUT.gdn_wy_u.aligned_end()
            <= PREFILL_ACT_LAYOUT.mtp_step0_emb.offset() as usize
    );
    assert!(DECODE_ACT_LAYOUT.unique_moe_count.byte_len() >= 64);
    assert!(PREFILL_ACT_LAYOUT.unique_moe_count.byte_len() >= 64);
    assert!(
        DECODE_ACT_LAYOUT.qsa_sel_idx.aligned_end()
            <= DECODE_ACT_LAYOUT.mtp_step0_emb.offset() as usize
    );
    assert!(
        DECODE_ACT_LAYOUT.ffn_out.aligned_end()
            <= DECODE_ACT_LAYOUT.mtp_step0_emb.offset() as usize
    );
    assert!(DECODE_ACT_LAYOUT.logits_out.aligned_end() <= ACT_ARENA_SCORES_BASE);
    assert!(PREFILL_ACT_LAYOUT.logits_out.aligned_end() <= ACT_ARENA_SCORES_BASE);
    assert!(DECODE_ACT_LAYOUT.qsa_idx_scores.offset() as usize == ACT_ARENA_SCORES_BASE);
    assert!(PREFILL_ACT_LAYOUT.qsa_idx_scores.offset() as usize == ACT_ARENA_SCORES_BASE);
    assert!(act_arena_bytes_for_blocks(1024) <= 26 * 1024 * 1024);
    assert!(ACT_ARENA_TOTAL_BYTES <= 34 * 1024 * 1024);
};

/// Symbolic projection of `DECODE_ACT_LAYOUT` (`0` hand-typed byte addresses!).
pub mod act_off {
    use super::DECODE_ACT_LAYOUT as L;
    pub const RES_HC: u32 = L.res_hc.offset();
    pub const HC_XN: u32 = L.hc_xn.offset();
    pub const HC_LO_INJ: u32 = L.hc_lo_inj.offset();
    pub const HC_LO_SILU: u32 = L.hc_lo_silu.offset();
    pub const HC_INJECT: u32 = L.hc_inject.offset();
    pub const HC_GATE: u32 = L.hc_gate.offset();
    pub const CUR_2048: u32 = L.cur_2048.offset();
    pub const SUB_OUT: u32 = L.sub_out.offset();

    pub const GDN_QKVZ: u32 = L.gdn_qkvz.offset();
    pub const GDN_BA: u32 = L.gdn_ba.offset();
    pub const GDN_CONV_RAW: u32 = L.gdn_conv_raw.offset();
    pub const GDN_Q_L2: u32 = L.gdn_q_l2.offset();
    pub const GDN_K_L2: u32 = L.gdn_k_l2.offset();
    pub const GDN_V: u32 = L.gdn_v.offset();
    pub const GDN_Z: u32 = L.gdn_z.offset();
    pub const GDN_DECAY: u32 = L.gdn_decay.offset();
    pub const GDN_BETA: u32 = L.gdn_beta.offset();
    pub const GDN_RAW_OUT: u32 = L.gdn_raw_out.offset();
    pub const GDN_GATED_OUT: u32 = L.gdn_gated_out.offset();

    pub const QSA_Q_FULL: u32 = L.qsa_q_full.offset();
    pub const QSA_K_RAW: u32 = L.qsa_k_raw.offset();
    pub const QSA_V_RAW: u32 = L.qsa_v_raw.offset();
    pub const QSA_IDX_Q: u32 = L.qsa_idx_q.offset();
    pub const QSA_IDX_K: u32 = L.qsa_idx_k.offset();
    pub const QSA_Q_ROPED: u32 = L.qsa_q_roped.offset();
    pub const QSA_GATE: u32 = L.qsa_gate.offset();
    pub const QSA_GATED_OUT: u32 = L.qsa_gated_out.offset();
    pub const QSA_SEL_CNT: u32 = L.qsa_sel_cnt.offset();
    pub const QSA_SEL_IDX: u32 = L.qsa_sel_idx.offset();
    pub const QSA_IDX_SCORES: u32 = L.qsa_idx_scores.offset();
    pub const QSA_KV_MISS_INFO: u32 = L.qsa_kv_miss_info.offset();

    pub const ROUTER_LOGITS: u32 = L.router_logits.offset();
    pub const SHEXP_LOGIT: u32 = L.shexp_logit.offset();
    pub const SHEXP_GATE: u32 = L.shexp_gate.offset();
    pub const SHEXP_UP: u32 = L.shexp_up.offset();
    pub const SHEXP_INTER: u32 = L.shexp_inter.offset();
    pub const MOE_INTER: u32 = L.moe_inter.offset();
    pub const UNIQUE_MOE_TASKS: u32 = L.unique_moe_tasks.offset();
    pub const UNIQUE_MOE_COUNT: u32 = L.unique_moe_count.offset();
    pub const CLUSTER_MISS_INFO: u32 = L.cluster_miss_info.offset();
    pub const FFN_OUT: u32 = L.ffn_out.offset();

    pub const PLE_EMB: u32 = L.ple_emb.offset();
    pub const PLE_KEY: u32 = L.ple_key.offset();
    pub const PLE_VAL: u32 = L.ple_val.offset();
    pub const PLE_NORM_C: u32 = L.ple_norm_c.offset();

    pub const MTP_STEP0_EMB: u32 = L.mtp_step0_emb.offset();
    pub const MTP_H_BUF: u32 = L.mtp_h_buf.offset();
    pub const MTP_EH_IN: u32 = L.mtp_eh_in.offset();
    pub const MTP_PICKED_IDX: u32 = L.mtp_picked_idx.offset();
    pub const MTP_DRAFT_TOKS: u32 = L.mtp_draft_toks.offset();
    pub const MTP_SHORT_LOGITS: u32 = L.mtp_short_logits.offset();
    pub const MTP_ADV_H_BUF: u32 = L.mtp_adv_h_buf.offset();

    pub const VERIFY_ARGMAX_IDS: u32 = L.verify_argmax.offset();
    pub const H_NEXTN_SNAPS: u32 = L.h_nextn_snaps.offset();
    pub const H_LAST_COMMITTED: u32 = L.h_last_committed.offset();
    pub const LOOKAHEAD_RES_HC: u32 = L.lookahead_res_hc.offset();
    pub const LAYER_ENTRY_RES_HC: u32 = L.layer_entry_res_hc.offset();
    pub const LOGITS_OUT: u32 = L.logits_out.offset();
    pub const TOTAL_ACT_BYTES: usize = super::ACT_ARENA_TOTAL_BYTES;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_wy_and_indirect_moe_zero_ram_overhead() {
        // Verify Decode GDN dummy alloc stays smaller than QSA branch and never inflates Decode layout.
        assert!(
            DECODE_ACT_LAYOUT.gdn_wy_u.aligned_end()
                <= DECODE_ACT_LAYOUT.mtp_step0_emb.offset() as usize
        );
        // Verify Prefill B64 Chunkwise WY buffers fit strictly inside Disjoint Union before `mtp_step0_emb`.
        assert!(
            PREFILL_ACT_LAYOUT.gdn_wy_u.aligned_end()
                <= PREFILL_ACT_LAYOUT.mtp_step0_emb.offset() as usize
        );
        assert!(act_arena_bytes_for_blocks(1024) <= 26 * 1024 * 1024);
        assert!(ACT_ARENA_TOTAL_BYTES <= 34 * 1024 * 1024);

        // Verify unique_moe_count slots reserve 64 B for indirect dispatch args.
        assert!(DECODE_ACT_LAYOUT.unique_moe_count.byte_len() >= 64);
        assert!(PREFILL_ACT_LAYOUT.unique_moe_count.byte_len() >= 64);

        // Verify MacroActLayout scales cleanly with dynamic allocated_logical_blocks (`4K -> 1M`).
        let ml_4k = MacroActLayout::build(256, 1024);
        let ml_128k = MacroActLayout::build(256, KV_MAX_LOGICAL_BLOCKS);
        assert!(ml_4k.total_bytes < ml_128k.total_bytes);
        assert!(ml_4k.gdn_wy_u.aligned_end() <= ml_4k.total_bytes);

        // Verify MacroActLayout::build(1024, KV_MAX_LOGICAL_BLOCKS) fits WY buffers cleanly.
        let ml = MacroActLayout::build(1024, KV_MAX_LOGICAL_BLOCKS);
        assert!(ml.gdn_wy_u.aligned_end() <= ml.qsa_idx_scores.aligned_end());
        assert!(ml.gdn_wy_u.aligned_end() <= ml.total_bytes);
    }
}
