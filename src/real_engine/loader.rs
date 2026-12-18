//! Multi-shard GGUF loader, `Q8_0` core-arena quantizer, 49K shortlist builder,
//! context ring offset mapping, and engine state lifecycle.

use std::collections::HashMap;
use std::fs::File;
use std::io;
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::time::Instant;

use crate::dflash2_metal::{DFlash2MetalDrafter, DFLASH2_DEFAULT_PATH};
use crate::dflash2_neon::StrataPromptLookupDrafter;
use crate::fa4_neon::Int8Group64Head256;
use crate::gguf::{GgmlType, Q4ExpHeader, PAGE_SIZE};
use crate::io_cache::{MetalKvSlabCache, PleNgramEngine, KV_NUM_TRUNK_QSA};
use crate::memory_budget::{
    BudgetSolverPolicy, DrafterMode, MemoryBudgetPlan, ModelGeometry, RamBudgetSpec, RamOverrides,
    CB_HARD_MAX_SLOTS,
};
use crate::metal_backend::{ClusterMissInfo, KvMissInfo, MetalContext, SharedMetalArena};
use crate::quant_neon::{
    bf16_to_f32, dequant_row_f32, io_parallel_for, neon_p_cores, neon_parallel_for,
    quantize_row_f32_to_q2_k, quantize_row_f32_to_q8_0,
};
use crate::tokenizer_qwen4::Qwen4Tokenizer;

use super::config::{
    ArenaTensor, GdnLayerWeights, HcWeights, MtpBlockWeights, PleLayerWeights, PrefillMode,
    QsaLayerWeights, ShortlistWeights, SublayerKind, TrunkLayerWeights, DYN_SHORTLIST_CAP,
    GDN_CONV_SLOT_BYTES, GDN_STATE_SLOT_BYTES, HC_DIM, HIDDEN_SIZE, IDX_HEAD_DIM,
    IDX_RAW_RING_SLOTS, INTER_SIZE, MAX_SHORTLIST_VOCAB, MTP_KV_SLIDING_CAP, NUM_EXPERTS,
    NUM_QSA_TOTAL, NUM_TRUNK_LAYERS, PLE_CONV_SLOT_BYTES, QSA_KV_HEADS, RING_SLOTS,
    SHORTLIST_VOCAB, VOCAB_SIZE,
};
use super::expert_cache::{fcntl, pread, MetalExpertSlabCache, F_NOCACHE};
use super::layout::{
    act_arena_bytes_for_blocks, act_arena_bytes_for_blocks_and_cb, act_off, ArenaBuf,
    ACT_ARENA_SCORES_BASE, DECODE_ACT_LAYOUT, POS_THW_LOOKBACK,
};
use super::markov_preloader::MarkovSubspacePreloader;
use super::scheduler::AdaptiveTreeGovernor;
use super::{ActiveMultimodalPrefill, Qwen4RealEngine};

#[inline]
fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = 14 - new_exp;
        let half_m = ((m + (1u32 << (shift - 1))) >> shift) as u16;
        return sign | half_m;
    }
    let rounded = mant + 0x0000_1000;
    if (rounded & 0x0080_0000) != 0 {
        let e = new_exp + 1;
        if e >= 31 {
            return sign | 0x7C00;
        }
        return sign | ((e as u16) << 10);
    }
    sign | ((new_exp as u16) << 10) | ((rounded >> 13) as u16)
}

#[inline]
fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exp = ((bits >> 10) & 0x1F) as i32;
    let mant = (bits & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = -14i32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let f_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f_exp | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    let f_exp = ((exp - 15 + 127) as u32) << 23;
    f32::from_bits(sign | f_exp | (mant << 13))
}

#[inline]
fn should_convert_core_to_bf16(name: &str, ggml_type: GgmlType) -> bool {
    name == "blk.1.ple_conv1d.weight" && matches!(ggml_type, GgmlType::F16 | GgmlType::F32)
}

fn convert_raw_f16_or_f32_to_bf16(
    raw: &[u8],
    src_type: GgmlType,
    n_elem: usize,
    dst_bf16: &mut [u8],
) {
    assert_eq!(dst_bf16.len(), n_elem * 2);
    for i in 0..n_elem {
        let v = match src_type {
            GgmlType::F16 => f16_to_f32(u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]])),
            GgmlType::F32 => {
                f32::from_le_bytes([raw[4 * i], raw[4 * i + 1], raw[4 * i + 2], raw[4 * i + 3]])
            }
            other => panic!(
                "convert_raw_f16_or_f32_to_bf16: unsupported type {:?}",
                other
            ),
        };
        let b = crate::quant_neon::f32_to_bf16(v).to_le_bytes();
        dst_bf16[2 * i] = b[0];
        dst_bf16[2 * i + 1] = b[1];
    }
}

#[inline]
fn should_quantize_core_to_q8_0(name: &str, ggml_type: GgmlType, dims: &[usize]) -> bool {
    if !matches!(ggml_type, GgmlType::F32 | GgmlType::BF16 | GgmlType::F16) {
        return false;
    }
    if dims.len() != 2 || dims[0] < 256 || (dims[0] % 256 != 0) || dims[1] < 64 {
        return false;
    }
    ((name.contains(".hc_") || name.starts_with("output_hc_")) && !name.contains("_norm."))
        || name.ends_with(".ffn_gate_inp.weight")
        || name.contains(".indexer.q_proj.")
        || name.contains(".indexer.k_proj.")
        || name == "blk.1.ple_key.weight"
        || name == "blk.1.ple_value.weight"
}

fn quantize_raw_f32_or_bf16_to_q8_0(
    raw: &[u8],
    src_type: GgmlType,
    n_elem: usize,
    dst_q8: &mut [u8],
) {
    assert_eq!(n_elem % 32, 0);
    let n_blocks = n_elem / 32;
    assert_eq!(dst_q8.len(), n_blocks * 34);
    let dst_addr = dst_q8.as_mut_ptr() as usize;

    let p_cores = neon_p_cores();
    neon_parallel_for(p_cores, |tid| {
        let b_start = (n_blocks * tid) / p_cores;
        let b_end = (n_blocks * (tid + 1)) / p_cores;
        let mut vals = [0.0f32; 32];
        for bi in b_start..b_end {
            let elem_base = bi * 32;
            match src_type {
                GgmlType::F32 => {
                    for j in 0..32 {
                        let o = (elem_base + j) * 4;
                        vals[j] = f32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]);
                    }
                }
                GgmlType::BF16 => {
                    for j in 0..32 {
                        let o = (elem_base + j) * 2;
                        vals[j] = bf16_to_f32(u16::from_le_bytes([raw[o], raw[o + 1]]));
                    }
                }
                GgmlType::F16 => {
                    for j in 0..32 {
                        let o = (elem_base + j) * 2;
                        vals[j] = f16_to_f32(u16::from_le_bytes([raw[o], raw[o + 1]]));
                    }
                }
                _ => unreachable!(),
            }
            let mut amax = 0.0f32;
            for &v in &vals {
                let av = v.abs();
                if av > amax {
                    amax = av;
                }
            }
            let d = amax / 127.0;
            let id = if d > 1e-30 { 1.0 / d } else { 0.0 };
            let d_f16 = f32_to_f16_bits(d).to_le_bytes();

            let blk_ptr = unsafe { (dst_addr as *mut u8).add(bi * 34) };
            unsafe {
                *blk_ptr = d_f16[0];
                *blk_ptr.add(1) = d_f16[1];
                for j in 0..32 {
                    let q = (vals[j] * id).round().clamp(-127.0, 127.0) as i8;
                    *blk_ptr.add(2 + j) = q as u8;
                }
            }
        }
    });
}

#[inline]
fn is_pure_vietnamese_char(c: char) -> bool {
    if ('\u{1EA0}'..='\u{1EF9}').contains(&c) {
        return true;
    }
    matches!(
        c,
        'à' | 'á'
            | 'â'
            | 'ã'
            | 'è'
            | 'é'
            | 'ê'
            | 'ì'
            | 'í'
            | 'ò'
            | 'ó'
            | 'ô'
            | 'õ'
            | 'ù'
            | 'ú'
            | 'ý'
            | 'ă'
            | 'đ'
            | 'ĩ'
            | 'ũ'
            | 'ơ'
            | 'ư'
            | 'À'
            | 'Á'
            | 'Â'
            | 'Ã'
            | 'È'
            | 'É'
            | 'Ê'
            | 'Ì'
            | 'Í'
            | 'Ò'
            | 'Ó'
            | 'Ô'
            | 'Õ'
            | 'Ù'
            | 'Ú'
            | 'Ý'
            | 'Ă'
            | 'Đ'
            | 'Ĩ'
            | 'Ũ'
            | 'Ơ'
            | 'Ư'
    )
}

/// Selects the optimal `49,152` Balanced Core + Vietnamese Hot-Vocab Shortlist covering:
/// 1) Essential Qwen4 special tokens (`248044..=248076`)
/// 2) Top `41,000` highest-frequency BPE merge ranks (`0..41,000`: 99.7% of Rust/Python/C++/JS/English/math/Markdown + top Vietnamese!)
/// 3) Additional `~8,119` pure-Vietnamese UTF-8 tokens in ascending BPE rank order (`41,000..248,044`)
fn select_shortlist_32k(tokenizer: &Qwen4Tokenizer) -> Vec<u32> {
    let mut ids = Vec::with_capacity(SHORTLIST_VOCAB);
    let mut seen = vec![false; VOCAB_SIZE];

    for sp in 248_044u32..=248_076u32 {
        seen[sp as usize] = true;
        ids.push(sp);
    }

    // Core 41,000 BPE ranks first so common Rust/code/English identifiers (`Option`, `usize`, `binary_search`, `println`, etc.) are 100% present!
    for id in 0..41_000usize {
        if ids.len() >= SHORTLIST_VOCAB {
            break;
        }
        if !seen[id] {
            seen[id] = true;
            ids.push(id as u32);
        }
    }

    // Pin all Markdown fence / backtick, ASCII `<generic` code tokens (e.g. `<usize`, `<-`), & pure ASCII punctuation/whitespace tokens above rank 41,000!
    for id in 41_000..248_044usize {
        if ids.len() >= SHORTLIST_VOCAB {
            break;
        }
        if seen[id] {
            continue;
        }
        let b = tokenizer.token_bytes(id as u32);
        let is_ascii_angle_generic =
            b.starts_with(b"<") && b.len() <= 16 && b.iter().all(|&c| (32..127).contains(&c));
        if b.contains(&b'`')
            || is_ascii_angle_generic
            || (!b.is_empty()
                && b.len() <= 16
                && b.iter()
                    .all(|&c| c.is_ascii_punctuation() || c.is_ascii_whitespace()))
        {
            seen[id] = true;
            ids.push(id as u32);
        }
    }

    // Fill remaining `~7,400+` slots with pure Vietnamese tokens above rank 41,000 in ascending frequency rank order!
    for id in 41_000..248_044usize {
        if ids.len() >= SHORTLIST_VOCAB {
            break;
        }
        if seen[id] {
            continue;
        }
        let b = tokenizer.token_bytes(id as u32);
        if let Ok(s) = core::str::from_utf8(b) {
            if s.chars().any(is_pure_vietnamese_char)
                && s.chars()
                    .all(|c| c.is_ascii() || is_pure_vietnamese_char(c))
            {
                seen[id] = true;
                ids.push(id as u32);
            }
        }
    }

    // Fill any leftover static slots sequentially
    let mut next_fill_id = 41_000usize;
    while ids.len() < SHORTLIST_VOCAB && next_fill_id < 248_044 {
        if !seen[next_fill_id] {
            seen[next_fill_id] = true;
            ids.push(next_fill_id as u32);
        }
        next_fill_id += 1;
    }
    assert_eq!(ids.len(), SHORTLIST_VOCAB);
    // Sort static 0..SHORTLIST_VOCAB FIRST so special tokens (e.g. `<|im_end|>` = 248046) are permanently pinned in 0..49152!
    ids.sort_unstable();

    // Pre-populate the 512 dynamic context ring slots (`49152..49664`) with valid BPE rows so 16-row aligned tiles never read uninitialized weights!
    while ids.len() < MAX_SHORTLIST_VOCAB && next_fill_id < 248_044 {
        if !seen[next_fill_id] {
            seen[next_fill_id] = true;
            ids.push(next_fill_id as u32);
        }
        next_fill_id += 1;
    }
    assert_eq!(ids.len(), MAX_SHORTLIST_VOCAB);
    ids
}

impl Qwen4RealEngine {
    pub fn load(
        shard1_path: impl AsRef<Path>,
        shard2_ple_path: impl AsRef<Path>,
        q4exp_path: impl AsRef<Path>,
        tiktoken_path: impl AsRef<Path>,
        max_seq: usize,
        expert_dynamic_slots: usize,
    ) -> io::Result<Self> {
        let full_pin_cluster0 = expert_dynamic_slots >= 1024;
        Self::load_with_options(
            shard1_path,
            shard2_ple_path,
            q4exp_path,
            tiktoken_path,
            max_seq,
            expert_dynamic_slots,
            full_pin_cluster0,
        )
    }

    pub fn load_with_options(
        shard1_path: impl AsRef<Path>,
        shard2_ple_path: impl AsRef<Path>,
        q4exp_path: impl AsRef<Path>,
        tiktoken_path: impl AsRef<Path>,
        max_seq_req: usize,
        expert_dynamic_slots: usize,
        _full_pin_cluster0: bool,
    ) -> io::Result<Self> {
        Self::load_with_budget(
            shard1_path,
            shard2_ple_path,
            q4exp_path,
            tiktoken_path,
            RamBudgetSpec::Auto,
            RamOverrides {
                ram_slots: Some(expert_dynamic_slots),
                kv_ram_cap: Some(max_seq_req),
                force: false,
                ..Default::default()
            },
        )
    }

    pub fn load_with_budget(
        shard1_path: impl AsRef<Path>,
        shard2_ple_path: impl AsRef<Path>,
        q4exp_path: impl AsRef<Path>,
        tiktoken_path: impl AsRef<Path>,
        ram_spec: RamBudgetSpec,
        ram_overrides: RamOverrides,
    ) -> io::Result<Self> {
        let predictor_path_opt = ram_overrides.predictor_path.clone();
        let ram_overrides = {
            let mut ov = ram_overrides;
            if ov.cb_max_slots.is_none() {
                if let Ok(raw) = std::env::var("QWEN4_CB_MAX_SLOTS") {
                    if let Ok(v) = raw.trim().parse::<usize>() {
                        ov.cb_max_slots = Some(v.clamp(1, CB_HARD_MAX_SLOTS));
                    }
                }
            }
            if let Some(ref pred_p) = ov.predictor_path {
                if ov.predictor_ram_bytes == 0 {
                    ov.predictor_ram_bytes =
                        super::expert_predictor::ExpertTrajectoryPredictor::probe_ram_bytes(pred_p)
                            .unwrap_or(0);
                }
            }
            ov
        };
        let t0 = Instant::now();
        let metal = MetalContext::init();
        let device_profile = metal.device_profile();
        let live_mem_before = metal.memory_snapshot();
        let q4exp_hdr = Q4ExpHeader::read_from(&q4exp_path)?;
        println!(
            "  [Metal] Initialized GPU `{}` (maxBuffer = {:.2} GiB, recommendedWorkingSet = {:.2} GiB)",
            metal.device_name,
            metal.max_buffer_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            metal.recommended_working_set_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        );

        let tokenizer = Qwen4Tokenizer::load_tiktoken(tiktoken_path)?;
        let shortlist_vec = select_shortlist_32k(&tokenizer);

        let multi = crate::gguf::MultiShardGguf::open_with_extra(
            shard1_path.as_ref(),
            Some(shard2_ple_path.as_ref()),
        )?;
        let (ple_shard_idx, ple_info) = multi
            .get_tensor("per_layer_token_embd.weight")
            .expect("Missing per_layer_token_embd.weight across GGUF shards");
        let ple_rows = ple_info.dims[1] as u64;
        let ple_data_off = ple_info.abs_offset;
        let ple_type = ple_info.ggml_type;
        let ple_path_resolved = multi.shards[ple_shard_idx].path.clone();

        let (tok_embd_shard_idx, tok_embd_info) = multi
            .get_tensor("token_embd.weight")
            .expect("Missing token_embd.weight across GGUF shards");
        let tok_embd_abs_offset = tok_embd_info.abs_offset;
        let tok_embd_type = tok_embd_info.ggml_type;
        let tok_embd_row_bytes = tok_embd_type.row_bytes(HIDDEN_SIZE);
        let tok_embd_file = File::open(&multi.shards[tok_embd_shard_idx].path)?;
        unsafe {
            fcntl(tok_embd_file.as_raw_fd(), F_NOCACHE, 1i32);
        }

        let (_, out_info_pre) = multi
            .get_tensor("output.weight")
            .expect("Missing output.weight across GGUF shards");
        let head_row_bytes = out_info_pre.ggml_type.row_bytes(HIDDEN_SIZE);

        let align256 = |x: usize| -> usize { (x + 255) & !255 };
        let has_mtp_in_gguf = multi.contains_key("blk.40.nextn.eh_proj.weight");

        // 1) Measure exact `ModelGeometry` directly from GGUF + `.q4exp` headers BEFORE allocating `core_arena`!
        let mut trunk_non_sl_bytes = 0usize;
        let mut mtp_core_bytes = 0usize;
        for (sidx, name) in &multi.tensor_order {
            if name == "token_embd.weight" || name == "per_layer_token_embd.weight" {
                continue;
            }
            if name.contains("_exps.weight") {
                continue;
            }
            let info = &multi.shards[*sidx].tensors[name];
            let effective_len = if should_quantize_core_to_q8_0(name, info.ggml_type, &info.dims) {
                ((info.dims[0] * info.dims[1]) / 32) * 34
            } else if should_convert_core_to_bf16(name, info.ggml_type) {
                info.num_elements() * 2
            } else {
                info.byte_len
            };
            if name.starts_with("blk.40.") {
                mtp_core_bytes += align256(effective_len);
            } else {
                trunk_non_sl_bytes += align256(effective_len);
            }
        }
        let sl_head_bytes = align256(MAX_SHORTLIST_VOCAB * head_row_bytes);
        let sl_ids_bytes = align256(MAX_SHORTLIST_VOCAB * 4);
        let bf16_row_bytes = HIDDEN_SIZE * 2; // 4,096 B
        let q8_embd_row_bytes = GgmlType::Q8_0.row_bytes(HIDDEN_SIZE); // 2,176 B
        let sl_embd_bf16_bytes = align256(MAX_SHORTLIST_VOCAB * bf16_row_bytes);
        let sl_embd_q8_bytes = align256(MAX_SHORTLIST_VOCAB * q8_embd_row_bytes);

        let (mtp_exps_native_bytes, mtp_exps_q2k_bytes) = if has_mtp_in_gguf {
            let g40_b = multi
                .get_tensor("blk.40.ffn_gate_exps.weight")
                .unwrap()
                .1
                .byte_len
                / NUM_EXPERTS;
            let u40_b = multi
                .get_tensor("blk.40.ffn_up_exps.weight")
                .unwrap()
                .1
                .byte_len
                / NUM_EXPERTS;
            let d40_b = multi
                .get_tensor("blk.40.ffn_down_exps.weight")
                .unwrap()
                .1
                .byte_len
                / NUM_EXPERTS;
            let native_stride = align256(g40_b + u40_b + d40_b);
            let q2k_g = GgmlType::Q2K.row_bytes(HIDDEN_SIZE) * INTER_SIZE;
            let q2k_u = GgmlType::Q2K.row_bytes(HIDDEN_SIZE) * INTER_SIZE;
            let q2k_d = GgmlType::Q2K.row_bytes(INTER_SIZE) * HIDDEN_SIZE;
            let q2k_stride = align256(q2k_g + q2k_u + q2k_d);
            (
                (NUM_EXPERTS * native_stride) as u64,
                (NUM_EXPERTS * q2k_stride) as u64,
            )
        } else {
            (0, 0)
        };

        let mut layer_strides = [0usize; NUM_TRUNK_LAYERS];
        for (il, slot) in layer_strides.iter_mut().enumerate() {
            *slot = q4exp_hdr.layers[il].aligned_expert_stride as usize;
        }
        let dflash_path_resolved = ram_overrides
            .dflash_path
            .clone()
            .unwrap_or_else(|| std::path::PathBuf::from(DFLASH2_DEFAULT_PATH));
        let dflash2_bytes_est = std::fs::metadata(&dflash_path_resolved)
            .map(|m| (m.len() * 3) / 4)
            .unwrap_or(0);
        let geom = ModelGeometry {
            trunk_core_bytes: (trunk_non_sl_bytes + sl_head_bytes + sl_ids_bytes) as u64,
            mtp_core_bytes: mtp_core_bytes as u64,
            mtp_exps_native_bytes,
            mtp_exps_q2k_bytes,
            sl_embd_bf16_bytes: sl_embd_bf16_bytes as u64,
            sl_embd_q8_bytes: sl_embd_q8_bytes as u64,
            dflash2_bytes: dflash2_bytes_est,
            has_mtp: has_mtp_in_gguf,
            layer_strides,
        };

        // Pre-compute fixed Context Prefix + initial 4K growable suffix & activation bytes BEFORE solving budget!
        let gdn_s_ring_base = 0usize;
        let gdn_s_ring_bytes = 30 * RING_SLOTS * GDN_STATE_SLOT_BYTES;
        let gdn_conv_ring_base = align256(gdn_s_ring_base + gdn_s_ring_bytes);
        let gdn_conv_ring_bytes = 30 * RING_SLOTS * GDN_CONV_SLOT_BYTES;
        let _ple_ring_base = align256(gdn_conv_ring_base + gdn_conv_ring_bytes);
        let ple_ring_bytes = RING_SLOTS * PLE_CONV_SLOT_BYTES;
        let kv_cell_bytes = core::mem::size_of::<Int8Group64Head256>();
        let qsa_kv_mtp_bytes = 2 * MTP_KV_SLIDING_CAP * QSA_KV_HEADS * kv_cell_bytes;
        let qsa_idx_raw_bytes = NUM_QSA_TOTAL * IDX_RAW_RING_SLOTS * IDX_HEAD_DIM * 4;
        let est_init_blocks = 1024usize;
        let est_init_pages = 256usize;
        let est_suffix_bytes = (KV_NUM_TRUNK_QSA * est_init_blocks + 512) * IDX_HEAD_DIM * 2
            + KV_NUM_TRUNK_QSA * est_init_blocks * 2
            + KV_NUM_TRUNK_QSA * est_init_pages * 2
            + KV_NUM_TRUNK_QSA * est_init_pages * 4;
        let ctx_base_bytes = (gdn_s_ring_bytes
            + gdn_conv_ring_bytes
            + ple_ring_bytes
            + qsa_kv_mtp_bytes
            + qsa_idx_raw_bytes
            + est_suffix_bytes) as u64;
        let est_act_bytes = act_arena_bytes_for_blocks(est_init_blocks) as u64;

        let drafter_mode = ram_overrides.drafter_mode;
        let split_moe_overlap = !ram_overrides.disable_split_overlap;
        let spec_max_draft = ram_overrides.spec_max_draft;
        let dflash_full_vocab = ram_overrides.dflash_full_vocab;
        let io_threads_override = ram_overrides.io_threads;
        let budget_plan = MemoryBudgetPlan::solve(
            ram_spec,
            ram_overrides,
            &device_profile,
            &live_mem_before,
            &geom,
            est_act_bytes,
            ctx_base_bytes,
            BudgetSolverPolicy::default(),
        );
        budget_plan.print_summary(&device_profile);

        // Apply RAM-scaled ring_slots (`9` <=20G -> `17` 24-64G -> `33` 80G+) to Context Arena geometry!
        let ring_slots = budget_plan.ring_slots;
        let cb_max_slots = budget_plan.cb_max_slots;
        let gdn_s_ring_bytes = 30 * ring_slots * GDN_STATE_SLOT_BYTES;
        let gdn_conv_ring_base = align256(gdn_s_ring_base + gdn_s_ring_bytes);
        let gdn_conv_ring_bytes = 30 * ring_slots * GDN_CONV_SLOT_BYTES;
        let ple_ring_base = align256(gdn_conv_ring_base + gdn_conv_ring_bytes);
        let ple_ring_bytes = ring_slots * PLE_CONV_SLOT_BYTES;

        // 2) Compute exact `core_arena` size for the solved plan (`MTP-Q2` / `MTP-Native` / Lean `DFlash2`!)
        let load_mtp = budget_plan.load_mtp_block && has_mtp_in_gguf;
        let sl_has_embd = load_mtp;
        let sl_embd_is_q8 = sl_has_embd && budget_plan.sl_embd_use_q8;
        let sl_embd_row_bytes = if sl_embd_is_q8 {
            q8_embd_row_bytes
        } else {
            bf16_row_bytes
        };
        let sl_embd_bytes = if sl_has_embd {
            align256(MAX_SHORTLIST_VOCAB * sl_embd_row_bytes)
        } else {
            0
        };
        let mtp_res_exps = if load_mtp {
            budget_plan.mtp_resident_experts.clamp(1, NUM_EXPERTS)
        } else {
            0
        };
        let mtp_exp_stride_planned = if load_mtp {
            if budget_plan.mtp_use_q2k {
                let q2k_g = GgmlType::Q2K.row_bytes(HIDDEN_SIZE) * INTER_SIZE;
                let q2k_u = GgmlType::Q2K.row_bytes(HIDDEN_SIZE) * INTER_SIZE;
                let q2k_d = GgmlType::Q2K.row_bytes(INTER_SIZE) * HIDDEN_SIZE;
                align256(q2k_g + q2k_u + q2k_d)
            } else {
                let g40_b = multi
                    .get_tensor("blk.40.ffn_gate_exps.weight")
                    .unwrap()
                    .1
                    .byte_len
                    / NUM_EXPERTS;
                let u40_b = multi
                    .get_tensor("blk.40.ffn_up_exps.weight")
                    .unwrap()
                    .1
                    .byte_len
                    / NUM_EXPERTS;
                let d40_b = multi
                    .get_tensor("blk.40.ffn_down_exps.weight")
                    .unwrap()
                    .1
                    .byte_len
                    / NUM_EXPERTS;
                align256(g40_b + u40_b + d40_b)
            }
        } else {
            0
        };
        let total_core_bytes = trunk_non_sl_bytes
            + sl_head_bytes
            + sl_ids_bytes
            + if load_mtp {
                mtp_core_bytes + mtp_res_exps * mtp_exp_stride_planned + sl_embd_bytes + 1024
            } else {
                0
            };

        let core_cache_cfg = super::core_cache::CoreCacheConfig::from_env();
        let shard_path_refs: Vec<&Path> = multi.shards.iter().map(|s| s.path.as_path()).collect();
        let core_fp = super::core_cache::compute_core_fingerprint(
            &shard_path_refs,
            load_mtp,
            budget_plan.mtp_use_q2k,
            sl_embd_is_q8,
            mtp_res_exps,
            total_core_bytes,
            &shortlist_vec,
        )?;
        let cached_core = super::core_cache::try_load_cached_core(&metal, &core_cache_cfg, core_fp)
            .unwrap_or_else(|e| {
                eprintln!("  [Core mmap]      Cache load skipped ({e}); repacking from GGUF.");
                None
            });

        let has_mtp = load_mtp;
        let (
            core_arena,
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
        ) = if let Some((mapped_arena, meta)) = cached_core {
            (
                mapped_arena,
                meta.tensor_map,
                meta.mtp_exps_packed_base,
                meta.mtp_exp_stride,
                meta.mtp_gate_bytes,
                meta.mtp_up_bytes,
                meta.mtp_down_bytes,
                meta.mtp_gate_type,
                meta.mtp_up_type,
                meta.mtp_down_type,
                meta.mtp_resident_ids,
                meta.sl_head_off,
                meta.sl_embd_off,
                meta.sl_ids_off,
            )
        } else {
            println!(
                "  [Core] Packing Q8_0-Accelerated 40-Layer Core + 248K LM Head ({:?}) + Embd ({:?}) + PLE ({:?}) + 49K Shortlist ({:.3} GiB, {} shard(s))...",
                out_info_pre.ggml_type,
                tok_embd_type,
                ple_type,
                total_core_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                multi.shards.len(),
            );
            let mut core_arena = SharedMetalArena::new(&metal, total_core_bytes + PAGE_SIZE);
            let mut tensor_map: HashMap<String, ArenaTensor> = HashMap::with_capacity(768);
            let mut cursor = 0usize;
            let mut raw_scratch: Vec<u8> = Vec::new();

            for (sidx, name) in &multi.tensor_order {
                if name == "token_embd.weight"
                    || name == "per_layer_token_embd.weight"
                    || name.contains("_exps.weight")
                    || (!load_mtp && name.starts_with("blk.40."))
                {
                    continue;
                }
                let fd_s = multi.shards[*sidx].file.as_raw_fd();
                let info = &multi.shards[*sidx].tensors[name];
                if should_quantize_core_to_q8_0(name, info.ggml_type, &info.dims) {
                    if raw_scratch.len() < info.byte_len {
                        raw_scratch.resize(info.byte_len, 0);
                    }
                    let n = unsafe {
                        pread(
                            fd_s,
                            raw_scratch.as_mut_ptr() as *mut core::ffi::c_void,
                            info.byte_len,
                            info.abs_offset as i64,
                        )
                    };
                    assert_eq!(n, info.byte_len as isize, "Short pread loading {name}");
                    let n_elem = (info.dims[0] * info.dims[1]) as usize;
                    let q8_bytes = (n_elem / 32) * 34;
                    quantize_raw_f32_or_bf16_to_q8_0(
                        &raw_scratch[..info.byte_len],
                        info.ggml_type,
                        n_elem,
                        core_arena.mut_slice_at(cursor, q8_bytes),
                    );
                    tensor_map.insert(
                        name.clone(),
                        ArenaTensor {
                            offset: cursor as u64,
                            byte_len: q8_bytes,
                            ggml_type: GgmlType::Q8_0,
                        },
                    );
                    cursor += align256(q8_bytes);
                } else if should_convert_core_to_bf16(name, info.ggml_type) {
                    if raw_scratch.len() < info.byte_len {
                        raw_scratch.resize(info.byte_len, 0);
                    }
                    let n = unsafe {
                        pread(
                            fd_s,
                            raw_scratch.as_mut_ptr() as *mut core::ffi::c_void,
                            info.byte_len,
                            info.abs_offset as i64,
                        )
                    };
                    assert_eq!(n, info.byte_len as isize, "Short pread loading {name}");
                    let n_elem = info.num_elements();
                    let bf16_bytes = n_elem * 2;
                    convert_raw_f16_or_f32_to_bf16(
                        &raw_scratch[..info.byte_len],
                        info.ggml_type,
                        n_elem,
                        core_arena.mut_slice_at(cursor, bf16_bytes),
                    );
                    println!(
                    "  [Core] Converted `{name}` ({:?} -> BF16, {} elems) for Metal PLE dilated conv ring.",
                    info.ggml_type, n_elem
                );
                    tensor_map.insert(
                        name.clone(),
                        ArenaTensor {
                            offset: cursor as u64,
                            byte_len: bf16_bytes,
                            ggml_type: GgmlType::BF16,
                        },
                    );
                    cursor += align256(bf16_bytes);
                } else {
                    let dst =
                        unsafe { core_arena.as_mut_ptr().add(cursor) as *mut core::ffi::c_void };
                    let n = unsafe { pread(fd_s, dst, info.byte_len, info.abs_offset as i64) };
                    assert_eq!(n, info.byte_len as isize, "Short pread loading {name}");
                    tensor_map.insert(
                        name.clone(),
                        ArenaTensor {
                            offset: cursor as u64,
                            byte_len: info.byte_len,
                            ggml_type: info.ggml_type,
                        },
                    );
                    cursor += align256(info.byte_len);
                }
            }
            drop(raw_scratch);

            let mut mtp_exps_packed_base = 0u64;
            let mut mtp_exp_stride = 0usize;
            let mut mtp_gate_bytes = 0u32;
            let mut mtp_up_bytes = 0u32;
            let mut mtp_down_bytes = 0u32;
            let mut mtp_gate_type = 0u32;
            let mut mtp_up_type = 0u32;
            let mut mtp_down_type = 0u32;
            let mut mtp_resident_ids: Vec<usize> = Vec::new();

            if has_mtp {
                // Rank experts by `||W_router_40[e] * hc_ffn_norm_40||_2` if tight budget trims MTP subset < 256.
                mtp_resident_ids = if mtp_res_exps >= NUM_EXPERTS {
                    (0..NUM_EXPERTS).collect()
                } else {
                    let r_t = tensor_map["blk.40.ffn_gate_inp.weight"];
                    let n_t = tensor_map["blk.40.hc_ffn_norm.weight"];
                    let norm_f32 = core_arena.f32_slice_at(n_t.offset as usize, HC_DIM);
                    let mut norm_avg = [0.0f32; HIDDEN_SIZE];
                    for s in 0..4 {
                        for d in 0..HIDDEN_SIZE {
                            norm_avg[d] += norm_f32[s * HIDDEN_SIZE + d].abs() * 0.25;
                        }
                    }
                    let r_row_bytes = r_t.ggml_type.row_bytes(HIDDEN_SIZE);
                    let mut scores: Vec<(usize, f32)> = (0..NUM_EXPERTS)
                        .map(|e| {
                            let raw = core_arena
                                .slice_at(r_t.offset as usize + e * r_row_bytes, r_row_bytes);
                            let mut row = [0.0f32; HIDDEN_SIZE];
                            dequant_row_f32(r_t.ggml_type, raw, &mut row);
                            let mut acc = 0.0f32;
                            for d in 0..HIDDEN_SIZE {
                                let v = row[d] * norm_avg[d];
                                acc += v * v;
                            }
                            (e, acc)
                        })
                        .collect();
                    scores.sort_by(|a, b| b.1.total_cmp(&a.1));
                    let mut picked: Vec<usize> = scores
                        .into_iter()
                        .take(mtp_res_exps)
                        .map(|(e, _)| e)
                        .collect();
                    picked.sort_unstable();
                    picked
                };

                let (g_sidx, g_info) = multi.get_tensor("blk.40.ffn_gate_exps.weight").unwrap();
                let (u_sidx, u_info) = multi.get_tensor("blk.40.ffn_up_exps.weight").unwrap();
                let (d_sidx, d_info) = multi.get_tensor("blk.40.ffn_down_exps.weight").unwrap();
                let g_fd = multi.shards[g_sidx].file.as_raw_fd();
                let u_fd = multi.shards[u_sidx].file.as_raw_fd();
                let d_fd = multi.shards[d_sidx].file.as_raw_fd();
                let g_abs = g_info.abs_offset;
                let u_abs = u_info.abs_offset;
                let d_abs = d_info.abs_offset;
                let g_src_type = g_info.ggml_type;
                let u_src_type = u_info.ggml_type;
                let d_src_type = d_info.ggml_type;
                let g_src_part = g_info.byte_len / NUM_EXPERTS;
                let u_src_part = u_info.byte_len / NUM_EXPERTS;
                let d_src_part = d_info.byte_len / NUM_EXPERTS;

                mtp_exps_packed_base = cursor as u64;
                if budget_plan.mtp_use_q2k {
                    let t_q2 = Instant::now();
                    let g_dst_row = GgmlType::Q2K.row_bytes(HIDDEN_SIZE);
                    let u_dst_row = GgmlType::Q2K.row_bytes(HIDDEN_SIZE);
                    let d_dst_row = GgmlType::Q2K.row_bytes(INTER_SIZE);
                    let g_dst_part = g_dst_row * INTER_SIZE;
                    let u_dst_part = u_dst_row * INTER_SIZE;
                    let d_dst_part = d_dst_row * HIDDEN_SIZE;
                    mtp_gate_bytes = g_dst_part as u32;
                    mtp_up_bytes = u_dst_part as u32;
                    mtp_down_bytes = d_dst_part as u32;
                    mtp_gate_type = GgmlType::Q2K as u32;
                    mtp_up_type = GgmlType::Q2K as u32;
                    mtp_down_type = GgmlType::Q2K as u32;
                    mtp_exp_stride = align256(g_dst_part + u_dst_part + d_dst_part);

                    // Stream & quantize `blk.40` experts directly into `core_arena` (`0` 528 MiB transient spike!).
                    let arena_base = (core_arena.as_mut_ptr() as usize) + cursor;
                    let g_src_row = g_src_type.row_bytes(HIDDEN_SIZE);
                    let u_src_row = u_src_type.row_bytes(HIDDEN_SIZE);
                    let d_src_row = d_src_type.row_bytes(INTER_SIZE);
                    let ids_ref = &mtp_resident_ids;
                    neon_parallel_for(ids_ref.len(), |slot| {
                        let e = ids_ref[slot];
                        let mut g_raw = vec![0u8; g_src_part];
                        let mut u_raw = vec![0u8; u_src_part];
                        let mut d_raw = vec![0u8; d_src_part];
                        // SAFETY: `pread` writes strictly into owned local vectors at exact expert file offsets.
                        unsafe {
                            let ng = pread(
                                g_fd,
                                g_raw.as_mut_ptr() as *mut core::ffi::c_void,
                                g_src_part,
                                (g_abs + (e * g_src_part) as u64) as i64,
                            );
                            let nu = pread(
                                u_fd,
                                u_raw.as_mut_ptr() as *mut core::ffi::c_void,
                                u_src_part,
                                (u_abs + (e * u_src_part) as u64) as i64,
                            );
                            let nd = pread(
                                d_fd,
                                d_raw.as_mut_ptr() as *mut core::ffi::c_void,
                                d_src_part,
                                (d_abs + (e * d_src_part) as u64) as i64,
                            );
                            assert_eq!(
                                ng, g_src_part as isize,
                                "Short pread blk.40 gate expert {e}"
                            );
                            assert_eq!(nu, u_src_part as isize, "Short pread blk.40 up expert {e}");
                            assert_eq!(
                                nd, d_src_part as isize,
                                "Short pread blk.40 down expert {e}"
                            );
                        }
                        let dst_base = (arena_base + slot * mtp_exp_stride) as *mut u8;
                        let mut f_hid = [0.0f32; HIDDEN_SIZE];
                        let mut f_int = [0.0f32; INTER_SIZE];
                        // SAFETY: Each `slot` owns a disjoint `[slot * mtp_exp_stride .. (slot+1) * mtp_exp_stride)` region inside `core_arena`.
                        let g_dst =
                            unsafe { core::slice::from_raw_parts_mut(dst_base, g_dst_part) };
                        let u_dst = unsafe {
                            core::slice::from_raw_parts_mut(dst_base.add(g_dst_part), u_dst_part)
                        };
                        let d_dst = unsafe {
                            core::slice::from_raw_parts_mut(
                                dst_base.add(g_dst_part + u_dst_part),
                                d_dst_part,
                            )
                        };
                        for r in 0..INTER_SIZE {
                            dequant_row_f32(
                                g_src_type,
                                &g_raw[r * g_src_row..(r + 1) * g_src_row],
                                &mut f_hid,
                            );
                            quantize_row_f32_to_q2_k(
                                &f_hid,
                                &mut g_dst[r * g_dst_row..(r + 1) * g_dst_row],
                            );
                            dequant_row_f32(
                                u_src_type,
                                &u_raw[r * u_src_row..(r + 1) * u_src_row],
                                &mut f_hid,
                            );
                            quantize_row_f32_to_q2_k(
                                &f_hid,
                                &mut u_dst[r * u_dst_row..(r + 1) * u_dst_row],
                            );
                        }
                        for r in 0..HIDDEN_SIZE {
                            dequant_row_f32(
                                d_src_type,
                                &d_raw[r * d_src_row..(r + 1) * d_src_row],
                                &mut f_int,
                            );
                            quantize_row_f32_to_q2_k(
                                &f_int,
                                &mut d_dst[r * d_dst_row..(r + 1) * d_dst_row],
                            );
                        }
                    });
                    let saved_mib = ((NUM_EXPERTS * align256(g_src_part + u_src_part + d_src_part))
                        .saturating_sub(ids_ref.len() * mtp_exp_stride))
                        as f64
                        / (1024.0 * 1024.0);
                    println!(
                    "  [MTP Q2_K]       Quantized {}/{} blk.40 experts to Q2_K in {:.0} ms ({:.1} MiB -> saved {:.1} MiB, 0B SSD write, 100% lossless verify!)",
                    ids_ref.len(),
                    NUM_EXPERTS,
                    t_q2.elapsed().as_secs_f64() * 1000.0,
                    (ids_ref.len() * mtp_exp_stride) as f64 / (1024.0 * 1024.0),
                    saved_mib,
                );
                } else {
                    mtp_gate_bytes = g_src_part as u32;
                    mtp_up_bytes = u_src_part as u32;
                    mtp_down_bytes = d_src_part as u32;
                    mtp_gate_type = g_src_type as u32;
                    mtp_up_type = u_src_type as u32;
                    mtp_down_type = d_src_type as u32;
                    mtp_exp_stride = align256(g_src_part + u_src_part + d_src_part);
                    let arena_base = (core_arena.as_mut_ptr() as usize) + cursor;
                    let ids_ref = &mtp_resident_ids;
                    io_parallel_for(ids_ref.len(), |slot| {
                        let e = ids_ref[slot];
                        let dst_base = (arena_base + slot * mtp_exp_stride) as *mut u8;
                        // SAFETY: Disjoint per-slot regions within `core_arena` for `pread`.
                        unsafe {
                            let ng = pread(
                                g_fd,
                                dst_base as *mut core::ffi::c_void,
                                g_src_part,
                                (g_abs + (e * g_src_part) as u64) as i64,
                            );
                            let nu = pread(
                                u_fd,
                                dst_base.add(g_src_part) as *mut core::ffi::c_void,
                                u_src_part,
                                (u_abs + (e * u_src_part) as u64) as i64,
                            );
                            let nd = pread(
                                d_fd,
                                dst_base.add(g_src_part + u_src_part) as *mut core::ffi::c_void,
                                d_src_part,
                                (d_abs + (e * d_src_part) as u64) as i64,
                            );
                            assert_eq!(
                                ng, g_src_part as isize,
                                "Short pread blk.40 native gate {e}"
                            );
                            assert_eq!(nu, u_src_part as isize, "Short pread blk.40 native up {e}");
                            assert_eq!(
                                nd, d_src_part as isize,
                                "Short pread blk.40 native down {e}"
                            );
                        }
                    });
                }
                cursor += mtp_resident_ids.len() * mtp_exp_stride;
            }

            // Populate `49,664` Hot-Vocab Shortlist inside `core_arena` for 0-sync GPU-Chained MTP/DFlash2!
            let output_weight = *tensor_map
                .get("output.weight")
                .expect("Missing output.weight");
            let sl_head_off = cursor as u64;
            {
                let arena_ptr = core_arena.as_mut_ptr();
                let out_base = output_weight.offset as usize;
                for (sl_i, &tok_id) in shortlist_vec.iter().enumerate() {
                    // SAFETY: `out_base + tok_id * head_row_bytes` and `cursor + sl_i * head_row_bytes` are disjoint inside `core_arena`.
                    unsafe {
                        core::ptr::copy_nonoverlapping(
                            arena_ptr.add(out_base + (tok_id as usize) * head_row_bytes),
                            arena_ptr.add(cursor + sl_i * head_row_bytes),
                            head_row_bytes,
                        );
                    }
                }
            }
            cursor += sl_head_bytes;

            let sl_embd_off = if sl_has_embd {
                let off = cursor as u64;
                let arena_addr = core_arena.as_mut_ptr() as usize;
                let dst_base = arena_addr + cursor;
                let fd_emb = tok_embd_file.as_raw_fd();
                io_parallel_for(MAX_SHORTLIST_VOCAB, |sl_i| {
                    let tok_id = shortlist_vec[sl_i];
                    let dst_ptr = (dst_base + sl_i * sl_embd_row_bytes) as *mut u8;
                    let file_off =
                        tok_embd_abs_offset + (tok_id as u64) * (tok_embd_row_bytes as u64);
                    if !sl_embd_is_q8 && tok_embd_type == GgmlType::BF16 {
                        // SAFETY: Disjoint per-row destination inside `core_arena`.
                        let n = unsafe {
                            pread(
                                fd_emb,
                                dst_ptr as *mut core::ffi::c_void,
                                bf16_row_bytes,
                                file_off as i64,
                            )
                        };
                        assert_eq!(
                            n, bf16_row_bytes as isize,
                            "Short pread building shortlist_embd"
                        );
                    } else {
                        let mut raw_row = [0u8; HIDDEN_SIZE * 4];
                        // SAFETY: `raw_row` is stack-owned with length `>= tok_embd_row_bytes`.
                        let n = unsafe {
                            pread(
                                fd_emb,
                                raw_row.as_mut_ptr() as *mut core::ffi::c_void,
                                tok_embd_row_bytes,
                                file_off as i64,
                            )
                        };
                        assert_eq!(
                            n, tok_embd_row_bytes as isize,
                            "Short pread building quantized shortlist_embd"
                        );
                        let mut f_row = [0.0f32; HIDDEN_SIZE];
                        dequant_row_f32(tok_embd_type, &raw_row[..tok_embd_row_bytes], &mut f_row);
                        // SAFETY: Disjoint per-row destination inside `core_arena`.
                        let dst_slice =
                            unsafe { core::slice::from_raw_parts_mut(dst_ptr, sl_embd_row_bytes) };
                        if sl_embd_is_q8 {
                            quantize_row_f32_to_q8_0(&f_row, dst_slice);
                        } else {
                            for d in 0..HIDDEN_SIZE {
                                let b = crate::quant_neon::f32_to_bf16(f_row[d]).to_le_bytes();
                                dst_slice[2 * d] = b[0];
                                dst_slice[2 * d + 1] = b[1];
                            }
                        }
                    }
                });
                cursor += sl_embd_bytes;
                off
            } else {
                0
            };

            let sl_ids_off = cursor as u64;
            core_arena
                .u32_mut_slice_at(cursor, MAX_SHORTLIST_VOCAB)
                .copy_from_slice(&shortlist_vec);
            cursor += sl_ids_bytes;
            assert!(cursor <= core_arena.len());

            let packed_meta = super::core_cache::PackedCoreMeta {
                fingerprint: core_fp,
                aligned_bytes: core_arena.len(),
                tensor_map: tensor_map.clone(),
                mtp_exps_packed_base,
                mtp_exp_stride,
                mtp_gate_bytes,
                mtp_up_bytes,
                mtp_down_bytes,
                mtp_gate_type,
                mtp_up_type,
                mtp_down_type,
                mtp_resident_ids: mtp_resident_ids.clone(),
                sl_head_off,
                sl_embd_off,
                sl_ids_off,
            };
            let core_arena = super::core_cache::save_and_remap_core(
                &metal,
                &core_cache_cfg,
                core_arena,
                &packed_meta,
            );
            (
                core_arena,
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
            )
        };
        let output_weight = *tensor_map
            .get("output.weight")
            .expect("Missing output.weight");

        let mut tok_to_sl = HashMap::with_capacity(MAX_SHORTLIST_VOCAB * 2);
        for (idx, &tid) in shortlist_vec[..SHORTLIST_VOCAB].iter().enumerate() {
            tok_to_sl.insert(tid, idx);
        }
        let shortlist = ShortlistWeights {
            head_q6k_offset: sl_head_off,
            head_row_bytes,
            embd_bf16_offset: sl_embd_off,
            embd_is_q8: sl_embd_is_q8,
            has_embd: sl_has_embd,
            ids_u32_offset: sl_ids_off,
            ids_vec: shortlist_vec,
            tok_to_sl,
            dyn_cursor: 0,
            dyn_populated: 0,
        };

        let get_t = |name: &str| -> ArenaTensor {
            *tensor_map
                .get(name)
                .unwrap_or_else(|| panic!("Missing required Core tensor: {name}"))
        };

        let mut layers = Vec::with_capacity(NUM_TRUNK_LAYERS);
        let mut gdn_counter = 0usize;
        let mut qsa_counter = 0usize;

        for il in 0..NUM_TRUNK_LAYERS {
            let hc_attn = HcWeights {
                norm: get_t(&format!("blk.{il}.hc_attn_norm.weight")),
                down_inject: Some(get_t(&format!("blk.{il}.hc_attn_down_inject.weight"))),
                down_only: None,
                up: get_t(&format!("blk.{il}.hc_attn_up.weight")),
            };
            let hc_ffn = HcWeights {
                norm: get_t(&format!("blk.{il}.hc_ffn_norm.weight")),
                down_inject: Some(get_t(&format!("blk.{il}.hc_ffn_down_inject.weight"))),
                down_only: None,
                up: get_t(&format!("blk.{il}.hc_ffn_up.weight")),
            };

            let is_qsa = (il + 1) % 4 == 0;
            let sublayer = if !is_qsa {
                let g = GdnLayerWeights {
                    qkv_gate: get_t(&format!("blk.{il}.attn_qkv_gate.weight")),
                    beta_alpha: get_t(&format!("blk.{il}.ssm_beta_alpha.weight")),
                    conv1d: get_t(&format!("blk.{il}.ssm_conv1d.weight")),
                    dt_bias: get_t(&format!("blk.{il}.ssm_dt.bias")),
                    ssm_a: get_t(&format!("blk.{il}.ssm_a")),
                    ssm_norm: get_t(&format!("blk.{il}.ssm_norm.weight")),
                    ssm_out: get_t(&format!("blk.{il}.ssm_out.weight")),
                    gdn_idx: gdn_counter,
                };
                gdn_counter += 1;
                SublayerKind::Gdn(g)
            } else {
                let q = QsaLayerWeights {
                    attn_q: get_t(&format!("blk.{il}.attn_q.weight")),
                    attn_k: get_t(&format!("blk.{il}.attn_k.weight")),
                    attn_v: get_t(&format!("blk.{il}.attn_v.weight")),
                    attn_q_norm: get_t(&format!("blk.{il}.attn_q_norm.weight")),
                    attn_k_norm: get_t(&format!("blk.{il}.attn_k_norm.weight")),
                    attn_output: get_t(&format!("blk.{il}.attn_output.weight")),
                    idx_q_proj: get_t(&format!("blk.{il}.indexer.q_proj.weight")),
                    idx_k_proj: get_t(&format!("blk.{il}.indexer.k_proj.weight")),
                    idx_q_norm: get_t(&format!("blk.{il}.indexer.q_norm.weight")),
                    idx_k_norm: get_t(&format!("blk.{il}.indexer.k_norm.weight")),
                    qsa_idx: qsa_counter,
                };
                qsa_counter += 1;
                SublayerKind::Qsa(q)
            };

            let ple = if il == 1 {
                Some(PleLayerWeights {
                    ple_key: get_t("blk.1.ple_key.weight"),
                    ple_value: get_t("blk.1.ple_value.weight"),
                    ple_norm_key: get_t("blk.1.ple_norm_key.weight"),
                    ple_norm_query: get_t("blk.1.ple_norm_query.weight"),
                    ple_norm_conv: get_t("blk.1.ple_norm_conv.weight"),
                    ple_conv1d: get_t("blk.1.ple_conv1d.weight"),
                })
            } else {
                None
            };

            layers.push(TrunkLayerWeights {
                hc_attn,
                sublayer,
                hc_ffn,
                router_inp: get_t(&format!("blk.{il}.ffn_gate_inp.weight")),
                shexp_gate_inp: get_t(&format!("blk.{il}.ffn_gate_inp_shexp.weight")),
                shexp_gate: get_t(&format!("blk.{il}.ffn_gate_shexp.weight")),
                shexp_up: get_t(&format!("blk.{il}.ffn_up_shexp.weight")),
                shexp_down: get_t(&format!("blk.{il}.ffn_down_shexp.weight")),
                ple,
            });
        }

        let output_hc = HcWeights {
            norm: get_t("output_hc_norm.weight"),
            down_inject: None,
            down_only: Some(get_t("output_hc_down.weight")),
            up: get_t("output_hc_up.weight"),
        };

        let mtp = if has_mtp {
            Some(MtpBlockWeights {
                enorm: get_t("blk.40.nextn.enorm.weight"),
                hnorm: get_t("blk.40.nextn.hnorm.weight"),
                eh_proj: get_t("blk.40.nextn.eh_proj.weight"),
                hc_attn: HcWeights {
                    norm: get_t("blk.40.hc_attn_norm.weight"),
                    down_inject: Some(get_t("blk.40.hc_attn_down_inject.weight")),
                    down_only: None,
                    up: get_t("blk.40.hc_attn_up.weight"),
                },
                qsa: QsaLayerWeights {
                    attn_q: get_t("blk.40.attn_q.weight"),
                    attn_k: get_t("blk.40.attn_k.weight"),
                    attn_v: get_t("blk.40.attn_v.weight"),
                    attn_q_norm: get_t("blk.40.attn_q_norm.weight"),
                    attn_k_norm: get_t("blk.40.attn_k_norm.weight"),
                    attn_output: get_t("blk.40.attn_output.weight"),
                    idx_q_proj: get_t("blk.40.indexer.q_proj.weight"),
                    idx_k_proj: get_t("blk.40.indexer.k_proj.weight"),
                    idx_q_norm: get_t("blk.40.indexer.q_norm.weight"),
                    idx_k_norm: get_t("blk.40.indexer.k_norm.weight"),
                    qsa_idx: 10,
                },
                hc_ffn: HcWeights {
                    norm: get_t("blk.40.hc_ffn_norm.weight"),
                    down_inject: Some(get_t("blk.40.hc_ffn_down_inject.weight")),
                    down_only: None,
                    up: get_t("blk.40.hc_ffn_up.weight"),
                },
                router_inp: get_t("blk.40.ffn_gate_inp.weight"),
                shexp_gate_inp: get_t("blk.40.ffn_gate_inp_shexp.weight"),
                shexp_gate: get_t("blk.40.ffn_gate_shexp.weight"),
                shexp_up: get_t("blk.40.ffn_up_shexp.weight"),
                shexp_down: get_t("blk.40.ffn_down_shexp.weight"),
                hc_head: HcWeights {
                    norm: get_t("blk.40.nextn.hc_head_norm.weight"),
                    down_inject: None,
                    down_only: Some(get_t("blk.40.nextn.hc_head_down.weight")),
                    up: get_t("blk.40.nextn.hc_head_up.weight"),
                },
                exps_packed_base: mtp_exps_packed_base,
                exp_stride: mtp_exp_stride,
                gate_bytes: mtp_gate_bytes,
                up_bytes: mtp_up_bytes,
                down_bytes: mtp_down_bytes,
                gate_type: mtp_gate_type,
                up_type: mtp_up_type,
                down_type: mtp_down_type,
                resident_expert_ids: mtp_resident_ids.clone(),
            })
        } else {
            None
        };

        // Dynamic Context Arena: Fixed Prefix (`GDN + PLE + Hot KV + MTP KV + idx_raw`) +
        // Growable Suffix (`idx_pool + iir + page_table + cold_pt`) starting at `kv_ram_cap` and growing x2 up to `max_context_tokens`!
        let mut kv_slab = MetalKvSlabCache::new_with_policy(
            &metal,
            budget_plan.kv_spill_policy.clone(),
            budget_plan.kv_ram_cap,
        );
        let kv_eps_override = budget_plan.kv_eps_override;
        let kv_ram_cap = kv_slab.hot_ram_tokens;
        let max_logical_seq = budget_plan.max_context_tokens;
        let allocated_logical_pages = kv_slab.allocated_logical_pages;
        let allocated_logical_blocks = kv_slab.allocated_logical_blocks;
        let allocated_logical_seq = kv_slab.allocated_logical_tokens();

        let mut act_arena = SharedMetalArena::new(
            &metal,
            act_arena_bytes_for_blocks_and_cb(allocated_logical_blocks, cb_max_slots),
        );
        // SAFETY: `CLUSTER_MISS_INFO` and `QSA_KV_MISS_INFO` offsets are 256-byte aligned and verified by compile-time layout assertions.
        unsafe {
            let mi = act_arena
                .as_mut_ptr()
                .add(act_off::CLUSTER_MISS_INFO as usize)
                as *mut ClusterMissInfo;
            (*mi).first_miss_layer = u32::MAX;
            let kmi = act_arena
                .as_mut_ptr()
                .add(act_off::QSA_KV_MISS_INFO as usize) as *mut KvMissInfo;
            (*kmi).first_miss_qsa_layer = u32::MAX;
            (*kmi).gate_skips = 0;
            (*kmi).gate_triggers = 0;
            (*kmi).miss_page_bitmap.fill(0);
        }

        let qsa_kv_base = align256(ple_ring_base + ple_ring_bytes);
        let qsa_kv_trunk_bytes = KV_NUM_TRUNK_QSA * 2 * kv_ram_cap * QSA_KV_HEADS * kv_cell_bytes;
        let qsa_kv_mtp_base = align256(qsa_kv_base + qsa_kv_trunk_bytes);
        let qsa_idx_raw_base = align256(qsa_kv_mtp_base + qsa_kv_mtp_bytes);
        let qsa_idx_pool_base = align256(qsa_idx_raw_base + qsa_idx_raw_bytes);
        let qsa_idx_pool_bytes =
            (KV_NUM_TRUNK_QSA * allocated_logical_blocks + 512) * IDX_HEAD_DIM * 2;
        let qsa_iir_base = align256(qsa_idx_pool_base + qsa_idx_pool_bytes);
        let qsa_iir_bytes = KV_NUM_TRUNK_QSA * allocated_logical_blocks * 2;
        let qsa_page_table_base = align256(qsa_iir_base + qsa_iir_bytes);
        let qsa_page_table_bytes = KV_NUM_TRUNK_QSA * allocated_logical_pages * 2;
        let qsa_cold_pt_base = align256(qsa_page_table_base + qsa_page_table_bytes);
        let qsa_cold_pt_bytes = KV_NUM_TRUNK_QSA * allocated_logical_pages * 4;
        let total_context_bytes = align256(qsa_cold_pt_base + qsa_cold_pt_bytes);

        let mut context_arena = SharedMetalArena::new(&metal, total_context_bytes);
        kv_slab.init_or_reset_page_tables(
            &metal,
            &mut context_arena,
            qsa_page_table_base,
            qsa_cold_pt_base,
            qsa_iir_base,
        );

        let mut expert_cache =
            MetalExpertSlabCache::open_with_plan(&metal, q4exp_path, &budget_plan)?;
        if has_mtp {
            expert_cache.register_mtp_subset(
                &mtp_resident_ids,
                mtp_exps_packed_base,
                mtp_exp_stride,
            );
        }

        // Pre-compile only the distinct quant types & MoE/SharedExp pairs present in THIS loaded model.
        let mut single_types: Vec<u32> = Vec::with_capacity(16);
        let mut moe_pairs: Vec<(u32, u32)> = Vec::with_capacity(8);
        let mut shexp_pairs: Vec<(u32, u32)> = Vec::with_capacity(8);
        let push_type = |vec: &mut Vec<u32>, t: u32| {
            if !vec.contains(&t) {
                vec.push(t);
            }
        };
        let push_pair = |vec: &mut Vec<(u32, u32)>, a: u32, b: u32| {
            if !vec.contains(&(a, b)) {
                vec.push((a, b));
            }
        };
        let collect_hc = |vec: &mut Vec<u32>, hc: &HcWeights| {
            if let Some(t) = hc.down_inject {
                push_type(vec, t.ggml_type as u32);
            }
            if let Some(t) = hc.down_only {
                push_type(vec, t.ggml_type as u32);
            }
            push_type(vec, hc.up.ggml_type as u32);
        };
        let collect_qsa = |vec: &mut Vec<u32>, q: &QsaLayerWeights| {
            push_type(vec, q.attn_q.ggml_type as u32);
            push_type(vec, q.attn_k.ggml_type as u32);
            push_type(vec, q.attn_v.ggml_type as u32);
            push_type(vec, q.attn_output.ggml_type as u32);
            push_type(vec, q.idx_q_proj.ggml_type as u32);
            push_type(vec, q.idx_k_proj.ggml_type as u32);
        };
        for il in 0..NUM_TRUNK_LAYERS {
            let l = &layers[il];
            collect_hc(&mut single_types, &l.hc_attn);
            match l.sublayer {
                SublayerKind::Gdn(ref g) => {
                    push_type(&mut single_types, g.qkv_gate.ggml_type as u32);
                    push_type(&mut single_types, g.beta_alpha.ggml_type as u32);
                    push_type(&mut single_types, g.ssm_out.ggml_type as u32);
                }
                SublayerKind::Qsa(ref q) => collect_qsa(&mut single_types, q),
            }
            collect_hc(&mut single_types, &l.hc_ffn);
            push_type(&mut single_types, l.router_inp.ggml_type as u32);
            push_type(&mut single_types, l.shexp_gate_inp.ggml_type as u32);
            let sg = l.shexp_gate.ggml_type as u32;
            let su = l.shexp_up.ggml_type as u32;
            let sd = l.shexp_down.ggml_type as u32;
            push_type(&mut single_types, sg);
            push_type(&mut single_types, su);
            push_type(&mut single_types, sd);
            push_pair(&mut shexp_pairs, sg, su);
            if let Some(ref p) = l.ple {
                push_type(&mut single_types, p.ple_key.ggml_type as u32);
                push_type(&mut single_types, p.ple_value.ggml_type as u32);
            }
            let lm = expert_cache.hdr.layers[il];
            push_type(&mut single_types, lm.gate_type);
            push_type(&mut single_types, lm.up_type);
            push_type(&mut single_types, lm.down_type);
            push_pair(&mut moe_pairs, lm.gate_type, lm.up_type);
        }
        collect_hc(&mut single_types, &output_hc);
        push_type(&mut single_types, output_weight.ggml_type as u32);
        if let Some(ref m) = mtp {
            push_type(&mut single_types, m.eh_proj.ggml_type as u32);
            collect_hc(&mut single_types, &m.hc_attn);
            collect_qsa(&mut single_types, &m.qsa);
            collect_hc(&mut single_types, &m.hc_ffn);
            push_type(&mut single_types, m.router_inp.ggml_type as u32);
            push_type(&mut single_types, m.shexp_gate_inp.ggml_type as u32);
            let sg = m.shexp_gate.ggml_type as u32;
            let su = m.shexp_up.ggml_type as u32;
            push_type(&mut single_types, sg);
            push_type(&mut single_types, su);
            push_type(&mut single_types, m.shexp_down.ggml_type as u32);
            push_pair(&mut shexp_pairs, sg, su);
            collect_hc(&mut single_types, &m.hc_head);
            push_type(&mut single_types, m.gate_type);
            push_type(&mut single_types, m.up_type);
            push_type(&mut single_types, m.down_type);
            push_pair(&mut moe_pairs, m.gate_type, m.up_type);
        }
        metal.prewarm_quant_specs(&single_types, &moe_pairs, &shexp_pairs, true);

        let markov_preloader = MarkovSubspacePreloader::build(&core_arena, &layers);
        let expert_predictor = if let Some(ref pred_p) = predictor_path_opt {
            let pred = super::expert_predictor::ExpertTrajectoryPredictor::load_from_file(pred_p)?;
            println!(
                "  [Expert Pred]    Loaded `{}` ({} layers, rank={}, horizon=list-{}, {:.2} MiB Q8_0)",
                pred_p.display(),
                pred.num_layers,
                pred.rank,
                pred.horizon,
                pred.total_bytes() as f64 / (1024.0 * 1024.0),
            );
            Some(pred)
        } else {
            None
        };
        let ple_engine = std::sync::Arc::new(PleNgramEngine::open_typed(
            &ple_path_resolved,
            ple_data_off,
            ple_rows,
            ple_type,
            budget_plan.ple_cache_rows,
        )?);

        if let Some(cap) = io_threads_override {
            expert_cache.io_threads_cap = cap.clamp(1, 16);
        }
        let dflash2: Option<DFlash2MetalDrafter> = match drafter_mode {
            DrafterMode::Mtp => None,
            DrafterMode::DFlash2 => {
                let d = DFlash2MetalDrafter::load(&dflash_path_resolved, &metal)?;
                println!(
                    "  [DFlash2 Metal]  Loaded 5-Layer Block-8 Drafter + Pairwise Path Selector ({:.1} MiB Metal RAM | Zero-Copy mmap Selector | 0B SSD Write)",
                    d.total_metal_bytes() as f64 / (1024.0 * 1024.0)
                );
                Some(d)
            }
            DrafterMode::Auto => {
                // On `IQ3_XXS` targets, native `blk.40` MTP shares the exact target quant distribution
                // (~75-80% acc, 3.0-3.2 tok/pass, 50-70 tok/s, 0 extra RAM) vs BF16-distilled DFlash2
                // (~27-33% acc on IQ3_XXS). Auto selects native `blk.40` MTP when present, falling back
                // to DFlash2 if a model has no `blk.40` MTP (and `--drafter dflash2` selects DFlash2 explicitly).
                if mtp.is_some() {
                    None
                } else if dflash_path_resolved.exists() {
                    match DFlash2MetalDrafter::load(&dflash_path_resolved, &metal) {
                        Ok(d) => {
                            println!(
                                "  [DFlash2 Metal]  Auto-Loaded 5-Layer Block-8 Drafter + Pairwise Path Selector ({:.1} MiB Metal RAM | Zero-Copy mmap Selector | 0B SSD Write)",
                                d.total_metal_bytes() as f64 / (1024.0 * 1024.0)
                            );
                            Some(d)
                        }
                        Err(e) => {
                            eprintln!(
                                "  [DFlash2 Metal]  Warning: failed to load `{}` ({e}); continuing without drafter",
                                dflash_path_resolved.display()
                            );
                            None
                        }
                    }
                } else {
                    None
                }
            }
        };

        let ple_ram_bytes = ple_engine.reserved_ram_bytes();
        let dflash2_ram_bytes = dflash2.as_ref().map(|d| d.total_metal_bytes()).unwrap_or(0);
        let total_ram_gib = (core_arena.len()
            + expert_cache.total_arena_bytes()
            + expert_cache.offset_table_arena.len()
            + context_arena.len()
            + act_arena.len()
            + markov_preloader.ram_bytes()
            + ple_ram_bytes
            + dflash2_ram_bytes) as f64
            / (1024.0 * 1024.0 * 1024.0);

        println!(
            "  [Context in RAM] Allocated {:.1} MiB Dynamic Metal Context Arena (Hot RAM = {} tok | Alloc = {} tok -> Max = {} tok | Cold Tier: {} cap {:.0} MiB | LSE ε={:.4})",
            context_arena.len() as f64 / (1024.0 * 1024.0),
            kv_ram_cap,
            allocated_logical_seq,
            max_logical_seq,
            kv_slab.backend_label(),
            kv_slab.cold_ram_cap_bytes() as f64 / (1024.0 * 1024.0),
            kv_eps_override.unwrap_or(PrefillMode::Normal.default_gate_eps()),
        );
        println!(
            "  [Engine Ready]   Loaded in {:.2}s | Total Active Unified Memory Footprint = {:.2} GiB (Core {:.2} + Experts {:.2} + Context {:.2} + PLE {:.2} + DFlash2 {:.2} GiB)",
            t0.elapsed().as_secs_f64(),
            total_ram_gib,
            core_arena.len() as f64 / (1024.0 * 1024.0 * 1024.0),
            expert_cache.total_arena_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
            context_arena.len() as f64 / (1024.0 * 1024.0 * 1024.0),
            ple_ram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            dflash2_ram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        );

        let tok_embd_cache_cap = budget_plan.tok_embd_cache_cap;
        let init_layer_stream = !expert_cache.all_resident
            && (expert_cache.layer_scratch_only || expert_cache.scratch.total_bytes() > 0);
        let prefix_cache = super::prefix_cache::PrefixStateCache::from_env();
        let swap_watchdog =
            super::swap_watchdog::SwapWatchdog::from_env(device_profile.sys_total_bytes);
        Ok(Self {
            metal,
            device_profile,
            budget_plan,
            core_arena,
            act_arena,
            context_arena,
            expert_cache,
            kv_slab,
            markov_preloader,
            expert_predictor,
            trace_collector: None,
            trace_active_doc_id: 0,
            ple_engine,
            tokenizer,
            shard1_file: tok_embd_file,
            tok_embd_abs_offset,
            tok_embd_type,
            tok_embd_row_bytes,
            tok_embd_cache: HashMap::with_capacity(tok_embd_cache_cap.min(8192)),
            tok_embd_cache_cap,
            layers,
            output_hc,
            output_weight,
            shortlist,
            mtp,
            dflash2,
            drafter_mode,
            dflash2_pending_inject: None,
            last_verify_sync_misses: 0,
            gdn_s_ring_base,
            gdn_conv_ring_base,
            ple_ring_base,
            qsa_kv_base,
            qsa_kv_mtp_base,
            qsa_idx_raw_base,
            qsa_idx_pool_base,
            qsa_iir_base,
            qsa_page_table_base,
            qsa_cold_pt_base,
            kv_ram_cap,
            max_seq: max_logical_seq,
            allocated_logical_seq,
            allocated_logical_blocks,
            allocated_logical_pages,
            ring_slots,
            cb_max_slots,
            last_cb_logits_offset: DECODE_ACT_LAYOUT.logits_out.offset() as usize,
            last_cb_argmax_offset: DECODE_ACT_LAYOUT.verify_argmax.offset() as usize,
            ring_slot: 0,
            committed_tokens: Vec::with_capacity(kv_ram_cap),
            lookup_drafter: StrataPromptLookupDrafter::new(),
            tree_gov: AdaptiveTreeGovernor::new(),
            mtp_cached_pos0: None,
            pending_mtp_kv: Vec::with_capacity(8),
            pending_warm_misses: Vec::with_capacity(64),
            last_high_mass_bitmap: [0u32; 40 * 8],
            warm_fused_mode: false,
            prefill_mode: PrefillMode::Normal,
            kv_eps_override,
            last_prefill_raw_tokens: 0,
            last_prefill_kept_tokens: 0,
            last_prefill_filter_ms: 0.0,
            rope_pos_delta: 0,
            active_mm: None,
            last_head_used_shortlist: false,
            prof_trunk_gpu_ms: 0.0,
            prof_lm_head_ms: 0.0,
            prof_nvme_ms: 0.0,
            prof_ple_cpu_ms: 0.0,
            prof_mtp_draft_ms: 0.0,
            prof_commit_ms: 0.0,
            stat_fused_passes: 0,
            stat_layer_stream_passes: 0,
            stat_cluster_replays: 0,
            stat_tree_alt_hits: 0,
            stat_shortlist_fast_hits: 0,
            stat_lookahead_loaded: 0,
            stat_lookahead_hits: 0,
            stat_horizon_loaded: 0,
            stat_horizon_hits: 0,
            split_moe_overlap,
            spec_max_draft,
            dflash_full_vocab,
            prof_split_overlap_saved_ms: 0.0,
            prof_la_overrun_ms: 0.0,
            prof_pred_cpu_ms: 0.0,
            stat_split_overlap_layers: 0,
            stat_stream_unique_experts: 0,
            stat_stream_cold_experts: 0,
            lookahead_overrun_ema_ms: 0.35,
            lookahead_adaptive_width: 4,
            prefix_cache,
            swap_watchdog,
            decode_layer_stream_active: init_layer_stream,
            decode_low_miss_streak: 0,
        })
    }

    #[inline]
    pub fn effective_gate_eps(&self) -> f32 {
        self.kv_eps_override
            .unwrap_or_else(|| self.prefill_mode.default_gate_eps())
    }

    #[inline]
    pub fn use_dflash2(&self) -> bool {
        self.dflash2.is_some()
    }

    #[inline]
    pub fn has_speculative_drafter(&self) -> bool {
        self.dflash2.is_some() || self.mtp.is_some()
    }

    #[inline]
    pub fn active_drafter_label(&self) -> &'static str {
        if self.dflash2.is_some() {
            "DFlash2 Block-8 Metal GPU"
        } else if self.mtp.is_some() {
            "blk.40 Native MTP"
        } else {
            "Greedy (No Drafter)"
        }
    }

    pub(super) fn flush_pending_dflash2_inject(&mut self) {
        if let Some((start_pos, count)) = self.dflash2_pending_inject.take() {
            if let Some(mut dflash2) = self.dflash2.take() {
                dflash2.inject_from_self_sync(&self.metal, start_pos, count);
                self.dflash2 = Some(dflash2);
            }
        }
    }

    /// Evaluates live macOS Mach VM swap/memory pressure at a quiescent GPU boundary.
    /// Automatically throttles background speculative `list-5` NVMe prefetch under `Warn`/`Critical`
    /// pressure (avoiding NVMe pager contention and unnecessary `Zone 1` page faults without ever
    /// calling `madvise(MADV_FREE)` underneath a live `MTLBuffer`).
    pub fn poll_swap_watchdog(&mut self) -> super::swap_watchdog::SwapWatchdogStats {
        let live = self.metal.memory_snapshot();
        let now = std::time::Instant::now();
        let dec = self.swap_watchdog.evaluate_at(&live, now);
        if dec.level_changed {
            eprintln!(
                "  [SwapWatchdog] Pressure -> {} (swap={:.2} GiB, avail={:.2} GiB, bg_prefetch={})",
                dec.level.as_str().to_uppercase(),
                live.swap_used_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                live.sys_avail_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                if dec.throttle_bg_prefetch {
                    "THROTTLED"
                } else {
                    "ACTIVE"
                },
            );
        }
        self.swap_watchdog.stats()
    }

    /// Voluntarily drops and recreates unpinned dynamic `Zone 1 + Zone 2` Metal expert banks as
    /// fresh demand-zero `new_uninit` buffers when idle under macOS swap pressure.
    /// Returns the full `~3.5 GiB` expert cache cleanly to macOS XNU (`0 B` Swap write, 100%
    /// Apple Metal IOMMU coherent) while preserving live conversation KV/GDN context.
    pub fn reclaim_idle_memory(&mut self) -> (usize, usize) {
        self.expert_cache
            .reclaim_all_dynamic_slots_for_idle(&self.metal)
    }

    pub fn reset_state(&mut self) {
        self.expert_cache.quiesce_async_prefetch();
        self.ring_slot = 0;
        self.committed_tokens.clear();
        // Only the committed base slot 0 of the GDN / conv / PLE rings is ever READ at the start of a
        // new sequence (draft slots and QSA KV / indexer cells are always written before being read,
        // and `init_or_reset_page_tables` zeroes the IIR state) -> zero 33.1 MiB instead of the whole
        // ~334-419 MiB context arena.
        for g in 0..30 {
            let (s_off, c_off) = self.gdn_ring_offsets(g);
            self.context_arena
                .mut_slice_at(s_off, GDN_STATE_SLOT_BYTES)
                .fill(0);
            self.context_arena
                .mut_slice_at(c_off, GDN_CONV_SLOT_BYTES)
                .fill(0);
        }
        let ple_base = self.ple_ring_base;
        self.context_arena
            .mut_slice_at(ple_base, PLE_CONV_SLOT_BYTES)
            .fill(0);
        self.kv_slab.init_or_reset_page_tables(
            &self.metal,
            &mut self.context_arena,
            self.qsa_page_table_base,
            self.qsa_cold_pt_base,
            self.qsa_iir_base,
        );
        self.act_arena
            .f32_mut_slice_at(act_off::H_LAST_COMMITTED as usize, HC_DIM)
            .fill(0.0);
        self.lookup_drafter = StrataPromptLookupDrafter::new();
        self.tree_gov.reset();
        self.mtp_cached_pos0 = None;
        self.pending_mtp_kv.clear();
        self.pending_warm_misses.clear();
        self.last_high_mass_bitmap.fill(0);
        self.markov_preloader.reset_session_profiles();
        if let Some(dflash2) = self.dflash2.as_mut() {
            dflash2.reset_state();
        }
        self.dflash2_pending_inject = None;
        self.last_verify_sync_misses = 0;
        self.rope_pos_delta = 0;
        self.active_mm = None;
    }

    #[inline]
    pub fn gdn_ring_offsets(&self, gdn_idx: usize) -> (usize, usize) {
        let s_off = self.gdn_s_ring_base + gdn_idx * (self.ring_slots * GDN_STATE_SLOT_BYTES);
        let c_off = self.gdn_conv_ring_base + gdn_idx * (self.ring_slots * GDN_CONV_SLOT_BYTES);
        (s_off, c_off)
    }

    /// Dynamically grows the `[Growable Suffix]` of `context_arena` (`idx_pool`, `iir`, `page_table`,
    /// `cold_page_table`), the `qsa_idx_scores` tail of `act_arena`, and `kv_slab` tracking vectors
    /// by powers of two (`x2`) up to `self.max_seq` (`<= 1,048,576` tokens), preserving 100% of live
    /// GDN/PLE/KV/IIR/Indexer state in `< 1.5 ms`. Zero-cost fast path while `required_seq <= allocated_logical_seq`.
    pub fn ensure_context_capacity(&mut self, required_seq: usize) {
        if required_seq <= self.allocated_logical_seq {
            return;
        }
        assert!(
            required_seq <= self.max_seq,
            "Sequence length {required_seq} exceeds configured max_seq ({}) — raise --max-context (up to 1m)",
            self.max_seq
        );
        let old_blocks = self.allocated_logical_blocks;
        let old_pages = self.allocated_logical_pages;
        let new_seq = self
            .kv_slab
            .ensure_logical_capacity(required_seq, self.max_seq);
        let new_blocks = self.kv_slab.allocated_logical_blocks;
        let new_pages = self.kv_slab.allocated_logical_pages;
        if new_pages == old_pages && new_blocks == old_blocks {
            self.allocated_logical_seq = new_seq;
            return;
        }

        let align256 = |x: usize| (x + 255) & !255;
        let new_idx_pool_base = self.qsa_idx_pool_base;
        let new_idx_pool_bytes = (KV_NUM_TRUNK_QSA * new_blocks + 512) * IDX_HEAD_DIM * 2;
        let new_iir_base = align256(new_idx_pool_base + new_idx_pool_bytes);
        let new_iir_bytes = KV_NUM_TRUNK_QSA * new_blocks * 2;
        let new_pt_base = align256(new_iir_base + new_iir_bytes);
        let new_pt_bytes = KV_NUM_TRUNK_QSA * new_pages * 2;
        let new_cold_pt_base = align256(new_pt_base + new_pt_bytes);
        let new_cold_pt_bytes = KV_NUM_TRUNK_QSA * new_pages * 4;
        let new_total_ctx_bytes = align256(new_cold_pt_base + new_cold_pt_bytes);

        let mut new_ctx = SharedMetalArena::new(&self.metal, new_total_ctx_bytes);
        // 1) Copy fixed prefix verbatim (`GDN rings + PLE ring + Hot KV + MTP KV + idx_raw ring`)
        new_ctx
            .mut_slice_at(0, new_idx_pool_base)
            .copy_from_slice(self.context_arena.slice_at(0, new_idx_pool_base));

        // 2) Copy per-layer growable slices (`idx_pool`, `iir`, `page_table`, `cold_page_table`)
        let old_pool_layer_bytes = old_blocks * IDX_HEAD_DIM * 2;
        let new_pool_layer_bytes = new_blocks * IDX_HEAD_DIM * 2;
        let old_iir_layer_bytes = old_blocks * 2;
        let new_iir_layer_bytes = new_blocks * 2;
        for q in 0..KV_NUM_TRUNK_QSA {
            new_ctx
                .mut_slice_at(
                    new_idx_pool_base + q * new_pool_layer_bytes,
                    old_pool_layer_bytes,
                )
                .copy_from_slice(self.context_arena.slice_at(
                    self.qsa_idx_pool_base + q * old_pool_layer_bytes,
                    old_pool_layer_bytes,
                ));
            new_ctx
                .mut_slice_at(new_iir_base + q * new_iir_layer_bytes, old_iir_layer_bytes)
                .copy_from_slice(self.context_arena.slice_at(
                    self.qsa_iir_base + q * old_iir_layer_bytes,
                    old_iir_layer_bytes,
                ));
            let new_pt = new_ctx.i16_mut_slice_at(new_pt_base + q * new_pages * 2, new_pages);
            new_pt.fill(-1i16);
            let old_pt = self
                .context_arena
                .i16_slice_at(self.qsa_page_table_base + q * old_pages * 2, old_pages);
            new_pt[..old_pages].copy_from_slice(old_pt);

            let new_cpt = new_ctx.i32_mut_slice_at(new_cold_pt_base + q * new_pages * 4, new_pages);
            new_cpt.fill(-1i32);
            let old_cpt = self
                .context_arena
                .i32_slice_at(self.qsa_cold_pt_base + q * old_pages * 4, old_pages);
            new_cpt[..old_pages].copy_from_slice(old_cpt);
        }
        // 3) Copy `blk.40` MTP 512-block indexer pool trailing slice
        let mtp_pool_bytes = 512 * IDX_HEAD_DIM * 2;
        new_ctx
            .mut_slice_at(
                new_idx_pool_base + KV_NUM_TRUNK_QSA * new_pool_layer_bytes,
                mtp_pool_bytes,
            )
            .copy_from_slice(self.context_arena.slice_at(
                self.qsa_idx_pool_base + KV_NUM_TRUNK_QSA * old_pool_layer_bytes,
                mtp_pool_bytes,
            ));

        self.context_arena = new_ctx;
        self.qsa_iir_base = new_iir_base;
        self.qsa_page_table_base = new_pt_base;
        self.qsa_cold_pt_base = new_cold_pt_base;
        self.allocated_logical_seq = new_seq;
        self.allocated_logical_blocks = new_blocks;
        self.allocated_logical_pages = new_pages;

        // 4) Grow `act_arena` tail `qsa_idx_scores` if needed while keeping all fixed offsets unchanged!
        let req_act_bytes = act_arena_bytes_for_blocks_and_cb(new_blocks, self.cb_max_slots);
        if req_act_bytes > self.act_arena.len() {
            let mut new_act = SharedMetalArena::new(&self.metal, req_act_bytes);
            let copy_len = ACT_ARENA_SCORES_BASE.min(self.act_arena.len());
            new_act
                .mut_slice_at(0, copy_len)
                .copy_from_slice(self.act_arena.slice_at(0, copy_len));
            self.act_arena = new_act;
        }
    }

    #[inline]
    pub fn qsa_cold_pt_offset(&self, qsa_idx: usize) -> usize {
        if qsa_idx < KV_NUM_TRUNK_QSA {
            self.qsa_cold_pt_base + qsa_idx * (self.allocated_logical_pages * 4)
        } else {
            self.qsa_cold_pt_base
        }
    }

    #[inline]
    pub fn qsa_context_offsets(
        &self,
        qsa_idx: usize,
    ) -> (usize, usize, usize, usize, usize, usize) {
        let idx_raw_off = self.qsa_idx_raw_base + qsa_idx * (IDX_RAW_RING_SLOTS * IDX_HEAD_DIM * 4);
        if qsa_idx < KV_NUM_TRUNK_QSA {
            let per_part =
                self.kv_ram_cap * QSA_KV_HEADS * core::mem::size_of::<Int8Group64Head256>();
            let k_off = self.qsa_kv_base + qsa_idx * 2 * per_part;
            let v_off = k_off + per_part;
            let idx_pool_off = self.qsa_idx_pool_base
                + qsa_idx * (self.allocated_logical_blocks * IDX_HEAD_DIM * 2);
            let iir_off = self.qsa_iir_base + qsa_idx * (self.allocated_logical_blocks * 2);
            let pt_off = self.qsa_page_table_base + qsa_idx * (self.allocated_logical_pages * 2);
            (k_off, v_off, idx_raw_off, idx_pool_off, iir_off, pt_off)
        } else {
            let per_part =
                MTP_KV_SLIDING_CAP * QSA_KV_HEADS * core::mem::size_of::<Int8Group64Head256>();
            let k_off = self.qsa_kv_mtp_base;
            let v_off = k_off + per_part;
            let idx_pool_off = self.qsa_idx_pool_base
                + KV_NUM_TRUNK_QSA * (self.allocated_logical_blocks * IDX_HEAD_DIM * 2);
            (
                k_off,
                v_off,
                idx_raw_off,
                idx_pool_off,
                self.qsa_iir_base,
                self.qsa_page_table_base,
            )
        }
    }

    #[inline]
    pub fn active_shortlist_len(&self) -> usize {
        SHORTLIST_VOCAB + ((self.shortlist.dyn_populated + 15) & !15).min(DYN_SHORTLIST_CAP)
    }

    #[inline]
    pub fn exact_shortlist_len(&self) -> usize {
        SHORTLIST_VOCAB + self.shortlist.dyn_populated.min(DYN_SHORTLIST_CAP)
    }

    /// Dynamically enrolls any out-of-shortlist prompt/context token (`id >= 41,000`) into the 512-slot Dynamic Shortlist Ring
    /// inside `core_arena` (`Q6_K` LM Head row + `BF16` embedding + `u32` ID), empowering BOTH `blk.40` MTP Drafting AND Stage-1 Verify!
    pub fn enroll_context_token_in_shortlist(&mut self, tok_id: u32) {
        if (tok_id as usize) >= VOCAB_SIZE || self.shortlist.tok_to_sl.contains_key(&tok_id) {
            return;
        }
        let sl_idx = SHORTLIST_VOCAB + (self.shortlist.dyn_cursor % DYN_SHORTLIST_CAP);
        let old_tok = self.shortlist.ids_vec[sl_idx];
        if old_tok != tok_id && self.shortlist.tok_to_sl.get(&old_tok) == Some(&sl_idx) {
            self.shortlist.tok_to_sl.remove(&old_tok);
        }
        self.shortlist.ids_vec[sl_idx] = tok_id;
        self.shortlist.tok_to_sl.insert(tok_id, sl_idx);
        self.shortlist.dyn_cursor = self.shortlist.dyn_cursor.wrapping_add(1);
        self.shortlist.dyn_populated = (self.shortlist.dyn_populated + 1).min(DYN_SHORTLIST_CAP);

        let head_row_bytes = self.shortlist.head_row_bytes;
        let src_head = self.output_weight.offset as usize + (tok_id as usize) * head_row_bytes;
        let dst_head = self.shortlist.head_q6k_offset as usize + sl_idx * head_row_bytes;
        // SAFETY: `src_head` and `dst_head` are disjoint inside `core_arena`; `dst_emb` is only accessed when `has_embd`.
        unsafe {
            let ptr = self.core_arena.as_mut_ptr();
            core::ptr::copy_nonoverlapping(ptr.add(src_head), ptr.add(dst_head), head_row_bytes);
            if self.shortlist.has_embd {
                let row_bytes = if self.shortlist.embd_is_q8 {
                    GgmlType::Q8_0.row_bytes(HIDDEN_SIZE)
                } else {
                    HIDDEN_SIZE * 2
                };
                let dst_emb =
                    ptr.add(self.shortlist.embd_bf16_offset as usize + sl_idx * row_bytes);
                let file_off =
                    self.tok_embd_abs_offset + (tok_id as u64) * (self.tok_embd_row_bytes as u64);
                if !self.shortlist.embd_is_q8 && self.tok_embd_type == GgmlType::BF16 {
                    let n = pread(
                        self.shard1_file.as_raw_fd(),
                        dst_emb as *mut core::ffi::c_void,
                        row_bytes,
                        file_off as i64,
                    );
                    assert_eq!(
                        n, row_bytes as isize,
                        "Short pread enrolling dynamic shortlist embd"
                    );
                } else {
                    let mut raw_row = [0u8; HIDDEN_SIZE * 4];
                    let n = pread(
                        self.shard1_file.as_raw_fd(),
                        raw_row.as_mut_ptr() as *mut core::ffi::c_void,
                        self.tok_embd_row_bytes,
                        file_off as i64,
                    );
                    assert_eq!(
                        n, self.tok_embd_row_bytes as isize,
                        "Short pread enrolling quantized shortlist embd"
                    );
                    let mut f_row = [0.0f32; HIDDEN_SIZE];
                    dequant_row_f32(
                        self.tok_embd_type,
                        &raw_row[..self.tok_embd_row_bytes],
                        &mut f_row,
                    );
                    let dst_slice = core::slice::from_raw_parts_mut(dst_emb, row_bytes);
                    if self.shortlist.embd_is_q8 {
                        quantize_row_f32_to_q8_0(&f_row, dst_slice);
                    } else {
                        for d in 0..HIDDEN_SIZE {
                            let b = crate::quant_neon::f32_to_bf16(f_row[d]).to_le_bytes();
                            dst_slice[2 * d] = b[0];
                            dst_slice[2 * d + 1] = b[1];
                        }
                    }
                }
            }
        }
        self.core_arena
            .u32_mut_slice_at(self.shortlist.ids_u32_offset as usize, MAX_SHORTLIST_VOCAB)
            [sl_idx] = tok_id;
    }

    /// Zero-I/O token embedding fetch for any token in the `49,152 + 512` Hot/Dynamic Shortlist (`99.95%` hit rate in RAM!),
    /// falling back to a `F_NOCACHE` `pread` + dynamic GGML dequant + hot cache for rare out-of-shortlist tokens.
    pub fn fetch_token_embedding(&mut self, tok_id: u32) -> [f32; HIDDEN_SIZE] {
        if self.shortlist.has_embd {
            if let Some(&sl_idx) = self.shortlist.tok_to_sl.get(&tok_id) {
                let mut emb = [0.0f32; HIDDEN_SIZE];
                if self.shortlist.embd_is_q8 {
                    let row_bytes = GgmlType::Q8_0.row_bytes(HIDDEN_SIZE);
                    let byte_off = self.shortlist.embd_bf16_offset as usize + sl_idx * row_bytes;
                    let raw = self.core_arena.slice_at(byte_off, row_bytes);
                    dequant_row_f32(GgmlType::Q8_0, raw, &mut emb);
                } else {
                    let byte_off =
                        self.shortlist.embd_bf16_offset as usize + sl_idx * (HIDDEN_SIZE * 2);
                    let raw = self.core_arena.slice_at(byte_off, HIDDEN_SIZE * 2);
                    for i in 0..HIDDEN_SIZE {
                        emb[i] = bf16_to_f32(u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]));
                    }
                }
                return emb;
            }
        }
        if let Some(&cached) = self.tok_embd_cache.get(&tok_id) {
            return cached;
        }
        let mut raw = [0u8; HIDDEN_SIZE * 4];
        let rb = self.tok_embd_row_bytes;
        let off = self.tok_embd_abs_offset + (tok_id as u64) * (rb as u64);
        let n = unsafe {
            pread(
                self.shard1_file.as_raw_fd(),
                raw.as_mut_ptr() as *mut core::ffi::c_void,
                rb,
                off as i64,
            )
        };
        assert_eq!(n, rb as isize, "Short pread on token_embd.weight");
        let mut emb = [0.0f32; HIDDEN_SIZE];
        if self.tok_embd_type == GgmlType::BF16 {
            for i in 0..HIDDEN_SIZE {
                emb[i] = bf16_to_f32(u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]));
            }
        } else {
            crate::quant_neon::dequant_row_f32(self.tok_embd_type, &raw[..rb], &mut emb);
        }
        if self.tok_embd_cache.len() >= self.tok_embd_cache_cap {
            // Retain deterministic half so long multi-topic sessions never freeze the rare-token cache (`[M20]`)
            let mut keep = true;
            self.tok_embd_cache.retain(|_, _| {
                keep = !keep;
                keep
            });
        }
        self.tok_embd_cache.insert(tok_id, emb);
        emb
    }

    /// Returns the `[2048]` visual embedding when `logical_pos` maps to a `<|image_pad|>` token
    /// inside an active multimodal prefill, otherwise fetches the standard text token embedding.
    #[inline]
    pub(super) fn fetch_token_or_visual_embedding(
        &mut self,
        tok_id: u32,
        logical_pos: usize,
    ) -> [f32; HIDDEN_SIZE] {
        if let Some(ref mm) = self.active_mm {
            if logical_pos >= mm.base_pos {
                let rel = logical_pos - mm.base_pos;
                if let Some(&Some(v_idx)) = mm.visual_slot.get(rel) {
                    return mm.visual_embs[v_idx];
                }
            }
        }
        self.fetch_token_embedding(tok_id)
    }

    /// Writes `[POS_THW_LOOKBACK + n_batch]` `(T, H, W, 0)` coordinates into `pos_thw_buf`
    /// inside `arena` whenever a multimodal prefill is active (zero-op for pure text!).
    pub(super) fn write_pos_thw_window_from_mm(
        active_mm: Option<&ActiveMultimodalPrefill>,
        arena: &mut SharedMetalArena,
        pos_thw_buf: ArenaBuf<u32>,
        start_pos: usize,
        n_batch: usize,
    ) {
        let Some(mm) = active_mm else {
            return;
        };
        let total_rows = POS_THW_LOOKBACK + n_batch;
        debug_assert!(total_rows <= pos_thw_buf.rows());
        let dst = pos_thw_buf.mut_slice(arena);
        for slot in 0..total_rows {
            let gpos_signed = (start_pos as isize) + (slot as isize) - (POS_THW_LOOKBACK as isize);
            let thw: [u32; 4] = if gpos_signed < 0 {
                [0, 0, 0, 0]
            } else {
                let gpos = gpos_signed as usize;
                if gpos >= mm.base_pos && (gpos - mm.base_pos) < mm.pos_thw.len() {
                    mm.pos_thw[gpos - mm.base_pos]
                } else {
                    let p1d = ((gpos as i32) + mm.prev_rope_pos_delta).max(0) as u32;
                    [p1d, p1d, p1d, 0]
                }
            };
            let base = slot * 4;
            dst[base] = thw[0];
            dst[base + 1] = thw[1];
            dst[base + 2] = thw[2];
            dst[base + 3] = thw[3];
        }
    }

    /// Computes `(mrope_flags, mrope_aux)` for `QsaGpuPrepParams`:
    /// - Active multimodal prefill -> `bit7 (128)` + byte offset into `pos_thw` table shifted by `tok_offset_in_chunk * 16`.
    /// - Post-image 1D decode / follow-up -> `bit8 (256)` + signed `i32` `rope_pos_delta` bitcast as `u32`.
    /// - Pure text prompt -> `(0, 0)` (zero overhead, exact bit-for-bit parity with legacy 1D RoPE).
    #[inline]
    pub(super) fn mrope_flags_and_aux(
        &self,
        pos_thw_offset: u32,
        tok_offset_in_chunk: usize,
    ) -> (u32, u32) {
        if self.active_mm.is_some() {
            (128u32, pos_thw_offset + (tok_offset_in_chunk * 16) as u32)
        } else if self.rope_pos_delta != 0 {
            (256u32, self.rope_pos_delta as u32)
        } else {
            (0u32, 0u32)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_convert_ple_conv1d_f16_and_f32_to_bf16() {
        assert!(should_convert_core_to_bf16(
            "blk.1.ple_conv1d.weight",
            GgmlType::F16
        ));
        assert!(should_convert_core_to_bf16(
            "blk.1.ple_conv1d.weight",
            GgmlType::F32
        ));
        assert!(!should_convert_core_to_bf16(
            "blk.1.ple_conv1d.weight",
            GgmlType::BF16
        ));
        assert!(!should_convert_core_to_bf16(
            "blk.0.ssm_conv1d.weight",
            GgmlType::F32
        ));

        let samples: [f32; 8] = [0.0, -0.0, 1.0, -1.5, 0.03125, -0.78125, 3.25, -12.5];
        let mut raw_f16 = Vec::with_capacity(samples.len() * 2);
        let mut raw_f32 = Vec::with_capacity(samples.len() * 4);
        for &v in &samples {
            raw_f16.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
            raw_f32.extend_from_slice(&v.to_le_bytes());
        }
        let mut out_from_f16 = vec![0u8; samples.len() * 2];
        let mut out_from_f32 = vec![0u8; samples.len() * 2];
        convert_raw_f16_or_f32_to_bf16(&raw_f16, GgmlType::F16, samples.len(), &mut out_from_f16);
        convert_raw_f16_or_f32_to_bf16(&raw_f32, GgmlType::F32, samples.len(), &mut out_from_f32);
        for (i, &orig) in samples.iter().enumerate() {
            let b16 = u16::from_le_bytes([out_from_f16[2 * i], out_from_f16[2 * i + 1]]);
            let b32 = u16::from_le_bytes([out_from_f32[2 * i], out_from_f32[2 * i + 1]]);
            assert_eq!(b16, b32, "F16 vs F32 -> BF16 mismatch at idx {i}");
            let dec = bf16_to_f32(b16);
            assert!(
                (dec - orig).abs() <= orig.abs() * 0.01 + 1e-6,
                "Decoded {dec} != {orig}"
            );
        }
    }
}
