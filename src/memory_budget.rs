//! Continuous parametric Unified Memory budget solver for Apple Silicon (`8 GiB -> 192 GiB`).
//!
//! Derives every allocation (`core_arena` drafter quant/subset, dynamic `4K -> 1M` KV pool,
//! `Zone 1` residual hot-slab, `Zone 2` Ping-Pong `LayerScratchRing`, `CompactActiveTiled`
//! prefill reserve, and ephemeral Stage-1 NeuralRAG headroom) continuously from observed
//! `ModelGeometry`, `DeviceProfile`, and centralized `BudgetSolverPolicy` defaults — with
//! zero hard-coded GiB cliffs.

use std::path::PathBuf;

use crate::config;
use crate::gguf::{Q4ExpHeader, PAGE_SIZE};
use crate::io_cache::{
    KvSpillPolicy, KV_CEILING_LOGICAL_SEQ, KV_CELL_BYTES, KV_COLD_RAM_BYTES_PER_TOKEN, KV_HEADS,
    KV_MAX_LOGICAL_SEQ, KV_NUM_TRUNK_QSA, PLE_BYTES_PER_CACHED_ROW,
};
use crate::metal_backend::{DeviceProfile, MacOsMemorySnapshot};
use crate::real_engine::config::{
    GDN_CONV_SLOT_BYTES, GDN_STATE_SLOT_BYTES, MAX_BATCH, PLE_CONV_SLOT_BYTES, RING_SLOTS,
    VOCAB_SIZE,
};
use crate::real_engine::{NUM_EXPERTS, NUM_TRUNK_LAYERS, TOP_K_EXPERTS, TRANSIENT_BYPASS_SLOTS};

pub const MIB_U64: u64 = 1024 * 1024;
pub const GIB_U64: u64 = 1024 * 1024 * 1024;

/// Maximum concurrent Continuous Batching sequences supported across high-RAM Apple Silicon tiers (`32` seqs / `33` ring slots).
pub const CB_HARD_MAX_SLOTS: usize = 32;
/// Exact RAM cost per additional modular GDN+Conv+PLE ring slot (`30×1MiB + 30×96KiB + 288KiB = 34.70 MB ≈ 33.09 MiB`).
pub const CB_BYTES_PER_RING_SLOT: u64 =
    (30 * GDN_STATE_SLOT_BYTES + 30 * GDN_CONV_SLOT_BYTES + PLE_CONV_SLOT_BYTES) as u64;

/// Bytes of Hot KV Pool per logical token across all 10 trunk QSA layers (`10 * 2(K+V) * 2(KVH) * 272 B = 10,880 B/tok`).
pub const KV_HOT_BYTES_PER_TOKEN: u64 = (KV_NUM_TRUNK_QSA * 2 * KV_HEADS * KV_CELL_BYTES) as u64;
/// Bytes per cached FP32 token embedding row (`2048 * 4 = 8 KiB`).
pub const TOK_EMBD_BYTES_PER_ROW: u64 = 2048 * 4;
/// Upper cap on `PleClockCache` RAM (`4 GiB` — out-of-scope to load full 10.73 GiB PLE tensor).
pub const MAX_PLE_CACHE_BYTES: u64 = 4 * GIB_U64;
/// Reserve headroom below `MTLDevice.maxBufferLength` to avoid Metal boundary rejection.
pub const METAL_BANK_SAFETY_MARGIN: u64 = 64 * MIB_U64;

/// Layer pinning priority order matching Jacobian sensitivity `kappa_l^2`:
/// Boundary Super-Blocks (`L0..L3`, `L36..L39`) -> Near-boundary (`L4..L7`, `L32..L35`) -> Interior outward-in.
pub const PIN_PRIORITY_ORDER: [usize; NUM_TRUNK_LAYERS] = [
    0, 1, 2, 3, 36, 37, 38, 39, 4, 5, 6, 7, 32, 33, 34, 35, 8, 31, 9, 30, 10, 29, 11, 28, 12, 27,
    13, 26, 14, 25, 15, 24, 16, 23, 17, 22, 18, 21, 19, 20,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum RamBudgetSpec {
    #[default]
    Auto,
    FixedBytes(u64),
}

impl RamBudgetSpec {
    pub fn display_short(&self) -> String {
        match self {
            RamBudgetSpec::Auto => "auto".to_string(),
            RamBudgetSpec::FixedBytes(b) => format!("{:.2} GiB", (*b as f64) / (GIB_U64 as f64)),
        }
    }
}

/// Parses human-friendly RAM strings: `"auto"`, `"6gb"`, `"10G"`, `"4.5gb"`, `"6144m"`, `"20"`, `"8192mib"`.
pub fn parse_ram_spec(raw: &str) -> Result<RamBudgetSpec, String> {
    let s = raw.trim().to_ascii_lowercase();
    if s.is_empty() || s == "auto" {
        return Ok(RamBudgetSpec::Auto);
    }
    let (num_str, mult): (&str, f64) = if let Some(v) = s.strip_suffix("gib") {
        (v, GIB_U64 as f64)
    } else if let Some(v) = s.strip_suffix("gb") {
        (v, GIB_U64 as f64)
    } else if let Some(v) = s.strip_suffix('g') {
        (v, GIB_U64 as f64)
    } else if let Some(v) = s.strip_suffix("mib") {
        (v, MIB_U64 as f64)
    } else if let Some(v) = s.strip_suffix("mb") {
        (v, MIB_U64 as f64)
    } else if let Some(v) = s.strip_suffix('m') {
        (v, MIB_U64 as f64)
    } else {
        (s.as_str(), GIB_U64 as f64)
    };
    let val: f64 = num_str.trim().parse().map_err(|_| {
        format!(
            "Invalid --ram value '{raw}' (expected e.g. 'auto', '6gb', '10gb', '20gb', '4.5g', '6144m')"
        )
    })?;
    if !val.is_finite() || val <= 0.0 {
        return Err(format!("--ram value must be positive, got '{raw}'"));
    }
    let bytes = (val * mult).round() as u64;
    Ok(RamBudgetSpec::FixedBytes(bytes))
}

/// Parses logical context ceilings such as `"1m"`, `"128k"`, `"65536"`, `"32k"`, `"4096"`.
pub fn parse_context_spec(raw: &str) -> Result<usize, String> {
    let s = raw.trim().to_ascii_lowercase();
    if s.is_empty() || s == "auto" {
        return Ok(KV_CEILING_LOGICAL_SEQ);
    }
    let (num_str, mult): (&str, usize) = if let Some(v) = s.strip_suffix('m') {
        (v, 1_048_576)
    } else if let Some(v) = s.strip_suffix('k') {
        (v, 1_024)
    } else {
        (s.as_str(), 1)
    };
    let val: f64 = num_str.trim().parse().map_err(|_| {
        format!("Invalid --max-context value '{raw}' (expected e.g. '1m', '128k', '32768')")
    })?;
    if !val.is_finite() || val <= 0.0 {
        return Err(format!("--max-context value must be positive, got '{raw}'"));
    }
    let tokens = ((val * mult as f64).round() as usize).clamp(1_024, KV_CEILING_LOGICAL_SEQ);
    Ok(tokens.div_ceil(256) * 256)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum DrafterMode {
    #[default]
    Auto,
    DFlash2,
    Mtp,
}

impl DrafterMode {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Self::Auto),
            "dflash" | "dflash2" | "df2" => Ok(Self::DFlash2),
            "mtp" | "blk40" | "native" => Ok(Self::Mtp),
            other => Err(format!(
                "Invalid --drafter value '{other}' (expected 'auto', 'dflash2', or 'mtp')"
            )),
        }
    }
}

/// Quantization policy for `blk.40` Native MTP drafter experts (`100%` lossless after trunk verify!).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum MtpQuantMode {
    /// Automatically quantizes `blk.40` experts to `Q2_K` when in partial-resident hybrid mode
    /// (freeing `~276 MiB` on `UD-Q4_K_M` for `Zone 1` hot trunk experts!), keeping native weights
    /// when all 40 trunk layers already fit in RAM.
    #[default]
    Auto,
    /// Always quantize `blk.40` experts to `Q2_K` (`84 B / 256` -> `252 MiB` for all 256 experts).
    Q2K,
    /// Keep native GGUF `blk.40` expert quantization (`Q4_K`/`Q6_K`/`IQ3_XXS`).
    Native,
}

impl MtpQuantMode {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Self::Auto),
            "q2" | "q2k" | "q2_k" => Ok(Self::Q2K),
            "native" | "q4" | "q4k" | "original" => Ok(Self::Native),
            other => Err(format!(
                "Invalid --mtp-quant value '{other}' (expected 'auto', 'q2k', or 'native')"
            )),
        }
    }
}

/// Centralized parametric policy constants (single source of truth, zero scattered magic cliffs).
#[derive(Clone, Copy, Debug)]
pub struct BudgetSolverPolicy {
    pub working_set_safety_ratio: f64,
    pub auto_working_set_ratio: f64,
    pub os_headroom_bytes: u64,
    pub kv_hot_share: f64,
    pub ple_share: f64,
    pub embd_share: f64,
    pub min_kv_tokens: usize,
    pub min_ple_rows: usize,
    pub min_embd_rows: usize,
    pub max_embd_rows: usize,
    pub scratch_bank_slots_default: usize,
    pub scratch_bank_slots_tight: usize,
    pub compact_tiled_act_reserve_bytes: u64,
    pub macro_act_1024_bytes: u64,
    pub rag_ephemeral_reserve_bytes: u64,
    /// Extra RAM budget automatically granted to `Zone 1` Hot Experts when exact `--top-k 8` is requested.
    pub top8_extra_ram_bytes: u64,
    /// Fraction of `Zone 1` dynamic slots reserved for the Zero-Copy SLRU `Probationary` ring when
    /// exact `--top-k 8` is active (`0.0` disables SLRU on `--top-k <= 6` or tight budgets).
    pub slru_probationary_ratio: f64,
    pub pin_min_unpinned_slots_per_layer: usize,
    pub double_buf_min_hot_slots_per_layer: usize,
    pub mtp_subset_trigger_zone1_slots: usize,
    pub mtp_min_resident_experts: usize,
}

impl Default for BudgetSolverPolicy {
    fn default() -> Self {
        Self {
            working_set_safety_ratio: 0.90,
            auto_working_set_ratio: 0.65,
            os_headroom_bytes: 2 * GIB_U64,
            kv_hot_share: 0.025,
            ple_share: 0.015,
            embd_share: 0.015,
            min_kv_tokens: 1_024,
            min_ple_rows: 65_536,
            min_embd_rows: 2_048,
            max_embd_rows: 65_536,
            scratch_bank_slots_default: 32,
            scratch_bank_slots_tight: 16,
            compact_tiled_act_reserve_bytes: 72 * MIB_U64,
            macro_act_1024_bytes: 144 * MIB_U64,
            rag_ephemeral_reserve_bytes: 220 * MIB_U64,
            top8_extra_ram_bytes: config::top8_extra_ram_bytes(),
            slru_probationary_ratio: 0.25,
            pin_min_unpinned_slots_per_layer: 84,
            double_buf_min_hot_slots_per_layer: 48,
            mtp_subset_trigger_zone1_slots: 256,
            mtp_min_resident_experts: 64,
        }
    }
}

/// Observed byte geometry read dynamically from GGUF + `.q4exp` headers BEFORE allocating `core_arena`.
#[derive(Clone, Debug)]
pub struct ModelGeometry {
    pub trunk_core_bytes: u64,
    pub mtp_core_bytes: u64,
    pub mtp_exps_native_bytes: u64,
    pub mtp_exps_q2k_bytes: u64,
    pub sl_embd_bf16_bytes: u64,
    pub sl_embd_q8_bytes: u64,
    pub dflash2_bytes: u64,
    pub has_mtp: bool,
    pub layer_strides: [usize; NUM_TRUNK_LAYERS],
}

impl ModelGeometry {
    /// Constructs geometry when `core_bytes` was already measured (legacy `compute()` compatibility).
    pub fn from_fixed_core(core_bytes: u64, layer_strides: [usize; NUM_TRUNK_LAYERS]) -> Self {
        Self {
            trunk_core_bytes: core_bytes,
            mtp_core_bytes: 0,
            mtp_exps_native_bytes: 0,
            mtp_exps_q2k_bytes: 0,
            sl_embd_bf16_bytes: 0,
            sl_embd_q8_bytes: 0,
            dflash2_bytes: 0,
            has_mtp: false,
            layer_strides,
        }
    }

    pub fn total_q4exp_bytes(&self) -> u64 {
        MemoryBudgetPlan::total_q4exp_bytes_from_strides(&self.layer_strides)
    }

    pub fn max_stride(&self) -> usize {
        self.layer_strides
            .iter()
            .copied()
            .max()
            .unwrap_or(PAGE_SIZE)
            .max(PAGE_SIZE)
    }

    pub fn avg_stride(&self) -> u64 {
        (self.total_q4exp_bytes() / ((NUM_TRUNK_LAYERS * NUM_EXPERTS) as u64)).max(PAGE_SIZE as u64)
    }

    pub fn estimated_core_bytes(
        &self,
        load_mtp_block: bool,
        mtp_use_q2k: bool,
        sl_embd_use_q8: bool,
        mtp_resident_experts: usize,
    ) -> u64 {
        if !load_mtp_block || !self.has_mtp {
            return self.trunk_core_bytes;
        }
        let exps_full = if mtp_use_q2k && self.mtp_exps_q2k_bytes > 0 {
            self.mtp_exps_q2k_bytes
        } else {
            self.mtp_exps_native_bytes
        };
        let exps_scaled = (exps_full * (mtp_resident_experts.clamp(1, NUM_EXPERTS) as u64))
            / (NUM_EXPERTS as u64);
        let sl_embd = if sl_embd_use_q8 && self.sl_embd_q8_bytes > 0 {
            self.sl_embd_q8_bytes
        } else {
            self.sl_embd_bf16_bytes
        };
        self.trunk_core_bytes + self.mtp_core_bytes + exps_scaled + sl_embd
    }
}

#[derive(Clone, Debug, Default)]
pub struct RamOverrides {
    pub ram_slots: Option<usize>,
    pub kv_ram_cap: Option<usize>,
    pub kv_cold_ram_bytes: Option<u64>,
    pub kv_spill_path: Option<PathBuf>,
    pub kv_eps_override: Option<f32>,
    pub drafter_mode: DrafterMode,
    pub mtp_quant_mode: MtpQuantMode,
    pub max_context_tokens: Option<usize>,
    pub layer_scratch_only: bool,
    pub scratch_slots_override: Option<usize>,
    pub rag_enabled: bool,
    /// Active verify top-k (`>= 8` triggers the parametric `+2 GiB` Top-8 `Zone 1` expert budget boost).
    pub verify_top_k: usize,
    /// Optional byte size of an external `.q4pred` learned expert trajectory predictor (`0` if unused).
    pub predictor_ram_bytes: u64,
    /// Optional path to a trained `.q4pred` learned expert trajectory predictor file.
    pub predictor_path: Option<PathBuf>,
    /// Optional custom path to a `DFlash2` draft GGUF checkpoint (defaults to `DFLASH2_DEFAULT_PATH`).
    pub dflash_path: Option<PathBuf>,
    /// Disable intra-layer Split Resident || Missing GPU/NVMe overlap in `Stream-2Z` (for A/B ablation).
    pub disable_split_overlap: bool,
    /// Optional cap on speculative draft tokens per pass (`1..=7`; `None` = adaptive).
    pub spec_max_draft: Option<usize>,
    /// Optional override for DFlash2 LM Head vocab (`Some(true)` = Full 248K, `Some(false)` = 49K shortlist, `None` = auto).
    pub dflash_full_vocab: Option<bool>,
    /// Optional cap on parallel NVMe `pread` reader threads (`None` = auto hardware concurrency).
    pub io_threads: Option<usize>,
    /// Optional explicit override for Continuous Batching max concurrent slots (`1..=32`; `None` = RAM-tier auto-scale).
    pub cb_max_slots: Option<usize>,
    pub force: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MacroPrefillPolicy {
    /// All 40 layers live in Metal GPU RAM: 0 staging buffers (`-664 MiB`), only `macro_act` (`~144 MiB`)!
    AllResidentZeroStaging { max_batch: usize },
    /// Standard 2-buffer overlapped NVMe + GPU Macro Prefill (`2 * max_layer + macro_act` reserved inside budget).
    DoubleBuffered {
        max_batch: usize,
        reserve_bytes: usize,
    },
    /// Low-RAM 1-buffer Macro Prefill (`1 * max_layer + macro_act` reserved).
    SingleBuffered {
        max_batch: usize,
        reserve_bytes: usize,
    },
    /// Unified 2-Zone Active-Tiled Prefill: reuses `Zone 2` Ping-Pong `LayerScratchRing` (`0 MiB` extra expert staging!),
    /// only reserves transient `MacroActLayout` (`~72 MiB`).
    CompactActiveTiled {
        max_batch: usize,
        reserve_bytes: usize,
    },
    /// Ultra-tight RAM: skip Macro Prefill temporary allocation and use `B=64` zero-staging prefill.
    DisabledB64,
}

impl MacroPrefillPolicy {
    pub fn reserve_bytes(&self) -> u64 {
        match *self {
            MacroPrefillPolicy::AllResidentZeroStaging { .. } => 144 * MIB_U64,
            MacroPrefillPolicy::DoubleBuffered { reserve_bytes, .. } => reserve_bytes as u64,
            MacroPrefillPolicy::SingleBuffered { reserve_bytes, .. } => reserve_bytes as u64,
            MacroPrefillPolicy::CompactActiveTiled { reserve_bytes, .. } => reserve_bytes as u64,
            MacroPrefillPolicy::DisabledB64 => 0,
        }
    }

    pub fn label(&self) -> String {
        match *self {
            MacroPrefillPolicy::AllResidentZeroStaging { max_batch } => {
                format!("All-Resident 0-Staging (B<={max_batch})")
            }
            MacroPrefillPolicy::DoubleBuffered { max_batch, .. } => {
                format!("Double-Buffered (B<={max_batch})")
            }
            MacroPrefillPolicy::SingleBuffered { max_batch, .. } => {
                format!("Single-Buffered Low-RAM (B<={max_batch})")
            }
            MacroPrefillPolicy::CompactActiveTiled { max_batch, .. } => {
                format!("Compact-Active-Tiled 0-Staging (B<={max_batch})")
            }
            MacroPrefillPolicy::DisabledB64 => "B=64 Zero-Staging (Ultra-Tight)".to_string(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct MemoryBudgetPlan {
    pub requested_spec: RamBudgetSpec,
    pub effective_budget_bytes: u64,
    pub top8_ram_boost_bytes: u64,
    pub safe_ceiling_bytes: u64,
    pub was_clamped: bool,
    pub clamp_reason: Option<String>,

    pub max_context_tokens: usize,
    pub effective_drafter: DrafterMode,
    pub load_mtp_block: bool,
    pub mtp_use_q2k: bool,
    pub sl_embd_use_q8: bool,
    pub mtp_resident_experts: usize,
    pub estimated_core_bytes: u64,
    pub predictor_ram_bytes: u64,
    pub rag_ephemeral_reserve_bytes: u64,

    pub fixed_floor_bytes: u64,
    pub kv_ram_cap: usize,
    pub kv_hot_bytes: u64,
    pub kv_spill_policy: KvSpillPolicy,
    pub kv_eps_override: Option<f32>,
    pub ple_cache_rows: usize,
    pub ple_cache_bytes: u64,
    pub tok_embd_cache_cap: usize,
    pub tok_embd_cache_bytes: u64,

    pub total_q4exp_bytes: u64,
    pub expert_budget_bytes: u64,
    pub all_experts_resident: bool,
    pub pinned_layer_mask: [bool; NUM_TRUNK_LAYERS],
    pub pinned_layers_count: usize,
    pub pinned_bytes: u64,
    pub dynamic_bytes: u64,
    pub layer_scratch_only: bool,
    pub scratch_bank_slots: usize,
    pub zone2_scratch_bytes: u64,
    pub zone1_hot_bytes: u64,
    pub slru_probationary_ratio: f64,
    pub transient_bypass_slots: usize,
    /// Per-bank contiguous layer splits `[start_layer, end_layer)` guaranteed `<= max_buffer_bytes - 64 MiB`.
    pub expert_bank_splits: Vec<(usize, usize)>,

    pub macro_prefill_policy: MacroPrefillPolicy,
    /// RAM-scaled Continuous Batching concurrency cap (`8` on <=20 GiB -> `16` on 24–64 GiB -> `32` on 80–192 GiB).
    pub cb_max_slots: usize,
    /// Allocated modular GDN/Conv/PLE ring slots (`max(9, cb_max_slots + 1)`).
    pub ring_slots: usize,
    /// Extra Unified Memory reserved above baseline 9-slot decode (`0 B` whenever `cb_max_slots <= 8`).
    pub cb_extra_ram_bytes: u64,
    pub estimated_steady_bytes: u64,
    pub estimated_peak_bytes: u64,
}

impl MemoryBudgetPlan {
    /// Resolves Continuous Batching max concurrent slots (`1..=32`), modular ring slots (`max(9, slots + 1)`),
    /// and exact extra Unified Memory above the baseline 9-slot budget (`0 B` whenever `slots <= 8`).
    pub fn resolve_cb_tier(
        device: &DeviceProfile,
        effective_budget_bytes: u64,
        all_experts_resident: bool,
        cb_override: Option<usize>,
    ) -> (usize, usize, u64) {
        let cb_max_slots = if let Some(ov) = cb_override {
            ov.clamp(1, CB_HARD_MAX_SLOTS)
        } else if all_experts_resident
            && device.sys_total_bytes >= 80 * GIB_U64
            && effective_budget_bytes >= 24 * GIB_U64
        {
            32
        } else if all_experts_resident
            || (device.sys_total_bytes >= 22 * GIB_U64 && effective_budget_bytes >= 14 * GIB_U64)
        {
            16
        } else {
            8
        };
        let ring_slots = RING_SLOTS.max(cb_max_slots + 1);
        let extra_ring = ((ring_slots - RING_SLOTS) as u64) * CB_BYTES_PER_RING_SLOT;
        let extra_act = if cb_max_slots > MAX_BATCH {
            ((cb_max_slots * VOCAB_SIZE * 4) as u64).div_ceil(PAGE_SIZE as u64) * (PAGE_SIZE as u64)
        } else {
            0
        };
        (cb_max_slots, ring_slots, extra_ring + extra_act)
    }
    /// Exact total bytes required to keep all 40 layers × 256 experts resident in Metal Unified Memory.
    pub fn total_q4exp_bytes_from_strides(layer_strides: &[usize; NUM_TRUNK_LAYERS]) -> u64 {
        layer_strides
            .iter()
            .map(|&s| (NUM_EXPERTS as u64) * (s as u64))
            .sum()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_q4exp_header(
        spec: RamBudgetSpec,
        overrides: RamOverrides,
        device: &DeviceProfile,
        live_mem: &MacOsMemorySnapshot,
        hdr: &Q4ExpHeader,
        core_bytes: u64,
        act_bytes: u64,
        ctx_base_bytes: u64,
    ) -> Self {
        let mut strides = [0usize; NUM_TRUNK_LAYERS];
        for (il, slot) in strides.iter_mut().enumerate() {
            *slot = hdr.layers[il].aligned_expert_stride as usize;
        }
        Self::compute(
            spec,
            overrides,
            device,
            live_mem,
            &strides,
            core_bytes,
            act_bytes,
            ctx_base_bytes,
        )
    }

    /// Legacy convenience wrapper when `core_bytes` is already fixed; delegates to the continuous `solve()`.
    #[allow(clippy::too_many_arguments)]
    pub fn compute(
        spec: RamBudgetSpec,
        overrides: RamOverrides,
        device: &DeviceProfile,
        live_mem: &MacOsMemorySnapshot,
        layer_strides: &[usize; NUM_TRUNK_LAYERS],
        core_bytes: u64,
        act_bytes: u64,
        ctx_base_bytes: u64,
    ) -> Self {
        let geom = ModelGeometry::from_fixed_core(core_bytes, *layer_strides);
        Self::solve(
            spec,
            overrides,
            device,
            live_mem,
            &geom,
            act_bytes,
            ctx_base_bytes,
            BudgetSolverPolicy::default(),
        )
    }

    /// Continuous parametric Unified Memory solver (`8 GiB -> 192 GiB`, zero hard-coded GiB cliffs).
    #[allow(clippy::too_many_arguments)]
    pub fn solve(
        spec: RamBudgetSpec,
        overrides: RamOverrides,
        device: &DeviceProfile,
        live_mem: &MacOsMemorySnapshot,
        geom: &ModelGeometry,
        act_bytes: u64,
        ctx_base_bytes: u64,
        policy: BudgetSolverPolicy,
    ) -> Self {
        let max_stride = geom.max_stride();
        let max_layer_bytes = (NUM_EXPERTS as u64) * (max_stride as u64);
        let total_q4exp_bytes = geom.total_q4exp_bytes();
        let avg_stride = geom.avg_stride();
        let max_context_tokens = overrides
            .max_context_tokens
            .unwrap_or(KV_CEILING_LOGICAL_SEQ)
            .clamp(1_024, KV_CEILING_LOGICAL_SEQ);

        // 1) Decide active drafter & whether `blk.40` MTP needs to be loaded into `core_arena`.
        let effective_drafter = match overrides.drafter_mode {
            DrafterMode::DFlash2 => DrafterMode::DFlash2,
            DrafterMode::Mtp => DrafterMode::Mtp,
            DrafterMode::Auto => {
                if geom.has_mtp {
                    DrafterMode::Mtp
                } else {
                    DrafterMode::DFlash2
                }
            }
        };
        let load_mtp_block = effective_drafter != DrafterMode::DFlash2 && geom.has_mtp;
        let dflash2_active_bytes = if effective_drafter == DrafterMode::DFlash2 {
            geom.dflash2_bytes
        } else {
            0
        };
        let rag_ephemeral_reserve_bytes = if overrides.rag_enabled {
            policy.rag_ephemeral_reserve_bytes
        } else {
            0
        };
        let predictor_ram_bytes = overrides.predictor_ram_bytes;

        // Compute minimum viable budget using the leanest valid drafter configuration + minimal Zone 2 scratch.
        let min_scratch_slots = overrides
            .scratch_slots_override
            .map(|s| s.clamp(8, 256))
            .unwrap_or(policy.scratch_bank_slots_tight);
        let min_zone2_bytes = (2 * min_scratch_slots as u64) * (max_stride as u64);
        let min_core_bytes = geom.estimated_core_bytes(
            load_mtp_block,
            overrides.mtp_quant_mode != MtpQuantMode::Native,
            load_mtp_block,
            policy.mtp_min_resident_experts,
        );
        let min_kv_bytes = (policy.min_kv_tokens as u64) * KV_HOT_BYTES_PER_TOKEN;
        let min_ple_bytes = (policy.min_ple_rows as u64) * (PLE_BYTES_PER_CACHED_ROW as u64);
        let min_embd_bytes = (policy.min_embd_rows as u64) * TOK_EMBD_BYTES_PER_ROW;
        let runtime_overhead = config::runtime_overhead_bytes();
        let min_ephemeral = policy
            .compact_tiled_act_reserve_bytes
            .max(rag_ephemeral_reserve_bytes);
        let min_viable_budget = min_core_bytes
            + predictor_ram_bytes
            + dflash2_active_bytes
            + act_bytes
            + ctx_base_bytes
            + runtime_overhead
            + min_kv_bytes
            + min_ple_bytes
            + min_embd_bytes
            + min_zone2_bytes
            + min_ephemeral;

        // Safe working-set ceiling: parametric fraction of `recommendedMaxWorkingSetSize` leaving OS headroom.
        let rec_ws_safe = ((device.recommended_working_set_bytes as f64)
            * policy.working_set_safety_ratio) as u64;
        let sys_minus_os = device
            .sys_total_bytes
            .saturating_sub(policy.os_headroom_bytes);
        let safe_ceiling_bytes = rec_ws_safe.min(sys_minus_os).max(min_viable_budget);

        let mut was_clamped = false;
        let mut clamp_reason: Option<String> = None;

        // Legacy explicit `--ram-slots` path when `--ram` is Auto.
        if let (RamBudgetSpec::Auto, Some(raw_slots)) = (spec, overrides.ram_slots) {
            let req_slots = raw_slots.max(64);
            let mtp_use_q2k =
                load_mtp_block && matches!(overrides.mtp_quant_mode, MtpQuantMode::Q2K);
            let sl_embd_use_q8 = load_mtp_block && mtp_use_q2k;
            let estimated_core_bytes =
                geom.estimated_core_bytes(load_mtp_block, mtp_use_q2k, sl_embd_use_q8, NUM_EXPERTS);
            let fixed_floor_bytes = estimated_core_bytes
                + predictor_ram_bytes
                + dflash2_active_bytes
                + act_bytes
                + ctx_base_bytes
                + runtime_overhead;
            let kv_cap =
                Self::align_kv_cap(overrides.kv_ram_cap.unwrap_or(8_192), max_context_tokens);
            let kv_hot_bytes = (kv_cap as u64) * KV_HOT_BYTES_PER_TOKEN;
            let ple_rows = 262_144usize;
            let ple_bytes = (ple_rows as u64) * (PLE_BYTES_PER_CACHED_ROW as u64);
            let embd_cap = 8_192usize;
            let embd_bytes = (embd_cap as u64) * TOK_EMBD_BYTES_PER_ROW;
            let scratch_bank_slots = overrides
                .scratch_slots_override
                .map(|s| s.clamp(8, 256))
                .unwrap_or(policy.scratch_bank_slots_default);
            let zone2_scratch_bytes = (2 * scratch_bank_slots as u64) * (max_stride as u64);
            let uniform_bytes = if overrides.layer_scratch_only {
                zone2_scratch_bytes
            } else {
                (((req_slots + TRANSIENT_BYPASS_SLOTS) as u64) * (max_stride as u64))
                    .max(zone2_scratch_bytes)
            };
            let expert_budget_bytes = uniform_bytes.min(total_q4exp_bytes);
            let all_experts_resident = expert_budget_bytes >= total_q4exp_bytes;
            let pinned_layer_mask = [all_experts_resident; NUM_TRUNK_LAYERS];
            let pinned_layers_count = if all_experts_resident {
                NUM_TRUNK_LAYERS
            } else {
                0
            };
            let pinned_bytes = if all_experts_resident {
                total_q4exp_bytes
            } else {
                0
            };
            let dynamic_bytes = expert_budget_bytes.saturating_sub(pinned_bytes);
            let final_scratch_slots = if all_experts_resident {
                0
            } else {
                scratch_bank_slots
            };
            let final_zone2_bytes = if all_experts_resident {
                0
            } else {
                zone2_scratch_bytes.min(dynamic_bytes)
            };
            let zone1_hot_bytes = dynamic_bytes.saturating_sub(final_zone2_bytes);
            let macro_prefill_policy = if all_experts_resident {
                MacroPrefillPolicy::AllResidentZeroStaging { max_batch: 1024 }
            } else {
                MacroPrefillPolicy::CompactActiveTiled {
                    max_batch: 512,
                    reserve_bytes: policy.compact_tiled_act_reserve_bytes as usize,
                }
            };
            let expert_bank_splits = Self::compute_bank_splits(
                &geom.layer_strides,
                &pinned_layer_mask,
                dynamic_bytes,
                device.max_buffer_bytes,
            );
            let (cb_max_slots, ring_slots, cb_extra_ram_bytes) = Self::resolve_cb_tier(
                device,
                fixed_floor_bytes + kv_hot_bytes + ple_bytes + embd_bytes + expert_budget_bytes,
                all_experts_resident,
                overrides.cb_max_slots,
            );
            let steady = fixed_floor_bytes
                + cb_extra_ram_bytes
                + kv_hot_bytes
                + ple_bytes
                + embd_bytes
                + expert_budget_bytes;
            let peak = steady
                + macro_prefill_policy
                    .reserve_bytes()
                    .max(rag_ephemeral_reserve_bytes);
            let kv_spill_policy =
                Self::resolve_kv_spill_policy(device, peak, kv_cap, max_context_tokens, &overrides);
            return Self {
                requested_spec: spec,
                effective_budget_bytes: peak,
                top8_ram_boost_bytes: 0,
                safe_ceiling_bytes,
                was_clamped: false,
                clamp_reason: None,
                max_context_tokens,
                effective_drafter,
                load_mtp_block,
                mtp_use_q2k,
                sl_embd_use_q8,
                mtp_resident_experts: if load_mtp_block { NUM_EXPERTS } else { 0 },
                estimated_core_bytes,
                predictor_ram_bytes,
                rag_ephemeral_reserve_bytes,
                fixed_floor_bytes,
                kv_ram_cap: kv_cap,
                kv_hot_bytes,
                kv_spill_policy,
                kv_eps_override: overrides.kv_eps_override,
                ple_cache_rows: ple_rows,
                ple_cache_bytes: ple_bytes,
                tok_embd_cache_cap: embd_cap,
                tok_embd_cache_bytes: embd_bytes,
                total_q4exp_bytes,
                expert_budget_bytes,
                all_experts_resident,
                pinned_layer_mask,
                pinned_layers_count,
                pinned_bytes,
                dynamic_bytes,
                layer_scratch_only: overrides.layer_scratch_only,
                scratch_bank_slots: final_scratch_slots,
                zone2_scratch_bytes: final_zone2_bytes,
                zone1_hot_bytes,
                slru_probationary_ratio: 0.0,
                transient_bypass_slots: if all_experts_resident {
                    0
                } else {
                    TRANSIENT_BYPASS_SLOTS
                },
                expert_bank_splits,
                macro_prefill_policy,
                cb_max_slots,
                ring_slots,
                cb_extra_ram_bytes,
                estimated_steady_bytes: steady,
                estimated_peak_bytes: peak,
            };
        }

        // 2) Resolve `effective_budget_bytes` continuously from hardware & live memory snapshot.
        // When exact `--top-k 8` is requested (and not `--layer-scratch-only`), automatically grant
        // `policy.top8_extra_ram_bytes` (`+2.00 GiB`) dedicated strictly to `Zone 1` Hot Experts
        // (still clamped safely to `safe_ceiling_bytes` unless `--ram-force` is passed!).
        let native_core_bytes =
            geom.estimated_core_bytes(load_mtp_block, false, false, NUM_EXPERTS);
        let want_top8_boost =
            overrides.verify_top_k >= TOP_K_EXPERTS && !overrides.layer_scratch_only;
        let top8_boost_req = if want_top8_boost {
            policy.top8_extra_ram_bytes
        } else {
            0
        };
        let mut top8_ram_boost_bytes: u64 = 0;
        let effective_budget_bytes: u64 = match spec {
            RamBudgetSpec::Auto => {
                let model_comfort_cap = native_core_bytes
                    + dflash2_active_bytes
                    + act_bytes
                    + ctx_base_bytes
                    + runtime_overhead
                    + total_q4exp_bytes
                    + (KV_MAX_LOGICAL_SEQ as u64) * KV_HOT_BYTES_PER_TOKEN
                    + MAX_PLE_CACHE_BYTES
                    + (policy.max_embd_rows as u64) * TOK_EMBD_BYTES_PER_ROW
                    + policy.macro_act_1024_bytes
                    + if device.sys_total_bytes >= 80 * GIB_U64 {
                        ((33 - RING_SLOTS) as u64) * CB_BYTES_PER_RING_SLOT + 32 * MIB_U64
                    } else if device.sys_total_bytes >= 22 * GIB_U64 {
                        ((17 - RING_SLOTS) as u64) * CB_BYTES_PER_RING_SLOT + 16 * MIB_U64
                    } else {
                        0
                    };
                let base_auto = ((device.recommended_working_set_bytes as f64)
                    * policy.auto_working_set_ratio) as u64;
                let mut chosen = base_auto.min(model_comfort_cap).min(safe_ceiling_bytes);

                let live_avail = live_mem.sys_avail_bytes;
                let heavy_swap =
                    live_mem.swap_used_bytes > (device.sys_total_bytes / 3).max(4 * GIB_U64);
                if live_avail > 0 {
                    let live_safe = if heavy_swap {
                        ((live_avail as f64) * 0.65) as u64 + 3 * GIB_U64
                    } else {
                        ((live_avail as f64) * 0.80) as u64 + 2 * GIB_U64
                    };
                    if live_avail < 3 * GIB_U64 || heavy_swap {
                        chosen = chosen.min(live_safe).min(6 * GIB_U64);
                    }
                }
                let base_eff = chosen.max(min_viable_budget);
                if top8_boost_req > 0 {
                    let boosted = (base_eff.saturating_add(top8_boost_req))
                        .min(model_comfort_cap)
                        .min(safe_ceiling_bytes);
                    top8_ram_boost_bytes = boosted.saturating_sub(base_eff);
                    boosted
                } else {
                    base_eff
                }
            }
            RamBudgetSpec::FixedBytes(req) => {
                let target_req = req.saturating_add(top8_boost_req);
                if target_req < min_viable_budget {
                    was_clamped = true;
                    clamp_reason = Some(format!(
                        "Requested {:.2} GiB < minimum viable {:.2} GiB (Core {:.2} + Context {:.2} + Zone2 Scratch + Overhead); raised to {:.2} GiB",
                        target_req as f64 / GIB_U64 as f64,
                        min_viable_budget as f64 / GIB_U64 as f64,
                        min_core_bytes as f64 / GIB_U64 as f64,
                        ctx_base_bytes as f64 / GIB_U64 as f64,
                        min_viable_budget as f64 / GIB_U64 as f64,
                    ));
                    min_viable_budget
                } else if !overrides.force && target_req > safe_ceiling_bytes {
                    was_clamped = true;
                    clamp_reason = Some(format!(
                        "Requested {:.2} GiB exceeds {:.0}% of Metal recommendedWorkingSet ({:.2} GiB on {:.0} GiB host); soft-clamped to {:.2} GiB (pass --ram-force to override)",
                        target_req as f64 / GIB_U64 as f64,
                        policy.working_set_safety_ratio * 100.0,
                        device.recommended_working_set_bytes as f64 / GIB_U64 as f64,
                        device.sys_total_bytes as f64 / GIB_U64 as f64,
                        safe_ceiling_bytes as f64 / GIB_U64 as f64,
                    ));
                    top8_ram_boost_bytes =
                        safe_ceiling_bytes.saturating_sub(req.min(safe_ceiling_bytes));
                    safe_ceiling_bytes
                } else {
                    top8_ram_boost_bytes = target_req.saturating_sub(req);
                    target_req
                }
            }
        };

        // 3) Check All-Resident Fast Path (ALL 10,240 Experts fit in Unified Memory -> 0 NVMe Expert I/O!)
        let all_res_core_use_q2k =
            load_mtp_block && matches!(overrides.mtp_quant_mode, MtpQuantMode::Q2K);
        let all_res_core_bytes = geom.estimated_core_bytes(
            load_mtp_block,
            all_res_core_use_q2k,
            all_res_core_use_q2k,
            NUM_EXPERTS,
        );
        let all_res_floor = all_res_core_bytes
            + predictor_ram_bytes
            + dflash2_active_bytes
            + act_bytes
            + ctx_base_bytes
            + runtime_overhead;
        let all_res_ephemeral = policy.macro_act_1024_bytes.max(rag_ephemeral_reserve_bytes);
        let min_kv_allres =
            Self::align_kv_cap(overrides.kv_ram_cap.unwrap_or(8_192), max_context_tokens);
        let all_res_min_total = all_res_floor
            + total_q4exp_bytes
            + all_res_ephemeral
            + (min_kv_allres as u64) * KV_HOT_BYTES_PER_TOKEN
            + 262_144 * (PLE_BYTES_PER_CACHED_ROW as u64)
            + 8_192 * TOK_EMBD_BYTES_PER_ROW;

        if !overrides.layer_scratch_only
            && effective_budget_bytes >= all_res_min_total
            && overrides.ram_slots.is_none()
        {
            let (mut cb_max_slots, mut ring_slots, mut cb_extra_ram_bytes) =
                Self::resolve_cb_tier(device, effective_budget_bytes, true, overrides.cb_max_slots);
            // Never knock an All-Resident config down to Partial-Resident solely for auto CB expansion.
            if overrides.cb_max_slots.is_none()
                && all_res_min_total.saturating_add(cb_extra_ram_bytes) > effective_budget_bytes
            {
                cb_max_slots = 8;
                ring_slots = RING_SLOTS;
                cb_extra_ram_bytes = 0;
            }
            let all_res_floor_cb = all_res_floor + cb_extra_ram_bytes;
            let surplus = effective_budget_bytes
                .saturating_sub(all_res_floor_cb + total_q4exp_bytes + all_res_ephemeral);
            // Continuous KV Hot scaling up to min(max_context_tokens, 128K)
            let kv_min_allres = if cb_max_slots >= 32 {
                32_768
            } else if cb_max_slots >= 16 {
                16_384
            } else {
                8_192
            }
            .min(max_context_tokens);
            let kv_ram_cap = if let Some(ov) = overrides.kv_ram_cap {
                Self::align_kv_cap(ov, max_context_tokens)
            } else {
                let kv_budget = ((surplus as f64) * 0.35) as u64;
                let raw_toks = (kv_budget / KV_HOT_BYTES_PER_TOKEN) as usize;
                let capped =
                    raw_toks.clamp(kv_min_allres, max_context_tokens.min(KV_MAX_LOGICAL_SEQ));
                Self::floor_pow2_multiple(capped, 1_024)
            };
            let kv_hot_bytes = (kv_ram_cap as u64) * KV_HOT_BYTES_PER_TOKEN;
            let rem_after_kv = surplus.saturating_sub(kv_hot_bytes);

            let embd_budget = ((rem_after_kv as f64) * 0.15) as u64;
            let tok_embd_cache_cap = Self::floor_pow2_multiple(
                ((embd_budget / TOK_EMBD_BYTES_PER_ROW) as usize)
                    .clamp(8_192, policy.max_embd_rows),
                1_024,
            );
            let tok_embd_cache_bytes = (tok_embd_cache_cap as u64) * TOK_EMBD_BYTES_PER_ROW;
            let rem_after_embd = rem_after_kv.saturating_sub(tok_embd_cache_bytes);

            let ple_budget = rem_after_embd
                .min(MAX_PLE_CACHE_BYTES)
                .max(262_144 * PLE_BYTES_PER_CACHED_ROW as u64);
            let ple_cache_rows = ((ple_budget / (PLE_BYTES_PER_CACHED_ROW as u64)) as usize).clamp(
                262_144,
                (MAX_PLE_CACHE_BYTES / (PLE_BYTES_PER_CACHED_ROW as u64)) as usize,
            );
            let ple_cache_bytes = (ple_cache_rows as u64) * (PLE_BYTES_PER_CACHED_ROW as u64);

            let pinned_layer_mask = [true; NUM_TRUNK_LAYERS];
            let expert_bank_splits = Self::compute_bank_splits(
                &geom.layer_strides,
                &pinned_layer_mask,
                0,
                device.max_buffer_bytes,
            );
            let macro_prefill_policy =
                MacroPrefillPolicy::AllResidentZeroStaging { max_batch: 1024 };
            let steady = all_res_floor_cb
                + kv_hot_bytes
                + ple_cache_bytes
                + tok_embd_cache_bytes
                + total_q4exp_bytes;
            let peak = steady + all_res_ephemeral;
            let kv_spill_policy = Self::resolve_kv_spill_policy(
                device,
                peak,
                kv_ram_cap,
                max_context_tokens,
                &overrides,
            );

            return Self {
                requested_spec: spec,
                effective_budget_bytes,
                top8_ram_boost_bytes,
                safe_ceiling_bytes,
                was_clamped,
                clamp_reason,
                max_context_tokens,
                effective_drafter,
                load_mtp_block,
                mtp_use_q2k: all_res_core_use_q2k,
                sl_embd_use_q8: all_res_core_use_q2k,
                mtp_resident_experts: if load_mtp_block { NUM_EXPERTS } else { 0 },
                estimated_core_bytes: all_res_core_bytes,
                predictor_ram_bytes,
                rag_ephemeral_reserve_bytes,
                fixed_floor_bytes: all_res_floor_cb,
                kv_ram_cap,
                kv_hot_bytes,
                kv_spill_policy,
                kv_eps_override: overrides.kv_eps_override,
                ple_cache_rows,
                ple_cache_bytes,
                tok_embd_cache_cap,
                tok_embd_cache_bytes,
                total_q4exp_bytes,
                expert_budget_bytes: total_q4exp_bytes,
                all_experts_resident: true,
                pinned_layer_mask,
                pinned_layers_count: NUM_TRUNK_LAYERS,
                pinned_bytes: total_q4exp_bytes,
                dynamic_bytes: 0,
                layer_scratch_only: false,
                scratch_bank_slots: 0,
                zone2_scratch_bytes: 0,
                zone1_hot_bytes: 0,
                slru_probationary_ratio: 0.0,
                transient_bypass_slots: 0,
                expert_bank_splits,
                macro_prefill_policy,
                cb_max_slots,
                ring_slots,
                cb_extra_ram_bytes,
                estimated_steady_bytes: steady,
                estimated_peak_bytes: peak,
            };
        }

        // 4) Partial-Resident Hybrid Path (Continuous Parametric Solver, ZERO GiB Cliffs!)
        // In partial-resident mode, `Auto` enables `blk.40 MTP-Q2` (`-276 MiB`) + `sl_embd Q8_0` (`-91 MiB`)
        // to maximize `Zone 1` hot trunk expert residency while remaining 100% lossless after verify!
        let mtp_use_q2k = load_mtp_block
            && matches!(
                overrides.mtp_quant_mode,
                MtpQuantMode::Auto | MtpQuantMode::Q2K
            );
        let sl_embd_use_q8 = load_mtp_block && geom.sl_embd_q8_bytes > 0;

        // First solve with all 256 MTP experts; if budget is ultra-tight so Zone 1 would fall below
        // `mtp_subset_trigger_zone1_slots`, smoothly trim `mtp_resident_experts` down toward `64`.
        let mut mtp_resident_experts = if load_mtp_block { NUM_EXPERTS } else { 0 };
        let core_full_mtp =
            geom.estimated_core_bytes(load_mtp_block, mtp_use_q2k, sl_embd_use_q8, NUM_EXPERTS);
        let prelim_floor = core_full_mtp
            + predictor_ram_bytes
            + dflash2_active_bytes
            + act_bytes
            + ctx_base_bytes
            + runtime_overhead;
        let prelim_surplus = effective_budget_bytes.saturating_sub(
            prelim_floor + min_ephemeral + min_kv_bytes + min_ple_bytes + min_embd_bytes,
        );
        if load_mtp_block
            && !overrides.layer_scratch_only
            && geom.mtp_exps_q2k_bytes > 0
            && prelim_surplus
                < min_zone2_bytes + (policy.mtp_subset_trigger_zone1_slots as u64) * avg_stride
        {
            let target_zone1 = (policy.mtp_subset_trigger_zone1_slots as u64) * avg_stride;
            let shortfall = (min_zone2_bytes + target_zone1).saturating_sub(prelim_surplus);
            let mtp_exp_total = if mtp_use_q2k {
                geom.mtp_exps_q2k_bytes
            } else {
                geom.mtp_exps_native_bytes
            };
            let per_mtp_exp = (mtp_exp_total / NUM_EXPERTS as u64).max(1);
            let trim_exps = shortfall.div_ceil(per_mtp_exp) as usize;
            mtp_resident_experts = NUM_EXPERTS
                .saturating_sub(trim_exps)
                .clamp(policy.mtp_min_resident_experts, NUM_EXPERTS);
        }

        let (cb_max_slots, ring_slots, cb_extra_ram_bytes) =
            Self::resolve_cb_tier(device, effective_budget_bytes, false, overrides.cb_max_slots);
        let estimated_core_bytes = geom.estimated_core_bytes(
            load_mtp_block,
            mtp_use_q2k,
            sl_embd_use_q8,
            mtp_resident_experts,
        );
        let fixed_floor_bytes = estimated_core_bytes
            + predictor_ram_bytes
            + dflash2_active_bytes
            + act_bytes
            + ctx_base_bytes
            + cb_extra_ram_bytes
            + runtime_overhead;
        let rem_total = effective_budget_bytes.saturating_sub(fixed_floor_bytes);

        // Choose Macro Prefill policy continuously based on actual layer geometry & spare headroom:
        // Only spend `2 * max_layer_bytes` on DoubleBuffered staging when plenty of surplus remains for hot experts;
        // otherwise select `CompactActiveTiled` (0 MiB extra expert staging, reuses Zone 2 Ping-Pong!).
        let double_buf_reserve = (2 * max_layer_bytes + policy.macro_act_1024_bytes) as usize;
        let double_buf_min_rem = (double_buf_reserve as u64)
            + (NUM_TRUNK_LAYERS as u64)
                * (policy.double_buf_min_hot_slots_per_layer as u64)
                * avg_stride
            + 256 * MIB_U64;
        let compact_reserve = policy.compact_tiled_act_reserve_bytes as usize;
        let macro_prefill_policy = if !overrides.layer_scratch_only
            && rem_total.saturating_sub(top8_ram_boost_bytes) >= double_buf_min_rem
        {
            MacroPrefillPolicy::DoubleBuffered {
                max_batch: 1024,
                reserve_bytes: double_buf_reserve,
            }
        } else if rem_total >= (compact_reserve as u64) + min_zone2_bytes + min_kv_bytes {
            MacroPrefillPolicy::CompactActiveTiled {
                max_batch: 512,
                reserve_bytes: compact_reserve,
            }
        } else {
            MacroPrefillPolicy::DisabledB64
        };

        // Stage-1 NeuralRAG and Stage-2 Prefill NEVER overlap in time -> peak ephemeral is `max(...)`!
        let ephemeral_peak_reserve = macro_prefill_policy
            .reserve_bytes()
            .max(rag_ephemeral_reserve_bytes);
        let steady_surplus = rem_total.saturating_sub(ephemeral_peak_reserve);

        // Continuous proportional sizing for KV hot pool, PLE clock cache, and token embedding cache.
        // Exclude `top8_ram_boost_bytes` here so 100% of the `+2 GiB` Top-8 boost goes into `Zone 1` Experts!
        let aux_surplus = steady_surplus.saturating_sub(top8_ram_boost_bytes);
        let cb_kv_floor = if cb_max_slots > MAX_BATCH {
            (cb_max_slots * 512).min(max_context_tokens.min(32_768))
        } else {
            policy.min_kv_tokens
        };
        let kv_ram_cap = if let Some(ov) = overrides.kv_ram_cap {
            Self::align_kv_cap(ov, max_context_tokens)
        } else {
            let kv_budget = ((aux_surplus as f64) * policy.kv_hot_share) as u64;
            let raw_toks = (kv_budget / KV_HOT_BYTES_PER_TOKEN) as usize;
            let clamped = raw_toks.clamp(cb_kv_floor, max_context_tokens.min(32_768));
            Self::floor_pow2_multiple(clamped, 1_024)
        };
        let kv_hot_bytes = (kv_ram_cap as u64) * KV_HOT_BYTES_PER_TOKEN;

        let ple_budget =
            (((aux_surplus as f64) * policy.ple_share) as u64).min(MAX_PLE_CACHE_BYTES);
        let ple_cache_rows = Self::floor_pow2_multiple(
            ((ple_budget / (PLE_BYTES_PER_CACHED_ROW as u64)) as usize).clamp(
                policy.min_ple_rows,
                (MAX_PLE_CACHE_BYTES / (PLE_BYTES_PER_CACHED_ROW as u64)) as usize,
            ),
            16_384,
        );
        let ple_cache_bytes = (ple_cache_rows as u64) * (PLE_BYTES_PER_CACHED_ROW as u64);

        let embd_budget = ((aux_surplus as f64) * policy.embd_share) as u64;
        let tok_embd_cache_cap = Self::floor_pow2_multiple(
            ((embd_budget / TOK_EMBD_BYTES_PER_ROW) as usize)
                .clamp(policy.min_embd_rows, policy.max_embd_rows),
            1_024,
        );
        let tok_embd_cache_bytes = (tok_embd_cache_cap as u64) * TOK_EMBD_BYTES_PER_ROW;

        let non_expert_steady =
            fixed_floor_bytes + kv_hot_bytes + ple_cache_bytes + tok_embd_cache_bytes;
        let non_expert_peak = non_expert_steady + ephemeral_peak_reserve;
        let available_expert_bytes = effective_budget_bytes.saturating_sub(non_expert_peak);

        // Size `Zone 2` Ping-Pong `LayerScratchRing` continuously from available expert pool.
        let scratch_bank_slots = if let Some(ov) = overrides.scratch_slots_override {
            ov.clamp(8, 256)
        } else if available_expert_bytes
            >= ((4 * policy.scratch_bank_slots_default) as u64) * (max_stride as u64)
        {
            policy.scratch_bank_slots_default
        } else {
            policy.scratch_bank_slots_tight
        };
        let zone2_scratch_bytes = (2 * scratch_bank_slots as u64) * (max_stride as u64);

        let expert_budget_bytes = if overrides.layer_scratch_only {
            zone2_scratch_bytes.min(total_q4exp_bytes)
        } else if let Some(req_slots) = overrides.ram_slots {
            ((((req_slots.max(64) + TRANSIENT_BYPASS_SLOTS) as u64) * (max_stride as u64))
                .max(zone2_scratch_bytes))
            .min(total_q4exp_bytes)
        } else {
            available_expert_bytes
                .max(zone2_scratch_bytes)
                .min(total_q4exp_bytes)
        };

        // Generalized Jacobian Priority Layer Pinning (`0..=36` layers) computed continuously
        // whenever remaining unpinned layers retain `>= pin_min_unpinned_slots_per_layer` + Zone 2!
        let mut pinned_layer_mask = [false; NUM_TRUNK_LAYERS];
        let mut pinned_layers_count = 0usize;
        let mut pinned_bytes = 0u64;

        if !overrides.layer_scratch_only && overrides.ram_slots.is_none() {
            for &il in &PIN_PRIORITY_ORDER {
                let lbytes = (NUM_EXPERTS as u64) * (geom.layer_strides[il] as u64);
                let next_pinned = pinned_bytes + lbytes;
                let next_unpinned = NUM_TRUNK_LAYERS - (pinned_layers_count + 1);
                if next_unpinned == 0 {
                    break;
                }
                let rem_dyn = expert_budget_bytes.saturating_sub(next_pinned);
                let min_dyn_needed = zone2_scratch_bytes
                    + (next_unpinned as u64)
                        * (policy.pin_min_unpinned_slots_per_layer as u64)
                        * avg_stride;
                if rem_dyn >= min_dyn_needed {
                    pinned_layer_mask[il] = true;
                    pinned_layers_count += 1;
                    pinned_bytes = next_pinned;
                } else {
                    break;
                }
            }
        }

        let dynamic_bytes = expert_budget_bytes.saturating_sub(pinned_bytes);
        let final_zone2_bytes = zone2_scratch_bytes.min(dynamic_bytes);
        let zone1_hot_bytes = if overrides.layer_scratch_only {
            0
        } else {
            dynamic_bytes.saturating_sub(final_zone2_bytes)
        };
        let slru_probationary_ratio = if !overrides.layer_scratch_only
            && overrides.verify_top_k >= TOP_K_EXPERTS
            && zone1_hot_bytes >= 512 * MIB_U64
        {
            // Tight-RAM Super-Hot mode (`< 3 GiB` Zone 1): reserve `60%` for Super-Hot `Protected`
            // and `40%` for the `Prefetched/Probationary` stream pool; at `>= 3 GiB` use `75/25`.
            let default_ratio = if zone1_hot_bytes < 3 * GIB_U64 {
                0.40
            } else {
                policy.slru_probationary_ratio
            };
            let ratio = std::env::var("QWEN4_SLRU_PROB_RATIO")
                .ok()
                .and_then(|v| v.parse::<f64>().ok())
                .unwrap_or(default_ratio);
            ratio.clamp(0.10, 0.65)
        } else {
            0.0
        };
        let transient_bypass_slots = if slru_probationary_ratio > 0.0 {
            0
        } else if zone1_hot_bytes < (128 * avg_stride) {
            16
        } else {
            TRANSIENT_BYPASS_SLOTS
        };

        let expert_bank_splits = Self::compute_bank_splits(
            &geom.layer_strides,
            &pinned_layer_mask,
            dynamic_bytes,
            device.max_buffer_bytes,
        );

        let steady = non_expert_steady + expert_budget_bytes;
        let peak = steady + ephemeral_peak_reserve;
        let kv_spill_policy = Self::resolve_kv_spill_policy(
            device,
            effective_budget_bytes,
            kv_ram_cap,
            max_context_tokens,
            &overrides,
        );

        Self {
            requested_spec: spec,
            effective_budget_bytes,
            top8_ram_boost_bytes,
            safe_ceiling_bytes,
            was_clamped,
            clamp_reason,
            max_context_tokens,
            effective_drafter,
            load_mtp_block,
            mtp_use_q2k,
            sl_embd_use_q8,
            mtp_resident_experts,
            estimated_core_bytes,
            predictor_ram_bytes,
            rag_ephemeral_reserve_bytes,
            fixed_floor_bytes,
            kv_ram_cap,
            kv_hot_bytes,
            kv_spill_policy,
            kv_eps_override: overrides.kv_eps_override,
            ple_cache_rows,
            ple_cache_bytes,
            tok_embd_cache_cap,
            tok_embd_cache_bytes,
            total_q4exp_bytes,
            expert_budget_bytes,
            all_experts_resident: false,
            pinned_layer_mask,
            pinned_layers_count,
            pinned_bytes,
            dynamic_bytes,
            layer_scratch_only: overrides.layer_scratch_only,
            scratch_bank_slots,
            zone2_scratch_bytes: final_zone2_bytes,
            zone1_hot_bytes,
            slru_probationary_ratio,
            transient_bypass_slots,
            expert_bank_splits,
            macro_prefill_policy,
            cb_max_slots,
            ring_slots,
            cb_extra_ram_bytes,
            estimated_steady_bytes: steady,
            estimated_peak_bytes: peak,
        }
    }

    #[inline]
    fn align_kv_cap(raw: usize, max_context_tokens: usize) -> usize {
        let clamped = raw.clamp(512, max_context_tokens);
        clamped.div_ceil(256) * 256
    }

    /// Rounds `val` down to a clean power-of-two aligned multiple (at least `unit`).
    #[inline]
    fn floor_pow2_multiple(val: usize, unit: usize) -> usize {
        let units = (val / unit).max(1);
        let p2 = 1usize << (usize::BITS - 1 - units.leading_zeros());
        p2 * unit
    }

    fn resolve_kv_spill_policy(
        device: &DeviceProfile,
        effective_budget_bytes: u64,
        kv_ram_cap: usize,
        max_context_tokens: usize,
        overrides: &RamOverrides,
    ) -> KvSpillPolicy {
        if let Some(ref path) = overrides.kv_spill_path {
            return KvSpillPolicy::ExternalSsd { path: path.clone() };
        }
        let max_cold_tokens = max_context_tokens.saturating_sub(kv_ram_cap);
        let full_cold_bytes = (max_cold_tokens as u64) * (KV_COLD_RAM_BYTES_PER_TOKEN as u64);
        // Scale cold RAM cap continuously to both host RAM and active `effective_budget_bytes`
        // so strict budget caps (e.g., `--ram 6gb`) stay bounded even during deep `32K+` non-RAG prefills!
        let host_cap =
            ((device.sys_total_bytes / 16) / MIB_U64 * MIB_U64).clamp(256 * MIB_U64, 2 * GIB_U64);
        let budget_cap =
            ((effective_budget_bytes / 24) / MIB_U64 * MIB_U64).clamp(128 * MIB_U64, 2 * GIB_U64);
        let auto_cap = host_cap.min(budget_cap);
        let cap_bytes = overrides
            .kv_cold_ram_bytes
            .unwrap_or_else(|| full_cold_bytes.min(auto_cap)) as usize;
        KvSpillPolicy::RamCompressedZeroWrite {
            max_cold_ram_bytes: cap_bytes,
        }
    }

    /// Computes contiguous per-bank layer splits `[start_l, end_l)` so EVERY Metal expert arena
    /// stays strictly `<= max_buffer_bytes - 64 MiB` (ZERO Metal shader changes!).
    pub fn compute_bank_splits(
        layer_strides: &[usize; NUM_TRUNK_LAYERS],
        pinned_layer_mask: &[bool; NUM_TRUNK_LAYERS],
        total_dynamic_bytes: u64,
        max_buffer_bytes: u64,
    ) -> Vec<(usize, usize)> {
        let bank_limit = max_buffer_bytes
            .saturating_sub(METAL_BANK_SAFETY_MARGIN)
            .max(512 * MIB_U64);

        let total_pinned: u64 = (0..NUM_TRUNK_LAYERS)
            .filter(|&l| pinned_layer_mask[l])
            .map(|l| (NUM_EXPERTS as u64) * (layer_strides[l] as u64))
            .sum();
        if total_pinned + total_dynamic_bytes <= bank_limit {
            return vec![(0, NUM_TRUNK_LAYERS)];
        }

        let unpinned_count = (0..NUM_TRUNK_LAYERS)
            .filter(|&l| !pinned_layer_mask[l])
            .count()
            .max(1) as u64;
        let dyn_per_unpinned = total_dynamic_bytes / unpinned_count;

        let mut splits = Vec::new();
        let mut start = 0usize;
        let mut acc = 0u64;
        for l in 0..NUM_TRUNK_LAYERS {
            let l_est = if pinned_layer_mask[l] {
                (NUM_EXPERTS as u64) * (layer_strides[l] as u64)
            } else {
                dyn_per_unpinned
            };
            if l > start && acc + l_est > bank_limit {
                splits.push((start, l));
                start = l;
                acc = l_est;
            } else {
                acc += l_est;
            }
        }
        splits.push((start, NUM_TRUNK_LAYERS));
        splits
    }

    pub fn print_summary(&self, device: &DeviceProfile) {
        if let Some(ref msg) = self.clamp_reason {
            println!("  [RAM Budget Guard] WARNING: {msg}");
        }
        let mode_tag = if self.all_experts_resident {
            "ALL-RESIDENT (100% 40L Experts in RAM, 0 NVMe Experts!)".to_string()
        } else if self.layer_scratch_only {
            format!(
                "PURE LAYER-SCRATCH-ONLY (Zone1 0 MiB + Zone2 2x{} slots = {:.0} MiB)",
                self.scratch_bank_slots,
                self.zone2_scratch_bytes as f64 / MIB_U64 as f64,
            )
        } else if self.pinned_layers_count > 0 {
            format!(
                "HYBRID PIN+2-ZONE ({} pinned + Zone1 {:.2} GiB + Zone2 2x{} = {:.0} MiB)",
                self.pinned_layers_count,
                self.zone1_hot_bytes as f64 / GIB_U64 as f64,
                self.scratch_bank_slots,
                self.zone2_scratch_bytes as f64 / MIB_U64 as f64,
            )
        } else {
            let slru_tag = if self.slru_probationary_ratio > 0.0 {
                format!(
                    " SLRU {:.0}/{:.0}",
                    (1.0 - self.slru_probationary_ratio) * 100.0,
                    self.slru_probationary_ratio * 100.0,
                )
            } else {
                String::new()
            };
            format!(
                "UNIFIED 2-ZONE (Zone1 {:.2} GiB{} Hot-Slab + Zone2 2x{} = {:.0} MiB Ping-Pong)",
                self.zone1_hot_bytes as f64 / GIB_U64 as f64,
                slru_tag,
                self.scratch_bank_slots,
                self.zone2_scratch_bytes as f64 / MIB_U64 as f64,
            )
        };
        let drafter_tag = if !self.load_mtp_block && self.effective_drafter == DrafterMode::DFlash2
        {
            "DFlash2 Lean (skip blk.40+sl_embd)".to_string()
        } else if self.load_mtp_block {
            format!(
                "blk.40 MTP-{} ({}/256 exps, sl_embd {})",
                if self.mtp_use_q2k { "Q2_K" } else { "Native" },
                self.mtp_resident_experts,
                if self.sl_embd_use_q8 { "Q8_0" } else { "BF16" },
            )
        } else {
            "No Drafter".to_string()
        };
        println!(
            "  [RAM Planner]    Host: {} ({:.0} GiB RAM, {}P+{}E Cores, maxBuf {:.2} GiB, recWS {:.2} GiB)",
            device.device_name,
            device.sys_total_bytes as f64 / GIB_U64 as f64,
            device.p_cores,
            device.e_cores,
            device.max_buffer_bytes as f64 / GIB_U64 as f64,
            device.recommended_working_set_bytes as f64 / GIB_U64 as f64,
        );
        let boost_tag = if self.top8_ram_boost_bytes > 0 {
            format!(
                " (+{:.2} GiB Top-8 Zone1 boost)",
                self.top8_ram_boost_bytes as f64 / GIB_U64 as f64
            )
        } else {
            String::new()
        };
        let cb_tier_desc = if self.cb_max_slots >= 32 {
            format!(
                "CB {}x (ring {}, +{:.0} MiB, steel32x64)",
                self.cb_max_slots,
                self.ring_slots,
                self.cb_extra_ram_bytes as f64 / MIB_U64 as f64
            )
        } else if self.cb_max_slots > MAX_BATCH {
            format!(
                "CB {}x (ring {}, +{:.0} MiB, tile_m16)",
                self.cb_max_slots,
                self.ring_slots,
                self.cb_extra_ram_bytes as f64 / MIB_U64 as f64
            )
        } else {
            format!(
                "CB {}x (ring {}, 0B extra, tile_m8)",
                self.cb_max_slots, self.ring_slots
            )
        };
        println!(
            "  [RAM Planner]    Budget: req={}{} -> eff={:.2} GiB | Mode: {} | Drafter: {} | Prefill: {} | {}",
            self.requested_spec.display_short(),
            boost_tag,
            self.effective_budget_bytes as f64 / GIB_U64 as f64,
            mode_tag,
            drafter_tag,
            self.macro_prefill_policy.label(),
            cb_tier_desc,
        );
        let kv_backing_desc = match &self.kv_spill_policy {
            KvSpillPolicy::RamCompressedZeroWrite { max_cold_ram_bytes } => format!(
                "ColdRAM<= {:.0} MiB (0B SSD Write)",
                (*max_cold_ram_bytes as f64) / (MIB_U64 as f64)
            ),
            KvSpillPolicy::ExternalSsd { path } => format!("ExtSSD({})", path.display()),
        };
        println!(
            "  [RAM Planner]    Alloc: Core {:.2} GiB | Experts {:.2} GiB (Banks {}) | KV {}->{}K ({:.0} MiB + {}) | PLE {}K ({:.0} MiB) | Embd {}K | Est Steady {:.2} GiB / Peak {:.2} GiB",
            self.estimated_core_bytes as f64 / GIB_U64 as f64,
            self.expert_budget_bytes as f64 / GIB_U64 as f64,
            self.expert_bank_splits.len(),
            self.kv_ram_cap,
            self.max_context_tokens / 1024,
            self.kv_hot_bytes as f64 / MIB_U64 as f64,
            kv_backing_desc,
            self.ple_cache_rows / 1024,
            self.ple_cache_bytes as f64 / MIB_U64 as f64,
            self.tok_embd_cache_cap / 1024,
            self.estimated_steady_bytes as f64 / GIB_U64 as f64,
            self.estimated_peak_bytes as f64 / GIB_U64 as f64,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn real_iq3_strides() -> [usize; NUM_TRUNK_LAYERS] {
        let mut s = [1328 * 1024usize; NUM_TRUNK_LAYERS];
        for slot in s.iter_mut().take(19) {
            *slot = 1104 * 1024;
        }
        s
    }

    fn real_q4km_geometry() -> ModelGeometry {
        // Mirrors exact header byte audit of `Qwen4-35B-A3B-UD-Q4_K_M` (~18.78 GiB experts).
        let mut strides = [1_982_464usize; NUM_TRUNK_LAYERS]; // ~1.89 MiB
        for (i, s) in strides.iter_mut().enumerate() {
            if !(4..36).contains(&i) {
                *s = 2_048_000; // ~1.95 MiB boundary
            }
        }
        ModelGeometry {
            trunk_core_bytes: 2_455 * MIB_U64,
            mtp_core_bytes: 38 * MIB_U64,
            mtp_exps_native_bytes: 528 * MIB_U64,
            mtp_exps_q2k_bytes: 252 * MIB_U64,
            sl_embd_bf16_bytes: 194 * MIB_U64,
            sl_embd_q8_bytes: 103 * MIB_U64,
            dflash2_bytes: 171 * MIB_U64,
            has_mtp: true,
            layer_strides: strides,
        }
    }

    fn clean_mem(total_gib: u64, avail_gib: u64) -> MacOsMemorySnapshot {
        MacOsMemorySnapshot {
            sys_total_bytes: total_gib * GIB_U64,
            sys_avail_bytes: avail_gib * GIB_U64,
            ..Default::default()
        }
    }

    fn dev(
        name: &str,
        total_gib: u64,
        max_buf_mib: u64,
        rec_ws_mib: u64,
        p: usize,
        e: usize,
    ) -> DeviceProfile {
        DeviceProfile {
            device_name: name.to_string(),
            sys_total_bytes: total_gib * GIB_U64,
            max_buffer_bytes: max_buf_mib * MIB_U64,
            recommended_working_set_bytes: rec_ws_mib * MIB_U64,
            p_cores: p,
            e_cores: e,
            logical_cpus: p + e,
        }
    }

    #[test]
    fn test_parse_ram_and_context_specs() {
        assert_eq!(parse_ram_spec("auto").unwrap(), RamBudgetSpec::Auto);
        assert_eq!(
            parse_ram_spec("6gb").unwrap(),
            RamBudgetSpec::FixedBytes(6 * GIB_U64)
        );
        assert_eq!(
            parse_ram_spec("4.5gb").unwrap(),
            RamBudgetSpec::FixedBytes(4608 * MIB_U64)
        );
        assert!(parse_ram_spec("0gb").is_err());

        assert_eq!(parse_context_spec("1m").unwrap(), 1_048_576);
        assert_eq!(parse_context_spec("128k").unwrap(), 131_072);
        assert_eq!(parse_context_spec("4096").unwrap(), 4_096);
        assert!(parse_context_spec("0").is_err());
    }

    #[test]
    fn test_continuous_solver_q4km_across_budgets_and_hard_cap() {
        let geom = real_q4km_geometry();
        let d = dev("Apple M3 Pro", 18, 10_230, 13_640, 6, 6);
        let policy = BudgetSolverPolicy::default();

        // 1) 6.0 GiB with MTP-Q2 + RAG enabled -> strictly <= 6.00 GiB peak, >= 1000 Zone 1 slots!
        let p6_rag = MemoryBudgetPlan::solve(
            RamBudgetSpec::FixedBytes(6 * GIB_U64),
            RamOverrides {
                rag_enabled: true,
                max_context_tokens: Some(1_048_576),
                ..Default::default()
            },
            &d,
            &clean_mem(18, 10),
            &geom,
            24 * MIB_U64,
            293 * MIB_U64,
            policy,
        );
        assert!(!p6_rag.was_clamped);
        assert!(p6_rag.mtp_use_q2k && p6_rag.sl_embd_use_q8);
        assert_eq!(p6_rag.mtp_resident_experts, 256);
        assert_eq!(p6_rag.max_context_tokens, 1_048_576);
        assert!(matches!(
            p6_rag.macro_prefill_policy,
            MacroPrefillPolicy::CompactActiveTiled { .. }
        ));
        assert!(
            p6_rag.estimated_peak_bytes <= 6 * GIB_U64,
            "6 GiB peak exceeded cap: {} > {}",
            p6_rag.estimated_peak_bytes,
            6 * GIB_U64
        );
        assert!(p6_rag.zone1_hot_bytes >= 1_900 * MIB_U64);
        assert_eq!(p6_rag.scratch_bank_slots, 32);

        // 2) 6.0 GiB with `--drafter dflash2` Lean Core -> skips blk.40 + sl_embd!
        let p6_df = MemoryBudgetPlan::solve(
            RamBudgetSpec::FixedBytes(6 * GIB_U64),
            RamOverrides {
                drafter_mode: DrafterMode::DFlash2,
                ..Default::default()
            },
            &d,
            &clean_mem(18, 10),
            &geom,
            24 * MIB_U64,
            293 * MIB_U64,
            policy,
        );
        assert!(!p6_df.load_mtp_block);
        assert!(p6_df.zone1_hot_bytes > p6_rag.zone1_hot_bytes);
        assert!(p6_df.estimated_peak_bytes <= 6 * GIB_U64);

        // 3) 4.5 GiB tight -> smoothly shrinks Zone 1 & trims MTP experts if needed, peak <= 4.5 GiB!
        let p45 = MemoryBudgetPlan::solve(
            RamBudgetSpec::FixedBytes(4_608 * MIB_U64),
            RamOverrides::default(),
            &d,
            &clean_mem(18, 10),
            &geom,
            24 * MIB_U64,
            293 * MIB_U64,
            policy,
        );
        assert!(p45.estimated_peak_bytes <= p45.effective_budget_bytes);
        assert!(p45.zone1_hot_bytes < p6_rag.zone1_hot_bytes);

        // 4) `--layer-scratch-only` -> Zone 1 == 0, pure Zone 2 Ping-Pong!
        let p_ls = MemoryBudgetPlan::solve(
            RamBudgetSpec::FixedBytes(4_608 * MIB_U64),
            RamOverrides {
                layer_scratch_only: true,
                scratch_slots_override: Some(24),
                ..Default::default()
            },
            &d,
            &clean_mem(18, 10),
            &geom,
            24 * MIB_U64,
            293 * MIB_U64,
            policy,
        );
        assert_eq!(p_ls.zone1_hot_bytes, 0);
        assert_eq!(p_ls.scratch_bank_slots, 24);
        assert!(p_ls.estimated_peak_bytes <= 4_608 * MIB_U64);
    }

    #[test]
    fn test_m1_8gb_air_ultra_tight() {
        let strides = real_iq3_strides();
        let d = dev("Apple M1", 8, 5461, 5461, 4, 4);
        let plan = MemoryBudgetPlan::compute(
            RamBudgetSpec::FixedBytes((4608 + 144) * MIB_U64),
            RamOverrides::default(),
            &d,
            &clean_mem(8, 5),
            &strides,
            2468 * MIB_U64,
            24 * MIB_U64,
            293 * MIB_U64,
        );
        assert!(!plan.was_clamped);
        assert!(!plan.all_experts_resident);
        assert!(matches!(
            plan.macro_prefill_policy,
            MacroPrefillPolicy::CompactActiveTiled { .. }
        ));
        assert!(plan.estimated_peak_bytes <= plan.effective_budget_bytes);
        assert_eq!(plan.expert_bank_splits.len(), 1);
    }

    #[test]
    fn test_m3_pro_18gb_6gb_and_10gb_and_20gb_clamp() {
        let strides = real_iq3_strides();
        let d = dev("Apple M3 Pro", 18, 10230, 13640, 6, 6);

        let p6 = MemoryBudgetPlan::compute(
            RamBudgetSpec::FixedBytes(6 * GIB_U64),
            RamOverrides::default(),
            &d,
            &clean_mem(18, 10),
            &strides,
            2468 * MIB_U64,
            24 * MIB_U64,
            293 * MIB_U64,
        );
        assert!(!p6.was_clamped);
        assert_eq!(p6.pinned_layers_count, 0);
        assert!(p6.estimated_peak_bytes <= 6 * GIB_U64);

        let p10 = MemoryBudgetPlan::compute(
            RamBudgetSpec::FixedBytes(10 * GIB_U64),
            RamOverrides::default(),
            &d,
            &clean_mem(18, 12),
            &strides,
            2468 * MIB_U64,
            24 * MIB_U64,
            293 * MIB_U64,
        );
        assert!(!p10.was_clamped);
        assert!(p10.pinned_layers_count >= 8);
        assert!(p10.pinned_layer_mask[0] && p10.pinned_layer_mask[39]);
        assert!(p10.expert_budget_bytes >= 5 * GIB_U64);

        let p20 = MemoryBudgetPlan::compute(
            RamBudgetSpec::FixedBytes(20 * GIB_U64),
            RamOverrides::default(),
            &d,
            &clean_mem(18, 12),
            &strides,
            2468 * MIB_U64,
            24 * MIB_U64,
            293 * MIB_U64,
        );
        assert!(p20.was_clamped);
        assert!(p20.effective_budget_bytes <= 12_300 * MIB_U64);
    }

    #[test]
    fn test_m3_max_36gb_all_resident_and_multibank_split() {
        let strides = real_iq3_strides();
        let d_small_buf = dev("Apple M3 Max (Tight Buf)", 36, 10230, 27648, 10, 4);
        let p20 = MemoryBudgetPlan::compute(
            RamBudgetSpec::FixedBytes(20 * GIB_U64),
            RamOverrides::default(),
            &d_small_buf,
            &clean_mem(36, 26),
            &strides,
            2468 * MIB_U64,
            24 * MIB_U64,
            293 * MIB_U64,
        );
        assert!(!p20.was_clamped);
        assert!(p20.all_experts_resident);
        assert_eq!(p20.pinned_layers_count, 40);
        assert_eq!(p20.kv_ram_cap, KV_MAX_LOGICAL_SEQ);
        assert!(p20.ple_cache_bytes <= MAX_PLE_CACHE_BYTES);
        assert!(matches!(
            p20.macro_prefill_policy,
            MacroPrefillPolicy::AllResidentZeroStaging { max_batch: 1024 }
        ));
        assert_eq!(p20.expert_bank_splits.len(), 2);
        for &(s, e) in &p20.expert_bank_splits {
            let bank_bytes: u64 = (s..e)
                .map(|l| (NUM_EXPERTS as u64) * (strides[l] as u64))
                .sum();
            assert!(bank_bytes <= d_small_buf.max_buffer_bytes - METAL_BANK_SAFETY_MARGIN);
        }

        let d_64 = dev("Apple M4 Max", 64, 43008, 49152, 12, 4);
        let p32 = MemoryBudgetPlan::compute(
            RamBudgetSpec::FixedBytes(32 * GIB_U64),
            RamOverrides::default(),
            &d_64,
            &clean_mem(64, 50),
            &strides,
            2468 * MIB_U64,
            24 * MIB_U64,
            293 * MIB_U64,
        );
        assert!(p32.all_experts_resident);
        assert_eq!(p32.expert_bank_splits.len(), 1);
        assert!(p32.ple_cache_bytes <= MAX_PLE_CACHE_BYTES);
    }

    #[test]
    fn test_auto_mode_backs_off_under_heavy_swap() {
        let strides = real_iq3_strides();
        let d = dev("Apple M3 Pro", 18, 10230, 13640, 6, 6);
        let busy_mem = MacOsMemorySnapshot {
            sys_total_bytes: 18 * GIB_U64,
            sys_avail_bytes: 1500 * MIB_U64,
            swap_used_bytes: 18 * GIB_U64,
            ..Default::default()
        };
        let p_auto = MemoryBudgetPlan::compute(
            RamBudgetSpec::Auto,
            RamOverrides::default(),
            &d,
            &busy_mem,
            &strides,
            2468 * MIB_U64,
            24 * MIB_U64,
            293 * MIB_U64,
        );
        assert!(p_auto.effective_budget_bytes <= 6 * GIB_U64);
    }

    #[test]
    fn test_top8_adds_2gb_ram_boost_strictly_to_zone1() {
        let geom = real_q4km_geometry();
        let d_m3 = dev("Apple M3 Pro", 18, 10_230, 13_640, 6, 6);
        let policy = BudgetSolverPolicy::default();

        let p6_top6 = MemoryBudgetPlan::solve(
            RamBudgetSpec::FixedBytes(6 * GIB_U64),
            RamOverrides {
                verify_top_k: 6,
                ..Default::default()
            },
            &d_m3,
            &clean_mem(18, 10),
            &geom,
            24 * MIB_U64,
            293 * MIB_U64,
            policy,
        );
        let p6_top8 = MemoryBudgetPlan::solve(
            RamBudgetSpec::FixedBytes(6 * GIB_U64),
            RamOverrides {
                verify_top_k: TOP_K_EXPERTS,
                ..Default::default()
            },
            &d_m3,
            &clean_mem(18, 10),
            &geom,
            24 * MIB_U64,
            293 * MIB_U64,
            policy,
        );
        assert_eq!(p6_top6.top8_ram_boost_bytes, 0);
        assert_eq!(p6_top6.effective_budget_bytes, 6 * GIB_U64);
        assert_eq!(p6_top6.slru_probationary_ratio, 0.0);
        assert!(!p6_top8.was_clamped);
        assert_eq!(p6_top8.top8_ram_boost_bytes, 2 * GIB_U64);
        assert_eq!(p6_top8.effective_budget_bytes, 8 * GIB_U64);
        assert!((p6_top8.slru_probationary_ratio - 0.25).abs() < 1e-6);
        assert_eq!(p6_top8.transient_bypass_slots, 0);
        assert!(p6_top8.estimated_peak_bytes <= 8 * GIB_U64);
        // 100% of the +2.00 GiB Top-8 boost MUST go into Zone 1 Experts (KV/PLE/Embd unchanged!)
        assert_eq!(p6_top8.kv_ram_cap, p6_top6.kv_ram_cap);
        assert_eq!(p6_top8.ple_cache_rows, p6_top6.ple_cache_rows);
        assert_eq!(p6_top8.tok_embd_cache_cap, p6_top6.tok_embd_cache_cap);
        assert_eq!(
            p6_top8.zone1_hot_bytes,
            p6_top6.zone1_hot_bytes + 2 * GIB_U64
        );

        // Accounting for a `14 MiB` `.q4pred` predictor MUST keep peak strictly `<= 8.00 GiB`!
        let p6_top8_pred = MemoryBudgetPlan::solve(
            RamBudgetSpec::FixedBytes(6 * GIB_U64),
            RamOverrides {
                verify_top_k: TOP_K_EXPERTS,
                predictor_ram_bytes: 14 * MIB_U64,
                ..Default::default()
            },
            &d_m3,
            &clean_mem(18, 10),
            &geom,
            24 * MIB_U64,
            293 * MIB_U64,
            policy,
        );
        assert_eq!(p6_top8_pred.predictor_ram_bytes, 14 * MIB_U64);
        assert!(p6_top8_pred.estimated_peak_bytes <= 8 * GIB_U64);
        assert_eq!(
            p6_top8_pred.zone1_hot_bytes,
            p6_top8.zone1_hot_bytes - 14 * MIB_U64
        );

        // `--layer-scratch-only` MUST NOT trigger the +2 GiB Zone 1 boost.
        let p6_ls = MemoryBudgetPlan::solve(
            RamBudgetSpec::FixedBytes(6 * GIB_U64),
            RamOverrides {
                verify_top_k: TOP_K_EXPERTS,
                layer_scratch_only: true,
                ..Default::default()
            },
            &d_m3,
            &clean_mem(18, 10),
            &geom,
            24 * MIB_U64,
            293 * MIB_U64,
            policy,
        );
        assert_eq!(p6_ls.top8_ram_boost_bytes, 0);
        assert_eq!(p6_ls.effective_budget_bytes, 6 * GIB_U64);

        // Tight 8 GiB host (`M1 8GB Air`) MUST clamp the +2 GiB boost safely to `safe_ceiling_bytes`.
        let d_m1 = dev("Apple M1", 8, 5_461, 5_461, 4, 4);
        let p_m1_top8 = MemoryBudgetPlan::solve(
            RamBudgetSpec::FixedBytes(4_608 * MIB_U64),
            RamOverrides {
                verify_top_k: TOP_K_EXPERTS,
                ..Default::default()
            },
            &d_m1,
            &clean_mem(8, 5),
            &geom,
            24 * MIB_U64,
            293 * MIB_U64,
            policy,
        );
        assert!(p_m1_top8.was_clamped);
        assert!(p_m1_top8.effective_budget_bytes <= p_m1_top8.safe_ceiling_bytes);
        assert!(p_m1_top8.estimated_peak_bytes <= p_m1_top8.effective_budget_bytes);
    }

    #[test]
    fn test_cb_auto_scales_slots_with_unified_memory_tiers() {
        let geom = real_q4km_geometry();
        let policy = BudgetSolverPolicy::default();

        // 1) 18 GiB M3 Pro Auto -> stays at 8 slots, ring=9, strictly 0 B extra RAM!
        let d_18 = dev("Apple M3 Pro", 18, 10_230, 13_640, 6, 6);
        let p_18 = MemoryBudgetPlan::solve(
            RamBudgetSpec::Auto,
            RamOverrides {
                verify_top_k: TOP_K_EXPERTS,
                ..Default::default()
            },
            &d_18,
            &clean_mem(18, 10),
            &geom,
            24 * MIB_U64,
            293 * MIB_U64,
            policy,
        );
        assert_eq!(p_18.cb_max_slots, 8);
        assert_eq!(p_18.ring_slots, 9);
        assert_eq!(p_18.cb_extra_ram_bytes, 0);

        // 2) 24 GiB M4 Pro (16 GiB budget) -> auto-scales to 16 slots (ring=17, tile_m16) + >=8K hot KV!
        let d_24 = dev("Apple M4 Pro", 24, 16_384, 18_432, 8, 4);
        let p_24 = MemoryBudgetPlan::solve(
            RamBudgetSpec::FixedBytes(16 * GIB_U64),
            RamOverrides::default(),
            &d_24,
            &clean_mem(24, 18),
            &geom,
            24 * MIB_U64,
            293 * MIB_U64,
            policy,
        );
        assert_eq!(p_24.cb_max_slots, 16);
        assert_eq!(p_24.ring_slots, 17);
        assert!(p_24.cb_extra_ram_bytes > 250 * MIB_U64);
        assert!(p_24.kv_ram_cap >= 8_192);

        // 3) 64 GiB M4 Max All-Resident on Q4_K_M -> auto-scales to 16 slots (ring=17) + >=16K hot KV!
        let d_64 = dev("Apple M4 Max 64G", 64, 43_008, 49_152, 12, 4);
        let p_64 = MemoryBudgetPlan::solve(
            RamBudgetSpec::Auto,
            RamOverrides::default(),
            &d_64,
            &clean_mem(64, 50),
            &geom,
            24 * MIB_U64,
            293 * MIB_U64,
            policy,
        );
        assert!(p_64.all_experts_resident);
        assert_eq!(p_64.cb_max_slots, 16);
        assert_eq!(p_64.ring_slots, 17);
        assert!(p_64.kv_ram_cap >= 16_384);

        // 3b) 36 GiB M3 Max All-Resident on Q3_K/IQ3_XXS -> auto-scales to 16 slots (ring=17) + >=16K hot KV!
        let d_36 = dev("Apple M3 Max 36G", 36, 24_576, 27_648, 10, 4);
        let p_36 = MemoryBudgetPlan::compute(
            RamBudgetSpec::Auto,
            RamOverrides::default(),
            &d_36,
            &clean_mem(36, 28),
            &real_iq3_strides(),
            2468 * MIB_U64,
            24 * MIB_U64,
            293 * MIB_U64,
        );
        assert!(p_36.all_experts_resident);
        assert_eq!(p_36.cb_max_slots, 16);
        assert_eq!(p_36.ring_slots, 17);
        assert!(p_36.kv_ram_cap >= 16_384);

        // 4) 128 GiB M3/M4 Max/Ultra All-Resident -> auto-scales to 32 slots (ring=33, steel32x64) + >=32K hot KV!
        let d_128 = dev("Apple M4 Max 128G", 128, 98_304, 98_304, 12, 4);
        let p_128 = MemoryBudgetPlan::solve(
            RamBudgetSpec::Auto,
            RamOverrides::default(),
            &d_128,
            &clean_mem(128, 100),
            &geom,
            24 * MIB_U64,
            293 * MIB_U64,
            policy,
        );
        assert!(p_128.all_experts_resident);
        assert_eq!(p_128.cb_max_slots, 32);
        assert_eq!(p_128.ring_slots, 33);
        assert!(p_128.kv_ram_cap >= 32_768);

        // 5) Explicit override (e.g. QWEN4_CB_MAX_SLOTS=16 on 18 GiB) works cleanly!
        let p_18_ov = MemoryBudgetPlan::solve(
            RamBudgetSpec::Auto,
            RamOverrides {
                verify_top_k: TOP_K_EXPERTS,
                cb_max_slots: Some(16),
                ..Default::default()
            },
            &d_18,
            &clean_mem(18, 10),
            &geom,
            24 * MIB_U64,
            293 * MIB_U64,
            policy,
        );
        assert_eq!(p_18_ov.cb_max_slots, 16);
        assert_eq!(p_18_ov.ring_slots, 17);
        assert!(p_18_ov.kv_ram_cap >= 8_192);
    }
}
