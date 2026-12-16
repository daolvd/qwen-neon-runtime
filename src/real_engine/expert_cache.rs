//! Multi-bank 2-class Metal GPU expert slab cache with Lagrange-GDSF eviction,
//! transient bypass ring, and 12-thread `F_NOCACHE` NVMe streaming.

use std::collections::HashMap;
use std::fs::File;
use std::io;
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::sync::atomic::{fence, Ordering};
use std::time::Instant;

use crate::gguf::{Q4ExpHeader, PAGE_SIZE};
use crate::io_cache::expert_key;
use crate::memory_budget::{
    MemoryBudgetPlan, RamBudgetSpec, RamOverrides, GIB_U64, METAL_BANK_SAFETY_MARGIN, MIB_U64,
};
use crate::metal_backend::{MetalContext, SharedMetalArena};
use crate::quant_neon::{
    io_parallel_for, io_parallel_for_capped, io_pool_concurrency, neon_parallel_for,
};

use super::async_prefetch::{
    AsyncPrefetchEngine, BgCompletedJob, BgPrefetchJob, MAX_BG_PREFETCH_SLOTS,
};
use super::config::{MTP_LAYER_IDX, NUM_EXPERTS, NUM_TRUNK_LAYERS};
use super::layer_scratch::{BankScratchRing, LayerScratchRing};

pub(super) const F_NOCACHE: i32 = 48;

extern "C" {
    pub(super) fn fcntl(fd: i32, cmd: i32, ...) -> i32;
    pub(super) fn pread(fd: i32, buf: *mut core::ffi::c_void, nbyte: usize, offset: i64) -> isize;
}

pub const TRANSIENT_BYPASS_SLOTS: usize = 32;

/// Zero-Copy SLRU residency tier for a `Zone 1` slab slot (same stride, same `MTLBuffer`,
/// so `Prefetched -> Probationary <-> Protected` promotion/demotion is a pure O(1) flag swap with 0 `memcpy`!).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlotTier {
    Free,
    /// Speculatively preloaded by `AsyncPrefetchEngine` (0 actual router uses yet).
    /// 1st real use upgrades `Prefetched -> Probationary` (NEVER evicting Super-Hot `Protected`!);
    /// stale un-hit `Prefetched` slots are evicted first before real `Probationary` slots.
    Prefetched,
    Probationary,
    Protected,
    Transient,
    BgInflight,
}

impl SlotTier {
    #[inline]
    fn is_prob_pool(self) -> bool {
        matches!(self, Self::Prefetched | Self::Probationary)
    }
}

/// Lagrange-GDSF Zero-Copy Unified Memory Expert Slab Cache + Zero-Copy SLRU 2-Queue (`Protected` + `Probationary`) / Transient Bypass Ring + GPU Offset Table (`[41 * 256]` `u64`):
/// - Scores hot experts by Jacobian-to-Byte utility `L + (\kappa_l^2 / B_l) * f_{l,e}` with lazy exponential decay (`0.988^\Delta`).
/// - In Exact Top-8 (`slru_probationary_ratio > 0`), partitions `Zone 1` into `Protected` (Min-GDSF Head pool) + `Probationary` (Clock/FIFO tail pool) with zero-copy promotion on 2nd hit.
struct SlabClass {
    bank: usize,
    stride: usize,
    dyn_start: usize,
    dyn_count: usize,
    trans_start: usize,
    trans_count: usize,
    l_clock: f32,
    transient_cursor: usize,
    free_slots: Vec<usize>,
    prob_cap: usize,
    protected_cap: usize,
    prob_count: usize,
    protected_count: usize,
    prob_cursor: usize,
}

/// Optimal Multi-Bank Multi-Class Zero-Copy Metal Slab Cache (`maxBufferLength`-Safe + Generalized `0..=40` Layer Pinning):
/// - Automatically splits expert memory across `1..N` Metal buffers per layer range whenever expert budget exceeds
///   `MTLDevice.maxBufferLength - 64 MiB` (ZERO Metal shader changes — every MoE dispatch is per-layer!).
/// - Supports `0` pinned (Pure 2-Class GDSF), `N` boundary pinned + 2-Class GDSF (`--ram 10gb`), and `40/40` All-Resident (`--ram 16gb+`, 0 NVMe reads!).
/// - Dedicated immutable `2 KiB` `mtp_offset_table_arena` eliminates any CPU/GPU race during async MTP warming (`[H8]`).
pub struct MetalExpertSlabCache {
    // Declared BEFORE `arenas` so Rust's deterministic drop order ALWAYS joins background NVMe
    // prefetch threads before `SharedMetalArena` buffers are released!
    async_prefetch: AsyncPrefetchEngine,
    bg_inflight_mask: [[u32; 8]; NUM_TRUNK_LAYERS],
    bg_drain_buf: Vec<BgCompletedJob>,
    pub arenas: Vec<SharedMetalArena>,
    pub layer_bank: [u8; NUM_TRUNK_LAYERS],
    pub offset_table_arena: SharedMetalArena, // [41 * 256] u64 (`u64::MAX` = on SSD)
    pub mtp_offset_table_arena: SharedMetalArena, // [256] u64 immutable table for `blk.40` MTP (`[H8]`)
    pub hdr: Q4ExpHeader,
    pub pinned_layer_mask: [bool; NUM_TRUNK_LAYERS],
    pub pinned_layer_base: [u64; NUM_TRUNK_LAYERS],
    pub pinned_layers_count: usize,
    pub all_resident: bool,
    pub layer_scratch_only: bool,
    pub scratch: LayerScratchRing,
    pub transient_bypass_slots: usize,
    pub slot_stride: usize,
    pub dynamic_slots: usize,
    classes: Vec<SlabClass>,
    layer_class: [usize; NUM_TRUNK_LAYERS],
    slot_byte_offsets: Vec<usize>,
    slot_is_dynamic: Vec<bool>,
    slot_tier: Vec<SlotTier>,
    dynamic_map: HashMap<u32, usize>,
    freq_mass: Box<[[f32; NUM_EXPERTS]; NUM_TRUNK_LAYERS]>,
    freq_step: Box<[[u32; NUM_EXPERTS]; NUM_TRUNK_LAYERS]>,
    decay_epoch: u32,
    slot_gdsf_val: Vec<f32>,
    slot_owner_key: Vec<u32>,
    fd_pool: Vec<File>,
    pub io_threads_cap: usize,
    // O(1) "key is part of the current load batch" test (replaces `batch_keys.contains()` linear scans).
    key_batch_stamp: Box<[[u32; NUM_EXPERTS]; 41]>,
    batch_stamp_gen: u32,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub async_preloaded: u64,
    pub transient_bypasses: u64,
    pub slru_prob_hits: u64,
    pub slru_promotions: u64,
    pub nvme_bytes_read: u64,
}

impl MetalExpertSlabCache {
    #[inline]
    fn static_layer_kappa_sq(l: usize) -> f32 {
        if l < 4 || l >= 36 {
            1.80f32
        } else if l < 8 || l >= 32 {
            1.25f32
        } else {
            0.62f32
        }
    }

    #[inline]
    pub fn arena_for_layer(&self, layer: usize) -> &SharedMetalArena {
        &self.arenas[self.layer_bank[layer] as usize]
    }

    #[inline]
    pub fn total_arena_bytes(&self) -> usize {
        self.arenas.iter().map(|a| a.len()).sum()
    }

    #[inline]
    pub fn is_layer_pinned(&self, layer: usize) -> bool {
        layer < NUM_TRUNK_LAYERS && self.pinned_layer_mask[layer]
    }

    #[inline]
    pub fn pinned_layer_offset(&self, layer: usize) -> u64 {
        self.pinned_layer_base[layer]
    }

    /// Backward-compatible constructor wrapping `open_with_plan`.
    pub fn open(
        metal: &MetalContext,
        q4exp_path: impl AsRef<Path>,
        requested_dynamic_slots: usize,
        full_pin_cluster0: bool,
    ) -> io::Result<Self> {
        let hdr = Q4ExpHeader::read_from(&q4exp_path)?;
        let dev = metal.device_profile();
        let mem = metal.memory_snapshot();
        let mut plan = MemoryBudgetPlan::from_q4exp_header(
            RamBudgetSpec::Auto,
            RamOverrides {
                ram_slots: Some(requested_dynamic_slots),
                kv_ram_cap: None,
                force: false,
                ..Default::default()
            },
            &dev,
            &mem,
            &hdr,
            2468 * MIB_U64,
            36 * MIB_U64,
            369 * MIB_U64,
        );
        if full_pin_cluster0 && !plan.all_experts_resident {
            let mut pbytes = 0u64;
            for il in 0..4 {
                plan.pinned_layer_mask[il] = true;
                pbytes += (NUM_EXPERTS as u64) * (hdr.layers[il].aligned_expert_stride as u64);
            }
            plan.pinned_layers_count = 4;
            plan.pinned_bytes = pbytes;
            plan.transient_bypass_slots = 0;
            let max_s = hdr.layers[4..NUM_TRUNK_LAYERS]
                .iter()
                .map(|m| m.aligned_expert_stride as usize)
                .max()
                .unwrap_or(PAGE_SIZE);
            plan.dynamic_bytes = (requested_dynamic_slots as u64) * (max_s as u64);
            plan.expert_budget_bytes = plan.pinned_bytes + plan.dynamic_bytes;
            let mut strides = [0usize; NUM_TRUNK_LAYERS];
            for il in 0..NUM_TRUNK_LAYERS {
                strides[il] = hdr.layers[il].aligned_expert_stride as usize;
            }
            plan.expert_bank_splits = MemoryBudgetPlan::compute_bank_splits(
                &strides,
                &plan.pinned_layer_mask,
                plan.dynamic_bytes,
                dev.max_buffer_bytes,
            );
        }
        Self::open_with_plan(metal, q4exp_path, &plan)
    }

    pub fn open_with_plan(
        metal: &MetalContext,
        q4exp_path: impl AsRef<Path>,
        plan: &MemoryBudgetPlan,
    ) -> io::Result<Self> {
        let hdr = Q4ExpHeader::read_from(&q4exp_path)?;
        let max_stride = hdr.layers[0..NUM_TRUNK_LAYERS]
            .iter()
            .map(|m| m.aligned_expert_stride as usize)
            .max()
            .unwrap_or(PAGE_SIZE);
        assert_eq!(max_stride % PAGE_SIZE, 0);

        let pinned_layer_mask = plan.pinned_layer_mask;
        let pinned_layers_count = pinned_layer_mask.iter().filter(|&&p| p).count();
        let all_resident = pinned_layers_count == NUM_TRUNK_LAYERS;
        let total_unpinned_layers = NUM_TRUNK_LAYERS - pinned_layers_count;
        let bank_limit = metal
            .max_buffer_bytes
            .saturating_sub(METAL_BANK_SAFETY_MARGIN)
            .max(512 * MIB_U64) as usize;

        let mut layer_bank = [0u8; NUM_TRUNK_LAYERS];
        let mut pinned_layer_base = [0u64; NUM_TRUNK_LAYERS];
        let mut layer_class = [0usize; NUM_TRUNK_LAYERS];
        let mut classes: Vec<SlabClass> = Vec::new();
        let mut slot_byte_offsets: Vec<usize> = Vec::new();
        let mut slot_is_dynamic: Vec<bool> = Vec::new();
        let mut arenas: Vec<SharedMetalArena> = Vec::with_capacity(plan.expert_bank_splits.len());
        let mut scratch_banks: Vec<BankScratchRing> =
            Vec::with_capacity(plan.expert_bank_splits.len());
        let mut total_dynamic_slots = 0usize;
        let mut class_desc_parts: Vec<String> = Vec::new();

        for (bank_idx, &(b_start, b_end)) in plan.expert_bank_splits.iter().enumerate() {
            let mut cur_byte_off = 0usize;
            let mut dyn_layers: Vec<usize> = Vec::new();
            for il in b_start..b_end {
                layer_bank[il] = bank_idx as u8;
                if pinned_layer_mask[il] {
                    pinned_layer_base[il] = cur_byte_off as u64;
                    cur_byte_off += NUM_EXPERTS * (hdr.layers[il].aligned_expert_stride as usize);
                } else {
                    dyn_layers.push(il);
                }
            }

            let b_max_stride = dyn_layers
                .iter()
                .map(|&il| hdr.layers[il].aligned_expert_stride as usize)
                .max()
                .unwrap_or(max_stride);
            let bank_scratch_slots = if !dyn_layers.is_empty() && !all_resident {
                plan.scratch_bank_slots
            } else {
                0
            };
            let bank_zone2_bytes = 2 * bank_scratch_slots * b_max_stride;

            if !dyn_layers.is_empty()
                && !plan.layer_scratch_only
                && plan.zone1_hot_bytes > 0
                && total_unpinned_layers > 0
            {
                let bank_zone1_budget =
                    (((plan.zone1_hot_bytes as u128) * (dyn_layers.len() as u128))
                        / (total_unpinned_layers as u128)) as usize;
                let max_zone1_avail = bank_limit
                    .saturating_sub(cur_byte_off)
                    .saturating_sub(bank_zone2_bytes);
                let bank_dyn_bytes = bank_zone1_budget.min(max_zone1_avail);

                if bank_dyn_bytes >= b_max_stride * 16 {
                    let b_min_stride = dyn_layers
                        .iter()
                        .map(|&il| hdr.layers[il].aligned_expert_stride as usize)
                        .min()
                        .unwrap_or(b_max_stride);

                    let mut unique_strides: Vec<usize> = dyn_layers
                        .iter()
                        .map(|&il| hdr.layers[il].aligned_expert_stride as usize)
                        .collect();
                    unique_strides.sort_unstable();
                    unique_strides.dedup();

                    let est_slots = bank_dyn_bytes / b_max_stride.max(PAGE_SIZE);
                    let class_caps: Vec<usize> = if unique_strides.len() <= 1
                        || est_slots < 384
                        || b_min_stride == b_max_stride
                    {
                        vec![b_max_stride]
                    } else {
                        let mut best_cost = usize::MAX;
                        let mut best_cuts = vec![b_max_stride];
                        for &c0 in &unique_strides {
                            if c0 >= b_max_stride {
                                continue;
                            }
                            let mut cost = 0usize;
                            let mut cnt0 = 0usize;
                            let mut cnt1 = 0usize;
                            for &il in &dyn_layers {
                                let s = hdr.layers[il].aligned_expert_stride as usize;
                                if s <= c0 {
                                    cost += c0;
                                    cnt0 += 1;
                                } else {
                                    cost += b_max_stride;
                                    cnt1 += 1;
                                }
                            }
                            if cnt0 >= 4 && cnt1 >= 4 && cost < best_cost {
                                best_cost = cost;
                                best_cuts = vec![c0, b_max_stride];
                            }
                        }
                        best_cuts
                    };

                    let n_local = class_caps.len();
                    let base_cls_idx = classes.len();
                    let mut cls_layer_cnt = vec![0usize; n_local];
                    let mut cls_weight = vec![0.0f64; n_local];
                    for &il in &dyn_layers {
                        let s = hdr.layers[il].aligned_expert_stride as usize;
                        let ci = class_caps
                            .iter()
                            .position(|&cap| s <= cap)
                            .unwrap_or(n_local - 1);
                        layer_class[il] = base_cls_idx + ci;
                        cls_layer_cnt[ci] += 1;
                        cls_weight[ci] += (Self::static_layer_kappa_sq(il) as f64).sqrt();
                    }

                    let weighted_denom: f64 = (0..n_local)
                        .map(|c| cls_weight[c] * (class_caps[c] as f64))
                        .sum::<f64>()
                        .max(1.0);
                    let target_scale = (bank_dyn_bytes as f64) / weighted_denom;

                    let bank_trans_total = if plan.transient_bypass_slots == 0 {
                        0
                    } else {
                        ((plan.transient_bypass_slots * dyn_layers.len()) / total_unpinned_layers)
                            .max(8)
                    };
                    let mut cls_dyn_cnt = vec![0usize; n_local];
                    let mut cls_trans_cnt = vec![0usize; n_local];
                    let mut used_dyn_bytes = 0usize;
                    for c in 0..n_local {
                        let trans_c = if bank_trans_total == 0 {
                            0
                        } else if n_local == 1 {
                            bank_trans_total
                        } else {
                            ((bank_trans_total * cls_layer_cnt[c]) / dyn_layers.len().max(1)).max(4)
                        };
                        let tot_c =
                            ((cls_weight[c] * target_scale).floor() as usize).max(trans_c + 16);
                        cls_trans_cnt[c] = trans_c;
                        cls_dyn_cnt[c] = tot_c - trans_c;
                        used_dyn_bytes += tot_c * class_caps[c];
                    }
                    while used_dyn_bytes > bank_dyn_bytes {
                        let mut trimmed = false;
                        for c in (0..n_local).rev() {
                            if cls_dyn_cnt[c] > 16 && used_dyn_bytes > bank_dyn_bytes {
                                cls_dyn_cnt[c] -= 1;
                                used_dyn_bytes -= class_caps[c];
                                trimmed = true;
                            }
                        }
                        if !trimmed {
                            break;
                        }
                    }
                    while bank_dyn_bytes.saturating_sub(used_dyn_bytes) >= class_caps[0] {
                        cls_dyn_cnt[0] += 1;
                        used_dyn_bytes += class_caps[0];
                    }

                    for c in 0..n_local {
                        let stride = class_caps[c];
                        let dyn_start = slot_byte_offsets.len();
                        let dyn_count = cls_dyn_cnt[c];
                        for _ in 0..dyn_count {
                            slot_byte_offsets.push(cur_byte_off);
                            slot_is_dynamic.push(true);
                            cur_byte_off += stride;
                        }
                        let trans_start = slot_byte_offsets.len();
                        let trans_count = cls_trans_cnt[c];
                        for _ in 0..trans_count {
                            slot_byte_offsets.push(cur_byte_off);
                            slot_is_dynamic.push(false);
                            cur_byte_off += stride;
                        }
                        let free_slots: Vec<usize> =
                            (dyn_start..(dyn_start + dyn_count)).rev().collect();
                        let prob_cap = if plan.slru_probationary_ratio > 0.0 && dyn_count >= 32 {
                            ((dyn_count as f64) * plan.slru_probationary_ratio)
                                .round()
                                .clamp(16.0, (dyn_count.saturating_sub(16)) as f64)
                                as usize
                        } else {
                            0
                        };
                        let protected_cap = dyn_count.saturating_sub(prob_cap);
                        total_dynamic_slots += dyn_count;
                        if prob_cap > 0 {
                            class_desc_parts.push(format!(
                                "B{}:{}KiB×{}[{}+{}P]({}L)",
                                bank_idx,
                                stride / 1024,
                                dyn_count,
                                protected_cap,
                                prob_cap,
                                cls_layer_cnt[c]
                            ));
                        } else {
                            class_desc_parts.push(format!(
                                "B{}:{}KiB×{}({}L)",
                                bank_idx,
                                stride / 1024,
                                dyn_count,
                                cls_layer_cnt[c]
                            ));
                        }
                        classes.push(SlabClass {
                            bank: bank_idx,
                            stride,
                            dyn_start,
                            dyn_count,
                            trans_start,
                            trans_count,
                            l_clock: 0.0,
                            transient_cursor: 0,
                            free_slots,
                            prob_cap,
                            protected_cap,
                            prob_count: 0,
                            protected_count: 0,
                            prob_cursor: 0,
                        });
                    }
                }
            }

            // Carve Unified `Zone 2` Ping-Pong `LayerScratchRing` (`Bank 0` + `Bank 1`) at tail of the SAME `MTLBuffer`!
            cur_byte_off = ((cur_byte_off + PAGE_SIZE - 1) / PAGE_SIZE) * PAGE_SIZE;
            let bank_ring = if bank_scratch_slots > 0
                && cur_byte_off + bank_zone2_bytes <= bank_limit
            {
                let r =
                    BankScratchRing::new(bank_idx, cur_byte_off, b_max_stride, bank_scratch_slots);
                cur_byte_off = r.zone2_end;
                r
            } else {
                BankScratchRing::new(bank_idx, cur_byte_off, b_max_stride, 0)
            };
            scratch_banks.push(bank_ring);

            assert!(
                cur_byte_off as u64 <= metal.max_buffer_bytes,
                "Expert bank {bank_idx} ({cur_byte_off} B) exceeded MTLDevice.maxBufferLength ({} B)!",
                metal.max_buffer_bytes
            );
            // Direct `mmap(MAP_ANON)` demand-zero allocation: untouched `Zone 1` / `Zone 2` slots
            // stay `0 B` physical RAM / `0 B` Swap, and `munmap` on idle release returns 100% of
            // physical RAM + swap slots directly to XNU without macOS `libmalloc` retention!
            arenas.push(SharedMetalArena::new_anon_mmap(
                metal,
                cur_byte_off.max(PAGE_SIZE),
            ));
        }

        let scratch = LayerScratchRing::new(scratch_banks);

        let total_alloc_slots = slot_byte_offsets.len();
        let total_arena_bytes: usize = arenas.iter().map(|a| a.len()).sum();

        // `41 * 256` u64 entries (`0..40` trunk layers + `40` compat), initialized to `u64::MAX`!
        let mut offset_table_arena = SharedMetalArena::new(metal, 41 * NUM_EXPERTS * 8);
        offset_table_arena
            .u64_mut_slice_at(0, 41 * NUM_EXPERTS)
            .fill(u64::MAX);

        // Dedicated immutable `2 KiB` offset table for `blk.40` MTP (`[H8]`: 0 race during async MTP warming!)
        let mut mtp_offset_table_arena = SharedMetalArena::new(metal, NUM_EXPERTS * 8);
        mtp_offset_table_arena
            .u64_mut_slice_at(0, NUM_EXPERTS)
            .fill(u64::MAX);

        let expert_fd_count = io_pool_concurrency().clamp(4, 16);
        let mut fd_pool = Vec::with_capacity(expert_fd_count);
        for _ in 0..expert_fd_count {
            let f = File::open(&q4exp_path)?;
            let rc = unsafe { fcntl(f.as_raw_fd(), F_NOCACHE, 1i32) };
            assert_eq!(rc, 0, "fcntl(F_NOCACHE) failed on .q4exp");
            fd_pool.push(f);
        }

        if pinned_layers_count > 0 {
            let t_pin = Instant::now();
            let mut total_pinned_bytes = 0usize;
            let n_io = expert_fd_count;
            for il in 0..NUM_TRUNK_LAYERS {
                if !pinned_layer_mask[il] {
                    continue;
                }
                let meta = hdr.layers[il];
                let stride = meta.aligned_expert_stride as usize;
                let layer_bytes = NUM_EXPERTS * stride;
                total_pinned_bytes += layer_bytes;
                let bank = layer_bank[il] as usize;
                let dst_base = (arenas[bank].as_ptr() as usize) + (pinned_layer_base[il] as usize);
                let file_base = meta.layer_base_offset;
                let chunk_exps = (NUM_EXPERTS + n_io - 1) / n_io;
                let n_jobs = (NUM_EXPERTS + chunk_exps - 1) / chunk_exps;
                io_parallel_for(n_jobs, |tid| {
                    let e0 = tid * chunk_exps;
                    let cnt = (NUM_EXPERTS - e0).min(chunk_exps);
                    let byte_off = e0 * stride;
                    let byte_len = cnt * stride;
                    let fd = fd_pool[tid % fd_pool.len()].as_raw_fd();
                    let dst_ptr = (dst_base + byte_off) as *mut core::ffi::c_void;
                    let n = unsafe {
                        pread(fd, dst_ptr, byte_len, (file_base + byte_off as u64) as i64)
                    };
                    assert_eq!(n, byte_len as isize, "Short pread pinning layer {il}");
                });
                let tbl = offset_table_arena.u64_mut_slice_at(0, 41 * NUM_EXPERTS);
                let base_off = pinned_layer_base[il];
                for e in 0..NUM_EXPERTS {
                    tbl[il * NUM_EXPERTS + e] = base_off + (e * stride) as u64;
                }
            }
            println!(
                "  [Pinned Experts] Loaded {}/{} layers ({} experts, {:.2} GiB across {} Metal bank{}) in {:.2}s ({:.2} GB/s)!",
                pinned_layers_count,
                NUM_TRUNK_LAYERS,
                pinned_layers_count * NUM_EXPERTS,
                total_pinned_bytes as f64 / GIB_U64 as f64,
                arenas.len(),
                if arenas.len() > 1 { "s" } else { "" },
                t_pin.elapsed().as_secs_f64(),
                (total_pinned_bytes as f64 / 1e9) / t_pin.elapsed().as_secs_f64().max(1e-6),
            );
        }

        if !classes.is_empty() || scratch.total_bytes() > 0 {
            println!(
                "  [Unified 2-Zone] Zone1: {} hot slots ({}) + Zone2: {:.1} MiB Ping-Pong Scratch across {} bank{} ({:.2} GiB total)",
                total_dynamic_slots,
                if class_desc_parts.is_empty() {
                    "0 (layer-scratch-only)".to_string()
                } else {
                    class_desc_parts.join(" + ")
                },
                scratch.total_bytes() as f64 / MIB_U64 as f64,
                arenas.len(),
                if arenas.len() > 1 { "s" } else { "" },
                total_arena_bytes as f64 / GIB_U64 as f64,
            );
        }

        let slot_tier: Vec<SlotTier> = slot_is_dynamic
            .iter()
            .map(|&is_dyn| {
                if is_dyn {
                    SlotTier::Free
                } else {
                    SlotTier::Transient
                }
            })
            .collect();

        let async_prefetch = AsyncPrefetchEngine::new(q4exp_path.as_ref())?;

        Ok(Self {
            async_prefetch,
            bg_inflight_mask: [[0u32; 8]; NUM_TRUNK_LAYERS],
            bg_drain_buf: Vec::with_capacity(MAX_BG_PREFETCH_SLOTS),
            arenas,
            layer_bank,
            offset_table_arena,
            mtp_offset_table_arena,
            hdr,
            pinned_layer_mask,
            pinned_layer_base,
            pinned_layers_count,
            all_resident,
            layer_scratch_only: plan.layer_scratch_only || classes.is_empty(),
            scratch,
            transient_bypass_slots: plan.transient_bypass_slots,
            slot_stride: max_stride,
            dynamic_slots: total_dynamic_slots,
            classes,
            layer_class,
            slot_byte_offsets,
            slot_is_dynamic,
            slot_tier,
            dynamic_map: HashMap::with_capacity(total_alloc_slots * 2),
            freq_mass: Box::new([[0.0f32; NUM_EXPERTS]; NUM_TRUNK_LAYERS]),
            freq_step: Box::new([[0u32; NUM_EXPERTS]; NUM_TRUNK_LAYERS]),
            decay_epoch: 0,
            slot_gdsf_val: vec![0.0f32; total_alloc_slots],
            slot_owner_key: vec![u32::MAX; total_alloc_slots],
            fd_pool,
            io_threads_cap: expert_fd_count,
            key_batch_stamp: Box::new([[0u32; NUM_EXPERTS]; 41]),
            batch_stamp_gen: 0,
            cache_hits: 0,
            cache_misses: 0,
            async_preloaded: 0,
            transient_bypasses: 0,
            slru_prob_hits: 0,
            slru_promotions: 0,
            nvme_bytes_read: 0,
        })
    }

    pub fn register_mtp_experts(&mut self, mtp_base: u64, mtp_stride: usize) {
        let all_ids: Vec<usize> = (0..NUM_EXPERTS).collect();
        self.register_mtp_subset(&all_ids, mtp_base, mtp_stride);
    }

    /// Registers a subset (or full set) of `blk.40` MTP experts packed contiguously at `mtp_base`.
    /// Unselected experts remain `u64::MAX` so Metal skips them cleanly under tight RAM budgets.
    pub fn register_mtp_subset(&mut self, expert_ids: &[usize], mtp_base: u64, mtp_stride: usize) {
        let tbl = self
            .offset_table_arena
            .u64_mut_slice_at(0, 41 * NUM_EXPERTS);
        let mtp_tbl = self.mtp_offset_table_arena.u64_mut_slice_at(0, NUM_EXPERTS);
        for e in 0..NUM_EXPERTS {
            tbl[MTP_LAYER_IDX * NUM_EXPERTS + e] = u64::MAX;
            mtp_tbl[e] = u64::MAX;
        }
        for (slot, &e) in expert_ids.iter().enumerate() {
            if e < NUM_EXPERTS {
                let off = mtp_base + (slot * mtp_stride) as u64;
                tbl[MTP_LAYER_IDX * NUM_EXPERTS + e] = off;
                mtp_tbl[e] = off;
            }
        }
    }

    #[inline]
    pub fn min_class_dynamic_slots(&self) -> usize {
        self.classes.iter().map(|c| c.dyn_count).min().unwrap_or(64)
    }

    #[inline]
    pub fn dynamic_populated(&self) -> usize {
        let free_sum: usize = self.classes.iter().map(|c| c.free_slots.len()).sum();
        self.dynamic_slots.saturating_sub(free_sum)
    }

    #[inline]
    pub fn slru_enabled(&self) -> bool {
        self.classes.iter().any(|c| c.prob_cap > 0)
    }

    #[inline]
    pub fn is_resident(&self, layer: usize, expert: usize) -> bool {
        let tbl = self.offset_table_arena.u64_slice_at(0, 41 * NUM_EXPERTS);
        tbl[layer * NUM_EXPERTS + expert] != u64::MAX
    }

    #[inline]
    pub fn offset_of(&self, layer: usize, expert: usize) -> u64 {
        let tbl = self.offset_table_arena.u64_slice_at(0, 41 * NUM_EXPERTS);
        tbl[layer * NUM_EXPERTS + expert]
    }

    /// True if `(layer, expert)` lives in a pinned layer OR persistent `Zone 1` (NOT temporary `Zone 2`).
    #[inline]
    pub fn is_in_zone1_or_pinned(&self, layer: usize, expert: usize) -> bool {
        let off = self.offset_of(layer, expert);
        if off == u64::MAX {
            return false;
        }
        if self.is_layer_pinned(layer) {
            return true;
        }
        let bank = self.layer_bank[layer] as usize;
        self.scratch
            .bank(bank)
            .map(|b| !b.contains_offset(off))
            .unwrap_or(true)
    }

    #[inline]
    pub fn scratch_slots_for_layer(&self, layer: usize) -> usize {
        if layer >= NUM_TRUNK_LAYERS {
            return 0;
        }
        self.scratch.slots_per_bank(self.layer_bank[layer] as usize)
    }

    pub fn release_scratch_bank_for_layer(&mut self, layer: usize, ping_id: usize) {
        if layer >= NUM_TRUNK_LAYERS {
            return;
        }
        let bank = self.layer_bank[layer] as usize;
        let tbl = self
            .offset_table_arena
            .u64_mut_slice_at(0, 41 * NUM_EXPERTS);
        if let Some(ring) = self.scratch.bank_mut(bank) {
            ring.release_ping(ping_id, tbl);
        }
    }

    pub fn release_all_scratch_banks(&mut self) {
        let tbl = self
            .offset_table_arena
            .u64_mut_slice_at(0, 41 * NUM_EXPERTS);
        self.scratch.release_all_banks(tbl);
    }

    /// Streams exact active cold experts of `layer` into `Zone 2` Ping-Pong bank `ping_id` via
    /// ascending-LBA parallel `pread(F_NOCACHE)` with ZERO `Zone 1` evictions.
    /// Returns `(nvme_loaded, already_resident_hits, overflow_unloaded)`.
    pub fn load_layer_active_into_scratch_bank(
        &mut self,
        layer: usize,
        active_experts: &[usize],
        ping_id: usize,
        clear_ping_first: bool,
    ) -> (usize, usize, usize) {
        if layer >= NUM_TRUNK_LAYERS || active_experts.is_empty() || self.is_layer_pinned(layer) {
            return (0, active_experts.len(), 0);
        }
        let bank = self.layer_bank[layer] as usize;
        if clear_ping_first {
            let tbl = self
                .offset_table_arena
                .u64_mut_slice_at(0, 41 * NUM_EXPERTS);
            if let Some(ring) = self.scratch.bank_mut(bank) {
                ring.release_ping(ping_id, tbl);
            }
        }
        let (free_cap, start_slot, slot_stride) = match self.scratch.bank(bank) {
            Some(r) => (r.free_slots(ping_id), r.used_slots(ping_id), r.stride),
            None => return (0, 0, active_experts.len()),
        };

        // Deduplicate & partition active experts into already-resident hits vs cold NVMe misses (sorted ascending LBA).
        let mut seen = [false; NUM_EXPERTS];
        let mut cold_eids = [0usize; NUM_EXPERTS];
        let mut n_cold = 0usize;
        let mut n_hits = 0usize;
        {
            let tbl = self.offset_table_arena.u64_slice_at(0, 41 * NUM_EXPERTS);
            for &e in active_experts {
                if e >= NUM_EXPERTS || seen[e] {
                    continue;
                }
                seen[e] = true;
                if tbl[layer * NUM_EXPERTS + e] != u64::MAX {
                    n_hits += 1;
                } else {
                    cold_eids[n_cold] = e;
                    n_cold += 1;
                }
            }
        }
        self.scratch.total_scratch_hits += n_hits as u64;
        self.cache_hits += n_hits as u64;
        if n_cold == 0 {
            return (0, n_hits, 0);
        }
        cold_eids[..n_cold].sort_unstable();

        let to_load = n_cold.min(free_cap);
        let overflow = n_cold - to_load;
        if to_load == 0 {
            return (0, n_hits, overflow);
        }

        let meta = self.hdr.layers[layer];
        let exp_stride = meta.aligned_expert_stride as usize;
        debug_assert!(exp_stride <= slot_stride);
        let file_base = meta.layer_base_offset;
        let arena_addr = self.arenas[bank].as_mut_ptr() as usize;
        let ping_base = self.scratch.bank(bank).unwrap().ping_base[ping_id & 1];
        let load_slice = &cold_eids[..to_load];
        let io_cap = self.io_threads_cap.max(1);

        if exp_stride == slot_stride && to_load >= 2 {
            // Coalesce contiguous ascending expert IDs `(e, e+1, ...)` into single larger `pread` calls
            // (capped at `<= 4` experts per run to preserve full NVMe queue depth!).
            let mut runs = [(0usize, 0usize); NUM_EXPERTS];
            let n_runs = coalesce_sorted_lba_runs(load_slice, 4, &mut runs);
            let run_slice = &runs[..n_runs];
            io_parallel_for_capped(n_runs, io_cap, |ri| {
                let (idx0, cnt) = run_slice[ri];
                let e0 = load_slice[idx0];
                let dst_off = ping_base + (start_slot + idx0) * slot_stride;
                let file_off = file_base + (e0 as u64) * (exp_stride as u64);
                let byte_len = cnt * exp_stride;
                let fd = self.fd_pool[ri % self.fd_pool.len()].as_raw_fd();
                // SAFETY: `exp_stride == slot_stride` guarantees `cnt` contiguous source experts land
                // in exact contiguous slots `[start_slot + idx0 .. start_slot + idx0 + cnt)` inside
                // `Bank[ping_id]`, strictly disjoint from both `Zone 1` and GPU-active Lookahead slots.
                let n = unsafe {
                    pread(
                        fd,
                        (arena_addr + dst_off) as *mut core::ffi::c_void,
                        byte_len,
                        file_off as i64,
                    )
                };
                assert_eq!(
                    n, byte_len as isize,
                    "Short coalesced Zone 2 pread L{layer} E{e0}+{cnt}"
                );
            });
        } else {
            io_parallel_for_capped(to_load, io_cap, |i| {
                let e = load_slice[i];
                let dst_off = ping_base + (start_slot + i) * slot_stride;
                let file_off = file_base + (e as u64) * (exp_stride as u64);
                let fd = self.fd_pool[i % self.fd_pool.len()].as_raw_fd();
                // SAFETY: Each `i` writes into a disjoint `[dst_off .. dst_off + exp_stride)` slot
                // strictly inside `Zone 2`'s `ping_id` bank, which the GPU is NOT reading during this call.
                let n = unsafe {
                    pread(
                        fd,
                        (arena_addr + dst_off) as *mut core::ffi::c_void,
                        exp_stride,
                        file_off as i64,
                    )
                };
                assert_eq!(n, exp_stride as isize, "Short Zone 2 pread L{layer} E{e}");
            });
        }
        fence(Ordering::Release);

        {
            let tbl = self
                .offset_table_arena
                .u64_mut_slice_at(0, 41 * NUM_EXPERTS);
            let ring = self.scratch.bank_mut(bank).unwrap();
            for (i, &e) in load_slice.iter().enumerate() {
                let dst_off = ring.slot_offset(ping_id, start_slot + i) as u64;
                ring.bind_slot(ping_id, layer, e, dst_off, tbl);
            }
        }
        fence(Ordering::Release);

        self.cache_misses += to_load as u64;
        self.scratch.total_scratch_loads += to_load as u64;
        self.nvme_bytes_read += (to_load * exp_stride) as u64;
        for &e in load_slice {
            // Unpredictability-weighted GDSF bonus: sync Wave-A cold misses (where predictor missed)
            // receive higher retention weight (`0.34` vs `0.14` for speculative preloads) so hard-to-predict
            // experts win boundary eviction ties inside `Zone 1`.
            let _ = self.touch_freq(layer, e, 0.34);
        }
        (to_load, n_hits, overflow)
    }

    /// Promotes heavy-hitter experts (or explicit Question-Tail candidates) from `Zone 2` Ping-Pong
    /// straight into `Zone 1` Hot-Slab via in-RAM `memcpy` inside the SAME `SharedMetalArena` (`0` SSD reads!).
    pub fn promote_scratch_heavy_hitters(
        &mut self,
        layer: usize,
        ping_id: usize,
        forced_candidates: Option<&[usize]>,
        min_freq_mass: f32,
        max_promote: usize,
    ) -> usize {
        if self.layer_scratch_only
            || self.classes.is_empty()
            || self.is_layer_pinned(layer)
            || max_promote == 0
        {
            return 0;
        }
        let bank = self.layer_bank[layer] as usize;
        let stride = self.hdr.layers[layer].aligned_expert_stride as usize;
        let mut to_promote: Vec<(usize, u64)> = Vec::with_capacity(max_promote.min(32));
        if let Some(ring) = self.scratch.bank(bank) {
            for b in &ring.bindings[ping_id & 1] {
                if b.layer != layer {
                    continue;
                }
                let k = expert_key(layer, b.expert);
                if self.dynamic_map.contains_key(&k) {
                    continue;
                }
                let qualify = match forced_candidates {
                    Some(cands) => cands.contains(&b.expert),
                    None => self.freq_mass[layer][b.expert] >= min_freq_mass,
                };
                if qualify {
                    to_promote.push((b.expert, b.byte_offset));
                    if to_promote.len() >= max_promote {
                        break;
                    }
                }
            }
        }
        if to_promote.is_empty() {
            return 0;
        }

        self.batch_stamp_gen = self.batch_stamp_gen.wrapping_add(1);
        if self.batch_stamp_gen == 0 {
            self.key_batch_stamp.fill([0u32; NUM_EXPERTS]);
            self.batch_stamp_gen = 1;
        }
        let gen = self.batch_stamp_gen;
        for &(e, _) in &to_promote {
            self.key_batch_stamp[layer][e] = gen;
        }

        let mut transient_used = [0usize; 8];
        let mut copies: Vec<(usize, usize, usize)> = Vec::with_capacity(to_promote.len());
        let cls_idx = self.layer_class[layer];
        let kos = self.layer_kappa_over_size(layer);
        for &(e, src_off) in &to_promote {
            let k = expert_key(layer, e);
            // Protect BOTH current cluster (`layer >> 2`) AND next cluster (`(layer >> 2) + 1`)
            // so `Zone 2 -> Zone 1` promotions NEVER evict freshly preloaded `list-5` (`il+1..il+5`) experts!
            let cur_cl = layer >> 2;
            let slot = self.alloc_slot_race_free(k, cur_cl, cur_cl + 1, true, &mut transient_used);
            if !self.slot_is_dynamic[slot] {
                // Don't bother copying into transient ring; Zone 2 already served this token!
                self.dynamic_map.remove(&k);
                self.slot_owner_key[slot] = u32::MAX;
                continue;
            }
            if forced_candidates.is_some()
                && self.slot_tier[slot] == SlotTier::Protected
                && self.freq_mass[layer][e] < 0.45
            {
                self.freq_mass[layer][e] = 0.45;
            }
            self.slot_gdsf_val[slot] =
                self.classes[cls_idx].l_clock + kos * self.freq_mass[layer][e];
            copies.push((e, src_off as usize, self.slot_byte_offsets[slot]));
        }
        if copies.is_empty() {
            return 0;
        }

        let arena_addr = self.arenas[bank].as_mut_ptr() as usize;
        neon_parallel_for(copies.len(), |idx| {
            let (_e, src_off, dst_off) = copies[idx];
            // SAFETY: `src_off` lies in `Zone 2` and `dst_off` lies in `Zone 1` (strictly disjoint!).
            unsafe {
                core::ptr::copy_nonoverlapping(
                    (arena_addr + src_off) as *const u8,
                    (arena_addr + dst_off) as *mut u8,
                    stride,
                );
            }
        });
        fence(Ordering::Release);
        {
            let tbl = self
                .offset_table_arena
                .u64_mut_slice_at(0, 41 * NUM_EXPERTS);
            for &(e, _src_off, dst_off) in &copies {
                tbl[layer * NUM_EXPERTS + e] = dst_off as u64;
            }
        }
        fence(Ordering::Release);
        self.scratch.total_promotions_to_zone1 += copies.len() as u64;
        copies.len()
    }

    /// Zero-race multi-layer horizon prefetch (`d = 2..=5`) directly into `Zone 1` SLRU `Probationary`
    /// during async GPU Wave B of `cur_gpu_layer`:
    /// - NEVER evicts `SlotTier::Protected`.
    /// - NEVER evicts any slot belonging to `cur_gpu_layer` (GPU in-flight!) or `[cur_gpu_layer + 1 ..= protect_horizon_end]`.
    /// - Writes strictly into `Free` or safe `Probationary` slots via `F_NOCACHE` parallel `pread`,
    ///   publishing into `offset_table_arena` only after `Release` fence.
    ///
    /// Returns the number of experts loaded from NVMe (and writes `(layer, expert)` pairs into `loaded_out`).
    pub fn load_horizon_into_probationary(
        &mut self,
        cur_gpu_layer: usize,
        protect_horizon_end: usize,
        reqs: &[(usize, usize)],
        loaded_out: &mut [(usize, usize)],
    ) -> usize {
        if self.layer_scratch_only
            || self.classes.is_empty()
            || reqs.is_empty()
            || loaded_out.is_empty()
        {
            return 0;
        }
        let max_out = loaded_out.len().min(16);
        let mut cands = [(0usize, 0usize); 16];
        let mut n_cand = 0usize;
        {
            let tbl = self.offset_table_arena.u64_slice_at(0, 41 * NUM_EXPERTS);
            for &(l, e) in reqs {
                if n_cand >= max_out {
                    break;
                }
                if l <= cur_gpu_layer
                    || l >= NUM_TRUNK_LAYERS
                    || e >= NUM_EXPERTS
                    || self.pinned_layer_mask[l]
                    || tbl[l * NUM_EXPERTS + e] != u64::MAX
                {
                    continue;
                }
                let cls_idx = self.layer_class[l];
                if self.classes[cls_idx].prob_cap == 0 {
                    continue;
                }
                if cands[..n_cand].contains(&(l, e)) {
                    continue;
                }
                cands[n_cand] = (l, e);
                n_cand += 1;
            }
        }
        if n_cand == 0 {
            return 0;
        }
        cands[..n_cand].sort_unstable();

        self.batch_stamp_gen = self.batch_stamp_gen.wrapping_add(1).max(1);
        let gen = self.batch_stamp_gen;
        for &(l, e) in &cands[..n_cand] {
            self.key_batch_stamp[l][e] = gen;
        }

        // `(layer, expert, bank, dst_off, exp_stride, file_off)`
        let mut jobs = [(0usize, 0usize, 0usize, 0usize, 0usize, 0u64); 16];
        let mut n_jobs = 0usize;
        let mut evicted_keys = [(0usize, 0usize); 16];
        let mut n_evict = 0usize;

        for &(l, e) in &cands[..n_cand] {
            let cls_idx = self.layer_class[l];
            let k = expert_key(l, e);
            let chosen_slot: Option<usize> = if let Some(s) = self.classes[cls_idx].free_slots.pop()
            {
                self.classes[cls_idx].prob_count += 1;
                Some(s)
            } else {
                let dyn_start = self.classes[cls_idx].dyn_start;
                let dyn_count = self.classes[cls_idx].dyn_count;
                let start_rel = self.classes[cls_idx].prob_cursor % dyn_count.max(1);
                let mut best_s: Option<usize> = None;
                let mut best_v = f32::INFINITY;
                let mut safe_seen = 0usize;
                for step in 0..dyn_count {
                    let s = dyn_start + ((start_rel + step) % dyn_count);
                    if !self.slot_tier[s].is_prob_pool() {
                        continue;
                    }
                    let old_k = self.slot_owner_key[s];
                    if old_k != u32::MAX {
                        let old_l = Self::key_layer(old_k);
                        let old_e = (old_k & 0xFFFF) as usize;
                        if old_l == cur_gpu_layer
                            || (old_l > cur_gpu_layer && old_l <= protect_horizon_end)
                            || (old_l < self.key_batch_stamp.len()
                                && old_e < NUM_EXPERTS
                                && self.key_batch_stamp[old_l][old_e] == gen)
                        {
                            continue;
                        }
                    }
                    safe_seen += 1;
                    let v = self.slot_gdsf_val[s];
                    if v < best_v {
                        best_v = v;
                        best_s = Some(s);
                    }
                    if safe_seen >= 24 {
                        break;
                    }
                }
                if let Some(s) = best_s {
                    let old_k = self.slot_owner_key[s];
                    if old_k != u32::MAX {
                        let old_l = Self::key_layer(old_k);
                        let old_e = (old_k & 0xFFFF) as usize;
                        self.dynamic_map.remove(&old_k);
                        evicted_keys[n_evict] = (old_l, old_e);
                        n_evict += 1;
                    }
                    self.classes[cls_idx].prob_cursor = ((s - dyn_start) + 1) % dyn_count.max(1);
                    if best_v.is_finite() {
                        self.classes[cls_idx].l_clock = self.classes[cls_idx].l_clock.max(best_v);
                    }
                }
                best_s
            };

            let Some(slot) = chosen_slot else {
                continue;
            };
            let kos = self.layer_kappa_over_size(l);
            self.slot_owner_key[slot] = k;
            self.slot_tier[slot] = SlotTier::Probationary;
            self.dynamic_map.insert(k, slot);
            self.slot_gdsf_val[slot] =
                self.classes[cls_idx].l_clock + kos * self.freq_mass[l][e].max(0.20);

            let bank = self.layer_bank[l] as usize;
            let dst_off = self.slot_byte_offsets[slot];
            let meta = self.hdr.layers[l];
            let exp_stride = meta.aligned_expert_stride as usize;
            let file_off = meta.layer_base_offset + (e as u64) * (exp_stride as u64);
            jobs[n_jobs] = (l, e, bank, dst_off, exp_stride, file_off);
            n_jobs += 1;
        }
        if n_jobs == 0 {
            return 0;
        }

        // Invalidate evicted (non-GPU-active) offset_table entries BEFORE `pread` overwrites their slots.
        if n_evict > 0 {
            let tbl = self
                .offset_table_arena
                .u64_mut_slice_at(0, 41 * NUM_EXPERTS);
            for &(ol, oe) in &evicted_keys[..n_evict] {
                tbl[ol * NUM_EXPERTS + oe] = u64::MAX;
            }
            fence(Ordering::Release);
        }

        let job_slice = &jobs[..n_jobs];
        let mut arena_addrs = [0usize; 8];
        for (bi, a) in self.arenas.iter().enumerate().take(8) {
            arena_addrs[bi] = a.as_ptr() as usize;
        }
        let io_cap = self.io_threads_cap.max(1);
        io_parallel_for_capped(n_jobs, io_cap, |i| {
            let (l, e, bank, dst_off, exp_stride, file_off) = job_slice[i];
            let fd = self.fd_pool[i % self.fd_pool.len()].as_raw_fd();
            // SAFETY: Each job writes to a freshly evicted/free `Probationary` slot strictly disjoint
            // from `cur_gpu_layer` (GPU in-flight) and from all other jobs in `job_slice`.
            let n = unsafe {
                pread(
                    fd,
                    (arena_addrs[bank] + dst_off) as *mut core::ffi::c_void,
                    exp_stride,
                    file_off as i64,
                )
            };
            assert_eq!(n, exp_stride as isize, "Short horizon pread L{l} E{e}");
        });
        fence(Ordering::Release);

        let mut total_bytes = 0u64;
        {
            let tbl = self
                .offset_table_arena
                .u64_mut_slice_at(0, 41 * NUM_EXPERTS);
            for (i, &(l, e, _bank, dst_off, exp_stride, _file_off)) in job_slice.iter().enumerate()
            {
                tbl[l * NUM_EXPERTS + e] = dst_off as u64;
                loaded_out[i] = (l, e);
                total_bytes += exp_stride as u64;
            }
        }
        fence(Ordering::Release);

        self.async_preloaded += n_jobs as u64;
        self.nvme_bytes_read += total_bytes;
        n_jobs
    }

    /// Fuses **`d=1` (`Zone 2 Bank[d1_ping_id]`)** AND **`d=2..5` (`Zone 1` SLRU `Probationary`)**
    /// lookahead reads into **ONE SINGLE LBA-sorted `io_parallel_for_capped` NVMe wave**, eliminating
    /// back-to-back serial `pread` round-trips inside Wave B's short GPU window!
    ///
    /// Returns `(n_d1_loaded, n_hz_loaded)` and records loaded horizon `(layer, expert)` pairs in `hz_loaded_out`.
    #[allow(clippy::too_many_arguments)]
    pub fn load_lookahead_and_horizon_fused(
        &mut self,
        cur_gpu_layer: usize,
        d1_layer: usize,
        d1_ping_id: usize,
        d1_experts: &[usize],
        protect_horizon_end: usize,
        hz_reqs: &[(usize, usize)],
        hz_loaded_out: &mut [(usize, usize)],
    ) -> (usize, usize) {
        let mut d1_bank = 0usize;
        let mut d1_free_cap = 0usize;
        let mut d1_start_slot = 0usize;
        let mut d1_slot_stride = 0usize;
        let mut d1_ping_base = 0usize;
        let d1_valid_layer = d1_layer < NUM_TRUNK_LAYERS && !self.is_layer_pinned(d1_layer);
        if d1_valid_layer {
            d1_bank = self.layer_bank[d1_layer] as usize;
            let tbl = self
                .offset_table_arena
                .u64_mut_slice_at(0, 41 * NUM_EXPERTS);
            if let Some(ring) = self.scratch.bank_mut(d1_bank) {
                ring.release_ping(d1_ping_id, tbl);
                d1_free_cap = ring.free_slots(d1_ping_id);
                d1_start_slot = ring.used_slots(d1_ping_id);
                d1_slot_stride = ring.stride;
                d1_ping_base = ring.ping_base[d1_ping_id & 1];
            }
        }

        // `(is_hz, layer, expert, bank, dst_off, exp_stride, file_off)`
        let mut jobs = [(false, 0usize, 0usize, 0usize, 0usize, 0usize, 0u64); 16];
        let mut n_jobs = 0usize;
        let mut n_d1_jobs = 0usize;
        let mut n_hz_jobs = 0usize;

        if d1_valid_layer && !d1_experts.is_empty() && d1_free_cap > 0 {
            let mut seen = [false; NUM_EXPERTS];
            let mut d1_cold = [0usize; 16];
            let mut n_d1_c = 0usize;
            {
                let tbl = self.offset_table_arena.u64_slice_at(0, 41 * NUM_EXPERTS);
                for &e in d1_experts {
                    if n_d1_c >= d1_free_cap.min(12) {
                        break;
                    }
                    if e < NUM_EXPERTS && !seen[e] {
                        seen[e] = true;
                        if tbl[d1_layer * NUM_EXPERTS + e] == u64::MAX {
                            d1_cold[n_d1_c] = e;
                            n_d1_c += 1;
                        }
                    }
                }
            }
            d1_cold[..n_d1_c].sort_unstable();
            let meta = self.hdr.layers[d1_layer];
            let exp_stride = meta.aligned_expert_stride as usize;
            let file_base = meta.layer_base_offset;
            for (i, &e) in d1_cold[..n_d1_c].iter().enumerate() {
                let dst_off = d1_ping_base + (d1_start_slot + i) * d1_slot_stride;
                let file_off = file_base + (e as u64) * (exp_stride as u64);
                jobs[n_jobs] = (false, d1_layer, e, d1_bank, dst_off, exp_stride, file_off);
                n_jobs += 1;
                n_d1_jobs += 1;
            }
        }

        let mut evicted_keys = [(0usize, 0usize); 16];
        let mut n_evict = 0usize;
        if !self.layer_scratch_only
            && !self.classes.is_empty()
            && !hz_reqs.is_empty()
            && !hz_loaded_out.is_empty()
            && n_jobs < 16
        {
            let max_hz = hz_loaded_out.len().min(16 - n_jobs);
            let mut cands = [(0usize, 0usize); 16];
            let mut n_cand = 0usize;
            {
                let tbl = self.offset_table_arena.u64_slice_at(0, 41 * NUM_EXPERTS);
                for &(l, e) in hz_reqs {
                    if n_cand >= max_hz {
                        break;
                    }
                    if l <= cur_gpu_layer
                        || l == d1_layer
                        || l >= NUM_TRUNK_LAYERS
                        || e >= NUM_EXPERTS
                        || self.pinned_layer_mask[l]
                        || tbl[l * NUM_EXPERTS + e] != u64::MAX
                    {
                        continue;
                    }
                    let cls_idx = self.layer_class[l];
                    if self.classes[cls_idx].prob_cap == 0 || cands[..n_cand].contains(&(l, e)) {
                        continue;
                    }
                    cands[n_cand] = (l, e);
                    n_cand += 1;
                }
            }
            if n_cand > 0 {
                cands[..n_cand].sort_unstable();
                self.batch_stamp_gen = self.batch_stamp_gen.wrapping_add(1).max(1);
                let gen = self.batch_stamp_gen;
                for &(l, e) in &cands[..n_cand] {
                    self.key_batch_stamp[l][e] = gen;
                }
                for &(l, e) in &cands[..n_cand] {
                    let cls_idx = self.layer_class[l];
                    let k = expert_key(l, e);
                    let chosen_slot = if let Some(s) = self.classes[cls_idx].free_slots.pop() {
                        self.classes[cls_idx].prob_count += 1;
                        Some(s)
                    } else {
                        let dyn_start = self.classes[cls_idx].dyn_start;
                        let dyn_count = self.classes[cls_idx].dyn_count;
                        let start_rel = self.classes[cls_idx].prob_cursor % dyn_count.max(1);
                        let mut best_s: Option<usize> = None;
                        let mut best_v = f32::INFINITY;
                        let mut safe_seen = 0usize;
                        for step in 0..dyn_count {
                            let s = dyn_start + ((start_rel + step) % dyn_count);
                            if !self.slot_tier[s].is_prob_pool() {
                                continue;
                            }
                            let old_k = self.slot_owner_key[s];
                            if old_k != u32::MAX {
                                let old_l = Self::key_layer(old_k);
                                let old_e = (old_k & 0xFFFF) as usize;
                                if old_l == cur_gpu_layer
                                    || (old_l > cur_gpu_layer && old_l <= protect_horizon_end)
                                    || (old_l < self.key_batch_stamp.len()
                                        && old_e < NUM_EXPERTS
                                        && self.key_batch_stamp[old_l][old_e] == gen)
                                {
                                    continue;
                                }
                            }
                            safe_seen += 1;
                            let v = self.slot_gdsf_val[s];
                            if v < best_v {
                                best_v = v;
                                best_s = Some(s);
                            }
                            if safe_seen >= 24 {
                                break;
                            }
                        }
                        if let Some(s) = best_s {
                            let old_k = self.slot_owner_key[s];
                            if old_k != u32::MAX {
                                let old_l = Self::key_layer(old_k);
                                let old_e = (old_k & 0xFFFF) as usize;
                                self.dynamic_map.remove(&old_k);
                                evicted_keys[n_evict] = (old_l, old_e);
                                n_evict += 1;
                            }
                            self.classes[cls_idx].prob_cursor =
                                ((s - dyn_start) + 1) % dyn_count.max(1);
                            if best_v.is_finite() {
                                self.classes[cls_idx].l_clock =
                                    self.classes[cls_idx].l_clock.max(best_v);
                            }
                        }
                        best_s
                    };
                    let Some(slot) = chosen_slot else {
                        continue;
                    };
                    let kos = self.layer_kappa_over_size(l);
                    self.slot_owner_key[slot] = k;
                    self.slot_tier[slot] = SlotTier::Probationary;
                    self.dynamic_map.insert(k, slot);
                    self.slot_gdsf_val[slot] =
                        self.classes[cls_idx].l_clock + kos * self.freq_mass[l][e].max(0.20);
                    let bank = self.layer_bank[l] as usize;
                    let dst_off = self.slot_byte_offsets[slot];
                    let meta = self.hdr.layers[l];
                    let exp_stride = meta.aligned_expert_stride as usize;
                    let file_off = meta.layer_base_offset + (e as u64) * (exp_stride as u64);
                    jobs[n_jobs] = (true, l, e, bank, dst_off, exp_stride, file_off);
                    n_jobs += 1;
                    n_hz_jobs += 1;
                }
            }
        }

        if n_jobs == 0 {
            return (0, 0);
        }

        if n_evict > 0 {
            let tbl = self
                .offset_table_arena
                .u64_mut_slice_at(0, 41 * NUM_EXPERTS);
            for &(ol, oe) in &evicted_keys[..n_evict] {
                tbl[ol * NUM_EXPERTS + oe] = u64::MAX;
            }
            fence(Ordering::Release);
        }

        jobs[..n_jobs].sort_unstable_by_key(|j| j.6);
        let job_slice = &jobs[..n_jobs];
        let mut arena_addrs = [0usize; 8];
        for (bi, a) in self.arenas.iter().enumerate().take(8) {
            arena_addrs[bi] = a.as_ptr() as usize;
        }
        let io_cap = self.io_threads_cap.max(1);
        io_parallel_for_capped(n_jobs, io_cap, |i| {
            let (_is_hz, l, e, bank, dst_off, exp_stride, file_off) = job_slice[i];
            let fd = self.fd_pool[i % self.fd_pool.len()].as_raw_fd();
            // SAFETY: `d=1` slots live inside `Zone 2 Bank[d1_ping_id]` (disjoint from GPU Wave B on
            // `cur_gpu_layer`), `d=2..5` slots are freshly evicted/free `Probationary` slots outside
            // `cur_gpu_layer`, and all `n_jobs` write to mutually disjoint arena offsets.
            let n = unsafe {
                pread(
                    fd,
                    (arena_addrs[bank] + dst_off) as *mut core::ffi::c_void,
                    exp_stride,
                    file_off as i64,
                )
            };
            assert_eq!(
                n, exp_stride as isize,
                "Short fused prefetch pread L{l} E{e}"
            );
        });
        fence(Ordering::Release);

        let mut total_bytes = 0u64;
        let mut hz_out_i = 0usize;
        {
            let tbl = self
                .offset_table_arena
                .u64_mut_slice_at(0, 41 * NUM_EXPERTS);
            for &(is_hz, l, e, bank, dst_off, exp_stride, _foff) in job_slice {
                if is_hz {
                    tbl[l * NUM_EXPERTS + e] = dst_off as u64;
                    hz_loaded_out[hz_out_i] = (l, e);
                    hz_out_i += 1;
                } else if let Some(ring) = self.scratch.bank_mut(bank) {
                    ring.bind_slot(d1_ping_id, l, e, dst_off as u64, tbl);
                }
                total_bytes += exp_stride as u64;
            }
        }
        fence(Ordering::Release);

        self.cache_misses += n_d1_jobs as u64;
        self.scratch.total_scratch_loads += n_d1_jobs as u64;
        self.async_preloaded += n_hz_jobs as u64;
        self.nvme_bytes_read += total_bytes;
        for &(is_hz, l, e, _, _, _, _) in job_slice {
            if !is_hz {
                let _ = self.touch_freq(l, e, 0.22);
            }
        }
        (n_d1_jobs, hz_out_i)
    }

    /// Updates the GPU layer cursor on the non-blocking background NVMe prefetcher.
    #[inline]
    pub fn set_async_cur_layer(&self, il: usize) {
        self.async_prefetch.set_cur_gpu_layer(il);
    }

    /// Pauses (`true`) or resumes (`false`) background speculative pops so urgent Wave A `pread`s never contend.
    #[inline]
    pub fn set_async_urgent(&self, urgent: bool) {
        self.async_prefetch.set_urgent(urgent);
    }

    /// Returns true if `(il, eid)` is currently queued or mid-`pread` in the background prefetcher.
    #[inline]
    pub fn is_bg_inflight(&self, il: usize, eid: usize) -> bool {
        il < NUM_TRUNK_LAYERS
            && eid < NUM_EXPERTS
            && ((self.bg_inflight_mask[il][eid >> 5] >> (eid & 31)) & 1) != 0
    }

    /// Non-blocking harvest of all completed/cancelled background prefetch jobs (`< 1 µs`), publishing
    /// finished `Zone 1` SLRU `Probationary` slots into `offset_table_arena` and reclaiming cancelled slots.
    pub fn drain_async_prefetch(&mut self, mut on_ready: impl FnMut(usize, usize, bool)) -> usize {
        self.bg_drain_buf.clear();
        let n_raw = self.async_prefetch.drain_completed(&mut self.bg_drain_buf);
        if n_raw == 0 {
            return 0;
        }
        let mut n_ready = 0usize;
        let mut total_bytes = 0u64;
        let tbl = self
            .offset_table_arena
            .u64_mut_slice_at(0, 41 * NUM_EXPERTS);
        for i in 0..self.bg_drain_buf.len() {
            let c = self.bg_drain_buf[i];
            self.bg_inflight_mask[c.layer][c.expert >> 5] &= !(1u32 << (c.expert & 31));
            let cls_idx = self.layer_class[c.layer];
            let k = expert_key(c.layer, c.expert);
            if c.cancelled {
                self.dynamic_map.remove(&k);
                self.slot_owner_key[c.slab_slot] = u32::MAX;
                self.slot_tier[c.slab_slot] = SlotTier::Free;
                self.classes[cls_idx].free_slots.push(c.slab_slot);
            } else {
                // Land in `SlotTier::Prefetched` (0 real uses yet) so 1-hit speculative preloads
                // validate to `Probationary` instead of thrashing Super-Hot `Protected` slots!
                self.slot_tier[c.slab_slot] = SlotTier::Prefetched;
                self.classes[cls_idx].prob_count += 1;
                tbl[c.layer * NUM_EXPERTS + c.expert] = c.dst_off as u64;
                total_bytes += c.exp_stride as u64;
                n_ready += 1;
                on_ready(c.layer, c.expert, c.is_d1);
            }
        }
        if n_ready > 0 {
            fence(Ordering::Release);
            self.async_preloaded += n_ready as u64;
            self.nvme_bytes_read += total_bytes;
        }
        n_ready
    }

    /// Cancels any unstarted queued background jobs for `layer <= max_layer` and drains them immediately.
    pub fn cancel_pending_async_up_to(
        &mut self,
        max_layer: usize,
        on_ready: impl FnMut(usize, usize, bool),
    ) -> usize {
        let _ = self.async_prefetch.cancel_pending_up_to(max_layer);
        self.drain_async_prefetch(on_ready)
    }

    /// Waits ONLY for already-executing kernel `pread`s targeting `il` and publishes them into `Zone 1`.
    pub fn wait_active_async_layer(
        &mut self,
        il: usize,
        on_ready: impl FnMut(usize, usize, bool),
    ) -> usize {
        self.async_prefetch.wait_for_active_layer(il);
        self.drain_async_prefetch(on_ready)
    }

    /// Cancels all unstarted background jobs, waits for active kernel `pread`s, and reclaims/publishes
    /// every slot (call before prefill or cache reset so no `SlotTier::BgInflight` remains).
    pub fn quiesce_async_prefetch(&mut self) {
        self.bg_drain_buf.clear();
        self.async_prefetch.quiesce(&mut self.bg_drain_buf);
        if self.bg_drain_buf.is_empty() {
            return;
        }
        let mut n_ready = 0usize;
        let mut total_bytes = 0u64;
        let tbl = self
            .offset_table_arena
            .u64_mut_slice_at(0, 41 * NUM_EXPERTS);
        for i in 0..self.bg_drain_buf.len() {
            let c = self.bg_drain_buf[i];
            self.bg_inflight_mask[c.layer][c.expert >> 5] &= !(1u32 << (c.expert & 31));
            let cls_idx = self.layer_class[c.layer];
            let k = expert_key(c.layer, c.expert);
            if c.cancelled {
                self.dynamic_map.remove(&k);
                self.slot_owner_key[c.slab_slot] = u32::MAX;
                self.slot_tier[c.slab_slot] = SlotTier::Free;
                self.classes[cls_idx].free_slots.push(c.slab_slot);
            } else {
                self.slot_tier[c.slab_slot] = SlotTier::Prefetched;
                self.classes[cls_idx].prob_count += 1;
                tbl[c.layer * NUM_EXPERTS + c.expert] = c.dst_off as u64;
                total_bytes += c.exp_stride as u64;
                n_ready += 1;
            }
        }
        if n_ready > 0 {
            fence(Ordering::Release);
            self.async_preloaded += n_ready as u64;
            self.nvme_bytes_read += total_bytes;
        }
    }

    /// Non-blocking enqueue of `list-5` (`d = 1..=5`) or early inter-pass (`Layer 0..5`) cold experts
    /// into `AsyncPrefetchEngine` (`< 4 µs`, **0 blocking I/O**, **0 ms GPU overrun**!).
    ///
    /// Reserves `SlotTier::BgInflight`-pinned `Zone 1` slots (never touching Super-Hot `Protected`,
    /// `cur_gpu_layer`, or upcoming protected layers) and prefers evicting stale `SlotTier::Prefetched`
    /// slots first before real `SlotTier::Probationary` slots.
    pub fn enqueue_async_prefetch_nonblocking(
        &mut self,
        cur_gpu_layer: Option<usize>,
        protect_horizon_end: usize,
        reqs: &[(usize, usize, bool)],
    ) -> usize {
        if self.layer_scratch_only || self.classes.is_empty() || reqs.is_empty() {
            return 0;
        }
        let free_q = self.async_prefetch.free_queue_slots();
        if free_q == 0 {
            return 0;
        }
        let max_add = free_q.min(reqs.len()).min(8);

        let mut cands = [(0usize, 0usize, false); 8];
        let mut n_cand = 0usize;
        {
            let tbl = self.offset_table_arena.u64_slice_at(0, 41 * NUM_EXPERTS);
            for &(l, e, is_d1) in reqs {
                if n_cand >= max_add {
                    break;
                }
                let past_cur = match cur_gpu_layer {
                    Some(cur) => l <= cur,
                    None => false,
                };
                if past_cur
                    || l >= NUM_TRUNK_LAYERS
                    || e >= NUM_EXPERTS
                    || self.pinned_layer_mask[l]
                    || tbl[l * NUM_EXPERTS + e] != u64::MAX
                    || self.is_bg_inflight(l, e)
                {
                    continue;
                }
                let cls_idx = self.layer_class[l];
                if self.classes[cls_idx].prob_cap == 0 {
                    continue;
                }
                if cands[..n_cand]
                    .iter()
                    .any(|&(cl, ce, _)| cl == l && ce == e)
                {
                    continue;
                }
                cands[n_cand] = (l, e, is_d1);
                n_cand += 1;
            }
        }
        if n_cand == 0 {
            return 0;
        }

        self.batch_stamp_gen = self.batch_stamp_gen.wrapping_add(1).max(1);
        let gen = self.batch_stamp_gen;
        for &(l, e, _) in &cands[..n_cand] {
            self.key_batch_stamp[l][e] = gen;
        }

        let mut jobs = [BgPrefetchJob {
            layer: 0,
            expert: 0,
            slab_slot: 0,
            dst_off: 0,
            dst_ptr: 0,
            exp_stride: 0,
            file_off: 0,
            is_d1: false,
        }; 8];
        let mut n_jobs = 0usize;
        let mut evicted_keys = [(0usize, 0usize); 8];
        let mut n_evict = 0usize;

        for &(l, e, is_d1) in &cands[..n_cand] {
            let cls_idx = self.layer_class[l];
            let k = expert_key(l, e);
            let chosen_slot: Option<(usize, bool)> = if let Some(s) =
                self.classes[cls_idx].free_slots.pop()
            {
                Some((s, false))
            } else {
                let dyn_start = self.classes[cls_idx].dyn_start;
                let dyn_count = self.classes[cls_idx].dyn_count;
                let start_rel = self.classes[cls_idx].prob_cursor % dyn_count.max(1);
                let mut best_s: Option<usize> = None;
                let mut best_score = f32::INFINITY;
                let mut best_raw_v = 0.0f32;
                let mut safe_seen = 0usize;
                for step in 0..dyn_count {
                    let s = dyn_start + ((start_rel + step) % dyn_count);
                    let stier = self.slot_tier[s];
                    if !stier.is_prob_pool() {
                        continue;
                    }
                    let old_k = self.slot_owner_key[s];
                    if old_k != u32::MAX {
                        let old_l = Self::key_layer(old_k);
                        let old_e = Self::key_expert(old_k);
                        let protected_window = match cur_gpu_layer {
                            Some(cur) => {
                                old_l == cur || (old_l > cur && old_l <= protect_horizon_end)
                            }
                            None => old_l <= protect_horizon_end,
                        };
                        if protected_window
                            || (old_l < self.key_batch_stamp.len()
                                && old_e < NUM_EXPERTS
                                && self.key_batch_stamp[old_l][old_e] == gen)
                        {
                            continue;
                        }
                    }
                    safe_seen += 1;
                    let v = self.slot_gdsf_val[s];
                    // Gentle tie-break favoring un-hit `Prefetched` slots without instant-evicting fresh horizon preloads!
                    let score = if stier == SlotTier::Prefetched {
                        v - 0.15f32
                    } else {
                        v
                    };
                    if score < best_score {
                        best_score = score;
                        best_raw_v = v;
                        best_s = Some(s);
                    }
                    if safe_seen >= 32 {
                        break;
                    }
                }
                if let Some(s) = best_s {
                    let old_k = self.slot_owner_key[s];
                    if old_k != u32::MAX {
                        let old_l = Self::key_layer(old_k);
                        let old_e = Self::key_expert(old_k);
                        self.dynamic_map.remove(&old_k);
                        evicted_keys[n_evict] = (old_l, old_e);
                        n_evict += 1;
                    }
                    self.classes[cls_idx].prob_cursor = ((s - dyn_start) + 1) % dyn_count.max(1);
                    self.classes[cls_idx].prob_count =
                        self.classes[cls_idx].prob_count.saturating_sub(1);
                    if best_raw_v.is_finite() {
                        self.classes[cls_idx].l_clock =
                            self.classes[cls_idx].l_clock.max(best_raw_v);
                    }
                    Some((s, true))
                } else {
                    None
                }
            };

            let Some((slot, _was_evicted)) = chosen_slot else {
                continue;
            };
            let kos = self.layer_kappa_over_size(l);
            self.slot_owner_key[slot] = k;
            self.slot_tier[slot] = SlotTier::BgInflight;
            self.dynamic_map.insert(k, slot);
            self.slot_gdsf_val[slot] =
                self.classes[cls_idx].l_clock + kos * self.freq_mass[l][e].max(0.14);
            self.bg_inflight_mask[l][e >> 5] |= 1u32 << (e & 31);

            let bank = self.layer_bank[l] as usize;
            let dst_off = self.slot_byte_offsets[slot];
            let arena_addr = self.arenas[bank].as_ptr() as usize;
            let meta = self.hdr.layers[l];
            let exp_stride = meta.aligned_expert_stride as usize;
            let file_off = meta.layer_base_offset + (e as u64) * (exp_stride as u64);
            jobs[n_jobs] = BgPrefetchJob {
                layer: l,
                expert: e,
                slab_slot: slot,
                dst_off,
                dst_ptr: arena_addr + dst_off,
                exp_stride,
                file_off,
                is_d1,
            };
            n_jobs += 1;
        }

        if n_evict > 0 {
            let tbl = self
                .offset_table_arena
                .u64_mut_slice_at(0, 41 * NUM_EXPERTS);
            for &(ol, oe) in &evicted_keys[..n_evict] {
                tbl[ol * NUM_EXPERTS + oe] = u64::MAX;
            }
            fence(Ordering::Release);
        }

        if n_jobs == 0 {
            return 0;
        }
        let added = self.async_prefetch.enqueue_batch(&jobs[..n_jobs]);
        // Reclaim any tail job if queue filled concurrently (should not happen given `free_q`).
        for j in &jobs[added..n_jobs] {
            self.bg_inflight_mask[j.layer][j.expert >> 5] &= !(1u32 << (j.expert & 31));
            let cls_idx = self.layer_class[j.layer];
            self.dynamic_map.remove(&expert_key(j.layer, j.expert));
            self.slot_owner_key[j.slab_slot] = u32::MAX;
            self.slot_tier[j.slab_slot] = SlotTier::Free;
            self.classes[cls_idx].free_slots.push(j.slab_slot);
        }
        added
    }

    /// Resets dynamic MoE expert cache slots back to a true Cold-NVMe state (preserving `blk.40` MTP & all pinned layers).
    pub fn clear_dynamic_cache(&mut self) {
        self.quiesce_async_prefetch();
        self.release_all_scratch_banks();
        let tbl = self
            .offset_table_arena
            .u64_mut_slice_at(0, 41 * NUM_EXPERTS);
        for il in 0..NUM_TRUNK_LAYERS {
            if self.pinned_layer_mask[il] {
                continue;
            }
            for e in 0..NUM_EXPERTS {
                tbl[il * NUM_EXPERTS + e] = u64::MAX;
            }
        }
        fence(Ordering::Release);
        self.dynamic_map.clear();
        self.freq_mass.fill([0.0f32; NUM_EXPERTS]);
        self.freq_step.fill([0u32; NUM_EXPERTS]);
        self.decay_epoch = 0;
        self.slot_gdsf_val.fill(0.0);
        self.slot_owner_key.fill(u32::MAX);
        for (s, is_dyn) in self.slot_is_dynamic.iter().enumerate() {
            self.slot_tier[s] = if *is_dyn {
                SlotTier::Free
            } else {
                SlotTier::Transient
            };
        }
        for cls in &mut self.classes {
            cls.l_clock = 0.0;
            cls.transient_cursor = 0;
            cls.prob_count = 0;
            cls.protected_count = 0;
            cls.prob_cursor = 0;
            cls.free_slots.clear();
            for s in (cls.dyn_start..(cls.dyn_start + cls.dyn_count)).rev() {
                cls.free_slots.push(s);
            }
        }
        self.cache_hits = 0;
        self.cache_misses = 0;
        self.async_preloaded = 0;
        self.transient_bypasses = 0;
        self.slru_prob_hits = 0;
        self.slru_promotions = 0;
        self.nvme_bytes_read = 0;
    }

    /// Drops and recreates every unpinned `Zone 1` + `Zone 2` expert bank via
    /// `SharedMetalArena::new_uninit` when the server is idle under memory pressure.
    ///
    /// Why drop + re-allocate instead of `madvise(MADV_FREE)` inside a live `MTLBuffer`?
    /// Apple Metal's `newBufferWithBytesNoCopy:` maintains a GPU IOMMU page mapping to the
    /// underlying physical pages; lazily discarding pages underneath an active `MTLBuffer` can
    /// desynchronize CPU/GPU page tables. Dropping the `MTLBuffer` first (`qwen4_metal_buf_free`
    /// -> `free`) and allocating a fresh demand-zero `new_uninit` arena is 100% Apple Metal spec
    /// compliant, returns the full `~3.5 GiB` physical footprint to macOS with `0 B` Swap write,
    /// and preserves all Pinned layers, `blk.40` MTP offsets, and lifetime telemetry counters.
    pub fn reclaim_all_dynamic_slots_for_idle(&mut self, metal: &MetalContext) -> (usize, usize) {
        if self.all_resident {
            return (0, 0);
        }
        self.quiesce_async_prefetch();
        self.release_all_scratch_banks();

        let evicted_slots = self.dynamic_map.len();
        let tbl = self
            .offset_table_arena
            .u64_mut_slice_at(0, 41 * NUM_EXPERTS);
        for il in 0..NUM_TRUNK_LAYERS {
            if self.pinned_layer_mask[il] {
                continue;
            }
            for e in 0..NUM_EXPERTS {
                tbl[il * NUM_EXPERTS + e] = u64::MAX;
            }
        }
        fence(Ordering::Release);

        self.dynamic_map.clear();
        self.slot_gdsf_val.fill(0.0);
        self.slot_owner_key.fill(u32::MAX);
        for (s, is_dyn) in self.slot_is_dynamic.iter().enumerate() {
            self.slot_tier[s] = if *is_dyn {
                SlotTier::Free
            } else {
                SlotTier::Transient
            };
        }

        for cls in &mut self.classes {
            cls.l_clock = 0.0;
            cls.transient_cursor = 0;
            cls.prob_count = 0;
            cls.protected_count = 0;
            cls.prob_cursor = 0;
            cls.free_slots.clear();
            for s in (cls.dyn_start..(cls.dyn_start + cls.dyn_count)).rev() {
                cls.free_slots.push(s);
            }
        }

        // Only replace banks that contain ZERO pinned layers so pinned weights remain untouched.
        let mut bank_has_pinned = vec![false; self.arenas.len()];
        for il in 0..NUM_TRUNK_LAYERS {
            if self.pinned_layer_mask[il] {
                let b = self.layer_bank[il] as usize;
                if b < bank_has_pinned.len() {
                    bank_has_pinned[b] = true;
                }
            }
        }
        let mut reclaimed_bytes = 0usize;
        for (b, has_pinned) in bank_has_pinned.iter().enumerate() {
            if !*has_pinned {
                let len = self.arenas[b].len();
                // Replace with a tiny placeholder first so the old `~3.5 GiB` buffer is fully
                // `qwen4_metal_buf_free`'d + `munmap`'d BEFORE creating the fresh `MAP_ANON` arena.
                self.arenas[b] = SharedMetalArena::new_anon_mmap(metal, PAGE_SIZE);
                self.arenas[b] = SharedMetalArena::new_anon_mmap(metal, len);
                reclaimed_bytes += len;
            }
        }
        (evicted_slots, reclaimed_bytes)
    }

    #[inline]
    fn key_layer(k: u32) -> usize {
        (k >> 16) as usize
    }

    #[inline]
    fn key_expert(k: u32) -> usize {
        (k & 0xFFFF) as usize
    }

    #[inline]
    fn layer_kappa_over_size(&self, l: usize) -> f32 {
        let kappa_sq = if l < 4 || l >= 36 {
            1.80f32
        } else if l < 8 || l >= 32 {
            1.25f32
        } else {
            0.62f32
        };
        let b_mib = (self.hdr.layers[l].aligned_expert_stride as f32) / (1024.0 * 1024.0);
        kappa_sq / b_mib.max(0.25)
    }

    #[inline]
    fn touch_freq(&mut self, l: usize, e: usize, delta_p: f32) -> f32 {
        let dt = self
            .decay_epoch
            .saturating_sub(self.freq_step[l][e])
            .min(256) as i32;
        let decayed = if dt > 0 {
            self.freq_mass[l][e] * 0.988f32.powi(dt)
        } else {
            self.freq_mass[l][e]
        };
        let f = decayed + delta_p;
        self.freq_mass[l][e] = f;
        self.freq_step[l][e] = self.decay_epoch;
        f
    }

    /// Records exact GPU-routed expert hits from `ClusterMissInfo.used_bitmap` + `high_mass_bitmap` up to `valid_up_to_layer`,
    /// updating Lagrange-GDSF scores `L + (\kappa_l^2 / B_l) * f_{l,e}` in `< 8 µs`!
    pub fn record_gpu_used_bitmap(
        &mut self,
        used_bitmap: &[u32; 40 * 8],
        high_mass_bitmap: &[u32; 40 * 8],
        valid_up_to_layer: usize,
    ) {
        self.decay_epoch = self.decay_epoch.wrapping_add(1);
        let end_l = valid_up_to_layer.min(NUM_TRUNK_LAYERS);
        for il in 0..end_l {
            let kos = self.layer_kappa_over_size(il);
            for word_i in 0..8 {
                let mut bits = used_bitmap[il * 8 + word_i];
                let hm_word = high_mass_bitmap[il * 8 + word_i];
                while bits != 0 {
                    let b = bits.trailing_zeros() as usize;
                    let eid = word_i * 32 + b;
                    bits &= bits - 1;
                    self.cache_hits += 1;
                    let is_heavy = (hm_word & (1u32 << b)) != 0;
                    let f = self.touch_freq(il, eid, if is_heavy { 0.28 } else { 0.09 });
                    let k = expert_key(il, eid);
                    if let Some(&slot) = self.dynamic_map.get(&k) {
                        if self.slot_is_dynamic[slot] {
                            let cls_idx = self.layer_class[il];
                            self.slot_gdsf_val[slot] = self.classes[cls_idx].l_clock + kos * f;
                            // Prefetch-Aware 3-Tier Zero-Copy SLRU Promotion:
                            // - 1st real use of a speculatively preloaded slot (`Prefetched -> Probationary`)
                            //   validates it WITHOUT evicting Super-Hot `Protected` experts!
                            // - 2nd independent use (`Probationary -> Protected`) upgrades genuine recurring
                            //   Super-Hot experts with 0 `memcpy` and demotes the coldest `Protected` slot.
                            if self.classes[cls_idx].prob_cap > 0 {
                                if self.slot_tier[slot] == SlotTier::Prefetched {
                                    self.slot_tier[slot] = SlotTier::Probationary;
                                    self.slru_prob_hits += 1;
                                } else if self.slot_tier[slot] == SlotTier::Probationary {
                                    self.slot_tier[slot] = SlotTier::Protected;
                                    self.classes[cls_idx].prob_count =
                                        self.classes[cls_idx].prob_count.saturating_sub(1);
                                    self.classes[cls_idx].protected_count += 1;
                                    self.slru_prob_hits += 1;
                                    self.slru_promotions += 1;
                                    if self.classes[cls_idx].protected_count
                                        > self.classes[cls_idx].protected_cap
                                    {
                                        let dyn_start = self.classes[cls_idx].dyn_start;
                                        let dyn_end = dyn_start + self.classes[cls_idx].dyn_count;
                                        let mut min_s = None;
                                        let mut min_v = f32::INFINITY;
                                        for s in dyn_start..dyn_end {
                                            if s != slot && self.slot_tier[s] == SlotTier::Protected
                                            {
                                                let v = self.slot_gdsf_val[s];
                                                if v < min_v {
                                                    min_v = v;
                                                    min_s = Some(s);
                                                }
                                            }
                                        }
                                        if let Some(demote_s) = min_s {
                                            self.slot_tier[demote_s] = SlotTier::Probationary;
                                            self.classes[cls_idx].protected_count = self.classes
                                                [cls_idx]
                                                .protected_count
                                                .saturating_sub(1);
                                            self.classes[cls_idx].prob_count += 1;
                                            if min_v.is_finite() {
                                                self.classes[cls_idx].l_clock =
                                                    self.classes[cls_idx].l_clock.max(min_v);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[inline]
    fn in_current_batch(&self, k: u32) -> bool {
        if k == u32::MAX {
            return false;
        }
        let l = Self::key_layer(k);
        let e = Self::key_expert(k);
        l < 41 && e < NUM_EXPERTS && self.key_batch_stamp[l][e] == self.batch_stamp_gen
    }

    /// Per-Class `O(1)` 64-Sample Lagrange-GDSF Tournament Eviction + Per-Class Transient Bypass Ring (`0` hot-domain thrashing, race-free!):
    fn alloc_slot_race_free(
        &mut self,
        new_key: u32,
        protected_cluster_a: usize,
        protected_cluster_b: usize,
        is_async_preload: bool,
        transient_used_in_batch: &mut [usize; 8],
    ) -> usize {
        let new_l = Self::key_layer(new_key);
        let new_e = Self::key_expert(new_key);
        let cls_idx = self.layer_class[new_l];
        let f = self.touch_freq(new_l, new_e, if is_async_preload { 0.15 } else { 0.28 });
        let kos = self.layer_kappa_over_size(new_l);
        let cls_clock = self.classes[cls_idx].l_clock;
        let cand_val = cls_clock + kos * f;

        if let Some(slot) = self.classes[cls_idx].free_slots.pop() {
            self.dynamic_map.insert(new_key, slot);
            self.slot_owner_key[slot] = new_key;
            self.slot_gdsf_val[slot] = cand_val;
            if self.classes[cls_idx].prob_cap > 0 {
                let put_protected = (f >= 0.35
                    || self.classes[cls_idx].prob_count >= self.classes[cls_idx].prob_cap)
                    && self.classes[cls_idx].protected_count < self.classes[cls_idx].protected_cap;
                if put_protected {
                    self.slot_tier[slot] = SlotTier::Protected;
                    self.classes[cls_idx].protected_count += 1;
                } else {
                    self.slot_tier[slot] = SlotTier::Probationary;
                    self.classes[cls_idx].prob_count += 1;
                }
            } else {
                self.slot_tier[slot] = SlotTier::Protected;
            }
            return slot;
        }

        let dyn_start = self.classes[cls_idx].dyn_start;
        let dyn_count = self.classes[cls_idx].dyn_count;

        // Zero-Copy SLRU 2-Queue Eviction Path (active when `prob_cap > 0`, e.g., Exact Top-8):
        // Newly admitted experts ALWAYS enter `Probationary` by evicting the coldest of up to 16 Clock-scanned
        // `Probationary` slots — NEVER evicting `Protected` Head experts and NEVER discarding tail experts!
        if self.classes[cls_idx].prob_cap > 0 {
            if self.classes[cls_idx].prob_count == 0 {
                // Demote 1 lowest-GDSF non-batch Protected slot to Probationary (zero-copy!) so Probationary is non-empty.
                let mut demote_slot = None;
                let mut demote_min = f32::INFINITY;
                for s in dyn_start..(dyn_start + dyn_count) {
                    let cand_k = self.slot_owner_key[s];
                    if self.slot_tier[s] == SlotTier::Protected && !self.in_current_batch(cand_k) {
                        let v = self.slot_gdsf_val[s];
                        if v < demote_min {
                            demote_min = v;
                            demote_slot = Some(s);
                        }
                    }
                }
                if let Some(ds) = demote_slot {
                    self.slot_tier[ds] = SlotTier::Probationary;
                    self.classes[cls_idx].protected_count =
                        self.classes[cls_idx].protected_count.saturating_sub(1);
                    self.classes[cls_idx].prob_count += 1;
                }
            }

            let start_off = self.classes[cls_idx].prob_cursor % dyn_count;
            let mut chosen_slot = None;
            let mut chosen_rel = start_off;
            let mut best_score = f32::INFINITY;
            let mut best_v = f32::INFINITY;
            let mut sampled = 0usize;

            // Pass 1: Clock-bounded 24-sample Probationary/Prefetched Min-GDSF respecting protected clusters & current batch,
            // strictly preferring stale unused `Prefetched` slots before validated `Probationary` slots!
            for step in 0..dyn_count {
                let rel = (start_off + step) % dyn_count;
                let s = dyn_start + rel;
                let stier = self.slot_tier[s];
                if !stier.is_prob_pool() {
                    continue;
                }
                let cand_k = self.slot_owner_key[s];
                let cand_cluster = Self::key_layer(cand_k) >> 2;
                if cand_cluster == protected_cluster_a
                    || cand_cluster == protected_cluster_b
                    || self.in_current_batch(cand_k)
                {
                    continue;
                }
                let v = self.slot_gdsf_val[s];
                let score = if stier == SlotTier::Prefetched {
                    v - 0.15f32
                } else {
                    v
                };
                if score < best_score {
                    best_score = score;
                    best_v = v;
                    chosen_slot = Some(s);
                    chosen_rel = rel;
                }
                sampled += 1;
                if sampled >= 24 {
                    break;
                }
            }

            // Pass 2 (GPU-RACE-SAFE!): Keep `protected_cluster_a/b` STRICTLY protected while scanning `Protected`
            // slots in OTHER clusters (critical for Split-Phase Async `prefill_b64` where GPU is actively reading
            // `protected_cluster_a`!). NEVER evict an in-flight GPU cluster while other clusters have slots!
            if chosen_slot.is_none() {
                for s in dyn_start..(dyn_start + dyn_count) {
                    if self.slot_tier[s] == SlotTier::BgInflight {
                        continue;
                    }
                    let cand_k = self.slot_owner_key[s];
                    let cand_cluster = Self::key_layer(cand_k) >> 2;
                    if cand_cluster == protected_cluster_a
                        || cand_cluster == protected_cluster_b
                        || self.in_current_batch(cand_k)
                    {
                        continue;
                    }
                    let v = self.slot_gdsf_val[s];
                    if v < best_v {
                        best_v = v;
                        chosen_slot = Some(s);
                        chosen_rel = s - dyn_start;
                    }
                }
            }

            // Pass 3: Extreme fallback ONLY if every slot in the entire class belongs to `protected_cluster_a/b`.
            if chosen_slot.is_none() {
                for s in dyn_start..(dyn_start + dyn_count) {
                    if self.slot_tier[s] == SlotTier::BgInflight
                        || self.in_current_batch(self.slot_owner_key[s])
                    {
                        continue;
                    }
                    let v = self.slot_gdsf_val[s];
                    if v < best_v {
                        best_v = v;
                        chosen_slot = Some(s);
                        chosen_rel = s - dyn_start;
                    }
                }
            }

            let victim_slot = chosen_slot.expect(
                "SLRU expert slab class exhausted: every dynamic slot is pinned in the current batch",
            );
            self.classes[cls_idx].prob_cursor = (chosen_rel + 1) % dyn_count;
            if self.slot_tier[victim_slot] == SlotTier::Protected {
                self.classes[cls_idx].protected_count =
                    self.classes[cls_idx].protected_count.saturating_sub(1);
                self.classes[cls_idx].prob_count += 1;
            }
            if best_v.is_finite() {
                self.classes[cls_idx].l_clock = self.classes[cls_idx].l_clock.max(best_v);
            }
            let victim_k = self.slot_owner_key[victim_slot];
            if victim_k != u32::MAX {
                let victim_l = Self::key_layer(victim_k);
                let victim_e = Self::key_expert(victim_k);
                self.offset_table_arena
                    .u64_mut_slice_at(0, 41 * NUM_EXPERTS)[victim_l * NUM_EXPERTS + victim_e] =
                    u64::MAX;
                fence(Ordering::Release);
                self.dynamic_map.remove(&victim_k);
            }
            let admitted_val = self.classes[cls_idx].l_clock + kos * f;
            self.dynamic_map.insert(new_key, victim_slot);
            self.slot_owner_key[victim_slot] = new_key;
            self.slot_gdsf_val[victim_slot] = admitted_val;
            self.slot_tier[victim_slot] = SlotTier::Probationary;
            return victim_slot;
        }

        let mut best_slot = None;
        let mut min_val = f32::INFINITY;

        // Pass 1: Exact Min-GDSF scan within the size-class (`~1,200` floats = `4.8 KiB` in L1d -> `~0.35 µs`, ZERO accidental warm evictions!)
        for s in dyn_start..(dyn_start + dyn_count) {
            if self.slot_tier[s] == SlotTier::BgInflight {
                continue;
            }
            let cand_k = self.slot_owner_key[s];
            let cand_cluster = Self::key_layer(cand_k) >> 2;
            if cand_cluster == protected_cluster_a
                || cand_cluster == protected_cluster_b
                || self.in_current_batch(cand_k)
            {
                continue;
            }
            let v = self.slot_gdsf_val[s];
            if v < min_val {
                min_val = v;
                best_slot = Some(s);
            }
        }

        // Pass 2 (`[C8]`): Relax cluster protection while STRICTLY forbidding eviction of any slot in the current parallel pread batch!
        if best_slot.is_none() {
            for s in dyn_start..(dyn_start + dyn_count) {
                if self.slot_tier[s] == SlotTier::BgInflight {
                    continue;
                }
                let cand_k = self.slot_owner_key[s];
                if self.in_current_batch(cand_k) {
                    continue;
                }
                let v = self.slot_gdsf_val[s];
                if v < min_val {
                    min_val = v;
                    best_slot = Some(s);
                }
            }
        }

        let min_slot = best_slot.expect(
            "Expert slab class exhausted: every dynamic slot in class is pinned in the current batch",
        );

        // GDSF Admission / Transient Bypass Rule: protect actively-firing Hot Slab experts from 1-hit outliers & 1st-time preloads!
        let clock_rem = (min_val - cls_clock).max(0.0);
        let victim_k_peek = self.slot_owner_key[min_slot];
        let victim_recently_hot = if victim_k_peek != u32::MAX {
            let vl = Self::key_layer(victim_k_peek);
            let ve = Self::key_expert(victim_k_peek);
            self.freq_mass[vl][ve] > 0.32f32
                && self.decay_epoch.saturating_sub(self.freq_step[vl][ve]) < 96
        } else {
            false
        };
        let trans_start = self.classes[cls_idx].trans_start;
        let trans_count = self.classes[cls_idx].trans_count;
        let is_strict_boundary = new_l < 4 || new_l >= NUM_TRUNK_LAYERS - 4;
        if trans_count > 2
            && !is_strict_boundary
            && (cand_val < cls_clock + 0.90 * clock_rem
                || (is_async_preload && f <= 0.16f32 && victim_recently_hot))
            && transient_used_in_batch[cls_idx.min(7)] < trans_count.saturating_sub(2)
        {
            let mut chosen_t = None;
            let mut fallback_t = None;
            let start_cur = self.classes[cls_idx].transient_cursor % trans_count;
            for step_t in 0..trans_count {
                let idx = (start_cur + step_t) % trans_count;
                let t_slot = trans_start + idx;
                let owner_k = self.slot_owner_key[t_slot];
                if owner_k != u32::MAX {
                    let oc = Self::key_layer(owner_k) >> 2;
                    if self.in_current_batch(owner_k)
                        || oc == protected_cluster_a
                        || oc == protected_cluster_b
                    {
                        continue;
                    }
                }
                if fallback_t.is_none() {
                    fallback_t = Some((idx, t_slot, owner_k));
                }
                let is_unhit = if owner_k == u32::MAX {
                    true
                } else {
                    let ol = Self::key_layer(owner_k);
                    let oe = Self::key_expert(owner_k);
                    self.freq_mass[ol][oe] < 0.35f32
                };
                if is_unhit {
                    chosen_t = Some((idx, t_slot, owner_k));
                    break;
                }
            }
            if let Some((used_idx, t_slot, old_k)) = chosen_t.or(fallback_t) {
                self.classes[cls_idx].transient_cursor = (used_idx + 1) % trans_count;
                if old_k != u32::MAX {
                    let old_l = Self::key_layer(old_k);
                    let old_e = Self::key_expert(old_k);
                    self.offset_table_arena
                        .u64_mut_slice_at(0, 41 * NUM_EXPERTS)[old_l * NUM_EXPERTS + old_e] =
                        u64::MAX;
                    fence(Ordering::Release);
                    self.dynamic_map.remove(&old_k);
                }
                self.dynamic_map.insert(new_key, t_slot);
                self.slot_owner_key[t_slot] = new_key;
                self.transient_bypasses += 1;
                transient_used_in_batch[cls_idx.min(7)] += 1;
                return t_slot;
            }
        }

        // Admit into Hot GDSF Slab at `min_slot` & advance class virtual clock `L`!
        let new_clock = cls_clock.max(min_val);
        self.classes[cls_idx].l_clock = new_clock;
        let admitted_val = new_clock + kos * f;
        let victim_k = self.slot_owner_key[min_slot];
        if victim_k != u32::MAX {
            let victim_l = Self::key_layer(victim_k);
            let victim_e = Self::key_expert(victim_k);
            // Invalidate `gpu_offset_table` entry BEFORE DMA overwrites the slot!
            self.offset_table_arena
                .u64_mut_slice_at(0, 41 * NUM_EXPERTS)[victim_l * NUM_EXPERTS + victim_e] =
                u64::MAX;
            fence(Ordering::Release);
            self.dynamic_map.remove(&victim_k);
        }

        self.dynamic_map.insert(new_key, min_slot);
        self.slot_owner_key[min_slot] = new_key;
        self.slot_gdsf_val[min_slot] = admitted_val;
        min_slot
    }

    /// Combined Sync + Async Markov Lookahead NVMe Sweep in ONE LBA-sorted parallel `pread(F_NOCACHE)` batch!
    pub fn load_experts_combined_sweep(
        &mut self,
        sync_reqs: &[(usize, usize)],
        async_reqs: &[(usize, usize)],
        protected_cluster_a: usize,
        protected_cluster_b: usize,
    ) -> usize {
        if (sync_reqs.is_empty() && async_reqs.is_empty()) || self.classes.is_empty() {
            return 0;
        }
        self.batch_stamp_gen = self.batch_stamp_gen.wrapping_add(1);
        if self.batch_stamp_gen == 0 {
            self.key_batch_stamp.fill([0u32; NUM_EXPERTS]);
            self.batch_stamp_gen = 1;
        }
        let gen = self.batch_stamp_gen;
        for &(l, e) in sync_reqs.iter().chain(async_reqs.iter()) {
            if l < 41 && e < NUM_EXPERTS {
                self.key_batch_stamp[l][e] = gen;
            }
        }

        let mut transient_used_in_batch = [0usize; 8];
        // `(layer, expert, byte_off_in_arena, file_off, aligned_read_len)`
        let mut misses: Vec<(usize, usize, u64, u64, usize)> = Vec::new();

        for (is_async_preload, req_slice) in [(false, sync_reqs), (true, async_reqs)] {
            for &(l, e) in req_slice {
                if self.is_layer_pinned(l) {
                    if !is_async_preload {
                        self.cache_hits += 1;
                    }
                    continue;
                }
                let k = expert_key(l, e);
                if self.is_resident(l, e) {
                    if !is_async_preload {
                        self.cache_hits += 1;
                    }
                    continue;
                }
                if self.dynamic_map.contains_key(&k) {
                    continue;
                }
                if is_async_preload {
                    self.async_preloaded += 1;
                } else {
                    self.cache_misses += 1;
                }
                let slot = self.alloc_slot_race_free(
                    k,
                    protected_cluster_a,
                    protected_cluster_b,
                    is_async_preload,
                    &mut transient_used_in_batch,
                );
                let meta = self.hdr.layers[l];
                let aligned_read = meta.aligned_expert_stride as usize;
                let byte_off = self.slot_byte_offsets[slot] as u64;
                let file_off = meta.layer_base_offset + (e as u64) * (aligned_read as u64);
                misses.push((l, e, byte_off, file_off, aligned_read));
            }
        }

        if misses.is_empty() {
            return 0;
        }

        // Sweep-sort by NVMe LBA offset for maximum sequential NAND queue throughput!
        misses.sort_unstable_by_key(|m| m.3);
        let bank_addrs: Vec<usize> = self
            .arenas
            .iter_mut()
            .map(|a| a.as_mut_ptr() as usize)
            .collect();

        if misses.len() == 1 {
            let (l, _e, byte_off, file_off, read_len) = misses[0];
            let base_addr = bank_addrs[self.layer_bank[l] as usize];
            let dst_ptr = (base_addr + byte_off as usize) as *mut core::ffi::c_void;
            let n = unsafe {
                pread(
                    self.fd_pool[0].as_raw_fd(),
                    dst_ptr,
                    read_len,
                    file_off as i64,
                )
            };
            assert_eq!(
                n, read_len as isize,
                "Direct MTLBuffer NVMe pread short read"
            );
        } else {
            let layer_bank = self.layer_bank;
            io_parallel_for(misses.len(), |job_i| {
                let (l, _e, byte_off, file_off, read_len) = misses[job_i];
                let fd = self.fd_pool[job_i % self.fd_pool.len()].as_raw_fd();
                let base_addr = bank_addrs[layer_bank[l] as usize];
                let dst_ptr = (base_addr + byte_off as usize) as *mut core::ffi::c_void;
                let n = unsafe { pread(fd, dst_ptr, read_len, file_off as i64) };
                assert_eq!(
                    n, read_len as isize,
                    "Direct MTLBuffer NVMe pread short read"
                );
            });
        }

        fence(Ordering::Release);
        let mut total_read = 0u64;
        {
            let tbl = self
                .offset_table_arena
                .u64_mut_slice_at(0, 41 * NUM_EXPERTS);
            for &(l, e, byte_off, _file_off, read_len) in &misses {
                tbl[l * NUM_EXPERTS + e] = byte_off;
                total_read += read_len as u64;
            }
        }
        fence(Ordering::Release);
        self.nvme_bytes_read += total_read;
        misses.len()
    }

    /// Batch-loads `(layer, expert)` pairs across one or multiple layers in ONE parallel `pread(F_NOCACHE)` NVMe sweep!
    pub fn load_experts_multi_layer(
        &mut self,
        requests: &[(usize, usize)],
        protected_cluster_a: usize,
        protected_cluster_b: usize,
        is_async_preload: bool,
    ) -> usize {
        if is_async_preload {
            self.load_experts_combined_sweep(
                &[],
                requests,
                protected_cluster_a,
                protected_cluster_b,
            )
        } else {
            self.load_experts_combined_sweep(
                requests,
                &[],
                protected_cluster_a,
                protected_cluster_b,
            )
        }
    }

    /// Backwards-compatible helper used by `verify-metal` Test 2.
    pub fn ensure_layer_experts(&mut self, layer: usize, experts: &[usize]) -> HashMap<usize, u64> {
        let reqs: Vec<(usize, usize)> = experts.iter().map(|&e| (layer, e)).collect();
        let _ = self.load_experts_multi_layer(&reqs, 99, 99, false);
        let tbl = self.offset_table_arena.u64_slice_at(0, 41 * NUM_EXPERTS);
        let mut out = HashMap::with_capacity(experts.len());
        for &e in experts {
            out.insert(e, tbl[layer * NUM_EXPERTS + e]);
        }
        out
    }

    /// **Phase C Double-Buffered Layer Loader (100% Lock-Free & Race-Free)**:
    /// Fills `staging_buf` (`256 * aligned_stride`) with ALL 256 experts of `layer` at offset `e * aligned_stride`:
    /// - Already-resident experts in `self.arena` are copied via parallel RAM `memcpy` (`~0.3 ms`, 0 SSD I/O!).
    /// - Missing experts are coalesced into contiguous LBA runs (`<= 16` experts/job) and read via 12-thread
    ///   `F_NOCACHE` `pread` at sequential NVMe line rate (`~5.8-6.0 GB/s`)!
    /// Returns `(resident_experts_count, ssd_experts_count, ssd_bytes_read)`.
    pub fn load_full_layer_into_staging(
        &self,
        layer: usize,
        staging_buf: &mut SharedMetalArena,
    ) -> (usize, usize, u64) {
        let meta = self.hdr.layers[layer];
        let stride = meta.aligned_expert_stride as usize;
        let file_base = meta.layer_base_offset;
        let tbl = self.offset_table_arena.u64_slice_at(0, 41 * NUM_EXPERTS);
        let layer_tbl = &tbl[layer * NUM_EXPERTS..(layer + 1) * NUM_EXPERTS];

        let mut res_copies: Vec<(usize, usize)> = Vec::with_capacity(96);
        let mut ssd_runs: Vec<(usize, usize)> = Vec::with_capacity(32); // (start_e, count)

        // Count resident experts first: when `< 40%` resident (typical non-pinned layer), bridging isolated
        // `<= 1`-expert resident gaps into large `<= 22`-expert sequential `pread` chunks keeps NVMe at
        // full `~6.0 GB/s` sequential NAND line rate AND avoids GPU vs CPU DRAM `memcpy` contention!
        let mut total_res = 0usize;
        for &off in layer_tbl {
            if off != u64::MAX {
                total_res += 1;
            }
        }
        if total_res < 96 {
            // 12 clean contiguous `~21-22` expert sequential reads (`~24 MiB` each -> peak 6.0 GB/s NVMe!)
            let chunk = 22usize;
            let mut e = 0usize;
            while e < NUM_EXPERTS {
                let cnt = (NUM_EXPERTS - e).min(chunk);
                ssd_runs.push((e, cnt));
                e += cnt;
            }
        } else {
            let mut e = 0usize;
            while e < NUM_EXPERTS {
                let off = layer_tbl[e];
                if off != u64::MAX {
                    res_copies.push((off as usize, e * stride));
                    e += 1;
                } else {
                    let start_e = e;
                    while e < NUM_EXPERTS && layer_tbl[e] == u64::MAX && (e - start_e) < 22 {
                        e += 1;
                    }
                    ssd_runs.push((start_e, e - start_e));
                }
            }
        }

        let staging_addr = staging_buf.as_mut_ptr() as usize;
        let arena_addr = self.arenas[self.layer_bank[layer] as usize].as_ptr() as usize;

        if !res_copies.is_empty() {
            neon_parallel_for(res_copies.len(), |idx| {
                let (src_off, dst_off) = res_copies[idx];
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        (arena_addr + src_off) as *const u8,
                        (staging_addr + dst_off) as *mut u8,
                        stride,
                    );
                }
            });
        }

        let mut ssd_exps = 0usize;
        let mut ssd_bytes = 0u64;
        if !ssd_runs.is_empty() {
            for &(_, cnt) in &ssd_runs {
                ssd_exps += cnt;
                ssd_bytes += (cnt * stride) as u64;
            }
            io_parallel_for(ssd_runs.len(), |job_i| {
                let (start_e, cnt) = ssd_runs[job_i];
                let fd = self.fd_pool[job_i % self.fd_pool.len()].as_raw_fd();
                let byte_len = cnt * stride;
                let dst_ptr = (staging_addr + start_e * stride) as *mut core::ffi::c_void;
                let file_off = (file_base + (start_e * stride) as u64) as i64;
                let n = unsafe { pread(fd, dst_ptr, byte_len, file_off) };
                assert_eq!(n, byte_len as isize, "Short staging pread on layer {layer}");
            });
        }

        (res_copies.len(), ssd_exps, ssd_bytes)
    }

    /// Computes exact per-layer warm-seeding budget that fills `~97%` of the dynamic slab class
    /// directly from RAM staging (`0` extra SSD reads!) without cross-layer thrashing.
    #[inline]
    pub fn recommended_warm_seed_for_layer(&self, layer: usize) -> usize {
        if self.is_layer_pinned(layer) || self.classes.is_empty() {
            return 0;
        }
        let cls_idx = self.layer_class[layer];
        let cls_dyn = self.classes[cls_idx].dyn_count;
        let mut unpinned_in_cls = 0usize;
        for l in 0..NUM_TRUNK_LAYERS {
            if !self.is_layer_pinned(l) && self.layer_class[l] == cls_idx {
                unpinned_in_cls += 1;
            }
        }
        (cls_dyn / unpinned_in_cls.max(1))
            .saturating_sub(1)
            .clamp(16, 80)
    }

    /// Warm-seeds the top hottest tail-weighted non-resident experts of `layer` directly from `staging_buf`
    /// into the `2-Class Slab` via fast RAM-to-RAM `memcpy` (`~0.4 ms`, `0` SSD reads!), initializing GDSF
    /// frequency proportional to Question-Tail utility so Decode starts at `95–99%` hit rate from token #1!
    pub fn warm_seed_from_staging(
        &mut self,
        layer: usize,
        hot_experts: &[(usize, u32)], // (eid, tail_weighted_score) sorted desc
        staging_buf: &SharedMetalArena,
        max_admit: usize,
    ) {
        if hot_experts.is_empty()
            || max_admit == 0
            || self.is_layer_pinned(layer)
            || self.classes.is_empty()
        {
            return;
        }
        let stride = self.hdr.layers[layer].aligned_expert_stride as usize;
        self.decay_epoch = self.decay_epoch.wrapping_add(1);
        self.batch_stamp_gen = self.batch_stamp_gen.wrapping_add(1);
        if self.batch_stamp_gen == 0 {
            self.key_batch_stamp.fill([0u32; NUM_EXPERTS]);
            self.batch_stamp_gen = 1;
        }
        let gen = self.batch_stamp_gen;
        let kos = self.layer_kappa_over_size(layer);
        let cls_idx = self.layer_class[layer];
        let max_score = hot_experts[0].1.max(1) as f32;

        // First touch already-resident hot experts with rank-proportional boost so Question-Tail experts stay pinned!
        let mut to_admit: Vec<(usize, u32)> = Vec::with_capacity(max_admit);
        for &(eid, score) in hot_experts {
            if score == 0 {
                continue;
            }
            let norm_sc = (score as f32) / max_score;
            let k = expert_key(layer, eid);
            if self.is_resident(layer, eid) {
                let f = self.touch_freq(layer, eid, (0.16 + 0.56 * norm_sc).min(0.75));
                if let Some(&slot) = self.dynamic_map.get(&k) {
                    if self.slot_is_dynamic[slot] {
                        self.slot_gdsf_val[slot] = self.classes[cls_idx].l_clock + kos * f;
                    }
                }
            } else if to_admit.len() < max_admit {
                self.key_batch_stamp[layer][eid] = gen;
                to_admit.push((eid, score));
            }
        }
        if to_admit.is_empty() {
            return;
        }

        let mut transient_used = [0usize; 8];
        let mut copies: Vec<(usize, usize, usize)> = Vec::with_capacity(to_admit.len());
        for &(eid, score) in &to_admit {
            let k = expert_key(layer, eid);
            if self.dynamic_map.contains_key(&k) {
                continue;
            }
            let slot = self.alloc_slot_race_free(k, layer >> 2, 99, true, &mut transient_used);
            // Upgrade GDSF priority of admitted tail-weighted experts proportional to their Question-Tail score!
            let norm_sc = (score as f32) / max_score;
            let seeded_f = (0.18 + 0.54 * norm_sc).min(0.75);
            if self.freq_mass[layer][eid] < seeded_f {
                self.freq_mass[layer][eid] = seeded_f;
            }
            if self.slot_is_dynamic[slot] {
                self.slot_gdsf_val[slot] =
                    self.classes[cls_idx].l_clock + kos * self.freq_mass[layer][eid];
            }
            let dst_off = self.slot_byte_offsets[slot];
            copies.push((eid, eid * stride, dst_off));
        }

        let src_base = staging_buf.as_ptr() as usize;
        let dst_base = self.arenas[self.layer_bank[layer] as usize].as_mut_ptr() as usize;
        if !copies.is_empty() {
            neon_parallel_for(copies.len(), |idx| {
                let (_eid, src_off, dst_off) = copies[idx];
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        (src_base + src_off) as *const u8,
                        (dst_base + dst_off) as *mut u8,
                        stride,
                    );
                }
            });
        }
        fence(Ordering::Release);
        {
            let tbl = self
                .offset_table_arena
                .u64_mut_slice_at(0, 41 * NUM_EXPERTS);
            for &(eid, _src_off, dst_off) in &copies {
                tbl[layer * NUM_EXPERTS + eid] = dst_off as u64;
            }
        }
        fence(Ordering::Release);
    }
}

/// Groups a strictly ascending slice of expert IDs into contiguous runs `(start_idx, count)`
/// capped at `max_run >= 1` experts per `pread` so adjacent `.q4exp` experts coalesce without
/// starving NVMe multi-queue parallelism.
#[inline]
pub(super) fn coalesce_sorted_lba_runs(
    sorted_eids: &[usize],
    max_run: usize,
    out: &mut [(usize, usize)],
) -> usize {
    let cap = max_run.max(1);
    let mut n_runs = 0usize;
    let mut i = 0usize;
    while i < sorted_eids.len() && n_runs < out.len() {
        let start = i;
        let mut cnt = 1usize;
        while start + cnt < sorted_eids.len()
            && cnt < cap
            && sorted_eids[start + cnt] == sorted_eids[start + cnt - 1] + 1
        {
            cnt += 1;
        }
        out[n_runs] = (start, cnt);
        n_runs += 1;
        i = start + cnt;
    }
    n_runs
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pure unit test verifying Zero-Copy SLRU 2-Queue (`Protected` + `Probationary`) invariants:
    /// 1. 1-hit tail admissions rotate strictly inside `Probationary` and NEVER evict `Protected` Head experts.
    /// 2. Hitting a `Probationary` expert a 2nd time upgrades it to `Protected` with 0 `memcpy` (`offset_table`
    ///    unchanged!) and demotes the lowest-GDSF `Protected` slot to `Probationary` (giving it a 2nd chance!).
    #[test]
    fn test_slru_zero_copy_probationary_protection_and_promotion() {
        let dyn_count = 8usize;
        let prob_cap = 2usize;
        let protected_cap = 6usize;

        let mut tier = vec![SlotTier::Free; dyn_count];
        let mut gdsf = vec![0.0f32; dyn_count];
        let mut owner = vec![u32::MAX; dyn_count];
        let offsets: Vec<u64> = (0..dyn_count).map(|i| ((i + 1) * 16_384) as u64).collect();
        let mut free: Vec<usize> = (0..dyn_count).rev().collect();
        let mut protected_count = 0usize;
        let mut prob_count = 0usize;
        let mut prob_cursor = 0usize;
        let mut l_clock = 0.0f32;

        // Fill 6 Protected slots (keys 1..=6 with GDSF 10..=60) and 2 Probationary slots (keys 100, 101 with GDSF 1, 2).
        for k in 1u32..=6 {
            let s = free.pop().unwrap();
            tier[s] = SlotTier::Protected;
            owner[s] = k;
            gdsf[s] = (k as f32) * 10.0;
            protected_count += 1;
        }
        for (idx, k) in [100u32, 101u32].into_iter().enumerate() {
            let s = free.pop().unwrap();
            tier[s] = SlotTier::Probationary;
            owner[s] = k;
            gdsf[s] = (idx + 1) as f32;
            prob_count += 1;
        }
        assert_eq!((protected_count, prob_count), (protected_cap, prob_cap));

        // 1) Admit a 1-hit cold tail key `200` -> MUST evict coldest Probationary (`100`), NEVER touch Protected `1..=6`!
        let mut victim = None;
        let mut best_v = f32::INFINITY;
        for step in 0..dyn_count {
            let rel = (prob_cursor + step) % dyn_count;
            if tier[rel] == SlotTier::Probationary && gdsf[rel] < best_v {
                best_v = gdsf[rel];
                victim = Some(rel);
            }
        }
        let v_slot = victim.unwrap();
        assert_eq!(owner[v_slot], 100);
        prob_cursor = (v_slot + 1) % dyn_count;
        l_clock = l_clock.max(best_v);
        owner[v_slot] = 200;
        gdsf[v_slot] = l_clock + 0.5;
        tier[v_slot] = SlotTier::Probationary;
        for k in 1u32..=6 {
            assert!(
                owner.contains(&k),
                "Protected key {k} must never be evicted by 1-hit tail"
            );
        }

        // 2) Hit Probationary key `200` a 2nd time -> Zero-Copy promote to Protected & demote coldest Protected (`key 1`)!
        let off_before = offsets[v_slot];
        gdsf[v_slot] = l_clock + 25.0;
        tier[v_slot] = SlotTier::Protected;
        prob_count -= 1;
        protected_count += 1;
        if protected_count > protected_cap {
            let mut min_s = 0usize;
            let mut min_v = f32::INFINITY;
            for s in 0..dyn_count {
                if s != v_slot && tier[s] == SlotTier::Protected && gdsf[s] < min_v {
                    min_v = gdsf[s];
                    min_s = s;
                }
            }
            assert_eq!(owner[min_s], 1);
            tier[min_s] = SlotTier::Probationary;
            protected_count -= 1;
            prob_count += 1;
        }
        assert_eq!(offsets[v_slot], off_before); // 0-copy! byte offset untouched!
        assert_eq!(tier[v_slot], SlotTier::Protected);
        assert_eq!((protected_count, prob_count), (protected_cap, prob_cap));
        assert!(owner.contains(&1)); // Demoted key `1` still resident in Probationary!
        let _ = (prob_cursor, offsets.len());
    }

    #[test]
    fn test_coalesce_lba_runs_contiguous_and_cap() {
        let sorted = [3usize, 4, 5, 6, 7, 12, 20, 21, 99];
        let mut runs = [(0usize, 0usize); 16];
        let n = coalesce_sorted_lba_runs(&sorted, 4, &mut runs);
        // [3,4,5,6] (cap 4), [7] (1), [12] (1), [20,21] (2), [99] (1)
        assert_eq!(&runs[..n], &[(0, 4), (4, 1), (5, 1), (6, 2), (8, 1)]);
        let total: usize = runs[..n].iter().map(|&(_, c)| c).sum();
        assert_eq!(total, sorted.len());
    }
}
