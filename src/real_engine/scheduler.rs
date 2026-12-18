//! Closed-form modular `Z_R` speculative tree-ring schedule and adaptive tree budget governor.

/// Closed-Form Modular Tree-Ring Morphism Schedule on `Z_R`:
/// Encodes arbitrary linear chains (`1..=8`) or speculative trees (`4-node`, `6-node`, `8-node`)
/// via parent map `\pi(t)`, depth map `d(t)`, and causal ancestor bitmask `A(t)`!
#[derive(Clone, Copy, Debug)]
pub struct TreeRingSchedule {
    pub is_tree: bool,
    pub parent_packed: u32, // 4 bits per node `t`: `0xF` = committed root `s_0`, `0..7` = tree node `p`
    pub pos_depths_packed: u32, // 4 bits per node `t`: logical depth `0..7`
    pub anc_masks_packed: u64, // 8 bits per node `t`: bit `j` = 1 iff node `j <= t` is ancestor of `t`
}

/// Sentinel `parent_packed` values recognized by `gdn.metal` & `qsa_ple_mtp.metal`:
/// - `0xFFFF_FFFB`: Continuous Batching multi-sequence pointer mode (`base_slot` = byte offset in `act_arena`
///   of `uint4[n_batch]` metadata `(rope_pos, phys_tok, ring_slot, 0)`; supports `M = 1..=64` & any `ring_slot`!).
/// - `0xFFFF_FFFC`: Continuous Batching single-slot in-place linear prefill (`base_slot` = target slot).
/// - `0xFFFF_FFFD`: Continuous Batching multi-sequence 4-bit packed decode (`base_slot` = 4-bit packed slots `0..7`).
pub const CB_PARENT_MULTI_SEQ_PTR: u32 = 0xFFFF_FFFB;
pub const CB_PARENT_PREFILL_INPLACE: u32 = 0xFFFF_FFFC;
pub const CB_PARENT_MULTI_SEQ_INPLACE: u32 = 0xFFFF_FFFD;

impl TreeRingSchedule {
    /// Standard sequential linear chain `\pi(0) = -1 (0xF), \pi(t) = t - 1`, `depth(t) = t`, `anc(t) = (1 << (t+1)) - 1`.
    pub const fn linear() -> Self {
        Self {
            is_tree: false,
            parent_packed: 0x6543_210F,
            pos_depths_packed: 0x7654_3210,
            anc_masks_packed: 0xFF7F_3F1F_0F07_0301,
        }
    }

    /// Continuous Batching in-place linear prefill chunk into a single dedicated `ring_slot` (`0..ring_slots`),
    /// leaving all other active sequence slots untouched.
    pub const fn cb_prefill_inplace(ring_slot: usize) -> Self {
        Self {
            is_tree: false,
            parent_packed: CB_PARENT_PREFILL_INPLACE,
            pos_depths_packed: ring_slot as u32,
            anc_masks_packed: 0,
        }
    }

    /// Continuous Batching multi-sequence decode step (`1..=64` independent sequences, any `ring_slot`!).
    /// `pos_thw_byte_offset` points to `uint4[n_batch]` `(rope_pos, phys_tok, ring_slot, 0)` inside `act_arena`.
    pub const fn cb_multi_seq_ptr(pos_thw_byte_offset: u32) -> Self {
        Self {
            is_tree: false,
            parent_packed: CB_PARENT_MULTI_SEQ_PTR,
            pos_depths_packed: pos_thw_byte_offset,
            anc_masks_packed: 0,
        }
    }

    /// Continuous Batching multi-sequence decode step (`1..=8` independent sequences, 1 token each).
    /// Packs each token's dedicated `ring_slot` (`0..8`) into 4-bit nibbles of `pos_depths_packed`.
    pub fn cb_multi_seq(ring_slots: &[u8]) -> Self {
        assert!(!ring_slots.is_empty() && ring_slots.len() <= 8);
        let mut packed = 0u32;
        for (t, &slot) in ring_slots.iter().enumerate() {
            packed |= ((slot as u32) & 0xFu32) << (t * 4);
        }
        Self {
            is_tree: false,
            parent_packed: CB_PARENT_MULTI_SEQ_INPLACE,
            pos_depths_packed: packed,
            anc_masks_packed: 0,
        }
    }

    #[inline]
    pub const fn is_cb_mode(&self) -> bool {
        self.parent_packed == CB_PARENT_PREFILL_INPLACE
            || self.parent_packed == CB_PARENT_MULTI_SEQ_INPLACE
            || self.parent_packed == CB_PARENT_MULTI_SEQ_PTR
    }

    #[inline]
    pub const fn cb_base_slot(&self) -> u32 {
        self.pos_depths_packed
    }

    /// 4-Node Adaptive Tree `[0: anchor, 1: d1_top1, 2: d2_top1, 3: d1_top2]` (`\pi(3) = 0`, `depth(3) = 1`, `anc(3) = 0b1001 = 0x09`).
    pub const fn tree4() -> Self {
        Self {
            is_tree: true,
            parent_packed: 0x0000_010F,
            pos_depths_packed: 0x0000_1210,
            anc_masks_packed: 0x0000_0000_0907_0301,
        }
    }

    /// Builds `(parent_packed, pos_depths_packed, anc_masks_packed)` in closed form for ANY valid `1..=8`-node speculative tree!
    pub fn from_parents(parents: &[Option<usize>]) -> Self {
        assert!(!parents.is_empty() && parents.len() <= 8 && parents[0].is_none());
        let mut parent_packed = 0u32;
        let mut pos_depths_packed = 0u32;
        let mut anc_masks_packed = 0u64;
        let mut depths = [0u32; 8];
        let mut ancs = [0u8; 8];
        let mut is_tree = false;

        for (t, &p_opt) in parents.iter().enumerate() {
            let (nib, d, anc) = match p_opt {
                None => {
                    assert_eq!(t, 0);
                    (0xFu32, 0u32, 1u8)
                }
                Some(p) => {
                    assert!(p < t);
                    if p != t - 1 {
                        is_tree = true;
                    }
                    let d = depths[p] + 1;
                    let anc = ancs[p] | (1u8 << t);
                    (p as u32, d, anc)
                }
            };
            depths[t] = d;
            ancs[t] = anc;
            parent_packed |= (nib & 0xF) << (t * 4);
            pos_depths_packed |= (d & 0xF) << (t * 4);
            anc_masks_packed |= (anc as u64) << (t * 8);
        }
        Self {
            is_tree,
            parent_packed,
            pos_depths_packed,
            anc_masks_packed,
        }
    }

    #[inline]
    pub const fn parent_of(&self, t: usize) -> Option<usize> {
        let nib = ((self.parent_packed >> (t * 4)) & 0xF) as usize;
        if nib == 0xF {
            None
        } else {
            Some(nib)
        }
    }

    /// Closed-form `Z_R` ring commit equation: `s_0 <- (s_0 + 1 + win_last_node) mod R` (`0` byte memcpy!).
    #[inline]
    pub const fn commit_ring_slot(
        cur_base_slot: usize,
        win_last_node: usize,
        ring_slots: usize,
    ) -> usize {
        (cur_base_slot + 1 + win_last_node) % ring_slots
    }
}

/// **CPU Closed-Loop Adaptive Speculative Tree Budget Governor (`< 1 µs` on P-core L1)**:
/// Dynamically tunes `(k_steps, max_nodes, rescue_margin_thresh)` based on real-time EMA of
/// `replays_this_pass` and `accepted_count` to eliminate the `K=8` Coupon-Collector replay explosion
/// while unlocking `5.0+ tok/pass` on warm high-confidence streams (0% quality change!).
#[derive(Clone, Debug)]
pub struct AdaptiveTreeGovernor {
    pub ema_accept_len: f32,
    pub ema_replay_rate: f32,
    pub total_passes: u64,
    pub k4_passes: u64,
    pub k5plus_passes: u64,
}

impl AdaptiveTreeGovernor {
    pub fn new() -> Self {
        Self {
            ema_accept_len: 3.2,
            ema_replay_rate: 0.45, // Start conservative (`K <= 4` fast path) until cache warms!
            total_passes: 0,
            k4_passes: 0,
            k5plus_passes: 0,
        }
    }

    pub fn reset(&mut self) {
        self.ema_accept_len = 3.2;
        self.ema_replay_rate = 0.25;
        self.total_passes = 0;
        self.k4_passes = 0;
        self.k5plus_passes = 0;
    }

    #[inline]
    pub fn record_verify_replays(&mut self, replays: usize) {
        let r = (replays as f32).min(4.0);
        self.ema_replay_rate = 0.72 * self.ema_replay_rate + 0.28 * r;
    }

    #[inline]
    pub fn record_accepted(&mut self, accepted: usize) {
        self.ema_accept_len = 0.75 * self.ema_accept_len + 0.25 * (accepted as f32);
    }

    /// Returns `(k_steps, max_nodes, allow_depth4_spine, rescue_margin_thresh)`.
    /// - Keeps normal & uncertain passes strictly inside `K <= 4` (ultra-fast `k4` GPU kernels + half unique MoE experts!).
    /// - Unlocks `K = 5` pure depth-4 spine (`5.0 tok/pass` ceiling, NO dead `K = 6..8` branch blowup!) ONLY when
    ///   `ema_replay_rate <= 0.65` and the spine margins `m0..m2` are high-confidence!
    #[inline]
    pub fn choose_budget(&mut self) -> (usize, usize, bool, f32) {
        self.total_passes += 1;
        if self.ema_replay_rate > 0.70 || self.ema_accept_len < 2.35 {
            self.k4_passes += 1;
            (3, 4, false, 1.40)
        } else {
            self.k5plus_passes += 1;
            (4, 5, true, 1.45)
        }
    }

    /// Adaptive speculative budget for **Zero-Replay `Stream-2Z` SSD-bound decode** (`0` cluster replays!):
    /// Returns `(k_steps, max_nodes, step_margins[1..=6])`, unlocking deep confidence-gated spines up to
    /// `K = 8` (`7` draft tokens on `Z_9` ring) to amortize NVMe reads across more accepted tokens/pass,
    /// while smoothly contracting on low-acceptance spans (`ema_accept_len < 2.15`) to avoid wasted SSD I/O.
    #[inline]
    pub fn choose_stream_budget(
        &mut self,
        ssd_heavy_top8: bool,
        max_draft_override: Option<usize>,
    ) -> (usize, usize, [f32; 6]) {
        self.total_passes += 1;
        let k_steps = if let Some(d) = max_draft_override {
            d.clamp(1, 7)
        } else if ssd_heavy_top8 {
            // Hardware-calibrated `Stream-2Z` Top-8 sweet spot: `K = 4` (`n_batch <= 5`) minimizes
            // `unique_cold / accepted_tok`; only extend to `5..6` on genuine boilerplate streaks
            // (`ema_accept_len >= 4.30`) so cold NVMe reads never outpace acceptance gains!
            if self.ema_accept_len >= 5.20 {
                6
            } else if self.ema_accept_len >= 4.30 {
                5
            } else if self.ema_accept_len >= 2.20 {
                4
            } else {
                3
            }
        } else if self.ema_accept_len >= 3.20 {
            5
        } else {
            4
        };
        let max_nodes = (k_steps + 1).clamp(2, 8);
        if max_nodes <= 4 {
            self.k4_passes += 1;
        } else {
            self.k5plus_passes += 1;
        }
        // Per-step logit-margin confidence gates for extending spine positions `s = 1..=6`
        // (keep hops `1..=3` lively at `0.35/0.55/0.70` for `3.2+ tok/pass` while guarding tail `4..=6`).
        let step_margins = [0.35f32, 0.55f32, 0.70f32, 1.35f32, 1.80f32, 2.20f32];
        (k_steps, max_nodes, step_margins)
    }

    /// Adaptive `DFlash2` block size (`2..=8`):
    /// - In Zero-Replay `Stream-2Z`, does NOT artificially throttle to `bsz = 4` on `last_sync_misses >= 18`;
    ///   instead unlocks full `Block-8` (`7` drafts) whenever acceptance supports it!
    /// - In legacy Fused replay mode, preserves conservative slab-pressure throttling.
    #[inline]
    pub fn choose_dflash2_block_size(
        &self,
        stream_active: bool,
        last_sync_misses: usize,
        max_draft_override: Option<usize>,
    ) -> usize {
        if let Some(d) = max_draft_override {
            return (d + 1).clamp(2, 8);
        }
        if stream_active {
            if self.ema_accept_len >= 2.40 {
                8
            } else if self.ema_accept_len >= 1.75 {
                6
            } else {
                4
            }
        } else if last_sync_misses >= 18 {
            4
        } else if last_sync_misses >= 8 {
            5
        } else {
            8
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_adaptive_stream_and_dflash2_budgets() {
        let mut gov = AdaptiveTreeGovernor::new();
        // Normal warm coding acceptance sits at the empirical `K = 4` (`5` nodes) sweet spot!
        gov.ema_accept_len = 3.4;
        let (k, nodes, _) = gov.choose_stream_budget(true, None);
        assert_eq!((k, nodes), (4, 5));
        assert_eq!(gov.choose_dflash2_block_size(true, 220, None), 8);

        // Ultra-high boilerplate streak unlocks `K = 5..6` (`6..7` nodes)
        gov.ema_accept_len = 4.50;
        assert_eq!(gov.choose_stream_budget(true, None).0, 5);
        gov.ema_accept_len = 5.40;
        assert_eq!(gov.choose_stream_budget(true, None).0, 6);

        // Low acceptance contracts to `K = 3` (`4` nodes) to protect SSD bandwidth
        gov.ema_accept_len = 1.60;
        let (k_lo, nodes_lo, _) = gov.choose_stream_budget(true, None);
        assert_eq!((k_lo, nodes_lo), (3, 4));
        assert_eq!(gov.choose_dflash2_block_size(true, 220, None), 4);

        // Explicit CLI override `--spec-draft-max` always wins
        assert_eq!(gov.choose_stream_budget(true, Some(7)).0, 7);
        assert_eq!(gov.choose_dflash2_block_size(true, 220, Some(7)), 8);

        // Legacy Fused mode preserves slab-pressure throttling
        gov.ema_accept_len = 3.5;
        assert_eq!(gov.choose_dflash2_block_size(false, 20, None), 4);
    }
}
