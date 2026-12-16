//! Unified 2-Zone Ping-Pong `LayerScratchRing` (`Zone 2`) sharing the same `MTLBuffer` as `Zone 1`.
//!
//! Each Metal bank that hosts unpinned layers reserves `2 * slots_per_bank * bank_max_stride`
//! bytes at the tail of its `SharedMetalArena` (`Bank 0` and `Bank 1`). Both Zero-Replay
//! Layer-Pipelined Decode and `CompactActiveTiled` Prefill stream exact active cold experts
//! into `Bank 0 / Bank 1` via `F_NOCACHE` `pread` while the Metal GPU concurrently reads the
//! opposite bank and `Zone 1` — with zero heap allocations in hot paths and zero extra staging RAM.

use std::sync::atomic::{fence, Ordering};

use super::config::NUM_EXPERTS;

/// A single expert slot currently bound inside a `Zone 2` Ping-Pong bank.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScratchBinding {
    pub layer: usize,
    pub expert: usize,
    pub byte_offset: u64,
}

/// Per-Metal-bank double-buffered (`Bank 0` / `Bank 1`) scratch region at the tail of `arenas[bank_idx]`.
#[derive(Clone, Debug)]
pub struct BankScratchRing {
    pub bank_idx: usize,
    pub stride: usize,
    pub slots_per_bank: usize,
    pub zone2_start: usize,
    pub zone2_end: usize,
    pub ping_base: [usize; 2],
    pub active_layer: [Option<usize>; 2],
    pub bindings: [Vec<ScratchBinding>; 2],
}

impl BankScratchRing {
    pub fn new(bank_idx: usize, zone2_start: usize, stride: usize, slots_per_bank: usize) -> Self {
        let bank_bytes = slots_per_bank * stride;
        let ping0 = zone2_start;
        let ping1 = zone2_start + bank_bytes;
        let zone2_end = ping1 + bank_bytes;
        Self {
            bank_idx,
            stride,
            slots_per_bank,
            zone2_start,
            zone2_end,
            ping_base: [ping0, ping1],
            active_layer: [None, None],
            bindings: [
                Vec::with_capacity(slots_per_bank),
                Vec::with_capacity(slots_per_bank),
            ],
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.slots_per_bank == 0
    }

    #[inline]
    pub fn ping_range(&self, ping_id: usize) -> (u64, u64) {
        let p = ping_id & 1;
        let start = self.ping_base[p] as u64;
        let end = (self.ping_base[p] + self.slots_per_bank * self.stride) as u64;
        (start, end)
    }

    #[inline]
    pub fn contains_offset(&self, byte_off: u64) -> bool {
        byte_off >= self.zone2_start as u64 && byte_off < self.zone2_end as u64
    }

    #[inline]
    pub fn contains_in_ping(&self, ping_id: usize, byte_off: u64) -> bool {
        let (s, e) = self.ping_range(ping_id);
        byte_off >= s && byte_off < e
    }

    /// Releases every binding currently held by `ping_id`, invalidating ONLY entries in
    /// `offset_table` that still point inside `ping_id`'s byte range (so `Zone 1` & promoted
    /// entries are strictly preserved!). Zero heap allocations.
    pub fn release_ping(&mut self, ping_id: usize, offset_table: &mut [u64]) {
        let p = ping_id & 1;
        let (range_start, range_end) = self.ping_range(p);
        for b in &self.bindings[p] {
            let idx = b.layer * NUM_EXPERTS + b.expert;
            let cur = offset_table[idx];
            if cur >= range_start && cur < range_end {
                offset_table[idx] = u64::MAX;
            }
        }
        self.bindings[p].clear();
        self.active_layer[p] = None;
        fence(Ordering::Release);
    }

    /// Releases both Ping-Pong banks cleanly (e.g., on cache reset or before switching to Fused mode).
    pub fn release_all(&mut self, offset_table: &mut [u64]) {
        self.release_ping(0, offset_table);
        self.release_ping(1, offset_table);
    }

    /// Computes the exact destination byte offset for `slot_idx` inside `ping_id`.
    #[inline]
    pub fn slot_offset(&self, ping_id: usize, slot_idx: usize) -> usize {
        debug_assert!(slot_idx < self.slots_per_bank);
        self.ping_base[ping_id & 1] + slot_idx * self.stride
    }

    /// Records a newly loaded binding and publishes it into `offset_table`.
    #[inline]
    pub fn bind_slot(
        &mut self,
        ping_id: usize,
        layer: usize,
        expert: usize,
        byte_offset: u64,
        offset_table: &mut [u64],
    ) {
        let p = ping_id & 1;
        self.active_layer[p] = Some(layer);
        self.bindings[p].push(ScratchBinding {
            layer,
            expert,
            byte_offset,
        });
        offset_table[layer * NUM_EXPERTS + expert] = byte_offset;
    }

    /// Returns the number of currently occupied slots in `ping_id`.
    #[inline]
    pub fn used_slots(&self, ping_id: usize) -> usize {
        self.bindings[ping_id & 1].len()
    }

    /// Returns the remaining free slot capacity in `ping_id`.
    #[inline]
    pub fn free_slots(&self, ping_id: usize) -> usize {
        self.slots_per_bank
            .saturating_sub(self.bindings[ping_id & 1].len())
    }
}

/// Multi-bank container for `Zone 2` Ping-Pong scratch rings (1 ring per Metal bank).
#[derive(Clone, Debug)]
pub struct LayerScratchRing {
    pub banks: Vec<BankScratchRing>,
    pub total_scratch_loads: u64,
    pub total_scratch_hits: u64,
    pub total_promotions_to_zone1: u64,
}

impl LayerScratchRing {
    pub fn new(banks: Vec<BankScratchRing>) -> Self {
        Self {
            banks,
            total_scratch_loads: 0,
            total_scratch_hits: 0,
            total_promotions_to_zone1: 0,
        }
    }

    #[inline]
    pub fn bank(&self, bank_idx: usize) -> Option<&BankScratchRing> {
        self.banks.get(bank_idx).filter(|b| !b.is_empty())
    }

    #[inline]
    pub fn bank_mut(&mut self, bank_idx: usize) -> Option<&mut BankScratchRing> {
        self.banks.get_mut(bank_idx).filter(|b| !b.is_empty())
    }

    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.banks
            .iter()
            .map(|b| b.zone2_end.saturating_sub(b.zone2_start))
            .sum()
    }

    #[inline]
    pub fn slots_per_bank(&self, bank_idx: usize) -> usize {
        self.banks
            .get(bank_idx)
            .map(|b| b.slots_per_bank)
            .unwrap_or(0)
    }

    pub fn release_all_banks(&mut self, offset_table: &mut [u64]) {
        for b in &mut self.banks {
            if !b.is_empty() {
                b.release_all(offset_table);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_layer_scratch_ring_bind_release_preserves_zone1() {
        let zone1_end = 100 * 16_384;
        let stride = 2 * 16_384;
        let mut ring = BankScratchRing::new(0, zone1_end, stride, 4);
        let mut tbl = vec![u64::MAX; 41 * NUM_EXPERTS];

        // Seed a Zone 1 resident expert at layer 0, expert 5
        let zone1_off = 3 * 16_384u64;
        tbl[5] = zone1_off;

        // Bind experts (0, 10) and (0, 11) in ping 0, and (1, 20) in ping 1
        let off10 = ring.slot_offset(0, 0) as u64;
        let off11 = ring.slot_offset(0, 1) as u64;
        let off20 = ring.slot_offset(1, 0) as u64;
        ring.bind_slot(0, 0, 10, off10, &mut tbl);
        ring.bind_slot(0, 0, 11, off11, &mut tbl);
        ring.bind_slot(1, 1, 20, off20, &mut tbl);

        assert_eq!(tbl[10], off10);
        assert_eq!(tbl[11], off11);
        assert_eq!(tbl[NUM_EXPERTS + 20], off20);
        assert!(ring.contains_in_ping(0, off10));
        assert!(!ring.contains_in_ping(0, zone1_off));
        assert!(ring.contains_in_ping(1, off20));

        // Simulate promoting (0, 11) from Zone 2 to Zone 1 before releasing ping 0!
        let promoted_off = 7 * 16_384u64;
        tbl[11] = promoted_off;

        // Release ping 0: must clear (0, 10), MUST NOT clobber promoted (0, 11), Zone 1 (0, 5), or ping 1 (1, 20)!
        ring.release_ping(0, &mut tbl);
        assert_eq!(tbl[10], u64::MAX);
        assert_eq!(tbl[11], promoted_off);
        assert_eq!(tbl[5], zone1_off);
        assert_eq!(tbl[NUM_EXPERTS + 20], off20);
        assert_eq!(ring.used_slots(0), 0);
        assert_eq!(ring.used_slots(1), 1);

        ring.release_ping(1, &mut tbl);
        assert_eq!(tbl[NUM_EXPERTS + 20], u64::MAX);
        assert_eq!(tbl[5], zone1_off);
    }
}
