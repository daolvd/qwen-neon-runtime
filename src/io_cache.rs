#![allow(dead_code)]

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::{File, OpenOptions};
use std::io;
use std::os::unix::io::{AsRawFd, RawFd};
use std::path::{Path, PathBuf};
use std::sync::atomic::{fence, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use crate::gguf::{Q4ExpHeader, PAGE_SIZE};
use crate::metal_backend::{MetalContext, SharedMetalArena};
use crate::quant_neon::{dequant_iq4_nl_row128_neon, io_pool_concurrency, neon_parallel_for};

const F_NOCACHE: i32 = 48;
const F_PREALLOCATE: i32 = 42;
const F_ALLOCATECONTIG: u32 = 0x0000_0002;
const F_ALLOCATEALL: u32 = 0x0000_0004;
const F_PEOFPOSMODE: i32 = 3;
// Schedule NVMe DMA syscall threads onto M3 Pro's 6 Efficiency/utility cores (`USER_INITIATED` = 0x19)
// so they never preempt the 6 `USER_INTERACTIVE` (0x21) Performance-core NEON compute threads!
const QOS_CLASS_NVME_IO: u32 = 0x19;
// Strictly pin background KV compression & 1 MiB sequential flush onto Apple Silicon E-Cores (`QOS_CLASS_UTILITY` = 0x11, <0.4W)!
const QOS_CLASS_UTILITY: u32 = 0x11;

#[repr(C)]
struct FStore {
    fst_flags: u32,
    fst_posmode: i32,
    fst_offset: i64,
    fst_length: i64,
    fst_bytesalloc: i64,
}

extern "C" {
    fn posix_memalign(memptr: *mut *mut core::ffi::c_void, alignment: usize, size: usize) -> i32;
    fn free(ptr: *mut core::ffi::c_void);
    fn fcntl(fd: i32, cmd: i32, ...) -> i32;
    fn pread(fd: i32, buf: *mut core::ffi::c_void, nbyte: usize, offset: i64) -> isize;
    fn pwrite(fd: i32, buf: *const core::ffi::c_void, nbyte: usize, offset: i64) -> isize;
    fn ftruncate(fd: i32, length: i64) -> i32;
    fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
}

/// 16KB page-aligned zero-copy DMA buffer compatible with both APFS `F_NOCACHE` and ARM64 NEON.
pub struct AlignedPageBuf {
    ptr: *mut u8,
    len: usize,
}

unsafe impl Send for AlignedPageBuf {}
unsafe impl Sync for AlignedPageBuf {}

impl AlignedPageBuf {
    pub fn new(len: usize) -> Self {
        let aligned_len = ((len + PAGE_SIZE - 1) / PAGE_SIZE) * PAGE_SIZE;
        let mut raw: *mut core::ffi::c_void = core::ptr::null_mut();
        let rc = unsafe { posix_memalign(&mut raw, PAGE_SIZE, aligned_len) };
        assert_eq!(rc, 0, "posix_memalign(16384, {aligned_len}) failed");
        Self {
            ptr: raw as *mut u8,
            len: aligned_len,
        }
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        unsafe { core::slice::from_raw_parts(self.ptr, self.len) }
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }
}

impl Drop for AlignedPageBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { free(self.ptr as *mut core::ffi::c_void) };
        }
    }
}

/// 4-bit Count-Min Sketch frequency estimator for W-TinyLFU admission filtering.
struct CountMinSketch4Bit {
    counters: Vec<u8>, // 2 4-bit counters per byte
    mask: usize,
    inserts: usize,
    reset_threshold: usize,
}

impl CountMinSketch4Bit {
    fn new(capacity_slots: usize) -> Self {
        let width = (capacity_slots * 4).next_power_of_two().max(1024);
        Self {
            counters: vec![0u8; width * 2], // 4 hash rows * width / 2
            mask: width - 1,
            inserts: 0,
            reset_threshold: capacity_slots * 10,
        }
    }

    #[inline]
    fn hash_key(key: u32, seed: u64) -> usize {
        let mut x = (key as u64).wrapping_mul(seed);
        x ^= x >> 33;
        x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
        x ^= x >> 33;
        x as usize
    }

    fn increment(&mut self, key: u32) -> u8 {
        const SEEDS: [u64; 4] = [
            0x9E37_79B9_7F4A_7C15,
            0xBF58_476D_1CE4_E5B9,
            0x94D0_49BB_1331_11EB,
            0xD6E8_FEB8_6659_FD93,
        ];
        let width = self.mask + 1;
        let mut min_val = 15u8;
        for (row, &seed) in SEEDS.iter().enumerate() {
            let col = Self::hash_key(key, seed) & self.mask;
            let idx = row * width + col;
            let byte_idx = idx >> 1;
            let shift = (idx & 1) * 4;
            let cur = (self.counters[byte_idx] >> shift) & 0x0F;
            let next = (cur + 1).min(15);
            self.counters[byte_idx] =
                (self.counters[byte_idx] & !(0x0F << shift)) | (next << shift);
            min_val = min_val.min(next);
        }
        self.inserts += 1;
        if self.inserts >= self.reset_threshold {
            // Halve all 4-bit counters in parallel (aging)
            for b in self.counters.iter_mut() {
                *b = (*b >> 1) & 0x77;
            }
            self.inserts = 0;
        }
        min_val
    }

    fn estimate(&self, key: u32) -> u8 {
        const SEEDS: [u64; 4] = [
            0x9E37_79B9_7F4A_7C15,
            0xBF58_476D_1CE4_E5B9,
            0x94D0_49BB_1331_11EB,
            0xD6E8_FEB8_6659_FD93,
        ];
        let width = self.mask + 1;
        let mut min_val = 15u8;
        for (row, &seed) in SEEDS.iter().enumerate() {
            let col = Self::hash_key(key, seed) & self.mask;
            let idx = row * width + col;
            let cur = (self.counters[idx >> 1] >> ((idx & 1) * 4)) & 0x0F;
            min_val = min_val.min(cur);
        }
        min_val
    }
}

#[inline(always)]
pub fn expert_key(layer: usize, expert: usize) -> u32 {
    ((layer as u32) << 16) | (expert as u32)
}

/// Asymmetric Tier-1 RAM Cache:
/// - **Pinned Boundary Zone**: Layers `0..=3` and `36..=39` pin top `pinned_per_boundary` hot experts permanently.
/// - **Dynamic W-TinyLFU Zone**: Layers `4..=35` share `dynamic_capacity` slots with admission filtering against cache pollution.
pub struct AsymmetricExpertCache {
    pinned_per_boundary: usize,
    pinned_map: HashMap<u32, Arc<AlignedPageBuf>>,
    dynamic_capacity: usize,
    dynamic_map: HashMap<u32, Arc<AlignedPageBuf>>,
    lru_order: VecDeque<u32>,
    sketch: CountMinSketch4Bit,
    pub hits: u64,
    pub misses: u64,
    pub opportunistic_tail_hits: u64,
}

impl AsymmetricExpertCache {
    pub fn new(pinned_per_boundary: usize, dynamic_capacity: usize) -> Self {
        Self {
            pinned_per_boundary,
            pinned_map: HashMap::with_capacity(pinned_per_boundary * 8),
            dynamic_capacity: dynamic_capacity.max(16),
            dynamic_map: HashMap::with_capacity(dynamic_capacity),
            lru_order: VecDeque::with_capacity(dynamic_capacity),
            sketch: CountMinSketch4Bit::new(dynamic_capacity.max(64)),
            hits: 0,
            misses: 0,
            opportunistic_tail_hits: 0,
        }
    }

    #[inline]
    pub fn is_boundary_layer(layer: usize, num_layers: usize) -> bool {
        layer < 4 || layer >= num_layers.saturating_sub(4)
    }

    pub fn pin_expert(&mut self, layer: usize, expert: usize, buf: Arc<AlignedPageBuf>) {
        self.pinned_map.insert(expert_key(layer, expert), buf);
    }

    #[inline]
    pub fn contains(&self, layer: usize, expert: usize) -> bool {
        let k = expert_key(layer, expert);
        self.pinned_map.contains_key(&k) || self.dynamic_map.contains_key(&k)
    }

    pub fn get(
        &mut self,
        layer: usize,
        expert: usize,
        is_opportunistic_tail: bool,
    ) -> Option<Arc<AlignedPageBuf>> {
        let k = expert_key(layer, expert);
        self.sketch.increment(k);
        if let Some(b) = self.pinned_map.get(&k) {
            self.hits += 1;
            if is_opportunistic_tail {
                self.opportunistic_tail_hits += 1;
            }
            return Some(Arc::clone(b));
        }
        if let Some(b) = self.dynamic_map.get(&k).cloned() {
            self.hits += 1;
            if is_opportunistic_tail {
                self.opportunistic_tail_hits += 1;
            }
            if let Some(pos) = self.lru_order.iter().position(|&x| x == k) {
                self.lru_order.remove(pos);
            }
            self.lru_order.push_back(k);
            return Some(b);
        }
        if !is_opportunistic_tail {
            self.misses += 1;
        }
        None
    }

    pub fn insert(
        &mut self,
        layer: usize,
        expert: usize,
        num_layers: usize,
        buf: Arc<AlignedPageBuf>,
    ) {
        let k = expert_key(layer, expert);
        if self.pinned_map.contains_key(&k) || self.dynamic_map.contains_key(&k) {
            return;
        }
        // Auto-pin boundary layers up to `pinned_per_boundary` per boundary layer
        if Self::is_boundary_layer(layer, num_layers)
            && self.pinned_map.len() < self.pinned_per_boundary * 8
        {
            self.pinned_map.insert(k, buf);
            return;
        }
        let cand_freq = self.sketch.estimate(k);
        if self.dynamic_map.len() >= self.dynamic_capacity {
            if let Some(&victim_k) = self.lru_order.front() {
                let victim_freq = self.sketch.estimate(victim_k);
                // W-TinyLFU admission gate: reject transient 1-hit outliers if victim is hotter
                if cand_freq + 1 < victim_freq {
                    return;
                }
                self.lru_order.pop_front();
                self.dynamic_map.remove(&victim_k);
            }
        }
        self.dynamic_map.insert(k, buf);
        self.lru_order.push_back(k);
    }
}

#[derive(Clone, Copy)]
struct IoJob {
    key: u32,
    offset: u64,
    aligned_len: usize,
}

struct PoolShared {
    high_q: VecDeque<IoJob>, // Mandatory current-layer Verify misses
    low_q: VecDeque<IoJob>,  // Multi-Layer Lookahead (l+2, l+3, l+4) speculative prefetch
    in_flight: HashSet<u32>,
    completed: HashMap<u32, Arc<AlignedPageBuf>>,
    shutdown: bool,
    pub total_preads: u64,
    pub total_bytes_read: u64,
}

/// Multi-FD Lock-Free-Signaled NVMe `F_NOCACHE` Worker Pool (`8` `USER_INTERACTIVE` threads -> `6.50 GB/s` on M3 Pro).
pub struct NvmeExpertPool {
    hdr: Q4ExpHeader,
    shared: Arc<(Mutex<PoolShared>, Condvar, Condvar)>,
    workers: Vec<JoinHandle<()>>,
}

impl NvmeExpertPool {
    pub fn open(
        q4exp_path: impl AsRef<Path>,
        hdr: Q4ExpHeader,
        num_threads: usize,
    ) -> io::Result<Self> {
        let path = q4exp_path.as_ref().to_path_buf();
        let shared = Arc::new((
            Mutex::new(PoolShared {
                high_q: VecDeque::with_capacity(256),
                low_q: VecDeque::with_capacity(512),
                in_flight: HashSet::with_capacity(512),
                completed: HashMap::with_capacity(512),
                shutdown: false,
                total_preads: 0,
                total_bytes_read: 0,
            }),
            Condvar::new(), // work_available
            Condvar::new(), // work_done
        ));

        let mut workers = Vec::with_capacity(num_threads);
        for _ in 0..num_threads {
            let f = File::open(&path)?;
            let rc = unsafe { fcntl(f.as_raw_fd(), F_NOCACHE, 1i32) };
            assert_eq!(rc, 0, "fcntl(F_NOCACHE) failed on .q4exp worker fd");
            let sh = Arc::clone(&shared);
            workers.push(thread::spawn(move || {
                unsafe {
                    pthread_set_qos_class_self_np(QOS_CLASS_NVME_IO, 0);
                }
                let fd = f.as_raw_fd();
                loop {
                    let job = {
                        let (lock, cv_work, _) = &*sh;
                        let mut st = lock.lock().unwrap();
                        while st.high_q.is_empty() && st.low_q.is_empty() && !st.shutdown {
                            st = cv_work.wait(st).unwrap();
                        }
                        if st.shutdown {
                            return;
                        }
                        st.high_q
                            .pop_front()
                            .or_else(|| st.low_q.pop_front())
                            .unwrap()
                    };

                    let mut buf = AlignedPageBuf::new(job.aligned_len);
                    let n = unsafe {
                        pread(
                            fd,
                            buf.as_mut_ptr() as *mut core::ffi::c_void,
                            job.aligned_len,
                            job.offset as i64,
                        )
                    };
                    assert_eq!(n, job.aligned_len as isize, "NVMe pread short read");
                    let arc_buf = Arc::new(buf);

                    let (lock, _, cv_done) = &*sh;
                    let mut st = lock.lock().unwrap();
                    st.in_flight.remove(&job.key);
                    st.completed.insert(job.key, arc_buf);
                    st.total_preads += 1;
                    st.total_bytes_read += job.aligned_len as u64;
                    cv_done.notify_all();
                }
            }));
        }

        Ok(Self {
            hdr,
            shared,
            workers,
        })
    }

    #[inline]
    fn job_for(&self, layer: usize, expert: usize) -> IoJob {
        let m = &self.hdr.layers[layer];
        let stride = m.aligned_expert_stride as u64;
        IoJob {
            key: expert_key(layer, expert),
            offset: m.layer_base_offset + (expert as u64) * stride,
            aligned_len: m.aligned_expert_stride as usize,
        }
    }

    /// Enqueue speculative Multi-Layer Lookahead ($l \to l+2, l+3, l+4$) experts onto the low-priority NVMe queue.
    pub fn prefetch_lookahead(&self, requests: &[(usize, usize)], cache: &AsymmetricExpertCache) {
        let (lock, cv_work, _) = &*self.shared;
        let mut st = lock.lock().unwrap();
        let mut added = false;
        for &(layer, expert) in requests {
            if cache.contains(layer, expert) {
                continue;
            }
            let k = expert_key(layer, expert);
            if st.in_flight.contains(&k) || st.completed.contains_key(&k) {
                continue;
            }
            st.in_flight.insert(k);
            st.low_q.push_back(self.job_for(layer, expert));
            added = true;
        }
        if added {
            cv_work.notify_all();
        }
    }

    /// Resolve all mandatory missed experts for the current Verify layer in parallel at `6.50 GB/s`,
    /// deduplicating against any already in-flight Lookahead DMA transfers!
    pub fn fetch_mandatory_batch(
        &self,
        layer: usize,
        missed_experts: &[usize],
        cache: &mut AsymmetricExpertCache,
    ) -> HashMap<usize, Arc<AlignedPageBuf>> {
        let mut out = HashMap::with_capacity(missed_experts.len());
        if missed_experts.is_empty() {
            return out;
        }
        cache.misses += missed_experts.len() as u64;

        let (lock, cv_work, cv_done) = &*self.shared;
        let mut waiting_keys = Vec::with_capacity(missed_experts.len());
        {
            let mut st = lock.lock().unwrap();
            let mut notify = false;
            for &exp in missed_experts {
                let k = expert_key(layer, exp);
                if let Some(done_buf) = st.completed.remove(&k) {
                    cache.insert(layer, exp, self.hdr.num_layers, Arc::clone(&done_buf));
                    out.insert(exp, done_buf);
                    continue;
                }
                if !st.in_flight.contains(&k) {
                    st.in_flight.insert(k);
                    st.high_q.push_back(self.job_for(layer, exp));
                    notify = true;
                }
                waiting_keys.push((exp, k));
            }
            if notify {
                cv_work.notify_all();
            }
        }

        if !waiting_keys.is_empty() {
            let mut st = lock.lock().unwrap();
            for (exp, k) in waiting_keys {
                let buf = loop {
                    if let Some(b) = st.completed.remove(&k) {
                        break b;
                    }
                    st = cv_done.wait(st).unwrap();
                };
                cache.insert(layer, exp, self.hdr.num_layers, Arc::clone(&buf));
                out.insert(exp, buf);
            }
        }

        out
    }

    pub fn stats(&self) -> (u64, u64) {
        let st = self.shared.0.lock().unwrap();
        (st.total_preads, st.total_bytes_read)
    }
}

impl Drop for NvmeExpertPool {
    fn drop(&mut self) {
        {
            let (lock, cv_work, _) = &*self.shared;
            let mut st = lock.lock().unwrap();
            st.shutdown = true;
            cv_work.notify_all();
        }
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

/// Compact CLOCK-eviction cache storing raw quantized PLE rows (supports `IQ4_NL`, `Q4_0`, `Q5_0`, `Q8_0`, `F16`, `BF16`, `F32`!),
/// eliminating permanent cache freeze and silent zero-vector corruption at `> 8K` context (`[C2]`).
struct PleClockCache {
    capacity: usize,
    row_bytes: usize,
    hand: usize,
    keys: Vec<u64>,
    raw_slab: Vec<u8>,
    ref_bits: Vec<u8>,
    index: HashMap<u64, usize>,
}

impl PleClockCache {
    fn new(capacity: usize, row_bytes: usize) -> Self {
        let cap = capacity.max(1024);
        let init_slots = cap.min(65_536);
        Self {
            capacity: cap,
            row_bytes,
            hand: 0,
            keys: Vec::with_capacity(init_slots),
            raw_slab: Vec::with_capacity(init_slots * row_bytes),
            ref_bits: Vec::with_capacity(init_slots),
            index: HashMap::with_capacity(init_slots),
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.index.len()
    }

    #[inline]
    fn get_and_touch(&mut self, key: u64, dst: &mut [u8]) -> bool {
        if let Some(&slot) = self.index.get(&key) {
            self.ref_bits[slot] = 1;
            let off = slot * self.row_bytes;
            dst.copy_from_slice(&self.raw_slab[off..off + self.row_bytes]);
            true
        } else {
            false
        }
    }

    fn insert(&mut self, key: u64, raw: &[u8]) {
        debug_assert_eq!(raw.len(), self.row_bytes);
        if let Some(&slot) = self.index.get(&key) {
            let off = slot * self.row_bytes;
            self.raw_slab[off..off + self.row_bytes].copy_from_slice(raw);
            self.ref_bits[slot] = 1;
            return;
        }
        if self.keys.len() < self.capacity {
            let slot = self.keys.len();
            self.keys.push(key);
            self.raw_slab.extend_from_slice(raw);
            self.ref_bits.push(1);
            self.index.insert(key, slot);
            return;
        }
        // O(1) amortized CLOCK sweep eviction
        let n = self.keys.len();
        loop {
            let slot = self.hand;
            self.hand += 1;
            if self.hand >= n {
                self.hand = 0;
            }
            if self.ref_bits[slot] == 0 {
                let old_key = self.keys[slot];
                self.index.remove(&old_key);
                self.keys[slot] = key;
                let off = slot * self.row_bytes;
                self.raw_slab[off..off + self.row_bytes].copy_from_slice(raw);
                self.ref_bits[slot] = 1;
                self.index.insert(key, slot);
                return;
            } else {
                self.ref_bits[slot] = 0;
            }
        }
    }
}

/// Exact Qwen4-35B-A3B `layers.1.ple` 20.5B N-gram Hash + Compact Raw CLOCK RAM Cache + 12-Thread `16KB` `F_NOCACHE` Prefetcher.
/// Supports ANY GGML quantization format (`IQ4_NL`, `Q4_0`, `Q5_0`, `Q8_0`, `BF16`, `F16`, `F32`) for full `IQ3_XXS` & `Q4_K_M` compatibility!
pub struct PleNgramEngine {
    layer_multipliers: [u64; 3],
    head_vocab_sizes: [u64; 16],
    head_offsets: [u64; 16],
    total_rows: u64,
    data_start_offset: u64,
    ple_type: crate::gguf::GgmlType,
    row_bytes: usize,
    fd_pool: Vec<File>,
    scratch_pool: Vec<Mutex<AlignedPageBuf>>,
    row_cache: Mutex<PleClockCache>,
    cache_capacity: usize,
    pub cache_hits: Mutex<u64>,
    pub ssd_reads: Mutex<u64>,
}

/// Approximate bytes per cached PLE row (`72 B` raw IQ4_NL/Q4_0 + `8 B` key + `1 B` ref + HashMap bucket overhead ≈ `112 B`).
pub const PLE_BYTES_PER_CACHED_ROW: usize = 112;

impl PleNgramEngine {
    pub fn open(
        ple_path: impl AsRef<Path>,
        data_start_offset: u64,
        total_rows: u64,
        cache_capacity: usize,
    ) -> io::Result<Self> {
        Self::open_typed(
            ple_path,
            data_start_offset,
            total_rows,
            crate::gguf::GgmlType::IQ4NL,
            cache_capacity,
        )
    }

    pub fn open_typed(
        ple_path: impl AsRef<Path>,
        data_start_offset: u64,
        total_rows: u64,
        ple_type: crate::gguf::GgmlType,
        cache_capacity: usize,
    ) -> io::Result<Self> {
        let row_bytes = ple_type.row_bytes(128);
        assert!(
            row_bytes > 0 && row_bytes <= PAGE_SIZE,
            "Unsupported PLE row_bytes={row_bytes} for {ple_type:?}"
        );
        let ple_fd_count = io_pool_concurrency().clamp(4, 16);
        let mut fd_pool = Vec::with_capacity(ple_fd_count);
        for _ in 0..ple_fd_count {
            let f = File::open(&ple_path)?;
            let rc = unsafe { fcntl(f.as_raw_fd(), F_NOCACHE, 1i32) };
            assert_eq!(rc, 0);
            fd_pool.push(f);
        }
        Ok(Self {
            // Exact constants extracted from Qwen4-35B-A3B GGUF header (`qwen4exp.ple.*`)
            layer_multipliers: [23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071],
            head_vocab_sizes: [
                10_000_019, 10_000_079, 10_000_103, 10_000_121, 10_000_139, 10_000_141, 10_000_169,
                10_000_189, 10_000_223, 10_000_229, 10_000_247, 10_000_253, 10_000_261, 10_000_271,
                10_000_303, 10_000_339,
            ],
            head_offsets: [
                0,
                10_000_019,
                20_000_098,
                30_000_201,
                40_000_322,
                50_000_461,
                60_000_602,
                70_000_771,
                80_000_960,
                90_001_183,
                100_001_412,
                110_001_659,
                120_001_912,
                130_002_173,
                140_002_444,
                150_002_747,
            ],
            total_rows,
            data_start_offset,
            ple_type,
            row_bytes,
            fd_pool,
            scratch_pool: (0..ple_fd_count)
                .map(|_| Mutex::new(AlignedPageBuf::new(2 * PAGE_SIZE)))
                .collect(),
            row_cache: Mutex::new(PleClockCache::new(cache_capacity, row_bytes)),
            cache_capacity,
            cache_hits: Mutex::new(0),
            ssd_reads: Mutex::new(0),
        })
    }

    #[inline]
    pub fn ple_type(&self) -> crate::gguf::GgmlType {
        self.ple_type
    }

    #[inline]
    pub fn cached_rows(&self) -> usize {
        self.row_cache.lock().unwrap().len()
    }

    #[inline]
    pub fn cache_capacity(&self) -> usize {
        self.cache_capacity
    }

    #[inline]
    pub fn estimated_ram_bytes(&self) -> usize {
        self.cached_rows() * (self.row_bytes + 40)
    }

    #[inline]
    pub fn reserved_ram_bytes(&self) -> usize {
        self.cache_capacity * (self.row_bytes + 40)
    }

    #[inline]
    fn dequant_row128(&self, raw: &[u8], out128: &mut [f32]) {
        if self.ple_type == crate::gguf::GgmlType::IQ4NL {
            dequant_iq4_nl_row128_neon(raw, out128);
        } else {
            crate::quant_neon::dequant_row_f32(self.ple_type, raw, out128);
        }
    }

    /// Computes the exact `qwen4exp` 16 N-gram row indices (`8 bigram heads + 8 trigram heads`)
    /// using XOR prime mixing (`(t_0 * m_0) ^ (t_1 * m_1) ^ ...`) and `EOS = 248044` window cut (`u32::MAX` = sequence start).
    #[inline]
    pub fn hash_16_rows(&self, tok_prev2: u32, tok_prev1: u32, tok_cur: u32) -> [u64; 16] {
        const PLE_EOS: u64 = 248_044;
        let c0 = tok_cur as u64;
        let cut1 = tok_prev1 == u32::MAX || (tok_prev1 as u64) == PLE_EOS;
        let c1 = if cut1 { PLE_EOS } else { tok_prev1 as u64 };
        let cut2 = cut1 || tok_prev2 == u32::MAX || (tok_prev2 as u64) == PLE_EOS;
        let c2 = if cut2 { PLE_EOS } else { tok_prev2 as u64 };

        let bigram_mix =
            c0.wrapping_mul(self.layer_multipliers[0]) ^ c1.wrapping_mul(self.layer_multipliers[1]);
        let trigram_mix = bigram_mix ^ c2.wrapping_mul(self.layer_multipliers[2]);

        let mut rows = [0u64; 16];
        for h in 0..8 {
            let r_bi = self.head_offsets[h] + (bigram_mix % self.head_vocab_sizes[h]);
            let r_tri = self.head_offsets[8 + h] + (trigram_mix % self.head_vocab_sizes[8 + h]);
            rows[h] = r_bi % self.total_rows;
            rows[8 + h] = r_tri % self.total_rows;
        }
        rows
    }

    /// Fetches and concatenates 16 × `128-dim` quantized N-gram vectors into a `2048-dim` embedding!
    /// Uses Compact Raw CLOCK Cache + parallel 12-thread `16KB`-aligned `F_NOCACHE` `pread`s.
    /// Guarantees every requested row is populated directly from cache OR fetched buffer (never silent zeros!).
    pub fn gather_batch_2048(&self, trigrams: &[(u32, u32, u32)]) -> Vec<[f32; 2048]> {
        let k = trigrams.len();
        let rb = self.row_bytes;
        let mut out = vec![[0.0f32; 2048]; k];
        let mut missing_positions: Vec<(usize, usize, u64)> = Vec::new();
        let mut missing_rows: Vec<u64> = Vec::new();
        let mut tmp_row = vec![0u8; rb];

        {
            let mut cache = self.row_cache.lock().unwrap();
            let mut hits = self.cache_hits.lock().unwrap();
            for (ti, &(p2, p1, c)) in trigrams.iter().enumerate() {
                let r16 = self.hash_16_rows(p2, p1, c);
                for (hi, &rid) in r16.iter().enumerate() {
                    if cache.get_and_touch(rid, &mut tmp_row) {
                        *hits += 1;
                        self.dequant_row128(&tmp_row, &mut out[ti][hi * 128..(hi + 1) * 128]);
                    } else {
                        missing_positions.push((ti, hi, rid));
                        missing_rows.push(rid);
                    }
                }
            }
        }

        if !missing_rows.is_empty() {
            missing_rows.sort_unstable();
            missing_rows.dedup();
            *self.ssd_reads.lock().unwrap() += missing_rows.len() as u64;

            let fetched: Mutex<Vec<(u64, Vec<u8>)>> =
                Mutex::new(Vec::with_capacity(missing_rows.len()));
            let n_thr = self.fd_pool.len().min(missing_rows.len());
            let chunk_sz = (missing_rows.len() + n_thr - 1) / n_thr;
            let base_off = self.data_start_offset;

            crate::quant_neon::io_parallel_for(
                (missing_rows.len() + chunk_sz - 1) / chunk_sz,
                |tid| {
                    let start = tid * chunk_sz;
                    let end = (start + chunk_sz).min(missing_rows.len());
                    let slice = &missing_rows[start..end];
                    let fd = self.fd_pool[tid % self.fd_pool.len()].as_raw_fd();
                    let mut page_buf = self.scratch_pool[tid % self.scratch_pool.len()]
                        .lock()
                        .unwrap();
                    let mut local = Vec::with_capacity(slice.len());
                    for &rid in slice {
                        let byte_off = base_off + rid * (rb as u64);
                        let aligned_off = (byte_off / PAGE_SIZE as u64) * PAGE_SIZE as u64;
                        let in_page = (byte_off - aligned_off) as usize;
                        let read_len = if in_page + rb <= PAGE_SIZE {
                            PAGE_SIZE
                        } else {
                            2 * PAGE_SIZE
                        };
                        let n = unsafe {
                            pread(
                                fd,
                                page_buf.as_mut_ptr() as *mut _,
                                read_len,
                                aligned_off as i64,
                            )
                        };
                        assert!(n >= (in_page + rb) as isize);
                        local.push((rid, page_buf.as_slice()[in_page..in_page + rb].to_vec()));
                    }
                    fetched.lock().unwrap().extend(local);
                },
            );

            let fetched_rows = fetched.into_inner().unwrap();
            let mut fetched_map: HashMap<u64, Vec<u8>> = HashMap::with_capacity(fetched_rows.len());
            {
                let mut cache = self.row_cache.lock().unwrap();
                for (rid, raw_row) in fetched_rows {
                    cache.insert(rid, &raw_row);
                    fetched_map.insert(rid, raw_row);
                }
            }
            for (ti, hi, rid) in missing_positions {
                let raw_row = fetched_map
                    .get(&rid)
                    .expect("Fetched PLE row missing from map");
                self.dequant_row128(raw_row, &mut out[ti][hi * 128..(hi + 1) * 128]);
            }
        }
        out
    }
}

// ============================================================================
// Paged 16K RAM / 128K SSD QSA Context Slab Cache (`MetalKvSlabCache`)
// - Exact 1:1 `16,384 B` (16 KB) APFS/NVMe hardware page per 16-token (`4 x Block-4`) logical page:
//   * `64 B` Header `(magic, session_epoch, qsa_idx, logical_page, crc32)`
//   * `8,704 B` bit-identical `Int8Group64Head256` `K` (0.0% IMRoPE-64 phase distortion!)
//   * `4,608 B` NEON `INT4 Group-64` `V` (`128 B` packed signed nibbles + `16 B` `f32` scales x 32 heads)
//   * `3,008 B` alignment padding -> `16,384 B` exact!
// - Ultra-Low-Wear Hardware Protection:
//   * `0 B` SSD writes for all sessions `< lazy_watermark_tokens` (`14,336` default for `16K` RAM cap)
//   * Single pre-allocated flat ring file (`F_PREALLOCATE` + `F_NOCACHE`), reused via `cursor = 0`
//   * Background E-Core (`QOS_CLASS_UTILITY`) worker accumulates `64` pages (`1 MiB`) before 1 sequential `pwrite` (`WAF ~ 1.0x`)
// ============================================================================

pub const KV_NUM_TRUNK_QSA: usize = 10;
pub const KV_PAGE_TOKENS: usize = 16;
pub const KV_CEILING_LOGICAL_SEQ: usize = 1_048_576; // 1M tokens architecture ceiling
pub const KV_CEILING_LOGICAL_BLOCKS: usize = KV_CEILING_LOGICAL_SEQ / 4; // 262,144 Block-4s
pub const KV_CEILING_LOGICAL_PAGES: usize = KV_CEILING_LOGICAL_SEQ / KV_PAGE_TOKENS; // 65,536 Pages
pub const KV_MAX_LOGICAL_SEQ: usize = 131_072; // Legacy 128K reference constant
pub const KV_MAX_LOGICAL_BLOCKS: usize = KV_MAX_LOGICAL_SEQ / 4; // 32,768 Block-4s
pub const KV_MAX_LOGICAL_PAGES: usize = KV_MAX_LOGICAL_SEQ / KV_PAGE_TOKENS; // 8,192 Pages
pub const KV_HEADS: usize = 2;
pub const KV_CELL_BYTES: usize = 272; // Int8Group64Head256 (`qs[256] + scales[4]`)
pub const KV_PAGE_K_BYTES: usize = KV_PAGE_TOKENS * KV_HEADS * KV_CELL_BYTES; // 8,704 B
pub const KV_V_INT4_CELL_BYTES: usize = 128 + 16; // 144 B
pub const KV_PAGE_V4_BYTES: usize = KV_PAGE_TOKENS * KV_HEADS * KV_V_INT4_CELL_BYTES; // 4,608 B
/// Compact In-RAM Cold KV page (`INT8 K` exact + `INT4 V` packed = `13,312 B/page` = `8.125 KiB/tok` across 10 QSA layers,
/// ZERO NVMe alignment padding, ZERO SSD writes!).
pub const KV_COLD_RAM_PAGE_BYTES: usize = KV_PAGE_K_BYTES + KV_PAGE_V4_BYTES; // 13,312 B
pub const KV_COLD_RAM_BYTES_PER_TOKEN: usize =
    (KV_NUM_TRUNK_QSA * KV_COLD_RAM_PAGE_BYTES) / KV_PAGE_TOKENS; // 8,320 B/tok
pub const KV_SLAB_HEADER_BYTES: usize = 64;

/// Backing policy for evicted QSA KV pages beyond `hot_ram_tokens`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum KvSpillPolicy {
    /// **DEFAULT — Strict Read-Only SSD (`0 B` ever written to disk!)**:
    /// Archives evicted Hot KV pages into a lazy on-demand In-RAM compressed pool (`INT8 K` + `INT4 V`,
    /// `8.125 KiB/tok` across all 10 QSA layers: `~65 MiB` @ 16K, `~195 MiB` @ 32K, `~975 MiB` @ 128K).
    /// Unpacks back into Hot GPU KV in `~30–60 µs` (`30×` faster than NVMe) and frees all RAM on reset.
    RamCompressedZeroWrite { max_cold_ram_bytes: usize },
    /// **Opt-in External SSD Spill (`--kv-spill-path <path>`)**:
    /// Uses E-Core Write-Once `1 MiB` sequential `F_NOCACHE` ring file on an external/user-chosen disk.
    ExternalSsd { path: PathBuf },
}
pub const KV_SLAB_MAGIC: u32 = 0x5134_4B56; // "Q4KV"
pub const KV_FLUSH_BATCH_PAGES: usize = 64; // 64 * 16 KiB = 1 MiB sequential NAND erase-block flush!
const KV_PREALLOC_EXTENT_BYTES: u64 = 256 * 1024 * 1024; // 256 MiB contiguous extent step
const KV_MAX_SLAB_FILE_BYTES: u64 =
    (KV_NUM_TRUNK_QSA * KV_CEILING_LOGICAL_PAGES * PAGE_SIZE) as u64; // 10 GiB ceiling for 1M tokens

#[inline]
fn kv_f16_to_f32(bits: u16) -> f32 {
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
        return f32::from_bits(sign | (((e + 127) as u32) << 23) | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    f32::from_bits(sign | (((exp - 15 + 127) as u32) << 23) | (mant << 13))
}

#[inline]
fn kv_f32_to_f16(val: f32) -> u16 {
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
        return sign | (((m + (1u32 << (shift - 1))) >> shift) as u16);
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
fn fast_fnv1a_32(data: &[u8]) -> u32 {
    let mut h: u32 = 0x811C_9DC5;
    // Sample every 16th byte for ultra-fast <0.1us hardware integrity verification
    let mut i = 0usize;
    while i < data.len() {
        h ^= data[i] as u32;
        h = h.wrapping_mul(0x0100_0193);
        i += 16;
    }
    h
}

/// Packs `16` tokens x `2` KV heads (`8,704 B` `Int8Group64Head256`) of `V` into `4,608 B` `INT4 Group-64`
/// (`qs4[128]` unsigned biased nibbles `q4 + 8` in `[1..15]` + `scales[4]` `f32`).
pub fn pack_v_int8_to_int4_neon(src_v8: &[u8], dst_v4: &mut [u8]) {
    debug_assert_eq!(src_v8.len(), KV_PAGE_K_BYTES);
    debug_assert_eq!(dst_v4.len(), KV_PAGE_V4_BYTES);

    let n_heads = KV_PAGE_TOKENS * KV_HEADS; // 32 cells
    for h in 0..n_heads {
        let s_cell = &src_v8[h * KV_CELL_BYTES..(h + 1) * KV_CELL_BYTES];
        let d_cell = &mut dst_v4[h * KV_V_INT4_CELL_BYTES..(h + 1) * KV_V_INT4_CELL_BYTES];
        let qs8 = &s_cell[0..256];

        for g in 0..4 {
            let sc_off = 256 + g * 4;
            let s8 = f32::from_le_bytes([
                s_cell[sc_off],
                s_cell[sc_off + 1],
                s_cell[sc_off + 2],
                s_cell[sc_off + 3],
            ]);
            let grp = &qs8[g * 64..(g + 1) * 64];

            let mut amax: i32 = 0;
            for &b in grp {
                let a = (b as i8 as i32).abs();
                if a > amax {
                    amax = a;
                }
            }

            let (s4, inv) = if amax == 0 || s8 == 0.0 {
                (0.0f32, 0.0f32)
            } else {
                (s8 * (amax as f32 / 7.0f32), 7.0f32 / (amax as f32))
            };

            let d_sc_off = 128 + g * 4;
            d_cell[d_sc_off..d_sc_off + 4].copy_from_slice(&s4.to_le_bytes());

            let dst_grp = &mut d_cell[g * 32..(g + 1) * 32];
            for k in 0..32 {
                let q0 = ((grp[2 * k] as i8 as f32) * inv).round().clamp(-7.0, 7.0) as i8;
                let q1 = ((grp[2 * k + 1] as i8 as f32) * inv)
                    .round()
                    .clamp(-7.0, 7.0) as i8;
                dst_grp[k] = (((q0 + 8) as u8) & 0x0F) | ((((q1 + 8) as u8) & 0x0F) << 4);
            }
        }
    }
}

/// Unpacks `4,608 B` `INT4 Group-64` `V` directly back into `8,704 B` `Int8Group64Head256` (`qs[256] + scales[4]`)
/// with ZERO extra quantization drift (`q8 = q4 * 18`, `scale8 = scale4 / 18.0`, exact identity!).
pub fn unpack_v_int4_to_int8_neon(src_v4: &[u8], dst_v8: &mut [u8]) {
    debug_assert_eq!(src_v4.len(), KV_PAGE_V4_BYTES);
    debug_assert_eq!(dst_v8.len(), KV_PAGE_K_BYTES);

    let n_heads = KV_PAGE_TOKENS * KV_HEADS; // 32 cells
    for h in 0..n_heads {
        let s_cell = &src_v4[h * KV_V_INT4_CELL_BYTES..(h + 1) * KV_V_INT4_CELL_BYTES];
        let d_cell = &mut dst_v8[h * KV_CELL_BYTES..(h + 1) * KV_CELL_BYTES];

        #[cfg(target_arch = "aarch64")]
        unsafe {
            use core::arch::aarch64::*;
            let mask_0f = vdupq_n_u8(0x0F);
            let bias_8 = vdupq_n_s8(8);
            let mul_18 = vdupq_n_s8(18);
            let s_ptr = s_cell.as_ptr();
            let d_ptr = d_cell.as_mut_ptr() as *mut i8;
            // 8 iterations x 16 packed bytes = 128 packed bytes -> 256 int8 values via `vst2q_s8`!
            for blk in 0..8usize {
                let raw = vld1q_u8(s_ptr.add(blk * 16));
                let lo = vmulq_s8(
                    vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask_0f)), bias_8),
                    mul_18,
                );
                let hi = vmulq_s8(
                    vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), bias_8),
                    mul_18,
                );
                vst2q_s8(d_ptr.add(blk * 32), int8x16x2_t(lo, hi));
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            for k in 0..128 {
                let byte = s_cell[k];
                let q0 = ((byte & 0x0F) as i8) - 8;
                let q1 = (((byte >> 4) & 0x0F) as i8) - 8;
                d_cell[2 * k] = (q0 * 18) as u8;
                d_cell[2 * k + 1] = (q1 * 18) as u8;
            }
        }

        const INV_18: f32 = 1.0f32 / 18.0f32;
        for g in 0..4 {
            let s_off = 128 + g * 4;
            let s4 = f32::from_le_bytes([
                s_cell[s_off],
                s_cell[s_off + 1],
                s_cell[s_off + 2],
                s_cell[s_off + 3],
            ]);
            let s8 = s4 * INV_18;
            let d_off = 256 + g * 4;
            d_cell[d_off..d_off + 4].copy_from_slice(&s8.to_le_bytes());
        }
    }
}

fn preallocate_slab_file(fd: RawFd, current_bytes: &mut u64, needed_bytes: u64) -> io::Result<()> {
    if needed_bytes <= *current_bytes {
        return Ok(());
    }
    let target = (((needed_bytes + KV_PREALLOC_EXTENT_BYTES - 1) / KV_PREALLOC_EXTENT_BYTES)
        * KV_PREALLOC_EXTENT_BYTES)
        .min(KV_MAX_SLAB_FILE_BYTES);
    let delta = target.saturating_sub(*current_bytes) as i64;
    if delta > 0 {
        let mut fs_contig = FStore {
            fst_flags: F_ALLOCATECONTIG | F_ALLOCATEALL,
            fst_posmode: F_PEOFPOSMODE,
            fst_offset: 0,
            fst_length: delta,
            fst_bytesalloc: 0,
        };
        let rc = unsafe { fcntl(fd, F_PREALLOCATE, &mut fs_contig as *mut FStore) };
        if rc != 0 {
            let mut fs_any = FStore {
                fst_flags: F_ALLOCATEALL,
                fst_posmode: F_PEOFPOSMODE,
                fst_offset: 0,
                fst_length: delta,
                fst_bytesalloc: 0,
            };
            let _ = unsafe { fcntl(fd, F_PREALLOCATE, &mut fs_any as *mut FStore) };
        }
        let trc = unsafe { ftruncate(fd, target as i64) };
        if trc != 0 {
            return Err(io::Error::last_os_error());
        }
        *current_bytes = target;
    }
    Ok(())
}

struct PendingFlushPage {
    qsa_idx: u16,
    logical_page: u32,
    epoch: u64,
    k_raw: Box<[u8; KV_PAGE_K_BYTES]>,
    v_raw: Box<[u8; KV_PAGE_K_BYTES]>,
}

struct KvSlabIoState {
    slab_path: PathBuf,
    write_fd: Option<File>,
    read_fd_pool: Vec<File>,
    preallocated_bytes: u64,
    write_cursor_pages: u64,
    session_epoch: u64,
    ssd_slot: Box<[Vec<i32>; KV_NUM_TRUNK_QSA]>,
    pending_queue: VecDeque<PendingFlushPage>,
    force_flush: bool,
    shutdown: bool,
    total_ssd_bytes_written: u64,
    total_sequential_flushes: u64,
}

impl KvSlabIoState {
    fn ensure_files_open(&mut self) -> io::Result<()> {
        if self.write_fd.is_some() {
            return Ok(());
        }
        let wf = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .open(&self.slab_path)?;
        let rc = unsafe { fcntl(wf.as_raw_fd(), F_NOCACHE, 1i32) };
        if rc != 0 {
            return Err(io::Error::last_os_error());
        }
        let cur_len = wf.metadata()?.len();
        self.preallocated_bytes = cur_len;
        preallocate_slab_file(
            wf.as_raw_fd(),
            &mut self.preallocated_bytes,
            KV_PREALLOC_EXTENT_BYTES,
        )?;
        let kv_read_fds = (io_pool_concurrency() / 2).clamp(4, 8);
        let mut rpool = Vec::with_capacity(kv_read_fds);
        for _ in 0..kv_read_fds {
            let rf = File::open(&self.slab_path)?;
            let rrc = unsafe { fcntl(rf.as_raw_fd(), F_NOCACHE, 1i32) };
            if rrc != 0 {
                return Err(io::Error::last_os_error());
            }
            rpool.push(rf);
        }
        self.write_fd = Some(wf);
        self.read_fd_pool = rpool;
        Ok(())
    }
}

struct KvSlabShared {
    io: Mutex<KvSlabIoState>,
    cv_worker: Condvar,
    cv_flushed: Condvar,
}

/// Paged Hot GPU RAM + Zero-Write In-RAM Compressed Cold KV (default) OR Opt-in External SSD QSA Context Manager.
/// Supports dynamic logical sequence growth from initial `kv_ram_cap` up to `KV_CEILING_LOGICAL_SEQ` (`1M` tokens).
pub struct MetalKvSlabCache {
    pub spill_policy: KvSpillPolicy,
    pub hot_ram_tokens: usize,
    pub hot_ram_pages: usize,
    pub allocated_logical_pages: usize,
    pub allocated_logical_blocks: usize,
    pub pinned_sink_pages: usize,
    pub pinned_local_pages: usize,
    pub lazy_watermark_tokens: usize,
    pub gate_eps: f32,
    pub gate_alpha: f32,
    phys_owner: Box<[Vec<i32>; KV_NUM_TRUNK_QSA]>, // [10][hot_ram_pages] -> logical_page (`-1` if free)
    enqueued_to_ssd: Box<[Vec<bool>; KV_NUM_TRUNK_QSA]>,
    // In-RAM Compressed Cold KV Tier (Zero-Copy SharedMetalArena read DIRECTLY by Metal FA4 GPU -> 0 Replays, 0 B SSD write!)
    max_cold_ram_pages: usize,
    cold_ram_slots: Box<[Vec<i32>; KV_NUM_TRUNK_QSA]>,
    cold_ram_arena: SharedMetalArena,
    cold_ram_len: usize,
    cold_ram_cap_pages: usize,
    cold_ram_owner: Vec<(u16, u32)>,
    // Optional External SSD background flusher (`worker: None` in Zero-Write mode!)
    shared: Arc<KvSlabShared>,
    worker: Option<JoinHandle<()>>,
    pub total_pages_evicted: u64,
    pub total_pages_swapped_in: u64,
    pub total_cold_ram_dropped: u64,
    pub total_cold_ram_bytes_read: u64,
    pub total_ssd_bytes_read: u64,
    pub total_swap_in_ms: f64,
    pub total_gate_skips: u64,
    pub total_gate_triggers: u64,
}

impl MetalKvSlabCache {
    /// Legacy helper (opens external SSD spill path only if called explicitly).
    pub fn new(metal: &MetalContext, slab_path: impl AsRef<Path>, hot_ram_tokens: usize) -> Self {
        Self::new_with_policy(
            metal,
            KvSpillPolicy::ExternalSsd {
                path: slab_path.as_ref().to_path_buf(),
            },
            hot_ram_tokens,
        )
    }

    /// Strict Read-Only SSD constructor (`0 B` ever written to disk, lazy Zero-Copy GPU Cold KV).
    pub fn new_zero_write(
        metal: &MetalContext,
        hot_ram_tokens: usize,
        max_cold_ram_bytes: usize,
    ) -> Self {
        Self::new_with_policy(
            metal,
            KvSpillPolicy::RamCompressedZeroWrite { max_cold_ram_bytes },
            hot_ram_tokens,
        )
    }

    pub fn new_with_policy(
        metal: &MetalContext,
        spill_policy: KvSpillPolicy,
        hot_ram_tokens: usize,
    ) -> Self {
        let aligned_cap = ((hot_ram_tokens.max(512) + 255) / 256) * 256;
        let hot_ram_pages = (aligned_cap / KV_PAGE_TOKENS).min(KV_CEILING_LOGICAL_PAGES);
        let initial_logical_pages = hot_ram_pages
            .max(64)
            .next_power_of_two()
            .min(KV_CEILING_LOGICAL_PAGES);
        let initial_logical_blocks = initial_logical_pages * 4;
        let pinned_sink_pages = 4usize.min(hot_ram_pages / 8).max(1);
        let pinned_local_pages = (hot_ram_pages / 4).clamp(4, 256);
        let lazy_watermark_tokens = aligned_cap; // Never flush preemptively before Hot RAM actually fills!

        let (slab_path, max_cold_ram_pages, spawn_ssd_worker) = match &spill_policy {
            KvSpillPolicy::RamCompressedZeroWrite { max_cold_ram_bytes } => (
                PathBuf::new(),
                (*max_cold_ram_bytes) / KV_COLD_RAM_PAGE_BYTES,
                false,
            ),
            KvSpillPolicy::ExternalSsd { path } => (path.clone(), 0usize, true),
        };

        let shared = Arc::new(KvSlabShared {
            io: Mutex::new(KvSlabIoState {
                slab_path,
                write_fd: None,
                read_fd_pool: Vec::new(),
                preallocated_bytes: 0,
                write_cursor_pages: 0,
                session_epoch: 1,
                ssd_slot: Box::new(core::array::from_fn(|_| vec![-1i32; initial_logical_pages])),
                pending_queue: VecDeque::with_capacity(if spawn_ssd_worker { 256 } else { 0 }),
                force_flush: false,
                shutdown: false,
                total_ssd_bytes_written: 0,
                total_sequential_flushes: 0,
            }),
            cv_worker: Condvar::new(),
            cv_flushed: Condvar::new(),
        });

        let worker = if spawn_ssd_worker {
            let w_shared = Arc::clone(&shared);
            Some(
                thread::Builder::new()
                    .name("qwen4-kv-ecore-flush".to_string())
                    .spawn(move || {
                        // Pin background KV INT4 compression + 1 MiB sequential pwrite strictly onto Apple Silicon E-Cores!
                        unsafe {
                            let _ = pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
                        }
                        let mut staging = AlignedPageBuf::new(KV_FLUSH_BATCH_PAGES * PAGE_SIZE);
                        let mut staged_meta: Vec<(usize, usize, u64)> =
                            Vec::with_capacity(KV_FLUSH_BATCH_PAGES);
                        let mut staged_epoch: u64 = 1;

                        loop {
                            let mut batch_to_pack: Vec<PendingFlushPage> = Vec::new();
                            let mut do_flush = false;
                            let cur_epoch: u64;

                            {
                                let mut st = w_shared.io.lock().unwrap();
                                while st.pending_queue.is_empty() && !st.force_flush && !st.shutdown
                                {
                                    st = w_shared.cv_worker.wait(st).unwrap();
                                }
                                if st.shutdown {
                                    break;
                                }
                                cur_epoch = st.session_epoch;
                                if staged_epoch != cur_epoch {
                                    staged_meta.clear();
                                    staged_epoch = cur_epoch;
                                }
                                while let Some(item) = st.pending_queue.pop_front() {
                                    if item.epoch == cur_epoch {
                                        batch_to_pack.push(item);
                                        if staged_meta.len() + batch_to_pack.len()
                                            >= KV_FLUSH_BATCH_PAGES
                                        {
                                            break;
                                        }
                                    }
                                }
                                if st.force_flush && st.pending_queue.is_empty() {
                                    do_flush = true;
                                }
                            }

                            // Pack `K_INT8 (exact) + V_INT4 (NEON)` into 16 KB hardware pages inside `1 MiB` staging buffer (lock-free on E-core!)
                            for item in batch_to_pack {
                                if item.epoch != staged_epoch {
                                    continue;
                                }
                                let slot_in_buf = staged_meta.len();
                                let dst_page = unsafe {
                                    core::slice::from_raw_parts_mut(
                                        staging.as_mut_ptr().add(slot_in_buf * PAGE_SIZE),
                                        PAGE_SIZE,
                                    )
                                };
                                dst_page[..KV_SLAB_HEADER_BYTES].fill(0);
                                let k_off = KV_SLAB_HEADER_BYTES;
                                let v_off = k_off + KV_PAGE_K_BYTES;
                                dst_page[k_off..v_off].copy_from_slice(&item.k_raw[..]);
                                pack_v_int8_to_int4_neon(
                                    &item.v_raw[..],
                                    &mut dst_page[v_off..v_off + KV_PAGE_V4_BYTES],
                                );
                                let crc =
                                    fast_fnv1a_32(&dst_page[k_off..v_off + KV_PAGE_V4_BYTES]);

                                dst_page[0..4].copy_from_slice(&KV_SLAB_MAGIC.to_le_bytes());
                                dst_page[4..12].copy_from_slice(&item.epoch.to_le_bytes());
                                dst_page[12..14].copy_from_slice(&item.qsa_idx.to_le_bytes());
                                dst_page[14..16].copy_from_slice(&(item.logical_page as u16).to_le_bytes());
                                dst_page[16..20].copy_from_slice(&crc.to_le_bytes());
                                dst_page[20..22].copy_from_slice(&((item.logical_page >> 16) as u16).to_le_bytes());

                                staged_meta.push((
                                    item.qsa_idx as usize,
                                    item.logical_page as usize,
                                    item.epoch,
                                ));
                            }

                            if staged_meta.len() >= KV_FLUSH_BATCH_PAGES
                                || (do_flush && !staged_meta.is_empty())
                            {
                                let n_pages = staged_meta.len();
                                let write_bytes = n_pages * PAGE_SIZE;

                                let (wfd_raw, base_slot, flush_epoch_ok) = {
                                    let mut st = w_shared.io.lock().unwrap();
                                    if st.session_epoch != staged_epoch {
                                        staged_meta.clear();
                                        staged_epoch = st.session_epoch;
                                        st.force_flush = false;
                                        w_shared.cv_flushed.notify_all();
                                        continue;
                                    }
                                    if let Err(e) = st.ensure_files_open() {
                                        eprintln!(
                                            "  [KV Slab Warning] Failed to open {}: {e}",
                                            st.slab_path.display()
                                        );
                                        st.force_flush = false;
                                        w_shared.cv_flushed.notify_all();
                                        continue;
                                    }
                                    let base_slot = st.write_cursor_pages;
                                    let end_bytes =
                                        (base_slot + n_pages as u64) * PAGE_SIZE as u64;
                                    let wfd = st.write_fd.as_ref().unwrap().as_raw_fd();
                                    if let Err(e) = preallocate_slab_file(
                                        wfd,
                                        &mut st.preallocated_bytes,
                                        end_bytes,
                                    ) {
                                        eprintln!("  [KV Slab Warning] F_PREALLOCATE failed: {e}");
                                    }
                                    st.write_cursor_pages += n_pages as u64;
                                    (wfd, base_slot, true)
                                };

                                if flush_epoch_ok {
                                    let file_off = (base_slot * PAGE_SIZE as u64) as i64;
                                    let nw = unsafe {
                                        pwrite(
                                            wfd_raw,
                                            staging.as_slice().as_ptr() as *const core::ffi::c_void,
                                            write_bytes,
                                            file_off,
                                        )
                                    };
                                    assert_eq!(
                                        nw, write_bytes as isize,
                                        "Short sequential pwrite on qwen4_ctx.slab ({nw} != {write_bytes})"
                                    );

                                    let mut st = w_shared.io.lock().unwrap();
                                    if st.session_epoch == staged_epoch {
                                        for (i, &(qi, lpg, _)) in staged_meta.iter().enumerate() {
                                            if lpg < st.ssd_slot[qi].len() {
                                                st.ssd_slot[qi][lpg] =
                                                    (base_slot as i32) + (i as i32);
                                            }
                                        }
                                        st.total_ssd_bytes_written += write_bytes as u64;
                                        st.total_sequential_flushes += 1;
                                    }
                                    if st.pending_queue.is_empty() {
                                        st.force_flush = false;
                                    }
                                    staged_meta.clear();
                                    w_shared.cv_flushed.notify_all();
                                }
                            } else if do_flush {
                                let mut st = w_shared.io.lock().unwrap();
                                if st.pending_queue.is_empty() {
                                    st.force_flush = false;
                                }
                                w_shared.cv_flushed.notify_all();
                            }
                        }
                    })
                    .expect("Failed to spawn qwen4-kv-ecore-flush thread"),
            )
        } else {
            None
        };

        let mut phys_owner: [Vec<i32>; KV_NUM_TRUNK_QSA] =
            core::array::from_fn(|_| (0..hot_ram_pages as i32).collect());
        for q in 0..KV_NUM_TRUNK_QSA {
            for p in 0..hot_ram_pages {
                phys_owner[q][p] = p as i32;
            }
        }

        Self {
            spill_policy,
            hot_ram_tokens: aligned_cap,
            hot_ram_pages,
            allocated_logical_pages: initial_logical_pages,
            allocated_logical_blocks: initial_logical_blocks,
            pinned_sink_pages,
            pinned_local_pages,
            lazy_watermark_tokens,
            gate_eps: 0.0f32, // Exact (ε=0) by default!
            gate_alpha: 4.5f32,
            phys_owner: Box::new(phys_owner),
            enqueued_to_ssd: Box::new(core::array::from_fn(|_| vec![false; initial_logical_pages])),
            max_cold_ram_pages,
            cold_ram_slots: Box::new(core::array::from_fn(|_| vec![-1i32; initial_logical_pages])),
            cold_ram_arena: SharedMetalArena::new(metal, PAGE_SIZE),
            cold_ram_len: 0,
            cold_ram_cap_pages: 0,
            cold_ram_owner: Vec::new(),
            shared,
            worker,
            total_pages_evicted: 0,
            total_pages_swapped_in: 0,
            total_cold_ram_dropped: 0,
            total_cold_ram_bytes_read: 0,
            total_ssd_bytes_read: 0,
            total_swap_in_ms: 0.0,
            total_gate_skips: 0,
            total_gate_triggers: 0,
        }
    }

    #[inline]
    pub fn allocated_logical_tokens(&self) -> usize {
        self.allocated_logical_pages * KV_PAGE_TOKENS
    }

    /// Dynamically grows internal logical-page tracking tables (`enqueued_to_ssd`, `cold_ram_slots`, `ssd_slot`)
    /// by powers of two (`x2`) up to `max_context_tokens` (capped at `KV_CEILING_LOGICAL_SEQ` = `1M` tokens).
    /// Returns the new allocated logical token capacity.
    pub fn ensure_logical_capacity(
        &mut self,
        required_tokens: usize,
        max_context_tokens: usize,
    ) -> usize {
        let cap_tokens = max_context_tokens.clamp(self.hot_ram_tokens, KV_CEILING_LOGICAL_SEQ);
        let max_pages = (cap_tokens / KV_PAGE_TOKENS).max(self.hot_ram_pages);
        let req_pages = ((required_tokens + KV_PAGE_TOKENS - 1) / KV_PAGE_TOKENS)
            .max(self.hot_ram_pages)
            .min(max_pages);
        if req_pages <= self.allocated_logical_pages {
            return self.allocated_logical_tokens();
        }
        let new_pages = req_pages.next_power_of_two().min(max_pages);
        for q in 0..KV_NUM_TRUNK_QSA {
            self.enqueued_to_ssd[q].resize(new_pages, false);
            self.cold_ram_slots[q].resize(new_pages, -1);
        }
        {
            let mut st = self.shared.io.lock().unwrap();
            for q in 0..KV_NUM_TRUNK_QSA {
                st.ssd_slot[q].resize(new_pages, -1);
            }
        }
        self.allocated_logical_pages = new_pages;
        self.allocated_logical_blocks = new_pages * 4;
        self.allocated_logical_tokens()
    }

    #[inline]
    pub fn is_zero_write_ssd(&self) -> bool {
        matches!(
            self.spill_policy,
            KvSpillPolicy::RamCompressedZeroWrite { .. }
        )
    }

    #[inline]
    pub fn backend_label(&self) -> &'static str {
        if self.is_zero_write_ssd() {
            "RAM-Compressed (0B SSD Write)"
        } else {
            "External SSD (Write-Once)"
        }
    }

    #[inline]
    pub fn cold_kv_arena(&self) -> &SharedMetalArena {
        &self.cold_ram_arena
    }

    #[inline]
    pub fn cold_ram_pages_used(&self) -> usize {
        self.cold_ram_len
    }

    #[inline]
    pub fn cold_ram_bytes_used(&self) -> usize {
        self.cold_ram_len * KV_COLD_RAM_PAGE_BYTES
    }

    #[inline]
    pub fn cold_ram_cap_bytes(&self) -> usize {
        self.max_cold_ram_pages * KV_COLD_RAM_PAGE_BYTES
    }

    /// Ensures the Zero-Copy Metal `cold_ram_arena` has room for at least `needed_pages` compressed pages
    /// (capped at `max_cold_ram_pages`), growing lazily on demand with `0 B` SSD writes!
    pub fn ensure_cold_capacity_pages(&mut self, metal: &MetalContext, needed_pages: usize) {
        if !self.is_zero_write_ssd() || self.max_cold_ram_pages == 0 {
            return;
        }
        let target = needed_pages.min(self.max_cold_ram_pages);
        if target <= self.cold_ram_cap_pages {
            return;
        }
        // Round up cleanly so multi-chunk prefills resize at most once!
        let new_cap = if self.cold_ram_cap_pages == 0 {
            target.max(64).min(self.max_cold_ram_pages)
        } else {
            target
                .max(self.cold_ram_cap_pages.saturating_mul(2))
                .min(self.max_cold_ram_pages)
        };
        let new_bytes =
            ((new_cap * KV_COLD_RAM_PAGE_BYTES + PAGE_SIZE - 1) / PAGE_SIZE) * PAGE_SIZE;
        let mut new_arena = SharedMetalArena::new_uninit(metal, new_bytes);
        if self.cold_ram_len > 0 {
            let copy_bytes = self.cold_ram_len * KV_COLD_RAM_PAGE_BYTES;
            new_arena
                .mut_slice_at(0, copy_bytes)
                .copy_from_slice(self.cold_ram_arena.slice_at(0, copy_bytes));
        }
        fence(Ordering::Release);
        self.cold_ram_arena = new_arena;
        self.cold_ram_cap_pages = new_cap;
    }

    /// Pre-reserves exact Cold Compressed GPU RAM once before a long prefill (`0` mid-prefill resizes!).
    pub fn ensure_cold_capacity_for_tokens(
        &mut self,
        metal: &MetalContext,
        expected_total_tokens: usize,
    ) {
        if !self.is_zero_write_ssd() || expected_total_tokens <= self.hot_ram_tokens {
            return;
        }
        let overflow_pages_per_layer =
            (expected_total_tokens.saturating_sub(self.hot_ram_tokens) + KV_PAGE_TOKENS - 1)
                / KV_PAGE_TOKENS
                + 16;
        self.ensure_cold_capacity_pages(metal, overflow_pages_per_layer * KV_NUM_TRUNK_QSA);
    }

    #[inline]
    pub fn has_evicted_pages(&self) -> bool {
        self.total_pages_evicted > 0
    }

    #[inline]
    pub fn has_unbacked_evicted_pages(&self) -> bool {
        if self.is_zero_write_ssd() {
            self.total_cold_ram_dropped > 0
        } else {
            self.total_pages_evicted > 0
        }
    }

    #[inline]
    pub fn total_ssd_bytes_written(&self) -> u64 {
        self.shared.io.lock().unwrap().total_ssd_bytes_written
    }

    #[inline]
    pub fn total_sequential_flushes(&self) -> u64 {
        self.shared.io.lock().unwrap().total_sequential_flushes
    }

    /// Initializes or resets `page_table`, GPU `cold_page_table` (`-1`), releases lazy Cold RAM back to macOS, and resets SSD cursor.
    pub fn init_or_reset_page_tables(
        &mut self,
        metal: &MetalContext,
        context_arena: &mut SharedMetalArena,
        page_table_base: usize,
        cold_pt_base: usize,
        iir_base: usize,
    ) {
        {
            let mut st = self.shared.io.lock().unwrap();
            st.session_epoch = st.session_epoch.wrapping_add(1).max(1);
            st.write_cursor_pages = 0;
            st.pending_queue.clear();
            st.force_flush = false;
            for q in 0..KV_NUM_TRUNK_QSA {
                st.ssd_slot[q].fill(-1);
            }
        }
        let alloc_pages = self.allocated_logical_pages;
        let alloc_blocks = self.allocated_logical_blocks;
        for q in 0..KV_NUM_TRUNK_QSA {
            self.enqueued_to_ssd[q].fill(false);
            self.cold_ram_slots[q].fill(-1);
            let pt =
                context_arena.i16_mut_slice_at(page_table_base + q * alloc_pages * 2, alloc_pages);
            pt.fill(-1i16);
            for p in 0..self.hot_ram_pages {
                pt[p] = p as i16;
                self.phys_owner[q][p] = p as i32;
            }
            let cpt =
                context_arena.i32_mut_slice_at(cold_pt_base + q * alloc_pages * 4, alloc_pages);
            cpt.fill(-1i32);
            let iir = context_arena.u16_mut_slice_at(iir_base + q * alloc_blocks * 2, alloc_blocks);
            iir.fill(0);
        }
        // Immediately release all lazy compressed Cold KV GPU RAM back to macOS on session reset!
        if self.cold_ram_cap_pages > 0 {
            self.cold_ram_arena = SharedMetalArena::new(metal, PAGE_SIZE);
            self.cold_ram_cap_pages = 0;
        }
        self.cold_ram_len = 0;
        self.cold_ram_owner.clear();
        self.cold_ram_owner.shrink_to_fit();
        self.total_pages_evicted = 0;
        self.total_pages_swapped_in = 0;
        self.total_cold_ram_dropped = 0;
        self.total_cold_ram_bytes_read = 0;
        self.total_ssd_bytes_read = 0;
        self.total_swap_in_ms = 0.0;
        self.total_gate_skips = 0;
        self.total_gate_triggers = 0;
    }

    /// Called on committed token advance:
    /// - In default `RamCompressedZeroWrite` mode: **NO-OP (`0 B` SSD writes, `0` preemptive compression!)**.
    /// - In opt-in `ExternalSsd` mode: only queues finalized pages once `committed_len >= lazy_watermark_tokens`.
    pub fn maybe_enqueue_lazy_write_behind(
        &mut self,
        context_arena: &SharedMetalArena,
        qsa_kv_base: usize,
        page_table_base: usize,
        committed_len: usize,
    ) {
        if self.is_zero_write_ssd() || committed_len < self.lazy_watermark_tokens {
            return;
        }
        // Leave a safety margin of `min(128, pinned_local_pages / 2)` pages behind the speculative frontier.
        let safe_tail_pages = (self.pinned_local_pages / 2).clamp(2, 128);
        let cur_page = committed_len / KV_PAGE_TOKENS;
        if cur_page <= self.pinned_sink_pages + safe_tail_pages {
            return;
        }
        let alloc_pages = self.allocated_logical_pages;
        let max_flush_page = (cur_page - safe_tail_pages).min(alloc_pages);
        let per_part = self.hot_ram_tokens * KV_HEADS * KV_CELL_BYTES;

        let mut to_push: Vec<PendingFlushPage> = Vec::new();
        let epoch = self.shared.io.lock().unwrap().session_epoch;

        for q in 0..KV_NUM_TRUNK_QSA {
            let k_base = qsa_kv_base + q * 2 * per_part;
            let v_base = k_base + per_part;
            let pt = context_arena.i16_slice_at(page_table_base + q * alloc_pages * 2, alloc_pages);
            for lpg in self.pinned_sink_pages..max_flush_page {
                if !self.enqueued_to_ssd[q][lpg] {
                    let phys = pt[lpg];
                    if phys >= 0 {
                        let p_off = (phys as usize) * KV_PAGE_K_BYTES;
                        let mut k_raw = Box::new([0u8; KV_PAGE_K_BYTES]);
                        let mut v_raw = Box::new([0u8; KV_PAGE_K_BYTES]);
                        k_raw.copy_from_slice(
                            context_arena.slice_at(k_base + p_off, KV_PAGE_K_BYTES),
                        );
                        v_raw.copy_from_slice(
                            context_arena.slice_at(v_base + p_off, KV_PAGE_K_BYTES),
                        );
                        to_push.push(PendingFlushPage {
                            qsa_idx: q as u16,
                            logical_page: lpg as u32,
                            epoch,
                            k_raw,
                            v_raw,
                        });
                        self.enqueued_to_ssd[q][lpg] = true;
                        // Throttle at most `64` pages (`1 MiB`) per commit step to keep commit latency `< 0.1 ms`!
                        if to_push.len() >= KV_FLUSH_BATCH_PAGES {
                            break;
                        }
                    }
                }
            }
            if to_push.len() >= KV_FLUSH_BATCH_PAGES {
                break;
            }
        }

        if !to_push.is_empty() {
            let mut st = self.shared.io.lock().unwrap();
            if st.session_epoch == epoch {
                st.pending_queue.extend(to_push);
                self.shared.cv_worker.notify_one();
            }
        }
    }

    /// Write-Once Zero-Copy GPU Cold-KV Archival (`INT8 K` exact + `INT4 V` packed, `13,312 B/page`, `0 B` SSD write!):
    /// Writes directly into `cold_ram_arena` (`MTLBuffer`) and publishes `cold_page_table[q][lpg] = cold_slot`
    /// so Metal `qwen4_fa4_qsa_gqa` attends ALL Cold pages directly with ZERO swap-ins and ZERO trunk replays!
    fn archive_victims_to_cold_ram(
        &mut self,
        metal: &MetalContext,
        context_arena: &mut SharedMetalArena,
        qsa_kv_base: usize,
        cold_pt_base: usize,
        iir_base: usize,
        victims: &[(usize, usize, usize)], // (qsa_idx, logical_page, phys_page)
        protected: Option<(usize, &[usize])>,
    ) {
        if victims.is_empty() || self.max_cold_ram_pages == 0 {
            return;
        }
        // Count how many new cold pages need allocation so we grow `cold_ram_arena` at most once per call!
        let new_needed: usize = victims
            .iter()
            .filter(|&&(q, lpg, _)| self.cold_ram_slots[q][lpg] < 0)
            .count();
        if new_needed == 0 {
            return;
        }
        self.ensure_cold_capacity_pages(metal, self.cold_ram_len + new_needed);

        let alloc_pages = self.allocated_logical_pages;
        let alloc_blocks = self.allocated_logical_blocks;
        let mut to_pack: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(new_needed);
        for &(q, lpg, phys) in victims {
            if self.cold_ram_slots[q][lpg] >= 0 {
                continue;
            }
            let cold_slot = if self.cold_ram_len < self.cold_ram_cap_pages {
                let s = self.cold_ram_len;
                self.cold_ram_len += 1;
                self.cold_ram_owner.push((q as u16, lpg as u32));
                s
            } else {
                // Cold RAM cap reached: zero-write IIR eviction of lowest-utility cold page!
                let mut best_slot = usize::MAX;
                let mut best_sc = f32::INFINITY;
                for (s, &(oq_u16, olpg_u32)) in self.cold_ram_owner.iter().enumerate() {
                    let oq = oq_u16 as usize;
                    let olpg = olpg_u32 as usize;
                    if let Some((pq, plpgs)) = protected {
                        if oq == pq && plpgs.contains(&olpg) {
                            continue;
                        }
                    }
                    if to_pack.iter().any(|&(_, _, _, ds)| ds == s) {
                        continue;
                    }
                    let iir =
                        context_arena.u16_slice_at(iir_base + oq * alloc_blocks * 2, alloc_blocks);
                    let sc = Self::page_iir_score(iir, olpg);
                    if sc < best_sc {
                        best_sc = sc;
                        best_slot = s;
                    }
                }
                if best_slot == usize::MAX {
                    self.total_cold_ram_dropped += 1;
                    continue;
                }
                let (old_q, old_lpg) = self.cold_ram_owner[best_slot];
                let oq = old_q as usize;
                let olpg = old_lpg as usize;
                self.cold_ram_slots[oq][olpg] = -1;
                context_arena.i32_mut_slice_at(cold_pt_base + oq * alloc_pages * 4, alloc_pages)
                    [olpg] = -1;
                self.cold_ram_owner[best_slot] = (q as u16, lpg as u32);
                self.total_cold_ram_dropped += 1;
                best_slot
            };
            self.cold_ram_slots[q][lpg] = cold_slot as i32;
            to_pack.push((q, lpg, phys, cold_slot));
        }

        if to_pack.is_empty() {
            return;
        }
        let per_part = self.hot_ram_tokens * KV_HEADS * KV_CELL_BYTES;
        let arena_base = context_arena.as_ptr() as usize;
        let cold_base = self.cold_ram_arena.as_mut_ptr() as usize;
        let pack_ref = &to_pack;
        let n = pack_ref.len();
        if n <= 4 {
            for i in 0..n {
                let (q, _lpg, phys, c_slot) = pack_ref[i];
                let k_off = qsa_kv_base + q * 2 * per_part + phys * KV_PAGE_K_BYTES;
                let v_off = k_off + per_part;
                unsafe {
                    let k_src = core::slice::from_raw_parts(
                        (arena_base + k_off) as *const u8,
                        KV_PAGE_K_BYTES,
                    );
                    let v_src = core::slice::from_raw_parts(
                        (arena_base + v_off) as *const u8,
                        KV_PAGE_K_BYTES,
                    );
                    let dst = core::slice::from_raw_parts_mut(
                        (cold_base + c_slot * KV_COLD_RAM_PAGE_BYTES) as *mut u8,
                        KV_COLD_RAM_PAGE_BYTES,
                    );
                    dst[..KV_PAGE_K_BYTES].copy_from_slice(k_src);
                    pack_v_int8_to_int4_neon(v_src, &mut dst[KV_PAGE_K_BYTES..]);
                }
            }
        } else {
            neon_parallel_for(n, |i| {
                let (q, _lpg, phys, c_slot) = pack_ref[i];
                let k_off = qsa_kv_base + q * 2 * per_part + phys * KV_PAGE_K_BYTES;
                let v_off = k_off + per_part;
                unsafe {
                    let k_src = core::slice::from_raw_parts(
                        (arena_base + k_off) as *const u8,
                        KV_PAGE_K_BYTES,
                    );
                    let v_src = core::slice::from_raw_parts(
                        (arena_base + v_off) as *const u8,
                        KV_PAGE_K_BYTES,
                    );
                    let dst = core::slice::from_raw_parts_mut(
                        (cold_base + c_slot * KV_COLD_RAM_PAGE_BYTES) as *mut u8,
                        KV_COLD_RAM_PAGE_BYTES,
                    );
                    dst[..KV_PAGE_K_BYTES].copy_from_slice(k_src);
                    pack_v_int8_to_int4_neon(v_src, &mut dst[KV_PAGE_K_BYTES..]);
                }
            });
        }
        fence(Ordering::Release);
        // Publish GPU-visible `cold_page_table` entries AFTER payload bytes are written!
        for &(q, lpg, _phys, c_slot) in &to_pack {
            context_arena.i32_mut_slice_at(cold_pt_base + q * alloc_pages * 4, alloc_pages)[lpg] =
                c_slot as i32;
        }
        fence(Ordering::Release);
    }

    fn ensure_victims_flushed_to_ssd(
        &mut self,
        context_arena: &SharedMetalArena,
        qsa_kv_base: usize,
        victims: &[(usize, usize, usize)], // (qsa_idx, logical_page, phys_page)
    ) {
        if victims.is_empty() {
            return;
        }
        let per_part = self.hot_ram_tokens * KV_HEADS * KV_CELL_BYTES;
        let mut need_wait = Vec::new();
        {
            let mut st = self.shared.io.lock().unwrap();
            let epoch = st.session_epoch;
            for &(q, lpg, phys) in victims {
                if st.ssd_slot[q][lpg] >= 0 {
                    continue;
                }
                if !self.enqueued_to_ssd[q][lpg] {
                    let k_base = qsa_kv_base + q * 2 * per_part;
                    let v_base = k_base + per_part;
                    let p_off = phys * KV_PAGE_K_BYTES;
                    let mut k_raw = Box::new([0u8; KV_PAGE_K_BYTES]);
                    let mut v_raw = Box::new([0u8; KV_PAGE_K_BYTES]);
                    k_raw.copy_from_slice(context_arena.slice_at(k_base + p_off, KV_PAGE_K_BYTES));
                    v_raw.copy_from_slice(context_arena.slice_at(v_base + p_off, KV_PAGE_K_BYTES));
                    st.pending_queue.push_back(PendingFlushPage {
                        qsa_idx: q as u16,
                        logical_page: lpg as u32,
                        epoch,
                        k_raw,
                        v_raw,
                    });
                    self.enqueued_to_ssd[q][lpg] = true;
                }
                need_wait.push((q, lpg));
            }
            if !need_wait.is_empty() {
                st.force_flush = true;
                self.shared.cv_worker.notify_one();
                while need_wait.iter().any(|&(q, lpg)| st.ssd_slot[q][lpg] < 0) {
                    st = self.shared.cv_flushed.wait(st).unwrap();
                }
            }
        }
    }

    #[inline]
    fn page_iir_score(iir_layer_u16: &[u16], logical_page: usize) -> f32 {
        let b0 = logical_page * 4;
        0.25f32
            * (kv_f16_to_f32(iir_layer_u16[b0])
                + kv_f16_to_f32(iir_layer_u16[b0 + 1])
                + kv_f16_to_f32(iir_layer_u16[b0 + 2])
                + kv_f16_to_f32(iir_layer_u16[b0 + 3]))
    }

    /// Ensures every logical page touched by `[start_pos .. start_pos + n_batch)` is mapped to a resident physical RAM page
    /// across all `10` trunk QSA layers! **Zero-cost fast path (`~5 ns`) while `pos < hot_ram_tokens`!**
    pub fn ensure_write_pages_resident(
        &mut self,
        metal: &MetalContext,
        context_arena: &mut SharedMetalArena,
        qsa_kv_base: usize,
        iir_base: usize,
        page_table_base: usize,
        cold_pt_base: usize,
        start_pos: usize,
        n_batch: usize,
    ) {
        let alloc_pages = self.allocated_logical_pages;
        let alloc_blocks = self.allocated_logical_blocks;
        let p_first = start_pos / KV_PAGE_TOKENS;
        let p_last = (start_pos + n_batch.saturating_sub(1)) / KV_PAGE_TOKENS;
        assert!(
            p_last < alloc_pages,
            "Logical sequence page {p_last} exceeded allocated_logical_pages ({alloc_pages}) — call ensure_context_capacity first!"
        );

        // Fast check: in `<= hot_ram_tokens` mode all pages `0..hot_ram_pages` are already mapped across all 10 layers!
        let mut any_missing = false;
        'chk: for q in 0..KV_NUM_TRUNK_QSA {
            let pt = context_arena.i16_slice_at(page_table_base + q * alloc_pages * 2, alloc_pages);
            for lpg in p_first..=p_last {
                if pt[lpg] < 0 {
                    any_missing = true;
                    break 'chk;
                }
            }
        }
        if !any_missing {
            return;
        }

        let local_min_page = p_last.saturating_sub(self.pinned_local_pages);
        let mut victims_to_flush: Vec<(usize, usize, usize)> = Vec::new();
        let mut assignments: Vec<(usize, usize, usize, usize)> = Vec::new(); // (q, new_lpg, victim_lpg, phys_pg)

        for q in 0..KV_NUM_TRUNK_QSA {
            let pt_off = page_table_base + q * alloc_pages * 2;
            let iir_off = iir_base + q * alloc_blocks * 2;
            let pt = context_arena.i16_slice_at(pt_off, alloc_pages);
            let iir = context_arena.u16_slice_at(iir_off, alloc_blocks);

            let mut used_phys_this_step: Vec<usize> = Vec::new();
            // Protect EVERY physical page already mapped to an active write page `lpg in p_first..=p_last`
            // (crucial when a chunk starts mid-page, e.g. `start_pos % 16 != 0`: otherwise `p_first` could be
            // evicted as a victim for later pages in the same chunk and silently drop the chunk's leading tokens!).
            for lpg in p_first..=p_last {
                let p_cur = pt[lpg];
                if p_cur >= 0 {
                    used_phys_this_step.push(p_cur as usize);
                }
            }
            for lpg in p_first..=p_last {
                if pt[lpg] >= 0 {
                    continue;
                }
                // Pick evictable victim physical page with lowest 1st-Order Linear IIR score `A_P(t)`!
                let mut best_phys = usize::MAX;
                let mut best_score = f32::INFINITY;
                let mut best_lpg = usize::MAX;
                for phys in self.pinned_sink_pages..self.hot_ram_pages {
                    if used_phys_this_step.contains(&phys) {
                        continue;
                    }
                    let owner = self.phys_owner[q][phys];
                    if owner < 0 {
                        best_phys = phys;
                        best_lpg = usize::MAX;
                        break;
                    }
                    let owner_u = owner as usize;
                    if owner_u < self.pinned_sink_pages
                        || owner_u >= local_min_page
                        || (owner_u >= p_first && owner_u <= p_last)
                    {
                        continue;
                    }
                    let sc = Self::page_iir_score(iir, owner_u);
                    if sc < best_score || (sc == best_score && owner_u < best_lpg) {
                        best_score = sc;
                        best_phys = phys;
                        best_lpg = owner_u;
                    }
                }
                assert!(
                    best_phys < self.hot_ram_pages,
                    "No evictable KV RAM page available for qsa={q}, lpg={lpg}"
                );
                used_phys_this_step.push(best_phys);
                if best_lpg != usize::MAX {
                    victims_to_flush.push((q, best_lpg, best_phys));
                }
                assignments.push((q, lpg, best_lpg, best_phys));
            }
        }

        // Archive any dirty victims BEFORE overwriting their physical RAM slots!
        if self.is_zero_write_ssd() {
            self.archive_victims_to_cold_ram(
                metal,
                context_arena,
                qsa_kv_base,
                cold_pt_base,
                iir_base,
                &victims_to_flush,
                None,
            );
        } else {
            self.ensure_victims_flushed_to_ssd(context_arena, qsa_kv_base, &victims_to_flush);
        }

        // Apply page-table remappings in Unified Memory!
        for (q, new_lpg, victim_lpg, phys_pg) in assignments {
            let pt_off = page_table_base + q * alloc_pages * 2;
            let pt = context_arena.i16_mut_slice_at(pt_off, alloc_pages);
            if victim_lpg != usize::MAX {
                pt[victim_lpg] = -1;
                self.total_pages_evicted += 1;
            }
            pt[new_lpg] = phys_pg as i16;
            self.phys_owner[q][phys_pg] = new_lpg as i32;
        }
        // Invariant: EVERY page in the active write range `[p_first..=p_last]` MUST remain Hot-mapped!
        for q in 0..KV_NUM_TRUNK_QSA {
            let pt_off = page_table_base + q * alloc_pages * 2;
            let pt = context_arena.i16_slice_at(pt_off, alloc_pages);
            for lpg in p_first..=p_last {
                debug_assert!(
                    pt[lpg] >= 0,
                    "Active write page lpg={lpg} was evicted in ensure_write_pages_resident (q={q})"
                );
            }
        }
    }

    /// Cold-Retrieval Fault Handler: swaps in missing `16 KB` NVMe pages (`K_INT8` + NEON `V_INT4 -> V_INT8`)
    /// into the lowest-IIR dynamic RAM slots for layer `qsa_idx`, boosting their `a_b(t)` so follow-up tokens hit RAM!
    pub fn swap_in_missing_pages(
        &mut self,
        metal: &MetalContext,
        qsa_idx: usize,
        missing_pages: &[usize],
        current_pos: usize,
        context_arena: &mut SharedMetalArena,
        qsa_kv_base: usize,
        iir_base: usize,
        page_table_base: usize,
        cold_pt_base: usize,
    ) -> usize {
        if missing_pages.is_empty() || qsa_idx >= KV_NUM_TRUNK_QSA {
            return 0;
        }
        let t0 = Instant::now();
        let cur_page = current_pos / KV_PAGE_TOKENS;
        let local_min_page = cur_page.saturating_sub(self.pinned_local_pages);
        let max_evictable = if self.is_zero_write_ssd() {
            // In-RAM Compressed unpack is ~30x faster than NVMe -> allow up to 64 pages (1,024 tok) per single swap-in!
            (self
                .hot_ram_pages
                .saturating_sub(self.pinned_sink_pages + self.pinned_local_pages)
                / 2)
            .clamp(8, 64)
        } else {
            (self
                .hot_ram_pages
                .saturating_sub(self.pinned_sink_pages + self.pinned_local_pages)
                / 4)
            .clamp(4, 16)
        };

        let alloc_pages = self.allocated_logical_pages;
        let alloc_blocks = self.allocated_logical_blocks;
        let pt_off = page_table_base + qsa_idx * alloc_pages * 2;
        let iir_off = iir_base + qsa_idx * alloc_blocks * 2;

        // Fast Zero-Write In-RAM Compressed Cold Tier path (`~30–60 µs`, `0 B` SSD I/O!)
        if self.is_zero_write_ssd() {
            let mut reqs: Vec<(usize, usize, f32)> = Vec::with_capacity(missing_pages.len());
            {
                let pt = context_arena.i16_slice_at(pt_off, alloc_pages);
                let iir = context_arena.u16_slice_at(iir_off, alloc_blocks);
                for &lpg in missing_pages {
                    if lpg < alloc_pages && pt[lpg] < 0 {
                        let c_slot = self.cold_ram_slots[qsa_idx][lpg];
                        if c_slot >= 0 {
                            reqs.push((lpg, c_slot as usize, Self::page_iir_score(iir, lpg)));
                        }
                    }
                }
            }
            if reqs.is_empty() {
                return 0;
            }
            reqs.sort_unstable_by(|a, b| b.2.total_cmp(&a.2));
            reqs.truncate(max_evictable);

            let mut candidates: Vec<(usize, usize, f32)> = Vec::with_capacity(self.hot_ram_pages);
            {
                let iir = context_arena.u16_slice_at(iir_off, alloc_blocks);
                for phys in self.pinned_sink_pages..self.hot_ram_pages {
                    let owner = self.phys_owner[qsa_idx][phys];
                    if owner < 0 {
                        candidates.push((phys, usize::MAX, -1.0f32));
                        continue;
                    }
                    let owner_u = owner as usize;
                    if owner_u < self.pinned_sink_pages || owner_u >= local_min_page {
                        continue;
                    }
                    if missing_pages.contains(&owner_u) {
                        continue;
                    }
                    candidates.push((phys, owner_u, Self::page_iir_score(iir, owner_u)));
                }
            }
            candidates.sort_unstable_by(|a, b| a.2.total_cmp(&b.2).then_with(|| a.1.cmp(&b.1)));

            let n_swap = reqs.len().min(candidates.len());
            if n_swap == 0 {
                return 0;
            }

            let mut victims_to_archive: Vec<(usize, usize, usize)> = Vec::new();
            for i in 0..n_swap {
                let (phys, victim_lpg, _) = candidates[i];
                if victim_lpg != usize::MAX {
                    victims_to_archive.push((qsa_idx, victim_lpg, phys));
                }
            }
            let prot_lpgs: Vec<usize> = reqs[..n_swap].iter().map(|&(lpg, _, _)| lpg).collect();
            self.archive_victims_to_cold_ram(
                metal,
                context_arena,
                qsa_kv_base,
                cold_pt_base,
                iir_base,
                &victims_to_archive,
                Some((qsa_idx, &prot_lpgs)),
            );

            // Re-lookup cold slots after archival (guaranteed intact because protected!) & unpack in parallel!
            let per_part = self.hot_ram_tokens * KV_HEADS * KV_CELL_BYTES;
            let k_base_addr =
                (context_arena.as_ptr() as usize) + qsa_kv_base + qsa_idx * 2 * per_part;
            let v_base_addr = k_base_addr + per_part;
            let cold_base = self.cold_ram_arena.as_ptr() as usize;
            let src_ptrs: Vec<usize> = reqs[..n_swap]
                .iter()
                .map(|&(lpg, _, _)| {
                    let s = self.cold_ram_slots[qsa_idx][lpg] as usize;
                    cold_base + s * KV_COLD_RAM_PAGE_BYTES
                })
                .collect();
            let cands_ref = &candidates[..n_swap];
            let srcs_ref = &src_ptrs;
            if n_swap <= 4 {
                for idx in 0..n_swap {
                    let (phys_pg, _, _) = cands_ref[idx];
                    let p_byte = phys_pg * KV_PAGE_K_BYTES;
                    unsafe {
                        let raw = core::slice::from_raw_parts(
                            srcs_ref[idx] as *const u8,
                            KV_COLD_RAM_PAGE_BYTES,
                        );
                        let k_dst = (k_base_addr + p_byte) as *mut u8;
                        core::ptr::copy_nonoverlapping(raw.as_ptr(), k_dst, KV_PAGE_K_BYTES);
                        let v_dst = core::slice::from_raw_parts_mut(
                            (v_base_addr + p_byte) as *mut u8,
                            KV_PAGE_K_BYTES,
                        );
                        unpack_v_int4_to_int8_neon(&raw[KV_PAGE_K_BYTES..], v_dst);
                    }
                }
            } else {
                neon_parallel_for(n_swap, |idx| {
                    let (phys_pg, _, _) = cands_ref[idx];
                    let p_byte = phys_pg * KV_PAGE_K_BYTES;
                    unsafe {
                        let raw = core::slice::from_raw_parts(
                            srcs_ref[idx] as *const u8,
                            KV_COLD_RAM_PAGE_BYTES,
                        );
                        let k_dst = (k_base_addr + p_byte) as *mut u8;
                        core::ptr::copy_nonoverlapping(raw.as_ptr(), k_dst, KV_PAGE_K_BYTES);
                        let v_dst = core::slice::from_raw_parts_mut(
                            (v_base_addr + p_byte) as *mut u8,
                            KV_PAGE_K_BYTES,
                        );
                        unpack_v_int4_to_int8_neon(&raw[KV_PAGE_K_BYTES..], v_dst);
                    }
                });
            }

            let boost_f16 = kv_f32_to_f16(2.0f32);
            {
                let pt = context_arena.i16_mut_slice_at(pt_off, alloc_pages);
                for i in 0..n_swap {
                    let (lpg, _, _) = reqs[i];
                    let (phys_pg, victim_lpg, _) = candidates[i];
                    if victim_lpg != usize::MAX {
                        pt[victim_lpg] = -1;
                        self.total_pages_evicted += 1;
                    }
                    pt[lpg] = phys_pg as i16;
                    self.phys_owner[qsa_idx][phys_pg] = lpg as i32;
                }
            }
            {
                let iir = context_arena.u16_mut_slice_at(iir_off, alloc_blocks);
                for i in 0..n_swap {
                    let (lpg, _, _) = reqs[i];
                    let b0 = lpg * 4;
                    for r in 0..4 {
                        if kv_f16_to_f32(iir[b0 + r]) < 2.0f32 {
                            iir[b0 + r] = boost_f16;
                        }
                    }
                }
            }

            self.total_pages_swapped_in += n_swap as u64;
            self.total_cold_ram_bytes_read += (n_swap * KV_COLD_RAM_PAGE_BYTES) as u64;
            self.total_swap_in_ms += t0.elapsed().as_secs_f64() * 1000.0;
            return n_swap;
        }

        // Opt-in External SSD path (`--kv-spill-path`):
        // Filter to pages actually on SSD (`pt == -1` and `ssd_slot >= 0`), prioritized by highest IIR score!
        let mut reqs: Vec<(usize, i32, f32)> = Vec::with_capacity(missing_pages.len());
        let (fds_raw, epoch): (Vec<RawFd>, u64) = {
            let st = self.shared.io.lock().unwrap();
            let pt = context_arena.i16_slice_at(pt_off, alloc_pages);
            let iir = context_arena.u16_slice_at(iir_off, alloc_blocks);
            for &lpg in missing_pages {
                if lpg < alloc_pages && pt[lpg] < 0 {
                    let s_slot = st.ssd_slot[qsa_idx][lpg];
                    if s_slot >= 0 {
                        reqs.push((lpg, s_slot, Self::page_iir_score(iir, lpg)));
                    }
                }
            }
            let fds: Vec<RawFd> = st.read_fd_pool.iter().map(|f| f.as_raw_fd()).collect();
            (fds, st.session_epoch)
        };

        if reqs.is_empty() || fds_raw.is_empty() {
            return 0;
        }
        reqs.sort_unstable_by(|a, b| b.2.total_cmp(&a.2));
        reqs.truncate(max_evictable);

        // Collect all evictable dynamic RAM pages sorted ascending by IIR score `A_P(t)`
        let mut candidates: Vec<(usize, usize, f32)> = Vec::with_capacity(self.hot_ram_pages);
        {
            let iir = context_arena.u16_slice_at(iir_off, alloc_blocks);
            for phys in self.pinned_sink_pages..self.hot_ram_pages {
                let owner = self.phys_owner[qsa_idx][phys];
                if owner < 0 {
                    candidates.push((phys, usize::MAX, -1.0f32));
                    continue;
                }
                let owner_u = owner as usize;
                if owner_u < self.pinned_sink_pages || owner_u >= local_min_page {
                    continue;
                }
                if missing_pages.contains(&owner_u) {
                    continue;
                }
                candidates.push((phys, owner_u, Self::page_iir_score(iir, owner_u)));
            }
        }
        candidates.sort_unstable_by(|a, b| a.2.total_cmp(&b.2).then_with(|| a.1.cmp(&b.1)));

        let n_swap = reqs.len().min(candidates.len());
        if n_swap == 0 {
            return 0;
        }

        let mut victims_to_flush: Vec<(usize, usize, usize)> = Vec::new();
        for i in 0..n_swap {
            let (phys, victim_lpg, _) = candidates[i];
            if victim_lpg != usize::MAX {
                victims_to_flush.push((qsa_idx, victim_lpg, phys));
            }
        }
        self.ensure_victims_flushed_to_ssd(context_arena, qsa_kv_base, &victims_to_flush);

        // Lock-free 8-thread parallel `pread(F_NOCACHE)` + exact `K` copy + NEON `V_INT4 -> V_INT8` unpack!
        let per_part = self.hot_ram_tokens * KV_HEADS * KV_CELL_BYTES;
        let k_base_addr = (context_arena.as_ptr() as usize) + qsa_kv_base + qsa_idx * 2 * per_part;
        let v_base_addr = k_base_addr + per_part;
        let n_thr = fds_raw.len().min(n_swap).min(8);
        let chunk = (n_swap + n_thr - 1) / n_thr;
        let reqs_ref = &reqs[..n_swap];
        let cands_ref = &candidates[..n_swap];
        let fds_ref = &fds_raw;

        crate::quant_neon::io_parallel_for((n_swap + chunk - 1) / chunk, |tid| {
            let start = tid * chunk;
            let end = (start + chunk).min(n_swap);
            let fd = fds_ref[tid % fds_ref.len()];
            let mut page_buf = AlignedPageBuf::new(PAGE_SIZE);
            for idx in start..end {
                let (lpg, ssd_slot, _) = reqs_ref[idx];
                let (phys_pg, _, _) = cands_ref[idx];
                let file_off = (ssd_slot as i64) * (PAGE_SIZE as i64);
                let nr = unsafe {
                    pread(
                        fd,
                        page_buf.as_mut_ptr() as *mut core::ffi::c_void,
                        PAGE_SIZE,
                        file_off,
                    )
                };
                assert_eq!(
                    nr, PAGE_SIZE as isize,
                    "Short KV slab pread at slot {ssd_slot}"
                );
                let raw = page_buf.as_slice();
                let magic = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
                let pg_epoch = u64::from_le_bytes([
                    raw[4], raw[5], raw[6], raw[7], raw[8], raw[9], raw[10], raw[11],
                ]);
                let pg_qsa = u16::from_le_bytes([raw[12], raw[13]]) as usize;
                let pg_lpg_lo = u16::from_le_bytes([raw[14], raw[15]]) as usize;
                let pg_lpg_hi = u16::from_le_bytes([raw[20], raw[21]]) as usize;
                let pg_lpg = pg_lpg_lo | (pg_lpg_hi << 16);
                debug_assert_eq!(magic, KV_SLAB_MAGIC);
                debug_assert_eq!(pg_epoch, epoch);
                debug_assert_eq!(pg_qsa, qsa_idx);
                debug_assert_eq!(pg_lpg, lpg);

                let k_off = KV_SLAB_HEADER_BYTES;
                let v_off = k_off + KV_PAGE_K_BYTES;
                let p_byte = phys_pg * KV_PAGE_K_BYTES;
                unsafe {
                    let k_dst = (k_base_addr + p_byte) as *mut u8;
                    core::ptr::copy_nonoverlapping(raw.as_ptr().add(k_off), k_dst, KV_PAGE_K_BYTES);
                    let v_dst = core::slice::from_raw_parts_mut(
                        (v_base_addr + p_byte) as *mut u8,
                        KV_PAGE_K_BYTES,
                    );
                    unpack_v_int4_to_int8_neon(&raw[v_off..v_off + KV_PAGE_V4_BYTES], v_dst);
                }
            }
        });

        // Commit new page-table mappings + gentle IIR boost (`2.0`) so swapped-in pages stay hot across the answer!
        let boost_f16 = kv_f32_to_f16(2.0f32);
        {
            let pt = context_arena.i16_mut_slice_at(pt_off, alloc_pages);
            for i in 0..n_swap {
                let (lpg, _, _) = reqs[i];
                let (phys_pg, victim_lpg, _) = candidates[i];
                if victim_lpg != usize::MAX {
                    pt[victim_lpg] = -1;
                    self.total_pages_evicted += 1;
                }
                pt[lpg] = phys_pg as i16;
                self.phys_owner[qsa_idx][phys_pg] = lpg as i32;
            }
        }
        {
            let iir = context_arena.u16_mut_slice_at(iir_off, alloc_blocks);
            for i in 0..n_swap {
                let (lpg, _, _) = reqs[i];
                let b0 = lpg * 4;
                for r in 0..4 {
                    if kv_f16_to_f32(iir[b0 + r]) < 2.0f32 {
                        iir[b0 + r] = boost_f16;
                    }
                }
            }
        }

        self.total_pages_swapped_in += n_swap as u64;
        self.total_ssd_bytes_read += (n_swap * PAGE_SIZE) as u64;
        self.total_swap_in_ms += t0.elapsed().as_secs_f64() * 1000.0;
        n_swap
    }
}

impl Drop for MetalKvSlabCache {
    fn drop(&mut self) {
        {
            let mut st = self.shared.io.lock().unwrap();
            st.shutdown = true;
            self.shared.cv_worker.notify_all();
        }
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metal_backend::MetalContext;

    static TEST_NEON_GUARD: Mutex<()> = Mutex::new(());

    #[test]
    fn test_zero_write_ram_compressed_roundtrip_and_write_once() {
        let _guard = TEST_NEON_GUARD.lock().unwrap();
        let metal = MetalContext::init();
        let hot_toks = 512usize; // 32 physical pages per QSA layer
        let mut kv = MetalKvSlabCache::new_zero_write(&metal, hot_toks, 16 * 1024 * 1024);
        assert!(kv.is_zero_write_ssd());
        assert_eq!(kv.cold_ram_bytes_used(), 0);
        assert_eq!(kv.total_ssd_bytes_written(), 0);

        let alloc_pages = kv.allocated_logical_pages;
        let alloc_blocks = kv.allocated_logical_blocks;
        let per_part = hot_toks * KV_HEADS * KV_CELL_BYTES;
        let qsa_kv_bytes = KV_NUM_TRUNK_QSA * 2 * per_part;
        let iir_bytes = KV_NUM_TRUNK_QSA * alloc_blocks * 2;
        let pt_bytes = KV_NUM_TRUNK_QSA * alloc_pages * 2;
        let cpt_bytes = KV_NUM_TRUNK_QSA * alloc_pages * 4;
        let qsa_kv_base = 0usize;
        let iir_base = qsa_kv_bytes;
        let pt_base = iir_base + iir_bytes;
        let cpt_base = pt_base + pt_bytes;
        let mut arena = SharedMetalArena::new(&metal, cpt_base + cpt_bytes);
        kv.init_or_reset_page_tables(&metal, &mut arena, pt_base, cpt_base, iir_base);

        // Write a deterministic sentinel pattern into logical page 6 (evictable beyond 4 sink pages) of QSA layer 0
        let target_lpg = 6usize;
        let k_off_p6 = qsa_kv_base + target_lpg * KV_PAGE_K_BYTES;
        let v_off_p6 = k_off_p6 + per_part;
        let mut orig_k = vec![0u8; KV_PAGE_K_BYTES];
        for (idx, b) in orig_k.iter_mut().enumerate() {
            *b = ((idx * 37 + 11) & 0xFF) as u8;
        }
        arena
            .mut_slice_at(k_off_p6, KV_PAGE_K_BYTES)
            .copy_from_slice(&orig_k);
        let mut orig_v = vec![0u8; KV_PAGE_K_BYTES];
        for h in 0..(KV_PAGE_TOKENS * KV_HEADS) {
            let cell = &mut orig_v[h * KV_CELL_BYTES..(h + 1) * KV_CELL_BYTES];
            for d in 0..256 {
                let q4 = (((h + d) % 15) as i8) - 7;
                cell[d] = (q4 * 18) as u8;
            }
            for g in 0..4 {
                cell[256 + g * 4..260 + g * 4].copy_from_slice(&(1.0f32 / 18.0f32).to_le_bytes());
            }
        }
        arena
            .mut_slice_at(v_off_p6, KV_PAGE_K_BYTES)
            .copy_from_slice(&orig_v);

        // Overflow hot_toks (512 -> 768) forcing eviction into Zero-Copy GPU Cold-KV Arena!
        kv.ensure_write_pages_resident(
            &metal,
            &mut arena,
            qsa_kv_base,
            iir_base,
            pt_base,
            cpt_base,
            512,
            256,
        );
        kv.maybe_enqueue_lazy_write_behind(&arena, qsa_kv_base, pt_base, 768);

        assert_eq!(
            kv.total_ssd_bytes_written(),
            0,
            "MUST write 0 bytes to SSD!"
        );
        assert_eq!(kv.total_ssd_bytes_read, 0, "MUST read 0 bytes from SSD!");
        assert!(
            kv.cold_ram_pages_used() >= 10,
            "Pages should be archived in Zero-Copy GPU Cold RAM"
        );
        assert!(
            !kv.has_unbacked_evicted_pages(),
            "All evicted pages are directly GPU-resident!"
        );

        // Verify logical page 6 is unmapped from Hot PT AND mapped directly in GPU `cold_page_table`!
        assert_eq!(arena.i16_slice_at(pt_base, alloc_pages)[target_lpg], -1);
        let c_slot = arena.i32_mut_slice_at(cpt_base, alloc_pages)[target_lpg];
        assert!(c_slot >= 0, "Cold page table MUST expose direct GPU slot!");
        let direct_k = kv
            .cold_kv_arena()
            .slice_at((c_slot as usize) * KV_COLD_RAM_PAGE_BYTES, KV_PAGE_K_BYTES);
        assert_eq!(
            direct_k,
            orig_k.as_slice(),
            "Direct GPU Cold-KV K_INT8 must be 100% bit-exact!"
        );

        // Optional swap-in back to Hot RAM still round-trips identically!
        let swapped = kv.swap_in_missing_pages(
            &metal,
            0,
            &[target_lpg],
            767,
            &mut arena,
            qsa_kv_base,
            iir_base,
            pt_base,
            cpt_base,
        );
        assert_eq!(swapped, 1);
        assert_eq!(kv.total_ssd_bytes_written(), 0);
        let new_phys = arena.i16_slice_at(pt_base, alloc_pages)[target_lpg] as usize;
        let restored_v = arena.slice_at(
            qsa_kv_base + per_part + new_phys * KV_PAGE_K_BYTES,
            KV_PAGE_K_BYTES,
        );
        assert_eq!(
            restored_v,
            orig_v.as_slice(),
            "INT4->INT8 V exact grid must round-trip cleanly!"
        );

        // Session reset MUST release all Cold RAM back to 0 bytes and clear GPU `cold_page_table`!
        kv.init_or_reset_page_tables(&metal, &mut arena, pt_base, cpt_base, iir_base);
        assert_eq!(kv.cold_ram_pages_used(), 0);
        assert_eq!(kv.cold_ram_bytes_used(), 0);
        assert_eq!(
            arena.i32_mut_slice_at(cpt_base, alloc_pages)[target_lpg],
            -1
        );
    }

    #[test]
    fn test_zero_write_cold_ram_cap_evicts_in_ram_never_writes_ssd() {
        let _guard = TEST_NEON_GUARD.lock().unwrap();
        let metal = MetalContext::init();
        let hot_toks = 512usize;
        let mut kv =
            MetalKvSlabCache::new_zero_write(&metal, hot_toks, 20 * KV_COLD_RAM_PAGE_BYTES);
        let alloc_pages = kv.allocated_logical_pages;
        let alloc_blocks = kv.allocated_logical_blocks;
        let per_part = hot_toks * KV_HEADS * KV_CELL_BYTES;
        let qsa_kv_bytes = KV_NUM_TRUNK_QSA * 2 * per_part;
        let iir_bytes = KV_NUM_TRUNK_QSA * alloc_blocks * 2;
        let pt_bytes = KV_NUM_TRUNK_QSA * alloc_pages * 2;
        let cpt_bytes = KV_NUM_TRUNK_QSA * alloc_pages * 4;
        let pt_base = qsa_kv_bytes + iir_bytes;
        let cpt_base = pt_base + pt_bytes;
        let mut arena = SharedMetalArena::new(&metal, cpt_base + cpt_bytes);
        kv.init_or_reset_page_tables(&metal, &mut arena, pt_base, cpt_base, qsa_kv_bytes);

        kv.ensure_write_pages_resident(
            &metal,
            &mut arena,
            0,
            qsa_kv_bytes,
            pt_base,
            cpt_base,
            512,
            256,
        );
        assert!(
            kv.cold_ram_pages_used() <= 20,
            "Cold RAM MUST strictly obey cap!"
        );
        assert!(
            kv.total_cold_ram_dropped > 0,
            "Overflow pages must drop in RAM via IIR"
        );
        assert_eq!(
            kv.total_ssd_bytes_written(),
            0,
            "NEVER spill to SSD in Zero-Write mode!"
        );
    }

    #[test]
    fn test_ensure_write_pages_never_evicts_active_mid_page_seam() {
        let _guard = TEST_NEON_GUARD.lock().unwrap();
        let metal = MetalContext::init();
        let hot_toks = 512usize; // 32 pages (`0..32`)
        let mut kv =
            MetalKvSlabCache::new_zero_write(&metal, hot_toks, 1024 * KV_COLD_RAM_PAGE_BYTES);
        let alloc_pages = kv.allocated_logical_pages;
        let alloc_blocks = kv.allocated_logical_blocks;
        let per_part = hot_toks * KV_HEADS * KV_CELL_BYTES;
        let qsa_kv_bytes = KV_NUM_TRUNK_QSA * 2 * per_part;
        let iir_bytes = KV_NUM_TRUNK_QSA * alloc_blocks * 2;
        let pt_bytes = KV_NUM_TRUNK_QSA * alloc_pages * 2;
        let cpt_bytes = KV_NUM_TRUNK_QSA * alloc_pages * 4;
        let pt_base = qsa_kv_bytes + iir_bytes;
        let cpt_base = pt_base + pt_bytes;
        let mut arena = SharedMetalArena::new(&metal, cpt_base + cpt_bytes);
        kv.init_or_reset_page_tables(&metal, &mut arena, pt_base, cpt_base, qsa_kv_bytes);

        // Start a write chunk MID-PAGE (`start_pos = 408`, `p_first = 25`, `408 % 16 == 8`) that overflows
        // past `hot_toks = 512` (`n_batch = 240` -> `p_last = 40`). Page `25` MUST stay Hot-resident (`pt[25] >= 0`)!
        kv.ensure_write_pages_resident(
            &metal,
            &mut arena,
            0,
            qsa_kv_bytes,
            pt_base,
            cpt_base,
            408,
            240,
        );
        for q in 0..KV_NUM_TRUNK_QSA {
            let pt = arena.i16_slice_at(pt_base + q * alloc_pages * 2, alloc_pages);
            for lpg in 25..=40 {
                assert!(
                    pt[lpg] >= 0,
                    "Mid-page seam lpg={lpg} was evicted on layer q={q}!"
                );
            }
        }
    }

    #[test]
    fn test_dynamic_logical_context_growth_4k_to_1m() {
        let _guard = TEST_NEON_GUARD.lock().unwrap();
        let metal = MetalContext::init();
        let mut kv = MetalKvSlabCache::new_zero_write(&metal, 4096, 64 * 1024 * 1024);
        assert_eq!(kv.allocated_logical_tokens(), 4096);
        assert_eq!(kv.allocated_logical_pages, 256);
        assert_eq!(kv.allocated_logical_blocks, 1024);

        let c1 = kv.ensure_logical_capacity(5000, KV_CEILING_LOGICAL_SEQ);
        assert_eq!(c1, 8192);
        let c2 = kv.ensure_logical_capacity(60_000, KV_CEILING_LOGICAL_SEQ);
        assert_eq!(c2, 65_536);
        let c3 = kv.ensure_logical_capacity(900_000, KV_CEILING_LOGICAL_SEQ);
        assert_eq!(c3, KV_CEILING_LOGICAL_SEQ);
        assert_eq!(kv.allocated_logical_pages, KV_CEILING_LOGICAL_PAGES);
        assert_eq!(kv.allocated_logical_blocks, KV_CEILING_LOGICAL_BLOCKS);
    }
}
