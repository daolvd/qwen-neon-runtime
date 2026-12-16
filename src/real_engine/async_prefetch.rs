//! Non-Blocking Async Background NVMe `list-5` Expert Prefetcher (`LA-Ovr -> 0.00 ms`).
//!
//! Runs a bounded pool of `F_NOCACHE` background reader threads that stream predicted future-layer
//! (`d = 1..=5`) cold experts directly into `SlotTier::BgInflight`-pinned `Zone 1` SLRU `Probationary`
//! slots while Metal GPU executes Wave B + `Step 1(il+1)` + `LM Head` + `Chained MTP` — WITHOUT
//! EVER blocking the main GPU submission loop!
//!
//! Safety & deadlock-freedom invariants:
//! 1. **Zero Data Races:** Background threads ONLY write into `BgPrefetchJob::dst_ptr` slots marked
//!    `SlotTier::BgInflight` on the main thread (strictly untouchable by every eviction path and
//!    never published in `offset_table_arena` until `drain_completed` runs on the main thread).
//! 2. **Strict Urgent Yield (`urgent_active`):** When Wave A issues urgent cold `pread`s, workers
//!    finish only their currently executing kernel `pread` and pause popping new speculative jobs
//!    until `set_urgent(false)` — zero NVMe queue contention on urgent misses.
//! 3. **Deadlock-Free `wait_for_active_layer`:** Unstarted `pending` jobs for `layer <= cur` are
//!    immediately cancelled and returned without waiting; `wait_for_active_layer(cur)` waits ONLY
//!    on jobs already inside the kernel `pread`, which always complete unconditionally.
//! 4. **Clean RAII Shutdown:** `Drop` signals shutdown, wakes all workers, and joins every thread
//!    BEFORE `ExpertSlabCache` drops its `SharedMetalArena` buffers.

use std::fs::File;
use std::io;
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use super::config::NUM_TRUNK_LAYERS;
use super::expert_cache::{fcntl, pread, F_NOCACHE};

pub const MAX_BG_PREFETCH_SLOTS: usize = 48;
const DEFAULT_BG_WORKER_COUNT: usize = 4;
const TOTAL_LAYER_SLOTS: usize = NUM_TRUNK_LAYERS + 1;

/// A single non-blocking NVMe prefetch task targeting a `SlotTier::BgInflight`-pinned `Zone 1` slot.
#[derive(Clone, Copy, Debug)]
pub struct BgPrefetchJob {
    pub layer: usize,
    pub expert: usize,
    pub slab_slot: usize,
    pub dst_off: usize,
    pub dst_ptr: usize,
    pub exp_stride: usize,
    pub file_off: u64,
    pub is_d1: bool,
}

/// Completed or cancelled background prefetch task harvested on the main thread.
#[derive(Clone, Copy, Debug)]
pub struct BgCompletedJob {
    pub layer: usize,
    pub expert: usize,
    pub slab_slot: usize,
    pub dst_off: usize,
    pub exp_stride: usize,
    pub is_d1: bool,
    pub cancelled: bool,
}

struct BgQueueState {
    pending: Vec<BgPrefetchJob>,
    completed: Vec<BgCompletedJob>,
    /// Count of jobs currently executing `pread` inside the kernel per layer slot (`0..NUM_TRUNK_LAYERS`).
    active_per_layer: [u8; TOTAL_LAYER_SLOTS],
    active_total: usize,
    shutdown: bool,
}

struct BgShared {
    urgent: AtomicBool,
    cur_gpu_layer: AtomicUsize,
    /// Total jobs in `pending` + `active` + `completed` (fast zero-lock check when idle!).
    outstanding: AtomicUsize,
    completed_ready: AtomicUsize,
    state: Mutex<BgQueueState>,
    cv_work: Condvar,
    cv_done: Condvar,
}

pub struct AsyncPrefetchEngine {
    shared: Arc<BgShared>,
    workers: Vec<JoinHandle<()>>,
    worker_count: usize,
}

impl AsyncPrefetchEngine {
    /// Spawns background `F_NOCACHE` reader threads (default `2`, override via `QWEN4_BG_WORKERS=1..6`)
    /// bound to `q4exp_path`.
    pub fn new(q4exp_path: &Path) -> io::Result<Self> {
        let worker_count = std::env::var("QWEN4_BG_WORKERS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|v| v.clamp(1, 8))
            .unwrap_or(DEFAULT_BG_WORKER_COUNT);
        let mut fds = Vec::with_capacity(worker_count);
        for _ in 0..worker_count {
            let f = File::open(q4exp_path)?;
            // SAFETY: Valid open file descriptor; `F_NOCACHE = 48` disables macOS unified page cache.
            unsafe {
                let _ = fcntl(f.as_raw_fd(), F_NOCACHE, 1);
            }
            fds.push(f);
        }

        let shared = Arc::new(BgShared {
            urgent: AtomicBool::new(false),
            cur_gpu_layer: AtomicUsize::new(0),
            outstanding: AtomicUsize::new(0),
            completed_ready: AtomicUsize::new(0),
            state: Mutex::new(BgQueueState {
                pending: Vec::with_capacity(MAX_BG_PREFETCH_SLOTS),
                completed: Vec::with_capacity(MAX_BG_PREFETCH_SLOTS),
                active_per_layer: [0u8; TOTAL_LAYER_SLOTS],
                active_total: 0,
                shutdown: false,
            }),
            cv_work: Condvar::new(),
            cv_done: Condvar::new(),
        });

        let mut workers = Vec::with_capacity(worker_count);
        for (wi, file) in fds.into_iter().enumerate() {
            let sh = Arc::clone(&shared);
            let h = thread::Builder::new()
                .name(format!("qwen4-bg-pref-{wi}"))
                .spawn(move || Self::worker_loop(sh, file))
                .map_err(|e| io::Error::other(format!("spawn bg prefetcher: {e}")))?;
            workers.push(h);
        }

        Ok(Self {
            shared,
            workers,
            worker_count,
        })
    }

    fn worker_loop(sh: Arc<BgShared>, file: File) {
        let fd = file.as_raw_fd();
        loop {
            let job = {
                let mut st = sh.state.lock().unwrap();
                loop {
                    if st.shutdown {
                        return;
                    }
                    if !st.pending.is_empty() && !sh.urgent.load(Ordering::Acquire) {
                        // Pop earliest upcoming layer first (tie-break by ascending LBA `file_off`).
                        let mut best_i = 0usize;
                        for i in 1..st.pending.len() {
                            let a = &st.pending[i];
                            let b = &st.pending[best_i];
                            if (a.layer, a.file_off) < (b.layer, b.file_off) {
                                best_i = i;
                            }
                        }
                        let j = st.pending.swap_remove(best_i);
                        let cur_l = sh.cur_gpu_layer.load(Ordering::Acquire);
                        if j.layer < cur_l {
                            // GPU already moved past this layer -> cancel with 0 wasted SSD bytes!
                            st.completed.push(BgCompletedJob {
                                layer: j.layer,
                                expert: j.expert,
                                slab_slot: j.slab_slot,
                                dst_off: j.dst_off,
                                exp_stride: j.exp_stride,
                                is_d1: j.is_d1,
                                cancelled: true,
                            });
                            sh.completed_ready.fetch_add(1, Ordering::Release);
                            sh.cv_done.notify_all();
                            continue;
                        }
                        if j.layer < st.active_per_layer.len() {
                            st.active_per_layer[j.layer] =
                                st.active_per_layer[j.layer].saturating_add(1);
                        }
                        st.active_total += 1;
                        break j;
                    }
                    st = sh.cv_work.wait(st).unwrap();
                }
            };

            // SAFETY: `job.dst_ptr` points into a `SlotTier::BgInflight`-pinned `SharedMetalArena` slot
            // guaranteed disjoint from GPU reads, all other bg jobs, and all evictions until `drain_completed`,
            // and `AsyncPrefetchEngine::drop` joins all workers before arenas are deallocated.
            let n = unsafe {
                pread(
                    fd,
                    job.dst_ptr as *mut core::ffi::c_void,
                    job.exp_stride,
                    job.file_off as i64,
                )
            };
            let ok = n == job.exp_stride as isize;

            let mut st = sh.state.lock().unwrap();
            if job.layer < st.active_per_layer.len() {
                st.active_per_layer[job.layer] = st.active_per_layer[job.layer].saturating_sub(1);
            }
            st.active_total = st.active_total.saturating_sub(1);
            st.completed.push(BgCompletedJob {
                layer: job.layer,
                expert: job.expert,
                slab_slot: job.slab_slot,
                dst_off: job.dst_off,
                exp_stride: job.exp_stride,
                is_d1: job.is_d1,
                cancelled: !ok,
            });
            sh.completed_ready.fetch_add(1, Ordering::Release);
            sh.cv_done.notify_all();
        }
    }

    /// Updates the current GPU layer cursor so queued stale jobs for earlier layers auto-cancel.
    #[inline]
    pub fn set_cur_gpu_layer(&self, layer: usize) {
        self.shared.cur_gpu_layer.store(layer, Ordering::Release);
    }

    /// Pauses (`true`) or resumes (`false`) new speculative pops so urgent Wave-A `pread`s never contend.
    #[inline]
    pub fn set_urgent(&self, urgent: bool) {
        let prev = self.shared.urgent.swap(urgent, Ordering::AcqRel);
        if prev && !urgent && self.shared.outstanding.load(Ordering::Acquire) > 0 {
            let _g = self.shared.state.lock().unwrap();
            self.shared.cv_work.notify_all();
        }
    }

    /// Returns remaining capacity in the bounded background queue without blocking.
    #[inline]
    pub fn free_queue_slots(&self) -> usize {
        MAX_BG_PREFETCH_SLOTS.saturating_sub(self.shared.outstanding.load(Ordering::Acquire))
    }

    /// Enqueues a batch of prepared `BgPrefetchJob`s WITHOUT blocking on any I/O (`< 2 µs`).
    pub fn enqueue_batch(&self, jobs: &[BgPrefetchJob]) -> usize {
        if jobs.is_empty() {
            return 0;
        }
        let mut st = self.shared.state.lock().unwrap();
        let mut added = 0usize;
        for &j in jobs {
            if st.pending.len() + st.active_total + st.completed.len() >= MAX_BG_PREFETCH_SLOTS {
                break;
            }
            st.pending.push(j);
            added += 1;
        }
        if added > 0 {
            self.shared.outstanding.fetch_add(added, Ordering::Release);
            if !self.shared.urgent.load(Ordering::Acquire) {
                for _ in 0..added.min(self.worker_count) {
                    self.shared.cv_work.notify_one();
                }
            }
        }
        added
    }

    /// Cancels any unstarted `pending` jobs for `layer <= max_layer` (moving them into `completed`
    /// as `cancelled = true` so the caller immediately reclaims their `BgInflight` slab slots).
    pub fn cancel_pending_up_to(&self, max_layer: usize) -> usize {
        if self.shared.outstanding.load(Ordering::Acquire) == 0 {
            return 0;
        }
        let mut st = self.shared.state.lock().unwrap();
        let mut cancelled = 0usize;
        let mut i = 0usize;
        while i < st.pending.len() {
            if st.pending[i].layer <= max_layer {
                let j = st.pending.swap_remove(i);
                st.completed.push(BgCompletedJob {
                    layer: j.layer,
                    expert: j.expert,
                    slab_slot: j.slab_slot,
                    dst_off: j.dst_off,
                    exp_stride: j.exp_stride,
                    is_d1: j.is_d1,
                    cancelled: true,
                });
                cancelled += 1;
            } else {
                i += 1;
            }
        }
        if cancelled > 0 {
            self.shared
                .completed_ready
                .fetch_add(cancelled, Ordering::Release);
        }
        cancelled
    }

    /// Waits ONLY for already-executing kernel `pread`s targeting `layer` (guaranteed bounded &
    /// deadlock-free even while `urgent == true`!).
    pub fn wait_for_active_layer(&self, layer: usize) {
        if self.shared.outstanding.load(Ordering::Acquire) == 0 || layer >= TOTAL_LAYER_SLOTS {
            return;
        }
        let mut st = self.shared.state.lock().unwrap();
        while st.active_per_layer[layer] > 0 {
            st = self.shared.cv_done.wait(st).unwrap();
        }
    }

    /// Non-blocking harvest of all completed/cancelled jobs into `out` (`< 1 µs` fast-path when empty).
    pub fn drain_completed(&self, out: &mut Vec<BgCompletedJob>) -> usize {
        if self.shared.completed_ready.load(Ordering::Acquire) == 0 {
            return 0;
        }
        let mut st = self.shared.state.lock().unwrap();
        let n = st.completed.len();
        if n > 0 {
            out.append(&mut st.completed);
            self.shared.completed_ready.store(0, Ordering::Release);
            self.shared.outstanding.fetch_sub(n, Ordering::AcqRel);
        }
        n
    }

    /// Cancels all unstarted `pending` jobs and waits for all active kernel `pread`s to complete,
    /// returning every job via `out` (used before prefill or cache reset).
    pub fn quiesce(&self, out: &mut Vec<BgCompletedJob>) {
        if self.shared.outstanding.load(Ordering::Acquire) == 0 {
            return;
        }
        let mut st = self.shared.state.lock().unwrap();
        // Cancel all unstarted queued jobs immediately.
        let st_ref = &mut *st;
        for j in st_ref.pending.drain(..) {
            st_ref.completed.push(BgCompletedJob {
                layer: j.layer,
                expert: j.expert,
                slab_slot: j.slab_slot,
                dst_off: j.dst_off,
                exp_stride: j.exp_stride,
                is_d1: j.is_d1,
                cancelled: true,
            });
        }
        while st.active_total > 0 {
            st = self.shared.cv_done.wait(st).unwrap();
        }
        let n = st.completed.len();
        if n > 0 {
            out.append(&mut st.completed);
        }
        self.shared.completed_ready.store(0, Ordering::Release);
        self.shared.outstanding.store(0, Ordering::Release);
    }
}

impl Drop for AsyncPrefetchEngine {
    fn drop(&mut self) {
        {
            let mut st = self.shared.state.lock().unwrap();
            st.shutdown = true;
            st.pending.clear();
            self.shared.cv_work.notify_all();
        }
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn test_async_prefetch_nonblocking_urgent_and_cancel() {
        let tmp =
            std::env::temp_dir().join(format!("qwen4_async_pref_test_{}.bin", std::process::id()));
        let mut data = vec![0u8; 4096 * 4];
        for (i, b) in data.iter_mut().enumerate() {
            *b = ((i * 31 + 7) & 0xFF) as u8;
        }
        {
            let mut f = File::create(&tmp).unwrap();
            f.write_all(&data).unwrap();
        }

        let eng = AsyncPrefetchEngine::new(&tmp).unwrap();
        let mut dst0 = vec![0u8; 4096];
        let mut dst1 = vec![0u8; 4096];
        let mut dst_stale = vec![0u8; 4096];

        // Pause pops via `urgent = true`, enqueue 3 jobs (1 stale layer 1, 2 live layer 5 & 6).
        eng.set_cur_gpu_layer(3);
        eng.set_urgent(true);
        let added = eng.enqueue_batch(&[
            BgPrefetchJob {
                layer: 1,
                expert: 9,
                slab_slot: 0,
                dst_off: 0,
                dst_ptr: dst_stale.as_mut_ptr() as usize,
                exp_stride: 4096,
                file_off: 0,
                is_d1: false,
            },
            BgPrefetchJob {
                layer: 5,
                expert: 12,
                slab_slot: 1,
                dst_off: 4096,
                dst_ptr: dst0.as_mut_ptr() as usize,
                exp_stride: 4096,
                file_off: 4096,
                is_d1: true,
            },
            BgPrefetchJob {
                layer: 6,
                expert: 33,
                slab_slot: 2,
                dst_off: 8192,
                dst_ptr: dst1.as_mut_ptr() as usize,
                exp_stride: 4096,
                file_off: 8192,
                is_d1: false,
            },
        ]);
        assert_eq!(added, 3);

        // Resume -> workers cancel stale layer 1 and read layers 5 & 6 asynchronously.
        eng.set_urgent(false);
        let mut done = Vec::new();
        for _ in 0..200 {
            eng.drain_completed(&mut done);
            if done.len() == 3 {
                break;
            }
            thread::sleep(std::time::Duration::from_millis(2));
        }
        assert_eq!(done.len(), 3);
        let stale = done.iter().find(|c| c.layer == 1).unwrap();
        assert!(stale.cancelled, "Stale layer 1 must be auto-cancelled");
        assert!(dst_stale.iter().all(|&b| b == 0));

        let j5 = done.iter().find(|c| c.layer == 5).unwrap();
        let j6 = done.iter().find(|c| c.layer == 6).unwrap();
        assert!(!j5.cancelled && !j6.cancelled);
        assert_eq!(&dst0[..], &data[4096..8192]);
        assert_eq!(&dst1[..], &data[8192..12288]);

        drop(eng);
        let _ = std::fs::remove_file(&tmp);
    }
}
