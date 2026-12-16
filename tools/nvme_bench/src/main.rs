use std::fs::{self, File, OpenOptions};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

const PAGE_SIZE: usize = 16_384; // Apple Silicon 16KB VM & APFS F_NOCACHE alignment
const F_NOCACHE: i32 = 48;
const F_FULLFSYNC: i32 = 51;
const QOS_CLASS_USER_INTERACTIVE: u32 = 0x21;

extern "C" {
    fn posix_memalign(memptr: *mut *mut core::ffi::c_void, alignment: usize, size: usize) -> i32;
    fn free(ptr: *mut core::ffi::c_void);
    fn fcntl(fd: i32, cmd: i32, ...) -> i32;
    fn pread(fd: i32, buf: *mut core::ffi::c_void, nbyte: usize, offset: i64) -> isize;
    fn pwrite(fd: i32, buf: *const core::ffi::c_void, nbyte: usize, offset: i64) -> isize;
    fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
}

struct AlignedBuf {
    ptr: *mut u8,
    len: usize,
}

unsafe impl Send for AlignedBuf {}
unsafe impl Sync for AlignedBuf {}

impl AlignedBuf {
    fn new(len: usize) -> Self {
        assert_eq!(len % PAGE_SIZE, 0, "Buffer size must be a multiple of 16KB");
        let mut raw: *mut core::ffi::c_void = core::ptr::null_mut();
        let rc = unsafe { posix_memalign(&mut raw, PAGE_SIZE, len) };
        assert_eq!(rc, 0, "posix_memalign failed with code {rc}");
        Self {
            ptr: raw as *mut u8,
            len,
        }
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { core::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { free(self.ptr as *mut core::ffi::c_void) };
        }
    }
}

struct TempArena {
    path: PathBuf,
    size_bytes: usize,
}

impl TempArena {
    fn create(path: impl AsRef<Path>, size_bytes: usize) -> Self {
        let path = path.as_ref().to_path_buf();
        assert_eq!(size_bytes % (4 * 1024 * 1024), 0);
        println!(
            "[setup] Creating {:.2} GiB incompressible test arena at {} ...",
            size_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            path.display()
        );
        let t0 = Instant::now();
        let file = OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(&path)
            .expect("Failed to create temp arena");
        let fd = file.as_raw_fd();
        unsafe {
            let rc = fcntl(fd, F_NOCACHE, 1i32);
            assert_eq!(rc, 0, "fcntl(F_NOCACHE) failed on write fd");
        }

        let chunk_len = 4 * 1024 * 1024;
        let buf = AlignedBuf::new(chunk_len);
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let chunks = size_bytes / chunk_len;
        for c in 0..chunks {
            // Fill with fast xorshift64* random data so APFS/NAND cannot sparse-skip or compress zero blocks
            let u64_slice = unsafe {
                core::slice::from_raw_parts_mut(buf.ptr as *mut u64, chunk_len / 8)
            };
            for slot in u64_slice.iter_mut() {
                state ^= state >> 12;
                state ^= state << 25;
                state ^= state >> 27;
                *slot = state.wrapping_mul(0x2545_F491_4F6C_DD1D);
            }
            let off = (c * chunk_len) as i64;
            let written = unsafe { pwrite(fd, buf.ptr as *const _, chunk_len, off) };
            assert_eq!(written, chunk_len as isize, "Short pwrite");
        }
        unsafe {
            fcntl(fd, F_FULLFSYNC, 0i32);
        }
        let dt = t0.elapsed().as_secs_f64();
        println!(
            "[setup] Arena written & F_FULLFSYNC'd in {:.2}s ({:.2} GB/s write)\n",
            dt,
            (size_bytes as f64 / 1e9) / dt
        );
        Self { path, size_bytes }
    }

    fn open_nocache_fd(&self) -> File {
        let f = File::open(&self.path).expect("Failed to open arena");
        let rc = unsafe { fcntl(f.as_raw_fd(), F_NOCACHE, 1i32) };
        assert_eq!(rc, 0, "fcntl(F_NOCACHE) failed on read fd");
        f
    }
}

impl Drop for TempArena {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
        println!("\n[cleanup] Removed temporary arena {}", self.path.display());
    }
}

fn gen_aligned_offsets(count: usize, read_size: usize, arena_size: usize, seed: u64) -> Vec<i64> {
    let max_pages = (arena_size - read_size) / PAGE_SIZE;
    let mut s = seed;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        let r = s.wrapping_mul(0x2545_F491_4F6C_DD1D) as usize;
        let page_idx = r % max_pages;
        out.push((page_idx * PAGE_SIZE) as i64);
    }
    out
}

fn percentile_us(sorted_us: &[f64], p: f64) -> f64 {
    if sorted_us.is_empty() {
        return 0.0;
    }
    let idx = ((sorted_us.len() - 1) as f64 * p).round() as usize;
    sorted_us[idx]
}

fn bench_qd1_latency(arena: &TempArena, read_size: usize, samples: usize) {
    let f = arena.open_nocache_fd();
    let fd = f.as_raw_fd();
    let mut buf = AlignedBuf::new(read_size);
    let offsets = gen_aligned_offsets(samples, read_size, arena.size_bytes, 0xCAFE_BABE_1234 + read_size as u64);
    let mut lats = Vec::with_capacity(samples);
    let mut checksum: u64 = 0;

    for &off in &offsets {
        let t0 = Instant::now();
        let n = unsafe { pread(fd, buf.ptr as *mut _, read_size, off) };
        let us = t0.elapsed().as_secs_f64() * 1e6;
        assert_eq!(n, read_size as isize);
        checksum = checksum.wrapping_add(buf.as_mut_slice()[0] as u64);
        lats.push(us);
    }
    std::hint::black_box(checksum);
    lats.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mean = lats.iter().sum::<f64>() / lats.len() as f64;
    println!(
        "  QD=1 | size={:7.1} KiB | mean={:6.1} us | p50={:6.1} us | p95={:6.1} us | p99={:6.1} us",
        read_size as f64 / 1024.0,
        mean,
        percentile_us(&lats, 0.50),
        percentile_us(&lats, 0.95),
        percentile_us(&lats, 0.99),
    );
}

fn bench_parallel_burst(
    arena: &TempArena,
    label: &str,
    read_size: usize,
    burst_reads: usize,
    threads: usize,
    trials: usize,
) {
    let mut files = Vec::with_capacity(threads);
    for _ in 0..threads {
        files.push(arena.open_nocache_fd());
    }
    let files = Arc::new(files);

    let mut trial_ms = Vec::with_capacity(trials);
    for trial in 0..trials {
        let offsets = Arc::new(gen_aligned_offsets(
            burst_reads,
            read_size,
            arena.size_bytes,
            0xDEAD_BEEF_0000 + (trial as u64) * 7919 + (threads as u64) * 131 + read_size as u64,
        ));
        let cursor = Arc::new(AtomicUsize::new(0));

        let t0 = Instant::now();
        thread::scope(|s| {
            for tid in 0..threads {
                let files_ref = Arc::clone(&files);
                let offsets_ref = Arc::clone(&offsets);
                let cursor_ref = Arc::clone(&cursor);
                s.spawn(move || {
                    unsafe {
                        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
                    }
                    let fd = files_ref[tid].as_raw_fd();
                    let mut buf = AlignedBuf::new(read_size);
                    let mut acc: u64 = 0;
                    loop {
                        let idx = cursor_ref.fetch_add(1, Ordering::Relaxed);
                        if idx >= offsets_ref.len() {
                            break;
                        }
                        let off = offsets_ref[idx];
                        let n = unsafe { pread(fd, buf.ptr as *mut _, read_size, off) };
                        assert_eq!(n, read_size as isize);
                        acc = acc.wrapping_add(buf.as_mut_slice()[0] as u64);
                    }
                    std::hint::black_box(acc);
                });
            }
        });
        trial_ms.push(t0.elapsed().as_secs_f64() * 1e3);
    }

    trial_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p50_ms = percentile_us(&trial_ms, 0.50);
    let p95_ms = percentile_us(&trial_ms, 0.95);
    let total_mb = (burst_reads * read_size) as f64 / 1e6;
    let gbps = (total_mb / 1e3) / (p50_ms / 1e3);
    let iops = (burst_reads as f64) / (p50_ms / 1e3);

    println!(
        "  {label:36} | thr={:2} | total={:6.2} MB | p50={:6.2} ms | p95={:6.2} ms | {:5.2} GB/s | {:7.0} IOPS",
        threads, total_mb, p50_ms, p95_ms, gbps, iops
    );
}

fn bench_sequential_prefill(arena: &TempArena, slab_bytes: usize, chunk_bytes: usize, threads: usize) {
    let mut files = Vec::with_capacity(threads);
    for _ in 0..threads {
        files.push(arena.open_nocache_fd());
    }
    let files = Arc::new(files);
    let chunks = slab_bytes / chunk_bytes;
    let cursor = Arc::new(AtomicUsize::new(0));

    let t0 = Instant::now();
    thread::scope(|s| {
        for tid in 0..threads {
            let files_ref = Arc::clone(&files);
            let cursor_ref = Arc::clone(&cursor);
            s.spawn(move || {
                unsafe {
                    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
                }
                let fd = files_ref[tid].as_raw_fd();
                let mut buf = AlignedBuf::new(chunk_bytes);
                let mut acc: u64 = 0;
                loop {
                    let idx = cursor_ref.fetch_add(1, Ordering::Relaxed);
                    if idx >= chunks {
                        break;
                    }
                    let off = (idx * chunk_bytes) as i64;
                    let n = unsafe { pread(fd, buf.ptr as *mut _, chunk_bytes, off) };
                    assert_eq!(n, chunk_bytes as isize);
                    acc = acc.wrapping_add(buf.as_mut_slice()[0] as u64);
                }
                std::hint::black_box(acc);
            });
        }
    });
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    let mb = slab_bytes as f64 / 1e6;
    println!(
        "  Prefill 1-Layer Slab ({:5.1} MB, {:4} KiB chunks, thr={:2}) -> {:6.2} ms ({:5.2} GB/s)",
        mb,
        chunk_bytes / 1024,
        threads,
        ms,
        (mb / 1e3) / (ms / 1e3)
    );
}

fn main() {
    println!("=========================================================================");
    println!("  Qwen4-35B-A3B Apple Silicon M3 Pro NVMe F_NOCACHE DMA Micro-Benchmark  ");
    println!("=========================================================================");

    // 4 GiB arena guarantees zero controller SRAM cache cheating while leaving plenty of disk headroom
    let arena = TempArena::create("models/.nvme_bench_arena.tmp", 4 * 1024 * 1024 * 1024);

    println!("1) Physical Single-Request Latency Floor (QD=1, F_NOCACHE, 16KB-aligned):");
    bench_qd1_latency(&arena, 16 * 1024, 300);        // 16 KiB PLE N-gram page
    bench_qd1_latency(&arena, 50 * 16 * 1024, 150);   // 800 KiB (~IQ2_XXS expert)
    bench_qd1_latency(&arena, 76 * 16 * 1024, 150);   // 1,216 KiB (~IQ3_XXS expert)

    println!("\n2) Layer-2 PLE 20.5B N-gram Random 16 KiB Lookup Burst (K=4 tokens):");
    for &thr in &[1, 4, 8, 12, 16] {
        bench_parallel_burst(&arena, "PLE Cold (64 x 16 KiB)", 16 * 1024, 64, thr, 15);
    }
    for &thr in &[8, 12] {
        bench_parallel_burst(&arena, "PLE Warm 62% Cache (24 x 16 KiB)", 16 * 1024, 24, thr, 15);
    }

    println!("\n3A) Cold Verify Pass (180 Missed Experts across 40 Layers) — IQ2_XXS (800 KiB/exp):");
    for &thr in &[1, 4, 8, 12, 16] {
        bench_parallel_burst(&arena, "Verify Cold 180 exp @ 800 KiB", 50 * 16 * 1024, 180, thr, 7);
    }

    println!("\n3B) Cold Verify Pass (180 Missed Experts across 40 Layers) — IQ3_XXS (1216 KiB/exp):");
    for &thr in &[1, 4, 8, 12, 16] {
        bench_parallel_burst(&arena, "Verify Cold 180 exp @ 1216 KiB", 76 * 16 * 1024, 180, thr, 7);
    }

    println!("\n3C) Warm Domain Cache Verify Pass (65 Missed Experts, ~75% RAM Hit):");
    for &thr in &[8, 12, 16] {
        bench_parallel_burst(&arena, "Verify Warm 65 exp @ 800 KiB", 50 * 16 * 1024, 65, thr, 10);
        bench_parallel_burst(&arena, "Verify Warm 65 exp @ 1216 KiB", 76 * 16 * 1024, 65, thr, 10);
    }

    println!("\n4) Layer-Major Sequential Prefill (312 MB = 256 Experts x 1.22 MB Slab):");
    for &thr in &[1, 2, 4, 8] {
        bench_sequential_prefill(&arena, 312 * 1024 * 1024, 4 * 1024 * 1024, thr);
    }
}
