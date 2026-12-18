#![allow(clippy::too_many_arguments, dead_code)]

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::*;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread;

use crate::gguf::GgmlType;

/// Exact GGML non-linear K-means 4-bit lookup table for `IQ4_NL` and `IQ4_XS`.
pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Fast IEEE-754 FP16 -> FP32 conversion (table-cached 64K LUT = 256 KiB in L2 cache, 1-cycle lookup).
struct PersistentNeonPool {
    gen: AtomicU64,
    num_jobs: AtomicUsize,
    func_ptr: AtomicUsize,
    ctx_ptr: AtomicUsize,
    next_job: AtomicUsize,
    arrived_workers: AtomicUsize,
    sleeping: AtomicBool,
    park_lock: Mutex<u64>,
    cv_wake: Condvar,
    num_threads: usize,
}

static NEON_POOL: OnceLock<Arc<PersistentNeonPool>> = OnceLock::new();
static DETECTED_P_CORES: OnceLock<usize> = OnceLock::new();
static DETECTED_IO_CONC: OnceLock<usize> = OnceLock::new();

/// Auto-detected Apple Silicon Performance-Core count (`4` on M1/M2/M3 Base, `6` on M3 Pro, `8–12` on Pro/Max, `16` cap).
pub fn neon_p_cores() -> usize {
    *DETECTED_P_CORES.get_or_init(|| {
        let (_mem, p_cores, _e_cores, _logical) = crate::metal_backend::host_hw_profile();
        p_cores.clamp(2, 16)
    })
}

/// Auto-detected blocking NVMe I/O concurrency (`logical_cpus` clamped `[4..=16]`, caller + workers).
pub fn io_pool_concurrency() -> usize {
    *DETECTED_IO_CONC.get_or_init(|| {
        let (_mem, _p_cores, _e_cores, logical) = crate::metal_backend::host_hw_profile();
        logical.clamp(4, 16)
    })
}

fn global_neon_pool() -> &'static Arc<PersistentNeonPool> {
    NEON_POOL.get_or_init(|| {
        // Match detected Apple Silicon Performance Core count so NEON barriers never stall on narrow E-cores!
        let num_threads = neon_p_cores();
        let pool = Arc::new(PersistentNeonPool {
            gen: AtomicU64::new(0),
            num_jobs: AtomicUsize::new(0),
            func_ptr: AtomicUsize::new(0),
            ctx_ptr: AtomicUsize::new(0),
            next_job: AtomicUsize::new(0),
            arrived_workers: AtomicUsize::new(0),
            sleeping: AtomicBool::new(false),
            park_lock: Mutex::new(0),
            cv_wake: Condvar::new(),
            num_threads,
        });
        for _ in 1..num_threads {
            let p = Arc::clone(&pool);
            thread::spawn(move || {
                extern "C" {
                    fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32)
                        -> i32;
                }
                unsafe {
                    pthread_set_qos_class_self_np(0x21, 0); // QOS_CLASS_USER_INTERACTIVE
                }
                let mut seen_gen = 0u64;
                loop {
                    // Short lock-free spin (~35 µs) for back-to-back SIMD compute bursts, then park on the
                    // OS Condvar. (Previously 300,000 spins ≈ 3–5 ms of 100% P-core burn per wakeup, which
                    // never drained when blocking NVMe reads re-woke the pool every few ms -> 320% CPU.)
                    let mut spins = 0u32;
                    let cur_gen = loop {
                        let g = p.gen.load(Ordering::Acquire);
                        if g != seen_gen {
                            break g;
                        }
                        spins += 1;
                        if spins < NEON_POOL_SPIN_LIMIT {
                            core::hint::spin_loop();
                        } else {
                            p.sleeping.store(true, Ordering::Release);
                            let mut guard = p.park_lock.lock().unwrap();
                            let g2 = p.gen.load(Ordering::Acquire);
                            if g2 != seen_gen {
                                break g2;
                            }
                            guard = p.cv_wake.wait(guard).unwrap();
                            drop(guard);
                            spins = 0;
                        }
                    };
                    seen_gen = cur_gen;
                    let n_jobs = p.num_jobs.load(Ordering::Relaxed);
                    let f_ptr = p.func_ptr.load(Ordering::Relaxed);
                    let c_ptr = p.ctx_ptr.load(Ordering::Relaxed);
                    let func: unsafe fn(usize, usize) = unsafe { core::mem::transmute(f_ptr) };
                    loop {
                        let j = p.next_job.fetch_add(1, Ordering::Relaxed);
                        if j >= n_jobs {
                            break;
                        }
                        unsafe { func(c_ptr, j) };
                    }
                    p.arrived_workers.fetch_add(1, Ordering::AcqRel);
                }
            });
        }
        pool
    })
}

const NEON_POOL_SPIN_LIMIT: u32 = 4_096;

// ============================================================================
// Blocking I/O pool: Condvar-only (0 spin-loops) workers for `pread(F_NOCACHE)`.
// Runs at `QOS_CLASS_USER_INITIATED` (0x19) so the scheduler prefers E-cores and
// waiting threads cost 0% CPU while NVMe DMA is in flight.
// ============================================================================
struct IoPoolState {
    func_ptr: usize,
    ctx_ptr: usize,
    num_jobs: usize,
    next_job: usize,
    done_jobs: usize,
    active_workers: usize,
    worker_cap: usize,
    panicked: bool,
}

struct BlockingIoPool {
    state: Mutex<IoPoolState>,
    cv_work: Condvar,
    cv_done: Condvar,
    caller_lock: Mutex<()>,
    num_workers: usize,
}

static IO_POOL: OnceLock<Arc<BlockingIoPool>> = OnceLock::new();

fn global_io_pool() -> &'static Arc<BlockingIoPool> {
    IO_POOL.get_or_init(|| {
        let num_workers = io_pool_concurrency().saturating_sub(1).max(3);
        let pool = Arc::new(BlockingIoPool {
            state: Mutex::new(IoPoolState {
                func_ptr: 0,
                ctx_ptr: 0,
                num_jobs: 0,
                next_job: 0,
                done_jobs: 0,
                active_workers: 0,
                worker_cap: num_workers,
                panicked: false,
            }),
            cv_work: Condvar::new(),
            cv_done: Condvar::new(),
            caller_lock: Mutex::new(()),
            num_workers,
        });
        for _ in 0..num_workers {
            let p = Arc::clone(&pool);
            thread::Builder::new()
                .name("qwen4-nvme-io".into())
                .spawn(move || {
                    extern "C" {
                        fn pthread_set_qos_class_self_np(
                            qos_class: u32,
                            relative_priority: i32,
                        ) -> i32;
                    }
                    unsafe {
                        pthread_set_qos_class_self_np(0x19, 0); // QOS_CLASS_USER_INITIATED
                    }
                    let mut st = p.state.lock().unwrap();
                    loop {
                        while st.func_ptr == 0
                            || st.next_job >= st.num_jobs
                            || st.active_workers >= st.worker_cap
                        {
                            st = p.cv_work.wait(st).unwrap();
                        }
                        st.active_workers += 1;
                        let j = st.next_job;
                        st.next_job += 1;
                        let f_ptr = st.func_ptr;
                        let c_ptr = st.ctx_ptr;
                        drop(st);
                        let func: unsafe fn(usize, usize) = unsafe { core::mem::transmute(f_ptr) };
                        let ok =
                            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
                                func(c_ptr, j)
                            }))
                            .is_ok();
                        st = p.state.lock().unwrap();
                        st.active_workers = st.active_workers.saturating_sub(1);
                        if !ok {
                            st.panicked = true;
                        }
                        st.done_jobs += 1;
                        if st.done_jobs >= st.num_jobs {
                            p.cv_done.notify_all();
                        }
                    }
                })
                .expect("failed to spawn qwen4-nvme-io worker");
        }
        pool
    })
}

/// Parallel-for for BLOCKING work (NVMe `pread`, file I/O) with an explicit `max_concurrency`
/// cap (caller + up to `max_concurrency - 1` workers). Workers sleep on Condvars with 0% idle CPU.
pub fn io_parallel_for_capped<F: Fn(usize) + Sync>(
    num_jobs: usize,
    max_concurrency: usize,
    body: F,
) {
    if num_jobs == 0 {
        return;
    }
    if num_jobs == 1 || max_concurrency <= 1 {
        for j in 0..num_jobs {
            body(j);
        }
        return;
    }
    unsafe fn trampoline<F: Fn(usize) + Sync>(ctx: usize, job_idx: usize) {
        let f = &*(ctx as *const F);
        f(job_idx);
    }
    let pool = global_io_pool();
    let _caller = pool.caller_lock.lock().unwrap();
    let eff_worker_cap = max_concurrency.saturating_sub(1).min(pool.num_workers);
    {
        let mut st = pool.state.lock().unwrap();
        st.func_ptr = trampoline::<F> as *const () as usize;
        st.ctx_ptr = (&body as *const F) as usize;
        st.num_jobs = num_jobs;
        st.next_job = 0;
        st.done_jobs = 0;
        st.worker_cap = eff_worker_cap;
        st.panicked = false;
        for _ in 0..(num_jobs - 1).min(eff_worker_cap) {
            pool.cv_work.notify_one();
        }
    }
    // The caller also works on jobs instead of idling.
    loop {
        let j = {
            let mut st = pool.state.lock().unwrap();
            if st.next_job >= st.num_jobs {
                break;
            }
            let j = st.next_job;
            st.next_job += 1;
            j
        };
        let ok = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| body(j))).is_ok();
        let mut st = pool.state.lock().unwrap();
        if !ok {
            st.panicked = true;
        }
        st.done_jobs += 1;
    }
    let mut st = pool.state.lock().unwrap();
    while st.done_jobs < st.num_jobs {
        st = pool.cv_done.wait(st).unwrap();
    }
    let panicked = st.panicked;
    st.func_ptr = 0;
    st.ctx_ptr = 0;
    st.num_jobs = 0;
    st.next_job = 0;
    st.worker_cap = pool.num_workers;
    drop(st);
    if panicked {
        panic!("io_parallel_for_capped: a blocking I/O job panicked");
    }
}

/// Parallel-for for BLOCKING work (NVMe `pread`, file I/O) using full detected hardware concurrency.
pub fn io_parallel_for<F: Fn(usize) + Sync>(num_jobs: usize, body: F) {
    io_parallel_for_capped(num_jobs, usize::MAX, body);
}

/// Lock-free barrier parallel-for across the M3 Pro P-cores — for CPU-bound SIMD work ONLY
/// (use `io_parallel_for` for anything that blocks in the kernel).
pub fn neon_parallel_for<F: Fn(usize) + Sync>(num_jobs: usize, body: F) {
    if num_jobs <= 1 {
        if num_jobs == 1 {
            body(0);
        }
        return;
    }
    unsafe fn trampoline<F: Fn(usize) + Sync>(ctx: usize, job_idx: usize) {
        let f = &*(ctx as *const F);
        f(job_idx);
    }
    let pool = global_neon_pool();
    pool.next_job.store(0, Ordering::Relaxed);
    pool.arrived_workers.store(0, Ordering::Relaxed);
    pool.num_jobs.store(num_jobs, Ordering::Relaxed);
    pool.func_ptr
        .store(trampoline::<F> as *const () as usize, Ordering::Relaxed);
    pool.ctx_ptr
        .store((&body as *const F) as usize, Ordering::Relaxed);
    pool.gen.fetch_add(1, Ordering::Release);

    if pool.sleeping.swap(false, Ordering::AcqRel) {
        let _g = pool.park_lock.lock().unwrap();
        pool.cv_wake.notify_all();
    }

    loop {
        let j = pool.next_job.fetch_add(1, Ordering::Relaxed);
        if j >= num_jobs {
            break;
        }
        body(j);
    }
    pool.arrived_workers.fetch_add(1, Ordering::AcqRel);
    while pool.arrived_workers.load(Ordering::Acquire) < pool.num_threads {
        core::hint::spin_loop();
    }
}

/// Hardware 1-cycle Apple Silicon ARM64 `fcvt s, h` FP16 -> FP32 conversion (zero 256 KiB LUT L1D cache pollution!).
#[inline(always)]
pub fn f16_to_f32(bits: u16) -> f32 {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let tmp: f32;
        let out: f32;
        core::arch::asm!(
            "fmov {t:s}, {w:w}",
            "fcvt {o:s}, {t:h}",
            w = in(reg) bits as u32,
            t = out(vreg) tmp,
            o = lateout(vreg) out,
            options(pure, nomem, nostack),
        );
        let _ = tmp;
        out
    }
}

#[inline(always)]
pub fn f32_to_f16(val: f32) -> u16 {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: `fcvt h, s` + `fmov w, s` are pure register-only ARM64 instructions with no memory access.
    unsafe {
        let tmp: f32;
        let out: u32;
        core::arch::asm!(
            "fcvt {t:h}, {v:s}",
            "fmov {o:w}, {t:s}",
            v = in(vreg) val,
            t = out(vreg) tmp,
            o = lateout(reg) out,
            options(pure, nomem, nostack),
        );
        let _ = tmp;
        out as u16
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let bits = val.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
        let mant = bits & 0x007F_FFFF;
        if exp <= 0 {
            sign
        } else if exp >= 31 {
            sign | 0x7C00
        } else {
            sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
        }
    }
}

#[inline(always)]
pub fn read_f16_le(bytes: &[u8], off: usize) -> f32 {
    let bits = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
    f16_to_f32(bits)
}

#[inline(always)]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// On-the-fly quantized activation block (`32 × i8` + scale + sum for asymmetric `Q4_K`/`Q5_K` min correction).
#[derive(Clone, Copy)]
#[repr(C, align(16))]
pub struct ActQ8Block {
    pub qs: [i8; 32],
    pub d: f32,
    pub sum_q: i32,
}

/// Quantizes an `f32` activation slice (length multiple of 32) into `ActQ8Block`s using ARM64 NEON.
pub fn quantize_row_q8(x: &[f32], out: &mut [ActQ8Block]) {
    assert_eq!(x.len() % 32, 0);
    let nb = x.len() / 32;
    assert!(out.len() >= nb);

    #[cfg(target_arch = "aarch64")]
    unsafe {
        for b in 0..nb {
            let xp = x.as_ptr().add(b * 32);
            let mut vmax0 = vabsq_f32(vld1q_f32(xp));
            let mut vmax1 = vabsq_f32(vld1q_f32(xp.add(4)));
            for k in (8..32).step_by(8) {
                vmax0 = vmaxq_f32(vmax0, vabsq_f32(vld1q_f32(xp.add(k))));
                vmax1 = vmaxq_f32(vmax1, vabsq_f32(vld1q_f32(xp.add(k + 4))));
            }
            let amax = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
            if amax < 1e-30 {
                out[b] = ActQ8Block {
                    qs: [0i8; 32],
                    d: 0.0,
                    sum_q: 0,
                };
                continue;
            }
            let d = amax / 127.0;
            let id = vdupq_n_f32(127.0 / amax);
            let mut qs = [0i8; 32];
            let mut isum: i32 = 0;
            for k in (0..32).step_by(16) {
                let f0 = vmulq_f32(vld1q_f32(xp.add(k)), id);
                let f1 = vmulq_f32(vld1q_f32(xp.add(k + 4)), id);
                let f2 = vmulq_f32(vld1q_f32(xp.add(k + 8)), id);
                let f3 = vmulq_f32(vld1q_f32(xp.add(k + 12)), id);

                let i0 = vcvtnq_s32_f32(f0);
                let i1 = vcvtnq_s32_f32(f1);
                let i2 = vcvtnq_s32_f32(f2);
                let i3 = vcvtnq_s32_f32(f3);

                isum += vaddvq_s32(vaddq_s32(vaddq_s32(i0, i1), vaddq_s32(i2, i3)));

                let s16_0 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
                let s16_1 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
                let s8 = vcombine_s8(vqmovn_s16(s16_0), vqmovn_s16(s16_1));
                vst1q_s8(qs.as_mut_ptr().add(k), s8);
            }
            out[b] = ActQ8Block { qs, d, sum_q: isum };
        }
    }
}

/// Hardware ARMv8.2+ `sdot v.4s, v.16b, v.16b` instruction on stable Rust!
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub unsafe fn neon_sdotq_s32(mut acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    core::arch::asm!(
        "sdot {acc:v}.4s, {a:v}.16b, {b:v}.16b",
        acc = inout(vreg) acc,
        a = in(vreg) a,
        b = in(vreg) b,
        options(pure, nomem, nostack),
    );
    acc
}

/// Hardware ARMv8.2+ `SDOT` dot product of two 32-element `i8` vectors in 2 instructions.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub unsafe fn neon_sdot_32(w_ptr: *const i8, x_ptr: *const i8) -> i32 {
    let w0 = vld1q_s8(w_ptr);
    let w1 = vld1q_s8(w_ptr.add(16));
    let x0 = vld1q_s8(x_ptr);
    let x1 = vld1q_s8(x_ptr.add(16));
    let acc0 = neon_sdotq_s32(vdupq_n_s32(0), w0, x0);
    let acc1 = neon_sdotq_s32(acc0, w1, x1);
    vaddvq_s32(acc1)
}

#[inline]
pub fn dot_f32_neon(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let n = a.len();
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut acc2 = vdupq_n_f32(0.0);
        let mut acc3 = vdupq_n_f32(0.0);
        let mut i = 0;
        while i + 16 <= n {
            acc0 = vfmaq_f32(acc0, vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i)));
            acc1 = vfmaq_f32(acc1, vld1q_f32(ap.add(i + 4)), vld1q_f32(bp.add(i + 4)));
            acc2 = vfmaq_f32(acc2, vld1q_f32(ap.add(i + 8)), vld1q_f32(bp.add(i + 8)));
            acc3 = vfmaq_f32(acc3, vld1q_f32(ap.add(i + 12)), vld1q_f32(bp.add(i + 12)));
            i += 16;
        }
        let mut sum = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
        while i < n {
            sum += *ap.add(i) * *bp.add(i);
            i += 1;
        }
        sum
    }
}

#[inline]
pub fn dot_bf16_f32_neon(w_bf16_bytes: &[u8], x: &[f32]) -> f32 {
    let n = x.len();
    debug_assert_eq!(w_bf16_bytes.len(), n * 2);
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let wp = w_bf16_bytes.as_ptr() as *const u16;
        let xp = x.as_ptr();
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut i = 0;
        while i + 8 <= n {
            let b16 = vld1q_u16(wp.add(i));
            let lo_u32 = vshll_n_u16(vget_low_u16(b16), 16);
            let hi_u32 = vshll_high_n_u16(b16, 16);
            acc0 = vfmaq_f32(acc0, vreinterpretq_f32_u32(lo_u32), vld1q_f32(xp.add(i)));
            acc1 = vfmaq_f32(
                acc1,
                vreinterpretq_f32_u32(hi_u32),
                vld1q_f32(xp.add(i + 4)),
            );
            i += 8;
        }
        let mut sum = vaddvq_f32(vaddq_f32(acc0, acc1));
        while i < n {
            sum += bf16_to_f32(*wp.add(i)) * *xp.add(i);
            i += 1;
        }
        sum
    }
}

#[inline]
pub fn axpy_f32_neon(y: &mut [f32], alpha: f32, x: &[f32]) {
    debug_assert_eq!(y.len(), x.len());
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let n = y.len();
        let yp = y.as_mut_ptr();
        let xp = x.as_ptr();
        let va = vdupq_n_f32(alpha);
        let mut i = 0;
        while i + 16 <= n {
            vst1q_f32(
                yp.add(i),
                vfmaq_f32(vld1q_f32(yp.add(i)), vld1q_f32(xp.add(i)), va),
            );
            vst1q_f32(
                yp.add(i + 4),
                vfmaq_f32(vld1q_f32(yp.add(i + 4)), vld1q_f32(xp.add(i + 4)), va),
            );
            vst1q_f32(
                yp.add(i + 8),
                vfmaq_f32(vld1q_f32(yp.add(i + 8)), vld1q_f32(xp.add(i + 8)), va),
            );
            vst1q_f32(
                yp.add(i + 12),
                vfmaq_f32(vld1q_f32(yp.add(i + 12)), vld1q_f32(xp.add(i + 12)), va),
            );
            i += 16;
        }
        while i < n {
            *yp.add(i) += alpha * *xp.add(i);
            i += 1;
        }
    }
}

pub fn rmsnorm_f32_neon(out: &mut [f32], x: &[f32], weight: &[f32], eps: f32) {
    let n = x.len();
    let ss = dot_f32_neon(x, x) / (n as f32);
    let inv_rms = 1.0 / (ss + eps).sqrt();
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let vs = vdupq_n_f32(inv_rms);
        let mut i = 0;
        while i + 8 <= n {
            let x0 = vmulq_f32(vld1q_f32(x.as_ptr().add(i)), vs);
            let x1 = vmulq_f32(vld1q_f32(x.as_ptr().add(i + 4)), vs);
            vst1q_f32(
                out.as_mut_ptr().add(i),
                vmulq_f32(x0, vld1q_f32(weight.as_ptr().add(i))),
            );
            vst1q_f32(
                out.as_mut_ptr().add(i + 4),
                vmulq_f32(x1, vld1q_f32(weight.as_ptr().add(i + 4))),
            );
            i += 8;
        }
        while i < n {
            out[i] = x[i] * inv_rms * weight[i];
            i += 1;
        }
    }
}

#[inline]
pub fn silu_mul_neon(gate: &mut [f32], up: &[f32]) {
    for (g, &u) in gate.iter_mut().zip(up.iter()) {
        let val = *g;
        *g = (val / (1.0 + (-val).exp())) * u;
    }
}

pub fn softmax_inplace(logits: &mut [f32]) {
    let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in logits.iter_mut() {
        *v = (*v - max_v).exp();
        sum += *v;
    }
    let inv = 1.0 / sum.max(1e-20);
    for v in logits.iter_mut() {
        *v *= inv;
    }
}

/// `Q8_0` row (`34 B / 32 weights`) × `ActQ8Block` using ARM64 NEON `SDOT`.
#[inline]
pub fn dot_q8_0_neon(row: &[u8], x_q8: &[ActQ8Block]) -> f32 {
    let nb = x_q8.len();
    debug_assert_eq!(row.len(), nb * 34);
    let mut sum = 0.0f32;
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let mut off = 0usize;
        for xb in x_q8.iter() {
            let d_w = read_f16_le(row, off);
            let isum = neon_sdot_32(row.as_ptr().add(off + 2) as *const i8, xb.qs.as_ptr());
            sum += (d_w * xb.d) * (isum as f32);
            off += 34;
        }
    }
    sum
}

/// `Q4_0` row (`18 B / 32 weights`: linear signed `(nibble - 8)`) × `ActQ8Block` using ARM64 NEON `SDOT`.
#[inline]
pub fn dot_q4_0_neon(row: &[u8], x_q8: &[ActQ8Block]) -> f32 {
    let nb = x_q8.len();
    debug_assert_eq!(row.len(), nb * 18);
    let mut sum = 0.0f32;
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let mask_lo = vdupq_n_u8(0x0F);
        let bias8 = vdupq_n_s8(8);
        let mut off = 0usize;
        for xb in x_q8.iter() {
            let d_w = read_f16_le(row, off);
            let packed = vld1q_u8(row.as_ptr().add(off + 2));
            let w_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(packed, mask_lo)), bias8);
            let w_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), bias8);
            let x0 = vld1q_s8(xb.qs.as_ptr());
            let x1 = vld1q_s8(xb.qs.as_ptr().add(16));
            let acc = neon_sdotq_s32(neon_sdotq_s32(vdupq_n_s32(0), w_lo, x0), w_hi, x1);
            sum += (d_w * xb.d) * (vaddvq_s32(acc) as f32);
            off += 18;
        }
    }
    sum
}

/// `IQ4_NL` row (`18 B / 32 weights`) × `ActQ8Block` using ARM64 NEON `vqtbl1q_s8` LUT + `SDOT`!
#[inline]
pub fn dot_iq4_nl_neon(row: &[u8], x_q8: &[ActQ8Block]) -> f32 {
    let nb = x_q8.len();
    debug_assert_eq!(row.len(), nb * 18);
    let mut sum = 0.0f32;
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let lut = vld1q_s8(KVALUES_IQ4NL.as_ptr());
        let mask_lo = vdupq_n_u8(0x0F);
        let mut off = 0usize;
        for xb in x_q8.iter() {
            let d_w = read_f16_le(row, off);
            let packed = vld1q_u8(row.as_ptr().add(off + 2));
            let w_lo = vqtbl1q_s8(lut, vandq_u8(packed, mask_lo));
            let w_hi = vqtbl1q_s8(lut, vshrq_n_u8(packed, 4));
            let x0 = vld1q_s8(xb.qs.as_ptr());
            let x1 = vld1q_s8(xb.qs.as_ptr().add(16));
            let acc = neon_sdotq_s32(neon_sdotq_s32(vdupq_n_s32(0), w_lo, x0), w_hi, x1);
            sum += (d_w * xb.d) * (vaddvq_s32(acc) as f32);
            off += 18;
        }
    }
    sum
}

/// Round-to-nearest-even `f32 -> BF16` (`u16` bits).
#[inline(always)]
pub fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7FFF + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

/// Universal exact CPU row dequantizer (`GGML -> f32`) supporting ALL embedding & PLE formats
/// (`F32`, `F16`, `BF16`, `Q4_0`, `Q5_0`, `Q8_0`, `IQ4_NL`, `IQ4_XS`, `Q4_K`, `Q5_K`, `Q6_K`).
pub fn dequant_row_f32(gtype: GgmlType, raw: &[u8], out: &mut [f32]) {
    let n = out.len();
    debug_assert_eq!(raw.len(), gtype.row_bytes(n));
    match gtype {
        GgmlType::F32 => {
            for i in 0..n {
                out[i] = f32::from_le_bytes([
                    raw[4 * i],
                    raw[4 * i + 1],
                    raw[4 * i + 2],
                    raw[4 * i + 3],
                ]);
            }
        }
        GgmlType::F16 => {
            for i in 0..n {
                out[i] = read_f16_le(raw, 2 * i);
            }
        }
        GgmlType::BF16 => {
            for i in 0..n {
                let bits = u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]);
                out[i] = f32::from_bits((bits as u32) << 16);
            }
        }
        GgmlType::Q2_0 => {
            let nb = n / 64;
            for b in 0..nb {
                let off = b * 18;
                let d = read_f16_le(raw, off);
                let dst = &mut out[b * 64..(b + 1) * 64];
                for j in 0..64 {
                    let byte = raw[off + 2 + (j >> 2)];
                    let q = ((byte >> ((j & 3) * 2)) & 0x03) as i32;
                    dst[j] = d * ((q - 1) as f32);
                }
            }
        }
        GgmlType::Q4_0 => {
            let nb = n / 32;
            for b in 0..nb {
                let off = b * 18;
                let d = read_f16_le(raw, off);
                let dst = &mut out[b * 32..(b + 1) * 32];
                for j in 0..16 {
                    let byte = raw[off + 2 + j];
                    dst[j] = d * (((byte & 0x0F) as i32 - 8) as f32);
                    dst[j + 16] = d * (((byte >> 4) as i32 - 8) as f32);
                }
            }
        }
        GgmlType::Q4_1 => {
            let nb = n / 32;
            for b in 0..nb {
                let off = b * 20;
                let d = read_f16_le(raw, off);
                let m = read_f16_le(raw, off + 2);
                let dst = &mut out[b * 32..(b + 1) * 32];
                for j in 0..16 {
                    let byte = raw[off + 4 + j];
                    dst[j] = d * ((byte & 0x0F) as f32) + m;
                    dst[j + 16] = d * ((byte >> 4) as f32) + m;
                }
            }
        }
        GgmlType::Q5_0 => {
            let nb = n / 32;
            for b in 0..nb {
                let off = b * 22;
                let d = read_f16_le(raw, off);
                let qh =
                    u32::from_le_bytes([raw[off + 2], raw[off + 3], raw[off + 4], raw[off + 5]]);
                let dst = &mut out[b * 32..(b + 1) * 32];
                for j in 0..16 {
                    let byte = raw[off + 6 + j];
                    let xh0 = (((qh >> j) & 1) << 4) as i32;
                    let xh1 = (((qh >> (j + 16)) & 1) << 4) as i32;
                    dst[j] = d * ((((byte & 0x0F) as i32) | xh0) - 16) as f32;
                    dst[j + 16] = d * ((((byte >> 4) as i32) | xh1) - 16) as f32;
                }
            }
        }
        GgmlType::Q8_0 => {
            let nb = n / 32;
            for b in 0..nb {
                let off = b * 34;
                let d = read_f16_le(raw, off);
                let dst = &mut out[b * 32..(b + 1) * 32];
                for j in 0..32 {
                    dst[j] = d * ((raw[off + 2 + j] as i8) as f32);
                }
            }
        }
        GgmlType::IQ4NL => {
            let nb = n / 32;
            for b in 0..nb {
                let off = b * 18;
                let d = read_f16_le(raw, off);
                let dst = &mut out[b * 32..(b + 1) * 32];
                for j in 0..16 {
                    let byte = raw[off + 2 + j];
                    dst[j] = d * (KVALUES_IQ4NL[(byte & 0x0F) as usize] as f32);
                    dst[j + 16] = d * (KVALUES_IQ4NL[(byte >> 4) as usize] as f32);
                }
            }
        }
        GgmlType::IQ4XS => {
            let nsb = n / 256;
            for sb in 0..nsb {
                let base = sb * 136;
                let d = read_f16_le(raw, base);
                let scales_h = u16::from_le_bytes([raw[base + 2], raw[base + 3]]);
                let scales_l = &raw[base + 4..base + 8];
                for ib in 0..8 {
                    let lo4 = (scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F;
                    let hi2 = ((scales_h >> (2 * ib)) & 0x03) as u8;
                    let dl = d * (((lo4 | (hi2 << 4)) as i32) - 32) as f32;
                    let dst = &mut out[sb * 256 + ib * 32..sb * 256 + (ib + 1) * 32];
                    for j in 0..16 {
                        let byte = raw[base + 8 + ib * 16 + j];
                        dst[j] = dl * (KVALUES_IQ4NL[(byte & 0x0F) as usize] as f32);
                        dst[j + 16] = dl * (KVALUES_IQ4NL[(byte >> 4) as usize] as f32);
                    }
                }
            }
        }
        GgmlType::Q2K => {
            let nsb = n / 256;
            for sb in 0..nsb {
                let base = sb * 84;
                let scales = &raw[base..base + 16];
                let qs = &raw[base + 16..base + 80];
                let d = read_f16_le(raw, base + 80);
                let dmin = read_f16_le(raw, base + 82);
                let mut is = 0usize;
                for h128 in 0..2 {
                    let q = &qs[h128 * 32..(h128 + 1) * 32];
                    for j in 0..4 {
                        let shift = j * 2;
                        let sc0 = scales[is];
                        is += 1;
                        let dl0 = d * ((sc0 & 0x0F) as f32);
                        let ml0 = dmin * ((sc0 >> 4) as f32);
                        let dst0 = &mut out
                            [sb * 256 + h128 * 128 + j * 32..sb * 256 + h128 * 128 + j * 32 + 16];
                        for l in 0..16 {
                            dst0[l] = dl0 * (((q[l] >> shift) & 3) as f32) - ml0;
                        }
                        let sc1 = scales[is];
                        is += 1;
                        let dl1 = d * ((sc1 & 0x0F) as f32);
                        let ml1 = dmin * ((sc1 >> 4) as f32);
                        let dst1 = &mut out[sb * 256 + h128 * 128 + j * 32 + 16
                            ..sb * 256 + h128 * 128 + j * 32 + 32];
                        for l in 0..16 {
                            dst1[l] = dl1 * (((q[l + 16] >> shift) & 3) as f32) - ml1;
                        }
                    }
                }
            }
        }
        GgmlType::Q3K => {
            let nsb = n / 256;
            for sb in 0..nsb {
                let base = sb * 110;
                let hm = &raw[base..base + 32];
                let qs = &raw[base + 32..base + 96];
                let sc_raw = &raw[base + 96..base + 108];
                let d_all = read_f16_le(raw, base + 108);
                let mut is = 0usize;
                let mut m: u8 = 1;
                for h128 in 0..2 {
                    let q = &qs[h128 * 32..(h128 + 1) * 32];
                    for j in 0..4 {
                        let shift = j * 2;
                        for half16 in 0..2 {
                            let low4 = if is < 8 {
                                sc_raw[is] & 0x0F
                            } else {
                                (sc_raw[is - 8] >> 4) & 0x0F
                            };
                            let hi2 = (sc_raw[8 + (is & 3)] >> (2 * (is >> 2))) & 0x03;
                            let dl = d_all * (((low4 | (hi2 << 4)) as i32) - 32) as f32;
                            is += 1;
                            let dst = &mut out[sb * 256 + h128 * 128 + j * 32 + half16 * 16
                                ..sb * 256 + h128 * 128 + j * 32 + (half16 + 1) * 16];
                            for l in 0..16 {
                                let idx = l + half16 * 16;
                                let qv = (((q[idx] >> shift) & 3) as i32)
                                    - if (hm[idx] & m) != 0 { 0 } else { 4 };
                                dst[l] = dl * (qv as f32);
                            }
                        }
                        m = m.wrapping_shl(1);
                    }
                }
            }
        }
        GgmlType::Q4K => {
            let nsb = n / 256;
            for sb in 0..nsb {
                let base = sb * 144;
                let d = read_f16_le(raw, base);
                let dmin = read_f16_le(raw, base + 2);
                let sc = &raw[base + 4..base + 16];
                let qs = &raw[base + 16..base + 144];
                for chunk in 0..4 {
                    let (sc0, m0) = get_scale_min_k4(chunk * 2, sc);
                    let (sc1, m1) = get_scale_min_k4(chunk * 2 + 1, sc);
                    let dl0 = d * (sc0 as f32);
                    let ml0 = dmin * (m0 as f32);
                    let dl1 = d * (sc1 as f32);
                    let ml1 = dmin * (m1 as f32);
                    let dst = &mut out[sb * 256 + chunk * 64..sb * 256 + (chunk + 1) * 64];
                    for j in 0..32 {
                        let byte = qs[chunk * 32 + j];
                        dst[j] = dl0 * ((byte & 0x0F) as f32) - ml0;
                        dst[j + 32] = dl1 * ((byte >> 4) as f32) - ml1;
                    }
                }
            }
        }
        GgmlType::Q5K => {
            let nsb = n / 256;
            for sb in 0..nsb {
                let base = sb * 176;
                let d = read_f16_le(raw, base);
                let dmin = read_f16_le(raw, base + 2);
                let sc = &raw[base + 4..base + 16];
                let qh = &raw[base + 16..base + 48];
                let qs = &raw[base + 48..base + 176];
                for chunk in 0..4 {
                    let (sc0, m0) = get_scale_min_k4(chunk * 2, sc);
                    let (sc1, m1) = get_scale_min_k4(chunk * 2 + 1, sc);
                    let dl0 = d * (sc0 as f32);
                    let ml0 = dmin * (m0 as f32);
                    let dl1 = d * (sc1 as f32);
                    let ml1 = dmin * (m1 as f32);
                    let u0 = 1u8 << (chunk * 2);
                    let u1 = 1u8 << (chunk * 2 + 1);
                    let dst = &mut out[sb * 256 + chunk * 64..sb * 256 + (chunk + 1) * 64];
                    for j in 0..32 {
                        let byte = qs[chunk * 32 + j];
                        let h = qh[j];
                        let q0 = (byte & 0x0F) + if (h & u0) != 0 { 16 } else { 0 };
                        let q1 = (byte >> 4) + if (h & u1) != 0 { 16 } else { 0 };
                        dst[j] = dl0 * (q0 as f32) - ml0;
                        dst[j + 32] = dl1 * (q1 as f32) - ml1;
                    }
                }
            }
        }
        GgmlType::Q6K => {
            let nsb = n / 256;
            for sb in 0..nsb {
                let base = sb * 210;
                let ql = &raw[base..base + 128];
                let qh = &raw[base + 128..base + 192];
                let scales = &raw[base + 192..base + 208];
                let d = read_f16_le(raw, base + 208);
                for h128 in 0..2 {
                    let ql_h = &ql[h128 * 64..(h128 + 1) * 64];
                    let qh_h = &qh[h128 * 32..(h128 + 1) * 32];
                    let sc_h = &scales[h128 * 8..(h128 + 1) * 8];
                    let dst = &mut out[sb * 256 + h128 * 128..sb * 256 + (h128 + 1) * 128];
                    for l in 0..32 {
                        let is = l / 16;
                        let qh_b = qh_h[l];
                        let q1 = (((ql_h[l] & 0x0F) | (((qh_b >> 0) & 3) << 4)) as i32) - 32;
                        let q2 = (((ql_h[l + 32] & 0x0F) | (((qh_b >> 2) & 3) << 4)) as i32) - 32;
                        let q3 = (((ql_h[l] >> 4) | (((qh_b >> 4) & 3) << 4)) as i32) - 32;
                        let q4 = (((ql_h[l + 32] >> 4) | (((qh_b >> 6) & 3) << 4)) as i32) - 32;
                        dst[l] = d * ((sc_h[is] as i8) as f32) * (q1 as f32);
                        dst[l + 32] = d * ((sc_h[is + 2] as i8) as f32) * (q2 as f32);
                        dst[l + 64] = d * ((sc_h[is + 4] as i8) as f32) * (q3 as f32);
                        dst[l + 96] = d * ((sc_h[is + 6] as i8) as f32) * (q4 as f32);
                    }
                }
            }
        }
        other => panic!("dequant_row_f32: unsupported GgmlType {:?}", other),
    }
}

/// Dequantize a single `128-dim` `IQ4_NL` row (`4 × 18 = 72 bytes`) directly to `f32` (for Layer-1 PLE N-gram gather!).
#[inline]
pub fn dequant_iq4_nl_row128_neon(row72: &[u8], out128: &mut [f32]) {
    debug_assert_eq!(row72.len(), 72);
    debug_assert_eq!(out128.len(), 128);
    for b in 0..4 {
        let off = b * 18;
        let d = read_f16_le(row72, off);
        let dst = &mut out128[b * 32..(b + 1) * 32];
        for j in 0..16 {
            let byte = row72[off + 2 + j];
            dst[j] = d * (KVALUES_IQ4NL[(byte & 0x0F) as usize] as f32);
            dst[j + 16] = d * (KVALUES_IQ4NL[(byte >> 4) as usize] as f32);
        }
    }
}

/// `IQ4_XS` row (`136 B / 256 weights`) × `ActQ8Block` using NEON `vqtbl1q_s8` + `SDOT`.
#[inline]
pub fn dot_iq4_xs_neon(row: &[u8], x_q8: &[ActQ8Block]) -> f32 {
    let n_super = x_q8.len() / 8;
    debug_assert_eq!(row.len(), n_super * 136);
    let mut sum = 0.0f32;
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let lut = vld1q_s8(KVALUES_IQ4NL.as_ptr());
        let mask_lo = vdupq_n_u8(0x0F);
        for sb in 0..n_super {
            let base = sb * 136;
            let d = read_f16_le(row, base);
            let scales_h = u16::from_le_bytes([row[base + 2], row[base + 3]]);
            let scales_l = &row[base + 4..base + 8];
            for ib in 0..8 {
                let lo4 = (scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F;
                let hi2 = ((scales_h >> (2 * ib)) & 0x03) as u8;
                let ls = ((lo4 | (hi2 << 4)) as i32) - 32;
                let dl = d * (ls as f32);
                let qs_ptr = row.as_ptr().add(base + 8 + ib * 16);
                let packed = vld1q_u8(qs_ptr);
                let w_lo = vqtbl1q_s8(lut, vandq_u8(packed, mask_lo));
                let w_hi = vqtbl1q_s8(lut, vshrq_n_u8(packed, 4));
                let xb = &x_q8[sb * 8 + ib];
                let x0 = vld1q_s8(xb.qs.as_ptr());
                let x1 = vld1q_s8(xb.qs.as_ptr().add(16));
                let isum = vaddvq_s32(neon_sdotq_s32(
                    neon_sdotq_s32(vdupq_n_s32(0), w_lo, x0),
                    w_hi,
                    x1,
                ));
                sum += (dl * xb.d) * (isum as f32);
            }
        }
    }
    sum
}

#[inline(always)]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Bit-exact GGML `Q4_K` (`144 B / 256 weights`) × `ActQ8Block` using ARM64 NEON `SDOT`.
#[inline]
pub fn dot_q4_k_neon(row: &[u8], x_q8: &[ActQ8Block]) -> f32 {
    let n_super = x_q8.len() / 8;
    debug_assert_eq!(row.len(), n_super * 144);
    let mut sum = 0.0f32;
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let mask_lo = vdupq_n_u8(0x0F);
        for sb in 0..n_super {
            let base = sb * 144;
            let d = read_f16_le(row, base);
            let dmin = read_f16_le(row, base + 2);
            let sc_bytes = &row[base + 4..base + 16];
            let qs_base = row.as_ptr().add(base + 16);

            for chunk in 0..4 {
                let (sc0, m0) = get_scale_min_k4(chunk * 2, sc_bytes);
                let (sc1, m1) = get_scale_min_k4(chunk * 2 + 1, sc_bytes);
                let q_ptr = qs_base.add(chunk * 32);
                let q0 = vld1q_u8(q_ptr);
                let q1 = vld1q_u8(q_ptr.add(16));

                let w0_lo = vreinterpretq_s8_u8(vandq_u8(q0, mask_lo));
                let w0_hi = vreinterpretq_s8_u8(vandq_u8(q1, mask_lo));
                let w1_lo = vreinterpretq_s8_u8(vshrq_n_u8(q0, 4));
                let w1_hi = vreinterpretq_s8_u8(vshrq_n_u8(q1, 4));

                let xb0 = &x_q8[sb * 8 + chunk * 2];
                let xb1 = &x_q8[sb * 8 + chunk * 2 + 1];

                let dot0 = vaddvq_s32(neon_sdotq_s32(
                    neon_sdotq_s32(vdupq_n_s32(0), w0_lo, vld1q_s8(xb0.qs.as_ptr())),
                    w0_hi,
                    vld1q_s8(xb0.qs.as_ptr().add(16)),
                ));
                let dot1 = vaddvq_s32(neon_sdotq_s32(
                    neon_sdotq_s32(vdupq_n_s32(0), w1_lo, vld1q_s8(xb1.qs.as_ptr())),
                    w1_hi,
                    vld1q_s8(xb1.qs.as_ptr().add(16)),
                ));

                sum += xb0.d
                    * ((d * sc0 as f32) * (dot0 as f32) - (dmin * m0 as f32) * (xb0.sum_q as f32));
                sum += xb1.d
                    * ((d * sc1 as f32) * (dot1 as f32) - (dmin * m1 as f32) * (xb1.sum_q as f32));
            }
        }
    }
    sum
}

/// Bit-exact GGML `Q5_K` (`176 B / 256 weights`) × `ActQ8Block` using ARM64 NEON `SDOT`.
#[inline]
pub fn dot_q5_k_neon(row: &[u8], x_q8: &[ActQ8Block]) -> f32 {
    let n_super = x_q8.len() / 8;
    debug_assert_eq!(row.len(), n_super * 176);
    let mut sum = 0.0f32;
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let mask_lo = vdupq_n_u8(0x0F);
        let mask_b4 = vdupq_n_u8(0x10);
        for sb in 0..n_super {
            let base = sb * 176;
            let d = read_f16_le(row, base);
            let dmin = read_f16_le(row, base + 2);
            let sc_bytes = &row[base + 4..base + 16];
            let qh_ptr = row.as_ptr().add(base + 16);
            let ql_base = row.as_ptr().add(base + 48);

            let qh0 = vld1q_u8(qh_ptr);
            let qh1 = vld1q_u8(qh_ptr.add(16));

            for chunk in 0..4 {
                let (sc0, m0) = get_scale_min_k4(chunk * 2, sc_bytes);
                let (sc1, m1) = get_scale_min_k4(chunk * 2 + 1, sc_bytes);
                let q_ptr = ql_base.add(chunk * 32);
                let q0 = vld1q_u8(q_ptr);
                let q1 = vld1q_u8(q_ptr.add(16));

                // Extract 5th bit from qh at bit positions (chunk*2) and (chunk*2 + 1) shifted to bit 4 (0x10)
                let sh0 = (chunk * 2) as i32;
                let sh1 = sh0 + 1;
                let h0_0 = vandq_u8(vshlq_u8(qh0, vdupq_n_s8((4 - sh0) as i8)), mask_b4);
                let h0_1 = vandq_u8(vshlq_u8(qh1, vdupq_n_s8((4 - sh0) as i8)), mask_b4);
                let h1_0 = vandq_u8(vshlq_u8(qh0, vdupq_n_s8((4 - sh1) as i8)), mask_b4);
                let h1_1 = vandq_u8(vshlq_u8(qh1, vdupq_n_s8((4 - sh1) as i8)), mask_b4);

                let w0_lo = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q0, mask_lo), h0_0));
                let w0_hi = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q1, mask_lo), h0_1));
                let w1_lo = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q0, 4), h1_0));
                let w1_hi = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q1, 4), h1_1));

                let xb0 = &x_q8[sb * 8 + chunk * 2];
                let xb1 = &x_q8[sb * 8 + chunk * 2 + 1];

                let dot0 = vaddvq_s32(neon_sdotq_s32(
                    neon_sdotq_s32(vdupq_n_s32(0), w0_lo, vld1q_s8(xb0.qs.as_ptr())),
                    w0_hi,
                    vld1q_s8(xb0.qs.as_ptr().add(16)),
                ));
                let dot1 = vaddvq_s32(neon_sdotq_s32(
                    neon_sdotq_s32(vdupq_n_s32(0), w1_lo, vld1q_s8(xb1.qs.as_ptr())),
                    w1_hi,
                    vld1q_s8(xb1.qs.as_ptr().add(16)),
                ));

                sum += xb0.d
                    * ((d * sc0 as f32) * (dot0 as f32) - (dmin * m0 as f32) * (xb0.sum_q as f32));
                sum += xb1.d
                    * ((d * sc1 as f32) * (dot1 as f32) - (dmin * m1 as f32) * (xb1.sum_q as f32));
            }
        }
    }
    sum
}

/// Bit-exact GGML `Q6_K` (`210 B / 256 weights`) × `ActQ8Block` using ARM64 NEON `SDOT`.
#[inline]
pub fn dot_q6_k_neon(row: &[u8], x_q8: &[ActQ8Block]) -> f32 {
    let n_super = x_q8.len() / 8;
    debug_assert_eq!(row.len(), n_super * 210);
    let mut sum = 0.0f32;
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let mask_lo4 = vdupq_n_u8(0x0F);
        let mask_hi2 = vdupq_n_u8(0x30);
        let bias32 = vdupq_n_s8(32);

        for sb in 0..n_super {
            let base = sb * 210;
            let ql_base = row.as_ptr().add(base);
            let qh_base = row.as_ptr().add(base + 128);
            let sc_base = row.as_ptr().add(base + 192) as *const i8;
            let d = read_f16_le(row, base + 208);

            for half in 0..2 {
                let ql = ql_base.add(half * 64);
                let qh = qh_base.add(half * 32);
                let sc = sc_base.add(half * 8);
                let xb_base = sb * 8 + half * 4;

                for l in 0..2 {
                    let ql0 = vld1q_u8(ql.add(l * 16));
                    let ql32 = vld1q_u8(ql.add(32 + l * 16));
                    let qh0 = vld1q_u8(qh.add(l * 16));

                    let q1 = vsubq_s8(
                        vreinterpretq_s8_u8(vorrq_u8(
                            vandq_u8(ql0, mask_lo4),
                            vandq_u8(vshlq_n_u8(qh0, 4), mask_hi2),
                        )),
                        bias32,
                    );
                    let q2 = vsubq_s8(
                        vreinterpretq_s8_u8(vorrq_u8(
                            vandq_u8(ql32, mask_lo4),
                            vandq_u8(vshlq_n_u8(qh0, 2), mask_hi2),
                        )),
                        bias32,
                    );
                    let q3 = vsubq_s8(
                        vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0, 4), vandq_u8(qh0, mask_hi2))),
                        bias32,
                    );
                    let q4 = vsubq_s8(
                        vreinterpretq_s8_u8(vorrq_u8(
                            vshrq_n_u8(ql32, 4),
                            vandq_u8(vshrq_n_u8(qh0, 2), mask_hi2),
                        )),
                        bias32,
                    );

                    let d1 = vaddvq_s32(neon_sdotq_s32(
                        vdupq_n_s32(0),
                        q1,
                        vld1q_s8(x_q8[xb_base].qs.as_ptr().add(l * 16)),
                    ));
                    let d2 = vaddvq_s32(neon_sdotq_s32(
                        vdupq_n_s32(0),
                        q2,
                        vld1q_s8(x_q8[xb_base + 1].qs.as_ptr().add(l * 16)),
                    ));
                    let d3 = vaddvq_s32(neon_sdotq_s32(
                        vdupq_n_s32(0),
                        q3,
                        vld1q_s8(x_q8[xb_base + 2].qs.as_ptr().add(l * 16)),
                    ));
                    let d4 = vaddvq_s32(neon_sdotq_s32(
                        vdupq_n_s32(0),
                        q4,
                        vld1q_s8(x_q8[xb_base + 3].qs.as_ptr().add(l * 16)),
                    ));

                    sum += d
                        * (x_q8[xb_base].d * (*sc.add(l) as f32) * (d1 as f32)
                            + x_q8[xb_base + 1].d * (*sc.add(l + 2) as f32) * (d2 as f32)
                            + x_q8[xb_base + 2].d * (*sc.add(l + 4) as f32) * (d3 as f32)
                            + x_q8[xb_base + 3].d * (*sc.add(l + 6) as f32) * (d4 as f32));
                }
            }
        }
    }
    sum
}

extern "C" {
    pub fn ggml_exact_iq_dot4(
        ggml_type: u32,
        row_raw: *const u8,
        n_cols: i32,
        x0: *const f32,
        x1: *const f32,
        x2: *const f32,
        x3: *const f32,
        n_batch: i32,
        out_sums: *mut f32,
    );
}

/// Bit-exact GGML 1-token super-block dot product for `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`.
#[inline]
pub fn dot_iq_exact_1(gtype: GgmlType, row: &[u8], x_f32: &[f32]) -> f32 {
    let mut out = [0.0f32; 4];
    unsafe {
        ggml_exact_iq_dot4(
            gtype as u32,
            row.as_ptr(),
            x_f32.len() as i32,
            x_f32.as_ptr(),
            core::ptr::null(),
            core::ptr::null(),
            core::ptr::null(),
            1,
            out.as_mut_ptr(),
        );
    }
    out[0]
}

/// Unified single-row NEON quantized dot-product dispatcher for any `GgmlType`.
#[inline]
pub fn dot_quant_row_neon(
    gtype: GgmlType,
    row_bytes: &[u8],
    x_f32: &[f32],
    x_q8: &[ActQ8Block],
) -> f32 {
    match gtype {
        GgmlType::F32 => {
            let w_f32 = unsafe {
                core::slice::from_raw_parts(row_bytes.as_ptr() as *const f32, x_f32.len())
            };
            dot_f32_neon(w_f32, x_f32)
        }
        GgmlType::BF16 => dot_bf16_f32_neon(row_bytes, x_f32),
        GgmlType::Q8_0 => dot_q8_0_neon(row_bytes, x_q8),
        GgmlType::Q2_0 => dot_q2_0_neon(row_bytes, x_q8),
        GgmlType::Q4_0 => dot_q4_0_neon(row_bytes, x_q8),
        GgmlType::Q4_1 => {
            let mut sum = 0.0f32;
            for (b, xb) in x_q8.iter().enumerate() {
                let off = b * 20;
                let d = read_f16_le(row_bytes, off);
                let m = read_f16_le(row_bytes, off + 2);
                let mut dq = 0i32;
                let mut sx = 0i32;
                for j in 0..16 {
                    let byte = row_bytes[off + 4 + j];
                    let x0 = xb.qs[j] as i32;
                    let x1 = xb.qs[j + 16] as i32;
                    dq += ((byte & 0x0F) as i32) * x0 + ((byte >> 4) as i32) * x1;
                    sx += x0 + x1;
                }
                sum += xb.d * (d * (dq as f32) + m * (sx as f32));
            }
            sum
        }
        GgmlType::IQ4NL => dot_iq4_nl_neon(row_bytes, x_q8),
        GgmlType::IQ4XS => dot_iq4_xs_neon(row_bytes, x_q8),
        GgmlType::Q2K => dot_q2_k_neon(row_bytes, x_q8),
        GgmlType::Q3K => dot_q3_k_neon(row_bytes, x_q8),
        GgmlType::Q4K => dot_q4_k_neon(row_bytes, x_q8),
        GgmlType::Q5K => dot_q5_k_neon(row_bytes, x_q8),
        GgmlType::Q6K => dot_q6_k_neon(row_bytes, x_q8),
        GgmlType::IQ1S
        | GgmlType::IQ1M
        | GgmlType::IQ2XXS
        | GgmlType::IQ2XS
        | GgmlType::IQ2S
        | GgmlType::IQ3XXS
        | GgmlType::IQ3S => dot_iq_exact_1(gtype, row_bytes, x_f32),
        _ => 0.0,
    }
}

/// Single-thread or parallel NEON GEMV: `y[0..n_out] = W * x` where `W` has `n_out` rows of `n_in` columns.
pub fn gemv_quant_neon(
    gtype: GgmlType,
    w_bytes: &[u8],
    n_in: usize,
    n_out: usize,
    x_f32: &[f32],
    x_q8: &[ActQ8Block],
    y_out: &mut [f32],
) {
    let row_stride = gtype.row_bytes(n_in);
    debug_assert_eq!(w_bytes.len(), row_stride * n_out);
    debug_assert_eq!(y_out.len(), n_out);

    for (r, y_slot) in y_out.iter_mut().enumerate() {
        let row = &w_bytes[r * row_stride..(r + 1) * row_stride];
        *y_slot = dot_quant_row_neon(gtype, row, x_f32, x_q8);
    }
}

/// Multi-core NEON GEMV across M3 Pro P+E cores for large projections (e.g. `lm_head` `[2048 -> 248320]`).
pub fn gemv_quant_parallel_neon(
    gtype: GgmlType,
    w_bytes: &[u8],
    n_in: usize,
    n_out: usize,
    x_f32: &[f32],
    x_q8: &[ActQ8Block],
    y_out: &mut [f32],
    num_threads: usize,
) {
    if num_threads <= 1 || n_out < 1024 {
        gemv_quant_neon(gtype, w_bytes, n_in, n_out, x_f32, x_q8, y_out);
        return;
    }
    let row_stride = gtype.row_bytes(n_in);
    let target_tiles = (num_threads * 4).max(18);
    let rows_per_thr = ((n_out + target_tiles - 1) / target_tiles).max(16);
    let n_jobs = (n_out + rows_per_thr - 1) / rows_per_thr;
    let y_ptr = y_out.as_mut_ptr() as usize;
    neon_parallel_for(n_jobs, |cid| {
        let row_start = cid * rows_per_thr;
        let count = (n_out - row_start).min(rows_per_thr);
        let w_slice = &w_bytes[row_start * row_stride..(row_start + count) * row_stride];
        let y_chunk =
            unsafe { core::slice::from_raw_parts_mut((y_ptr as *mut f32).add(row_start), count) };
        gemv_quant_neon(gtype, w_slice, n_in, count, x_f32, x_q8, y_chunk);
    });
}

/// Register-Tiled 4-Token Fused NEON `SDOT` Kernel (`1` weight bit-unpack + `1` FP16 scale decode -> `4` `sdot.4s` token accumulators!):
/// Eliminates `75%` of bit-unpacking & `fcvt` scale instructions during `K = 4` Speculative Verify!
#[inline]
pub fn dot4_quant_row_neon(
    gtype: GgmlType,
    row: &[u8],
    x_f32: &[&[f32]; 4],
    x_q8: &[&[ActQ8Block]; 4],
) -> [f32; 4] {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        match gtype {
            GgmlType::Q8_0 => {
                let nb = x_q8[0].len();
                let mut sums = [0.0f32; 4];
                let mut off = 0usize;
                for b in 0..nb {
                    let d_w = read_f16_le(row, off);
                    let w0 = vld1q_s8(row.as_ptr().add(off + 2) as *const i8);
                    let w1 = vld1q_s8(row.as_ptr().add(off + 18) as *const i8);
                    for t in 0..4 {
                        let xb = &x_q8[t][b];
                        let acc = neon_sdotq_s32(
                            neon_sdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(xb.qs.as_ptr())),
                            w1,
                            vld1q_s8(xb.qs.as_ptr().add(16)),
                        );
                        sums[t] += (d_w * xb.d) * (vaddvq_s32(acc) as f32);
                    }
                    off += 34;
                }
                return sums;
            }
            GgmlType::Q4K => {
                let n_super = x_q8[0].len() / 8;
                let mut sums = [0.0f32; 4];
                let mask_lo = vdupq_n_u8(0x0F);
                for sb in 0..n_super {
                    let base = sb * 144;
                    let d = read_f16_le(row, base);
                    let dmin = read_f16_le(row, base + 2);
                    let sc_bytes = &row[base + 4..base + 16];
                    let qs_base = row.as_ptr().add(base + 16);
                    for chunk in 0..4 {
                        let (sc0, m0) = get_scale_min_k4(chunk * 2, sc_bytes);
                        let (sc1, m1) = get_scale_min_k4(chunk * 2 + 1, sc_bytes);
                        let d_sc0 = d * (sc0 as f32);
                        let dm0 = dmin * (m0 as f32);
                        let d_sc1 = d * (sc1 as f32);
                        let dm1 = dmin * (m1 as f32);

                        let q_ptr = qs_base.add(chunk * 32);
                        let q0 = vld1q_u8(q_ptr);
                        let q1 = vld1q_u8(q_ptr.add(16));
                        let w0_lo = vreinterpretq_s8_u8(vandq_u8(q0, mask_lo));
                        let w0_hi = vreinterpretq_s8_u8(vandq_u8(q1, mask_lo));
                        let w1_lo = vreinterpretq_s8_u8(vshrq_n_u8(q0, 4));
                        let w1_hi = vreinterpretq_s8_u8(vshrq_n_u8(q1, 4));

                        let b0_idx = sb * 8 + chunk * 2;
                        let b1_idx = b0_idx + 1;
                        for t in 0..4 {
                            let xb0 = &x_q8[t][b0_idx];
                            let xb1 = &x_q8[t][b1_idx];
                            let dot0 = vaddvq_s32(neon_sdotq_s32(
                                neon_sdotq_s32(vdupq_n_s32(0), w0_lo, vld1q_s8(xb0.qs.as_ptr())),
                                w0_hi,
                                vld1q_s8(xb0.qs.as_ptr().add(16)),
                            ));
                            let dot1 = vaddvq_s32(neon_sdotq_s32(
                                neon_sdotq_s32(vdupq_n_s32(0), w1_lo, vld1q_s8(xb1.qs.as_ptr())),
                                w1_hi,
                                vld1q_s8(xb1.qs.as_ptr().add(16)),
                            ));
                            sums[t] += xb0.d * (d_sc0 * (dot0 as f32) - dm0 * (xb0.sum_q as f32))
                                + xb1.d * (d_sc1 * (dot1 as f32) - dm1 * (xb1.sum_q as f32));
                        }
                    }
                }
                return sums;
            }
            GgmlType::Q5K => {
                let n_super = x_q8[0].len() / 8;
                let mut sums = [0.0f32; 4];
                let mask_lo = vdupq_n_u8(0x0F);
                let mask_b4 = vdupq_n_u8(0x10);
                for sb in 0..n_super {
                    let base = sb * 176;
                    let d = read_f16_le(row, base);
                    let dmin = read_f16_le(row, base + 2);
                    let sc_bytes = &row[base + 4..base + 16];
                    let qh0 = vld1q_u8(row.as_ptr().add(base + 16));
                    let qh1 = vld1q_u8(row.as_ptr().add(base + 32));
                    let ql_base = row.as_ptr().add(base + 48);
                    for chunk in 0..4 {
                        let (sc0, m0) = get_scale_min_k4(chunk * 2, sc_bytes);
                        let (sc1, m1) = get_scale_min_k4(chunk * 2 + 1, sc_bytes);
                        let d_sc0 = d * (sc0 as f32);
                        let dm0 = dmin * (m0 as f32);
                        let d_sc1 = d * (sc1 as f32);
                        let dm1 = dmin * (m1 as f32);

                        let q_ptr = ql_base.add(chunk * 32);
                        let q0 = vld1q_u8(q_ptr);
                        let q1 = vld1q_u8(q_ptr.add(16));
                        let sh0 = (chunk * 2) as i32;
                        let sh1 = sh0 + 1;
                        let w0_lo = vreinterpretq_s8_u8(vorrq_u8(
                            vandq_u8(q0, mask_lo),
                            vandq_u8(vshlq_u8(qh0, vdupq_n_s8((4 - sh0) as i8)), mask_b4),
                        ));
                        let w0_hi = vreinterpretq_s8_u8(vorrq_u8(
                            vandq_u8(q1, mask_lo),
                            vandq_u8(vshlq_u8(qh1, vdupq_n_s8((4 - sh0) as i8)), mask_b4),
                        ));
                        let w1_lo = vreinterpretq_s8_u8(vorrq_u8(
                            vshrq_n_u8(q0, 4),
                            vandq_u8(vshlq_u8(qh0, vdupq_n_s8((4 - sh1) as i8)), mask_b4),
                        ));
                        let w1_hi = vreinterpretq_s8_u8(vorrq_u8(
                            vshrq_n_u8(q1, 4),
                            vandq_u8(vshlq_u8(qh1, vdupq_n_s8((4 - sh1) as i8)), mask_b4),
                        ));

                        let b0_idx = sb * 8 + chunk * 2;
                        let b1_idx = b0_idx + 1;
                        for t in 0..4 {
                            let xb0 = &x_q8[t][b0_idx];
                            let xb1 = &x_q8[t][b1_idx];
                            let dot0 = vaddvq_s32(neon_sdotq_s32(
                                neon_sdotq_s32(vdupq_n_s32(0), w0_lo, vld1q_s8(xb0.qs.as_ptr())),
                                w0_hi,
                                vld1q_s8(xb0.qs.as_ptr().add(16)),
                            ));
                            let dot1 = vaddvq_s32(neon_sdotq_s32(
                                neon_sdotq_s32(vdupq_n_s32(0), w1_lo, vld1q_s8(xb1.qs.as_ptr())),
                                w1_hi,
                                vld1q_s8(xb1.qs.as_ptr().add(16)),
                            ));
                            sums[t] += xb0.d * (d_sc0 * (dot0 as f32) - dm0 * (xb0.sum_q as f32))
                                + xb1.d * (d_sc1 * (dot1 as f32) - dm1 * (xb1.sum_q as f32));
                        }
                    }
                }
                return sums;
            }
            GgmlType::IQ4XS => {
                let n_super = x_q8[0].len() / 8;
                let mut sums = [0.0f32; 4];
                let lut = vld1q_s8(KVALUES_IQ4NL.as_ptr());
                let mask_lo = vdupq_n_u8(0x0F);
                for sb in 0..n_super {
                    let base = sb * 136;
                    let d = read_f16_le(row, base);
                    let scales_h = u16::from_le_bytes([row[base + 2], row[base + 3]]);
                    let scales_l = &row[base + 4..base + 8];
                    for ib in 0..8 {
                        let lo4 = (scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F;
                        let hi2 = ((scales_h >> (2 * ib)) & 0x03) as u8;
                        let dl = d * (((lo4 | (hi2 << 4)) as i32 - 32) as f32);
                        let packed = vld1q_u8(row.as_ptr().add(base + 8 + ib * 16));
                        let w_lo = vqtbl1q_s8(lut, vandq_u8(packed, mask_lo));
                        let w_hi = vqtbl1q_s8(lut, vshrq_n_u8(packed, 4));
                        let b_idx = sb * 8 + ib;
                        for t in 0..4 {
                            let xb = &x_q8[t][b_idx];
                            let isum = vaddvq_s32(neon_sdotq_s32(
                                neon_sdotq_s32(vdupq_n_s32(0), w_lo, vld1q_s8(xb.qs.as_ptr())),
                                w_hi,
                                vld1q_s8(xb.qs.as_ptr().add(16)),
                            ));
                            sums[t] += (dl * xb.d) * (isum as f32);
                        }
                    }
                }
                return sums;
            }
            GgmlType::IQ1M
            | GgmlType::IQ2XXS
            | GgmlType::IQ2XS
            | GgmlType::IQ2S
            | GgmlType::IQ3XXS
            | GgmlType::IQ3S => {
                let mut sums = [0.0f32; 4];
                ggml_exact_iq_dot4(
                    gtype as u32,
                    row.as_ptr(),
                    x_f32[0].len() as i32,
                    x_f32[0].as_ptr(),
                    x_f32[1].as_ptr(),
                    x_f32[2].as_ptr(),
                    x_f32[3].as_ptr(),
                    4,
                    sums.as_mut_ptr(),
                );
                return sums;
            }
            _ => {}
        }
    }
    [
        dot_quant_row_neon(gtype, row, x_f32[0], x_q8[0]),
        dot_quant_row_neon(gtype, row, x_f32[1], x_q8[1]),
        dot_quant_row_neon(gtype, row, x_f32[2], x_q8[2]),
        dot_quant_row_neon(gtype, row, x_f32[3], x_q8[3]),
    ]
}

/// Multi-core Batched NEON Quantized GEMM (`batch = 1..=4` tokens):
/// Reads AND unpacks each quantized weight row **ONCE** across all `B` tokens in L1 registers!
pub fn gemm_batch_quant_parallel_neon(
    gtype: GgmlType,
    w_bytes: &[u8],
    n_in: usize,
    n_out: usize,
    x_batch_f32: &[&[f32]],
    x_batch_q8: &[&[ActQ8Block]],
    y_batch_flat: &mut [f32],
    num_threads: usize,
) {
    let b_len = x_batch_f32.len();
    debug_assert_eq!(b_len, x_batch_q8.len());
    debug_assert_eq!(y_batch_flat.len(), b_len * n_out);
    let row_stride = gtype.row_bytes(n_in);
    debug_assert_eq!(w_bytes.len(), row_stride * n_out);

    if num_threads <= 1 || n_out < 256 {
        if b_len == 4 {
            let xf4 = [
                x_batch_f32[0],
                x_batch_f32[1],
                x_batch_f32[2],
                x_batch_f32[3],
            ];
            let xq4 = [x_batch_q8[0], x_batch_q8[1], x_batch_q8[2], x_batch_q8[3]];
            for r in 0..n_out {
                let row = &w_bytes[r * row_stride..(r + 1) * row_stride];
                let v4 = dot4_quant_row_neon(gtype, row, &xf4, &xq4);
                for b in 0..4 {
                    y_batch_flat[b * n_out + r] = v4[b];
                }
            }
        } else {
            for r in 0..n_out {
                let row = &w_bytes[r * row_stride..(r + 1) * row_stride];
                for b in 0..b_len {
                    y_batch_flat[b * n_out + r] =
                        dot_quant_row_neon(gtype, row, x_batch_f32[b], x_batch_q8[b]);
                }
            }
        }
        return;
    }

    let target_tiles = (num_threads * 4).max(18);
    let rows_per_thr = ((n_out + target_tiles - 1) / target_tiles).max(16);
    let n_jobs = (n_out + rows_per_thr - 1) / rows_per_thr;
    let y_ptr = y_batch_flat.as_mut_ptr() as usize;
    neon_parallel_for(n_jobs, |cid| {
        let r_start = cid * rows_per_thr;
        let r_count = (n_out - r_start).min(rows_per_thr);
        let w_slice = &w_bytes[r_start * row_stride..(r_start + r_count) * row_stride];
        if b_len == 4 {
            let xf4 = [
                x_batch_f32[0],
                x_batch_f32[1],
                x_batch_f32[2],
                x_batch_f32[3],
            ];
            let xq4 = [x_batch_q8[0], x_batch_q8[1], x_batch_q8[2], x_batch_q8[3]];
            for r in 0..r_count {
                let row = &w_slice[r * row_stride..(r + 1) * row_stride];
                let out_r = r_start + r;
                let v4 = dot4_quant_row_neon(gtype, row, &xf4, &xq4);
                unsafe {
                    *(y_ptr as *mut f32).add(out_r) = v4[0];
                    *(y_ptr as *mut f32).add(n_out + out_r) = v4[1];
                    *(y_ptr as *mut f32).add(2 * n_out + out_r) = v4[2];
                    *(y_ptr as *mut f32).add(3 * n_out + out_r) = v4[3];
                }
            }
        } else {
            for r in 0..r_count {
                let row = &w_slice[r * row_stride..(r + 1) * row_stride];
                let out_r = r_start + r;
                for b in 0..b_len {
                    let val = dot_quant_row_neon(gtype, row, x_batch_f32[b], x_batch_q8[b]);
                    unsafe {
                        *(y_ptr as *mut f32).add(b * n_out + out_r) = val;
                    }
                }
            }
        }
    });
}

/// Fused SwiGLU Expert execution on ARM64 NEON for 1..=4 tokens sharing the same loaded expert!
/// Reads `gate + up + down` from a single contiguous 16KB-aligned buffer (`1 expert = 1 pread`),
/// reusing the loaded expert weights across all tokens in the speculative batch that routed to it!
pub fn execute_swiglu_expert_grouped_neon(
    expert_blob: &[u8],
    gate_type: GgmlType,
    up_type: GgmlType,
    down_type: GgmlType,
    hidden_size: usize,
    inter_size: usize,
    tok_inputs_f32: &[&[f32]],
    tok_inputs_q8: &[&[ActQ8Block]],
    tok_gate_weights: &[f32],
    tok_outputs: &mut [&mut [f32]],
) {
    let gate_bytes = gate_type.row_bytes(hidden_size) * inter_size;
    let up_bytes = up_type.row_bytes(hidden_size) * inter_size;
    let down_bytes = down_type.row_bytes(inter_size) * hidden_size;

    let g_slice = &expert_blob[0..gate_bytes];
    let u_slice = &expert_blob[gate_bytes..gate_bytes + up_bytes];
    let d_slice = &expert_blob[gate_bytes + up_bytes..gate_bytes + up_bytes + down_bytes];

    // Stack-allocated buffers for standard `2048 x 512` SwiGLU experts (`0` heap allocations!)
    let mut gate_stack = [0.0f32; 512];
    let mut up_stack = [0.0f32; 512];
    let mut iq8_stack = [ActQ8Block {
        qs: [0; 32],
        d: 0.0,
        sum_q: 0,
    }; 16];
    let mut down_stack = [0.0f32; 2048];
    assert!(inter_size <= 512 && hidden_size <= 2048);

    let b_len = tok_inputs_f32.len();
    if b_len == 1 {
        let gate_buf = &mut gate_stack[0..inter_size];
        let up_buf = &mut up_stack[0..inter_size];
        let inter_q8 = &mut iq8_stack[0..inter_size / 32];
        let down_out = &mut down_stack[0..hidden_size];

        gemv_quant_neon(
            gate_type,
            g_slice,
            hidden_size,
            inter_size,
            tok_inputs_f32[0],
            tok_inputs_q8[0],
            gate_buf,
        );
        gemv_quant_neon(
            up_type,
            u_slice,
            hidden_size,
            inter_size,
            tok_inputs_f32[0],
            tok_inputs_q8[0],
            up_buf,
        );
        silu_mul_neon(gate_buf, up_buf);
        quantize_row_q8(gate_buf, inter_q8);
        gemv_quant_neon(
            down_type,
            d_slice,
            inter_size,
            hidden_size,
            gate_buf,
            inter_q8,
            down_out,
        );
        axpy_f32_neon(tok_outputs[0], tok_gate_weights[0], down_out);
    } else {
        // Grouped single-pass weight reuse across all `b_len` (`2..=4`) tokens sharing this expert!
        let mut gates = [[0.0f32; 512]; 4];
        let mut ups = [[0.0f32; 512]; 4];
        let g_stride = gate_type.row_bytes(hidden_size);
        let u_stride = up_type.row_bytes(hidden_size);
        for r in 0..inter_size {
            let grow = &g_slice[r * g_stride..(r + 1) * g_stride];
            let urow = &u_slice[r * u_stride..(r + 1) * u_stride];
            for b in 0..b_len {
                gates[b][r] =
                    dot_quant_row_neon(gate_type, grow, tok_inputs_f32[b], tok_inputs_q8[b]);
                ups[b][r] = dot_quant_row_neon(up_type, urow, tok_inputs_f32[b], tok_inputs_q8[b]);
            }
        }
        let mut iq8s = [[ActQ8Block {
            qs: [0; 32],
            d: 0.0,
            sum_q: 0,
        }; 16]; 4];
        for b in 0..b_len {
            silu_mul_neon(&mut gates[b][0..inter_size], &ups[b][0..inter_size]);
            quantize_row_q8(&gates[b][0..inter_size], &mut iq8s[b][0..inter_size / 32]);
        }
        let d_stride = down_type.row_bytes(inter_size);
        for r in 0..hidden_size {
            let drow = &d_slice[r * d_stride..(r + 1) * d_stride];
            for b in 0..b_len {
                let val = dot_quant_row_neon(
                    down_type,
                    drow,
                    &gates[b][0..inter_size],
                    &iq8s[b][0..inter_size / 32],
                );
                tok_outputs[b][r] += tok_gate_weights[b] * val;
            }
        }
    }
}

/// Scalar/NEON dot-product for GGML `Q2_K` (`84 B / 256` elements) against `ActQ8Block`s.
pub fn dot_q2_0_neon(row: &[u8], x_q8: &[ActQ8Block]) -> f32 {
    let nb = x_q8.len() / 2;
    let mut sum = 0.0f32;
    for b in 0..nb {
        let off = b * 18;
        let d = read_f16_le(row, off);
        let xb0 = &x_q8[2 * b];
        let xb1 = &x_q8[2 * b + 1];
        let mut dot0 = 0i32;
        for j in 0..32 {
            let byte = row[off + 2 + (j >> 2)];
            let q = (((byte >> ((j & 3) * 2)) & 0x03) as i32) - 1;
            dot0 += q * (xb0.qs[j] as i32);
        }
        let mut dot1 = 0i32;
        for j in 0..32 {
            let byte = row[off + 2 + 8 + (j >> 2)];
            let q = (((byte >> ((j & 3) * 2)) & 0x03) as i32) - 1;
            dot1 += q * (xb1.qs[j] as i32);
        }
        sum += d * (xb0.d * (dot0 as f32) + xb1.d * (dot1 as f32));
    }
    sum
}

pub fn dot_q3_k_neon(row: &[u8], x_q8: &[ActQ8Block]) -> f32 {
    let n_super = x_q8.len() / 8;
    let mut sum = 0.0f32;
    for sb in 0..n_super {
        let base = sb * 110;
        let hm = &row[base..base + 32];
        let qs = &row[base + 32..base + 96];
        let sc_raw = &row[base + 96..base + 108];
        let d_all = read_f16_le(row, base + 108);
        let mut is = 0usize;
        let mut m: u8 = 1;
        for h128 in 0..2 {
            let q = &qs[h128 * 32..(h128 + 1) * 32];
            for j in 0..4 {
                let shift = j * 2;
                let xb = &x_q8[sb * 8 + h128 * 4 + j];
                let low4_0 = if is < 8 { sc_raw[is] & 0x0F } else { (sc_raw[is - 8] >> 4) & 0x0F };
                let hi2_0 = (sc_raw[8 + (is & 3)] >> (2 * (is >> 2))) & 0x03;
                let sc0 = (((low4_0 | (hi2_0 << 4)) as i32) - 32) as f32;
                is += 1;
                let mut dot0 = 0i32;
                for l in 0..16 {
                    let qv = (((q[l] >> shift) & 3) as i32) - if (hm[l] & m) != 0 { 0 } else { 4 };
                    dot0 += qv * (xb.qs[l] as i32);
                }
                let low4_1 = if is < 8 { sc_raw[is] & 0x0F } else { (sc_raw[is - 8] >> 4) & 0x0F };
                let hi2_1 = (sc_raw[8 + (is & 3)] >> (2 * (is >> 2))) & 0x03;
                let sc1 = (((low4_1 | (hi2_1 << 4)) as i32) - 32) as f32;
                is += 1;
                let mut dot1 = 0i32;
                for l in 0..16 {
                    let qv = (((q[l + 16] >> shift) & 3) as i32)
                        - if (hm[l + 16] & m) != 0 { 0 } else { 4 };
                    dot1 += qv * (xb.qs[l + 16] as i32);
                }
                sum += d_all * xb.d * (sc0 * (dot0 as f32) + sc1 * (dot1 as f32));
                m = m.wrapping_shl(1);
            }
        }
    }
    sum
}

pub fn dot_q2_k_neon(row: &[u8], x_q8: &[ActQ8Block]) -> f32 {
    let n_super = x_q8.len() / 8;
    let mut sum = 0.0f32;
    for sb in 0..n_super {
        let base = sb * 84;
        let scales = &row[base..base + 16];
        let qs = &row[base + 16..base + 80];
        let d = read_f16_le(row, base + 80);
        let dmin = read_f16_le(row, base + 82);
        let mut is = 0usize;
        for h128 in 0..2 {
            let q = &qs[h128 * 32..(h128 + 1) * 32];
            for j in 0..4 {
                let shift = j * 2;
                let xb = &x_q8[sb * 8 + h128 * 4 + j];
                let sc0 = scales[is];
                is += 1;
                let dl0 = d * ((sc0 & 0x0F) as f32);
                let ml0 = dmin * ((sc0 >> 4) as f32);
                let mut dot0 = 0i32;
                let mut sum_x0 = 0i32;
                for l in 0..16 {
                    let qv = ((q[l] >> shift) & 3) as i32;
                    let xv = xb.qs[l] as i32;
                    dot0 += qv * xv;
                    sum_x0 += xv;
                }
                let sc1 = scales[is];
                is += 1;
                let dl1 = d * ((sc1 & 0x0F) as f32);
                let ml1 = dmin * ((sc1 >> 4) as f32);
                let mut dot1 = 0i32;
                let mut sum_x1 = 0i32;
                for l in 0..16 {
                    let qv = ((q[l + 16] >> shift) & 3) as i32;
                    let xv = xb.qs[l + 16] as i32;
                    dot1 += qv * xv;
                    sum_x1 += xv;
                }
                sum += xb.d
                    * (dl0 * (dot0 as f32) - ml0 * (sum_x0 as f32) + dl1 * (dot1 as f32)
                        - ml1 * (sum_x1 as f32));
            }
        }
    }
    sum
}

/// Quantizes an `f32` row (length multiple of 32) into GGML `Q8_0` (`34 B / 32` elements).
pub fn quantize_row_f32_to_q8_0(src: &[f32], dst_q8: &mut [u8]) {
    assert_eq!(src.len() % 32, 0);
    let nb = src.len() / 32;
    assert_eq!(dst_q8.len(), nb * 34);
    for b in 0..nb {
        let s = &src[b * 32..(b + 1) * 32];
        let mut amax = 0.0f32;
        for &v in s {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        let d = amax / 127.0;
        let id = if d > 1e-30 { 1.0 / d } else { 0.0 };
        let d_bits = f32_to_f16(d).to_le_bytes();
        let off = b * 34;
        dst_q8[off] = d_bits[0];
        dst_q8[off + 1] = d_bits[1];
        for j in 0..32 {
            let q = (s[j] * id).round().clamp(-127.0, 127.0) as i8;
            dst_q8[off + 2 + j] = q as u8;
        }
    }
}

/// Weighted-L2 16-element sub-block quantizer mirroring GGML `make_qkx2_quants` (fast `7`-step search
/// for `< 0.4s` online parallel quantization of `blk.40` MTP experts with high cosine fidelity).
#[inline]
fn make_q2k_subblock_16(x: &[f32], l_out: &mut [u8; 16]) -> (f32, f32) {
    let mut min_v = x[0];
    let mut max_v = x[0];
    let mut sum_w = 0.0f32;
    let mut sum_x = 0.0f32;
    for &v in x.iter().take(16) {
        if v < min_v {
            min_v = v;
        }
        if v > max_v {
            max_v = v;
        }
        let w = v.abs();
        sum_w += w;
        sum_x += w * v;
    }
    if min_v > 0.0 {
        min_v = 0.0;
    }
    if max_v <= min_v || sum_w <= 1e-30 {
        *l_out = [0u8; 16];
        return (0.0, -min_v);
    }
    let mut iscale = 3.0 / (max_v - min_v);
    let mut scale = 1.0 / iscale;
    let mut best_mad = 0.0f32;
    for i in 0..16 {
        let l = ((iscale * (x[i] - min_v)).round() as i32).clamp(0, 3) as u8;
        l_out[i] = l;
        let diff = scale * (l as f32) + min_v - x[i];
        best_mad += x[i].abs() * diff * diff;
    }
    let mut best_min = min_v;
    let mut best_scale = scale;
    let mut l_aux = [0u8; 16];
    // Search `r = -0.50 .. +1.00` in 11 steps matching GGML `make_qkx2_quants` weighted-L2 refinement
    for is_step in 0..=10 {
        let iscale_try = (-0.50 + 0.15 * (is_step as f32) + 3.0) / (max_v - min_v);
        let mut sum_l = 0.0f32;
        let mut sum_l2 = 0.0f32;
        let mut sum_xl = 0.0f32;
        for i in 0..16 {
            let l = ((iscale_try * (x[i] - min_v)).round() as i32).clamp(0, 3) as u8;
            l_aux[i] = l;
            let w = x[i].abs();
            let lf = l as f32;
            sum_l += w * lf;
            sum_l2 += w * lf * lf;
            sum_xl += w * lf * x[i];
        }
        let denom = sum_w * sum_l2 - sum_l * sum_l;
        if denom > 1e-20 {
            let mut this_scale = (sum_w * sum_xl - sum_x * sum_l) / denom;
            let mut this_min = (sum_l2 * sum_x - sum_l * sum_xl) / denom;
            if this_min > 0.0 {
                this_min = 0.0;
                this_scale = if sum_l2 > 1e-20 { sum_xl / sum_l2 } else { 0.0 };
            }
            if this_scale >= 0.0 {
                let mut mad = 0.0f32;
                for i in 0..16 {
                    let diff = this_scale * (l_aux[i] as f32) + this_min - x[i];
                    mad += x[i].abs() * diff * diff;
                }
                if mad < best_mad {
                    best_mad = mad;
                    best_scale = this_scale;
                    best_min = this_min;
                    *l_out = l_aux;
                }
            }
        }
    }
    let _ = &mut iscale;
    let _ = &mut scale;
    (best_scale.max(0.0), (-best_min).max(0.0))
}

/// Quantizes an `f32` row (length multiple of 256) into GGML-exact `Q2_K` (`84 B / 256` elements).
pub fn quantize_row_f32_to_q2_k(src: &[f32], dst_q2k: &mut [u8]) {
    assert_eq!(src.len() % 256, 0);
    let nsb = src.len() / 256;
    assert_eq!(dst_q2k.len(), nsb * 84);
    let mut l_all = [0u8; 256];
    let mut scales = [0.0f32; 16];
    let mut mins = [0.0f32; 16];
    for sb in 0..nsb {
        let x_sb = &src[sb * 256..(sb + 1) * 256];
        let mut max_scale = 0.0f32;
        let mut max_min = 0.0f32;
        for j in 0..16 {
            let mut l16 = [0u8; 16];
            let (sc, mn) = make_q2k_subblock_16(&x_sb[j * 16..(j + 1) * 16], &mut l16);
            scales[j] = sc;
            mins[j] = mn;
            l_all[j * 16..(j + 1) * 16].copy_from_slice(&l16);
            if sc > max_scale {
                max_scale = sc;
            }
            if mn > max_min {
                max_min = mn;
            }
        }
        let base = sb * 84;
        let d_f16 = if max_scale > 0.0 {
            let inv = 15.0 / max_scale;
            for j in 0..16 {
                dst_q2k[base + j] = ((inv * scales[j]).round() as i32).clamp(0, 15) as u8;
            }
            f32_to_f16(max_scale / 15.0)
        } else {
            for j in 0..16 {
                dst_q2k[base + j] = 0;
            }
            0u16
        };
        let dmin_f16 = if max_min > 0.0 {
            let inv = 15.0 / max_min;
            for j in 0..16 {
                let m = ((inv * mins[j]).round() as i32).clamp(0, 15) as u8;
                dst_q2k[base + j] |= m << 4;
            }
            f32_to_f16(max_min / 15.0)
        } else {
            0u16
        };
        let d_val = f16_to_f32(d_f16);
        let dmin_val = f16_to_f32(dmin_f16);
        // Re-quantize elements against exact FP16-rounded `(d, dmin)` superblock scales!
        for j in 0..16 {
            let sc_byte = dst_q2k[base + j];
            let dl = d_val * ((sc_byte & 0x0F) as f32);
            if dl <= 0.0 {
                for ii in 0..16 {
                    l_all[j * 16 + ii] = 0;
                }
                continue;
            }
            let ml = dmin_val * ((sc_byte >> 4) as f32);
            let inv_dl = 1.0 / dl;
            for ii in 0..16 {
                let q = (((x_sb[j * 16 + ii] + ml) * inv_dl).round() as i32).clamp(0, 3) as u8;
                l_all[j * 16 + ii] = q;
            }
        }
        // Pack 2-bit quants in GGML `block_q2_K` layout (`2 halves x 32 bytes`)
        for h128 in 0..2 {
            let j = h128 * 128;
            let q_off = base + 16 + h128 * 32;
            for l in 0..32 {
                dst_q2k[q_off + l] = l_all[j + l]
                    | (l_all[j + l + 32] << 2)
                    | (l_all[j + l + 64] << 4)
                    | (l_all[j + l + 96] << 6);
            }
        }
        let db = d_f16.to_le_bytes();
        let dmb = dmin_f16.to_le_bytes();
        dst_q2k[base + 80] = db[0];
        dst_q2k[base + 81] = db[1];
        dst_q2k[base + 82] = dmb[0];
        dst_q2k[base + 83] = dmb[1];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metal_backend::{MetalContext, QGemmParams, SharedMetalArena};

    fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        dot / (na.sqrt() * nb.sqrt() + 1e-30)
    }

    #[test]
    fn test_q2k_quant_dequant_dot_and_metal_parity() {
        let n_in = 512usize;
        let n_out = 64usize;
        let row_bytes = GgmlType::Q2K.row_bytes(n_in);
        assert_eq!(row_bytes, 168);

        let mut w_f32 = vec![0.0f32; n_out * n_in];
        let mut state: u64 = 0x1234_5678_9ABC_DEF0;
        let mut next_f = || -> f32 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u1 = (((state >> 33) as f32) / ((1u32 << 31) as f32)) - 0.5;
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u2 = (((state >> 33) as f32) / ((1u32 << 31) as f32)) - 0.5;
            (u1 + u2) * 0.25
        };
        for v in &mut w_f32 {
            *v = next_f();
        }
        let mut w_q2k = vec![0u8; n_out * row_bytes];
        let mut w_deq = vec![0.0f32; n_out * n_in];
        for r in 0..n_out {
            quantize_row_f32_to_q2_k(
                &w_f32[r * n_in..(r + 1) * n_in],
                &mut w_q2k[r * row_bytes..(r + 1) * row_bytes],
            );
            dequant_row_f32(
                GgmlType::Q2K,
                &w_q2k[r * row_bytes..(r + 1) * row_bytes],
                &mut w_deq[r * n_in..(r + 1) * n_in],
            );
        }
        let cos_quant = cosine_sim(&w_f32, &w_deq);
        assert!(
            cos_quant >= 0.960,
            "Q2_K weight quantization cosine too low: {cos_quant:.6}"
        );

        let mut x = vec![0.0f32; n_in];
        for v in &mut x {
            *v = next_f() * 2.0;
        }
        let mut x_q8 = vec![
            ActQ8Block {
                qs: [0; 32],
                d: 0.0,
                sum_q: 0
            };
            n_in / 32
        ];
        quantize_row_q8(&x, &mut x_q8);
        let mut y_ref = vec![0.0f32; n_out];
        let mut y_dot = vec![0.0f32; n_out];
        for r in 0..n_out {
            y_ref[r] = dot_f32_neon(&w_deq[r * n_in..(r + 1) * n_in], &x);
            y_dot[r] = dot_quant_row_neon(
                GgmlType::Q2K,
                &w_q2k[r * row_bytes..(r + 1) * row_bytes],
                &x,
                &x_q8,
            );
        }
        assert!(cosine_sim(&y_ref, &y_dot) >= 0.999);

        // Metal GPU `Q2_K` QGEMM exact parity check against CPU `dequant_row_f32`!
        let metal = MetalContext::init();
        let mut w_arena = SharedMetalArena::new(&metal, w_q2k.len().max(16384));
        w_arena.mut_slice_at(0, w_q2k.len()).copy_from_slice(&w_q2k);
        let mut act = SharedMetalArena::new(&metal, 65536);
        act.f32_mut_slice_at(0, n_in).copy_from_slice(&x);
        let y_off = 4096usize;
        metal.begin_batch();
        metal.encode_qgemm(
            &w_arena,
            &act,
            &QGemmParams {
                w_byte_offset: 0,
                x_byte_offset: 0,
                y_byte_offset: y_off as u32,
                n_in: n_in as u32,
                n_out: n_out as u32,
                n_batch: 1,
                ggml_type: GgmlType::Q2K as u32,
                accumulate: 0,
                alpha: 1.0,
                miss_info_byte_offset: u32::MAX,
                pad0: 0,
            },
        );
        metal.commit_and_wait();
        let y_gpu = act.f32_slice_at(y_off, n_out);
        let cos_gpu = cosine_sim(&y_ref, y_gpu);
        let max_err = y_ref
            .iter()
            .zip(y_gpu.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            cos_gpu >= 0.99999 && max_err < 1e-4,
            "Metal Q2_K vs CPU dequant mismatch: cos={cos_gpu:.8}, max_err={max_err:.6}"
        );
    }

    #[test]
    fn test_q8_0_row_quant_roundtrip() {
        let mut x = vec![0.0f32; 2048];
        for (i, v) in x.iter_mut().enumerate() {
            *v = ((i as f32) * 0.013).sin() * 0.4;
        }
        let mut q8 = vec![0u8; GgmlType::Q8_0.row_bytes(2048)];
        let mut deq = vec![0.0f32; 2048];
        quantize_row_f32_to_q8_0(&x, &mut q8);
        dequant_row_f32(GgmlType::Q8_0, &q8, &mut deq);
        assert!(cosine_sim(&x, &deq) >= 0.99995);
    }
}
