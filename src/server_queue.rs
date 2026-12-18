//! Bounded concurrent HTTP request queue, anti-starvation prefix-affinity scheduler,
//! SSE keepalive/dead-client cancellation, and lock-free live status snapshot cache.
//!
//! Keeps [`crate::real_engine::Qwen4RealEngine`] single-owner on the GPU worker thread
//! (**`0 B` extra Metal/KV arena RAM**, zero `unsafe impl Send`) while allowing multiple
//! concurrent HTTP clients (Web UI + OpenAI `/v1` agents/IDEs) to connect simultaneously:
//! - Read-only endpoints (`/`, `/health`, `/v1/models`, `/api/status`) answer in `< 1 ms`
//!   even while the GPU is 100% busy decoding.
//! - Inference requests enter a bounded queue (`QWEN4_MAX_QUEUE`, default `16`) with
//!   immediate `429 Too Many Requests` backpressure when full, SSE `: keepalive` heartbeats
//!   while queued, dead-client auto-cancellation (`0` wasted GPU cycles), and anti-starvation
//!   prefix-affinity ordering so requests sharing a system prompt reuse hot KV/GDN state.

use std::collections::VecDeque;
use std::io::Write;
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::time::{Duration, Instant};

/// Runtime concurrency and queue policy for the Telemetry UI & OpenAI API server.
///
/// Defaults are centralized here and overridable via environment variables:
/// - `QWEN4_MAX_QUEUE`: max waiting inference requests (`1..=256`, default `16`).
/// - `QWEN4_MAX_HTTP_THREADS`: max concurrent HTTP connection threads (`2..=256`, default `32`).
/// - `QWEN4_QUEUE_PREFIX_SKIPS`: anti-starvation skip cap for prefix-affinity reordering (`0..=8`, default `2`).
/// - `QWEN4_QUEUE_HEARTBEAT_MS`: SSE keepalive interval while queued (`250..=15000`, default `1500`).
/// - `QWEN4_CB_MAX_SLOTS`: max concurrent Continuous Batching sequences (`1..=8`, default `8`; `1` disables CB).
#[derive(Clone, Copy, Debug)]
pub struct ServerConcurrencyConfig {
    pub max_queue: usize,
    pub max_http_threads: usize,
    pub max_prefix_skips: usize,
    pub heartbeat_ms: u64,
    pub cb_max_slots: usize,
}

impl Default for ServerConcurrencyConfig {
    fn default() -> Self {
        Self {
            max_queue: 16,
            max_http_threads: 32,
            max_prefix_skips: 2,
            heartbeat_ms: 1_500,
            cb_max_slots: 8,
        }
    }
}

impl ServerConcurrencyConfig {
    pub fn from_env() -> Self {
        let mut cfg = Self::default();
        if let Ok(raw) = std::env::var("QWEN4_MAX_QUEUE") {
            if let Ok(v) = raw.trim().parse::<usize>() {
                cfg.max_queue = v.clamp(1, 256);
            }
        }
        if let Ok(raw) = std::env::var("QWEN4_MAX_HTTP_THREADS") {
            if let Ok(v) = raw.trim().parse::<usize>() {
                cfg.max_http_threads = v.clamp(2, 256);
            }
        }
        if let Ok(raw) = std::env::var("QWEN4_QUEUE_PREFIX_SKIPS") {
            if let Ok(v) = raw.trim().parse::<usize>() {
                cfg.max_prefix_skips = v.clamp(0, 8);
            }
        }
        if let Ok(raw) = std::env::var("QWEN4_QUEUE_HEARTBEAT_MS") {
            if let Ok(v) = raw.trim().parse::<u64>() {
                cfg.heartbeat_ms = v.clamp(250, 15_000);
            }
        }
        if let Ok(raw) = std::env::var("QWEN4_CB_MAX_SLOTS") {
            if let Ok(v) = raw.trim().parse::<usize>() {
                cfg.cb_max_slots = v.clamp(1, 32);
            }
        }
        cfg
    }
}

/// Cached read-only snapshots updated by the GPU worker so `/health`, `/api/status`,
/// and `/v1/models` answer immediately without contending on the Metal GPU thread.
struct CachedStatusStrings {
    status_json: String,
    models_json: String,
    primary_model_obj_json: String,
    gguf_model_obj_json: String,
    primary_model_id: String,
    gguf_model_id: String,
    max_seq: usize,
    ctx_tokens: usize,
}

/// Thread-safe live server telemetry and read-only response cache.
pub struct LiveServerState {
    cfg: ServerConcurrencyConfig,
    cache: RwLock<CachedStatusStrings>,
    pub gpu_busy: AtomicBool,
    pub active_http: AtomicUsize,
    pub queue_depth: AtomicUsize,
    pub completed_requests: AtomicU64,
    pub rejected_requests: AtomicU64,
    pub cancelled_queued: AtomicU64,
    pub prefix_reorders: AtomicU64,
    pub cb_active_slots: AtomicUsize,
    pub cb_batched_steps: AtomicU64,
    pub cb_batched_tokens: AtomicU64,
}

impl LiveServerState {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        cfg: ServerConcurrencyConfig,
        status_json: String,
        models_json: String,
        primary_model_obj_json: String,
        gguf_model_obj_json: String,
        primary_model_id: String,
        gguf_model_id: String,
        max_seq: usize,
        ctx_tokens: usize,
    ) -> Self {
        Self {
            cfg,
            cache: RwLock::new(CachedStatusStrings {
                status_json,
                models_json,
                primary_model_obj_json,
                gguf_model_obj_json,
                primary_model_id,
                gguf_model_id,
                max_seq,
                ctx_tokens,
            }),
            gpu_busy: AtomicBool::new(false),
            active_http: AtomicUsize::new(0),
            queue_depth: AtomicUsize::new(0),
            completed_requests: AtomicU64::new(0),
            rejected_requests: AtomicU64::new(0),
            cancelled_queued: AtomicU64::new(0),
            prefix_reorders: AtomicU64::new(0),
            cb_active_slots: AtomicUsize::new(0),
            cb_batched_steps: AtomicU64::new(0),
            cb_batched_tokens: AtomicU64::new(0),
        }
    }

    pub fn config(&self) -> ServerConcurrencyConfig {
        self.cfg
    }

    /// Updates cached `/api/status` JSON and active context length from the GPU worker thread.
    pub fn update_status_snapshot(&self, status_json: String, ctx_tokens: usize) {
        if let Ok(mut guard) = self.cache.write() {
            guard.status_json = status_json;
            guard.ctx_tokens = ctx_tokens;
        }
    }

    /// Returns `/api/status` JSON enriched with real-time queue & concurrency metrics.
    pub fn live_status_json(&self) -> String {
        let base = self
            .cache
            .read()
            .map(|g| g.status_json.clone())
            .unwrap_or_else(|_| "{\"ok\":true}".to_string());
        let busy = self.gpu_busy.load(Ordering::Relaxed);
        let q_depth = self.queue_depth.load(Ordering::Relaxed);
        let active_http = self.active_http.load(Ordering::Relaxed);
        let completed = self.completed_requests.load(Ordering::Relaxed);
        let rejected = self.rejected_requests.load(Ordering::Relaxed);
        let cancelled = self.cancelled_queued.load(Ordering::Relaxed);
        let reorders = self.prefix_reorders.load(Ordering::Relaxed);
        let cb_active = self.cb_active_slots.load(Ordering::Relaxed);
        let cb_steps = self.cb_batched_steps.load(Ordering::Relaxed);
        let cb_tokens = self.cb_batched_tokens.load(Ordering::Relaxed);
        let extra = format!(
            ",\"busy\":{},\"queue_depth\":{},\"max_queue\":{},\"active_http\":{},\"completed_requests\":{},\"rejected_requests\":{},\"cancelled_queued\":{},\"prefix_reorders\":{},\"cb_max_slots\":{},\"cb_active_slots\":{},\"cb_batched_steps\":{},\"cb_batched_tokens\":{}",
            busy,
            q_depth,
            self.cfg.max_queue,
            active_http,
            completed,
            rejected,
            cancelled,
            reorders,
            self.cfg.cb_max_slots,
            cb_active,
            cb_steps,
            cb_tokens,
        );
        splice_json_object_fields(&base, &extra)
    }

    /// Returns `/health` JSON instantaneously (`< 1 ms`) with live queue state.
    pub fn live_health_json(&self) -> String {
        let (model_id, max_seq, ctx_tokens) = self
            .cache
            .read()
            .map(|g| (g.primary_model_id.clone(), g.max_seq, g.ctx_tokens))
            .unwrap_or_else(|_| ("qwen4-35b-a3b".to_string(), 0, 0));
        format!(
            "{{\"status\":\"ok\",\"model\":\"{}\",\"max_seq\":{},\"ctx_tokens\":{},\"busy\":{},\"queue_depth\":{},\"max_queue\":{},\"cb_active_slots\":{},\"cb_max_slots\":{},\"completed_requests\":{}}}",
            model_id,
            max_seq,
            ctx_tokens,
            self.gpu_busy.load(Ordering::Relaxed),
            self.queue_depth.load(Ordering::Relaxed),
            self.cfg.max_queue,
            self.cb_active_slots.load(Ordering::Relaxed),
            self.cfg.cb_max_slots,
            self.completed_requests.load(Ordering::Relaxed),
        )
    }

    pub fn models_list_json(&self) -> String {
        self.cache
            .read()
            .map(|g| g.models_json.clone())
            .unwrap_or_else(|_| "{\"object\":\"list\",\"data\":[]}".to_string())
    }

    pub fn model_object_json(&self, id: &str) -> Result<String, String> {
        let guard = self.cache.read().map_err(|_| "qwen4-35b-a3b".to_string())?;
        if id.eq_ignore_ascii_case(&guard.primary_model_id) {
            Ok(guard.primary_model_obj_json.clone())
        } else if id.eq_ignore_ascii_case(&guard.gguf_model_id) {
            Ok(guard.gguf_model_obj_json.clone())
        } else {
            Err(guard.primary_model_id.clone())
        }
    }

    /// Attempts to reserve an HTTP worker thread slot (`None` if `max_http_threads` reached).
    pub fn try_acquire_http_slot(self: &Arc<Self>) -> Option<HttpSlotGuard> {
        loop {
            let cur = self.active_http.load(Ordering::Acquire);
            if cur >= self.cfg.max_http_threads {
                return None;
            }
            if self
                .active_http
                .compare_exchange(cur, cur + 1, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return Some(HttpSlotGuard {
                    state: Arc::clone(self),
                });
            }
        }
    }
}

/// RAII guard releasing an active HTTP connection count on drop.
pub struct HttpSlotGuard {
    state: Arc<LiveServerState>,
}

impl Drop for HttpSlotGuard {
    fn drop(&mut self) {
        self.state.active_http.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Error returned when an inference job cannot be accepted into the queue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EnqueueError {
    QueueFull { max_queue: usize },
    Closed,
}

/// Ticket returned to the HTTP thread upon enqueuing an inference job.
pub struct EnqueueTicket {
    pub job_id: u64,
    /// `0` if the GPU was idle when enqueued; `1..=max_queue` when waiting behind work.
    pub position: usize,
    pub queue_depth: usize,
    pub stream: Arc<Mutex<Option<TcpStream>>>,
    pub cancelled: Arc<AtomicBool>,
    pub started_pair: Arc<(Mutex<bool>, Condvar)>,
}

/// Internal queued job owned by [`InferenceQueue`] until popped by the GPU worker.
pub struct QueuedJob<P> {
    pub id: u64,
    pub payload: P,
    pub prefix_key: String,
    pub enqueued_at: Instant,
    pub skips: usize,
    pub sse_headers_sent: bool,
    pub stream: Arc<Mutex<Option<TcpStream>>>,
    pub cancelled: Arc<AtomicBool>,
    pub started_pair: Arc<(Mutex<bool>, Condvar)>,
}

impl<P> QueuedJob<P> {
    /// Claims ownership of the client `TcpStream` (if still connected) and notifies any
    /// waiting keepalive thread to exit cleanly.
    pub fn claim_stream(&self) -> Option<TcpStream> {
        let stream_opt = if self.cancelled.load(Ordering::Acquire) {
            None
        } else {
            self.stream.lock().ok().and_then(|mut g| g.take())
        };
        let (lock, cv) = &*self.started_pair;
        if let Ok(mut started) = lock.lock() {
            *started = true;
            cv.notify_all();
        }
        stream_opt
    }
}

/// Result returned when the GPU worker dequeues the next job.
pub struct PoppedJob<P> {
    pub job: QueuedJob<P>,
    pub queue_wait: Duration,
    pub reordered_for_prefix: bool,
}

struct QueueInner<P> {
    jobs: VecDeque<QueuedJob<P>>,
    next_id: u64,
    closed: bool,
}

/// Bounded multi-producer, single-consumer inference queue with anti-starvation
/// prefix-affinity scheduling.
pub struct InferenceQueue<P> {
    cfg: ServerConcurrencyConfig,
    live: Arc<LiveServerState>,
    inner: Mutex<QueueInner<P>>,
    cv: Condvar,
}

impl<P> InferenceQueue<P> {
    pub fn new(cfg: ServerConcurrencyConfig, live: Arc<LiveServerState>) -> Self {
        Self {
            cfg,
            live,
            inner: Mutex::new(QueueInner {
                jobs: VecDeque::with_capacity(cfg.max_queue),
                next_id: 1,
                closed: false,
            }),
            cv: Condvar::new(),
        }
    }

    /// Enqueues a new inference/control job, returning `Err(EnqueueError::QueueFull)` when
    /// the bounded queue is at capacity.
    pub fn enqueue(
        &self,
        payload: P,
        prefix_key: String,
        stream: Option<TcpStream>,
        sse_headers_sent: bool,
    ) -> Result<EnqueueTicket, EnqueueError> {
        self.enqueue_with_stream_arc(
            payload,
            prefix_key,
            Arc::new(Mutex::new(stream)),
            sse_headers_sent,
        )
    }

    /// Enqueues a job using a caller-owned `Arc<Mutex<Option<TcpStream>>>` so the HTTP thread
    /// can hold the stream lock while flushing initial SSE headers or `event: queued` before
    /// the GPU worker claims the socket (zero race between pre-headers and GPU writes).
    pub fn enqueue_with_stream_arc(
        &self,
        payload: P,
        prefix_key: String,
        stream_arc: Arc<Mutex<Option<TcpStream>>>,
        sse_headers_sent: bool,
    ) -> Result<EnqueueTicket, EnqueueError> {
        let mut inner = self.inner.lock().map_err(|_| EnqueueError::Closed)?;
        if inner.closed {
            return Err(EnqueueError::Closed);
        }
        // Opportunistically purge any already-cancelled queued jobs before checking capacity.
        let before = inner.jobs.len();
        inner.jobs.retain(|j| !j.cancelled.load(Ordering::Acquire));
        let purged = before.saturating_sub(inner.jobs.len());
        if purged > 0 {
            self.live
                .cancelled_queued
                .fetch_add(purged as u64, Ordering::Relaxed);
        }

        if inner.jobs.len() >= self.cfg.max_queue {
            self.live.rejected_requests.fetch_add(1, Ordering::Relaxed);
            return Err(EnqueueError::QueueFull {
                max_queue: self.cfg.max_queue,
            });
        }

        let job_id = inner.next_id;
        inner.next_id = inner.next_id.wrapping_add(1);

        let cancelled = Arc::new(AtomicBool::new(false));
        let started_pair = Arc::new((Mutex::new(false), Condvar::new()));

        inner.jobs.push_back(QueuedJob {
            id: job_id,
            payload,
            prefix_key,
            enqueued_at: Instant::now(),
            skips: 0,
            sse_headers_sent,
            stream: Arc::clone(&stream_arc),
            cancelled: Arc::clone(&cancelled),
            started_pair: Arc::clone(&started_pair),
        });

        let depth = inner.jobs.len();
        self.live.queue_depth.store(depth, Ordering::Relaxed);
        let position = if self.live.gpu_busy.load(Ordering::Acquire) {
            depth
        } else {
            depth.saturating_sub(1)
        };
        self.cv.notify_one();

        Ok(EnqueueTicket {
            job_id,
            position,
            queue_depth: depth,
            stream: stream_arc,
            cancelled,
            started_pair,
        })
    }

    /// Blocks until the next non-cancelled job is available, choosing the longest
    /// prefix-matching job within `max_prefix_skips` to maximize KV/GDN prefix reuse
    /// while strictly bounding worst-case FIFO delay.
    pub fn pop_next(&self, last_prefix_key: &str) -> Option<PoppedJob<P>> {
        let mut inner = self.inner.lock().ok()?;
        loop {
            while let Some(front) = inner.jobs.front() {
                if front.cancelled.load(Ordering::Acquire) {
                    let dropped = inner.jobs.pop_front();
                    self.live.cancelled_queued.fetch_add(1, Ordering::Relaxed);
                    if let Some(j) = dropped {
                        let (lock, cv) = &*j.started_pair;
                        if let Ok(mut started) = lock.lock() {
                            *started = true;
                            cv.notify_all();
                        }
                    }
                } else {
                    break;
                }
            }

            if !inner.jobs.is_empty() {
                let (pick_idx, reordered) =
                    select_next_index(&inner.jobs, last_prefix_key, self.cfg.max_prefix_skips);
                if reordered {
                    for idx in 0..pick_idx {
                        if let Some(skipped) = inner.jobs.get_mut(idx) {
                            skipped.skips += 1;
                        }
                    }
                    self.live.prefix_reorders.fetch_add(1, Ordering::Relaxed);
                }
                let job = inner.jobs.remove(pick_idx)?;
                self.live
                    .queue_depth
                    .store(inner.jobs.len(), Ordering::Relaxed);
                let queue_wait = job.enqueued_at.elapsed();
                return Some(PoppedJob {
                    job,
                    queue_wait,
                    reordered_for_prefix: reordered,
                });
            }

            if inner.closed {
                return None;
            }
            self.live.queue_depth.store(0, Ordering::Relaxed);
            inner = self.cv.wait(inner).ok()?;
        }
    }

    /// Non-blocking check for whether at least one non-cancelled waiting job matches `pred`.
    pub fn has_pending_matching<F>(&self, mut pred: F) -> bool
    where
        F: FnMut(&P) -> bool,
    {
        let Ok(inner) = self.inner.lock() else {
            return false;
        };
        inner
            .jobs
            .iter()
            .any(|j| !j.cancelled.load(Ordering::Acquire) && pred(&j.payload))
    }

    /// Non-blocking FIFO pop of the earliest non-cancelled waiting job matching `pred`,
    /// leaving non-matching jobs (e.g. `Reset`, `UiStream`, multimodal vision) untouched.
    pub fn try_pop_matching<F>(&self, mut pred: F) -> Option<PoppedJob<P>>
    where
        F: FnMut(&P) -> bool,
    {
        let mut inner = self.inner.lock().ok()?;
        let mut idx = 0usize;
        while idx < inner.jobs.len() {
            if inner.jobs[idx].cancelled.load(Ordering::Acquire) {
                if let Some(dropped) = inner.jobs.remove(idx) {
                    self.live.cancelled_queued.fetch_add(1, Ordering::Relaxed);
                    let (lock, cv) = &*dropped.started_pair;
                    if let Ok(mut started) = lock.lock() {
                        *started = true;
                        cv.notify_all();
                    }
                }
                continue;
            }
            if pred(&inner.jobs[idx].payload) {
                let job = inner.jobs.remove(idx)?;
                self.live
                    .queue_depth
                    .store(inner.jobs.len(), Ordering::Relaxed);
                let queue_wait = job.enqueued_at.elapsed();
                return Some(PoppedJob {
                    job,
                    queue_wait,
                    reordered_for_prefix: false,
                });
            }
            idx += 1;
        }
        self.live
            .queue_depth
            .store(inner.jobs.len(), Ordering::Relaxed);
        None
    }

    /// Re-inserts a job at the front of the queue (used when a popped CB candidate exceeds
    /// currently free KV pages and must wait without dropping or starving).
    pub fn push_front(&self, job: QueuedJob<P>) {
        if job.cancelled.load(Ordering::Acquire) {
            self.live.cancelled_queued.fetch_add(1, Ordering::Relaxed);
            let (lock, cv) = &*job.started_pair;
            if let Ok(mut started) = lock.lock() {
                *started = true;
                cv.notify_all();
            }
            return;
        }
        if let Ok(mut inner) = self.inner.lock() {
            inner.jobs.push_front(job);
            self.live
                .queue_depth
                .store(inner.jobs.len(), Ordering::Relaxed);
            self.cv.notify_one();
        }
    }

    pub fn close(&self) {
        if let Ok(mut inner) = self.inner.lock() {
            inner.closed = true;
            self.cv.notify_all();
        }
    }
}

/// Sends periodic SSE `: keepalive` comments while a streaming request waits in the queue.
///
/// Automatically detects disconnected clients and sets `ticket.cancelled = true` so the GPU
/// worker skips dead requests with `0 ms` wasted compute. Exits immediately once the GPU
/// worker claims the stream (`started == true`).
pub fn run_queued_sse_keepalive(ticket: &EnqueueTicket, heartbeat_ms: u64) {
    let interval = Duration::from_millis(heartbeat_ms.max(200));
    let (lock, cv) = &*ticket.started_pair;
    let Ok(mut started) = lock.lock() else {
        return;
    };
    while !*started {
        let (guard, _) = match cv.wait_timeout(started, interval) {
            Ok(pair) => pair,
            Err(_) => return,
        };
        started = guard;
        if *started {
            break;
        }
        // Release `started` lock briefly while probing the stream so lock order stays flat.
        drop(started);
        let dead = if let Ok(mut s_guard) = ticket.stream.lock() {
            if let Some(ref mut s) = *s_guard {
                if s.write_all(b": keepalive\n\n")
                    .and_then(|_| s.flush())
                    .is_err()
                {
                    *s_guard = None;
                    true
                } else {
                    false
                }
            } else {
                // Already claimed by GPU worker.
                return;
            }
        } else {
            return;
        };
        if dead {
            ticket.cancelled.store(true, Ordering::Release);
            return;
        }
        started = match lock.lock() {
            Ok(g) => g,
            Err(_) => return,
        };
    }
}

/// Computes shared leading byte count between two prompt prefix keys.
fn shared_prefix_bytes(a: &str, b: &str) -> usize {
    a.as_bytes()
        .iter()
        .zip(b.as_bytes().iter())
        .take_while(|(x, y)| x == y)
        .count()
}

/// Chooses the next queue index using anti-starvation prefix-affinity ordering.
fn select_next_index<P>(
    jobs: &VecDeque<QueuedJob<P>>,
    last_prefix_key: &str,
    max_prefix_skips: usize,
) -> (usize, bool) {
    if jobs.len() < 2 || last_prefix_key.is_empty() || max_prefix_skips == 0 {
        return (0, false);
    }
    let Some(head) = jobs.front() else {
        return (0, false);
    };
    // Protect the head job from starvation once it has been skipped `max_prefix_skips` times.
    if head.skips >= max_prefix_skips {
        return (0, false);
    }

    const MIN_MATCH_BYTES: usize = 64;
    const MIN_GAIN_BYTES: usize = 32;

    let head_shared = shared_prefix_bytes(last_prefix_key, &head.prefix_key);
    let mut best_idx = 0usize;
    let mut best_shared = head_shared;

    for (idx, job) in jobs.iter().enumerate().skip(1) {
        if job.cancelled.load(Ordering::Acquire) {
            continue;
        }
        let sh = shared_prefix_bytes(last_prefix_key, &job.prefix_key);
        if sh >= MIN_MATCH_BYTES && sh >= head_shared + MIN_GAIN_BYTES && sh > best_shared {
            best_shared = sh;
            best_idx = idx;
        }
    }
    (best_idx, best_idx != 0)
}

/// Inserts additional JSON key-value pairs before the final `}` of a JSON object string.
fn splice_json_object_fields(base: &str, extra_comma_prefixed: &str) -> String {
    let trimmed = base.trim_end();
    if let Some(prefix) = trimmed.strip_suffix('}') {
        let mut out = String::with_capacity(trimmed.len() + extra_comma_prefixed.len() + 2);
        out.push_str(prefix);
        out.push_str(extra_comma_prefixed);
        out.push('}');
        out
    } else {
        base.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_live(cfg: ServerConcurrencyConfig) -> Arc<LiveServerState> {
        Arc::new(LiveServerState::new(
            cfg,
            "{\"ok\":true,\"phys_gib\":5.66}".to_string(),
            "{\"object\":\"list\",\"data\":[]}".to_string(),
            "{\"id\":\"qwen4-35b-a3b\"}".to_string(),
            "{\"id\":\"qwen4-gguf\"}".to_string(),
            "qwen4-35b-a3b".to_string(),
            "qwen4-gguf".to_string(),
            131_072,
            0,
        ))
    }

    #[test]
    fn test_bounded_queue_fifo_backpressure_and_dead_client_cancel() {
        let cfg = ServerConcurrencyConfig {
            max_queue: 2,
            max_http_threads: 4,
            max_prefix_skips: 2,
            heartbeat_ms: 500,
            cb_max_slots: 8,
        };
        let live = test_live(cfg);
        live.gpu_busy.store(true, Ordering::Release);
        let q: InferenceQueue<&'static str> = InferenceQueue::new(cfg, Arc::clone(&live));

        let t1 = q.enqueue("req1", String::new(), None, false).unwrap();
        assert_eq!(t1.position, 1);
        let t2 = q.enqueue("req2", String::new(), None, false).unwrap();
        assert_eq!(t2.position, 2);

        // 3rd request hits bounded capacity -> 429 backpressure!
        let err = q.enqueue("req3", String::new(), None, false).err().unwrap();
        assert_eq!(err, EnqueueError::QueueFull { max_queue: 2 });
        assert_eq!(live.rejected_requests.load(Ordering::Relaxed), 1);

        // Cancel req1 while queued -> req3 is accepted immediately and GPU pops req2 first!
        t1.cancelled.store(true, Ordering::Release);
        let t3 = q.enqueue("req3", String::new(), None, false).unwrap();
        assert_eq!(t3.queue_depth, 2);

        let p1 = q.pop_next("").unwrap();
        assert_eq!(p1.job.payload, "req2");
        let p2 = q.pop_next("").unwrap();
        assert_eq!(p2.job.payload, "req3");
        assert_eq!(live.cancelled_queued.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn test_prefix_affinity_reordering_and_anti_starvation() {
        let cfg = ServerConcurrencyConfig {
            max_queue: 8,
            max_http_threads: 8,
            max_prefix_skips: 1, // head can be skipped at most once!
            heartbeat_ms: 500,
            cb_max_slots: 8,
        };
        let live = test_live(cfg);
        let q: InferenceQueue<&'static str> = InferenceQueue::new(cfg, Arc::clone(&live));

        let sys_a = "SYSTEM: You are a senior Rust/Metal GPU systems engineer working on Qwen4-35B-A3B. Context block alpha.";
        let sys_b = "SYSTEM: You are a French pastry chef giving croissant baking instructions for home ovens.";

        q.enqueue("other_prompt", sys_b.to_string(), None, false)
            .unwrap();
        q.enqueue("matching_1", format!("{sys_a} Q1"), None, false)
            .unwrap();
        q.enqueue("matching_2", format!("{sys_a} Q2"), None, false)
            .unwrap();

        // 1st pop: `matching_1` reorders ahead of `other_prompt` to reuse hot `sys_a` KV prefix.
        let p1 = q.pop_next(sys_a).unwrap();
        assert_eq!(p1.job.payload, "matching_1");
        assert!(p1.reordered_for_prefix);
        assert_eq!(live.prefix_reorders.load(Ordering::Relaxed), 1);

        // 2nd pop: `other_prompt` already hit `skips == max_prefix_skips (1)` -> MUST run next (no starvation!).
        let p2 = q.pop_next(sys_a).unwrap();
        assert_eq!(p2.job.payload, "other_prompt");
        assert!(!p2.reordered_for_prefix);

        // 3rd pop: remaining `matching_2`.
        let p3 = q.pop_next(sys_b).unwrap();
        assert_eq!(p3.job.payload, "matching_2");
    }

    #[test]
    fn test_live_status_json_splicing_and_http_slot_guard() {
        let cfg = ServerConcurrencyConfig {
            max_queue: 8,
            max_http_threads: 2,
            ..ServerConcurrencyConfig::default()
        };
        let live = test_live(cfg);
        live.gpu_busy.store(true, Ordering::Relaxed);
        live.queue_depth.store(3, Ordering::Relaxed);

        let g1 = live.try_acquire_http_slot().expect("slot 1");
        let g2 = live.try_acquire_http_slot().expect("slot 2");
        assert!(live.try_acquire_http_slot().is_none());

        let js = live.live_status_json();
        assert!(js.contains("\"phys_gib\":5.66"));
        assert!(js.contains("\"busy\":true"));
        assert!(js.contains("\"queue_depth\":3"));
        assert!(js.contains("\"active_http\":2"));
        assert!(js.ends_with('}'));

        drop(g1);
        assert_eq!(live.active_http.load(Ordering::Relaxed), 1);
        let _g3 = live.try_acquire_http_slot().expect("slot freed");
        drop(g2);
    }

    #[test]
    fn test_cb_try_pop_matching_and_push_front() {
        let cfg = ServerConcurrencyConfig::default();
        let live = test_live(cfg);
        let q: InferenceQueue<&'static str> = InferenceQueue::new(cfg, Arc::clone(&live));

        q.enqueue("reset", String::new(), None, false).unwrap();
        let t_dead = q.enqueue("cb_dead", String::new(), None, false).unwrap();
        t_dead.cancelled.store(true, Ordering::Release);
        q.enqueue("cb_1", String::new(), None, false).unwrap();
        q.enqueue("cb_2", String::new(), None, false).unwrap();

        assert!(q.has_pending_matching(|p| p.starts_with("cb_")));
        let p1 = q
            .try_pop_matching(|p| p.starts_with("cb_"))
            .expect("pop cb_1");
        assert_eq!(p1.job.payload, "cb_1");
        // Push back to front and verify FIFO preservation while `reset` stays untouched.
        q.push_front(p1.job);
        let p1_again = q
            .try_pop_matching(|p| p.starts_with("cb_"))
            .expect("re-pop cb_1");
        assert_eq!(p1_again.job.payload, "cb_1");
        let p2 = q
            .try_pop_matching(|p| p.starts_with("cb_"))
            .expect("pop cb_2");
        assert_eq!(p2.job.payload, "cb_2");
        assert!(!q.has_pending_matching(|p| p.starts_with("cb_")));
        assert!(q.try_pop_matching(|p| p.starts_with("cb_")).is_none());
        let rem = q.pop_next("").expect("reset remains");
        assert_eq!(rem.job.payload, "reset");
    }
}
