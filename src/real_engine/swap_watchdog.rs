//! Dynamic macOS Swap-Pressure Watchdog with hysteresis, background prefetch throttling,
//! and safe `madvise(MADV_FREE)` cold-slab reclamation.
//!
//! All thresholds scale dynamically from detected `sys_total_bytes` and can be overridden via
//! `QWEN4_SWAP_*` environment variables (zero hard-coded machine assumptions).

use std::time::{Duration, Instant};

use crate::memory_budget::{GIB_U64, MIB_U64};
use crate::metal_backend::MacOsMemorySnapshot;

/// Qualitative macOS unified-memory / swap pressure tier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SwapPressureLevel {
    Normal,
    Warn,
    Critical,
}

impl SwapPressureLevel {
    #[inline]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::Warn => "warn",
            Self::Critical => "critical",
        }
    }
}

/// Configuration for [`SwapWatchdog`] derived dynamically from total system RAM + env overrides.
#[derive(Clone, Debug)]
pub struct SwapWatchdogConfig {
    pub enabled: bool,
    /// Swap usage triggering `Warn` (default: `max(4 GiB, sys_total / 3)`).
    pub warn_swap_bytes: u64,
    /// Swap usage triggering `Critical` (default: `max(6 GiB, sys_total * 42 / 100)`).
    pub crit_swap_bytes: u64,
    /// Available physical memory floor triggering `Warn` (default: `max(1.25 GiB, sys_total / 12)`).
    pub low_avail_bytes: u64,
    /// Maximum cold/speculative slab bytes to `madvise(MADV_FREE)` per `Critical` trim event.
    pub reclaim_target_bytes: usize,
    /// Minimum interval between consecutive cold-slab reclamation passes.
    pub reclaim_cooldown: Duration,
}

impl SwapWatchdogConfig {
    pub fn for_system(sys_total_bytes: u64) -> Self {
        let total = sys_total_bytes.max(8 * GIB_U64);
        let warn_swap_bytes = (total / 3).max(4 * GIB_U64);
        let crit_swap_bytes = ((total * 42) / 100).max(warn_swap_bytes + GIB_U64);
        let low_avail_bytes = (total / 12).max(1280 * MIB_U64);
        Self {
            enabled: true,
            warn_swap_bytes,
            crit_swap_bytes,
            low_avail_bytes,
            reclaim_target_bytes: (512 * MIB_U64) as usize,
            reclaim_cooldown: Duration::from_secs(15),
        }
    }

    pub fn from_env(sys_total_bytes: u64) -> Self {
        let mut cfg = Self::for_system(sys_total_bytes);
        if let Ok(v) = std::env::var("QWEN4_SWAP_WATCHDOG") {
            let s = v.trim().to_ascii_lowercase();
            cfg.enabled = !matches!(s.as_str(), "0" | "false" | "off" | "no");
        }
        if let Ok(v) = std::env::var("QWEN4_SWAP_WARN_GIB") {
            if let Ok(g) = v.trim().parse::<f64>() {
                if g.is_finite() && g >= 0.5 {
                    cfg.warn_swap_bytes = (g * GIB_U64 as f64) as u64;
                }
            }
        }
        if let Ok(v) = std::env::var("QWEN4_SWAP_CRIT_GIB") {
            if let Ok(g) = v.trim().parse::<f64>() {
                if g.is_finite() && g >= 1.0 {
                    cfg.crit_swap_bytes = (g * GIB_U64 as f64) as u64;
                }
            }
        }
        if cfg.crit_swap_bytes < cfg.warn_swap_bytes {
            cfg.crit_swap_bytes = cfg.warn_swap_bytes;
        }
        if let Ok(v) = std::env::var("QWEN4_AVAIL_LOW_GIB") {
            if let Ok(g) = v.trim().parse::<f64>() {
                if g.is_finite() && g >= 0.25 {
                    cfg.low_avail_bytes = (g * GIB_U64 as f64) as u64;
                }
            }
        }
        if let Ok(v) = std::env::var("QWEN4_SWAP_RECLAIM_MIB") {
            if let Ok(m) = v.trim().parse::<usize>() {
                cfg.reclaim_target_bytes = m.clamp(64, 4096) * (MIB_U64 as usize);
            }
        }
        if let Ok(v) = std::env::var("QWEN4_SWAP_RECLAIM_COOLDOWN_S") {
            if let Ok(s) = v.trim().parse::<u64>() {
                cfg.reclaim_cooldown = Duration::from_secs(s.clamp(1, 300));
            }
        }
        cfg
    }
}

/// Action decision returned by [`SwapWatchdog::evaluate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SwapWatchdogDecision {
    pub level: SwapPressureLevel,
    pub level_changed: bool,
    pub throttle_bg_prefetch: bool,
    pub should_reclaim_cold_pages: bool,
}

/// Telemetry snapshot for `/api/status`, OpenAI `timings`, and UI HUD.
#[derive(Clone, Copy, Debug)]
pub struct SwapWatchdogStats {
    pub enabled: bool,
    pub level: SwapPressureLevel,
    pub prefetch_throttled: bool,
    pub trim_events: u64,
    pub evicted_slots_total: u64,
    pub reclaimed_bytes_total: u64,
    pub warn_swap_gib: f64,
    pub crit_swap_gib: f64,
    pub last_swap_gib: f64,
    pub last_avail_gib: f64,
}

/// Stateful hysteresis controller protecting hot `Core + Protected SLRU` pages from macOS swap thrashing.
pub struct SwapWatchdog {
    cfg: SwapWatchdogConfig,
    level: SwapPressureLevel,
    prefetch_throttled: bool,
    last_reclaim_at: Option<Instant>,
    trim_events: u64,
    evicted_slots_total: u64,
    reclaimed_bytes_total: u64,
    last_swap_bytes: u64,
    last_avail_bytes: u64,
}

impl SwapWatchdog {
    pub fn new(cfg: SwapWatchdogConfig) -> Self {
        Self {
            cfg,
            level: SwapPressureLevel::Normal,
            prefetch_throttled: false,
            last_reclaim_at: None,
            trim_events: 0,
            evicted_slots_total: 0,
            reclaimed_bytes_total: 0,
            last_swap_bytes: 0,
            last_avail_bytes: 0,
        }
    }

    pub fn from_env(sys_total_bytes: u64) -> Self {
        Self::new(SwapWatchdogConfig::from_env(sys_total_bytes))
    }

    #[inline]
    pub fn prefetch_throttled(&self) -> bool {
        self.cfg.enabled && self.prefetch_throttled
    }

    #[inline]
    pub fn reclaim_target_bytes(&self) -> usize {
        self.cfg.reclaim_target_bytes
    }

    /// Evaluates live Mach VM metrics at timestamp `now` with hysteresis and cooldown.
    pub fn evaluate_at(
        &mut self,
        live: &MacOsMemorySnapshot,
        now: Instant,
    ) -> SwapWatchdogDecision {
        self.last_swap_bytes = live.swap_used_bytes;
        self.last_avail_bytes = live.sys_avail_bytes;

        if !self.cfg.enabled {
            self.level = SwapPressureLevel::Normal;
            self.prefetch_throttled = false;
            return SwapWatchdogDecision {
                level: SwapPressureLevel::Normal,
                level_changed: false,
                throttle_bg_prefetch: false,
                should_reclaim_cold_pages: false,
            };
        }

        let prev = self.level;
        let crit_avail = (self.cfg.low_avail_bytes * 65) / 100;
        let warn_clear_swap = (self.cfg.warn_swap_bytes * 85) / 100;
        let warn_clear_avail = (self.cfg.low_avail_bytes * 125) / 100;
        let crit_clear_swap = (self.cfg.crit_swap_bytes * 90) / 100;

        let is_crit_now =
            live.swap_used_bytes >= self.cfg.crit_swap_bytes || live.sys_avail_bytes <= crit_avail;
        let is_warn_now = live.swap_used_bytes >= self.cfg.warn_swap_bytes
            || live.sys_avail_bytes <= self.cfg.low_avail_bytes;

        let next = match prev {
            SwapPressureLevel::Normal => {
                if is_crit_now {
                    SwapPressureLevel::Critical
                } else if is_warn_now {
                    SwapPressureLevel::Warn
                } else {
                    SwapPressureLevel::Normal
                }
            }
            SwapPressureLevel::Warn => {
                if is_crit_now {
                    SwapPressureLevel::Critical
                } else if live.swap_used_bytes < warn_clear_swap
                    && live.sys_avail_bytes > warn_clear_avail
                {
                    SwapPressureLevel::Normal
                } else {
                    SwapPressureLevel::Warn
                }
            }
            SwapPressureLevel::Critical => {
                if is_crit_now {
                    SwapPressureLevel::Critical
                } else if live.swap_used_bytes < warn_clear_swap
                    && live.sys_avail_bytes > warn_clear_avail
                {
                    SwapPressureLevel::Normal
                } else if live.swap_used_bytes < crit_clear_swap
                    && live.sys_avail_bytes > self.cfg.low_avail_bytes
                {
                    SwapPressureLevel::Warn
                } else {
                    SwapPressureLevel::Critical
                }
            }
        };

        self.level = next;
        self.prefetch_throttled = !matches!(next, SwapPressureLevel::Normal);

        let cooldown_ok = self
            .last_reclaim_at
            .map(|t| now.saturating_duration_since(t) >= self.cfg.reclaim_cooldown)
            .unwrap_or(true);
        let should_reclaim = matches!(next, SwapPressureLevel::Critical) && cooldown_ok;

        SwapWatchdogDecision {
            level: next,
            level_changed: next != prev,
            throttle_bg_prefetch: self.prefetch_throttled,
            should_reclaim_cold_pages: should_reclaim,
        }
    }

    pub fn evaluate(&mut self, live: &MacOsMemorySnapshot) -> SwapWatchdogDecision {
        self.evaluate_at(live, Instant::now())
    }

    /// Records a completed cold-slab `madvise(MADV_FREE)` reclamation pass.
    pub fn record_reclaim(&mut self, evicted_slots: usize, reclaimed_bytes: usize, now: Instant) {
        self.last_reclaim_at = Some(now);
        if reclaimed_bytes > 0 || evicted_slots > 0 {
            self.trim_events += 1;
            self.evicted_slots_total += evicted_slots as u64;
            self.reclaimed_bytes_total += reclaimed_bytes as u64;
        }
    }

    pub fn stats(&self) -> SwapWatchdogStats {
        let gib = GIB_U64 as f64;
        SwapWatchdogStats {
            enabled: self.cfg.enabled,
            level: self.level,
            prefetch_throttled: self.prefetch_throttled(),
            trim_events: self.trim_events,
            evicted_slots_total: self.evicted_slots_total,
            reclaimed_bytes_total: self.reclaimed_bytes_total,
            warn_swap_gib: self.cfg.warn_swap_bytes as f64 / gib,
            crit_swap_gib: self.cfg.crit_swap_bytes as f64 / gib,
            last_swap_gib: self.last_swap_bytes as f64 / gib,
            last_avail_gib: self.last_avail_bytes as f64 / gib,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snap(swap_gib: f64, avail_gib: f64) -> MacOsMemorySnapshot {
        MacOsMemorySnapshot {
            phys_footprint_bytes: 6 * GIB_U64,
            resident_rss_bytes: 6 * GIB_U64,
            metal_allocated_bytes: 5 * GIB_U64,
            sys_avail_bytes: (avail_gib * GIB_U64 as f64) as u64,
            sys_total_bytes: 18 * GIB_U64,
            wired_bytes: 4 * GIB_U64,
            compressor_bytes: 2 * GIB_U64,
            swap_used_bytes: (swap_gib * GIB_U64 as f64) as u64,
        }
    }

    #[test]
    fn hysteresis_and_cooldown_behave_cleanly() {
        let cfg = SwapWatchdogConfig::for_system(18 * GIB_U64);
        // 18 GiB -> warn = 6.0 GiB, crit = 7.56 GiB, low_avail = 1.5 GiB
        let mut wd = SwapWatchdog::new(cfg);
        let t0 = Instant::now();

        let d0 = wd.evaluate_at(&snap(2.0, 6.0), t0);
        assert_eq!(d0.level, SwapPressureLevel::Normal);
        assert!(!d0.throttle_bg_prefetch);
        assert!(!d0.should_reclaim_cold_pages);

        let d1 = wd.evaluate_at(&snap(6.5, 3.0), t0 + Duration::from_secs(1));
        assert_eq!(d1.level, SwapPressureLevel::Warn);
        assert!(d1.throttle_bg_prefetch);
        assert!(!d1.should_reclaim_cold_pages);

        // Mild drop inside hysteresis band stays Warn (no flapping)
        let d2 = wd.evaluate_at(&snap(5.5, 3.0), t0 + Duration::from_secs(2));
        assert_eq!(d2.level, SwapPressureLevel::Warn);

        // Crossing critical triggers reclaim immediately
        let d3 = wd.evaluate_at(&snap(8.2, 2.0), t0 + Duration::from_secs(3));
        assert_eq!(d3.level, SwapPressureLevel::Critical);
        assert!(d3.should_reclaim_cold_pages);
        wd.record_reclaim(120, 140 * MIB_U64 as usize, t0 + Duration::from_secs(3));

        // Cooldown prevents repeated trimming immediately
        let d4 = wd.evaluate_at(&snap(8.5, 2.0), t0 + Duration::from_secs(5));
        assert_eq!(d4.level, SwapPressureLevel::Critical);
        assert!(!d4.should_reclaim_cold_pages);

        // After cooldown expires, reclaim is allowed again
        let d5 = wd.evaluate_at(&snap(8.5, 2.0), t0 + Duration::from_secs(25));
        assert!(d5.should_reclaim_cold_pages);

        // Dropping well below warn threshold clears back to Normal
        let d6 = wd.evaluate_at(&snap(3.0, 5.0), t0 + Duration::from_secs(30));
        assert_eq!(d6.level, SwapPressureLevel::Normal);
        assert!(!d6.throttle_bg_prefetch);
    }

    #[test]
    fn disabled_watchdog_never_throttles_or_reclaims() {
        let mut cfg = SwapWatchdogConfig::for_system(18 * GIB_U64);
        cfg.enabled = false;
        let mut wd = SwapWatchdog::new(cfg);
        let d = wd.evaluate(&snap(12.0, 0.3));
        assert_eq!(d.level, SwapPressureLevel::Normal);
        assert!(!d.throttle_bg_prefetch);
        assert!(!d.should_reclaim_cold_pages);
    }
}
