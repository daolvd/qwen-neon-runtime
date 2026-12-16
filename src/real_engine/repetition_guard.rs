//! Automatic Top-K repetition, `<think>` phase, and uncertainty escalation guard
//! (`Top-4 → Top-8 → Top-6` + per-step Uncertainty-Gated micro-boost).
//!
//! When running MoE decode at reduced active experts (`verify_top_k < TOP_K_EXPERTS`,
//! e.g. `Top-4` for `~40 tok/s` and `~2.7 MiB/t` NVMe I/O), complex spatial/coding
//! prompts under greedy decoding can drift in two ways:
//! 1. **Early `<think>` KV pollution / verbatim loops:** staying at `Top-4` for too
//!    long inside `<think>` seeds meandering or looping thoughts into KV/GDN state.
//! 2. **Long-code state drift:** dropping straight back to loose `Top-4` during a
//!    300-line stateful script causes variable/symbol tracking slips.
//!
//! [`RepetitionTopKEscalator`] solves both with **zero heap allocations** (`< 5 µs/step`):
//! 1. **Phase-Aware `<think>` cap & Verbatim Loop Guard:** catches verbatim loops
//!    immediately and caps low-K `<think>` at `max_think_tokens_low_k` (default `320`,
//!    preserving `0` overhead on easy prompts whose `<think>` is `130–200` tokens) so
//!    `Top-8` engages *before* KV cache gets polluted.
//! 2. **Soft-Step Cooldown (`Top-4 → Top-8 → Top-6`):** once a turn proves hard enough
//!    to require `Top-8` rescue, cooling down settles on `post_escalation_floor_top_k`
//!    (`6`, tighter `tau_sync = 0.115` + ranks 5–6 active) rather than plunging back
//!    to `Top-4`. A 2nd major escalation locks `STICKY Top-8`.
//! 3. **Uncertainty-Gated Micro-Boost (`0 ms` live signals):** consumes each verify
//!    pass's existing `shortlist_hit` (`z_max >= 8.5 && margin >= 3.5`) and speculative
//!    `accepted / drafted` count, briefly bumping to `Top-8` for `24` tokens on hard
//!    decision points without adding `rep_penalty` noise or counting toward sticky lock.

use std::fmt;

use crate::tokenizer_qwen4::{TOK_THINK_CLOSE, TOK_THINK_OPEN};

use super::config::TOP_K_EXPERTS;

/// Per-step model confidence telemetry from the latest verify pass (`0 ms` overhead).
#[derive(Clone, Copy, Debug)]
pub struct StepUncertainty {
    /// True when the fast 49K shortlist LM head resolved with high confidence
    /// (`z_max >= 8.5 && margin >= 3.5`); false when full-248K fallback triggered.
    pub shortlist_hit: bool,
    /// Number of speculative draft tokens evaluated in this verify pass (`0` if non-speculative).
    pub drafted: usize,
    /// Number of speculative draft tokens accepted in this verify pass (`0..=drafted`).
    pub accepted: usize,
}

impl Default for StepUncertainty {
    fn default() -> Self {
        Self {
            shortlist_hit: true,
            drafted: 0,
            accepted: 0,
        }
    }
}

/// Runtime configuration for [`RepetitionTopKEscalator`].
///
/// Defaults are centralized here and overridable via environment variables:
/// - `QWEN4_AUTO_TOPK_ESCALATE=0` disables automatic escalation.
/// - `QWEN4_AUTO_TOPK_TARGET=<1..=8>` sets the escalated Top-K target (default `TOP_K_EXPERTS`).
/// - `QWEN4_AUTO_TOPK_THINK_CAP=<tokens>` sets the low-K `<think>` token cap (`0` disables, default `320`).
/// - `QWEN4_AUTO_TOPK_FLOOR=<1..=8>` sets the soft post-escalation cooldown floor (default `6`).
/// - `QWEN4_AUTO_TOPK_UNCERTAINTY=0` disables per-step uncertainty micro-boosts.
#[derive(Clone, Copy, Debug)]
pub struct TopKEscalationConfig {
    /// Master switch for automatic low-K → high-K escalation.
    pub enabled: bool,
    /// Target active experts when escalated (clamped to `1..=TOP_K_EXPERTS`).
    pub target_top_k: usize,
    /// Minimum Top-K floor kept after a turn has required a major `<think>`/loop escalation.
    pub post_escalation_floor_top_k: usize,
    /// Trailing token window scanned for repetition patterns (tokens).
    pub scan_window: usize,
    /// Maximum period (tokens) checked for consecutive `short_period_reps` loops.
    pub short_period_max: usize,
    /// Consecutive repetitions required for a short-period loop.
    pub short_period_reps: usize,
    /// Minimum period (tokens) checked for `2x` consecutive loops inside `<think>`.
    pub long_period_min_think: usize,
    /// Minimum period (tokens) checked for `2x` consecutive loops outside `<think>`.
    pub long_period_min_body: usize,
    /// Maximum period (tokens) checked for `2x` consecutive loops.
    pub long_period_max: usize,
    /// Trailing N-gram length (tokens) that triggers on 2nd appearance inside `<think>`.
    pub think_ngram_len: usize,
    /// Trailing N-gram length (tokens) that triggers outside `<think>` after `body_ngram_min_prior_matches`.
    pub body_ngram_len: usize,
    /// Number of non-overlapping prior matches required outside `<think>` (`2` = 3rd total occurrence).
    pub body_ngram_min_prior_matches: usize,
    /// Maximum `<think>` tokens allowed at `base_top_k < target_top_k` before early Top-8 upgrade (`0` disables).
    pub max_think_tokens_low_k: usize,
    /// Clean tokens required after `</think>` before cooling down to `floor_top_k`.
    pub post_think_cooldown_tokens: usize,
    /// Clean tokens required after a body-triggered escalation before cooling down.
    pub body_cooldown_tokens: usize,
    /// Number of major escalations in one turn after which `target_top_k` becomes sticky.
    pub sticky_after_escalations: usize,
    /// Temporary `rep_penalty` delta added right after a `<think>` verbatim loop trigger.
    pub think_rep_boost_delta: f32,
    /// Duration (tokens) of the `<think>` escape `rep_penalty` boost.
    pub think_rep_boost_tokens: usize,
    /// Temporary `rep_penalty` delta added right after a body verbatim loop trigger.
    pub body_rep_boost_delta: f32,
    /// Duration (tokens) of the body escape `rep_penalty` boost.
    pub body_rep_boost_tokens: usize,
    /// Upper clamp on boosted `rep_penalty` to protect syntax diversity.
    pub max_effective_rep_penalty: f32,
    /// Enable per-step Uncertainty-Gated micro-boost (`shortlist_hit` + MTP reject streak).
    pub uncertainty_gate_enabled: bool,
    /// Consecutive speculative `0`-accepted passes required to trigger an uncertainty micro-boost.
    pub uncertainty_reject_streak_trigger: usize,
    /// Number of tokens kept at `target_top_k` per uncertainty micro-boost window.
    pub uncertainty_boost_tokens: usize,
    /// Enable reverse down-shift from `Top-8` (`Top-8 -> Top-6 -> Top-4`) on high-confidence
    /// boilerplate streaks outside `<think>`, with instant `0`-lag snap-back to `Top-8`.
    pub downshift_enabled: bool,
    /// Intermediate Top-K used on medium-confidence streaks in reverse down-shift mode.
    pub downshift_mid_top_k: usize,
    /// Fastest Top-K used on sustained high-confidence boilerplate streaks in reverse down-shift mode.
    pub downshift_fast_top_k: usize,
    /// Consecutive confident passes (`shortlist_hit && accepted >= 2`) before dropping `8 -> 6`.
    pub downshift_mid_streak: usize,
    /// Consecutive confident passes (latest `accepted >= 3`) before dropping `6 -> 4`.
    pub downshift_fast_streak: usize,
}

impl Default for TopKEscalationConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            target_top_k: TOP_K_EXPERTS,
            post_escalation_floor_top_k: 6,
            scan_window: 384,
            short_period_max: 9,
            short_period_reps: 3,
            long_period_min_think: 8,
            long_period_min_body: 10,
            long_period_max: 160,
            think_ngram_len: 14,
            body_ngram_len: 18,
            body_ngram_min_prior_matches: 2,
            max_think_tokens_low_k: 320,
            post_think_cooldown_tokens: 64,
            body_cooldown_tokens: 128,
            sticky_after_escalations: 2,
            think_rep_boost_delta: 0.12,
            think_rep_boost_tokens: 36,
            body_rep_boost_delta: 0.08,
            body_rep_boost_tokens: 24,
            max_effective_rep_penalty: 1.25,
            uncertainty_gate_enabled: true,
            uncertainty_reject_streak_trigger: 2,
            uncertainty_boost_tokens: 24,
            downshift_enabled: true,
            downshift_mid_top_k: 7,
            downshift_fast_top_k: 6,
            downshift_mid_streak: 4,
            downshift_fast_streak: 8,
        }
    }
}

impl TopKEscalationConfig {
    /// Builds a configuration starting from [`Default`] with optional environment overrides.
    pub fn from_env() -> Self {
        let mut cfg = Self::default();
        if let Ok(raw) = std::env::var("QWEN4_AUTO_TOPK_ESCALATE") {
            let v = raw.trim().to_ascii_lowercase();
            cfg.enabled = !matches!(v.as_str(), "0" | "false" | "off" | "no");
        }
        if let Ok(raw) = std::env::var("QWEN4_AUTO_TOPK_TARGET") {
            if let Ok(k) = raw.trim().parse::<usize>() {
                cfg.target_top_k = k.clamp(1, TOP_K_EXPERTS);
            }
        }
        if let Ok(raw) = std::env::var("QWEN4_AUTO_TOPK_THINK_CAP") {
            if let Ok(cap) = raw.trim().parse::<usize>() {
                cfg.max_think_tokens_low_k = cap;
            }
        }
        if let Ok(raw) = std::env::var("QWEN4_AUTO_TOPK_FLOOR") {
            if let Ok(floor_k) = raw.trim().parse::<usize>() {
                cfg.post_escalation_floor_top_k = floor_k.clamp(1, cfg.target_top_k);
            }
        }
        if let Ok(raw) = std::env::var("QWEN4_AUTO_TOPK_UNCERTAINTY") {
            let v = raw.trim().to_ascii_lowercase();
            cfg.uncertainty_gate_enabled = !matches!(v.as_str(), "0" | "false" | "off" | "no");
        }
        if let Ok(raw) = std::env::var("QWEN4_AUTO_TOPK_DOWNSHIFT") {
            let v = raw.trim().to_ascii_lowercase();
            cfg.downshift_enabled = matches!(v.as_str(), "1" | "true" | "on" | "yes");
        }
        if let Ok(raw) = std::env::var("QWEN4_AUTO_TOPK_DOWNSHIFT_MID") {
            if let Ok(k) = raw.trim().parse::<usize>() {
                cfg.downshift_mid_top_k = k.clamp(1, cfg.target_top_k);
            }
        }
        if let Ok(raw) = std::env::var("QWEN4_AUTO_TOPK_DOWNSHIFT_FLOOR") {
            if let Ok(k) = raw.trim().parse::<usize>() {
                cfg.downshift_fast_top_k = k.clamp(1, cfg.downshift_mid_top_k);
            }
        }
        cfg
    }
}

/// Specific signal that caused a major escalation to `target_top_k`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EscalationReason {
    /// Short consecutive repeating cycle (`period` tokens repeated `reps` times).
    ShortPeriodLoop { period: usize, reps: usize },
    /// Longer consecutive repeating cycle (`period` tokens repeated `2x`).
    LongPeriodLoop { period: usize },
    /// Non-adjacent `ngram`-token phrase repeated inside `<think>`.
    ThinkPhraseRepeat { ngram: usize },
    /// Non-adjacent `ngram`-token phrase repeated multiple times in answer/code body.
    BodyPhraseRepeat { ngram: usize, prior_matches: usize },
    /// `<think>` ran longer than `max_think_tokens_low_k` without closing `</think>`.
    ThinkBudgetCap { think_tokens: usize },
}

impl EscalationReason {
    /// Short machine-readable tag suitable for SSE telemetry and logs.
    pub fn tag(self) -> &'static str {
        match self {
            Self::ShortPeriodLoop { .. } => "short_period_loop",
            Self::LongPeriodLoop { .. } => "long_period_loop",
            Self::ThinkPhraseRepeat { .. } => "think_phrase_repeat",
            Self::BodyPhraseRepeat { .. } => "body_phrase_repeat",
            Self::ThinkBudgetCap { .. } => "think_budget_cap",
        }
    }
}

impl fmt::Display for EscalationReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::ShortPeriodLoop { period, reps } => {
                write!(f, "short-period loop (p={period}, {reps}x)")
            }
            Self::LongPeriodLoop { period } => write!(f, "long-period loop (p={period}, 2x)"),
            Self::ThinkPhraseRepeat { ngram } => write!(f, "<think> {ngram}-tok phrase repeat"),
            Self::BodyPhraseRepeat {
                ngram,
                prior_matches,
            } => write!(f, "body {ngram}-tok phrase repeat ({}x)", prior_matches + 1),
            Self::ThinkBudgetCap { think_tokens } => {
                write!(
                    f,
                    "<think> early phase cap ({think_tokens} tok at low Top-K)"
                )
            }
        }
    }
}

/// Major state transition emitted by [`RepetitionTopKEscalator::observe_step`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EscalationEvent {
    Escalated {
        from_k: usize,
        to_k: usize,
        reason: EscalationReason,
        at_token: usize,
        sticky: bool,
    },
    Deescalated {
        from_k: usize,
        to_k: usize,
        at_token: usize,
    },
}

/// Zero-allocation per-turn controller combining Phase-Aware `<think>` cap,
/// verbatim loop guard, soft-step cooldown (`Top-4 → Top-8 → Top-6`), and
/// per-step Uncertainty-Gated micro-boosts.
pub struct RepetitionTopKEscalator {
    cfg: TopKEscalationConfig,
    base_top_k: usize,
    floor_top_k: usize,
    active_top_k: usize,
    in_think: bool,
    think_tokens: usize,
    escalated: bool,
    sticky_locked: bool,
    escalation_count: usize,
    escalated_tokens: usize,
    clean_tokens_since_trigger: usize,
    triggered_in_think: bool,
    think_cap_fired: bool,
    rep_boost_remaining: usize,
    rep_boost_delta: f32,
    last_reason: Option<EscalationReason>,
    // Per-step Uncertainty-Gated micro-boost state (orthogonal to major loop/think escalation).
    reject_streak: usize,
    uncertainty_boost_remaining: usize,
    uncertainty_boosts: usize,
    uncertainty_boost_tokens: usize,
    // Reverse Down-Shift (`Top-8 -> Top-6 -> Top-4`) state when starting from `Top-8`.
    confident_streak: usize,
    downshift_count: usize,
    downshifted_tokens: usize,
}

impl RepetitionTopKEscalator {
    /// Creates a new escalator using [`TopKEscalationConfig::from_env`].
    pub fn new(base_top_k: usize, initial_in_think: bool) -> Self {
        Self::with_config(
            base_top_k,
            initial_in_think,
            TopKEscalationConfig::from_env(),
        )
    }

    /// Creates a new escalator using [`TopKEscalationConfig::from_env`] with an explicit
    /// per-request switch for Reverse Down-Shift (`Top-8 -> Top-7 -> Top-6`).
    pub fn new_with_downshift(
        base_top_k: usize,
        initial_in_think: bool,
        allow_downshift: bool,
    ) -> Self {
        let mut cfg = TopKEscalationConfig::from_env();
        cfg.downshift_enabled = allow_downshift && cfg.enabled;
        Self::with_config(base_top_k, initial_in_think, cfg)
    }

    /// Creates a new escalator with an explicit [`TopKEscalationConfig`].
    pub fn with_config(
        base_top_k: usize,
        initial_in_think: bool,
        mut cfg: TopKEscalationConfig,
    ) -> Self {
        cfg.target_top_k = cfg.target_top_k.clamp(1, TOP_K_EXPERTS);
        cfg.post_escalation_floor_top_k =
            cfg.post_escalation_floor_top_k.clamp(1, cfg.target_top_k);
        cfg.downshift_mid_top_k = cfg.downshift_mid_top_k.clamp(1, cfg.target_top_k);
        cfg.downshift_fast_top_k = cfg.downshift_fast_top_k.clamp(1, cfg.downshift_mid_top_k);
        let clamped_base = base_top_k.clamp(1, TOP_K_EXPERTS);
        Self {
            cfg,
            base_top_k: clamped_base,
            floor_top_k: clamped_base,
            active_top_k: clamped_base,
            in_think: initial_in_think,
            think_tokens: 0,
            escalated: false,
            sticky_locked: false,
            escalation_count: 0,
            escalated_tokens: 0,
            clean_tokens_since_trigger: 0,
            triggered_in_think: false,
            think_cap_fired: false,
            rep_boost_remaining: 0,
            rep_boost_delta: 0.0,
            last_reason: None,
            reject_streak: 0,
            uncertainty_boost_remaining: 0,
            uncertainty_boosts: 0,
            uncertainty_boost_tokens: 0,
            confident_streak: 0,
            downshift_count: 0,
            downshifted_tokens: 0,
        }
    }

    #[inline]
    pub fn base_top_k(&self) -> usize {
        self.base_top_k
    }

    /// Current non-escalated baseline Top-K (`base_top_k` initially, elevated to
    /// `post_escalation_floor_top_k` after a major `<think>` or loop rescue).
    #[inline]
    pub fn floor_top_k(&self) -> usize {
        self.floor_top_k
    }

    #[inline]
    pub fn active_top_k(&self) -> usize {
        self.active_top_k
    }

    /// True when either major escalation OR an uncertainty micro-boost is currently at `target_top_k`.
    #[inline]
    pub fn is_escalated(&self) -> bool {
        self.escalated
    }

    /// True when currently inside a temporary Uncertainty-Gated `Top-8` micro-boost (not major escalation).
    #[inline]
    pub fn is_uncertainty_boosted(&self) -> bool {
        !self.escalated && self.uncertainty_boost_remaining > 0
    }

    #[inline]
    pub fn is_sticky(&self) -> bool {
        self.sticky_locked
    }

    #[inline]
    pub fn is_in_think(&self) -> bool {
        self.in_think
    }

    #[inline]
    pub fn escalation_count(&self) -> usize {
        self.escalation_count
    }

    #[inline]
    pub fn escalated_tokens(&self) -> usize {
        self.escalated_tokens
    }

    #[inline]
    pub fn uncertainty_boosts(&self) -> usize {
        self.uncertainty_boosts
    }

    #[inline]
    pub fn uncertainty_boost_tokens(&self) -> usize {
        self.uncertainty_boost_tokens
    }

    /// True when Reverse Down-Shift mode is currently running below `base_top_k` (e.g. `8 -> 6/4`).
    #[inline]
    pub fn is_downshifted(&self) -> bool {
        self.active_top_k < self.base_top_k
    }

    #[inline]
    pub fn downshift_enabled(&self) -> bool {
        self.cfg.downshift_enabled
    }

    #[inline]
    pub fn downshift_count(&self) -> usize {
        self.downshift_count
    }

    #[inline]
    pub fn downshifted_tokens(&self) -> usize {
        self.downshifted_tokens
    }

    #[inline]
    pub fn last_reason(&self) -> Option<EscalationReason> {
        self.last_reason
    }

    /// Returns whether a temporary loop-escape `rep_penalty` boost is currently active.
    #[inline]
    pub fn has_rep_boost(&self) -> bool {
        self.rep_boost_remaining > 0 && self.rep_boost_delta > 0.0
    }

    /// Computes the effective `rep_penalty` for the next decode/sampling step.
    #[inline]
    pub fn effective_rep_penalty(&self, base_rep_penalty: f32) -> f32 {
        if self.has_rep_boost() {
            (base_rep_penalty.max(1.0) + self.rep_boost_delta)
                .min(self.cfg.max_effective_rep_penalty)
                .max(base_rep_penalty)
        } else {
            base_rep_penalty
        }
    }

    /// Convenience wrapper for [`Self::observe_step`] when no per-step uncertainty metadata is provided.
    pub fn observe(&mut self, generated: &[u32], new_count: usize) -> Option<EscalationEvent> {
        self.observe_step(generated, new_count, StepUncertainty::default())
    }

    /// Observes `new_count` newly appended tokens at the tail of `generated` along with
    /// the verify pass's [`StepUncertainty`] telemetry.
    ///
    /// Performs **zero heap allocations** and returns `Some(EscalationEvent)` when a major
    /// escalation or cool-down transition occurs.
    pub fn observe_step(
        &mut self,
        generated: &[u32],
        new_count: usize,
        step_unc: StepUncertainty,
    ) -> Option<EscalationEvent> {
        if new_count == 0 || generated.is_empty() {
            return None;
        }
        let added = new_count.min(generated.len());
        let prev_len = generated.len() - added;

        if self.escalated {
            self.escalated_tokens += added;
            self.rep_boost_remaining = self.rep_boost_remaining.saturating_sub(added);
        } else if self.uncertainty_boost_remaining > 0 {
            self.uncertainty_boost_tokens += added;
            self.uncertainty_boost_remaining =
                self.uncertainty_boost_remaining.saturating_sub(added);
        } else if self.active_top_k < self.base_top_k {
            self.downshifted_tokens += added;
        }

        let can_upshift = self.cfg.enabled && self.base_top_k < self.cfg.target_top_k;
        let can_downshift = self.cfg.enabled
            && self.cfg.downshift_enabled
            && self.base_top_k >= self.cfg.target_top_k;
        let mut verbatim_hit: Option<EscalationReason> = None;

        for idx in prev_len..generated.len() {
            let tok = generated[idx];
            if tok == TOK_THINK_OPEN {
                self.in_think = true;
            } else if tok == TOK_THINK_CLOSE {
                self.in_think = false;
                // Immediately restore user's exact `rep_penalty` when entering answer/code.
                self.rep_boost_remaining = 0;
            } else if self.in_think {
                self.think_tokens += 1;
            }

            if (can_upshift || can_downshift) && verbatim_hit.is_none() {
                verbatim_hit = detect_verbatim_loop(&generated[..=idx], self.in_think, &self.cfg);
            }
        }

        // Reverse Down-Shift path (`Top-8 -> Top-6 -> Top-4` on high-confidence boilerplate streaks
        // outside `<think>`, with instant `0`-lag snap-back to `Top-8` on any miss/loop/`<think>`).
        // Note: on speculative passes, `step_unc.shortlist_hit` reflects the *terminal* slot where
        // the draft tree stopped, so `accepted >= 2` (exact match of >=2 consecutive 1-layer Q2
        // MTP draft tokens) is itself a high-confidence boilerplate signal!
        if can_downshift {
            if self.in_think
                || verbatim_hit.is_some()
                || step_unc.drafted == 0
                || step_unc.accepted == 0
            {
                self.confident_streak = 0;
                self.active_top_k = self.base_top_k;
                if verbatim_hit.is_some() {
                    self.rep_boost_remaining = if self.in_think {
                        self.cfg.think_rep_boost_tokens
                    } else {
                        self.cfg.body_rep_boost_tokens
                    };
                    self.rep_boost_delta = if self.in_think {
                        self.cfg.think_rep_boost_delta
                    } else {
                        self.cfg.body_rep_boost_delta
                    };
                }
                return None;
            }

            if step_unc.accepted >= 2 || (step_unc.accepted == 1 && step_unc.shortlist_hit) {
                self.confident_streak += 1;
                let desired_k = if self.confident_streak >= self.cfg.downshift_fast_streak
                    && step_unc.accepted >= 3
                {
                    self.cfg.downshift_fast_top_k.min(self.base_top_k)
                } else if self.confident_streak >= self.cfg.downshift_mid_streak {
                    self.cfg.downshift_mid_top_k.min(self.base_top_k)
                } else {
                    self.active_top_k
                };
                if desired_k < self.active_top_k {
                    if self.active_top_k == self.base_top_k {
                        self.downshift_count += 1;
                    }
                    // Step down gradually by at most 1 rank per transition (e.g. 8 -> 7 -> 6).
                    self.active_top_k = self.active_top_k.saturating_sub(1).max(desired_k);
                }
            } else {
                // `accepted == 1 && !shortlist_hit`: mild doubt — step back up gently by +1 rank.
                self.confident_streak = self.confident_streak.saturating_sub(2);
                if self.active_top_k < self.base_top_k {
                    self.active_top_k = (self.active_top_k + 1).min(self.base_top_k);
                }
            }
            return None;
        }

        if !can_upshift {
            return None;
        }

        // Update consecutive zero-accept speculative streak for Uncertainty-Gated micro-boost.
        let mut uncertainty_triggered = false;
        if self.cfg.uncertainty_gate_enabled && self.cfg.uncertainty_boost_tokens > 0 {
            let zero_accept_spec = step_unc.drafted > 0 && step_unc.accepted == 0;
            if zero_accept_spec {
                self.reject_streak += 1;
            } else {
                self.reject_streak = 0;
            }
            let hard_single_stall = zero_accept_spec && !step_unc.shortlist_hit;
            let streak_hit = self.cfg.uncertainty_reject_streak_trigger > 0
                && self.reject_streak >= self.cfg.uncertainty_reject_streak_trigger;
            if hard_single_stall || streak_hit {
                uncertainty_triggered = true;
            }
        }

        let detected = if verbatim_hit.is_some() {
            verbatim_hit
        } else if !self.escalated
            && !self.think_cap_fired
            && self.in_think
            && self.cfg.max_think_tokens_low_k > 0
            && self.think_tokens >= self.cfg.max_think_tokens_low_k
        {
            Some(EscalationReason::ThinkBudgetCap {
                think_tokens: self.think_tokens,
            })
        } else {
            None
        };

        if !self.escalated {
            if let Some(reason) = detected {
                let from_k = self.floor_top_k;
                self.escalated = true;
                self.uncertainty_boost_remaining = 0;
                self.floor_top_k = self
                    .base_top_k
                    .max(self.cfg.post_escalation_floor_top_k)
                    .min(self.cfg.target_top_k);
                self.active_top_k = self.cfg.target_top_k;
                self.escalation_count += 1;
                self.triggered_in_think = self.in_think;
                self.clean_tokens_since_trigger = 0;
                self.last_reason = Some(reason);

                if matches!(reason, EscalationReason::ThinkBudgetCap { .. }) {
                    self.think_cap_fired = true;
                    self.rep_boost_remaining = 0;
                    self.rep_boost_delta = 0.0;
                } else if self.in_think {
                    self.rep_boost_remaining = self.cfg.think_rep_boost_tokens;
                    self.rep_boost_delta = self.cfg.think_rep_boost_delta;
                } else {
                    self.rep_boost_remaining = self.cfg.body_rep_boost_tokens;
                    self.rep_boost_delta = self.cfg.body_rep_boost_delta;
                }

                if self.cfg.sticky_after_escalations > 0
                    && self.escalation_count >= self.cfg.sticky_after_escalations
                {
                    self.sticky_locked = true;
                }

                return Some(EscalationEvent::Escalated {
                    from_k,
                    to_k: self.active_top_k,
                    reason,
                    at_token: generated.len(),
                    sticky: self.sticky_locked,
                });
            }

            // Not in major escalation: apply or retire Uncertainty-Gated micro-boost.
            if self.floor_top_k < self.cfg.target_top_k {
                if uncertainty_triggered {
                    if self.uncertainty_boost_remaining == 0 {
                        self.uncertainty_boosts += 1;
                    }
                    self.uncertainty_boost_remaining = self.cfg.uncertainty_boost_tokens;
                    self.active_top_k = self.cfg.target_top_k;
                } else if self.uncertainty_boost_remaining == 0 {
                    self.active_top_k = self.floor_top_k;
                }
            } else {
                self.active_top_k = self.floor_top_k;
            }
            return None;
        }

        // Already in major escalation at `target_top_k`.
        if verbatim_hit.is_some() {
            self.clean_tokens_since_trigger = 0;
            if self.rep_boost_remaining == 0 {
                if self.in_think {
                    self.rep_boost_remaining = (self.cfg.think_rep_boost_tokens / 2).max(16);
                    self.rep_boost_delta = self.cfg.think_rep_boost_delta;
                } else {
                    self.rep_boost_remaining = (self.cfg.body_rep_boost_tokens / 2).max(12);
                    self.rep_boost_delta = self.cfg.body_rep_boost_delta;
                }
            }
            return None;
        }

        if self.sticky_locked || self.floor_top_k >= self.cfg.target_top_k {
            return None;
        }

        if self.triggered_in_think {
            if self.in_think {
                self.clean_tokens_since_trigger = 0;
                return None;
            }
            self.clean_tokens_since_trigger += added;
            if self.clean_tokens_since_trigger >= self.cfg.post_think_cooldown_tokens {
                let from_k = self.active_top_k;
                self.escalated = false;
                self.active_top_k = self.floor_top_k;
                self.triggered_in_think = false;
                self.clean_tokens_since_trigger = 0;
                self.rep_boost_remaining = 0;
                self.reject_streak = 0;
                return Some(EscalationEvent::Deescalated {
                    from_k,
                    to_k: self.active_top_k,
                    at_token: generated.len(),
                });
            }
        } else {
            self.clean_tokens_since_trigger += added;
            if self.clean_tokens_since_trigger >= self.cfg.body_cooldown_tokens {
                let from_k = self.active_top_k;
                self.escalated = false;
                self.active_top_k = self.floor_top_k;
                self.clean_tokens_since_trigger = 0;
                self.rep_boost_remaining = 0;
                self.reject_streak = 0;
                return Some(EscalationEvent::Deescalated {
                    from_k,
                    to_k: self.active_top_k,
                    at_token: generated.len(),
                });
            }
        }

        None
    }
}

fn detect_verbatim_loop(
    prefix: &[u32],
    in_think: bool,
    cfg: &TopKEscalationConfig,
) -> Option<EscalationReason> {
    let win_start = prefix.len().saturating_sub(cfg.scan_window);
    let win = &prefix[win_start..];
    let n = win.len();

    // 1. Short-period consecutive loop (e.g. period 2..=9 repeated 3x consecutively).
    let reps = cfg.short_period_reps.max(2);
    let max_short = cfg.short_period_max.min(n / reps);
    for p in 2..=max_short {
        let block = &win[n - p..n];
        let mut all_match = true;
        for r in 1..reps {
            let start = n - (r + 1) * p;
            if &win[start..start + p] != block {
                all_match = false;
                break;
            }
        }
        if all_match {
            return Some(EscalationReason::ShortPeriodLoop { period: p, reps });
        }
    }

    // 2. Long-period consecutive loop (e.g. period 8..=160 repeated 2x consecutively).
    let min_long = if in_think {
        cfg.long_period_min_think
    } else {
        cfg.long_period_min_body
    };
    let max_long = cfg.long_period_max.min(n / 2);
    if min_long <= max_long {
        for p in min_long..=max_long {
            if win[n - p..n] == win[n - 2 * p..n - p] {
                return Some(EscalationReason::LongPeriodLoop { period: p });
            }
        }
    }

    // 3. Non-adjacent trailing N-gram phrase repeat within `scan_window`.
    if in_think {
        let ng = cfg.think_ngram_len;
        if ng >= 4 && n >= ng * 2 {
            let needle = &win[n - ng..n];
            let last_tok = needle[ng - 1];
            let search_end = n - ng;
            for pos in (0..=search_end - ng).rev() {
                if win[pos + ng - 1] == last_tok && &win[pos..pos + ng] == needle {
                    return Some(EscalationReason::ThinkPhraseRepeat { ngram: ng });
                }
            }
        }
    } else {
        let ng = cfg.body_ngram_len;
        let min_prior = cfg.body_ngram_min_prior_matches;
        if ng >= 4 && min_prior >= 1 && n >= ng * (min_prior + 1) {
            let needle = &win[n - ng..n];
            let last_tok = needle[ng - 1];
            let search_end = n - ng;
            let mut matches = 0usize;
            let mut pos = search_end - ng;
            loop {
                if win[pos + ng - 1] == last_tok && &win[pos..pos + ng] == needle {
                    matches += 1;
                    if matches >= min_prior {
                        return Some(EscalationReason::BodyPhraseRepeat {
                            ngram: ng,
                            prior_matches: matches,
                        });
                    }
                    if pos < ng {
                        break;
                    }
                    pos -= ng;
                    continue;
                }
                if pos == 0 {
                    break;
                }
                pos -= 1;
            }
        }
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_cfg() -> TopKEscalationConfig {
        TopKEscalationConfig::default()
    }

    #[test]
    fn test_no_escalation_on_normal_code_and_already_top8() {
        let mut g_top4 = RepetitionTopKEscalator::with_config(4, true, test_cfg());
        let mut gen = Vec::new();
        // Normal 240-token `<think>` (under 320 cap) + `</think>` + code with 1 repeated 15-tok helper line.
        for t in 100u32..340 {
            gen.push(t);
            assert!(g_top4.observe(&gen, 1).is_none());
        }
        gen.push(TOK_THINK_CLOSE);
        assert!(g_top4.observe(&gen, 1).is_none());
        assert!(!g_top4.is_in_think());

        let helper: Vec<u32> = (5000u32..5015).collect();
        for &t in &helper {
            gen.push(t);
            assert!(g_top4.observe(&gen, 1).is_none());
        }
        for t in 6000u32..6080 {
            gen.push(t);
            assert!(g_top4.observe(&gen, 1).is_none());
        }
        for &t in &helper {
            gen.push(t);
            assert!(g_top4.observe(&gen, 1).is_none());
        }
        assert_eq!(g_top4.active_top_k(), 4);
        assert_eq!(g_top4.floor_top_k(), 4);
        assert_eq!(g_top4.escalation_count(), 0);
        assert_eq!(g_top4.uncertainty_boosts(), 0);

        // Already at explicit Exact Top-8 (`downshift_enabled = false`): even blatant loops
        // & uncertainty never fire escalations or downshifts.
        let mut exact_cfg = test_cfg();
        exact_cfg.downshift_enabled = false;
        let mut g_top8 = RepetitionTopKEscalator::with_config(TOP_K_EXPERTS, true, exact_cfg);
        let mut loop_gen = Vec::new();
        let unc_miss = StepUncertainty {
            shortlist_hit: false,
            drafted: 4,
            accepted: 0,
        };
        for _ in 0..10 {
            for t in 10u32..14 {
                loop_gen.push(t);
                assert!(g_top8.observe_step(&loop_gen, 1, unc_miss).is_none());
            }
        }
        assert_eq!(g_top8.active_top_k(), TOP_K_EXPERTS);
        assert_eq!(g_top8.escalation_count(), 0);
        assert_eq!(g_top8.uncertainty_boosts(), 0);
    }

    #[test]
    fn test_short_and_long_period_loop_cools_to_top6_then_sticks_at_top8() {
        let mut guard = RepetitionTopKEscalator::with_config(4, false, test_cfg());
        let mut gen = Vec::new();

        // 1st trigger: short-period loop (p=3, 3x) -> escalates Top-4 -> Top-8.
        let mut fired = None;
        for _ in 0..3 {
            for t in [11u32, 22, 33] {
                gen.push(t);
                if let Some(ev) = guard.observe(&gen, 1) {
                    fired = Some(ev);
                }
            }
        }
        assert!(matches!(
            fired,
            Some(EscalationEvent::Escalated {
                from_k: 4,
                to_k: TOP_K_EXPERTS,
                reason: EscalationReason::ShortPeriodLoop { period: 3, reps: 3 },
                sticky: false,
                ..
            })
        ));
        assert_eq!(guard.active_top_k(), TOP_K_EXPERTS);
        assert!(guard.effective_rep_penalty(1.08) > 1.15);

        // 128 clean tokens -> soft-step cooldown settles on Top-6 (not plunging back to Top-4!).
        let mut deesc = None;
        for b in 0..32u32 {
            for k in 0..4u32 {
                gen.push(10_000 + b * 4 + k);
            }
            if let Some(ev) = guard.observe(&gen, 4) {
                deesc = Some(ev);
            }
        }
        assert!(matches!(
            deesc,
            Some(EscalationEvent::Deescalated {
                from_k: TOP_K_EXPERTS,
                to_k: 6,
                ..
            })
        ));
        assert_eq!(guard.active_top_k(), 6);
        assert_eq!(guard.floor_top_k(), 6);
        assert!((guard.effective_rep_penalty(1.08) - 1.08).abs() < 1e-6);

        // 2nd trigger: long-period loop (p=24, 2x) -> escalates Top-6 -> Top-8 STICKY.
        let mut second_ev = None;
        for _ in 0..2 {
            for k in 0..24u32 {
                gen.push(20_000 + k);
                if let Some(ev) = guard.observe(&gen, 1) {
                    second_ev = Some(ev);
                }
            }
        }
        assert!(matches!(
            second_ev,
            Some(EscalationEvent::Escalated {
                from_k: 6,
                to_k: TOP_K_EXPERTS,
                reason: EscalationReason::LongPeriodLoop { period: 24 },
                sticky: true,
                ..
            })
        ));
        assert!(guard.is_sticky());

        for k in 0..200u32 {
            gen.push(30_000 + k);
            assert!(guard.observe(&gen, 1).is_none());
        }
        assert_eq!(guard.active_top_k(), TOP_K_EXPERTS);
        assert_eq!(guard.escalation_count(), 2);
    }

    #[test]
    fn test_think_phrase_repeat_holds_until_think_close_then_soft_steps_to_top6() {
        let mut guard = RepetitionTopKEscalator::with_config(4, true, test_cfg());
        let mut gen = Vec::new();

        let phrase: Vec<u32> = (1000u32..1014).collect();
        for &t in &phrase {
            gen.push(t);
            assert!(guard.observe(&gen, 1).is_none());
        }
        for t in 2000u32..2040 {
            gen.push(t);
            assert!(guard.observe(&gen, 1).is_none());
        }
        let mut hit = None;
        for &t in &phrase {
            gen.push(t);
            if let Some(ev) = guard.observe(&gen, 1) {
                hit = Some(ev);
            }
        }
        assert!(matches!(
            hit,
            Some(EscalationEvent::Escalated {
                from_k: 4,
                to_k: TOP_K_EXPERTS,
                reason: EscalationReason::ThinkPhraseRepeat { ngram: 14 },
                sticky: false,
                ..
            })
        ));
        assert!(guard.effective_rep_penalty(1.08) > 1.19);

        for t in 3000u32..3120 {
            gen.push(t);
            assert!(guard.observe(&gen, 1).is_none());
        }
        assert_eq!(guard.active_top_k(), TOP_K_EXPERTS);

        gen.push(TOK_THINK_CLOSE);
        assert!(guard.observe(&gen, 1).is_none());
        assert!(!guard.has_rep_boost());
        assert_eq!(guard.active_top_k(), TOP_K_EXPERTS);

        let mut cooled = None;
        for t in 4000u32..4064 {
            gen.push(t);
            if let Some(ev) = guard.observe(&gen, 1) {
                cooled = Some(ev);
            }
        }
        assert!(matches!(
            cooled,
            Some(EscalationEvent::Deescalated {
                from_k: TOP_K_EXPERTS,
                to_k: 6,
                ..
            })
        ));
        assert_eq!(guard.active_top_k(), 6);
    }

    #[test]
    fn test_phase_aware_think_cap_triggers_at_320_without_rep_boost() {
        let mut guard = RepetitionTopKEscalator::with_config(4, true, test_cfg());
        let mut gen = Vec::new();

        let mut hit = None;
        for t in 50_000u32..50_320 {
            gen.push(t);
            if let Some(ev) = guard.observe(&gen, 1) {
                hit = Some(ev);
            }
        }
        assert!(matches!(
            hit,
            Some(EscalationEvent::Escalated {
                from_k: 4,
                to_k: TOP_K_EXPERTS,
                reason: EscalationReason::ThinkBudgetCap { think_tokens: 320 },
                sticky: false,
                ..
            })
        ));
        assert!(!guard.has_rep_boost());
        assert!((guard.effective_rep_penalty(1.08) - 1.08).abs() < 1e-6);
    }

    #[test]
    fn test_uncertainty_gate_micro_boost_and_auto_return() {
        let mut guard = RepetitionTopKEscalator::with_config(4, false, test_cfg());
        let mut gen = Vec::new();

        // Confident speculative pass (`accepted >= 2, shortlist_hit = true`) stays at Top-4.
        let easy_step = StepUncertainty {
            shortlist_hit: true,
            drafted: 4,
            accepted: 3,
        };
        for t in 100u32..104 {
            gen.push(t);
        }
        assert!(guard.observe_step(&gen, 4, easy_step).is_none());
        assert_eq!(guard.active_top_k(), 4);
        assert!(!guard.is_uncertainty_boosted());

        // Single hard uncertain pass (`accepted == 0 && !shortlist_hit`) activates 24-tok Top-8 micro-boost.
        let hard_step = StepUncertainty {
            shortlist_hit: false,
            drafted: 4,
            accepted: 0,
        };
        gen.push(200);
        assert!(guard.observe_step(&gen, 1, hard_step).is_none());
        assert_eq!(guard.active_top_k(), TOP_K_EXPERTS);
        assert!(guard.is_uncertainty_boosted());
        assert_eq!(guard.uncertainty_boosts(), 1);
        assert_eq!(guard.escalation_count(), 0); // Does NOT consume major/sticky budget!
        assert!(!guard.has_rep_boost());

        // 24 confident tokens later (6 batches of 4), micro-boost expires cleanly back to Top-4!
        for b in 0..6u32 {
            for k in 0..4u32 {
                gen.push(300 + b * 4 + k);
            }
            assert!(guard.observe_step(&gen, 4, easy_step).is_none());
        }
        assert_eq!(guard.active_top_k(), 4);
        assert!(!guard.is_uncertainty_boosted());
        assert_eq!(guard.uncertainty_boost_tokens(), 24);

        // Two consecutive `accepted == 0` passes (even with shortlist_hit=true) also trigger micro-boost.
        let reject_only = StepUncertainty {
            shortlist_hit: true,
            drafted: 4,
            accepted: 0,
        };
        gen.push(900);
        assert!(guard.observe_step(&gen, 1, reject_only).is_none());
        assert_eq!(guard.active_top_k(), 4); // 1st miss alone doesn't trigger!
        gen.push(901);
        assert!(guard.observe_step(&gen, 1, reject_only).is_none());
        assert_eq!(guard.active_top_k(), TOP_K_EXPERTS); // 2nd consecutive miss triggers!
        assert!(guard.is_uncertainty_boosted());
        assert_eq!(guard.uncertainty_boosts(), 2);
    }

    #[test]
    fn test_reverse_downshift_from_top8_and_instant_snapback() {
        let mut cfg = test_cfg();
        cfg.downshift_enabled = true;
        let mut guard = RepetitionTopKEscalator::with_config(TOP_K_EXPERTS, true, cfg);
        let mut gen = Vec::new();
        // Realistic speculative pass: 3 accepted drafts, terminal bonus slot fell back to 248K.
        let easy_acc3 = StepUncertainty {
            shortlist_hit: false,
            drafted: 4,
            accepted: 3,
        };

        // Inside `<think>`: MUST stay strictly at Top-8 even on high-confidence streaks!
        for b in 0..10u32 {
            for k in 0..4u32 {
                gen.push(100 + b * 4 + k);
            }
            assert!(guard.observe_step(&gen, 4, easy_acc3).is_none());
            assert_eq!(guard.active_top_k(), TOP_K_EXPERTS);
        }
        assert_eq!(guard.downshift_count(), 0);

        // Close `</think>` (counts as streak=1): takes 4 confident passes to step 8 -> 7!
        gen.push(TOK_THINK_CLOSE);
        assert!(guard.observe_step(&gen, 1, easy_acc3).is_none());
        assert_eq!(guard.active_top_k(), TOP_K_EXPERTS);

        for b in 0..2u32 {
            for k in 0..4u32 {
                gen.push(1000 + b * 4 + k);
            }
            guard.observe_step(&gen, 4, easy_acc3);
            assert_eq!(guard.active_top_k(), TOP_K_EXPERTS);
        }
        // 4th confident pass outside `<think>` -> gentle step `8 -> 7`!
        for k in 0..4u32 {
            gen.push(1008 + k);
        }
        guard.observe_step(&gen, 4, easy_acc3);
        assert_eq!(guard.active_top_k(), 7);
        assert!(guard.is_downshifted());
        assert_eq!(guard.downshift_count(), 1);

        // Passes 5..8 -> gentle step `7 -> 6` (never plunges to Top-4!).
        for b in 3..7u32 {
            for k in 0..4u32 {
                gen.push(1000 + b * 4 + k);
            }
            guard.observe_step(&gen, 4, easy_acc3);
        }
        assert_eq!(guard.active_top_k(), 6);
        assert!(guard.downshifted_tokens() > 0);

        // Mild doubt (`accepted == 1 && !shortlist_hit`) steps gently back up `6 -> 7`.
        gen.push(8888);
        guard.observe_step(
            &gen,
            1,
            StepUncertainty {
                shortlist_hit: false,
                drafted: 4,
                accepted: 1,
            },
        );
        assert_eq!(guard.active_top_k(), 7);

        // Single `accepted == 0` pass snaps back to Top-8 immediately!
        gen.push(9999);
        guard.observe_step(
            &gen,
            1,
            StepUncertainty {
                shortlist_hit: true,
                drafted: 4,
                accepted: 0,
            },
        );
        assert_eq!(guard.active_top_k(), TOP_K_EXPERTS);
        assert!(!guard.is_downshifted());
    }
}
