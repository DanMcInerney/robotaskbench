"""Host-agnostic CUBIC adaptive concurrency control, pacing, retry budgets, and circuit breaking (`rtb/core/adaptive.py`).

Decouples **external/upstream bottleneck capacity** (LLM API RPM/TPM/concurrency, OAuth accounts, shared `policy://`
inference servers) from **local machine compute capacity** (`rtb/keeper/`). One controller instance per provider
bulkhead governs aggregate concurrency whether RTB runs on 1 local workstation or 100 remote workers over SSH/HTTP.

Design principles (RFC 9438 CUBIC + RFC 7661 CWV + AWS Adaptive Retry + Google SRE Retry Budgets):
1. **Zero-setup Slow-Start + Launch Pacing:** Starts cautiously (`initial_limit`, or 50% of a fresh warm prior) with a
   jittered inter-launch token bucket so cold runs never stampede an API with N simultaneous prompt bursts, yet doubles
   rapidly on live healthy progress/completions to reach full safe throughput automatically.
2. **Congestion-Epoch Deduplication + Application-Limited Clamping:** Multiple concurrent in-flight trials hitting the
   same 429 burst trigger at most ONE multiplicative cut (`beta = 0.7`) per epoch (`epoch_min_s`), clamped against
   actual `in_flight` concurrency (`W_active = min(W, in_flight)`). Additional 429s in the same epoch only extend
   `Retry-After` cooldown without collapsing concurrency to 1.
3. **CUBIC Concave-Plateau-Convex Recovery (Never Trapped by Temporary Errors):** Remembers `w_max` (pre-drop ceiling).
   After cooldown, concave recovery snaps quickly back toward `w_max` on clean active time + completions, flattens
   into a cautious plateau right around `w_max` to avoid oscillation at real ceilings, and accelerates convexly past
   `w_max` if sustained headroom opens up. If congestion repeats *before* reaching `w_max`, CUBIC Fast Convergence
   pulls `w_max` downward (`W_active * (1 + beta) / 2`).
4. **Categorized Circuit Breaker & Retry Budget:** Separates transient burst 429/503s from long-horizon quota walls
   (e.g. 5-hour Codex cap, monthly spend cap, 401 auth failure). Fatal errors open the circuit immediately so runs
   drain cleanly for `rtb run --resume`; sustained outages enter `CircuitOpen` -> `HalfOpen` single-canary probing.
5. **Named States:** Explicit frozen-dataclass state machine validated through `rtb/moves.py`. Engine-free stdlib only.
"""

from __future__ import annotations

import json
import math
import os
import random
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

from ..moves import no_move
from .cachefile import replace as atomic_replace

# ---------------------------------------------------------------------------------------------------- named states


@dataclass(frozen=True)
class SlowStart:
    """Initial exponential ramp up to discover available upstream capacity without a cold-start stampede."""

    limit: int
    w_max_hint: float | None = None
    clean_since: float = 0.0
    clean_s: float = 0.0
    clean_events: float = 0.0
    last_tick: float = 0.0


@dataclass(frozen=True)
class Cooldown:
    """Temporarily paused new launches after a transient congestion signal (`Retry-After` or jittered backoff)."""

    limit: int
    w_max: float
    resume_at: float
    epoch_until: float
    reason: str
    consecutive_drops: int = 1


@dataclass(frozen=True)
class CubicRecovery:
    """Post-cooldown concave CUBIC recovery back toward `w_max` (fast after temporary glitches, flat near `w_max`)."""

    limit: int
    w_max: float
    drop_limit: float
    k_s: float
    clean_s: float = 0.0
    last_tick: float = 0.0
    clean_completions: int = 0
    epoch_until: float = 0.0
    consecutive_floor_drops: int = 0


@dataclass(frozen=True)
class SteadyProbing:
    """Operating at or above `w_max`; convex CUBIC branch gently discovers newly available headroom."""

    limit: int
    w_max: float
    k_s: float
    clean_s: float
    last_tick: float
    clean_completions: int = 0
    epoch_until: float = 0.0


@dataclass(frozen=True)
class TransientCircuitOpen:
    """Upstream temporarily unavailable: probes with a single `HalfOpen` canary after `probe_at`."""

    opened_at: float
    probe_at: float
    reason: str
    open_count: int = 1
    w_max: float = 2.0
    retry_after_s: float | None = None


@dataclass(frozen=True)
class FatalCircuitOpen:
    """Terminal upstream unavailability (quota wall, billing cap, invalid auth, or exhausted outage wait)."""

    opened_at: float
    probe_at: float
    reason: str
    open_count: int = 1
    w_max: float = 2.0
    retry_after_s: float | None = None


@dataclass(frozen=True)
class HalfOpen:
    """Single-canary probe state after a `TransientCircuitOpen` timer elapses."""

    opened_at: float
    probe_started_at: float
    reason: str
    open_count: int
    w_max: float
    canary_launched: bool = False


LimiterState = (
    SlowStart | Cooldown | CubicRecovery | SteadyProbing | TransientCircuitOpen | FatalCircuitOpen | HalfOpen
)
LIMITER_NEXT: dict[type, frozenset[type]] = {
    SlowStart: frozenset({SlowStart, Cooldown, TransientCircuitOpen, FatalCircuitOpen}),
    Cooldown: frozenset({Cooldown, CubicRecovery, TransientCircuitOpen, FatalCircuitOpen}),
    CubicRecovery: frozenset({CubicRecovery, SteadyProbing, Cooldown, TransientCircuitOpen, FatalCircuitOpen}),
    SteadyProbing: frozenset({SteadyProbing, Cooldown, TransientCircuitOpen, FatalCircuitOpen}),
    TransientCircuitOpen: frozenset({TransientCircuitOpen, HalfOpen, FatalCircuitOpen}),
    FatalCircuitOpen: frozenset(),
    HalfOpen: frozenset({HalfOpen, CubicRecovery, TransientCircuitOpen, FatalCircuitOpen}),
}


# --------------------------------------------------------------------------------------------------- configuration


@dataclass(frozen=True)
class AdaptiveConfig:
    """Tunable parameters for one bulkhead's `AdaptiveLimiter`. Defaults require zero user setup."""

    unbounded: bool = False
    initial_limit: int = 2
    min_limit: int = 1
    max_limit: int | None = None
    beta: float = 0.7  # multiplicative decrease factor (RFC 9438 CUBIC standard)
    epoch_min_s: float = 20.0  # minimum congestion-epoch deduplication window
    slow_start_step_s: float = 15.0  # clean active seconds to double in SlowStart
    slow_start_events: float = 2.0  # clean completions or turn-progress equivalents to double in SlowStart
    base_cooldown_s: float = 10.0  # fallback backoff base when provider sends no Retry-After
    max_cooldown_s: float = 300.0  # Retry-After above this is treated as long-horizon quota exhaustion unless wait_for_quota
    wait_for_quota: bool = False
    cubic_k_base_s: float = 60.0  # base recovery horizon K at W_max=10
    cubic_k_min_s: float = 45.0
    cubic_k_max_s: float = 180.0
    completion_time_bonus_s: float = 6.0  # clean-time acceleration per clean trial completion
    progress_time_bonus_s: float = 2.0  # clean-time acceleration per live healthy turn/progress pulse
    pace_ramp_s: float = 1.5  # launch pacing interval during SlowStart / post-Cooldown
    pace_steady_s: float = 0.35  # launch pacing interval during SteadyProbing
    retry_budget_ratio: float = 0.35  # max retry share over sliding window once window >= retry_budget_min_window
    retry_budget_window: int = 40
    retry_budget_min_window: int = 12
    retry_budget_burst: int = 8  # initial retry tokens before ratio gate engages
    drops_at_floor_to_open: int = 4  # consecutive epochs hitting floor W=1 before opening transient circuit
    outage_probe_base_s: float = 30.0
    outage_probe_max_s: float = 300.0
    max_outage_wait_s: float = 900.0  # total non-fatal outage duration before promoting to fatal drain

    @classmethod
    def from_env(cls, *, unbounded: bool = False, prior_w_max: float | None = None) -> AdaptiveConfig:
        """Build config honoring documented `RTB_*` environment overrides when set."""
        max_conc_raw = os.environ.get("RTB_MAX_CONCURRENCY", "").strip()
        max_limit = None
        if max_conc_raw:
            val = int(max_conc_raw)
            if val < 1:
                raise ValueError(f"RTB_MAX_CONCURRENCY must be >= 1, got {max_conc_raw!r}")
            max_limit = val
        max_cool_raw = os.environ.get("RTB_MAX_COOLDOWN_S", "").strip()
        max_cooldown_s = float(max_cool_raw) if max_cool_raw else 300.0
        if max_cooldown_s <= 0:
            raise ValueError(f"RTB_MAX_COOLDOWN_S must be > 0, got {max_cool_raw!r}")
        wait_quota = os.environ.get("RTB_WAIT_FOR_QUOTA", "").strip().lower() in ("1", "true", "yes", "on")
        init = 2
        if prior_w_max is not None and prior_w_max >= 4.0:
            init = max(2, int(math.floor(prior_w_max * 0.5)))
        if max_limit is not None:
            init = min(init, max_limit)
        return cls(
            unbounded=unbounded,
            initial_limit=init,
            max_limit=max_limit,
            max_cooldown_s=max_cooldown_s,
            wait_for_quota=wait_quota,
        )


def backoff_delay(
    attempt: int,
    *,
    base_s: float = 1.0,
    cap_s: float = 60.0,
    retry_after_s: float | None = None,
    rng: Callable[[], float] = random.random,
) -> float:
    """Full-jitter exponential backoff (AWS Architecture Blog) honoring `retry_after_s` when provided."""
    jitter_pad = 0.5 + 2.5 * rng()
    if retry_after_s is not None and retry_after_s >= 0:
        return min(cap_s, retry_after_s + jitter_pad) if retry_after_s <= cap_s else retry_after_s + jitter_pad
    exp = min(cap_s, base_s * (2.0 ** max(0, attempt - 1)))
    # Equal-plus-full hybrid floor (25%..100% of exp) avoids zero-delay thundering herds while staying well spread
    return exp * (0.25 + 0.75 * rng())


# --------------------------------------------------------------------------------------------- adaptive controller


class AdaptiveLimiter:
    """Thread-safe, deterministic CUBIC adaptive concurrency controller for one upstream bulkhead."""

    def __init__(
        self,
        key: str,
        config: AdaptiveConfig | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
        rng: Callable[[], float] = random.random,
        prior_w_max: float | None = None,
    ):
        self.key = key
        self.config = config or AdaptiveConfig()
        self.clock = clock
        self.rng = rng
        self._lock = threading.RLock()
        now = self.clock()
        self.state: LimiterState = SlowStart(
            limit=self._clamp(self.config.initial_limit),
            w_max_hint=prior_w_max,
            clean_since=now,
            last_tick=now,
        )
        self._next_launch_at: float = 0.0
        self._last_congestion_at: float | None = None
        self._recent_outcomes: deque[bool] = deque(maxlen=max(1, self.config.retry_budget_window))  # True=ok, False=retry
        self._retry_tokens: int = self.config.retry_budget_burst
        self._total_congestions: int = 0
        self._total_retries: int = 0
        self._total_successes: int = 0
        self._peak_success = 0

    def _to(self, new: LimiterState) -> None:
        if type(new) not in LIMITER_NEXT[type(self.state)]:
            raise no_move(f"AdaptiveLimiter({self.key})", self.state, new)
        self.state = new

    def _clamp(self, value: float | int) -> int:
        lo = self.config.min_limit
        hi = self.config.max_limit
        v = max(lo, int(math.floor(value + 1e-9)))
        return min(hi, v) if hi is not None else v

    def _cubic_k(self, w_max: float) -> float:
        scale = max(1.0, w_max) / 10.0
        raw = self.config.cubic_k_base_s * (scale ** (1.0 / 3.0))
        return max(self.config.cubic_k_min_s, min(self.config.cubic_k_max_s, raw))

    def _cubic_window(self, w_max: float, drop_limit: float, k_s: float, clean_s: float) -> float:
        """Evaluate W_cubic(t) = C * (t - K)^3 + W_max where W_cubic(0) = drop_limit and W_cubic(K) = W_max."""
        delta = max(0.5, w_max - drop_limit)
        c = delta / (max(1.0, k_s) ** 3)
        dt = clean_s - k_s
        return c * (dt ** 3) + w_max

    def _advance(self, in_flight: int, now: float, *, extra_clean_s: float = 0.0, extra_events: float = 0.0) -> None:
        """Advance time-based state transitions (`Cooldown` -> `CubicRecovery` -> `SteadyProbing`, `TransientCircuitOpen` -> `HalfOpen`)."""
        st = self.state
        if isinstance(st, Cooldown):
            if now >= st.resume_at:
                k_s = self._cubic_k(st.w_max)
                floor_drops = st.consecutive_drops if st.limit <= self.config.min_limit else 0
                self._to(CubicRecovery(
                    limit=st.limit,
                    w_max=st.w_max,
                    drop_limit=float(st.limit),
                    k_s=k_s,
                    clean_s=0.0,
                    last_tick=now,
                    clean_completions=0,
                    epoch_until=st.epoch_until,
                    consecutive_floor_drops=floor_drops,
                ))
            return

        if isinstance(st, FatalCircuitOpen):
            return

        if isinstance(st, TransientCircuitOpen):
            if now - st.opened_at >= self.config.max_outage_wait_s:
                self._to(FatalCircuitOpen(
                    opened_at=st.opened_at,
                    probe_at=st.probe_at,
                    reason=f"sustained upstream outage ({st.reason})",
                    open_count=st.open_count,
                    w_max=st.w_max,
                    retry_after_s=st.retry_after_s,
                ))
                return
            if now >= st.probe_at:
                self._to(HalfOpen(
                    opened_at=st.opened_at,
                    probe_started_at=now,
                    reason=st.reason,
                    open_count=st.open_count,
                    w_max=st.w_max,
                    canary_launched=False,
                ))
            return

        # Probe only a window the workers actually filled. Otherwise repeated
        # polling during one long trial inflates the limit and the saved prior.
        if isinstance(st, (SlowStart, SteadyProbing)) and in_flight < st.limit:
            self._to(replace(st, last_tick=now))
            return

        if isinstance(st, SlowStart):
            dt = max(0.0, now - st.last_tick)
            clean_s = st.clean_s + dt + extra_clean_s
            clean_events = st.clean_events + extra_events
            limit = st.limit
            if clean_s >= self.config.slow_start_step_s or clean_events >= self.config.slow_start_events:
                limit = self._clamp(limit * 2)
                clean_s = 0.0
                clean_events = 0.0
            self._to(SlowStart(
                limit=limit,
                w_max_hint=st.w_max_hint,
                clean_since=st.clean_since,
                clean_s=clean_s,
                clean_events=clean_events,
                last_tick=now,
            ))
            return

        if isinstance(st, CubicRecovery):
            dt = max(0.0, now - st.last_tick) if in_flight > 0 else 0.0
            clean_s = st.clean_s + dt + extra_clean_s
            target = self._cubic_window(st.w_max, st.drop_limit, st.k_s, clean_s)
            new_limit = self._clamp(max(float(st.limit), target))
            if clean_s >= st.k_s or new_limit >= self._clamp(st.w_max):
                reached = self._clamp(max(float(new_limit), st.w_max))
                self._to(SteadyProbing(
                    limit=reached,
                    w_max=max(st.w_max, float(reached)),
                    k_s=st.k_s,
                    clean_s=max(clean_s, st.k_s),
                    last_tick=now,
                    clean_completions=st.clean_completions,
                    epoch_until=st.epoch_until,
                ))
            else:
                floor_drops = 0 if new_limit > self.config.min_limit else st.consecutive_floor_drops
                self._to(replace(
                    st,
                    limit=new_limit,
                    clean_s=clean_s,
                    last_tick=now,
                    consecutive_floor_drops=floor_drops,
                ))
            return

        if isinstance(st, SteadyProbing):
            dt = max(0.0, now - st.last_tick) if in_flight > 0 else 0.0
            clean_s = st.clean_s + dt + extra_clean_s
            target = self._cubic_window(st.w_max, st.w_max * self.config.beta, st.k_s, clean_s)
            # Cap single-tick jump to prevent sudden unbounded bursts after long quiet windows
            capped_target = min(target, float(st.limit) + max(2.0, st.limit * 0.5))
            new_limit = self._clamp(max(float(st.limit), capped_target))
            self._to(replace(
                st,
                limit=new_limit,
                clean_s=clean_s,
                last_tick=now,
            ))

    # --------------------------------------------------------------------------------------------------- public API

    def _limit_of_state(self) -> int | None:
        if self.config.unbounded:
            return self.config.max_limit
        st = self.state
        if isinstance(st, (Cooldown, TransientCircuitOpen, FatalCircuitOpen)):
            return 0
        if isinstance(st, HalfOpen):
            return 0 if st.canary_launched else 1
        return st.limit

    def effective_limit(self, in_flight: int = 0, now: float | None = None) -> int | None:
        """Current concurrency limit (`None` when unbounded and circuit is closed, `0` during cooldown/circuit open)."""
        with self._lock:
            now = self.clock() if now is None else now
            if self.config.unbounded:
                return self.config.max_limit
            self._advance(in_flight, now)
            return self._limit_of_state()

    def can_acquire(self, in_flight: int, now: float | None = None) -> tuple[bool, str | None, float]:
        """Whether one new trial may be launched now: `(allowed, reason_if_not, wait_s)`."""
        with self._lock:
            now = self.clock() if now is None else now
            if self.config.unbounded:
                if self.config.max_limit is not None and in_flight >= self.config.max_limit:
                    return False, f"at max concurrency {self.config.max_limit}", 1.0
                return True, None, 0.0
            self._advance(in_flight, now)
            st = self.state
            if isinstance(st, FatalCircuitOpen):
                return False, f"circuit open (fatal): {st.reason}", float("inf")
            if isinstance(st, TransientCircuitOpen):
                wait = max(0.1, st.probe_at - now)
                return False, f"circuit open ({st.reason}); canary probe in {wait:.0f}s", wait
            if isinstance(st, Cooldown):
                wait = max(0.1, st.resume_at - now)
                return False, f"cooldown ({st.reason}); resuming in {wait:.1f}s (limit={st.limit})", wait
            if isinstance(st, HalfOpen):
                if st.canary_launched or in_flight >= 1:
                    return False, "half-open canary probe already in flight", 2.0
                return True, None, 0.0
            if in_flight >= st.limit:
                return False, f"at adaptive concurrency limit {st.limit} ({type(st).__name__})", 1.0
            if now < self._next_launch_at:
                wait = max(0.05, self._next_launch_at - now)
                return False, f"launch pacing ({wait:.2f}s)", wait
            return True, None, 0.0

    def _has_pacing(self) -> bool:
        if self.config.unbounded:
            return False
        base = self.config.pace_steady_s if isinstance(self.state, SteadyProbing) else self.config.pace_ramp_s
        return base > 0.0

    def available_slots(self, in_flight: int, now: float | None = None) -> int:
        """How many new trials may start right now (respecting concurrency window and launch pacing)."""
        with self._lock:
            now = self.clock() if now is None else now
            if self.config.unbounded:
                if self.config.max_limit is None:
                    return 10**6
                return max(0, self.config.max_limit - in_flight)
            ok, _, _ = self.can_acquire(in_flight, now)
            if not ok:
                return 0
            st = self.state
            if isinstance(st, HalfOpen):
                return 1
            room = max(0, st.limit - in_flight)
            # When launch pacing is active during larger ramps/recovery (> initial_limit), release bounded waves
            # (up to initial_limit at a time) so 16-64 trials never stampede the API on the exact same millisecond.
            if self._has_pacing() and isinstance(st, (SlowStart, CubicRecovery)) and st.limit > self.config.initial_limit:
                return min(room, max(1, self.config.initial_limit))
            return room

    def _pace_interval(self) -> float:
        if not self._has_pacing():
            return 0.0
        base = self.config.pace_steady_s if isinstance(self.state, SteadyProbing) else self.config.pace_ramp_s
        return base * (0.7 + 0.6 * self.rng())

    def _close_half_open(self, now: float, *, clean_completions: int) -> None:
        st = self.state
        assert isinstance(st, HalfOpen)
        w_max = max(2.0, st.w_max)
        start_lim = self._clamp(max(2.0, math.floor(w_max * self.config.beta)))
        self._to(CubicRecovery(
            limit=start_lim,
            w_max=w_max,
            drop_limit=float(start_lim),
            k_s=self._cubic_k(w_max),
            clean_s=0.0,
            last_tick=now,
            clean_completions=clean_completions,
        ))

    def note_launch(self, now: float | None = None) -> None:
        """Record that a trial was just launched under this bulkhead."""
        with self._lock:
            now = self.clock() if now is None else now
            if isinstance(self.state, HalfOpen):
                self._to(replace(self.state, canary_launched=True, probe_started_at=now))
            pace = self._pace_interval()
            if pace > 0.0:
                self._next_launch_at = max(self._next_launch_at, now) + pace

    def note_progress(self, in_flight: int, now: float | None = None, *, weight: float = 0.5) -> None:
        """Record live healthy solver progress (e.g. completed LLM turn, first robot motion) without waiting for trial end."""
        with self._lock:
            if self.config.unbounded:
                return
            now = self.clock() if now is None else now
            if isinstance(self.state, HalfOpen):
                if self.state.canary_launched:
                    self._close_half_open(now, clean_completions=0)
                return
            self._advance(
                in_flight,
                now,
                extra_clean_s=self.config.progress_time_bonus_s * weight,
                extra_events=weight,
            )

    def note_success(self, in_flight: int, now: float | None = None) -> None:
        """Record a trial finishing without upstream congestion."""
        with self._lock:
            now = self.clock() if now is None else now
            self._total_successes += 1
            self._peak_success = max(self._peak_success, in_flight)
            self._recent_outcomes.append(True)
            if self._retry_tokens < self.config.retry_budget_burst:
                self._retry_tokens += 1
            if self.config.unbounded:
                return
            if isinstance(self.state, HalfOpen):
                if self.state.canary_launched:
                    self._close_half_open(now, clean_completions=1)
                return
            if isinstance(self.state, (CubicRecovery, SteadyProbing)):
                self._to(replace(self.state, clean_completions=self.state.clean_completions + 1))
            self._advance(
                max(1, in_flight),
                now,
                extra_clean_s=self.config.completion_time_bonus_s,
                extra_events=1.0,
            )

    def note_congestion(
        self,
        in_flight: int,
        now: float | None = None,
        *,
        retry_after_s: float | None = None,
        reason: str = "rate_limit",
    ) -> dict:
        """Record a transient upstream throttle (HTTP 429/529/503).

        Returns a summary dict `{"cut": bool, "limit": int, "resume_at": float, "fatal": bool, "state": str}`.
        """
        with self._lock:
            now = self.clock() if now is None else now
            self._total_congestions += 1
            self._last_congestion_at = now
            if self.config.unbounded:
                return {"cut": False, "limit": self.config.max_limit or 0, "resume_at": now, "fatal": False, "state": "unbounded"}

            if isinstance(self.state, FatalCircuitOpen):
                return {"cut": False, "limit": 0, "resume_at": self.state.probe_at, "fatal": True, "state": "FatalCircuitOpen"}

            self._advance(in_flight, now)

            # Long-horizon Retry-After (e.g. 5-hour Codex cap) -> fatal quota circuit unless wait_for_quota=True
            if retry_after_s is not None and retry_after_s > self.config.max_cooldown_s and not self.config.wait_for_quota:
                return self.note_fatal(now, reason=f"{reason} (reset in {retry_after_s:.0f}s > {self.config.max_cooldown_s:.0f}s)",
                                       retry_after_s=retry_after_s)

            st = self.state
            if isinstance(st, FatalCircuitOpen):
                return {"cut": False, "limit": 0, "resume_at": st.probe_at, "fatal": True, "state": "FatalCircuitOpen"}
            if isinstance(st, TransientCircuitOpen):
                return {"cut": False, "limit": 0, "resume_at": st.probe_at, "fatal": False, "state": "TransientCircuitOpen"}

            if isinstance(st, HalfOpen):
                open_count = st.open_count + 1
                delay = backoff_delay(open_count, base_s=self.config.outage_probe_base_s,
                                      cap_s=self.config.outage_probe_max_s, retry_after_s=retry_after_s, rng=self.rng)
                fatal = (now - st.opened_at + delay) >= self.config.max_outage_wait_s
                cls = FatalCircuitOpen if fatal else TransientCircuitOpen
                self._to(cls(
                    opened_at=st.opened_at,
                    probe_at=now + delay,
                    reason=f"canary failed: {reason}",
                    open_count=open_count,
                    w_max=st.w_max,
                    retry_after_s=retry_after_s,
                ))
                return {"cut": True, "limit": 0, "resume_at": now + delay, "fatal": fatal, "state": cls.__name__}

            # Epoch deduplication: multiple signals from the SAME in-flight cohort only extend cooldown, never re-cut!
            epoch_until = getattr(st, "epoch_until", 0.0)
            if now < epoch_until:
                if isinstance(st, Cooldown):
                    new_resume = st.resume_at
                    if retry_after_s is not None:
                        cand = now + retry_after_s + (0.5 + 2.0 * self.rng())
                        if cand > new_resume:
                            new_resume = cand
                    new_epoch = max(st.epoch_until, new_resume)
                    if new_resume != st.resume_at or new_epoch != st.epoch_until:
                        self._to(replace(st, resume_at=new_resume, epoch_until=new_epoch))
                    return {"cut": False, "limit": st.limit, "resume_at": new_resume, "fatal": False, "state": "Cooldown"}
                return {"cut": False, "limit": getattr(st, "limit", 1), "resume_at": now, "fatal": False, "state": type(st).__name__}

            # New congestion epoch -> ONE multiplicative cut with application-limited clamping & CUBIC fast convergence
            cur_limit = st.limit
            # Application-limited clamping (RFC 7661): if only 4 trials were running when 429 hit, breaking point is ~4
            w_active = float(max(1, min(cur_limit, in_flight))) if in_flight > 0 else float(cur_limit)
            prev_w_max = getattr(st, "w_max", None) or getattr(st, "w_max_hint", None) or w_active
            if isinstance(st, CubicRecovery) and w_active < prev_w_max:
                # CUBIC Fast Convergence: repeated congestion before reaching old w_max means ceiling truly dropped
                w_max = max(1.0, w_active * (1.0 + self.config.beta) / 2.0)
            else:
                w_max = max(1.0, w_active)

            new_limit = self._clamp(math.floor(w_active * self.config.beta))
            prev_drops = (
                st.consecutive_drops if isinstance(st, Cooldown)
                else (st.consecutive_floor_drops if isinstance(st, CubicRecovery) else 0)
            )
            consec = (prev_drops + 1) if (cur_limit <= self.config.min_limit and new_limit <= self.config.min_limit) else 1

            # Check if we're stuck at floor W=1 repeatedly -> open transient outage circuit with half-open probe
            if consec >= self.config.drops_at_floor_to_open:
                delay = backoff_delay(1, base_s=self.config.outage_probe_base_s,
                                      cap_s=self.config.outage_probe_max_s, retry_after_s=retry_after_s, rng=self.rng)
                self._to(TransientCircuitOpen(
                    opened_at=now,
                    probe_at=now + delay,
                    reason=f"repeated congestion at concurrency {self.config.min_limit}: {reason}",
                    open_count=1,
                    w_max=w_max,
                    retry_after_s=retry_after_s,
                ))
                return {"cut": True, "limit": 0, "resume_at": now + delay, "fatal": False, "state": "TransientCircuitOpen"}

            delay = backoff_delay(
                consec,
                base_s=self.config.base_cooldown_s,
                cap_s=self.config.max_cooldown_s if not self.config.wait_for_quota else max(self.config.max_cooldown_s, retry_after_s or 0.0),
                retry_after_s=retry_after_s,
                rng=self.rng,
            )
            resume_at = now + delay
            new_epoch = max(resume_at, now + self.config.epoch_min_s)
            self._to(Cooldown(
                limit=new_limit,
                w_max=w_max,
                resume_at=resume_at,
                epoch_until=new_epoch,
                reason=reason,
                consecutive_drops=consec,
            ))
            self._next_launch_at = max(self._next_launch_at, resume_at)
            return {"cut": True, "limit": new_limit, "resume_at": resume_at, "fatal": False, "state": "Cooldown"}

    def note_fatal(self, now: float | None = None, *, reason: str, retry_after_s: float | None = None) -> dict:
        """Immediately open a terminal fatal circuit (hard quota exhaustion, billing limit, invalid API key)."""
        with self._lock:
            now = self.clock() if now is None else now
            if isinstance(self.state, FatalCircuitOpen):
                return {"cut": False, "limit": 0, "resume_at": self.state.probe_at, "fatal": True, "state": "FatalCircuitOpen"}
            w_max = float(getattr(self.state, "w_max", None) or getattr(self.state, "limit", 2.0))
            self._to(FatalCircuitOpen(
                opened_at=now,
                probe_at=now + (retry_after_s or 3600.0),
                reason=reason,
                open_count=getattr(self.state, "open_count", 0) + 1,
                w_max=w_max,
                retry_after_s=retry_after_s,
            ))
            return {"cut": True, "limit": 0, "resume_at": self.state.probe_at, "fatal": True, "state": "FatalCircuitOpen"}

    @property
    def fatal_reason(self) -> str | None:
        with self._lock:
            if isinstance(self.state, FatalCircuitOpen):
                return self.state.reason
            return None

    def can_retry(self, now: float | None = None) -> tuple[bool, str | None]:
        """Check whether the global retry budget allows retrying one more upstream-throttled trial."""
        with self._lock:
            if isinstance(self.state, FatalCircuitOpen):
                return False, f"fatal upstream circuit open: {self.state.reason}"
            if self._retry_tokens > 0:
                return True, None
            if len(self._recent_outcomes) >= self.config.retry_budget_min_window:
                retries = sum(1 for ok in self._recent_outcomes if not ok)
                ratio = retries / len(self._recent_outcomes)
                if ratio >= self.config.retry_budget_ratio:
                    return False, f"upstream retry budget exhausted ({retries}/{len(self._recent_outcomes)} retries >= {self.config.retry_budget_ratio:.0%})"
            return True, None

    def record_retry(self, now: float | None = None) -> None:
        """Deduct one retry from the sliding retry budget."""
        with self._lock:
            self._total_retries += 1
            self._recent_outcomes.append(False)
            if self._retry_tokens > 0:
                self._retry_tokens -= 1

    def recommended_retry_after(self, attempt: int, now: float | None = None, *, retry_after_s: float | None = None) -> float:
        """Monotonic timestamp `after` before which a retried trial should not be re-leased."""
        with self._lock:
            now = self.clock() if now is None else now
            if isinstance(self.state, Cooldown):
                base_at = max(self.state.resume_at, now)
                return base_at + (0.5 + 2.0 * self.rng())
            if isinstance(self.state, (TransientCircuitOpen, FatalCircuitOpen)):
                return max(self.state.probe_at, now) + (0.5 + 2.0 * self.rng())
            return now + backoff_delay(
                attempt,
                base_s=self.config.base_cooldown_s,
                cap_s=self.config.max_cooldown_s,
                retry_after_s=retry_after_s,
                rng=self.rng,
            )

    def learned_w_max(self) -> float | None:
        """Stable learned concurrency ceiling to save as a warm prior across runs."""
        with self._lock:
            if self.config.unbounded or self._total_successes < 2:
                return None
            if isinstance(self.state, (Cooldown, CubicRecovery, SteadyProbing)):
                return round(float(self.state.w_max), 2)
            return float(self._peak_success) or None

    def snapshot(self, in_flight: int = 0, now: float | None = None) -> dict:
        """JSON-serializable live status for `tui.py`, `run.json`, and `report.json`."""
        with self._lock:
            now = self.clock() if now is None else now
            if not self.config.unbounded:
                self._advance(in_flight, now)
            st = self.state
            out: dict = {
                "key": self.key,
                "unbounded": self.config.unbounded,
                "state": "Unbounded" if self.config.unbounded else type(st).__name__,
                "limit": self._limit_of_state(),
                "in_flight": in_flight,
                "congestions": self._total_congestions,
                "retries": self._total_retries,
                "successes": self._total_successes,
            }
            if hasattr(st, "w_max"):
                out["w_max"] = round(float(st.w_max), 2)
            if isinstance(st, Cooldown):
                out["cooldown_remaining_s"] = round(max(0.0, st.resume_at - now), 1)
                out["reason"] = st.reason
            elif isinstance(st, TransientCircuitOpen):
                out["fatal"] = False
                out["reason"] = st.reason
                out["probe_in_s"] = round(max(0.0, st.probe_at - now), 1)
            elif isinstance(st, FatalCircuitOpen):
                out["fatal"] = True
                out["reason"] = st.reason
                out["probe_in_s"] = round(max(0.0, st.probe_at - now), 1)
            elif isinstance(st, CubicRecovery):
                out["recovery_pct"] = round(min(100.0, 100.0 * st.clean_s / max(1.0, st.k_s)), 1)
            return out


# ------------------------------------------------------------------------------------------- warm priors & shared store

PRIOR_TTL_S = 24 * 3600.0  # warm concurrency priors expire after 24 hours


class PriorStore:
    """Optional atomic JSON cache of recent per-bulkhead `w_max` hints (`RTB_CACHE/adaptive_priors.json`)."""

    def __init__(self, path: Path):
        self.path = Path(path)

    def get(self, key: str, *, now_wall: float | None = None) -> float | None:
        now_wall = time.time() if now_wall is None else now_wall
        data = self._read()
        row = data.get(key)
        if not isinstance(row, dict):
            return None
        ts = float(row.get("updated_at") or 0.0)
        if now_wall - ts > PRIOR_TTL_S:
            return None
        val = row.get("active_w_max")
        return float(val) if isinstance(val, (int, float)) and math.isfinite(val) and val >= 1.0 else None

    def put(self, key: str, w_max: float, *, now_wall: float | None = None) -> None:
        now_wall = time.time() if now_wall is None else now_wall
        data = self._read()
        data[key] = {"active_w_max": round(float(w_max), 2), "updated_at": round(now_wall, 1)}
        # Prune stale entries
        data = {k: v for k, v in data.items() if isinstance(v, dict) and now_wall - float(v.get("updated_at") or 0.0) <= PRIOR_TTL_S}
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            atomic_replace(self.path, json.dumps(data, indent=2).encode("utf-8"), tries=5)
        except OSError:
            pass

    def _read(self) -> dict:
        try:
            got = json.loads(self.path.read_text(encoding="utf-8"))
            return got if isinstance(got, dict) else {}
        except (OSError, ValueError):
            return {}


class SharedThrottleBoard:
    """Lightweight host-local shared cooldown/throttle board in `RTB_CACHE` for independent concurrent `rtb` processes.

    When an external orchestrator (such as `ctrl`) spawns multiple standalone `rtb.play()` or `rtb run` processes on
    the same computer, any process observing a 429 writes a short-lived cooldown stamp (`resume_at`, `w_max`) for that
    bulkhead key so sibling processes automatically pause new launches instead of piling onto the same rate limit.
    """

    def __init__(self, path: Path):
        self.path = Path(path)

    def publish_cooldown(
        self,
        key: str,
        cooldown_s: float,
        *,
        reason: str = "rate_limit",
        now_wall: float | None = None,
        pid: int | None = None,
    ) -> None:
        now_wall = time.time() if now_wall is None else now_wall
        resume_at = now_wall + max(1.0, min(600.0, cooldown_s))
        data = self._read()
        prev = data.get(key) or {}
        if float(prev.get("resume_at") or 0.0) >= resume_at:
            return
        data[key] = {
            "resume_at": round(resume_at, 2),
            "reason": reason,
            "pid": os.getpid() if pid is None else int(pid),
            "updated_at": round(now_wall, 2),
        }
        # Drop expired stamps
        data = {k: v for k, v in data.items() if isinstance(v, dict) and float(v.get("resume_at") or 0.0) > now_wall}
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            atomic_replace(self.path, json.dumps(data).encode("utf-8"), tries=5)
        except OSError:
            pass

    def active_cooldown_s(
        self,
        key: str,
        *,
        now_wall: float | None = None,
        ignore_self: bool = True,
    ) -> tuple[float, str | None]:
        """Remaining host-shared cooldown seconds for `key` published by another process (0.0 if none)."""
        now_wall = time.time() if now_wall is None else now_wall
        row = self._read().get(key)
        if not isinstance(row, dict):
            return 0.0, None
        if ignore_self and row.get("pid") == os.getpid():
            return 0.0, None
        rem = float(row.get("resume_at") or 0.0) - now_wall
        if rem <= 0.0:
            return 0.0, None
        return rem, str(row.get("reason") or "shared host throttle")

    def _read(self) -> dict:
        try:
            got = json.loads(self.path.read_text(encoding="utf-8"))
            return got if isinstance(got, dict) else {}
        except (OSError, ValueError):
            return {}


class BulkheadRegistry:
    """Holds one `AdaptiveLimiter` per provider/solver bulkhead key for a `Run`."""

    def __init__(
        self,
        *,
        config_factory: Callable[[str, bool, float | None], AdaptiveConfig] | None = None,
        prior_store: PriorStore | None = None,
        shared_board: SharedThrottleBoard | None = None,
        clock: Callable[[], float] = time.monotonic,
        rng: Callable[[], float] = random.random,
    ):
        self._lock = threading.RLock()
        self._limiters: dict[str, AdaptiveLimiter] = {}
        self._config_factory = config_factory
        self._prior_store = prior_store
        self._shared_board = shared_board
        self._clock = clock
        self._rng = rng

    def get(self, key: str, *, unbounded: bool = False) -> AdaptiveLimiter:
        with self._lock:
            lim = self._limiters.get(key)
            if lim is None:
                prior = None if (unbounded or self._prior_store is None) else self._prior_store.get(key)
                if self._config_factory is not None:
                    cfg = self._config_factory(key, unbounded, prior)
                else:
                    cfg = AdaptiveConfig.from_env(unbounded=unbounded, prior_w_max=prior)
                lim = AdaptiveLimiter(key, cfg, clock=self._clock, rng=self._rng, prior_w_max=prior)
                self._limiters[key] = lim
            return lim

    def sync_shared(self, key: str, in_flight: int = 0) -> None:
        """Pull any cross-process cooldown published by sibling `rtb` processes on this host."""
        if self._shared_board is None:
            return
        rem, reason = self._shared_board.active_cooldown_s(key)
        if rem > 0.5:
            lim = self.get(key)
            if not lim.config.unbounded:
                lim.note_congestion(in_flight, retry_after_s=rem, reason=f"sibling process: {reason}")

    def publish_shared(self, key: str, cooldown_s: float, reason: str) -> None:
        if self._shared_board is not None and cooldown_s > 0.5:
            self._shared_board.publish_cooldown(key, cooldown_s, reason=reason)

    def save_priors(self) -> None:
        if self._prior_store is None:
            return
        with self._lock:
            for key, lim in self._limiters.items():
                if (w_max := lim.learned_w_max()) is not None:
                    self._prior_store.put(key, w_max)

    def any_fatal(self) -> tuple[str, str] | None:
        with self._lock:
            for key, lim in self._limiters.items():
                if (why := lim.fatal_reason) is not None:
                    return key, why
            return None

    def snapshots(self, in_flight_by_key: dict[str, int] | None = None, now: float | None = None) -> dict[str, dict]:
        in_flight_by_key = in_flight_by_key or {}
        with self._lock:
            return {k: lim.snapshot(in_flight_by_key.get(k, 0), now) for k, lim in sorted(self._limiters.items())}
