"""Deterministic simulated-clock tests for CUBIC `AdaptiveLimiter`, `BulkheadRegistry`, and `target.py` recovery."""

from __future__ import annotations

import pytest

from rtb.core.adaptive import (
    AdaptiveConfig,
    AdaptiveLimiter,
    BulkheadRegistry,
    Cooldown,
    CubicRecovery,
    FatalCircuitOpen,
    HalfOpen,
    LIMITER_NEXT,
    PriorStore,
    SharedThrottleBoard,
    SlowStart,
    SteadyProbing,
    TransientCircuitOpen,
    backoff_delay,
)
from rtb.keeper import target


class FakeClock:
    def __init__(self, t: float = 100.0):
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> float:
        self.t += dt
        return self.t


def _fixed_rng(val: float = 0.5):
    return lambda: val


def test_slow_start_ramps_exponentially_without_cold_stampede():
    clock = FakeClock(0.0)
    lim = AdaptiveLimiter(
        "solver:codex",
        AdaptiveConfig(initial_limit=2, slow_start_step_s=15.0, pace_ramp_s=1.0),
        clock=clock,
        rng=_fixed_rng(0.5),
    )
    assert isinstance(lim.state, SlowStart)
    assert lim.effective_limit(in_flight=0) == 2

    # Pacing spreads launches even inside initial_limit=2
    ok, _, _ = lim.can_acquire(in_flight=0)
    assert ok
    lim.note_launch()
    ok2, why2, wait2 = lim.can_acquire(in_flight=1)
    assert not ok2 and "pacing" in (why2 or "") and wait2 > 0

    # After pacing window passes, second trial can launch
    clock.advance(2.0)
    ok3, _, _ = lim.can_acquire(in_flight=1)
    assert ok3
    lim.note_launch()

    # After 15s of clean active running (no completions even needed yet!), SlowStart doubles 2 -> 4 -> 8 -> 16
    clock.advance(16.0)
    assert lim.effective_limit(in_flight=2) == 4
    clock.advance(16.0)
    assert lim.effective_limit(in_flight=4) == 8
    clock.advance(16.0)
    assert lim.effective_limit(in_flight=8) == 16


def test_slow_start_requires_demand_before_growing_again():
    clock = FakeClock()
    lim = AdaptiveLimiter("solver:test", AdaptiveConfig(initial_limit=2, slow_start_step_s=10), clock=clock)
    clock.advance(11)
    assert lim.effective_limit(in_flight=2) == 4
    # A host with room for three trials can stay busy all day without testing a fourth slot.
    for _ in range(1100):
        clock.advance(15)
        lim.note_success(in_flight=3)
        assert lim.effective_limit(in_flight=3) == 4
    assert lim.learned_w_max() == 3
    clock.advance(11)
    assert lim.effective_limit(in_flight=4) == 8


def test_congestion_epoch_deduplicates_burst_429_storm():
    """10 concurrent trials hitting the SAME 429 burst must cut concurrency ONCE (16 -> 11), never 0.7^10 -> 1."""
    clock = FakeClock(0.0)
    lim = AdaptiveLimiter(
        "solver:codex",
        AdaptiveConfig(initial_limit=16, beta=0.7, epoch_min_s=20.0, base_cooldown_s=10.0),
        clock=clock,
        rng=_fixed_rng(0.5),
    )
    first = lim.note_congestion(in_flight=16, retry_after_s=12.0, reason="http 429")
    assert first["cut"] is True
    assert first["limit"] == 11  # floor(16 * 0.7) == 11
    assert isinstance(lim.state, Cooldown)
    resume_1 = lim.state.resume_at

    # 9 more in-flight trials report 429 over the next 8 seconds -> NO additional multiplicative cuts!
    for i in range(9):
        clock.advance(0.8)
        res = lim.note_congestion(in_flight=16 - i, retry_after_s=10.0, reason="http 429")
        assert res["cut"] is False
        assert res["limit"] == 11

    # A longer Retry-After in the same epoch extends cooldown without cutting limit again
    res_long = lim.note_congestion(in_flight=10, retry_after_s=25.0, reason="http 429")
    assert res_long["cut"] is False
    assert res_long["limit"] == 11
    assert lim.state.resume_at > resume_1


def test_temporary_glitch_recovers_rapidly_via_cubic_curve():
    """A single temporary 429 at W=16 drops to 11, then snaps back to >=14 quickly and reaches 16 cleanly."""
    clock = FakeClock(0.0)
    lim = AdaptiveLimiter(
        "solver:codex",
        AdaptiveConfig(initial_limit=16, beta=0.7, base_cooldown_s=10.0, cubic_k_base_s=60.0),
        clock=clock,
        rng=_fixed_rng(0.5),
    )
    lim.note_congestion(in_flight=16, retry_after_s=10.0, reason="temp 429")
    assert isinstance(lim.state, Cooldown)
    assert lim.state.limit == 11
    assert lim.state.w_max == 16.0

    # Wait out cooldown
    clock.t = lim.state.resume_at + 0.1
    assert lim.effective_limit(in_flight=11) == 11
    assert isinstance(lim.state, CubicRecovery)
    k_s = lim.state.k_s

    # At 25% of K (~17s of clean running!), concave CUBIC jumps fast from 11 -> 13..14!
    clock.advance(0.25 * k_s)
    w_quarter = lim.effective_limit(in_flight=11)
    assert w_quarter >= 13, f"expected rapid concave jump >=13, got {w_quarter}"

    # At 55% of K, near plateau (~15)
    clock.advance(0.30 * k_s)
    w_half = lim.effective_limit(in_flight=14)
    assert w_half >= 15

    # At K, back to full W_max=16 and enters SteadyProbing
    clock.advance(0.50 * k_s)
    w_full = lim.effective_limit(in_flight=15)
    assert w_full >= 16
    assert isinstance(lim.state, SteadyProbing)

    # Sustained clean running past W_max accelerates convexly to discover new headroom!
    clock.advance(k_s)
    w_probed = lim.effective_limit(in_flight=16)
    assert w_probed > 16


def test_fast_convergence_stabilizes_at_real_api_ceiling():
    """If congestion repeats before reaching old W_max, CUBIC Fast Convergence pulls W_max down to the true ceiling."""
    clock = FakeClock(0.0)
    lim = AdaptiveLimiter(
        "solver:codex",
        AdaptiveConfig(initial_limit=16, beta=0.7, epoch_min_s=15.0),
        clock=clock,
        rng=_fixed_rng(0.5),
    )
    # First hit at 16 -> w_max=16, limit=11
    lim.note_congestion(in_flight=16, retry_after_s=10.0)
    assert lim.state.w_max == 16.0
    clock.t = lim.state.epoch_until + 1.0
    assert lim.effective_limit(in_flight=11) == 11
    assert isinstance(lim.state, CubicRecovery)

    # Second hit while still recovering at in_flight=11 (< 16) -> Fast Convergence lowers w_max = 11 * 0.85 = 9.35!
    lim.note_congestion(in_flight=11, retry_after_s=10.0)
    assert isinstance(lim.state, Cooldown)
    assert lim.state.w_max == pytest.approx(11 * 0.85, rel=1e-3)
    assert lim.state.limit == 7


def test_long_horizon_quota_opens_fatal_circuit_for_resume():
    """A 5-hour Codex usage limit (`retry_after_s=15000`) immediately opens a terminal fatal circuit."""
    clock = FakeClock(0.0)
    lim = AdaptiveLimiter("solver:codex", AdaptiveConfig(max_cooldown_s=300.0), clock=clock, rng=_fixed_rng(0.5))
    res = lim.note_congestion(in_flight=4, retry_after_s=15000.0, reason="5h usage limit reached")
    assert res["fatal"] is True
    assert isinstance(lim.state, FatalCircuitOpen)
    assert LIMITER_NEXT[FatalCircuitOpen] == frozenset()
    assert lim.fatal_reason is not None
    ok, why, _ = lim.can_acquire(in_flight=0)
    assert not ok and "fatal" in (why or "")
    can_r, _ = lim.can_retry()
    assert not can_r
    # Calling note_fatal / note_congestion again stays cleanly in FatalCircuitOpen without crashing
    again = lim.note_fatal(reason="duplicate")
    assert again["fatal"] is True and again["cut"] is False
    with pytest.raises(RuntimeError, match="no move from FatalCircuitOpen to HalfOpen"):
        lim._to(HalfOpen(opened_at=0.0, probe_started_at=1.0, reason="x", open_count=1, w_max=2.0))


def test_repeated_floor_outage_uses_half_open_canary_recovery():
    clock = FakeClock(0.0)
    lim = AdaptiveLimiter(
        "solver:claude",
        AdaptiveConfig(initial_limit=1, drops_at_floor_to_open=2, epoch_min_s=5.0, base_cooldown_s=5.0,
                       outage_probe_base_s=20.0),
        clock=clock,
        rng=_fixed_rng(0.5),
    )
    lim.note_congestion(in_flight=1, retry_after_s=5.0, reason="503")
    clock.t = lim.state.epoch_until + 1.0
    # Second drop at floor W=1 (even after Cooldown expires -> CubicRecovery) opens TransientCircuitOpen!
    lim.note_congestion(in_flight=1, retry_after_s=5.0, reason="503")
    assert isinstance(lim.state, TransientCircuitOpen)

    # Advance past probe_at -> transitions to HalfOpen allowing 1 single canary
    clock.t = lim.state.probe_at + 1.0
    ok1, _, _ = lim.can_acquire(in_flight=0)
    assert ok1 and isinstance(lim.state, HalfOpen)
    # A stale pre-circuit completion before canary launches must NOT close HalfOpen prematurely
    lim.note_success(in_flight=0)
    assert isinstance(lim.state, HalfOpen)
    lim.note_launch()
    # Second trial blocked while canary is in flight
    ok2, _, _ = lim.can_acquire(in_flight=1)
    assert not ok2

    # Canary succeeds -> recovers into CubicRecovery!
    lim.note_success(in_flight=1)
    assert isinstance(lim.state, CubicRecovery)


def test_slow_start_does_not_credit_idle_time():
    """Long idle period with in_flight=0 must not inflate clean_s when the first trial starts."""
    clock = FakeClock(0.0)
    lim = AdaptiveLimiter(
        "solver:codex",
        AdaptiveConfig(initial_limit=2, slow_start_step_s=15.0, pace_ramp_s=0.0),
        clock=clock,
        rng=_fixed_rng(0.5),
    )
    clock.advance(60.0)
    assert lim.effective_limit(in_flight=0) == 2
    clock.advance(1.0)
    assert lim.effective_limit(in_flight=1) == 2  # only 1s active, NOT 61s!


def test_retry_budget_prevents_cascading_retry_storm():
    clock = FakeClock(0.0)
    lim = AdaptiveLimiter(
        "solver:codex",
        AdaptiveConfig(retry_budget_burst=3, retry_budget_min_window=6, retry_budget_ratio=0.35),
        clock=clock,
    )
    # 3 successes + 3 retries exhaust burst tokens, then 50% retry ratio > 35% blocks further retries
    for _ in range(3):
        lim.note_success(in_flight=1)
    # note_success refilled up to burst=3; burn 3+3 retries
    for _ in range(6):
        lim.record_retry()
    ok, why = lim.can_retry()
    assert not ok and "retry budget exhausted" in (why or "")


def test_prior_store_and_shared_throttle_board(tmp_path):
    priors = PriorStore(tmp_path / "priors.json")
    priors.path.write_text('{"solver:codex": {"w_max": 1e64, "updated_at": 1000}}')
    assert priors.get("solver:codex", now_wall=1100.0) is None
    priors.put("solver:codex", 14.0, now_wall=1000.0)
    assert priors.get("solver:codex", now_wall=1100.0) == 14.0
    assert priors.get("solver:codex", now_wall=1000.0 + 25 * 3600) is None  # expired after 24h

    board = SharedThrottleBoard(tmp_path / "throttle.json")
    # Self-published cooldowns must NOT self-poison the publishing process
    board.publish_cooldown("solver:self", 30.0, reason="own 429", now_wall=2000.0)
    assert board.active_cooldown_s("solver:self", now_wall=2010.0) == (0.0, None)
    # Sibling-process cooldowns ARE honored
    board.publish_cooldown("solver:codex", 30.0, reason="sibling 429", now_wall=2000.0, pid=999_999)
    rem, reason = board.active_cooldown_s("solver:codex", now_wall=2010.0)
    assert rem == pytest.approx(20.0, abs=0.5) and reason == "sibling 429"
    rem_after, _ = board.active_cooldown_s("solver:codex", now_wall=2035.0)
    assert rem_after == 0.0

    reg = BulkheadRegistry(prior_store=priors, shared_board=board)
    lim_house = reg.get("house", unbounded=True)
    assert lim_house.effective_limit(in_flight=100) is None
    assert backoff_delay(2, base_s=2.0, cap_s=30.0, rng=_fixed_rng(0.5)) > 0


def test_keeper_target_deduplicates_burst_voids_and_recovers_cubically():
    """6 concurrent machine voids in one transient stall drop target ONCE (0.80 -> 0.64), then recover quickly."""
    t = 100.0
    st = target.Steady(share=0.80, clean=0, share_max=0.80)
    # 6 concurrent trials void within 5 seconds of one stall
    for i in range(6):
        st = target.moved(st, target.What.MACHINE, t + i * 0.8)
    assert isinstance(st, target.BackedOff)
    assert st.share == pytest.approx(0.64, abs=1e-4), f"burst collapse occurred: {st}"
    assert st.share_max == pytest.approx(0.80, abs=1e-4)

    # Jump past hold and complete clean trials spaced by real elapsed time -> CUBIC snaps back toward 0.80!
    t = st.until + 1.0
    st = target.moved(st, target.What.COUNTED, t)  # first clean post-hold anchors clean clock
    st = target.moved(st, target.What.COUNTED, t + 90.0)  # 90s clean -> concave jump
    assert st.share >= 0.75, f"expected rapid CUBIC recovery >= 0.75, got {st.share}"
    st = target.moved(st, target.What.COUNTED, t + 190.0)  # full K reached -> Steady at 0.80
    assert isinstance(st, target.Steady)
    assert st.share == pytest.approx(0.80, abs=1e-4)


def test_fair_grant_does_not_starve_waiting_or_freshly_joined_peers(tmp_path):
    """Multi-host fair share records waiting peer demand even while global cap is full, and counts
    freshly-joined peers so whichever host polls first cannot monopolize all global slots."""
    import threading
    from rtb.bench.run import HostHealth, Joined, Run

    class _FakeQueue:
        def __init__(self):
            self.held: dict[str, list[str]] = {}

        def held_by(self, name: str) -> list[str]:
            return list(self.held.get(name, ()))

        def in_flight_count(self) -> int:
            return sum(len(v) for v in self.held.values())

    run = object.__new__(Run)
    run.lock = threading.RLock()
    run.queue = _FakeQueue()
    run.host_health = HostHealth()
    run.bulkheads = BulkheadRegistry(
        config_factory=lambda _k, unbounded, _p: AdaptiveConfig(unbounded=unbounded, initial_limit=2, max_limit=2),
        prior_store=PriorStore(tmp_path / "priors.json"),
        shared_board=SharedThrottleBoard(tmp_path / "throttle.json"),
    )
    run._bulkhead = "solver:codex"
    run._bulkhead_unbounded = False
    run.machines = {"host-a": Joined(100.0), "host-b": Joined(100.2)}
    run.heard = {"host-a": 100.0, "host-b": 100.2}
    run._machine_demand = {}

    # Case 1: Both joined at t=100; host-a polls first -> capped at 1 (not 2!), leaving slot #2 for host-b.
    avail_a, _ = run._fair_grant("host-a", wanted_total=4, now=100.5)
    assert avail_a == 1, f"host-a monopolized t=0 slots: {avail_a}"
    run.queue.held["host-a"] = ["t1"]
    avail_b, _ = run._fair_grant("host-b", wanted_total=4, now=100.6)
    assert avail_b == 1, f"host-b should receive the second slot: {avail_b}"

    # Case 2: Suppose host-a already held both slots (in_flight == 2) when host-b first asks for work.
    run._machine_demand = {"host-a": (4, 110.0)}
    run.machines = {"host-a": Joined(90.0), "host-b": Joined(90.0)}
    run.queue.held = {"host-a": ["t1", "t2"], "host-b": []}
    avail_b_full, _ = run._fair_grant("host-b", wanted_total=4, now=111.0)
    assert avail_b_full == 0
    assert "host-b" in run._machine_demand, "waiting peer demand must be recorded before full-cap early return"

    # host-a finishes one trial (in_flight 2 -> 1) and immediately polls: must yield slot to starved host-b!
    run.queue.held["host-a"] = ["t1"]
    avail_a_after, _ = run._fair_grant("host-a", wanted_total=4, now=112.0)
    assert avail_a_after == 0, f"host-a re-grabbed slot while host-b was starved: {avail_a_after}"
    avail_b_after, _ = run._fair_grant("host-b", wanted_total=4, now=113.0)
    assert avail_b_after == 1

    # Case 3: If host-b is quarantined (health_weight == 0), host-a MAY work-steal the open slot.
    run.queue.held = {"host-a": ["t1"], "host-b": []}
    run.host_health.note_infra_void("host-b", "camera_failed", now=113.5, active_peers=1)
    run.host_health.note_infra_void("host-b", "camera_failed", now=113.6, active_peers=1)
    run.host_health.note_infra_void("host-b", "camera_failed", now=113.7, active_peers=1)
    assert run.host_health.health_weight("host-b", now=114.0) == 0.0
    avail_a_steal, _ = run._fair_grant("host-a", wanted_total=4, now=114.0)
    assert avail_a_steal == 1, f"host-a should work-steal when peer is quarantined: {avail_a_steal}"
