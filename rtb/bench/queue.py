"""A run's queue: where each of its trials stands, and the one place that moves it.

A trial is `Waiting`, `Leased` to a machine, `Done` with its record, or `Skipped` with why. A machine takes waiting
trials under a lease (`lease`), which every word it says renews (`renew`); a trial it ends comes back with its record
(`finish`).

**Categorized retries.** Different failure causes consume independent retry budgets (up to `MAX_TOTAL_TRIES` overall):
- Zero-cost startup/transport failures (`not_started`, `no_room`, `no_answer`, `boot_failed`, `machine_lost`,
  `network_unavailable`): up to `NOT_STARTED_TRIES` (5) with jittered backoff;
- Machine-caused runtime voids (`world_lag`, `world_late`, `host_stalled`, `camera_late`, `memory_killed`): up to
  `VOID_TRIES` (3), avoiding the failed host first while another healthy host exists;
- Upstream API/policy transient throttles (`upstream_rate_limit`, `upstream_overloaded`, `upstream_transient_network`):
  up to `UPSTREAM_TRIES` (5), gated by the coordinator's global `AdaptiveLimiter` retry budget and cooldown timer
  without blacklisting the healthy host that ran the trial. Fatal upstream errors (`upstream_quota_exhausted`, fatal
  `upstream_auth_error`) are never retried.

**Locality affinity & host health quarantine.** `lease` optionally prefers trials matching a worker's warm `(robot,
world)` kinds so `StandingSlot` and shared renderer VRAM stay hot. `HostHealth` tracks consecutive infrastructure voids
per machine and temporarily quarantines sick hosts with half-open single-canary probing so one broken workstation never
poisons the whole queue.

Every move is `_to`'s, along `NEXT`, under one lock: the queue is the run's, and each machine's connection is its own
thread (rtb/bench/run.py).
"""

from __future__ import annotations

import random
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace

from ..core.adaptive import backoff_delay
from ..core.runner import VOID_TRIES, RunVoid, refuse_void
from ..moves import no_move
from ..trial.classify import stopped_by_owner
from .bench import Planned

LEASE_S = 60.0  # a lease's length: a machine that says nothing for this long is lost, and its trials wait again
START_AGAIN_S = 30.0  # upper cap for zero-cost startup retry backoff (monkeypatched small in tests)
NOT_STARTED_TRIES = 5  # zero-cost startup / transport retries (no solver spend)
UPSTREAM_TRIES = 5  # upstream transient 429/529/503 retries (further bounded by AdaptiveLimiter retry budget)
MAX_TOTAL_TRIES = 7  # absolute safety cap across mixed failure categories
QUARANTINE_VOIDS = 3  # consecutive host-infra voids on one machine before quarantine when peers are healthy
INFRA_FAILURES = frozenset({
    "boot_failed", "no_room", "no_answer", "gpu_lost", "network_unavailable",
    "memory_killed", "world_gone", "camera_failed", "machine_lost",
})


@dataclass(frozen=True)
class Waiting:
    """Not under way: `tries`, the void tries so far (each one's record), `avoid`, the machines they voided on, and
    `after` (`time.monotonic`), before which it is not leased again."""

    tries: tuple[dict, ...] = ()
    avoid: frozenset[str] = frozenset()
    after: float = 0.0


@dataclass(frozen=True)
class Leased:
    """Under way on `machine`, its lease running to `until` (`time.monotonic`); `was`, where it stood."""

    machine: str
    until: float
    was: Waiting


@dataclass(frozen=True)
class Done:
    """Its record is in: its last try's."""

    record: dict


@dataclass(frozen=True)
class Skipped:
    """Never run, for `why`."""

    why: str


State = Waiting | Leased | Done | Skipped
NEXT: dict[type, frozenset[type]] = {
    Waiting: frozenset({Leased, Done, Skipped}),  # Done: drained after a void try, its last void its record
    Leased: frozenset({Waiting, Done}),  # Waiting: a void try, or a lost machine
    Done: frozenset(), Skipped: frozenset()}


def void_of(record: dict) -> dict | None:
    """The void a record's result carries (rtb/core/runner.py's `refuse_void`: the machine's verdict on its run), or
    None for a run that counts or failed in another way."""
    try:
        refuse_void(record.get("result") or {})
    except RunVoid as e:
        return e.voids[0]
    return None


def upstream_void_of(record: dict) -> dict | None:
    """The upstream void dict if `record` voided due to an external API/policy error (`upstream_*`), else None."""
    v = void_of(record)
    if v is not None and str(v.get("failure") or "").startswith("upstream_"):
        return v
    return None


def is_fatal_upstream(record: dict) -> bool:
    """Whether `record` carries a fatal upstream failure (quota exhaustion / invalid credentials)."""
    v = upstream_void_of(record)
    if v is None:
        return False
    return bool(v.get("fatal")) or v.get("failure") in ("upstream_quota_exhausted", "upstream_auth_error")


def runs_again(record: dict) -> bool:
    """Whether the record's void makes the trial eligible to run again: never owner-stopped, never fatal/non-retryable upstream."""
    v = void_of(record)
    if v is None or stopped_by_owner(record.get("result") or {}):
        return False
    if str(v.get("failure") or "").startswith("upstream_"):
        if v.get("fatal") or v.get("retryable") is False:
            return False
    return True


def _failure_bucket(record: dict) -> str:
    """Classify a void record into its independent retry-budget category: `upstream`, `not_started`, or `host`."""
    if upstream_void_of(record) is not None:
        return "upstream"
    if _never_started(record):
        return "not_started"
    return "host"


def _budget_allows(tries: tuple[dict, ...], latest: dict) -> bool:
    """Whether `latest` (already appended into `tries`) stays within its category's retry allowance and `MAX_TOTAL_TRIES`."""
    if len(tries) >= MAX_TOTAL_TRIES:
        return False
    bucket = _failure_bucket(latest)
    count = sum(1 for r in tries if _failure_bucket(r) == bucket)
    cap = UPSTREAM_TRIES if bucket == "upstream" else NOT_STARTED_TRIES if bucket == "not_started" else VOID_TRIES
    return count < cap


def lost(trial: Planned, try_: int, machine: str, why: str) -> dict:
    """The record of a try whose machine was lost (the module's text): void, the machine's doing."""
    return {"trial": trial.said(), "try": try_, "case": trial.label, "robot": trial.robot, "seed": trial.seed,
            "players": dict(trial.players), "machine_name": machine, "valid": False,
            "problems": [f"its machine {machine} was lost: {why}"], "notes": [], "metrics": {},
            "result": {"void": {"failure": "machine_lost", "t_s": 0.0, "why": f"{machine}: {why}"}}}


def _never_started(record: dict) -> bool:
    cost = (record.get("result") or {}).get("cost") or record.get("cost") or {}
    v = void_of(record) or {}
    return cost.get("source") == "not_started" or v.get("failure") in (
        "machine_lost", "no_room", "no_answer", "boot_failed", "network_unavailable", "gpu_lost"
    )


# ------------------------------------------------------------------------------------------- per-host health / quarantine


@dataclass(frozen=True)
class HostHealthy:
    """Host is healthy and eligible for full fair-share leases."""

    consecutive_infra_voids: int = 0


@dataclass(frozen=True)
class HostQuarantined:
    """Host is temporarily quarantined after repeated infrastructure voids until `until`."""

    until: float
    quarantine_count: int
    consecutive_infra_voids: int


@dataclass(frozen=True)
class HostHalfOpen:
    """Quarantine expired: host may run at most one canary probe trial (`probe_launched`)."""

    quarantine_count: int
    consecutive_infra_voids: int
    probe_launched: bool = False


HostHealthState = HostHealthy | HostQuarantined | HostHalfOpen
HOST_HEALTH_NEXT: dict[type, frozenset[type]] = {
    HostHealthy: frozenset({HostHealthy, HostQuarantined}),
    HostQuarantined: frozenset({HostQuarantined, HostHalfOpen, HostHealthy}),
    HostHalfOpen: frozenset({HostHalfOpen, HostHealthy, HostQuarantined}),
}


@dataclass
class _HostRecord:
    state: HostHealthState = field(default_factory=HostHealthy)
    total_clean: int = 0
    total_infra_voids: int = 0

    def to(self, machine: str, new: HostHealthState) -> None:
        if type(new) not in HOST_HEALTH_NEXT[type(self.state)]:
            raise no_move(f"HostHealth({machine})", self.state, new)
        self.state = new


class HostHealth:
    """Tracks per-host infrastructure health with an explicit `Healthy | Quarantined | HalfOpen` state machine.

    Upstream API errors (`upstream_*`) are never blamed on a host.
    """

    def __init__(self, *, threshold: int = QUARANTINE_VOIDS, rng: Callable[[], float] = random.random):
        self.threshold = max(2, threshold)
        self.rng = rng
        self._lock = threading.Lock()
        self._hosts: dict[str, _HostRecord] = {}

    def _advance(self, machine: str, rec: _HostRecord, now: float) -> HostHealthState:
        st = rec.state
        if isinstance(st, HostQuarantined) and now >= st.until:
            rec.to(machine, HostHalfOpen(
                quarantine_count=st.quarantine_count,
                consecutive_infra_voids=st.consecutive_infra_voids,
                probe_launched=False,
            ))
        return rec.state

    def state(self, machine: str) -> HostHealthState:
        """Return the current immutable health state for `machine`."""
        with self._lock:
            rec = self._hosts.get(machine)
            return rec.state if rec is not None else HostHealthy()

    def note_success(self, machine: str) -> None:
        with self._lock:
            rec = self._hosts.setdefault(machine, _HostRecord())
            rec.to(machine, HostHealthy(consecutive_infra_voids=0))
            rec.total_clean += 1

    def note_launch(self, machine: str) -> None:
        """Mark that a lease was actually granted to `machine` (locks the half-open canary slot)."""
        with self._lock:
            rec = self._hosts.get(machine)
            if rec is not None and isinstance(rec.state, HostHalfOpen) and not rec.state.probe_launched:
                rec.to(machine, replace(rec.state, probe_launched=True))

    def note_infra_void(self, machine: str, failure: str, now: float, *, active_peers: int = 0) -> bool:
        """Record an infrastructure void on `machine`. Returns True if this moved `machine` into quarantine."""
        if failure not in INFRA_FAILURES:
            return False
        with self._lock:
            rec = self._hosts.setdefault(machine, _HostRecord())
            st = self._advance(machine, rec, now)
            rec.total_infra_voids += 1
            consec = st.consecutive_infra_voids + 1
            # On a single-machine run, only quarantine briefly after twice the threshold so a solo host isn't stalled
            trigger = self.threshold if active_peers > 0 else self.threshold * 2
            if isinstance(st, HostHalfOpen) or consec >= trigger:
                prev_q = st.quarantine_count if isinstance(st, (HostQuarantined, HostHalfOpen)) else 0
                q_count = prev_q + 1
                base = min(30.0, max(0.2, START_AGAIN_S))
                delay = backoff_delay(q_count, base_s=base, cap_s=base * 4.0, rng=self.rng)
                rec.to(machine, HostQuarantined(
                    until=now + delay,
                    quarantine_count=q_count,
                    consecutive_infra_voids=consec,
                ))
                return True
            if isinstance(st, HostHealthy):
                rec.to(machine, HostHealthy(consecutive_infra_voids=consec))
            elif isinstance(st, HostQuarantined):
                rec.to(machine, replace(st, consecutive_infra_voids=consec))
            return False

    def lease_cap(self, machine: str, in_flight: int, now: float) -> tuple[int | None, str | None]:
        """Return `(max_additional_leases, reason_if_throttled)`: `None` means healthy/uncapped."""
        with self._lock:
            rec = self._hosts.get(machine)
            if rec is None:
                return None, None
            st = self._advance(machine, rec, now)
            if isinstance(st, HostHealthy):
                return None, None
            if isinstance(st, HostQuarantined):
                rem = max(0.1, st.until - now)
                return 0, f"host quarantined after {st.consecutive_infra_voids} consecutive voids ({rem:.1f}s remaining)"
            # HostHalfOpen -> allow 1 single canary trial to test recovery
            if st.probe_launched or in_flight >= 1:
                return 0, "host half-open canary already running"
            return 1, "host half-open canary probe"

    def health_weight(self, machine: str, now: float) -> float:
        """Relative scheduling weight in `[0.0, 1.0]` used for multi-host fair-share allocation."""
        with self._lock:
            rec = self._hosts.get(machine)
            if rec is None:
                return 1.0
            st = self._advance(machine, rec, now)
            if isinstance(st, HostQuarantined):
                return 0.0
            if st.consecutive_infra_voids == 0:
                return 1.0
            return max(0.2, 1.0 / (1.0 + st.consecutive_infra_voids))

    def snapshot(self, now: float) -> dict[str, dict]:
        with self._lock:
            out = {}
            for name, rec in sorted(self._hosts.items()):
                st = self._advance(name, rec, now)
                if isinstance(st, HostQuarantined):
                    label = "quarantined"
                    extra = {"quarantine_remaining_s": round(max(0.0, st.until - now), 1)}
                elif isinstance(st, HostHalfOpen):
                    label = "half_open"
                    extra = {"probe_launched": st.probe_launched}
                else:
                    label = "healthy"
                    extra = {}
                out[name] = {
                    "state": label,
                    "consecutive_infra_voids": st.consecutive_infra_voids,
                    "total_clean": rec.total_clean,
                    "total_infra_voids": rec.total_infra_voids,
                    **extra,
                }
            return out


# --------------------------------------------------------------------------------------------------------- Queue


@dataclass
class Queue:
    """The run's trials (`trials`, the plan's, its N/A ones among them already `Done`) and where each stands
    (the module's text). `told(trial, state)` hears every move, outside the lock."""

    trials: Sequence[Planned]
    told: Callable[[Planned, State], None] = lambda trial, state: None
    states: dict[str, State] = field(default_factory=dict)
    machines: set[str] = field(default_factory=set)  # those joined and not lost, which a rerun may go to
    drained: str | None = None  # why nothing more is leased, once it is so
    per_host: int | None = None
    stop_on_void: bool = False

    def __post_init__(self) -> None:
        self._lock = threading.RLock()
        self._by_id = {trial.id: trial for trial in self.trials}
        if len(self._by_id) != len(self.trials):  # one state for two trials: one played, both counted
            twice = sorted({trial.id for trial in self.trials if sum(t.id == trial.id for t in self.trials) > 1})
            raise ValueError(f"trials planned twice under one id: {', '.join(twice)}")
        for trial in self.trials:
            self.states.setdefault(trial.id, Waiting())

    def _to(self, trial_id: str, new: State, events: list[tuple[Planned, State]] | None = None) -> None:
        old = self.states[trial_id]
        if type(new) not in NEXT[type(old)]:
            raise no_move(f"trial {trial_id}", old, new)
        self.states[trial_id] = new
        item = (self._by_id[trial_id], new)
        if events is not None:
            events.append(item)
        else:
            self.told(*item)

    def _notify(self, events: list[tuple[Planned, State]]) -> None:
        for trial, state in events:
            self.told(trial, state)

    # ------------------------------------------------------------------------------------------- a machine's words
    def join(self, machine: str) -> None:
        with self._lock:
            self.machines.add(machine)

    def waiting(self, machine: str, now: float | None = None) -> list[tuple[tuple, int, Planned]]:
        """Each kind of trial that waits and `machine` may take now: the kind, how many, and the first of them, in the
        plan's order."""
        now = time.monotonic() if now is None else now
        with self._lock:
            kinds: dict[tuple, list] = {}
            for trial in self.trials:
                if self._may(trial, machine, now):
                    kinds.setdefault(trial.kind, [0, trial])[0] += 1
            return [(kind, n, first) for kind, (n, first) in kinds.items()]

    def _may(self, trial: Planned, machine: str, now: float) -> bool:
        state = self.states[trial.id]
        if not isinstance(state, Waiting) or state.after > now:
            return False
        others = self.machines - state.avoid  # a rerun goes to another machine first, while there is one
        return machine not in state.avoid or not others

    def lease(
        self,
        machine: str,
        wanted: dict[tuple, int],
        now: float | None = None,
        *,
        prefer_kinds: Sequence[tuple] = (),
        max_total: int | None = None,
    ) -> list[tuple[Planned, int]]:
        """Up to `wanted[kind]` waiting trials of each kind (and at most `max_total` overall), leased to `machine`.

        When `prefer_kinds` is provided (warm slot / loaded world affinity hints from the worker), matching waiting
        trials are leased ahead of cold kinds to maximize `StandingSlot` and shared renderer cache hit rates.
        """
        now = time.monotonic() if now is None else now
        out: list[tuple[Planned, int]] = []
        events: list[tuple[Planned, State]] = []
        with self._lock:
            if self.per_host is not None:
                left_here = self.per_host - len(self.held_by(machine))
                max_total = left_here if max_total is None else min(left_here, max_total)
            if max_total is not None and max_total <= 0:
                return out
            left = dict(wanted)
            preferred_set = set(prefer_kinds)
            # Two passes when affinity hints exist: warm kinds first, then remaining plan order
            passes = (
                ([t for t in self.trials if t.kind in preferred_set], [t for t in self.trials if t.kind not in preferred_set])
                if preferred_set
                else (self.trials,)
            )
            done_cap = False
            for group in passes:
                if done_cap:
                    break
                for trial in group:
                    if max_total is not None and len(out) >= max_total:
                        done_cap = True
                        break
                    if left.get(trial.kind, 0) > 0 and self._may(trial, machine, now):
                        was = self.states[trial.id]
                        self._to(trial.id, Leased(machine, now + LEASE_S, was), events)
                        left[trial.kind] -= 1
                        out.append((trial, len(was.tries) + 1))
        self._notify(events)
        return out

    def renew(self, machine: str, now: float | None = None) -> None:
        """Every lease `machine` holds, run on from now."""
        now = time.monotonic() if now is None else now
        with self._lock:
            for trial_id, state in self.states.items():
                if isinstance(state, Leased) and state.machine == machine:
                    self.states[trial_id] = replace(state, until=now + LEASE_S)  # the same lease, longer: no move

    def holds_try(self, machine: str, trial_id: str, n: int) -> bool:
        """Only the current lease holder may submit this attempt."""
        with self._lock:
            state = self.states.get(trial_id)
            return isinstance(state, Leased) and state.machine == machine and n == len(state.was.tries) + 1

    def finish(
        self,
        machine: str,
        trial_id: str,
        record: dict,
        now: float | None = None,
        *,
        allow_retry: bool = True,
        retry_after: float | None = None,
    ) -> State | None:
        """A trial `machine` ended, with its record: its record (`Done`), or a void try and back to waiting (the
        module's text); where it stands now. None where the trial is no longer leased to it (its lease ran out first):
        the record is not the run's."""
        now = time.monotonic() if now is None else now
        events: list[tuple[Planned, State]] = []
        with self._lock:
            state = self.states.get(trial_id)
            if not isinstance(state, Leased) or state.machine != machine:
                return None
            if "try" in record and record["try"] != len(state.was.tries) + 1:
                return None
            self._ended(
                trial_id,
                state,
                {**record, "machine_name": record.get("machine_name") or machine},
                now,
                allow_retry=allow_retry,
                retry_after=retry_after,
                events=events,
            )
            res = self.states[trial_id]
        self._notify(events)
        return res

    def lose(self, machine: str, why: str, now: float | None = None) -> list[str]:
        """`machine` is gone (`why`): each trial it held is a void try, and waits again where it has tries left. The
        trials, by id."""
        now = time.monotonic() if now is None else now
        events: list[tuple[Planned, State]] = []
        with self._lock:
            self.machines.discard(machine)
            held = [(trial_id, state) for trial_id, state in self.states.items()
                    if isinstance(state, Leased) and state.machine == machine]
            for trial_id, state in held:
                self._ended(trial_id, state, lost(self._by_id[trial_id], len(state.was.tries) + 1, machine, why), now,
                            events=events)
            out = [trial_id for trial_id, _ in held]
        self._notify(events)
        return out

    def unplayed(self, machine: str, playing: set[str], why: str, now: float | None = None) -> list[str]:
        """The trials leased to `machine` that it says it no longer plays (`playing`, its word) and whose record never
        came, as when its give failed: each a void try, as a lost machine's are, so that none is leased for ever. By
        id. (A machine lists a trial until its give has ended, and the run moves it as the give comes.)"""
        now = time.monotonic() if now is None else now
        events: list[tuple[Planned, State]] = []
        with self._lock:
            held = [(trial_id, state) for trial_id, state in self.states.items()
                    if isinstance(state, Leased) and state.machine == machine and trial_id not in playing]
            for trial_id, state in held:
                self._ended(trial_id, state, lost(self._by_id[trial_id], len(state.was.tries) + 1, machine, why), now,
                            events=events)
            out = [trial_id for trial_id, _ in held]
        self._notify(events)
        return out

    def expire(self, now: float | None = None) -> list[str]:
        """The machines whose leases ran out with nothing said: each lost (`lose`)."""
        now = time.monotonic() if now is None else now
        with self._lock:
            silent = sorted({state.machine for state in self.states.values()
                             if isinstance(state, Leased) and state.until <= now})
        for machine in silent:
            self.lose(machine, f"it said nothing for {LEASE_S:g} s", now)
        return silent

    def _ended(
        self,
        trial_id: str,
        state: Leased,
        record: dict,
        now: float,
        *,
        allow_retry: bool = True,
        retry_after: float | None = None,
        events: list[tuple[Planned, State]] | None = None,
    ) -> None:
        tries = (*state.was.tries, record)
        if self.stop_on_void or not (allow_retry and runs_again(record) and _budget_allows(tries, record)):
            self._to(trial_id, Done(_with_tries(record, tries[:-1])), events)
        elif self.drained:
            self._give_up(trial_id, tries, self.drained, events)
        else:
            is_upstream = upstream_void_of(record) is not None
            # Upstream API 429/503 is NOT the worker machine's fault: don't blacklist healthy machines on upstream voids
            avoid = state.was.avoid if is_upstream else (state.was.avoid | {state.machine})
            if retry_after is not None:
                after = retry_after
            elif _never_started(record):
                delay = backoff_delay(len(tries), base_s=max(0.05, START_AGAIN_S * 0.25), cap_s=START_AGAIN_S)
                after = now + min(START_AGAIN_S, delay)
            else:
                after = 0.0
            self._to(trial_id, Waiting(tries, avoid, after), events)

    def _give_up(self, trial_id: str, tries: tuple[dict, ...], why: str,
                 events: list[tuple[Planned, State]] | None = None) -> None:
        """A trial not run again, for `why`: its last void try is its record, saying so, or it is skipped where it had
        no try."""
        if not tries:
            self._to(trial_id, Skipped(why), events)
            return
        last = tries[-1]
        noted = {**last, "problems": [*last.get("problems", []), f"void, and not run again: {why}"]}
        self._to(trial_id, Done(_with_tries(noted, tries[:-1])), events)

    def skip(self, kind: tuple, why: str) -> list[str]:
        """Every trial of `kind` that waits, given up for `why` (no machine of the run could ever hold one): by id."""
        events: list[tuple[Planned, State]] = []
        with self._lock:
            out = [trial.id for trial in self.trials
                   if trial.kind == kind and isinstance(self.states[trial.id], Waiting)]
            for trial_id in out:
                self._give_up(trial_id, self.states[trial_id].tries, why, events)
        self._notify(events)
        return out

    # ----------------------------------------------------------------------------------------------- the run's
    def drain(self, why: str) -> None:
        """Lease nothing more, for `why`: each waiting trial given up, and each try that voids from now on."""
        events: list[tuple[Planned, State]] = []
        with self._lock:
            self.drained = why
            for trial_id, state in list(self.states.items()):
                if isinstance(state, Waiting):
                    self._give_up(trial_id, state.tries, why, events)
        self._notify(events)

    def over(self) -> bool:
        """Whether every trial has its record or was skipped."""
        with self._lock:
            return all(isinstance(state, (Done, Skipped)) for state in self.states.values())

    def held_by(self, machine: str) -> list[str]:
        with self._lock:
            return [trial_id for trial_id, state in self.states.items()
                    if isinstance(state, Leased) and state.machine == machine]

    def in_flight_count(self) -> int:
        with self._lock:
            return sum(1 for state in self.states.values() if isinstance(state, Leased))

    def next_ready_in(self, now: float | None = None) -> float | None:
        """Seconds until the earliest delayed waiting trial becomes eligible (0.0 if any is ready now, None if none waiting)."""
        now = time.monotonic() if now is None else now
        with self._lock:
            waiting = [s for s in self.states.values() if isinstance(s, Waiting)]
            if not waiting:
                return None
            earliest = min(s.after for s in waiting)
            return max(0.0, earliest - now)

    def counts(self) -> dict[str, int]:
        with self._lock:
            out: dict[str, int] = {}
            for state in self.states.values():
                out[type(state).__name__.lower()] = out.get(type(state).__name__.lower(), 0) + 1
            return out

    def each(self) -> list[tuple[Planned, State]]:
        """Each trial and where it stands, in the plan's order."""
        with self._lock:
            return [(trial, self.states[trial.id]) for trial in self.trials]


def _with_tries(record: dict, tries: tuple[dict, ...]) -> dict:
    """A record with the void tries before it (`void_tries`: each one's machine, void, problems and what its solvers
    reported spending, rtb/bench/report.py's `measured_usd`)."""
    from .report import measured_usd

    if not tries:
        return record
    return {**record, "void_tries": [{"machine": t.get("machine_name"), "void": void_of(t), "problems": t["problems"],
                                      "cost_usd": measured_usd(t), "attempt_id": t.get("attempt_id")} for t in tries]}
