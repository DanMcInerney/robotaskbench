"""Pacing: real time when an agent drives, as fast as possible for scripted runs.

In real time the world never waits: if the simulation falls behind the wall clock the lag is recorded, and a run whose
lag ever passes its line is flagged (`lag_flagged`; rtb/core/voids.py's `world_lag` voids it where no gate of the
real-time host judges the world): its robot's own (`Plant.lag_line_s`), a solo Crazyflie or PX4 quad’s 0.15 s, else LAG_FLAG_S,
1 s (Robo-bench's rule). Until 2 December 2026 every run's was 1 s, so a lone drone flown over a link on the wall's
clock could be a second late in simulated time and its run scored. The lag is measured from the latest moment the
world was paced to, so a program paced ahead of the ticks (`lead_s`, rtb/core/bridge.py) is not counted as lagging by
its lead. A realtime report says when the worst lag came (`max_lag_t`, sim time) and how much wall time the world
spent more than LAG_BEHIND_S behind (`behind_s`): one stall, or a slow drift through the run. This module is the one
that measures lag.

What the lag is made of: in real time, each stage of the episode's loop (`lap`, which `episode.drive` calls after each
thing it calls) is timed on the wall, less the time the world waited in it (`sync`'s sleeps, and `idle`, the bridge's
wait for its client's requests), and the report gives each stage's total and its worst tick (`stages`).
"""

from __future__ import annotations

import time
from typing import Literal

LAG_FLAG_S = 1.0  # a run whose lag ever passes this is flagged, unless its robot has a line of its own
LAG_BEHIND_S = 0.1  # the world is behind, for `behind_s`, while it lags more than this


class Pacer:
    def __init__(self, mode: Literal["realtime", "fast"] = "fast", lag_line_s: float = LAG_FLAG_S):
        if mode not in ("realtime", "fast"):
            raise ValueError(f"clock mode {mode!r}")
        if not lag_line_s > 0:
            raise ValueError(f"a lag line of {lag_line_s!r} s")
        self.mode = mode
        self.lag_line_s = lag_line_s  # a lag past it flags the run (the module's text)
        self.max_lag_s = 0.0
        self.max_lag_t: float | None = None  # the sim time the worst lag was measured at
        self.behind_s = 0.0  # wall time spent more than LAG_BEHIND_S behind
        self.waited_s = 0.0  # wall time spent waiting: sync's sleeps and the bridge's `idle`
        self.stages: dict[str, list] = {}  # per stage: [total s, worst s, sim t of the worst]
        self.start()

    def start(self) -> None:
        """Sim time 0 is now on the wall clock: at the pacer's making, and again wherever its driver starts the world
        later (the bridge, at its client's first request)."""
        self.start_wall = time.perf_counter()
        self.due = self.start_wall  # the latest wall time paced to
        self.synced = self.start_wall  # the wall time the last sync returned at
        self._lap = (self.start_wall, self.waited_s)  # (wall, waited_s) at the last lap

    def sync(self, sim_t: float, lead_s: float = 0.0) -> None:
        """Call after advancing the simulation to sim_t; `lead_s` paces it that much later on the wall clock."""
        self.due = max(self.due, self.start_wall + sim_t + lead_s)
        now = time.perf_counter()
        ahead = self.due - now
        if self.mode == "realtime" and ahead > 0:
            # A late wake counts even on the last step, when no later sync can observe it.
            time.sleep(ahead)
            woke = time.perf_counter()
            self.waited_s += woke - now
            now = woke
        lag = now - self.due
        if lag > 0:
            if lag > self.max_lag_s:
                self.max_lag_s, self.max_lag_t = lag, sim_t
            # behind by more than LAG_BEHIND_S from then until now, since the last sync
            self.behind_s += max(0.0, now - max(self.synced, self.due + LAG_BEHIND_S))
        self.synced = now

    def idle(self, seconds: float) -> None:
        """Wall time the world spent waiting outside `sync` (the bridge, for its client's next request): no stage's."""
        self.waited_s += seconds

    def lap(self, stage: str, sim_t: float) -> None:
        """In real time, `stage` (at the tick from `sim_t`) took the wall time since the last lap, or the start, less
        the waiting in it. Nothing in fast mode."""
        if self.mode != "realtime":
            return
        now = time.perf_counter()
        cost = (now - self._lap[0]) - (self.waited_s - self._lap[1])
        entry = self.stages.setdefault(stage, [0.0, 0.0, None])
        entry[0] += cost
        if cost > entry[1]:
            entry[1], entry[2] = cost, sim_t
        self._lap = (now, self.waited_s)

    def wall_s(self) -> float:
        return time.perf_counter() - self.start_wall

    def report(self, sim_t: float) -> dict:
        # One interval for the entire world, ending at the last physics sync. Collecting a
        # device report or stopping a container must not slow down the next side's clock.
        wall = self.synced - self.start_wall
        out = {"mode": self.mode, "wall_s": round(wall, 3), "rtf": round(sim_t / wall, 2) if wall > 0 else None}
        if self.mode == "realtime":
            out["max_lag_s"] = round(self.max_lag_s, 3)
            out["lag_line_s"] = self.lag_line_s
            out["lag_flagged"] = self.max_lag_s > self.lag_line_s
            out["max_lag_t"] = None if self.max_lag_t is None else round(self.max_lag_t, 3)
            out["behind_s"] = round(self.behind_s, 3)
            out["waited_s"] = round(self.waited_s, 3)
            # what each stage of the loop cost, in the loop's order: its total, and its worst tick and when
            out["stages"] = {name: {"s": round(total, 3), "worst_ms": round(worst * 1000, 1),
                                    "worst_t": None if at is None else round(at, 3)}
                             for name, (total, worst, at) in self.stages.items()}
        return out
