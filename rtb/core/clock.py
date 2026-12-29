"""Pacing the world: in real time when an agent drives, as fast as possible for scripted runs.

In real time the world never waits. A run is flagged when it ever falls behind the wall clock by more than its line, and
rtb/core/voids.py may void it. Lag is measured from the latest moment the world was paced to, so a lead (`lead_s`) is
not lag. The report says how late the world was at worst, for how long, and which stage of the loop took the time.
"""

from __future__ import annotations

import time
from typing import Literal

LAG_FLAG_S = 1.0  # for a robot with no line of its own (`Plant.lag_line_s`)
LAG_BEHIND_S = 0.1  # `behind_s` counts the time spent more than this behind


class Pacer:
    def __init__(self, mode: Literal["realtime", "fast"] = "fast", lag_line_s: float = LAG_FLAG_S):
        if mode not in ("realtime", "fast"):
            raise ValueError(f"clock mode {mode!r}")
        if not lag_line_s > 0:
            raise ValueError(f"a lag line of {lag_line_s!r} s")
        self.mode = mode
        self.lag_line_s = lag_line_s
        self.max_lag_s = 0.0
        self.max_lag_t: float | None = None  # simulated time
        self.behind_s = 0.0  # wall time
        self.waited_s = 0.0  # wall time in `sync`'s sleeps and in `idle`
        self.stages: dict[str, list] = {}  # per stage: [total s, worst s, simulated time of the worst]
        self.start()

    def start(self) -> None:
        """Simulated time 0 is now: called again by a driver that starts the world later."""
        self.start_wall = time.perf_counter()
        self.due = self.start_wall  # the latest wall time paced to
        self.synced = self.start_wall  # when the last sync returned
        self._lap = (self.start_wall, self.waited_s)  # wall time and `waited_s` at the last lap

    def sync(self, sim_t: float, lead_s: float = 0.0) -> None:
        """Call after stepping the simulation to `sim_t`; `lead_s` puts it that much later on the wall clock."""
        self.due = max(self.due, self.start_wall + sim_t + lead_s)
        now = time.perf_counter()
        ahead = self.due - now
        if self.mode == "realtime" and ahead > 0:
            # waking late counts even on the last step, which no later sync would see
            time.sleep(ahead)
            woke = time.perf_counter()
            self.waited_s += woke - now
            now = woke
        lag = now - self.due
        if lag > 0:
            if lag > self.max_lag_s:
                self.max_lag_s, self.max_lag_t = lag, sim_t
            self.behind_s += max(0.0, now - max(self.synced, self.due + LAG_BEHIND_S))
        self.synced = now

    def idle(self, seconds: float) -> None:
        """Count wall time that the world waited outside `sync`, as it does for a request: it is no stage's."""
        self.waited_s += seconds

    def lap(self, stage: str, sim_t: float) -> None:
        """In real time, give `stage` the wall time since the last lap, less the waiting in it."""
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
        # up to the last sync: collecting a report or stopping a container is no part of the run
        wall = self.synced - self.start_wall
        out = {"mode": self.mode, "wall_s": round(wall, 3), "rtf": round(sim_t / wall, 2) if wall > 0 else None}
        if self.mode == "realtime":
            out["max_lag_s"] = round(self.max_lag_s, 3)
            out["lag_line_s"] = self.lag_line_s
            out["lag_flagged"] = self.max_lag_s > self.lag_line_s
            out["max_lag_t"] = None if self.max_lag_t is None else round(self.max_lag_t, 3)
            out["behind_s"] = round(self.behind_s, 3)
            out["waited_s"] = round(self.waited_s, 3)
            out["stages"] = {name: {"s": round(total, 3), "worst_ms": round(worst * 1000, 1),
                                    "worst_t": None if at is None else round(at, 3)}
                             for name, (total, worst, at) in self.stages.items()}
        return out
