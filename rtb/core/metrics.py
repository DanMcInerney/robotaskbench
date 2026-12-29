"""How a trial's robot moved, beside its verdict and never part of it."""

from __future__ import annotations

from typing import Any

import numpy as np

from .checks.state import State


class MetricsTracker:
    """One entity's: `robot`, or a match's side."""

    def __init__(self, entity: str = "robot"):
        self.entity = entity
        self.last: np.ndarray | None = None
        self.path_m = self.moved_s = self.top_mps = 0.0
        self.clearance_m: float | None = None

    def update(self, s: State, dt: float) -> None:
        if self.entity not in s.pos:
            return
        own = f"{self.entity}/"
        gaps = [s.gap(self.entity, x) for x in s.pos if x not in (self.entity, "hand") and not x.startswith(own)]
        if self.clearance_m is not None:
            gaps.append(self.clearance_m)
        self.clearance_m = min(gaps, default=None)
        p = np.array(s.pos[self.entity], dtype=float)
        if self.last is not None and dt > 1e-9:
            step = float(np.linalg.norm(p - self.last))
            self.path_m, self.moved_s, self.top_mps = self.path_m + step, self.moved_s + dt, max(self.top_mps, step / dt)
        self.last = p

    def result(self, first_motion_t: float | None) -> dict[str, Any]:
        return {"path_length_m": round(self.path_m, 4),
                "mean_speed_mps": round(self.path_m / self.moved_s, 4) if self.moved_s else 0.0,
                "max_speed_mps": round(self.top_mps, 4),
                "min_clearance_m": None if self.clearance_m is None else round(self.clearance_m, 4),
                "time_to_first_motion_s": first_motion_t}
