"""Secondary controller metrics tracked alongside binary pass/fail and graded score.

Metrics are computed incrementally in O(1) memory from privileged `State` ticks and STL summaries. They never modify
binary pass/fail verdicts or primary scores; they give control engineers and VLA/RL researchers rich trajectory quality
measures (`path_length_m`, `mean_speed_mps`, `max_speed_mps`, `jerk_rms`, `min_clearance_m`, `energy_proxy`,
`time_to_first_motion_s`, `stl_min`, `stl_final`).
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from .checks.leaves import State

METRIC_NAMES: tuple[str, ...] = (
    "path_length_m",
    "mean_speed_mps",
    "max_speed_mps",
    "jerk_rms",
    "min_clearance_m",
    "energy_proxy",
    "time_to_first_motion_s",
    "stl_min",
    "stl_final",
)


def validate_metric_names(names: Sequence[str]) -> list[str]:
    """Validate a requested metric list (supporting `"all"` as shorthand for every metric)."""
    out: list[str] = []
    for n in names:
        if n == "all":
            for m in METRIC_NAMES:
                if m not in out:
                    out.append(m)
            continue
        if n not in METRIC_NAMES:
            raise ValueError(f"unknown metric {n!r}; available metrics: {', '.join(METRIC_NAMES)} (or 'all')")
        if n not in out:
            out.append(n)
    return out


class MetricsTracker:
    """O(1)-memory incremental trajectory metrics for one entity (`robot` or a match side)."""

    def __init__(self, entity: str = "robot"):
        self.entity = entity
        self._prev_pos: np.ndarray | None = None
        self._prev_vel: np.ndarray | None = None
        self._prev_acc: np.ndarray | None = None
        self._t0: float | None = None
        self._t_last: float = 0.0
        self.path_length_m: float = 0.0
        self.max_speed_mps: float = 0.0
        self.energy_proxy: float = 0.0
        self._jerk_sq_sum: float = 0.0
        self._jerk_n: int = 0
        self.min_clearance_m: float | None = None

    def update(self, s: State, dt: float) -> None:
        if self.entity not in s.pos:
            return
        p = np.asarray(s.pos[self.entity], dtype=float)
        if self._t0 is None:
            self._t0 = float(s.t)
        self._t_last = float(s.t)

        # Surface-to-surface clearance to every other tracked entity (excluding our own hand/attachments)
        r_self = float(s.radius.get(self.entity, 0.0))
        prefix = f"{self.entity}/"
        for other, op in s.pos.items():
            if other == self.entity or other == "hand" or other.startswith(prefix):
                continue
            r_other = float(s.radius.get(other, 0.0))
            gap = float(np.linalg.norm(p[:2] - np.asarray(op, dtype=float)[:2])) - r_self - r_other
            if self.min_clearance_m is None or gap < self.min_clearance_m:
                self.min_clearance_m = gap

        if self._prev_pos is not None and dt > 1e-9:
            dp = p - self._prev_pos
            step_dist = float(np.linalg.norm(dp))
            self.path_length_m += step_dist
            vel = dp / float(dt)
            speed = float(np.linalg.norm(vel))
            if speed > self.max_speed_mps:
                self.max_speed_mps = speed
            self.energy_proxy += (speed * speed) * float(dt)
            if self._prev_vel is not None:
                acc = (vel - self._prev_vel) / float(dt)
                if self._prev_acc is not None:
                    jerk = float(np.linalg.norm((acc - self._prev_acc) / float(dt)))
                    self._jerk_sq_sum += jerk * jerk
                    self._jerk_n += 1
                self._prev_acc = acc
            self._prev_vel = vel
        self._prev_pos = p.copy()

    def result(
        self,
        *,
        selected: Sequence[str] | None = None,
        first_motion_t: float | None = None,
        stl_summary: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        elapsed = max(0.0, self._t_last - (self._t0 or 0.0))
        all_metrics: dict[str, Any] = {
            "path_length_m": round(self.path_length_m, 4),
            "mean_speed_mps": round(self.path_length_m / elapsed, 4) if elapsed > 1e-9 else 0.0,
            "max_speed_mps": round(self.max_speed_mps, 4),
            "jerk_rms": round(math.sqrt(self._jerk_sq_sum / self._jerk_n), 4) if self._jerk_n else 0.0,
            "min_clearance_m": None if self.min_clearance_m is None else round(self.min_clearance_m, 4),
            "energy_proxy": round(self.energy_proxy, 4),
            "time_to_first_motion_s": first_motion_t,
            "stl_min": None if stl_summary is None else stl_summary.get("min"),
            "stl_final": None if stl_summary is None else stl_summary.get("final"),
        }
        if not selected:
            return all_metrics
        keys = validate_metric_names(selected)
        return {k: all_metrics[k] for k in keys}
