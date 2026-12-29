"""How much of a task the body moved and how much it stood: the result's `motion`. No check reads it.

A task's span is from when it was given to when its success first held, or to its end. Every STEP_S in it the body moves
if, from HALF_S before to HALF_S after, it goes more than MOVE_M (in 3-D: a flyer hovering stands) or turns more than
TURN_DEG. A later task's first second reaches back into the one before. All in seconds:
- `first_move_s`: until the first move; None if it never moved. What follows counts from there on;
- `moved_s`, `stood_s`, and `stood_share`, the second over both;
- `stands`: how many times it stood for STAND_S or more; `longest_stand_s`: the longest stand of any length;
- `path_m`: how far it went in the moments it moved; `mean_speed_moving_mps`: that over `moved_s`.
"""

from __future__ import annotations

import bisect
import math

STEP_S = 0.25
HALF_S = 0.5
MOVE_M = 0.03
TURN_DEG = 3.0
STAND_S = 2.0


class Track:
    """The robot's true pose at each tick, (t, x, y, z, yaw), rounded as poses.jsonl keeps it, so that a reader of that
    file measures the same. Where the plant gives no yaw, no turn is seen."""

    def __init__(self):
        self.t: list[float] = []
        self.pose: list[tuple[float, float, float, float | None]] = []

    def add(self, t: float, pos, yaw: float | None) -> None:
        self.t.append(round(float(t), 3))
        self.pose.append((round(float(pos[0]), 3), round(float(pos[1]), 3), round(float(pos[2]), 3),
                          None if yaw is None else round(float(yaw), 3)))

    def at(self, t: float) -> tuple[float, float, float, float | None]:
        """The first pose at or after `t`, or the last."""
        return self.pose[min(len(self.pose) - 1, max(0, bisect.bisect_left(self.t, t - 1e-9)))]

    def moving(self, t: float) -> bool:
        a, b = self.at(t - HALF_S), self.at(t + HALF_S)
        if math.dist(a[:3], b[:3]) > MOVE_M:
            return True
        if a[3] is None or b[3] is None:
            return False
        return abs((b[3] - a[3] + math.pi) % (2 * math.pi) - math.pi) > math.radians(TURN_DEG)


def measure(track: Track, t0: float, t1: float) -> dict | None:
    if not track.pose:
        return None
    n = max(0, int((t1 - t0) / STEP_S + 1e-9))
    flags = [track.moving(t0 + k * STEP_S) for k in range(n)]
    block = {"span_s": round(max(0.0, t1 - t0), 3), "first_move_s": None, "moved_s": 0.0, "stood_s": 0.0,
             "stood_share": 0.0, "stands": 0, "longest_stand_s": 0.0, "path_m": 0.0, "mean_speed_moving_mps": None}
    if True not in flags:
        return block
    first = flags.index(True)
    moved = sum(flags[first:])
    stood = len(flags) - first - moved
    runs, k = [], first  # each stand, in moments
    while k < len(flags):
        j = k
        while j < len(flags) and flags[j] == flags[k]:
            j += 1
        if not flags[k]:
            runs.append(j - k)
        k = j
    path = sum(math.dist(track.at(t0 + k * STEP_S)[:3], track.at(t0 + (k + 1) * STEP_S)[:3])
               for k in range(first, len(flags)) if flags[k])
    return {**block, "first_move_s": round(first * STEP_S, 3), "moved_s": round(moved * STEP_S, 3),
            "stood_s": round(stood * STEP_S, 3), "stood_share": round(stood / (moved + stood), 4),
            "stands": sum(r * STEP_S >= STAND_S for r in runs),
            "longest_stand_s": round(max(runs, default=0) * STEP_S, 3), "path_m": round(path, 3),
            "mean_speed_moving_mps": round(path / (moved * STEP_S), 4)}
