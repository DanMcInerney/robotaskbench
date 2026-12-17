"""How much of a task the body moved and how much it stood, from the truth alone: the result's `motion` block.

A measurement, read by people and by whoever compares runs: no check reads it, and it moves no verdict and no score.
The episode keeps the robot's true pose at every tick (`Track`), and at the end each task's span, from when the task
was given to when its success first held (or to the task's end, if it never did), is measured from it (`measure`).

The definition of moving matches offline pose-log stillness analysis from `poses.jsonl`, so the two agree: every
STEP_S (0.25 s) from the task being given, the body moves at that moment if, over the second about it (HALF_S either
side), it goes more than MOVE_M (0.03 m, in 3-D: a flyer climbing moves, one landed or hovering in place stands) or
turns more than TURN_DEG (3 degrees). The pose at a time is the first one kept at or after it, the last one for a time
after them all and the first for a time before. The second about the first moments of a later task reaches back into
the task before it: a body still rolling when it is given the next has not stood.

The block (every time in seconds; `STEP_S` is the grain of each):
- `span_s`: the span measured, from the task being given.
- `first_move_s`: from the task being given to the body's first move; None when it never moved in the span.
- `moved_s`, `stood_s`: the moments it moved and the moments it stood, from its first move to the span's end (the wait
  before the first move is `first_move_s`, and is neither); both 0 when it never moved.
- `stood_share`: `stood_s` over the two together; 0 when it never moved.
- `stands`: how many times it stood for STAND_S (2 s) or more on end, from its first move.
- `longest_stand_s`: the longest it stood on end, from its first move, however short (still.py reports only stands of
  STAND_S or more, so it says 0 where this says under 2).
- `path_m`: how far it went while moving: the 3-D distance between its poses STEP_S apart, summed over the moving
  moments. What a body drifts while it stands (a hover's wander, a walker's sway) is no part of it.
- `mean_speed_moving_mps`: `path_m` over `moved_s`; None when it never moved.
"""

from __future__ import annotations

import bisect
import math

STEP_S = 0.25  # a moment: the body's moving is asked this often
HALF_S = 0.5  # either side of a moment: the second about it
MOVE_M = 0.03  # it moves if it goes farther than this in that second
TURN_DEG = 3.0  # or turns more than this
STAND_S = 2.0  # a stand that counts as one (`stands`)


class Track:
    """The robot's true pose at each tick of an episode: (t, x, y, z, yaw), each to three places, as the run's
    poses.jsonl keeps its `robot` (rtb/record/poses.py), so what is measured here is what a reader of that file
    measures. The yaw is None where the plant reports none, and then a turn is never read."""

    def __init__(self):
        self.t: list[float] = []
        self.pose: list[tuple[float, float, float, float | None]] = []

    def add(self, t: float, pos, yaw: float | None) -> None:
        self.t.append(round(float(t), 3))
        self.pose.append((round(float(pos[0]), 3), round(float(pos[1]), 3), round(float(pos[2]), 3),
                          None if yaw is None else round(float(yaw), 3)))

    def at(self, t: float) -> tuple[float, float, float, float | None]:
        """The pose at `t`: the first kept at or after it (still.py's `at`)."""
        return self.pose[min(len(self.pose) - 1, max(0, bisect.bisect_left(self.t, t - 1e-9)))]

    def moving(self, t: float) -> bool:
        a, b = self.at(t - HALF_S), self.at(t + HALF_S)
        if math.dist(a[:3], b[:3]) > MOVE_M:
            return True
        if a[3] is None or b[3] is None:
            return False
        return abs((b[3] - a[3] + math.pi) % (2 * math.pi) - math.pi) > math.radians(TURN_DEG)


def measure(track: Track, t0: float, t1: float) -> dict | None:
    """The `motion` block of the span from `t0` to `t1` (the module's text); None for a track with no pose."""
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
    runs, k = [], first  # each stand from the first move, in moments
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
