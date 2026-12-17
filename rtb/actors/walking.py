"""Walking: a mover's point on the path along the world graph, its waypoints and its heading.

The walker moves at most `speed * dt` per step. Before every move it asks whether the new position is allowed (the
yielding rule), and waits where it is when it is not. Its paths use the walkways, which only movers walk.
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np

from ..core.world import WorldMap

ARRIVE_M = 0.05


class Walker:
    def __init__(self, world: WorldMap, start: str, *, road_only: bool = False):
        self.world = world
        self.road_only = bool(road_only)
        self.track = world.spot(start)  # point on the path, ignoring any sidestep
        self.yaw = 0.0
        self.path: list[np.ndarray] = []

    def head_to(self, spot: str) -> None:
        if self.road_only:
            self.path = self.world.road_path_points(self.track, spot)
        else:
            self.path = self.world.path_points(self.track, spot, walkways=True)

    def walk(self, speed: float, dt: float, allowed: Callable[[np.ndarray], bool]) -> bool:
        """Advance along the path; True when this step reached the path's end. `allowed(new_track)` vetoes a move."""
        budget = speed * dt
        while self.path and budget > 0:
            d = self.path[0][:2] - self.track[:2]
            n = float(np.linalg.norm(d))
            if n > 1e-9:
                self.yaw = math.atan2(d[1], d[0])
            arrive = n <= budget + ARRIVE_M
            nxt = self.path[0][:2].copy() if arrive else self.track[:2] + d / n * budget
            cand = self.track.copy()
            cand[:2] = nxt
            if not allowed(cand):
                return False  # blocked by the robot: wait
            self.track = cand
            if arrive:
                self.path.pop(0)
                budget -= n
                if not self.path:
                    return True
            else:
                budget = 0.0
        return False
