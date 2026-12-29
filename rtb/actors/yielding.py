"""How a mover gives way to the robots.

When a robot comes within its `yield_m` (surface gap), a mover comes no nearer until the robot has stayed for
PATIENCE_S. Then it goes on past, never nearer than MIN_GAP_M, so that any contact is a robot's doing. It also steps off
a moving robot's line of travel; walls don't stop it. It comes no nearer than MIN_GAP_M to another person or a pet
either."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

MIN_GAP_M = 0.15
RELEASE_M = 0.3  # beyond its yield_m before a mover stops giving way, so that a robot at the edge does not toggle it
PATIENCE_S = 2.0
STAYS_M = 0.25  # a robot stays while it is within this of where it was: small drones hover to 0.2 m in PATIENCE_S
ASIDE_M = 0.6
TAIL_M = 0.05  # a robot's line of travel is read over its last this many metres
# Assumed. A choice reaction takes 0.35 to 0.5 s in the laboratory, and a walker's change of course about a step more;
# no source measures a person noticing a robot.
REACTION_S = 0.5


@dataclass
class Near:
    """A robot near: it has stayed by `at` since `since`; `tail` is a point it drags TAIL_M behind it."""

    since: float
    at: np.ndarray
    tail: np.ndarray
    side: float = 0.0  # of its line of travel that the mover steps to: 1 its left, -1 its right
    aside: np.ndarray = field(default_factory=lambda: np.zeros(3))


class Yielder:
    def __init__(self, yield_m: float, radius: float, reaction_s: float = 0.0):
        self.yield_m, self.radius, self.reaction_s = yield_m, radius, reaction_s
        self.t = 0.0
        self.robots: Sequence[tuple[np.ndarray, float]] = ()
        self.walkers: Sequence[tuple[np.ndarray, float]] = ()
        self.near: dict[int, Near] = {}
        self.offset = np.zeros(3)  # the sidestep, off the mover's place on its path

    @property
    def yielding(self) -> bool:
        return any(n.since <= self.t for n in self.near.values())

    def _gap(self, p, robot: tuple[np.ndarray, float]) -> float:
        (x, y), r = robot[0][:2], robot[1]
        return math.hypot(p[0] - x, p[1] - y) - self.radius - r

    def look(self, t: float, place: np.ndarray, robots: Sequence[tuple[np.ndarray, float]], step_m: float,
             walkers: Sequence[tuple[np.ndarray, float]] = ()) -> None:
        """Looks at the robots, each its (xy, footprint radius), and moves the sidestep on by `step_m`: off the line of
        the first it gives way to, or back."""
        self.t, self.robots, self.walkers = t, robots if self.yield_m > 0 else (), walkers
        pos = place + self.offset
        for i, robot in enumerate(self.robots):
            n = self.near.get(i)
            if self._gap(pos, robot) >= self.yield_m + (RELEASE_M if n and n.since <= t else 0.0):
                self.near.pop(i, None)
                continue
            xy = np.array(robot[0][:2])
            if n is None:
                n = self.near[i] = Near(t + self.reaction_s, xy, xy)
            if math.dist(xy, n.at) > STAYS_M:
                n.since, n.at = max(t, n.since), xy
            if (moved := math.dist(xy, n.tail)) > TAIL_M:
                x, y = (xy - n.tail) / moved
                n.side = n.side or (1.0 if x * (pos[1] - xy[1]) - y * (pos[0] - xy[0]) >= 0 else -1.0)
                n.tail, n.aside = xy - TAIL_M * np.array([x, y]), ASIDE_M * n.side * np.array([-y, x, 0.0])
        d = next((n.aside for n in self.near.values() if n.since <= t), np.zeros(3)) - self.offset
        if (far := math.hypot(*d)) > 1e-9:
            step = d * min(1.0, step_m / far)
            if self.allows(place + step, place):
                self.offset = self.offset + step

    def allows(self, new, old) -> bool:
        """Asked before every move of the mover's own along its path."""
        new, old = new + self.offset, old + self.offset
        for i, robot in enumerate(self.robots):
            gap, n = self._gap(new, robot), self.near.get(i)
            if gap < self._gap(old, robot) and (gap < MIN_GAP_M or n and n.since <= self.t < n.since + PATIENCE_S):
                return False
        return not any(self._gap(new, w) < min(MIN_GAP_M, self._gap(old, w)) for w in self.walkers)
