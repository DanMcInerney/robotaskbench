"""Movers: people, pets, cars and objects that move along the world graph, the same for every engine."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from ..core.case import MoverSpec
from ..core.rng import mover_rng
from ..core.world import WorldMap
from .goals import GoalPolicy
from .kinds import footprint
from .walking import Car, Walker
from .yielding import REACTION_S, Yielder

# A mover that gets no further than this in that long goes somewhere else: half a metre, or a third of what it walks in
# that time where that is less, as for a slow walker rounding a corner.
STUCK_S, FURTHER_M, FURTHER_SHARE = 4.0, 0.5, 1 / 3


def sets_off(apart_m: float, robot_radius: float, radius: float, waits_for_robot_m: float) -> bool:
    """For a robot whose middle is `apart_m` from the mover's: `waits_for_robot_m` is from surface to surface. The one
    owner of that, for the mover's clock and the scene rule."""
    return apart_m - robot_radius - radius <= waits_for_robot_m


class Mover:
    def __init__(self, spec: MoverSpec, world: WorldMap, rng: np.random.Generator):
        self.spec = spec.picked(rng)  # the seed's choices among listed spots, from this mover's own generator
        self.name, self.kind = spec.name, spec.kind
        self.radius = footprint(spec.kind, spec.radius)
        self._world = world
        first = self.spec.spots()[0]
        self.walker = (Car if spec.kind == "car" else Walker)(world, first)
        self.goals = GoalPolicy(self.spec, rng, first)  # draws the first dwell after those choices
        self.yielder = Yielder(0.0 if spec.kind == "car" else spec.yield_m, self.radius,
                               REACTION_S if spec.kind == "person" else 0.0)
        # When it set off, from which its schedule's times and its dwells count. None: it waits for the robot.
        self.set_off: float | None = None if spec.waits_for_robot_m > 0 else 0.0
        self._got = (0.0, self.walker.pos)  # when it last got further, or dwelled, and where to

    @property
    def pos(self) -> np.ndarray:
        return self.walker.pos + self.yielder.offset

    @property
    def yaw(self) -> float:
        return self.walker.yaw

    @property
    def yielding(self) -> bool:
        return self.yielder.yielding

    @property
    def goal(self) -> str | None:
        return self.goals.goal

    @property
    def waiting(self) -> bool:
        return self.set_off is None

    def step(self, t: float, dt: float, robots: Sequence[tuple[np.ndarray, float]] = (),
             cars: Sequence[Car] = (), walkers: Sequence[tuple[np.ndarray, float]] = ()) -> None:
        """`robots`: each one's (middle, footprint radius), the solver's first, which a mover waits for; it flees the
        closest and gives way to them all. `walkers`: the other people and pets, whom it never walks into."""
        robot = robots[0] if robots else None
        if self.set_off is None:
            if robot is None or not self._robot_is_up(*robot):
                return
            self.set_off, self._got = t, (t, self.walker.pos)
        own = t - self.set_off
        speed = float(self.spec.speed)
        chaser = min((r[0] for r in robots), key=lambda at: math.dist(at[:2], self.pos[:2]), default=None)
        if chaser is not None and math.dist(chaser[:2], self.pos[:2]) <= self.spec.evade_m:
            speed = float(self.spec.evade_speed if self.spec.evade_speed is not None else speed * 1.6)
            if not self.walker.path and self.spec.wander:
                self.goals.goal = self._away_from(chaser)
                self.walker.head_to(self.goals.goal)
        for spot in self.goals.scheduled(own):
            self.walker.head_to(spot)
        if not self.walker.path and (spot := self.goals.wander(own)) is not None:
            self.walker.head_to(spot)
        self.yielder.look(t, self.walker.pos, robots, 0.6 * speed * dt, walkers)
        if self.walker.walk(speed, dt, self.yielder.allows, robots if self.spec.yield_m > 0 else (), cars):
            self.goals.finished_path(own)
        at = self.walker.pos
        if not self.walker.path or math.dist(at, self._got[1]) > min(FURTHER_M, FURTHER_SHARE * speed * STUCK_S):
            self._got = (t, at)
        elif t - self._got[0] >= STUCK_S:
            self._got = (t, at)
            self.walker.head_to(self.goals.elsewhere(), back=True)

    def _away_from(self, robot_xy) -> str:
        """The spot furthest from the robot, and from here, with a little seeded noise."""
        spots = {s: self._world.spots[s][:2] for s in self.spec.wander if s != self.goals.goal}
        return max(spots or self.spec.wander, key=lambda s: float(
            np.linalg.norm(spots[s] - robot_xy[:2]) + 0.15 * np.linalg.norm(spots[s] - self.pos[:2])
            + self.goals.rng.uniform(0.0, 2.5)) if s in spots else 0.0)

    def _robot_is_up(self, robot_xy, robot_radius: float) -> bool:
        apart = float(np.linalg.norm(np.asarray(robot_xy, dtype=float)[:2] - self.pos[:2]))
        return sets_off(apart, robot_radius, self.radius, self.spec.waits_for_robot_m)


class MoverSet:
    """The case's movers, each on a generator of its own keyed by its place in the case."""

    def __init__(self, specs: list[MoverSpec], world: WorldMap, seed: int):
        self.movers = [Mover(s, world, mover_rng(seed, i))
                       for i, s in enumerate(specs)]

    def __iter__(self):
        return iter(self.movers)

    def step(self, t: float, dt: float, robots: Sequence[tuple[np.ndarray, float]] = ()) -> None:
        for m in self.movers:
            others = [o for o in self.movers if o is not m]
            m.step(t, dt, robots, [o.walker for o in others if o.kind == "car"],
                   [(o.pos, o.radius) for o in others if o.kind != "car"])

    def positions(self) -> dict[str, np.ndarray]:
        return {m.name: m.pos for m in self.movers}

    def radii(self) -> dict[str, float]:
        return {m.name: m.radius for m in self.movers}
