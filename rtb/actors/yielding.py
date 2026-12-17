"""Yielding: how a mover gives way to the robots.

A mover watches every robot, one `RobotTracker` each. When the nearest comes within `yield_m` (surface gap), the mover
stops and steps off that robot's line of travel, up to `aside_m`: sideways from the robot's path if the robot is
moving, straight away from it if it is not. If the robot waits, the mover walks on past it after PATIENCE_S. A mover
never moves itself closer than MIN_GAP_M to any robot, so any contact is a robot's doing. Once the robots have passed,
the mover returns to its path. Kinematic movers can step through walls while yielding.

Under physics calibrated a person has a reaction time (`REACTION_S`): it walks on as it was for that long after the robot comes
within `yield_m` (`Noticing`), and gives way only then; a robot gone back beyond `yield_m` before then is not given way
to. Under basic a mover gives way the step the robot comes within it.

Under calibrated every mover's yield is one engagement to its end, RELEASE_M beyond `yield_m`: in that last band too the mover
watches whether the robot moves, and its patience runs (`patient`). Under basic nothing is watched there and the mover
stands, its patience held, so one whose sidestep took it into the band stood still as long as the robot waited there,
however long.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ..moves import no_move

MIN_GAP_M = 0.15  # a mover never moves itself closer than this to the robot
RELEASE_M = 0.3  # a mover that gives way is on its path again once the robot is this far beyond its yield_m
PATIENCE_S = 2.0  # once the robot has waited this long, a yielding mover walks on past it
# Physics calibrated's: how long a person walks on after a robot comes within its yield distance before it gives way. RTB's:
# a choice reaction takes 0.35 to 0.5 s in the laboratory and a walker's first change of course comes about a step
# later; no source measures a person noticing a robot, so 0.5 s is assumed
REACTION_S = 0.5


class RobotTracker:
    """The robot as one mover sees it: where it was last seen, its smoothed velocity and the surface gap to it."""

    def __init__(self, radius: float):
        self.radius = radius  # the mover's own footprint radius
        self.vel = np.zeros(2)
        self._prev: np.ndarray | None = None
        self._robot: tuple[np.ndarray, float] | None = None

    def forget(self) -> None:
        """Start of a step: the robot is out of sight until `observe`."""
        self._robot = None

    def observe(self, robot_xy, robot_radius: float, dt: float) -> np.ndarray:
        xy = np.asarray(robot_xy, dtype=float)[:2]
        if self._prev is not None and dt > 0:
            v = (xy - self._prev) / dt
            self.vel = 0.8 * self.vel + 0.2 * v  # smoothed: positions arrive with noise
        self._prev = xy.copy()
        self._robot = (xy, robot_radius)
        return xy

    def gap(self, p) -> float:
        if self._robot is None:
            return math.inf
        xy, r = self._robot
        return float(np.linalg.norm(np.asarray(p)[:2] - xy)) - self.radius - r

    def allows(self, new_pos, pos) -> bool:
        """A mover never moves itself closer to the robot than MIN_GAP_M: contacts are the robot's doing."""
        g_new = self.gap(new_pos)
        return g_new >= MIN_GAP_M or g_new >= self.gap(pos)


@dataclass(frozen=True)
class Walking:
    """On the path, or stepping back to it."""


WALKING = Walking()


@dataclass(frozen=True, slots=True)
class Noticing:
    """Physics calibrated's reaction time: the robot came within `yield_m` at `since`, and the mover walks on as it was
    until its `reaction_s` has passed."""

    since: float


@dataclass(frozen=True, slots=True)
class Backing:
    """The robot has stood still since `since`, and no side is chosen: the mover backs straight off it (`away`)."""

    away: np.ndarray
    since: float


@dataclass(frozen=True, slots=True)
class Sidestepping:
    """The robot is not still: the mover steps to `side` of its line of travel (+1 its left, -1 its right), in the
    direction `away`. While the robot moves, `away` follows its heading, written into this state's own array each step;
    at a smoothed speed of exactly 0.05 m/s it is held."""

    side: float
    away: np.ndarray


@dataclass(frozen=True, slots=True)
class Waiting:
    """The robot moved, then has stood still since `since`: the mover holds its last sidestep (`side`, `away`)."""

    side: float
    away: np.ndarray
    since: float


@dataclass(frozen=True, slots=True)
class Undecided:
    """The robot's smoothed speed is exactly 0.05 m/s, neither still nor moving, before a side was chosen: the mover
    backs straight off it (`away`), and its patience does not run."""

    away: np.ndarray


YieldState = Walking | Noticing | Backing | Sidestepping | Waiting | Undecided

_NEXT: dict[type, frozenset[type]] = {
    Walking: frozenset({Noticing, Backing, Sidestepping, Undecided}),
    Noticing: frozenset({Walking, Backing, Sidestepping, Undecided}),
    Backing: frozenset({Sidestepping, Undecided, Walking}),
    Sidestepping: frozenset({Waiting, Walking}),
    Waiting: frozenset({Sidestepping, Walking}),
    Undecided: frozenset({Backing, Sidestepping, Walking}),
}


def _straight(rel: np.ndarray) -> np.ndarray:
    """Straight away from the robot, given the mover's place relative to it."""
    n = float(np.linalg.norm(rel))
    return rel / n if n > 1e-6 else np.array([1.0, 0.0])


class Yielder:
    """The sidestep a mover holds while a robot is near, kept apart from the mover's point on its path.

    Its `state`: `Walking`, or one of four yields from when the nearest robot comes within `yield_m` until it is
    RELEASE_M past that (so a robot at the edge does not toggle it), when it walks again. With a reaction time
    (`reaction_s`, physics calibrated's people), `Noticing` comes first, walking on as it was, from the robot's coming within
    `yield_m` until the reaction time has passed, or back to `Walking` if the robot goes beyond `yield_m` before then.
    Within a yield, each step reads the robot's smoothed speed: still (under 0.05 m/s), a robot never seen moving is
    backed from (`Backing`) and one that moved is waited beside on the side already chosen (`Waiting`); moving (over
    0.05 m/s), the mover sidesteps (`Sidestepping`), choosing its side when it first sees the robot move and keeping it
    until the yield ends, so it does not jiggle; at exactly 0.05 m/s it holds its direction and its patience stops
    (`Undecided` before a side is chosen, `Sidestepping` after). `_to` makes every move, against `_NEXT`. The step runs
    inside the physics loop, so a state is built only on a move. With the robot in the last RELEASE_M of a yield, a
    `patient` mover (physics calibrated's) makes these moves too, and walks on past a robot that waits there; it steps no
    further aside. Any other stands as it was until the robot is nearer or farther."""

    def __init__(self, yield_m: float, speed: float, radius: float, aside_m: float, reaction_s: float = 0.0,
                 patient: bool = False):
        self.yield_m, self.speed, self.aside_m, self.radius = yield_m, speed, aside_m, radius
        self.reaction_s, self.patient = reaction_s, patient
        self.trackers: list[RobotTracker] = []  # one per robot, in the order the robots are given
        self.offset = np.zeros(3)  # sidestep away from the path while yielding
        self.state: YieldState = WALKING

    @property
    def yielding(self) -> bool:
        return not isinstance(self.state, (Walking, Noticing))

    def _to(self, new: YieldState) -> YieldState:
        if type(new) not in _NEXT[type(self.state)]:
            raise no_move("Yielder", self.state, new)
        self.state = new
        return new

    def step(self, t: float, dt: float, track: np.ndarray, robots: Sequence[tuple[np.ndarray, float]]) -> bool:
        """Look at the robots, each given as its (xy, footprint radius), and give way to the nearest or return to the
        path. True when the mover may walk on this step."""
        while len(self.trackers) < len(robots):
            self.trackers.append(RobotTracker(self.radius))
        for tracker in self.trackers:
            tracker.forget()
        if robots and self.yield_m > 0:
            xys = [tracker.observe(*robot, dt) for tracker, robot in zip(self.trackers, robots)]
            pos = track + self.offset
            # the nearest, and of two as near the first: the solver
            nearest = min(range(len(robots)), key=lambda i: self.trackers[i].gap(pos))
            robot, xy = self.trackers[nearest], xys[nearest]  # the sidestep is from it while it is within yield_m
            gap = robot.gap(pos)
            if gap < self.yield_m:
                if self._noticing(t):  # physics calibrated's reaction time: on as it was
                    self._return_to_path(track, dt)
                    return True
                state = self._see(t, pos[:2] - xy, robot.vel)
                self._step_aside(state, track, dt)
                return self._waited_out(t)
            if isinstance(self.state, Noticing) or (self.state is not WALKING and gap > self.yield_m + RELEASE_M):
                self._to(WALKING)
            elif self.patient and self.state is not WALKING:
                self._see(t, pos[:2] - xy, robot.vel)
                return self._waited_out(t)
        if self.state is not WALKING:
            return False
        self._return_to_path(track, dt)
        return True

    def _noticing(self, t: float) -> bool:
        """With the robot within `yield_m`: whether the mover is still to react to it, `Noticing` from the first such
        step until its `reaction_s` has passed (never, with none)."""
        if self.reaction_s <= 0.0:
            return False
        match self.state:
            case Walking():
                self._to(Noticing(t))
                return True
            case Noticing(since):
                return t - since < self.reaction_s
        return False

    def _waited_out(self, t: float) -> bool:
        """The robot has stood still through the mover's patience: it walks on past it."""
        return isinstance(self.state, (Backing, Waiting)) and t - self.state.since >= PATIENCE_S

    def allows_move(self, track: np.ndarray, new_track: np.ndarray) -> bool:
        """Walking asks this before every move: the sidestep goes with the mover."""
        return self._allows(new_track + self.offset, track + self.offset)

    def _allows(self, new_pos, pos) -> bool:
        return all(tracker.allows(new_pos, pos) for tracker in self.trackers)

    def _set_offset(self, track: np.ndarray, new_xy) -> None:
        cand = self.offset.copy()
        cand[:2] = new_xy
        if self._allows(track + cand, track + self.offset):
            self.offset = cand

    def _see(self, t: float, rel: np.ndarray, vel: np.ndarray) -> YieldState:
        """Make this step's move of the yield by the nearest robot's smoothed velocity `vel`; `rel` is the mover's place
        relative to the robot."""
        speed = float(np.linalg.norm(vel))
        state = self.state
        if speed < 0.05:
            match state:
                case Walking() | Noticing():
                    state = self._to(Backing(_straight(rel), t))
                case Sidestepping(side, away):
                    state = self._to(Waiting(side, away, t))
                case Undecided(away):
                    state = self._to(Backing(away, t))
        elif speed > 0.05:
            d = vel / speed
            perp = np.array([-d[1], d[0]])
            match state:
                case Sidestepping(side, away):
                    np.multiply(perp, side, out=away)
                case Waiting(side=side):
                    state = self._to(Sidestepping(side, perp * side))
                case _:
                    side = 1.0 if float(np.dot(perp, rel)) >= 0 else -1.0
                    state = self._to(Sidestepping(side, perp * side))
        else:
            match state:
                case Walking() | Noticing():
                    state = self._to(Undecided(_straight(rel)))
                case Backing(away):
                    state = self._to(Undecided(away))
                case Waiting(side, away):
                    state = self._to(Sidestepping(side, away))
        return state

    def _step_aside(self, state: YieldState, track: np.ndarray, dt: float) -> None:
        """Move the sidestep offset towards the yield's `away`."""
        target = state.away * self.aside_m
        cur = self.offset[:2]
        delta = target - cur
        n = np.linalg.norm(delta)
        if n > 1e-6:
            self._set_offset(track, cur + delta / n * min(n, self.speed * 0.6 * dt))

    def _return_to_path(self, track: np.ndarray, dt: float) -> None:
        n = np.linalg.norm(self.offset[:2])
        if n > 1e-6:
            self._set_offset(track, self.offset[:2] * max(0.0, n - self.speed * 0.6 * dt) / n)
