"""The hunt reference: a duel's house, which drives its robot's weapon into the other's target.

It reads the truth: where the target is (`a/balloon`, a balloon's centre), whose it is (the robot before the `/`), and
where its own weapon's point is (`b/needle`, the needle's tip). It comes at the target from behind its robot, where
nothing of that robot is in the way: along the line from the target's robot through the target, the strike line, on
which its weapon's point passes through the target's centre. Its robot's centre then runs on a line beside it, set off
by where the weapon sits on the body (the needle is off the centre line and ahead of it).

- **Stage.** Along the world graph to the spot nearest a stage point `stage_m` back from the target on the strike
  line's centre track, leaving out any spot no farther from the target's robot than the stage point is, then to the
  stage point, ending facing along the strike line.
- **Strike.** Each tick, a point on the centre track `lookahead_m` beyond the robot's own place along it, at most
  `through_m` beyond the place where the weapon's point is at the target's centre: the robot closes on the track as it
  goes, so its weapon arrives on the strike line whatever its stage left it (a walker stops 25 cm short of a point).
- **Again.** Once it is `through_m` along, or has stopped short of it, with no pop (the match ends at one), or once
  the target has moved more than
  `moved_m` or turned more than `turned` radians since the stage was planned (another robot that moves), it stages
  again.

Its `state`: `Unplanned` until its first act, then `Staging` and `Striking`, each with the target and the strike line's
heading as the stage was planned, and the strike with the point it last sent.

Case block (a match side's): reference: {kind: hunt, weapon: <its entity>, target: <the other's entity>, stage_m: 0.7,
lookahead_m: 0.4, through_m: 0.4, moved_m: 0.15, turned: 0.3}
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ...moves import no_move
from ..agents import Agent

STAGE_M, LOOKAHEAD_M, THROUGH_M, MOVED_M, TURNED = 0.7, 0.4, 0.4, 0.15, 0.3


def unknown_hunt_names(case, world) -> list[str]:
    """What a hunt block names that the case lacks: its weapon and its target, each an entity of the case."""
    known = case.entities()
    return [f"reference {key} {case.reference.get(key)}" for key in ("weapon", "target")
            if case.reference.get(key) not in known]


def _rot(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]])


@dataclass(frozen=True)
class Unplanned:
    """Before its first stage (`HuntReference`)."""


@dataclass(frozen=True, eq=False)
class Staging:
    """On its way to the stage planned when the target was at `target` and the strike line's heading was `heading`
    (`HuntReference`)."""

    target: np.ndarray
    heading: float


@dataclass(frozen=True, eq=False)
class Striking:
    """Striking from the stage planned for `target` and `heading`, the point last sent `sent` (to the cm)
    (`HuntReference`)."""

    target: np.ndarray
    heading: float
    sent: tuple[float, float]


_NEXT: dict[type, frozenset[type]] = {
    Unplanned: frozenset({Staging}),
    Staging: frozenset({Staging, Striking}),
    Striking: frozenset({Staging, Striking}),
}


class HuntReference(Agent):
    """The class's text is the module's."""

    name = "reference"
    privileged = True

    def __init__(self, entity: str = "robot"):
        self.entity = entity

    def reset(self, case, world, obs):
        ref = case.reference
        self.weapon, self.target = ref["weapon"], ref["target"]
        self.prey = self.target.split("/", 1)[0]  # the target's robot
        self.stage_m = float(ref.get("stage_m", STAGE_M))
        self.lookahead_m = float(ref.get("lookahead_m", LOOKAHEAD_M))
        self.through_m = float(ref.get("through_m", THROUGH_M))
        self.moved_m, self.turned = float(ref.get("moved_m", MOVED_M)), float(ref.get("turned", TURNED))
        self.world = world
        self.state: Unplanned | Staging | Striking = Unplanned()

    def _line(self, truth) -> tuple[np.ndarray, float, np.ndarray]:
        """The strike line now: the target's centre (x, y), the line's heading, and the centre track's point at which
        the weapon's point is at the target's centre."""
        b = np.asarray(truth.pos[self.target], float)[:2]
        away = b - np.asarray(truth.pos[self.prey], float)[:2]
        h = math.atan2(-away[1], -away[0])  # toward the target from behind it: its robot's own facing, for a balloon
        yaw = float(truth.robot(self.entity, "yaw"))
        me = np.asarray(truth.pos[self.entity], float)[:2]
        point = _rot(-yaw) @ (np.asarray(truth.pos[self.weapon], float)[:2] - me)  # the weapon's point, on the body
        return b, h, b - _rot(h) @ point

    def act(self, obs, truth=None):
        if truth is None:
            return []
        b, h, at = self._line(truth)
        me = np.asarray(truth.pos[self.entity], float)[:2]
        along = np.array([math.cos(h), math.sin(h)])
        state = self.state
        again = isinstance(state, Unplanned)
        if isinstance(state, (Staging, Striking)):
            turned = abs(math.atan2(math.sin(h - state.heading), math.cos(h - state.heading)))
            again = float(np.linalg.norm(b - state.target)) > self.moved_m or turned > self.turned
        if isinstance(state, Striking) and (float((me - at) @ along) >= self.through_m - 0.05 or obs.get("arrived")):
            again = True  # through the target's place, or stopped short of the end, and no pop: stage again
        if again:
            self._to(Staging(b, h))
            stage = at - self.stage_m * along
            prey = np.asarray(truth.pos[self.prey], float)[:2]
            keep = float(np.linalg.norm(stage - prey))
            path = [p[:2] for p in self.world.path_points(me, self.world.nearest_spot(stage))
                    if float(np.linalg.norm(p[:2] - prey)) > keep]
            points = [[float(p[0]), float(p[1])] for p in path] + [[float(stage[0]), float(stage[1])]]
            return [{"verb": "follow_path", "points": points, "yaw": h}]
        assert isinstance(state, (Staging, Striking))
        if isinstance(state, Staging) and not obs.get("arrived"):
            return []
        s = float((me - at) @ along)
        goal = at + min(s + self.lookahead_m, self.through_m) * along
        key = (round(float(goal[0]), 2), round(float(goal[1]), 2))
        if isinstance(state, Striking) and key == state.sent:
            return []
        self._to(Striking(state.target, state.heading, key))
        return [{"verb": "move_to_point", "x": float(goal[0]), "y": float(goal[1])}]

    def _to(self, state: Staging | Striking) -> None:
        if type(state) not in _NEXT[type(self.state)]:
            raise no_move(type(self).__name__, self.state, state)
        self.state = state
