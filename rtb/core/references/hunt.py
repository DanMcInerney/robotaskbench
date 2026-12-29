"""The hunt reference: a side of a duel that drives its weapon into the other's target. It reads both from the referee's
truth.

It stages along the graph to `stage_m` behind the target, facing along the line from the target's robot through it. It
strikes to a point `lookahead_m` further along that line each tick, up to `through_m` past. It stages again when it is
past or stopped with no pop, or the target moved `moved_m` or turned `turned` radians.

    reference: {kind: hunt, weapon: <its entity>, target: <the other's entity>, stage_m: 0.7, lookahead_m: 0.4,
    through_m: 0.4, moved_m: 0.15, turned: 0.3}"""

from __future__ import annotations

import math

import numpy as np

from ..agents import Agent

STAGE_M, LOOKAHEAD_M, THROUGH_M, MOVED_M, TURNED = 0.7, 0.4, 0.4, 0.15, 0.3


def unknown_hunt_names(case, world) -> list[str]:
    known = case.entities()
    return [f"reference {key} {case.reference.get(key)}" for key in ("weapon", "target")
            if case.reference.get(key) not in known]


def _rot(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]])


class HuntReference(Agent):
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
        self.staged = None  # the target's place and the strike line's heading that it staged for
        self.sent = None  # striking: the point last sent (to the cm)

    def _line(self, truth) -> tuple[np.ndarray, float, np.ndarray]:
        """The target's centre (x, y), the line's heading, and the robot's centre when its weapon is at the target's."""
        b = np.asarray(truth.pos[self.target], float)[:2]
        away = b - np.asarray(truth.pos[self.prey], float)[:2]
        h = math.atan2(-away[1], -away[0])  # from behind it: its robot's own facing, for a balloon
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
        if not self._holds(b, h) or (self.sent and (
                float((me - at) @ along) >= self.through_m - 0.05 or obs.get("arrived"))):  # past it, or stopped short
            self.staged, self.sent = (b, h), None
            stage = at - self.stage_m * along
            prey = np.asarray(truth.pos[self.prey], float)[:2]
            keep = float(np.linalg.norm(stage - prey))
            path = [p[:2] for p in self.world.path_points(me, self.world.nearest_spot(stage))
                    if float(np.linalg.norm(p[:2] - prey)) > keep]
            points = [[float(p[0]), float(p[1])] for p in path] + [[float(stage[0]), float(stage[1])]]
            return [{"verb": "follow_path", "points": points, "yaw": h}]
        if self.sent is None and not obs.get("arrived"):
            return []
        s = float((me - at) @ along)
        goal = at + min(s + self.lookahead_m, self.through_m) * along
        point = (round(float(goal[0]), 2), round(float(goal[1]), 2))
        if point == self.sent:
            return []
        self.sent = point
        return [{"verb": "move_to_point", "x": float(goal[0]), "y": float(goal[1])}]

    def _holds(self, b, h: float) -> bool:
        """Whether the target is still where it was, and turned as it was, when the robot staged for it."""
        if self.staged is None:
            return False
        at, heading = self.staged
        turned = abs(math.atan2(math.sin(h - heading), math.cos(h - heading)))
        return float(np.linalg.norm(b - at)) <= self.moved_m and turned <= self.turned
