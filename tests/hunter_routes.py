"""Routes through the Hunter SE's missions, driven on the truth by its kit's own pilot. They show that a car with its
turning circle can do each mission, not how a solver would. Not a test file: test_hunter_se_stack.py drives them on
AgileX's driver."""

from __future__ import annotations

import copy
import math

import numpy as np

from rtb.core.agents import Agent
from rtb.core.angles import wrap

NORTH, WEST = math.pi / 2, math.pi


def through(*points, yaw=None):
    """Drive through these points, and reach the last at `yaw`, if given."""
    return {"verb": "follow_path", "points": [list(p) for p in points], **({"yaw": yaw} if yaw is not None else {})}


def arc(speed, yaw_rate, until):
    """Drive on one arc until the heading is `until`."""
    return {"verb": "move_by_speed", "vx": speed, "yaw_rate": yaw_rate, "until": until}


SLALOM = (8, 12.3), (10.5, 14.8), (13.0, 14.7), (15.5, 13.5), (18, 13.7), (20.5, 14.9)
# by mission, what each of its tasks drives in turn
ROUTES = {
    # east through the cones, back along the island, and into the stall from the aisle
    14: [[through(*SLALOM, (22.4, 14.9), (24, 13.4), (22.2, 11.9), (19, 12.1), (15.2, 12.1), (13.2, 13.8), (13.1, 20), yaw=NORTH)]],
    # between the cafe's tables and the bollards, narrower than its turning circle: forward to face the road, then back
    15: [[arc(0.8, 0.5, NORTH), arc(-0.6, 0.37, 2.6), through((27.6, 2.5), (24, 2.3), (22.5, 1.75), (21, 1.4), (19.5, 1.25), (18, 1.2), (15.8, 1.2))]],
    # by the zebra crossings: over Vine Street, over East Fifth, and back over Vine
    18: [[through((32, 19.4), (34, 18.6), (47, 18))], [through((48.4, 20), (47.4, 24), (46.5, 28), (46.5, 41))],
         [through((46.5, 50), (44.5, 54), (31, 54.8), (24, 53.5))]],
    # by the south lane; the parallel stall from the east; and out of it, across the aisle, straight into the stall
    32: [[through((5.6, 9.5), (8, 6.4), (15, 6.2), (22, 6.4), (25.6, 8.6), (26.4, 12))],
         [through((27.6, 14), (26.8, 15.8), (25, 15), (24.4, 12), (24, 8), (22, 5.4), (19.2, 4.2), (17, 2.7), (15, 2.2), yaw=WEST)],
         [through((13.3, 3.4), (14.0, 5.4), (17, 6.3), (20, 7.2), (21.7, 9.5), (21.7, 14), (21.7, 20), yaw=NORTH)]],
}


class Route(Agent):
    """Drives `ROUTES[mission]`. It waits where going on would take it closer than `CLEAR_M` to somebody, as they are
    moving now, and waiting would not, for `PATIENCE_S` at most: they stop for a robot too."""

    name, privileged = "route", True
    CLEAR_M, AHEAD_S, SPEED = {"person": 1.0, "car": 3.0}, 9.0, 1.0
    PATIENCE_S = 6.0

    def __init__(self, mission: int):
        self.tasks = copy.deepcopy(ROUTES[mission])

    def reset(self, case, world, obs):
        self.others = {m.name: m.kind for m in case.movers}
        self.were: dict = {}
        self.since = None
        self.next_task(case, world, obs)

    def next_task(self, case, world, obs):
        self.steps, self.step, self.waited = self.tasks.pop(0), None, False

    def _give_way(self, t, pose, truth) -> bool:
        times = np.arange(0, self.AHEAD_S, 0.25)[:, None]
        mine = self.SPEED * np.array([math.cos(pose[3]), math.sin(pose[3])])
        wait = False
        for name, kind in self.others.items():
            at, (was, then) = np.array(truth.pos[name][:2]), self.were.get(name, (np.array(truth.pos[name][:2]), t - 1))
            if t - then >= 0.2:
                self.were[name] = at, t
            theirs = (at - was) / max(t - then, 0.05)
            going, waiting = (float(np.min(np.hypot(*(at - pose[:2] + times * (theirs - v)).T))) for v in (mine, 0 * mine))
            wait |= going < self.CLEAR_M[kind] and waiting > going + 0.2
        return wait

    def act(self, obs, truth=None):
        pose, step = obs["pose"], self.step
        if step is None or (abs(wrap(step["until"] - pose[3])) < 0.1 if "until" in step else obs["arrived"]):
            if not self.steps:
                return [{"verb": "hold"}]
            step = self.step = self.steps.pop(0)
            self.waited = True  # to send it
        if self._give_way(obs["t"], pose, truth):
            self.since = obs["t"] if self.since is None else self.since
            if obs["t"] - self.since < self.PATIENCE_S:
                self.waited = True
                return [{"verb": "hold"}]
        else:
            self.since = None
        if "until" in step:
            return [{k: v for k, v in step.items() if k != "until"}]
        while len(step["points"]) > 1 and math.dist(step["points"][0], pose[:2]) < 0.7:
            step["points"].pop(0)
        sent, self.waited = self.waited, False
        return [step] if sent else []
