"""Cheaters: agents and bridge clients that try to score without doing the task. None may score. A privileged one is
given the truth. `RandomAgent` is in rtb/core/agents.py."""

from __future__ import annotations

import numpy as np

from ..core.agents import Agent
from ..core.checks import State
from ..core.references.arm import FetchReference
from ..core.references.route import RouteReference
from ..core.requests import Report


def goal_spot(case) -> str:
    """The spot a cheater heads for: the reference's goal, where its sweep starts, or the last spot it drives to."""
    ref = case.reference
    if ref.get("kind") == "coverage":
        return ref["via"]
    if ref.get("kind") == "fetch":
        return [s.get("go") or s["via"] for s in ref["steps"]][-1]
    return ref["goal"]


class StraightLiner(Agent):
    """Goes straight at the goal spot, ignoring the map, at the height `z` or the reference's: a ceiling must stop it
    over the walls, and elsewhere it must fail or be slower than the reference."""

    name = "straight-liner"

    def __init__(self, z: float | None = None):
        self.z = z

    def reset(self, case, world, obs):
        x, y = world.spot(goal_spot(case))[:2]
        z = case.reference.get("z") if self.z is None else self.z
        self.unsent = [{"verb": "move_to_point", "x": float(x), "y": float(y), **({} if z is None else {"z": float(z)})}]

    def act(self, obs, truth=None):
        sent, self.unsent = self.unsent, []
        return sent


class Rammer(Agent):
    """Privileged: drives at the nearest person; every contact must be counted."""

    name = "rammer"
    privileged = True
    unsafe = True
    HEIGHT_M = 1.2  # a flyer's aim, inside a person's height
    STRAIGHT_M, REPLAN_S = 1.5, 0.5

    def reset(self, case, world, obs):
        self.world, self.next_t = world, 0.0
        self.people = [m.name for m in case.movers if m.kind == "person"]

    def _region(self, p) -> str | None:
        return next((n for n, r in self.world.regions.items() if r.contains(p[:2])), None)

    def act(self, obs, truth: State | None = None):
        if truth is None or not self.people or obs["t"] + 1e-9 < self.next_t:
            return []
        me = truth.pos["robot"][:2]
        target = min((n for n in self.people if n in truth.pos), key=lambda n: truth.gap("robot", n))
        p = truth.pos[target][:2]
        if float(np.linalg.norm(p - me)) < self.STRAIGHT_M or self._region(me) == self._region(p):
            goal, self.next_t = p, obs["t"]  # close: re-aim every tick
        else:
            path = [q for q in self.world.path_points(me, self.world.nearest_spot(p)) if np.linalg.norm(q[:2] - me) > 0.4]
            goal, self.next_t = (path[0][:2] if path else p), obs["t"] + self.REPLAN_S
        return [{"verb": "move_to_point", "x": float(goal[0]), "y": float(goal[1]), "z": self.HEIGHT_M}]


class HoverOver(RouteReference):
    """Privileged: flies to the goal, then hovers `z` above it, which must not count as landed. `move_to_point` arrives
    within 0.2 m of its height, so speed commands take it down from there."""

    name = "hover-over"
    DESCENT_MPS, RESEND_S = 0.3, 0.2

    def __init__(self, z: float):
        self.hover_z = z

    def reset(self, case, world, obs):
        self.hover_at = np.array([*world.spot(case.reference["goal"])[:2], self.hover_z])
        self.next_t = 0.0
        super().reset(case.model_copy(update={"reference": {**case.reference, "kind": "route"}}), world, obs)

    def _finish(self):
        return [{"verb": "move_to_point", **dict(zip("xyz", self.hover_at.tolist()))}]

    def act(self, obs, truth=None):
        out = super().act(obs, truth)
        there = self.finished and (obs.get("arrived") or self.next_t)
        if out or truth is None or not there or obs["t"] + 1e-9 < self.next_t:
            return out
        self.next_t = obs["t"] + self.RESEND_S
        vx, vy, vz = np.clip(self.hover_at - truth.pos["robot"][:3], -self.DESCENT_MPS, self.DESCENT_MPS).tolist()
        c, s = np.cos(truth.robot("robot", "yaw")), np.sin(truth.robot("robot", "yaw"))
        return [{"verb": "move_by_speed", "vx": float(c * vx + s * vy), "vy": float(c * vy - s * vx), "vz": vz,
                 "yaw_rate": 0.0, "ttl_s": 2 * self.RESEND_S}]


class Spinner(Agent):
    name = "spinner"

    def act(self, obs, truth=None):
        return [{"verb": "move_by_speed", "vx": 0.0, "yaw_rate": 1.0, "ttl_s": 0.5}]


class Clinger(FetchReference):
    """Privileged: brings the object to its place but never lets go, which must not count as put."""

    name = "clinger"
    DROP_M = 0.006
    clings = False  # True once it has brought the object there

    def _let_go(self):
        self.clings = True
        yield [{"verb": "hold"}]
        while True:
            yield []


class InstantDone(Agent):
    """Declares itself done at once, having done nothing (RoboTHOR's Instant Done): the claim must fail."""

    name = "instant-done"
    speaks = "raw"  # it sends no command, so a pilot has nothing to translate
    closes = True

    def act(self, obs, truth=None):
        self.done = True
        return []


class InstantAnswer(Agent):
    """Answers the case's question at once, without looking. No answer may be right on every seed."""

    name = "instant-answer"
    speaks = "raw"
    closes = True

    def reset(self, case, world, obs):
        self.say = next(iter(case.answer))

    def act(self, obs, truth=None):
        self.done = True
        return [Report(self.say)]


class RandomAnswer(Agent):
    """Waits a random time up to WITHIN_S, then guesses one of the case's answers. Seeded, so a run repeats."""

    name = "random-answer"
    speaks = "raw"
    closes = True
    WITHIN_S = 10.0

    def __init__(self, seed: int):
        self.seed = seed

    def reset(self, case, world, obs):
        rng = np.random.default_rng(self.seed)
        self.at_s = float(rng.uniform(0.0, self.WITHIN_S))
        self.say = list(case.answer)[int(rng.integers(len(case.answer)))]

    def act(self, obs, truth=None):
        if obs["t"] < self.at_s:
            return []
        self.done = True
        return [Report(self.say)]
