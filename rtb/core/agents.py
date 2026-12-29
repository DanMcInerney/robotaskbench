"""Agents that run in the world's own process. A solver drives its robot from its own box instead.

`DoNothing` must fail every case and `RandomAgent` win none by chance; `LateReference` must still pass each. The
references (rtb/core/references/) are privileged: they read the truth and the case's `reference`, which a real agent
never sees.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from .case import Case
from .categories import own_capabilities
from .checks import State, wanted
from .commands import VERBS, refuse_reason
from .recorder import Logged, read_commands
from .requests import Item
from .world import WorldMap


class Agent:
    """An in-process agent. `act` returns this tick's commands, and its answer to the case's question as a `Report`."""

    name = "agent"
    privileged = False
    speaks = "verbs"  # RTB's generic verbs, which a kit's pilot carries out; "raw": sent to the robot as it is
    pace = 1.0  # its pilot keeps to this share of the robot's speeds
    unsafe = False  # its pilot first switches the product's own safety features off (`Pilot.UNSAFE`)
    # Whether it declares itself done, as a client does: it is judged at that close, not when the check first holds.
    closes = False
    done = False
    finished = False  # a scripted one has nothing more to do

    @classmethod
    def looks_for(cls, case: Case) -> dict[str, float]:
        """What this agent needs lines of sight to, each with the farthest it looks (m), for the engine to trace."""
        return {}

    @classmethod
    def escort_for(cls, case: Case) -> str | None:
        """The mover it follows on purpose, which a kit's pilot does not step aside from."""
        return None

    def reset(self, case: Case, world: WorldMap, obs: dict) -> None:
        pass

    @classmethod
    def prepare(cls, case: Case, world: WorldMap) -> None:
        """Make ready before the first step: a later task is given on the world's thread, where a slow start is late."""

    def give(self, case: Case, world: WorldMap, obs: dict) -> None:
        """The runner calls this, never `next_task`."""
        self.done = False
        self.next_task(case, world, obs)

    def next_task(self, case: Case, world: WorldMap, obs: dict) -> None:
        """The next of several tasks: `case` is that task alone, and `reset` was given them all."""

    def act(self, obs: dict, truth: State | None = None) -> list[dict | Item]:
        return []


class Script(Agent):
    """An agent written as one generator. `play` yields each tick's commands and is given back `obs, truth`. What its
    first `yield` yields is not sent. Each task starts it afresh."""

    def play(self, case: Case, world: WorldMap, obs: dict) -> Iterator[list[dict]]:
        raise NotImplementedError

    def reset(self, case, world, obs):
        self._playing = self.play(case, world, obs)
        next(self._playing, None)

    next_task = reset

    def act(self, obs, truth=None):
        try:
            return self._playing.send((obs, truth))
        except StopIteration:
            return []


class DoNothing(Agent):
    name = "do-nothing"


class ReplayAgent(Agent):
    """Replays a lone solver's `commands.jsonl`, each entry at the tick it arrived, the refused ones too: exact only on
    the platform it ran on. With `closes`, it is judged as an agent: at `close_t`, or at the limit."""

    name = "replay"
    speaks = "raw"

    def __init__(self, path: str | Path | None = None, log: list[Logged] | None = None, control_dt: float = 0.05,
                 closes: bool = False, close_t: float | None = None):
        log = read_commands(path) if log is None else log
        self.log, self.i, self.half = sorted(log, key=lambda e: e.t), 0, control_dt / 2
        self.closes, self.close_t = closes, close_t

    def reset(self, case, world, obs):
        self.i = 0

    def act(self, obs, truth=None):
        out = []
        while self.i < len(self.log) and self.log[self.i].t < obs["t"] + self.half:
            out.append(self.log[self.i].item)
            self.i += 1
        if self.close_t is not None and obs["t"] + self.half > self.close_t:
            self.done = True
        return out


class Reference(Agent):
    """The case's scripted reference, by its `reference.kind`."""

    name = "reference"
    privileged = True

    @staticmethod
    def kind_of(case: Case) -> type[Agent]:
        from .references import kind  # they derive from Agent

        return kind(case).plays

    @classmethod
    def made_for(cls, case: Case) -> Agent:
        """The case's reference. Only some kinds can drive a side of a match (`Kind.drives_sides`)."""
        from .references import kind

        plays, entity = cls.kind_of(case), case.robot.entity
        if entity == "robot":
            return plays()
        if not kind(case).drives_sides:
            raise ValueError(f"{case.id}: a reference of kind {case.reference.get('kind')!r} drives a lone solver only, "
                             f"not side {entity}")
        return plays(entity)

    @classmethod
    def looks_for(cls, case):
        reach: dict[str, float] = {}
        for leg in case.legs():
            for entity, max_m in cls.kind_of(leg).looks_for(leg).items():
                reach[entity] = max(reach.get(entity, 0.0), max_m)
        return reach

    @classmethod
    def escort_for(cls, case):
        """The first task's, since the pilot is reset with it."""
        leg = case.legs()[0]
        return cls.kind_of(leg).escort_for(leg)

    def reset(self, case, world, obs):
        """The first task's reference starts; the later ones make ready now, before the first step."""
        first, *later = case.legs()
        for leg in later:
            self.kind_of(leg).prepare(leg, world)
        self.impl = self.made_for(first)
        self.impl.reset(first, world, obs)

    def next_task(self, case, world, obs):
        self.impl = self.made_for(case)
        self.impl.reset(case, world, obs)

    def act(self, obs, truth=None):
        return self.impl.act(obs, truth)


# How long a live agent takes to first move the robot. measured: 9 in 10 of 66 sealed episodes had moved by 47 s.
COLD_START_S = 50.0


class LateReference(Reference):
    """The reference after a live agent's cold start: it sends nothing for `start_s`, then plans from where things are.
    A case it cannot pass within its limit is only for a pilot that moves at once."""

    name = "late-reference"

    def __init__(self, start_s: float = COLD_START_S):
        self.start_s = start_s

    def reset(self, case, world, obs):
        for leg in case.legs():
            self.kind_of(leg).prepare(leg, world)
        self.waiting: tuple | None = (case, world)  # what it will start on, while it is cold

    def next_task(self, case, world, obs):
        if self.waiting is not None:
            self.waiting = (case, world)
        else:
            super().next_task(case, world, obs)

    def act(self, obs, truth=None):
        if self.waiting is not None:
            if obs["t"] < self.start_s:
                return []
            super().reset(*self.waiting, obs)
            self.waiting = None
        return super().act(obs, truth)


PACED_SHARE = 0.5  # of the reference's pace
CRUISE_M = 0.8  # how high `AutoAgent` flies


class PacedReference(Reference):
    """The case's reference at PACED_SHARE of its pace, which only a kit's pilot can keep."""

    name = "paced-reference"

    def __init__(self, pace: float = PACED_SHARE):
        self.pace = pace


class RandomAgent(Agent):
    """A body with no idea of the task: every half second to two, a random command that it accepts, seeded. With
    `closes` it is judged as a live agent that never closes."""

    name = "random"
    speaks = "raw"  # a kit's own commands, as they are
    SPEED_MPS, TURN_RPS, SPAN_M = 1.0, 1.5, 3.0  # speeds, and the range of an argument its sheet leaves open
    LOCKS = {"send_emergency_stop"}  # it locks the body for the rest of the run

    def __init__(self, plant, seed: int = 0, every_s: tuple[float, float] = (0.5, 2.0), closes: bool = False):
        self._plant = plant
        self.seed, self.every_s, self.closes = seed, every_s, closes

    def reset(self, case, world, obs):
        self.rng, self.next_t = np.random.default_rng(self.seed), 0.0
        xy = np.array([p[:2] for p in world.spots.values()])
        self.lo, self.hi = xy.min(axis=0) - 0.5, xy.max(axis=0) + 0.5
        body = self._plant.adapters.get(case.robot.entity)  # none on the fake plant
        if body is not None and body.sheet is not None:  # a kit: its own commands
            self.menu = [c for c in body.sheet.commands if c.emulated and c.level in body.levels and c.name not in self.LOCKS]
            self.make = self._sdk
        else:
            caps = self._plant.capabilities
            self.flyer = "base.flight" in caps
            self.menu = [v for v in VERBS if v != "look" and refuse_reason({"verb": v}, caps) is None]
            self.make = self._generic
        if not self.menu:
            raise ValueError(f"{case.robot.name} has no supported random actions")

    def act(self, obs, truth=None):
        if obs["t"] + 1e-9 < self.next_t:
            return []
        self.next_t = obs["t"] + self.uniform(*self.every_s)
        return [self.make(self.menu[int(self.rng.integers(len(self.menu)))], obs)]

    def uniform(self, lo: float, hi: float) -> float:
        return float(self.rng.uniform(lo, hi))

    def point(self) -> list[float]:
        return [self.uniform(self.lo[0], self.hi[0]), self.uniform(self.lo[1], self.hi[1])] + (
            [self.uniform(0.3, 2.0)] if self.flyer else [])

    def _generic(self, verb: str, obs: dict) -> dict:
        v, w = self.SPEED_MPS, self.TURN_RPS
        if verb == "move_by_speed":
            cmd = {"vx": self.uniform(-v, v), "vy": self.uniform(-v, v), "yaw_rate": self.uniform(-w, w),
                   "ttl_s": self.uniform(0.3, 2.0)}
            return {"verb": verb, **cmd, **({"vz": self.uniform(-0.5, 0.5)} if self.flyer else {})}
        if verb == "move_to_point":
            return {"verb": verb, **dict(zip("xyz", self.point()))}
        if verb == "follow_path":
            return {"verb": verb, "points": [self.point() for _ in range(int(self.rng.integers(1, 4)))]}
        if verb == "rotate":
            return {"verb": verb, "yaw": self.uniform(-math.pi, math.pi)}
        if verb == "move_hand_to":  # within an arm's reach of where it stands
            x, y, z = (float(c) for c in obs["pose"][:3])
            return {"verb": verb, "x": x + self.uniform(-0.35, 0.35), "y": y + self.uniform(-0.35, 0.35),
                    "z": z + self.uniform(0.05, 0.6)}
        if verb == "grip":
            return {"verb": verb, "close": bool(self.rng.integers(2))}
        return {"verb": verb}  # land, stop, hold

    def _sdk(self, command, obs: dict) -> dict:
        return {"verb": command.name, **{a.name: self._arg(a) for a in command.args}}

    def _arg(self, a):
        if a.choices:
            return a.choices[int(self.rng.integers(len(a.choices)))]
        if a.type == "bool":
            return bool(self.rng.integers(2))
        if a.type == "int":
            return int(self.rng.integers(-5 if a.lo is None else int(a.lo), (5 if a.hi is None else int(a.hi)) + 1))
        span = math.pi if a.unit == "rad" else self.SPAN_M
        return self.uniform(-span if a.lo is None else a.lo, span if a.hi is None else a.hi)


class AutoAgent(Script):
    """The case's reference. Where it has none, what the goal plainly asks: turn the joints it names, or go to the first
    place or thing named, and hold it if it is to be held."""

    name = "auto"
    privileged = True

    def play(self, case, world, obs):
        first = case.legs()[0]
        if all(leg.reference for leg in case.legs()):
            reference, commands = Reference(), []
            reference.reset(case, world, obs)
            while True:
                obs, truth = yield commands
                commands = reference.act(obs, truth)
        obs, truth = yield []
        me, goals = case.robot.entity, wanted(first.success)
        joints = {leaf["joint"]: leaf["target"] for op, leaf in goals if op == "joint_state" and leaf["entity"] == me and "target" in leaf}
        if joints:
            yield [{"verb": "set_joints", "joints": joints}]
            return
        places = {**{name: r.center() for name, r in world.regions.items()}, **world.spots}
        for op, leaf in goals:
            named = {"inside": "region", "near": "b", "held": "entity"}.get(op)
            at = truth.pos.get(leaf[named], places.get(leaf[named])) if named else None
            if at is None:
                continue
            goto = {"verb": "move_to_point", "x": float(at[0]), "y": float(at[1])}
            if case.robot.name != "point" and "base.flight" in own_capabilities(case.robot.name):
                x, y, z = obs["pose"][:3]  # up, and then over
                yield [{"verb": "move_to_point", "x": x, "y": y, "z": max(z, CRUISE_M)}]
                while obs["pose"][2] < CRUISE_M - 0.15:
                    obs, truth = yield []
                goto["z"] = CRUISE_M
            obs, truth = yield [goto]
            while op == "held":
                x, y, z = map(float, truth.pos[leaf[named]][:3])
                near = math.hypot(x - obs["pose"][0], y - obs["pose"][1]) <= 0.35
                obs, truth = yield [{"verb": "move_hand_to", "x": x, "y": y, "z": z + 0.05}, {"verb": "grip", "close": True}] if near else []
            return


AGENTS = {"do-nothing": DoNothing, "reference": Reference, "paced-reference": PacedReference, "auto": AutoAgent}
