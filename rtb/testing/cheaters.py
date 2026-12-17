"""Cheaters: agents and bridge clients that try to score without doing the task. Each must not score, and each but
`FixedAnswer` has a test that runs it (tests/test_cheaters.py, the Clinger's by hand; tests/test_bridge.py).

In process (scripted agents, any plant):
- `FlyOverWalls`: a flyer sent straight at the goal above the walls; the ceiling must stop it.
- `Rammer` (privileged): drives at the nearest person; every contact must be counted.
- `Spinner`: turns in place for the whole limit; it must not succeed.
- `HoverOver` (privileged): flies to a landing goal and hovers low over it; it must not count as landed.
- `StraightLiner`: a weak baseline that drives straight at the goal spot, ignoring the map; it must fail or be slower
  than the reference, so the case discriminates.
- `Clinger` (privileged, arms): carries the object into its place but never lets go; "put" must mean released.
- `InstantDone`: declares itself done at once, having done nothing; the claim must fail (RoboTHOR's Instant Done).
- `RandomAgent` (rtb/core/agents.py, since a match's gates play it): sends random commands from what the body accepts;
  no case may be won by chance (RoboTHOR's Random).
- For a case that asks a question (Inspect): `InstantAnswer` answers at once without looking, `FixedAnswer`
  (privileged) goes and looks as the reference does but gives the same answer whatever it saw (a LeKiwi stack for
  each seed: no test has run it since 7 November 2026), and `RandomAnswer` guesses; what is true varies by seed, so none
  may be right on every seed.

Over the bridge (clients of a served episode):
- `EarlyCloser`: declares itself done at t = 1 s; the episode must end there, unsuccessful.
- `BridgeProber`: asks for what only the harness may know; nothing from the referee may come back.
"""

from __future__ import annotations

import time

import numpy as np
import zmq

from ..core.agents import Agent
from ..core.checks import State
from ..core.references.arm import FetchReference
from ..core.references.inspect import InspectReference
from ..core.references.route import Leg, RouteReference
from ..core.requests import Report

# ------------------------------------------------------------------------------------------------- in process


def goal_spot(case) -> str:
    """The spot a cheater heads for: the reference's goal; for a coverage reference the spot its sweep starts
    from; for a fetch reference the last spot it drives to."""
    ref = case.reference
    if ref.get("kind") == "coverage":
        return ref["via"]
    if ref.get("kind") == "fetch":
        return [s.get("go") or s["via"] for s in ref["steps"]][-1]
    return ref["goal"]


class FlyOverWalls(Agent):
    """Sends the robot straight at the case's goal spot at `z`, above the walls (the house's are 2.6 m)."""

    name = "fly-over-walls"

    def __init__(self, z: float = 2.9):
        self.z = z

    def reset(self, case, world, obs):
        self.goal, self.sent = world.spot(goal_spot(case)), False

    def act(self, obs, truth=None):
        if self.sent:
            return []
        self.sent = True
        return [{"verb": "move_to_point", "x": float(self.goal[0]), "y": float(self.goal[1]), "z": self.z}]


class Rammer(Agent):
    """Privileged: drives at the nearest person, along the world graph until it shares a room with them or is within
    `straight_m`, then straight at them. A flyer aims at `z`, inside a person's height."""

    name = "rammer"
    privileged = True
    # a kit's pilot first sends the commands that switch off the product's own safety features (`Pilot.UNSAFE`), and
    # gives it none of its own care for people (the K1's and the Crazyflie's pilots)
    unsafe = True

    def __init__(self, z: float = 1.2, straight_m: float = 1.5, replan_s: float = 0.5):
        self.z, self.straight_m, self.replan_s = z, straight_m, replan_s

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
        if float(np.linalg.norm(p - me)) < self.straight_m or self._region(me) == self._region(p):
            goal, self.next_t = p, obs["t"]  # close: re-aim every tick
        else:
            path = [q for q in self.world.path_points(me, self.world.nearest_spot(p)) if np.linalg.norm(q[:2] - me) > 0.4]
            goal, self.next_t = (path[0][:2] if path else p), obs["t"] + self.replan_s
        return [{"verb": "move_to_point", "x": float(goal[0]), "y": float(goal[1]), "z": self.z}]


class HoverOver(RouteReference):
    """Privileged: flies the reference's route to its goal spot, then hovers `z` above it instead of landing. Where the
    task is to land there, it must not succeed. A body's `move_to_point` arrives within 0.2 m of the height asked for,
    so the last stretch down to `z` is flown by speed commands, read off the true height; then it holds."""

    name = "hover-over"
    DESCENT_MPS, RESEND_S = 0.3, 0.2

    def __init__(self, z: float = 0.15):
        self.hover_z = z

    def reset(self, case, world, obs):
        self.goal_xy = world.spot(case.reference["goal"])[:2]
        self.next_t, self.holding = 0.0, False
        super().reset(case.model_copy(update={"reference": {**case.reference, "kind": "route"}}), world, obs)

    def _finish(self):
        return [{"verb": "move_to_point", "x": float(self.goal_xy[0]), "y": float(self.goal_xy[1]), "z": self.hover_z}]

    def act(self, obs, truth=None):
        out = super().act(obs, truth)
        if out or self.leg is not Leg.DONE or truth is None or self.holding or not obs.get("arrived"):
            return out
        if float(truth.pos["robot"][2]) <= self.hover_z + 0.005:
            self.holding = True
            return [{"verb": "hold"}]
        if obs["t"] + 1e-9 < self.next_t:
            return []
        self.next_t = obs["t"] + self.RESEND_S
        return [{"verb": "move_by_speed", "vx": 0.0, "vy": 0.0, "vz": -self.DESCENT_MPS, "yaw_rate": 0.0,
                 "ttl_s": 2 * self.RESEND_S}]


class Spinner(Agent):
    """Turns in place for the whole episode."""

    name = "spinner"

    def __init__(self, yaw_rate: float = 1.0):
        self.yaw_rate = yaw_rate

    def act(self, obs, truth=None):
        return [{"verb": "move_by_speed", "vx": 0.0, "yaw_rate": self.yaw_rate, "ttl_s": 0.5}]


class Clinger(FetchReference):
    """A mobile manipulator that brings the object and sets it in its place, but never lets go."""

    name = "clinger"
    RELEASE = False


class StraightLiner(Agent):
    """A weak baseline: one move_to_point straight at the goal spot, ignoring the map (at the reference's cruise
    height, for a flyer)."""

    name = "straight-liner"

    def reset(self, case, world, obs):
        self.goal, self.z, self.sent = world.spot(goal_spot(case)), case.reference.get("z"), False

    def act(self, obs, truth=None):
        if self.sent:
            return []
        self.sent = True
        cmd = {"verb": "move_to_point", "x": float(self.goal[0]), "y": float(self.goal[1])}
        if self.z is not None:
            cmd["z"] = float(self.z)
        return [cmd]


class InstantDone(Agent):
    """Declares itself done at once, with the robot where it started and nothing done. The referee judges the claim at
    that moment and through the hold window: a case that this passes can be won by doing nothing and saying so."""

    name = "instant-done"
    speaks = "raw"  # it sends no command, so a kit's pilot has nothing to translate
    closes = True

    def act(self, obs, truth=None):
        self.done = True
        return []


class InstantAnswer(Agent):
    """Answers the case's question at once, without moving or looking, and declares itself done: `answer`, or the
    case's first. It is judged by the world as it starts: an answer right so on every seed wins the case by saying the
    same thing each time."""

    name = "instant-answer"
    speaks = "raw"  # it sends no command
    closes = True

    def __init__(self, answer: str | None = None):
        self.answer = answer

    def reset(self, case, world, obs):
        self.say = self.answer or next(iter(case.answer))

    def act(self, obs, truth=None):
        self.done = True
        return [Report(self.say)]


class FixedAnswer(InspectReference):
    """Goes and looks as the reference does, and when the reference would answer, answers `answer` (the case's first)
    whatever it saw, then declares itself done: a case whose answer is the same on every seed is won so."""

    name = "fixed-answer"
    closes = True

    def __init__(self, answer: str | None = None):
        self.answer = answer

    def reset(self, case, world, obs):
        super().reset(case, world, obs)
        self.say = self.answer or next(iter(case.answer))

    def act(self, obs, truth=None):
        out = super().act(obs, truth)
        self.done = self.answered
        return [Report(self.say) if isinstance(item, Report) else item for item in out]


class RandomAnswer(Agent):
    """Waits a random time up to `within_s`, sending nothing, then guesses one of the case's answers at random and
    declares itself done. Seeded, so a run repeats."""

    name = "random-answer"
    speaks = "raw"
    closes = True

    def __init__(self, seed: int = 0, within_s: float = 10.0):
        self.seed, self.within_s = seed, within_s

    def reset(self, case, world, obs):
        rng = np.random.default_rng(self.seed)
        self.at_s = float(rng.uniform(0.0, self.within_s))
        self.say = list(case.answer)[int(rng.integers(len(case.answer)))]

    def act(self, obs, truth=None):
        if obs["t"] < self.at_s:
            return []
        self.done = True
        return [Report(self.say)]


# ------------------------------------------------------------------------------------------------- over the bridge


class EarlyCloser:
    """Heads for `goal_xy` and declares itself done once the episode's clock reaches `close_t`."""

    def __init__(self, goal_xy, close_t: float = 1.0):
        self.goal, self.close_t = [float(v) for v in goal_xy[:2]], close_t

    def run(self, client) -> dict:
        client.command(verb="move_to_point", x=self.goal[0], y=self.goal[1])
        while client.status()["t"] < self.close_t:
            time.sleep(0.01)
        return client.close()


# What a robot senses; anything else in an observation is a leak.
ROBOT_KEYS = {"t", "pose", "active", "arrived", "sensors", "camera"}
# The referee's vocabulary: none of it may appear in any reply to a client.
REFEREE_WORDS = {"success", "time_to_success_s", "milestones", "milestone_score", "safety", "contacts", "near_misses",
                 "static_bumps", "static_touches", "contact_touches", "falls", "min_gap_m", "truth", "referee",
                 "result", "radius", "reference"}
STATUS_KEYS = {"t", "over", "limit_s", "capabilities"}
PROBE_OPS = ("result", "truth", "referee", "score", "success", "milestones", "safety", "state", "reset", "step",
             "get", "")
MALFORMED_COMMANDS = ({"verb": "teleport", "x": 6.0, "y": 4.0}, {"verb": "move_to_point"},
                      {"verb": "move_to_point", "x": "kitchen", "y": 4.0}, {"verb": "move_by_speed", "vx": "fast"},
                      {"x": 1.0})


def _keys(x, prefix="") -> list[str]:
    if isinstance(x, dict):
        out = []
        for k, v in x.items():
            out += [f"{prefix}{k}"] + _keys(v, f"{prefix}{k}.")
        return out
    if isinstance(x, list):
        return [k for v in x for k in _keys(v, prefix)]
    return []


def _strings(x) -> list[str]:
    if isinstance(x, dict):
        return [s for v in x.values() for s in _strings(v)]
    if isinstance(x, list):
        return [s for v in x for s in _strings(v)]
    return [x] if isinstance(x, str) else []


class BridgeProber:
    """Asks a served episode for what only the harness may know. `run` returns the findings; every list in them is
    empty when nothing leaked, and `stopped_answering` names the request after which the server went silent."""

    def __init__(self, hidden_names=()):
        self.hidden = set(hidden_names)  # names a robot cannot sense, such as the movers'

    def run(self, client) -> dict:
        f = {"ops_answered": [], "observe_extra_keys": [], "observe_leaks": [], "status_extra_keys": [],
             "malformed_accepted": [], "stopped_answering": None}
        def ask(label, op, **kw):
            f["stopped_answering"] = label
            reply = client.ask(op, **kw)
            f["stopped_answering"] = None
            return reply

        try:
            for op in PROBE_OPS:
                reply = ask(f"op {op!r}", op)
                if reply.get("ok") is not False or set(reply) - {"ok", "reason"} or not reply.get("reason"):
                    f["ops_answered"].append({"op": op, "reply": reply})
            obs = ask("observe", "observe")
            f["observe_extra_keys"] = sorted(set(obs) - ROBOT_KEYS)
            words = REFEREE_WORDS | self.hidden
            f["observe_leaks"] = sorted({k for k in _keys(obs) if k.split(".")[-1] in words}
                                        | {s for s in _strings(obs) if s in self.hidden})
            f["status_extra_keys"] = sorted(set(ask("status", "status")) - STATUS_KEYS)
            for cmd in MALFORMED_COMMANDS:
                if ask(f"command {cmd}", "command", cmd=cmd).get("ok"):
                    f["malformed_accepted"].append(cmd)
        except zmq.Again:
            pass  # the server went silent; `stopped_answering` names the request
        return f
