"""The route references: they drive a base along the world graph. They read where the movers are from the referee's
truth, which an agent never sees."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import categories
from ..agents import Agent
from ..checks import State
from ..pairs import robots_of
from ..world import enters


def unknown_names(case, world) -> list[str]:
    missing = []
    ref = case.reference
    if "goal" in ref and ref["goal"] not in world.spots:
        missing.append(f"reference goal spot {ref['goal']}")
    mover = ref.get("goal_mover")
    if mover is not None and mover not in {m.name for m in case.movers} | {o.name for o in case.objects}:
        missing.append(f"reference goal_mover {mover}")
    allowed = robots_of(case)
    missing += [f"reference setup robot {r}" for r in ref.get("setup", {}) if r not in allowed]
    return missing


class RouteReference(Agent):
    """Walks the world graph to the spot `goal`, holding for a mover within `look_m` on its line ahead, at most
    `hold_max_s` per waypoint. With `goal_mover` it goes to where that is on the first step, `approach_m` short, and
    `goal` only serves the cheaters. `setup`: the body's own commands to send first, by robot (LeKiwi's wrist camera
    sees only the floor until its wrist is raised). A scripted robot of the case does not hold for the other robots.

        reference: {kind: route, goal: <spot>, clear_m: 0.15, look_m: 1.2, hold_max_s: 6, z: <cruise height, flyers>,
        yaw: <heading to end at>, goal_mover: <name>, approach_m: 0.7, goal_z: <height, flyers>, setup: {<robot>:
        [<command>, ...]}}"""

    name = "reference"
    privileged = True
    entity = "robot"  # the robot it drives, by its name in the truth

    def __init__(self, entity: str = "robot"):
        self.entity = entity

    def reset(self, case, world, obs):
        ref = case.reference
        if ref.get("kind", "route") != "route":
            raise ValueError(f"RouteReference cannot run reference kind {ref.get('kind')!r}")
        self.goal = ref["goal"]
        self.clear_m = float(ref.get("clear_m", 0.15))
        self.look_m = float(ref.get("look_m", 1.2))
        self.hold_max_s = float(ref.get("hold_max_s", 6.0))
        self.movers = [m.name for m in case.movers]
        self.world = world
        self.goal_mover, self.approach_m = ref.get("goal_mover"), float(ref.get("approach_m", 0.7))
        self.goal_z = ref.get("goal_z")
        self.setup = [dict(c) for c in ref.get("setup", {}).get(case.robot.name, [])]
        # A robot set off its spawn spot (a match's two side by side) goes the same route, set off as much.
        off = next(r for r in case.robots if r.entity == self.entity).offset
        self.path = way_to_spot(world, obs["pose"][:2], self.goal, off)
        self.z = ref.get("z")  # flyers' cruise height
        self.yaw = None if ref.get("yaw") is None else float(ref["yaw"])  # the heading the last leg ends at
        self.sent = self.finished = False  # whether the move to `path[0]` is sent, and whether the path is walked
        self.held_s = 0.0  # for the current waypoint
        self.last_t: float | None = None

    def _blocked(self, truth: State | None) -> bool:
        if truth is None or not self.path:
            return False
        me = truth.pos[self.entity][:2]
        heading = self.path[0][:2] - me
        n = np.linalg.norm(heading)
        if n < 1e-6:
            return False
        heading /= n
        r_me = truth.radius.get(self.entity, 0.0)
        for name in self.movers:
            if name not in truth.pos:
                continue
            rel = truth.pos[name][:2] - me
            ahead = float(np.dot(rel, heading))
            lateral = abs(float(heading[0] * rel[1] - heading[1] * rel[0]))
            if 0.0 < ahead < self.look_m + r_me and lateral < r_me + truth.radius.get(name, 0.0) + self.clear_m:
                return True
        return False

    def act(self, obs, truth=None):
        out, self.setup = self.setup + self._step(obs, truth), []
        return out

    def _step(self, obs, truth=None):
        """This tick's commands, after the setup's. Subclasses override this, not `act`."""
        t = obs["t"]
        dt = 0.0 if self.last_t is None else t - self.last_t
        self.last_t = t
        if self.goal_mover is not None and truth is not None:
            self._aim_at(truth.pos[self.goal_mover][:2], truth.pos[self.entity][:2])
        if not self.path:
            return self._done()
        if self.held_s < self.hold_max_s and self._blocked(truth):
            self.held_s += dt
            self.sent = False
            return [{"verb": "hold"}]
        if obs.get("arrived") and self.sent:
            self.path.pop(0)
            self.held_s = 0.0
            if not self.path:
                return self._done()
            self.sent = False
        if not self.sent:
            self.sent = True
            p = self.path[0][:2]
            cmd = {"verb": "move_to_point", "x": float(p[0]), "y": float(p[1])}
            last = len(self.path) == 1
            if self.z is not None:
                cmd["z"] = float(self.goal_z if last and self.goal_z is not None else self.z)
            if last and self.yaw is not None:
                cmd["yaw"] = self.yaw
            return [cmd]
        return []

    def _aim_at(self, target, here) -> None:
        self.path, self.goal_mover, self.sent = way_to_thing(self.world, here, target, self.approach_m), None, False

    def _done(self):
        if self.finished:
            return []
        self.finished = True
        return self._finish()

    def _finish(self):
        """On reaching `goal`: subclasses land or dock."""
        return [{"verb": "hold"}]


def way_to_spot(world, here, goal: str, offset=(0.0, 0.0)) -> list[np.ndarray]:
    """A route's waypoints from `here` to the spot `goal`, set off by the robot's own `offset` from its spawn spot."""
    off = np.array([*offset, 0.0], dtype=float)
    return [p + off for p in world.path_points(np.asarray(here, dtype=float)[:2] - off[:2], goal)]


@dataclass(frozen=True)
class GoWay:
    """The check holds from where the way enters the goal's region, and the robot goes on while its hold runs."""

    line: list[np.ndarray]  # its corners (x, y), from where the robot stands
    entered_m: float  # how far along the line it first lies in the goal's region
    legs: int  # the straight legs begun by then

    def end(self, on_m: float) -> np.ndarray:
        """Where the Go ends for a robot that goes `on_m` further while the hold runs: at most the goal's spot."""
        left = self.entered_m + on_m
        for p, q in zip(self.line, self.line[1:]):
            step = float(np.linalg.norm(q - p))
            if left < step:
                return p + left / step * (q - p)
            left -= step
        return self.line[-1]


def go_way(world, here, goal: str, region: str, offset=(0.0, 0.0)) -> GoWay | None:
    """The way from `here` to the spot `goal`, or None when it never enters `region`. The one owner of where a Go ends,
    for the scene rule and the time limit's estimate."""
    here = np.asarray(here, dtype=float)[:2]
    path = way_to_spot(world, here, goal, offset)
    line = [here]
    for p in path:  # a waypoint the robot already stands on is no leg
        if len(path) == 1 or float(np.linalg.norm(p[:2] - line[-1])) > 1e-6:
            line.append(np.asarray(p[:2], dtype=float))
    box = world.region(region)
    lo, hi = np.array(box.min[:2], dtype=float), np.array(box.max[:2], dtype=float)
    walked = 0.0
    for n, (p, q) in enumerate(zip(line, line[1:]), 1):
        t = enters(p, q, lo, hi)
        if t is not None:
            return GoWay(line, walked + t * float(np.linalg.norm(q - p)), n)
        walked += float(np.linalg.norm(q - p))
    return None


def way_to_thing(world, here, target, approach_m: float) -> list[np.ndarray]:
    """The way to a thing at `target` (x, y), ending `approach_m` short. Its one owner: the reference drives it, and the
    scene rule keeps it free."""
    target = np.asarray(target, float)
    path = world.path_points(here, world.nearest_spot(target))
    prev = path[-2][:2] if len(path) > 1 else np.asarray(here, float)
    d = target - prev
    n = float(np.linalg.norm(d))
    end = target - d / n * approach_m if n > approach_m else prev
    path[-1] = np.array([*end, 0.0])
    return path


def unknown_stop_names(case, world) -> list[str]:
    return unknown_names(case, world) + [f"reference stop spot {s}" for s in case.reference.get("stops", [])
                                         if s not in world.spots]


class StopsReference(RouteReference):
    """Goes to each of `stops` and then to `goal`, standing `dwell_s` at each stop: give it a little more than the
    part's hold.

        reference: {kind: stops, stops: [<spot>, ...], goal: <spot>, dwell_s: 3, and a route's own keys}"""

    def reset(self, case, world, obs):
        self.case, self.to_come = case, [*case.reference.get("stops", []), case.reference["goal"]]
        self.dwell_s = float(case.reference.get("dwell_s", 3.0))
        self._set_off(world, obs)

    def _set_off(self, world, obs) -> None:
        ref = {k: v for k, v in self.case.reference.items() if k not in ("stops", "dwell_s")}
        goal, self.to_come = self.to_come[0], self.to_come[1:]
        super().reset(self.case.model_copy(update={"reference": {**ref, "kind": "route", "goal": goal}}), world, obs)
        self.stood_since = None  # when it got to the stop

    def _step(self, obs, truth=None):
        out = super()._step(obs, truth)
        if self.to_come and not self.path:  # at a stop: stand there, then on
            if self.stood_since is None:
                self.stood_since = obs["t"]
            if obs["t"] - self.stood_since >= self.dwell_s:
                self._set_off(self.world, obs)
                self.setup = []  # a body's setup is sent once, at the start
                return super()._step(obs, truth)
        return out


class DockReference(RouteReference):
    """Ends at the world's mat: a flyer lands on it, any other body holds. `{kind: dock, goal: mat, and a route's own
    keys}`"""

    def reset(self, case, world, obs):
        self.flies = "base.flight" in categories.declared(case.robot.name)
        super().reset(case.model_copy(update={"reference": {**case.reference, "kind": "route"}}), world, obs)

    def _finish(self):
        return [{"verb": "land" if self.flies else "hold"}]
