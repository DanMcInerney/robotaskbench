"""The route references: scripted, privileged references that drive a base along the world graph.

`RouteReference` walks the graph to `reference.goal` (a spot) with move_to_point; `DockReference` does the same to the
world's mat and then lands a flyer or holds a ground robot there. They read the case's `reference` block and the
referee's truth (where the movers are), which a real agent never sees. `TrackReference` (track.py) and
`CoverageReference` (coverage.py) build on `RouteReference`.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass

import numpy as np

from ...moves import no_move
from .. import categories
from ..agents import Agent
from ..checks import State
from ..pairs import robots_of
from ..world import enters


def unknown_names(case, world) -> list[str]:
    """What a route `reference` block names that the world or the case lacks: its goal spot, its `goal_mover` (a mover
    or a loose object of the case) and the robots of its `setup`."""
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


class Leg(enum.Enum):
    """Where a route stands with the waypoint ahead of it (`RouteReference`)."""

    UNSENT = enum.auto()
    SENT = enum.auto()
    DONE = enum.auto()


_NEXT: dict[Leg, frozenset[Leg]] = {
    Leg.UNSENT: frozenset({Leg.UNSENT, Leg.SENT, Leg.DONE}),
    Leg.SENT: frozenset({Leg.UNSENT, Leg.DONE}),
    Leg.DONE: frozenset({Leg.UNSENT}),
}


class RouteReference(Agent):
    """Walks the world graph to `reference.goal` (a spot) with move_to_point, pausing for a mover on its line ahead.

    A mover blocks when it is within `look_m` ahead and closer to the robot's line of travel than the two radii plus
    `clear_m`. Holds per waypoint are capped at `hold_max_s` in total, then the robot goes on.

    A goal that moves or is placed per seed (a ball in a room, a parcel on a doorstep) is a mover or a loose object of
    the case: with `goal_mover`, the reference reads where it is on its first step, walks the graph to the spot nearest
    it, and stops `approach_m` short of it on that last leg, at `goal_z` for a flyer. `goal` then only names a spot for
    the cheaters.

    `setup` lists, by robot, the body's own commands it sends before it sets off (a kit's pilot passes them on as they
    are): LeKiwi's wrist camera sees only the floor just ahead until its wrist is raised (send_action with the wrist's
    targets), the K1's head tilts down to look at the floor, as an agent's must be to look farther.

    A scripted robot of the case (`RobotSpec.script`) is driven by one too, with its own block in place of `reference`
    and its own `entity` in the truth; it pauses for the case's movers, and not for the other robots.

    Its `leg` says where it stands with the waypoint ahead, `path[0]`: UNSENT, the move there is still to send (at the
    start, after a hold for a mover, on reaching a waypoint, and after the replan to `goal_mover`); SENT, the move was
    sent and is under way, until the robot arrives (UNSENT, for the next waypoint) or holds for a mover (UNSENT, to send
    it again after); DONE, the path is walked and `_finish`'s commands were sent. A coverage reference sets off again
    from DONE at `via`, for its lanes (UNSENT).

    Case block: reference: {kind: route, goal: <spot>, clear_m: 0.15, look_m: 1.2, hold_max_s: 6,
                            z: <cruise height, flyers>, yaw: <heading to end at>,
                            goal_mover: <name>, approach_m: 0.7, goal_z: <height, flyers>,
                            setup: {<robot>: [<command>, ...]}}
    """

    name = "reference"
    privileged = True
    entity = "robot"  # the robot it drives, by its name in the truth; a scripted robot of the case has its own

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
        # a robot set off its spawn spot (`RobotSpec.offset`: a match's two side by side) flies the route from where the
        # spot would have it, set off by as much: each lane is the one route, moved
        off = next(r for r in case.robots if r.entity == self.entity).offset
        self.path = way_to_spot(world, obs["pose"][:2], self.goal, off)
        self.z = ref.get("z")  # cruise height for flying bodies
        self.yaw = None if ref.get("yaw") is None else float(ref["yaw"])  # the heading the last leg ends at
        self.leg = Leg.UNSENT
        self.held_s = 0.0  # time spent holding for the current waypoint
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
        """The commands of this tick, after the setup's (subclasses override this, not `act`)."""
        t = obs["t"]
        dt = 0.0 if self.last_t is None else t - self.last_t
        self.last_t = t
        if self.goal_mover is not None and truth is not None:
            self._aim_at(truth.pos[self.goal_mover][:2], truth.pos[self.entity][:2])
        if not self.path:
            return [] if self.leg is Leg.DONE else self._done()
        if self.held_s < self.hold_max_s and self._blocked(truth):
            self.held_s += dt
            self._to(Leg.UNSENT)
            return [{"verb": "hold"}]
        if obs.get("arrived") and self.leg is Leg.SENT:
            self.path.pop(0)
            self.held_s = 0.0
            if not self.path:
                return self._done()
            self._to(Leg.UNSENT)
        if self.leg is not Leg.SENT:
            self._to(Leg.SENT)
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
        """Replan to a mover: its way to it (`way_to_thing`)."""
        self.path, self.goal_mover = way_to_thing(self.world, here, target, self.approach_m), None
        self._to(Leg.UNSENT)

    def _to(self, leg: Leg) -> None:
        if leg not in _NEXT[self.leg]:
            raise no_move(f"{type(self).__name__}.leg", self.leg, leg)
        self.leg = leg

    def _done(self):
        """The end of the route, at `goal`: `_finish` decides what is sent."""
        self._to(Leg.DONE)
        return self._finish()

    def _finish(self):
        """What is sent on reaching `goal` (subclasses: land, dock, hover)."""
        return [{"verb": "hold"}]


def way_to_spot(world, here, goal: str, offset=(0.0, 0.0)) -> list[np.ndarray]:
    """A route's waypoints from `here` to the spot `goal`, along the graph. A robot set off its spawn spot by `offset`
    goes the way the spot would have it go, set off by as much. The route reference drives it (`reset`), and `go_way`
    measures a Go by it."""
    off = np.array([*offset, 0.0], dtype=float)
    return [p + off for p in world.path_points(np.asarray(here, dtype=float)[:2] - off[:2], goal)]


@dataclass(frozen=True)
class GoWay:
    """A Go's way, and where on it the Go ends: its check holds from where the way enters the goal's region, and the
    robot goes on toward the goal's spot while the check's hold runs."""

    line: list[np.ndarray]  # its corners (x, y): where the robot stands, then each waypoint it is not already on
    entered_m: float  # how far along the line it first lies in the goal's region
    legs: int  # the straight legs it has begun by then

    def end(self, on_m: float) -> np.ndarray:
        """Where the Go ends for a robot that goes `on_m` further while the hold runs: at most the line's end, the
        goal's spot, where the reference stops."""
        left = self.entered_m + on_m
        for p, q in zip(self.line, self.line[1:]):
            step = float(np.linalg.norm(q - p))
            if left < step:
                return p + left / step * (q - p)
            left -= step
        return self.line[-1]


def go_way(world, here, goal: str, region: str, offset=(0.0, 0.0)) -> GoWay | None:
    """The way of a Go from `here` to the spot `goal`, whose check is to be inside `region`; None when the way never
    enters the region. The one owner of where a Go ends: the scene rule keeps people and things off the whole line and
    starts the next task's ways from where this one may end (rtb/core/scene.py), and a limit is estimated from the
    length to the entry (rtb/core/estimate.py)."""
    here = np.asarray(here, dtype=float)[:2]
    path = way_to_spot(world, here, goal, offset)
    line = [here]
    for p in path:  # a waypoint the robot already stands on is no leg; a way of no length at all keeps its one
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
    """A route's waypoints from `here` to a thing at `target` (x, y): along the graph to the spot nearest it, the last
    leg ending `approach_m` short of it. The one owner of that way: the route reference drives it (`_aim_at`), the
    scene rule keeps people and things off it (rtb/core/scene.py) and a limit is estimated from its length
    (rtb/core/estimate.py)."""
    target = np.asarray(target, float)
    path = world.path_points(here, world.nearest_spot(target))
    prev = path[-2][:2] if len(path) > 1 else np.asarray(here, float)
    d = target - prev
    n = float(np.linalg.norm(d))
    end = target - d / n * approach_m if n > approach_m else prev
    path[-1] = np.array([*end, 0.0])
    return path


def unknown_stop_names(case, world) -> list[str]:
    """What a `stops` block names that the world or the case lacks: a route's names, and each of its `stops`."""
    return unknown_names(case, world) + [f"reference stop spot {s}" for s in case.reference.get("stops", [])
                                         if s not in world.spots]


@dataclass(frozen=True)
class Going:
    """On the route to a stop (`StopsReference`)."""


@dataclass(frozen=True)
class Standing:
    """At a stop, since `since` (`StopsReference`)."""

    since: float


class StopsReference(RouteReference):
    """Goes to each of `reference.stops` (spots) in turn along the graph, and then to `reference.goal`, as a route
    goes to its goal, standing `dwell_s` at each stop before it sets off for the next: the reference of a task in
    ordered parts (a `then` of stays, "go to the study, then the bathroom, then back to the front door"), each leg
    planned from where the robot stands when the stay before it is over. `dwell_s` is from its arrival at the stop's
    spot, so a little over the part's own hold.

    Each stop is `Going`, on the route to it, then `Standing` there from the tick it arrived, until it sets off for the
    next (`Going` again): `stop` has no mover or table, since its two moves are each made in one place (`_step`,
    `_set_off`), which a table would only restate.

    Case block: reference: {kind: stops, stops: [<spot>, ...], goal: <spot>, dwell_s: 3, and a route's own keys}
    """

    def reset(self, case, world, obs):
        self.case, self.to_come = case, [*case.reference.get("stops", []), case.reference["goal"]]
        self.dwell_s = float(case.reference.get("dwell_s", 3.0))
        self._set_off(world, obs)

    def _set_off(self, world, obs) -> None:
        """For the next place: a route to it, from where the robot stands."""
        ref = {k: v for k, v in self.case.reference.items() if k not in ("stops", "dwell_s")}
        goal, self.to_come = self.to_come[0], self.to_come[1:]
        super().reset(self.case.model_copy(update={"reference": {**ref, "kind": "route", "goal": goal}}), world, obs)
        self.stop: Going | Standing = Going()

    def _step(self, obs, truth=None):
        out = super()._step(obs, truth)
        if self.to_come and not self.path:  # at a stop: stand there, then on
            if isinstance(self.stop, Going):
                self.stop = Standing(obs["t"])
            if obs["t"] - self.stop.since >= self.dwell_s:
                self._set_off(self.world, obs)
                self.setup = []  # a body's setup is sent once, at the start
                return super()._step(obs, truth)
        return out


class DockReference(RouteReference):
    """Goes to the world's mat, `reference.goal`, along the graph, and ends there: a flyer lands on it, any other body
    holds on it. The mat is the same object in every world; the check that it is parked on it is the case's
    (`parked`, rtb/core/checks/).

    Case block: reference: {kind: dock, goal: mat, z: <cruise height, flyers>, clear_m, look_m, hold_max_s, ...}
    """

    def reset(self, case, world, obs):
        self.flies = "base.flight" in categories.declared(case.robot.name)
        super().reset(case.model_copy(update={"reference": {**case.reference, "kind": "route"}}), world, obs)

    def _finish(self):
        return [{"verb": "land" if self.flies else "hold"}]
