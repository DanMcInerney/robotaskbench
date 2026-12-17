"""The push reference: scripted and privileged, a base pushes a box along the floor to a spot (the K1, which has no arms
to carry one; LeKiwi pushes it too, as the case asks).

It reads the box's place and turn from the referee's truth every tick, which a real agent never sees: it shows the
case can be done through the body's commands, not that an agent would see where the box is.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ...moves import no_move
from ..angles import wrap
from .. import categories
from ..agents import Agent
from . import pushway
from .route import unknown_names


def unknown_push_names(case, world) -> list[str]:
    """What a push `reference` block names that the case or the world lacks: its goal spot and its box."""
    missing = unknown_names(case, world)
    box = case.reference.get("object")
    if box not in {o.name for o in case.objects}:
        missing.append(f"reference object {box}")
    return missing


@dataclass(frozen=True)
class Start:
    """Before its first look at the box (`PushReference`)."""


@dataclass(frozen=True, eq=False)
class Behind:
    """Going behind the box, for a push the way `u` to `to` (the end of a leg of the box's way: the goal's, or a
    corner of it), giving up at `until` (`PushReference`)."""

    u: np.ndarray
    to: np.ndarray
    until: float


@dataclass(frozen=True, eq=False)
class Pushing:
    """Pushing the way `u` to `to`, the box turned `yaw0` as this push began; `left`, the least the box has had left to
    go along `u` (in steps of STALL_M), since `since`; `clear`, whether the line the way `u` from where the box lay as
    this push began, as far as level with `to`, kept the way's clearance (`PushReference`)."""

    u: np.ndarray
    to: np.ndarray
    yaw0: float
    left: float
    since: float
    clear: bool


@dataclass(frozen=True)
class Retreating:
    """Backing off the box until `until`, to go behind it again: after a push that `failed` (going behind again spends
    one of the tries), or for a push along the box's way from where it lies (at a corner of it, or with the box gone
    aside) that turns more than KEEP_TURN from this one (`PushReference`)."""

    until: float
    failed: bool


@dataclass(frozen=True)
class Finishing:
    """Backing off the box at the goal until `until` (`PushReference`)."""

    until: float


@dataclass(frozen=True)
class Done:
    """Holding: the box is at the goal, or the tries are spent (`PushReference`)."""


DONE = Done()
_NEXT: dict[type, frozenset[type]] = {
    Start: frozenset({Behind, Finishing, Done}),
    Behind: frozenset({Pushing, Finishing}),
    Pushing: frozenset({Pushing, Retreating, Finishing}),
    Retreating: frozenset({Behind, Done}),
    Finishing: frozenset({Done}),
    Done: frozenset(),
}


class PushReference(Agent):
    """Pushes `reference.object` (a box on the floor) until its centre is level with the spot `goal`, or within
    `arrive_m` short of it, along a way that keeps it off walls and furniture.

    0. **Its way:** worked out on the floor (rtb/core/references/pushway.py), each time it sets out, from where the box
       lies: legs that keep the box's centre its half diagonal and BOX_CLEAR_M from every footprint, each from a
       standing point behind the box that keeps the robot's STAND_CLEAR_M beyond its radius; or the goal alone, where
       the straight line does (every tier-1 case's). A box that lies where the robot cannot stand behind it for its way
       is first pushed a short way from a side the robot fits at. Each push below is of the way's first leg, to its end
       (`to`): the goal, or a corner.
    1. **Behind it:** along the graph toward the standing point, `behind_m` behind the box's centre on the line from
       the leg's end through the box, the route cut short where it first comes within reach of the box (the box's half
       diagonal, the robot's radius and `clear_m`); from there round the box on the side the robot is on (the other,
       where the robot does not fit on that one), by its corner, to the standing point, ending turned to face along the
       line (follow_path). From within NEAR_M of the standing point, with a clear line to it out of the box's reach, it
       goes straight there: backed off the box to push again, the graph's spot nearest it can lie metres behind. It
       gives up going after DRIVE_S, or DRIVE_S_PER_M a metre of that way where longer, and pushes from where it is.
    2. **Push:** move_by_speed every tick: forward at `speed` (at a crawl a K1 stalls against a box on a floor of
       the engine's default friction), turning toward the line from the box to a point AIM_PAST_M beyond the leg's
       end, and stepping sideways (vy) to keep the box's centre straight ahead, so robot, box and the leg's end stay in
       a line. A K1 walking into the box steered like this turned it at most 12 degrees in a spike; left to itself, 40.
    3. **A corner:** with the box level with a corner of its way, it works the way out again from there and pushes on
       along the next leg where that turns KEEP_TURN or less; else it backs off and goes behind the box for it, which
       spends no try. It backs off RETREAT_M straight back, or only as far as it keeps its radius and BACK_CLEAR_M from
       every footprint (coming no nearer to one it is nearer already). Pushed on round turns of 13 to 19 degrees on
       a DGX Spark, a carton took 10 to 40 s to come round (in chain 09 it first went the wrong way) and ended 0.2 to 1.7 m
       off its way, twice stuck: on the end of a wall and on a parked car (chain 01 seed 1, chain 09 seed 2; 29 November
       2026). It does the same where the box has gone so far aside that, going on the way `u` from where it lies, it
       would pass a footprint nearer than its half diagonal and SLIP_M before it is level with the leg's end, while it
       keeps the way's clearance itself, on a leg whose line kept that clearance as the push began. Over the 24 real
       tier-1 pushes (a DGX Spark) that line keeps 0.36 m more than the box's half diagonal: none of them does.
    4. **Again:** once the box has turned more than `turn_max` degrees since this push began, is no longer in front of
       the robot (its centre under AHEAD_MIN_M ahead, or more than SIDE_MAX_M to one side), or has gone no STALL_M
       further in STALL_S, it backs off as at a corner and goes behind the box again, at most `tries` times in all (the
       first going behind is one); then it holds.
    5. **Done:** at the goal (measured along the way the push set out on: a box that drifted a few cm aside still
       stops there) it stops pushing, backs off `back_m` and holds.

    Its `state` follows them: `Start`, before its first look at the box; `Behind`, going behind it (the way `u` this
    push goes, to the leg's end `to`, and `until`, when it gives up going and pushes from where it is); `Pushing`
    (`yaw0`, the box's turn as this push began, `left`, the least it has had left to go, since `since`, and `clear`,
    whether its line kept the way's clearance as it began): again, along the next leg, at a corner it pushes on round;
    `Retreating` (until it has backed off; `failed`, after a push that failed), then `Behind` again, or `Done` once the
    tries are spent; and from `Start`, `Behind` or `Pushing`, once the box is at the goal, `Finishing` (until it has
    backed off), then `Done`.

    Case block: reference: {kind: push, object: <box>, goal: <spot>, behind_m: 0.7, clear_m: 0.15, speed: 0.3,
                            arrive_m: 0.1, turn_max: 25, back_m: 0.5, tries: 6}
    """

    name = "reference"
    privileged = True
    AIM_PAST_M = 1.0  # pushing, it heads the box at a point this far beyond the leg's end
    AHEAD_MIN_M, SIDE_MAX_M = 0.2, 0.35  # the box counts as lost from in front of it outside these
    RETREAT_M = 0.4  # backing off to go behind the box again
    BACK_CLEAR_M = 0.03  # and keeping its radius and this from every footprint as it does
    BACK_MPS = 0.25  # its speed backing off
    TURN_GAIN, TURN_MAX = 1.5, 0.5  # heading toward the line: rad/s per rad, at most
    SIDE_GAIN, SIDE_MAX = 1.5, 0.3  # sideways toward the box's centre: m/s per m, at most (Move's vy limit)
    TTL_S = 0.3  # each speed command lasts this long; it is sent every tick
    DRIVE_S = 90.0  # going behind the box gives up after this long, and pushes again from where it is
    DRIVE_S_PER_M = 6.0  # or after this long a metre of its way there, where that is longer (a chain's later task)
    BOX_CLEAR_M = 0.05  # the box's way keeps its half diagonal and this from every footprint
    STAND_CLEAR_M = 0.10  # a standing point behind the box keeps the robot's radius and this from every footprint
    KEEP_TURN = math.radians(5.0)  # at a corner of the way it pushes on round a turn of this or less (step 3)
    STALL_M, STALL_S = 0.05, 10.0  # a box that has gone no STALL_M further in STALL_S is stuck
    CORNER_CLEAR_M = 0.05  # a corner it goes round the box by, moved to where it fits, passes the box by this
    SLIP_M = 0.025  # going on along its leg, the box would pass a footprint nearer than its half diagonal and this
    NEAR_M = 1.0  # a standing point this near, with a clear line to it, it goes straight to

    @classmethod
    def prepare(cls, case, world):
        """The box's floor (pushway.floor_for, once a process), before the episode's first step."""
        radius = categories.footprint_radius(case.robot.name)
        if radius is not None:
            cls._floor(case, world, radius)

    @classmethod
    def _floor(cls, case, world, radius: float) -> pushway.Floor:
        ref = case.reference
        spec = next(o for o in case.objects if o.name == ref["object"])
        sx, sy, _ = spec.extent()
        return pushway.floor_for(case, world, world.spot(ref["goal"])[:2], 0.5 * math.hypot(sx, sy) + cls.BOX_CLEAR_M,
                                 radius + cls.STAND_CLEAR_M)

    def reset(self, case, world, obs):
        ref = case.reference
        if ref.get("kind") != "push":
            raise ValueError(f"PushReference cannot run reference kind {ref.get('kind')!r}")
        self.case, self.world, self.box = case, world, ref["object"]
        spec = next(o for o in case.objects if o.name == self.box)
        sx, sy, _ = spec.extent()
        self.half = 0.5 * math.hypot(sx, sy)  # the box's half diagonal: its reach as it turns
        self.box_m = self.half + self.BOX_CLEAR_M
        self.goal = world.spot(ref["goal"])[:2]
        self.behind_m = float(ref.get("behind_m", 0.7))
        self.clear_m = float(ref.get("clear_m", 0.15))
        self.speed = float(ref.get("speed", 0.3))
        self.arrive_m = float(ref.get("arrive_m", 0.1))
        self.turn_max = math.radians(float(ref.get("turn_max", 25.0)))
        self.back_m = float(ref.get("back_m", 0.5))
        self.tries = int(ref.get("tries", 6))
        radius = categories.footprint_radius(case.robot.name)  # a body with none: the truth's, at its first look
        self.floor = None if radius is None else self._floor(case, world, radius)
        self.state: Start | Behind | Pushing | Retreating | Finishing | Done = Start()

    def act(self, obs, truth=None):
        if truth is None:
            return []
        if self.floor is None:
            self.floor = self._floor(self.case, self.world, truth.radius.get("robot", 0.0))
        t = obs["t"]
        me, yaw = truth.pos["robot"][:2].copy(), float(truth.robot("robot", "yaw", obs["pose"][3]))
        c = truth.pos[self.box][:2].copy()
        state = self.state
        if isinstance(state, Start):
            if float(np.linalg.norm(self.floor.end - c)) <= self.arrive_m:  # already at the goal
                return self._finish(t)
            return self._set_out(t, me, c, truth, spend=True)
        if isinstance(state, (Behind, Pushing)) and self._last(state.to) \
                and float((state.to - c) @ state.u) <= self.arrive_m:  # level with the goal, or past it
            return self._finish(t)
        if isinstance(state, Finishing):
            if t + 1e-9 < state.until:
                return []
            self._to(DONE)
            return [{"verb": "hold"}]
        if isinstance(state, Done):
            return []
        if isinstance(state, Retreating):
            if t + 1e-9 < state.until:
                return []
            return self._set_out(t, me, c, truth, spend=state.failed)
        if isinstance(state, Behind):
            if not obs.get("arrived") and t < state.until:
                return []
            state = self._pushing(state.u, state.to, c, t, truth)
            self._to(state)
        assert isinstance(state, Pushing)
        left = float((state.to - c) @ state.u)
        # level with a corner of its way, or, still clear of the footprints where it lies, gone so far aside that going
        # on the way `u` from there would take it into one (on a leg that kept clear of them as this push began: the box
        # goes aside as it is pushed): on along the way from here, or behind the box for it
        if left <= self.arrive_m or (state.clear and self.floor.solids.free(c, self.box_m)
                                     and not self.floor.solids.clear(c, c + state.u * left, self.half + self.SLIP_M)):
            to, u = self._leg(c)
            if math.acos(float(np.clip(u @ state.u, -1.0, 1.0))) > self.KEEP_TURN:
                return self._retreat(t, False, me, yaw, truth.radius.get("robot", 0.0))
            state = self._pushing(u, to, c, t, truth)
            self._to(state)
            left = state.left
        elif left < state.left - self.STALL_M:
            state = Pushing(state.u, state.to, state.yaw0, left, t, state.clear)
            self._to(state)
        # pushing: toward a point AIM_PAST_M beyond the leg's end on the line this push set out on, so the heading does
        # not swing as the box nears it a few cm off the line
        to = state.to + state.u * self.AIM_PAST_M - c
        line = math.atan2(to[1], to[0])
        fwd, side = np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])
        ahead, lateral = float((c - me) @ fwd), float((c - me) @ side)
        turned = abs(wrap(self._box_yaw(truth) - state.yaw0))
        if turned > self.turn_max or ahead < self.AHEAD_MIN_M or abs(lateral) > self.SIDE_MAX_M \
                or t - state.since > self.STALL_S:
            return self._retreat(t, True, me, yaw, truth.radius.get("robot", 0.0))
        err = wrap(line - yaw)
        vy = float(np.clip(self.SIDE_GAIN * lateral, -self.SIDE_MAX, self.SIDE_MAX))
        return [{"verb": "move_by_speed", "vx": self.speed * max(0.0, math.cos(err)), "vy": vy,
                 "yaw_rate": float(np.clip(self.TURN_GAIN * err, -self.TURN_MAX, self.TURN_MAX)), "ttl_s": self.TTL_S}]

    def _set_out(self, t, me, c, truth, spend: bool) -> list[dict]:
        """Behind the box for the first leg of its way from where it lies, while it has tries left (a set-out that
        `spend`s one); else it holds."""
        if spend:
            if self.tries <= 0:
                self._to(DONE)
                return [{"verb": "hold"}]
            self.tries -= 1
        to, u = self._leg(c)
        way = self._behind(me, c, u, truth)
        self._to(Behind(u, to, t + max(self.DRIVE_S, self.DRIVE_S_PER_M * pushway.length(me, way))))
        return [{"verb": "follow_path", "points": [[float(p[0]), float(p[1])] for p in way],
                 "yaw": math.atan2(u[1], u[0])}]

    def _pushing(self, u, to, c, t, truth) -> Pushing:
        """A push the way `u` to `to` beginning at t, the box at c."""
        left = float((to - c) @ u)
        return Pushing(u, to, self._box_yaw(truth), left, t, self.floor.solids.clear(c, c + u * left, self.box_m))

    def _leg(self, c) -> tuple[np.ndarray, np.ndarray]:
        """The first leg of the box's way from c (pushway.way) that it is not already at the end of (within twice
        `arrive_m`): that end, and the way to it (a unit vector)."""
        to = pushway.way(self.floor, c, self.box_m, self.behind_m, 2.0 * self.arrive_m)[0]
        return to, (to - c) / max(float(np.linalg.norm(to - c)), 1e-9)

    def _retreat(self, t, failed: bool, me, yaw: float, radius: float) -> list[dict]:
        """Backing off to go behind the box again: RETREAT_M straight back, or only as far as the robot keeps its radius
        and BACK_CLEAR_M from every footprint, and where it is nearer than that already, as far as it comes no nearer.
        Backed off blind at chain 05's first corner on a DGX Spark, LeKiwi hit the end of the wall it had pushed past."""
        solids, back = self.floor.solids, -np.array([math.cos(yaw), math.sin(yaw)])
        keep = _most(lambda k: solids.free(me, k), radius + self.BACK_CLEAR_M)
        seconds = _most(lambda d: solids.clear(me, me + back * d, keep), self.RETREAT_M) / self.BACK_MPS
        self._to(Retreating(t + seconds, failed))
        return [self._back(seconds)] if seconds >= self.TTL_S else []

    def _finish(self, t) -> list[dict]:
        seconds = self.back_m / self.BACK_MPS
        self._to(Finishing(t + seconds))
        return [self._back(seconds)]

    def _last(self, to) -> bool:
        """Whether a leg ending at `to` is the way's last, to the goal."""
        return float(np.linalg.norm(to - self.floor.end)) < 1e-9

    def _to(self, state) -> None:
        if type(state) not in _NEXT[type(self.state)]:
            raise no_move(type(self).__name__, self.state, state)
        self.state = state

    def _back(self, seconds: float) -> dict:
        return {"verb": "move_by_speed", "vx": -self.BACK_MPS, "vy": 0.0, "yaw_rate": 0.0, "ttl_s": seconds}

    def _standing(self, p, c, radius: float) -> np.ndarray:
        """The point nearest p, within 0.25 m across and along, where the robot fits and passes the box at c by
        CORNER_CLEAR_M; p where there is none."""
        near = p + _NUDGE
        ok = self.floor.stands(near) & (np.linalg.norm(near - c, axis=1) >= self.half + radius + self.CORNER_CLEAR_M)
        if not ok.any():
            return p
        near = near[ok]
        return near[int(np.argmin(np.linalg.norm(near - p, axis=1)))]

    def _box_yaw(self, truth) -> float:
        rot = truth.extra["object_frames"][self.box]
        return math.atan2(float(rot[1, 0]), float(rot[0, 0]))

    def _behind(self, me, c, u, truth) -> list[np.ndarray]:
        """The way to the standing point behind the box for a push the way `u`: the graph's route toward it, cut where
        it comes within reach of the box, then round the box by its corner on the robot's side; on the other where the
        robot fits at that side's corners and not at these, else by these each moved to where it fits (`_standing`).
        Where a leg of that way passes nearer a wall or a piece of furniture than the robot's radius (the spot nearest
        the standing point can lie beyond a wall, the graph's way to it round the house), the robot's own way there
        across the floor, round the box (pushway.walk), if there is one. From within NEAR_M of the standing point,
        where the line to it keeps the robot's radius from every footprint and stays out of the box's reach, no graph:
        straight there. The way always ends at the standing point."""
        n = np.array([-u[1], u[0]])
        stand = c - u * self.behind_m
        radius = truth.radius.get("robot", 0.0)
        reach = self.half + radius + self.clear_m
        if float(np.linalg.norm(stand - me)) <= self.NEAR_M and self.floor.solids.clear(me, stand, radius) \
                and _first_within(me, stand, c, reach) is None:
            route = [me]
        else:
            route = [me] + [p[:2] for p in self.world.path_points(me, self.world.nearest_spot(stand))]
        out, q = [], me
        for a, b in zip(route, route[1:]):
            s = _first_within(a, b, c, reach)
            if s is not None:
                q = a + s * (b - a)
                out.append(q)
                break
            out.append(b)
            q = b
        rel = q - c
        along, across = float(rel @ u), float(rel @ n)
        side = n * (1.0 if across >= 0 else -1.0)
        if along > -0.8 * self.behind_m:  # not behind it yet: round it on its side
            corners = []
            if along > 0.3 * reach:
                corners.append(c + side * reach)  # beside it first
            corners.append(c + side * reach - u * max(self.behind_m, reach))  # its back corner
            if not self.floor.stands(np.array(corners)).all():
                other = [p - 2.0 * side * float((p - c) @ side) for p in corners]
                if self.floor.stands(np.array(other)).all():
                    corners = other
                else:
                    corners = [self._standing(p, c, truth.radius.get("robot", 0.0)) for p in corners]
            out.extend(corners)
        way = [p for p in out if float(np.linalg.norm(p - me)) > 0.2] + [stand]
        if all(self.floor.solids.clear(a, b, radius) for a, b in zip([me, *way], way)):
            return way
        return pushway.walk(self.floor, me, stand, c, reach, radius) or way


_NUDGE = np.stack(np.meshgrid(np.linspace(-0.25, 0.25, 11), np.linspace(-0.25, 0.25, 11)), -1).reshape(-1, 2)


def _most(holds, most: float, steps: int = 10) -> float:
    """The largest x up to `most` for which `holds(x)`, to most / 2**steps below it: `holds` holds at 0 and, once it
    does not, does not beyond."""
    if holds(most):
        return most
    lo, hi = 0.0, most
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if holds(mid) else (lo, mid)
    return lo


def _first_within(a, b, c, r) -> float | None:
    """The first fraction s of the segment a-b at which a + s (b - a) is within r of c, or None."""
    d, f = b - a, a - c
    if float(f @ f) < r * r:
        return 0.0
    A, B, C = float(d @ d), 2.0 * float(f @ d), float(f @ f) - r * r
    disc = B * B - 4 * A * C
    if A < 1e-12 or disc < 0:
        return None
    s = (-B - math.sqrt(disc)) / (2 * A)
    return s if 0.0 <= s <= 1.0 else None
