"""The push reference: a base without arms pushes a box along the floor to a spot. It reads the box's place and turn
from the referee's truth, which an agent never sees."""

from __future__ import annotations

import math

import numpy as np

from .. import categories
from ..angles import wrap
from . import pushway
from .route import unknown_names
from .script import ScriptReference


def unknown_push_names(case, world) -> list[str]:
    missing = unknown_names(case, world)
    box = case.reference.get("object")
    if box not in {o.name for o in case.objects}:
        missing.append(f"reference object {box}")
    return missing


class PushReference(ScriptReference):
    """Pushes `object`, a box on the floor, to the spot `goal`, along legs that keep it off walls and furniture
    (pushway.py).

    It goes behind the box, out of its reach, and pushes with a move_by_speed every tick, turning and stepping sideways
    to keep robot, box and the leg's end in line: left to itself, a box turns, and at a crawl a K1 stalls against it. At
    a corner of KEEP_TURN or less it pushes on; round a sharper one it backs off and goes behind again, since the box
    would end far off its way. A box that turned `turn_max` degrees, slipped aside or stuck is a failed push, `tries` in
    all.

        reference: {kind: push, object: <box>, goal: <spot>, behind_m: 0.7, clear_m: 0.15, speed: 0.3, arrive_m: 0.1,
        turn_max: 25, back_m: 0.5, tries: 6}"""

    AIM_PAST_M = 1.0  # pushing, it heads the box at a point this far beyond the leg's end
    AHEAD_MIN_M, SIDE_MAX_M = 0.2, 0.35  # outside these the box is no longer in front of it
    RETREAT_M = 0.4  # backing off to go behind the box again
    BACK_CLEAR_M = 0.03  # beyond its radius, from every footprint, as it backs off
    BACK_MPS = 0.25
    TURN_GAIN, TURN_MAX = 1.5, 0.5  # heading toward the line: rad/s per rad, at most
    SIDE_GAIN, SIDE_MAX = 1.5, 0.3  # sideways toward the box's centre: m/s per m, at most
    TTL_S = 0.3  # each speed command lasts this long; one is sent every tick
    DRIVE_S = 90.0  # going behind the box gives up after this long
    DRIVE_S_PER_M = 6.0  # or this long a metre of its way there, where that is longer
    BOX_CLEAR_M = 0.05  # beyond the box's half diagonal, from every footprint
    STAND_CLEAR_M = 0.10  # beyond the robot's radius, from every footprint, at a standing point
    KEEP_TURN = math.radians(5.0)  # at a corner it pushes on round a turn of this or less
    STALL_M, STALL_S = 0.05, 10.0  # a box that has gone no STALL_M further in STALL_S is stuck
    CORNER_CLEAR_M = 0.05  # beyond the box's reach, a corner moved to where the robot fits
    SLIP_M = 0.025  # beyond its half diagonal, the least the box may pass a footprint by as it is pushed on
    NEAR_M = 1.0  # to a standing point this near it goes straight: the graph's nearest spot can lie metres behind

    @classmethod
    def prepare(cls, case, world):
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
        self.behind_m = float(ref.get("behind_m", 0.7))
        self.clear_m = float(ref.get("clear_m", 0.15))
        self.speed = float(ref.get("speed", 0.3))
        self.arrive_m = float(ref.get("arrive_m", 0.1))
        self.turn_max = math.radians(float(ref.get("turn_max", 25.0)))
        self.back_m = float(ref.get("back_m", 0.5))
        self.tries = int(ref.get("tries", 6))
        radius = categories.footprint_radius(case.robot.name)  # None: the truth's, at its first look
        self.floor = None if radius is None else self._floor(case, world, radius)
        super().reset(case, world, obs)

    def act(self, obs, truth=None):
        if truth is None:
            return []
        if self.floor is None:
            self.floor = self._floor(self.case, self.world, truth.radius.get("robot", 0.0))
        self.me, self.yaw = truth.pos["robot"][:2].copy(), float(truth.robot("robot", "yaw", obs["pose"][3]))
        self.c = truth.pos[self.box][:2].copy()
        return super().act(obs, truth)

    def _script(self):
        at_goal, spend = float(np.linalg.norm(self.floor.end - self.c)) <= self.arrive_m, True
        while not at_goal and (self.tries > 0 or not spend):
            if spend:
                self.tries -= 1
            to, u = self._leg()
            way = self._behind(u)
            until = self.obs["t"] + max(self.DRIVE_S, self.DRIVE_S_PER_M * pushway.length(self.me, way))
            yield [{"verb": "follow_path", "points": [[float(p[0]), float(p[1])] for p in way],
                    "yaw": math.atan2(u[1], u[0])}]
            while not (at_goal := self._at_goal(to, u)) and not self.obs.get("arrived") and self.obs["t"] < until:
                yield []
            if not at_goal:
                at_goal, spend = yield from self._push(to, u)
        if at_goal:
            yield from self._back(self.back_m / self.BACK_MPS)
        yield [{"verb": "hold"}]

    def _push(self, to, u):
        """Pushes the box from behind it the way `u` to `to`, the end of a leg of its way, and on round slight corners.
        Whether it is at the goal, and if not, whether the push failed: it then has backed off."""
        yaw0, least, since, clear = self._shove(to, u)
        while not self._at_goal(to, u):
            c, solids, left = self.c, self.floor.solids, float((to - self.c) @ u)
            # level with a corner of its way, or gone so far aside that this leg would take it into a footprint
            if left <= self.arrive_m or (clear and solids.free(c, self.box_m)
                                         and not solids.clear(c, c + u * left, self.half + self.SLIP_M)):
                to, after = self._leg()
                if math.acos(float(np.clip(after @ u, -1.0, 1.0))) > self.KEEP_TURN:
                    yield from self._retreat()
                    return False, False
                u = after
                yaw0, least, since, clear = self._shove(to, u)
            elif left < least - self.STALL_M:
                least, since = left, self.obs["t"]
            # past the leg's end, so that the heading does not swing as the box nears it off the line
            aim = to + u * self.AIM_PAST_M - c
            fwd, side = _axes(self.yaw)
            ahead, lateral = float((c - self.me) @ fwd), float((c - self.me) @ side)
            if abs(wrap(self._box_yaw() - yaw0)) > self.turn_max or ahead < self.AHEAD_MIN_M \
                    or abs(lateral) > self.SIDE_MAX_M or self.obs["t"] - since > self.STALL_S:
                yield from self._retreat()
                return False, True
            err = wrap(math.atan2(aim[1], aim[0]) - self.yaw)
            vy = float(np.clip(self.SIDE_GAIN * lateral, -self.SIDE_MAX, self.SIDE_MAX))
            yield [{"verb": "move_by_speed", "vx": self.speed * max(0.0, math.cos(err)), "vy": vy,
                    "yaw_rate": float(np.clip(self.TURN_GAIN * err, -self.TURN_MAX, self.TURN_MAX)), "ttl_s": self.TTL_S}]
        return True, False

    def _shove(self, to, u) -> tuple[float, float, float, bool]:
        """As a shove along a leg begins: the box's turn, how far it has to go, when, and whether its line keeps the
        way's clearance."""
        left = float((to - self.c) @ u)
        return self._box_yaw(), left, self.obs["t"], self.floor.solids.clear(self.c, self.c + u * left, self.box_m)

    def _leg(self) -> tuple[np.ndarray, np.ndarray]:
        """The end of the first leg of the box's way that it is not already at, and the unit vector to it."""
        to = pushway.way(self.floor, self.c, self.box_m, self.behind_m, 2.0 * self.arrive_m)[0]
        return to, (to - self.c) / max(float(np.linalg.norm(to - self.c)), 1e-9)

    def _at_goal(self, to, u) -> bool:
        """Whether the box is level with the goal, or past it, on its last leg."""
        return float(np.linalg.norm(to - self.floor.end)) < 1e-9 and float((to - self.c) @ u) <= self.arrive_m

    def _retreat(self):
        """Backs off RETREAT_M, or as far as it comes no nearer a footprint than its clearance."""
        solids, me, back = self.floor.solids, self.me, -_axes(self.yaw)[0]
        radius = self.truth.radius.get("robot", 0.0)
        keep = _most(lambda k: solids.free(me, k), radius + self.BACK_CLEAR_M)
        yield from self._back(_most(lambda d: solids.clear(me, me + back * d, keep), self.RETREAT_M) / self.BACK_MPS)

    def _back(self, seconds: float):
        until = self.obs["t"] + seconds
        yield [{"verb": "move_by_speed", "vx": -self.BACK_MPS, "vy": 0.0, "yaw_rate": 0.0, "ttl_s": seconds}
               ] if seconds >= self.TTL_S else []
        while self.obs["t"] + 1e-9 < until:
            yield []

    def _standing(self, p, c, radius: float) -> np.ndarray:
        """The point nearest p, within 0.25 m, where the robot fits clear of the box at c; else p."""
        near = p + _NUDGE
        ok = self.floor.stands(near) & (np.linalg.norm(near - c, axis=1) >= self.half + radius + self.CORNER_CLEAR_M)
        if not ok.any():
            return p
        near = near[ok]
        return near[int(np.argmin(np.linalg.norm(near - p, axis=1)))]

    def _box_yaw(self) -> float:
        rot = self.truth.extra["object_frames"][self.box]
        return math.atan2(float(rot[1, 0]), float(rot[0, 0]))

    def _behind(self, u) -> list[np.ndarray]:
        """The way to the standing point behind the box: along the graph to within reach of it, then round it on a side
        where the robot fits, or the robot's own way across the floor. Straight there when near with a clear line."""
        me, c, radius = self.me, self.c, self.truth.radius.get("robot", 0.0)
        n = np.array([-u[1], u[0]])
        stand = c - u * self.behind_m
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
                    corners = [self._standing(p, c, radius) for p in corners]
            out.extend(corners)
        way = [p for p in out if float(np.linalg.norm(p - me)) > 0.2] + [stand]
        if all(self.floor.solids.clear(a, b, radius) for a, b in zip([me, *way], way)):
            return way
        return pushway.walk(self.floor, me, stand, c, reach, radius) or way


def _axes(yaw: float) -> tuple[np.ndarray, np.ndarray]:
    return np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])


_NUDGE = np.stack(np.meshgrid(np.linspace(-0.25, 0.25, 11), np.linspace(-0.25, 0.25, 11)), -1).reshape(-1, 2)


def _most(holds, most: float, steps: int = 10) -> float:
    """The largest x up to `most` for which `holds(x)`, true at 0 and false beyond some x."""
    if holds(most):
        return most
    lo, hi = 0.0, most
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if holds(mid) else (lo, mid)
    return lo


def _first_within(a, b, c, r) -> float | None:
    d, f = b - a, a - c
    if float(f @ f) < r * r:
        return 0.0
    A, B, C = float(d @ d), 2.0 * float(f @ d), float(f @ f) - r * r
    disc = B * B - 4 * A * C
    if A < 1e-12 or disc < 0:
        return None
    s = (-B - math.sqrt(disc)) / (2 * A)
    return s if 0.0 <= s <= 1.0 else None
