"""The track reference: it goes after a mover and stays with it. It reads the mover's place from the referee's truth,
which an agent never sees: it shows that a case can be done, not that an agent would find the mover."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ...actors.yielding import RELEASE_M
from ..angles import wrap
from ..footprints import Footprints
from ...places.solids import obstacle_polygons
from .route import RouteReference, unknown_names


def unknown_track_names(case, world) -> list[str]:
    missing = unknown_names(case, world)
    target = case.reference.get("target")
    if target not in {m.name for m in case.movers} | {o.name for o in case.objects}:
        missing.append(f"reference target mover {target}")
    return missing


@dataclass(eq=False)
class Routing:
    """On a route toward the target's room, ending at `aim`; `planned`: its number of waypoints at first."""

    aim: np.ndarray
    planned: int
    replan_t: float
    sent: bool = False


@dataclass(eq=False)
class Near:
    """In the target's room: going to the standoff point `aim`, or backing away, or standing, turned to `facing`."""

    aim: np.ndarray | None = None
    backing: bool = False
    facing: float | None = None


@dataclass(eq=False)
class GivingWay:
    """Beside the way, along `line`, of a target that came at the robot at `since`; `moving`: on its way there."""

    line: np.ndarray
    since: float
    moving: bool = True


class TrackReference(RouteReference):
    """Stays `standoff_m` from `target` (centre to centre), facing it. In another room, or in a doorway, from which a
    straight line clips a jamb, it walks the graph toward it. In the same room it closes in straight, then holds, or
    backs off. With `escort` it steps off the way of a target that comes at it head-on. It holds for anyone else on its
    line ahead.

        reference: {kind: track, target: <mover or object>, goal: <spot, for the cheaters only>, standoff_m: 1.0, z:
        <cruise height, flyers>, goal_z: <height near the target, flyers>, escort: false, clear_m: 0.15, look_m: 1.2,
        hold_max_s: 6}"""

    REPLAN_S = 0.5  # between plans of the route to the target's room
    INSET_M = 0.1  # it goes straight at the target only this far (and its radius) inside the target's room
    ON_EDGE_M = 0.35  # a robot this close to the edge from its nearest spot to the next is on its way along it
    LEAD_M = 0.4  # waypoints this close to the robot are dropped when a route is planned
    PASS_M = 0.3  # a waypoint counts as passed this close
    BAND_M = 0.3  # it closes in again once the target is this far beyond the standoff
    NEAR_M = 0.35  # it backs away once the target is this far inside the standoff
    SETTLE_M = 0.05  # closing in, it stops re-aiming this close to the standoff
    FACE_RAD = 0.35  # holding, it turns again once the target's bearing is this far off
    AIM_M = 0.1  # closing in, the aim is sent again once it has moved this far
    BACK_MPS, BACK_TTL_S = 0.2, 0.3  # backing away: its speed, and how long each speed command lasts
    AWAY_DEG = (0, 30, -30, 60, -60, 90, -90)  # the ways it tries to back off, from straight away, in order
    WAY_S = 0.25  # the target's velocity is smoothed over about this long
    ONCOMING_MPS = 0.2  # a target walking at least this fast toward the robot comes at it ...
    ONCOMING_M = 2.5  # ... from no farther than this along its way (centre to centre)
    ASIDE_MARGIN_M = 0.1  # stepping aside, at least this much farther off the target's way than lets it by
    ASIDE_STEP_M = 0.05  # between the offsets tried where standoff_m off the way has no room
    GIVE_WAY_S = 20.0  # giving way ends this long after the target came at it, gone past or not
    STILL_MPS = 0.05  # below this speed the target is standing still
    ROOM_M = 0.5  # the least the robot moves on to give the target room: more than a pilot's arrival

    @classmethod
    def escort_for(cls, case):
        """The one person whom a kit's pilot does not step aside from."""
        ref = case.reference
        return ref["target"] if ref.get("escort") else None

    @classmethod
    def prepare(cls, case, world):
        obstacle_polygons(world)

    def reset(self, case, world, obs):
        ref = case.reference
        if ref.get("kind") != "track":
            raise ValueError(f"TrackReference cannot run reference kind {ref.get('kind')!r}")
        super().reset(case.model_copy(update={"reference": {**ref, "kind": "route"}}), world, obs)
        self.target = ref["target"]
        self.standoff_m = float(ref.get("standoff_m", 1.0))
        self.movers = [n for n in self.movers if n != self.target]  # it holds for others on its line, never for it
        self.solids = Footprints(obstacle_polygons(world))  # the walls and furniture it keeps off
        self.escort = bool(ref.get("escort"))
        # a loose object (a rolling ball) gives way to nobody
        self.yield_m = next((m.yield_m for m in case.movers if m.name == self.target), 0.0)
        self.seen: tuple[float, np.ndarray] | None = None  # when the target was last seen, and where
        self.way = np.zeros(2)  # the target's velocity, smoothed
        self.path = []
        self.doing: Routing | Near | GivingWay = Near()

    def _stands(self, point, radius: float) -> bool:
        return self.solids.free(point, radius)

    def _clear_in(self, me, p, radius: float) -> bool:
        d = p - me
        dist = float(np.linalg.norm(d))
        return dist <= self.standoff_m or self.solids.clear(me, p - d / dist * self.standoff_m, radius)

    def _room(self, p, inset: float = 0.0) -> str | None:
        """The first region holding p, `inset` in from its sides: a robot in a doorway is in no room."""
        for name, r in self.world.regions.items():
            lo, hi = np.asarray(r.min[:2], float) + inset, np.asarray(r.max[:2], float) - inset
            if np.all(p[:2] >= lo) and np.all(p[:2] <= hi):
                return name
        return None

    def _step(self, obs, truth=None):
        t = obs["t"]
        dt = 0.0 if self.last_t is None else t - self.last_t
        self.last_t = t
        if truth is None or self.target not in truth.pos:
            return []
        me, p = truth.pos["robot"][:2].copy(), truth.pos[self.target][:2].copy()
        self._watch(t, p)
        if self.escort:
            out = self._give_way(obs, t, me, p, truth)
            if out is not None:
                return out
        # from a doorway a straight line clips a jamb, and a region as long as a street has furniture in it
        inset = truth.radius.get("robot", 0.0) + self.INSET_M
        here = self._room(me, inset)
        if here is None or here != self._room(p) or not self._clear_in(me, p, truth.radius.get("robot", 0.0)):
            return self._route(t, dt, me, p, truth)
        return self._close(obs, dt, me, p, truth, inset)

    def _watch(self, t: float, p) -> None:
        if self.seen is not None and t > self.seen[0]:
            dt = t - self.seen[0]
            a = 1.0 - math.exp(-dt / self.WAY_S)
            self.way = (1.0 - a) * self.way + a * (p - self.seen[1]) / dt
        self.seen = (t, p)

    def _give_way(self, obs, t, me, p, truth) -> list[dict] | None:
        """This tick's commands while giving way to a target that comes at it head-on, or None to follow it."""
        z = self.goal_z if self.goal_z is not None else self.z
        way = self.doing
        if isinstance(way, GivingWay):
            if float((me - p) @ way.line) <= 0.0 or t - way.since >= self.GIVE_WAY_S:
                return None  # it has gone past, or the wait is over
            if way.moving:
                way.moving = not obs.get("arrived")
                return []
            aim = self._room_for(me, p, way.line, truth)
            if aim is None:
                return []
            way.moving = True
            return [self._point(aim, z, math.atan2(way.line[1], way.line[0]))]
        line = self._oncoming(me, p, truth)
        aim = None if line is None else self._aside(me, p, line, truth)
        if aim is None:
            return None
        self.doing = GivingWay(line, t)
        return [self._point(aim, z, math.atan2(line[1], line[0]))]  # turned along its way: ready to follow it

    def _by_m(self, truth) -> float:
        """How near the target's way may pass the robot (centre to centre) without its giving way."""
        return truth.radius.get("robot", 0.0) + truth.radius.get(self.target, 0.0) + self.yield_m

    def _oncoming(self, me, p, truth) -> np.ndarray | None:
        """The target's way (a unit vector) if it comes at the robot, else None."""
        speed = float(np.linalg.norm(self.way))
        if speed < self.ONCOMING_MPS:
            return None
        u = self.way / speed
        rel = me - p
        ahead, beside = float(rel @ u), abs(float(u[0] * rel[1] - u[1] * rel[0]))
        return u if 0.0 < ahead <= self.ONCOMING_M and beside < self._by_m(truth) else None

    def _room_for(self, me, p, line, truth) -> np.ndarray | None:
        """Where to move on to along `line` when the target waits for the robot to be farther off
        (rtb/actors/yielding.py)."""
        release, rel = self._by_m(truth) + RELEASE_M + self.ASIDE_MARGIN_M, me - p
        if float(np.linalg.norm(self.way)) >= self.STILL_MPS or float(np.linalg.norm(rel)) >= release:
            return None
        ahead = float(rel @ line)
        beside2 = float(rel @ rel) - ahead * ahead
        q = me + max(self.ROOM_M, math.sqrt(max(release * release - beside2, 0.0)) - ahead) * line
        r = truth.radius.get("robot", 0.0)
        return q if self._stands(q, r) and self.solids.clear(me, q, r) else None

    def _aside(self, me, p, line, truth) -> np.ndarray | None:
        """Where to step aside to, on the robot's own side first, or None without room."""
        r = truth.radius.get("robot", 0.0)
        left = np.array([-line[1], line[0]])
        rel = me - p
        level = p + float(rel @ line) * line
        least = self._by_m(truth) + self.ASIDE_MARGIN_M
        side = 1.0 if float(rel @ left) >= 0.0 else -1.0
        for s in (side, -side):
            off = max(self.standoff_m, least)
            while off >= least - 1e-9:
                q = level + s * off * left
                if self._stands(q, r) and self.solids.clear(me, q, r):
                    return q
                off -= self.ASIDE_STEP_M
        return None

    def _route(self, t, dt, me, p, truth) -> list[dict]:
        was = self.doing if isinstance(self.doing, Routing) else None
        if was is None or t + 1e-9 >= was.replan_t:
            replan_t = t + self.REPLAN_S
            # under way, from the spot it is heading for: the nearest one could turn it back
            on_route = was is not None and len(self.path) > 1
            start = self.world.nearest_spot(self.path[0][:2]) if on_route else self.world.nearest_spot(me)
            path = [self.world.spot(n) for n in self.world.route(start, self.world.nearest_spot(p))]
            # to the nearest spot first, so that it does not cut a corner
            if not on_route and len(path) > 1 and _on_segment(me, path[0][:2], path[1][:2], self.ON_EDGE_M):
                path = path[1:]
            prev = path[-2][:2] if len(path) > 1 else me
            d = p - prev
            n = float(np.linalg.norm(d))
            end = p - d / n * self.standoff_m if n > self.standoff_m else prev
            r = truth.radius.get("robot", 0.0)
            if n <= self.standoff_m or (self._stands(end, r) and self.solids.clear(prev, end, r)):
                path[-1] = np.array([*end, 0.0])
            else:
                # No clear way to the standoff point: the route ends at the last spot far enough from the target, and
                # the robot closes in from the room.
                far = [i for i, q in enumerate(path) if float(np.linalg.norm(q[:2] - p)) >= self.standoff_m]
                path = path[:far[-1] + 1] if far else [np.array([*prev, 0.0])]
            path = [q for q in path if float(np.linalg.norm(q[:2] - me)) > self.LEAD_M] or path[-1:]
            if was is None or np.linalg.norm(path[-1][:2] - was.aim) > self.AIM_M or len(path) != was.planned:
                self.path = path
                self.doing = was = Routing(path[-1][:2].copy(), len(path), replan_t)
            else:
                was.replan_t = replan_t
        while len(self.path) > 1 and np.linalg.norm(self.path[0][:2] - me) < self.PASS_M:
            self.path.pop(0)
        if self.held_s < self.hold_max_s and self._blocked(truth):
            self.held_s += dt
            was.sent = False
            return [{"verb": "hold"}]
        if not was.sent:
            was.sent = True
            self.held_s = 0.0
            pts = [[float(q[0]), float(q[1])] for q in self.path]
            if self.z is not None:  # a flyer comes down to goal_z on the last leg
                pts = [[*q, float(self.z)] for q in pts]
                pts[-1][2] = float(self.goal_z if self.goal_z is not None else self.z)
            end = p - self.path[-1][:2]  # facing the target, should it wait there
            return [{"verb": "follow_path", "points": pts, "yaw": math.atan2(end[1], end[0])}]
        return []

    def _close(self, obs, dt, me, p, truth, inset) -> list[dict]:
        d = p - me
        dist = float(np.linalg.norm(d))
        face = math.atan2(d[1], d[0]) if dist > 1e-6 else float(obs["pose"][3])
        z = self.goal_z if self.goal_z is not None else self.z
        far = dist > self.standoff_m + self.BAND_M
        was = self.doing if isinstance(self.doing, Near) else Near()
        closing = was.aim is not None and not obs.get("arrived") and dist > self.standoff_m + self.SETTLE_M
        if far or closing:
            aim = p - d / dist * self.standoff_m
            self.path = [np.array([*aim, 0.0])]  # the line ahead that the holds look along
            if self.held_s < self.hold_max_s and self._blocked(truth):
                self.held_s += dt
                self.doing = Near()
                return [{"verb": "hold"}]
            if was.aim is not None and np.linalg.norm(aim - was.aim) <= self.AIM_M:
                return []
            self.doing = Near(aim)
            self.held_s = 0.0
            return [self._point(aim, z, face)]
        backing = was.backing and dist < self.standoff_m - 2 * self.SETTLE_M
        away = self._away(me, p, dist, inset) if dist < self.standoff_m - self.NEAR_M or backing else None
        if away is not None:  # still facing the target
            self.doing = Near(backing=True)
            yaw = float(obs["pose"][3])
            v = (away - me) / max(float(np.linalg.norm(away - me)), 1e-9) * self.BACK_MPS
            cmd = {"verb": "move_by_speed", "vx": float(v[0] * math.cos(yaw) + v[1] * math.sin(yaw)),
                   "vy": float(-v[0] * math.sin(yaw) + v[1] * math.cos(yaw)),
                   "yaw_rate": float(np.clip(2.0 * wrap(face - yaw), -0.8, 0.8)), "ttl_s": self.BACK_TTL_S}
            if z is not None:
                cmd["vz"] = float(np.clip(z - float(truth.pos["robot"][2]), -0.3, 0.3))
            return [cmd]
        if was.facing is None or abs(wrap(face - was.facing)) > self.FACE_RAD:
            self.doing = Near(facing=face)
            return [self._point(me, z, face)]  # turn on the spot, and come to its height
        return []

    def _away(self, me, p, dist, inset) -> np.ndarray | None:
        """Where to back off to: straight away from the target or turned up to 90 degrees, with a clear way inside the
        room."""
        here, u = self._room(me, inset), (me - p) / max(dist, 1e-9)
        for a in np.radians(self.AWAY_DEG):
            c, s = math.cos(a), math.sin(a)
            q = p + self.standoff_m * np.array([c * u[0] - s * u[1], s * u[0] + c * u[1]])
            if all(self._room(me + k * (q - me), inset) == here for k in (0.5, 1.0)):
                return q
        return None

    @staticmethod
    def _point(xy, z, yaw) -> dict:
        cmd = {"verb": "move_to_point", "x": float(xy[0]), "y": float(xy[1]), "yaw": float(yaw)}
        if z is not None:
            cmd["z"] = float(z)
        return cmd


def _on_segment(p, a, b, within: float) -> bool:
    d = b - a
    n = float(d @ d)
    if n < 1e-12:
        return False
    s = float((p - a) @ d) / n
    return 0.0 < s < 1.0 and float(np.linalg.norm(p - (a + s * d))) < within
