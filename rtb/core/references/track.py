"""The track reference: scripted and privileged, it goes after a mover and stays with it (a person to follow, a dog
to find).

It reads where the mover is from the referee's truth every tick, which a real agent never sees: it shows the case can
be done through the body's commands, not that an agent would find the mover.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from ...actors.yielding import RELEASE_M
from ...moves import no_move
from ..angles import wrap
from ..footprints import Footprints, obstacle_polygons
from .route import RouteReference, unknown_names


def unknown_track_names(case, world) -> list[str]:
    """What a track `reference` block names that the case or the world lacks: its goal spot and its target, a mover
    or, as a route's `goal_mover` may be, a loose object of the case (a ball set rolling, which it goes after as it
    goes after anyone)."""
    missing = unknown_names(case, world)
    target = case.reference.get("target")
    if target not in {m.name for m in case.movers} | {o.name for o in case.objects}:
        missing.append(f"reference target mover {target}")
    return missing


@dataclass(frozen=True)
class Idle:
    """Nothing under way (`TrackReference`)."""


@dataclass(frozen=True, eq=False)
class Routing:
    """On a route toward the target's room (`TrackReference._route`): the route's end `aim` and its waypoints' number
    when it was planned (`planned`), when it is planned again (`replan_t`), and whether its follow_path is sent."""

    aim: np.ndarray
    planned: int
    replan_t: float
    sent: bool


@dataclass(frozen=True, eq=False)
class Closing:
    """Closing in, straight, on the standoff point `aim` last sent (`TrackReference._close`)."""

    aim: np.ndarray


@dataclass(frozen=True)
class Backing:
    """Backing away from a target inside the standoff (`TrackReference._close`)."""


@dataclass(frozen=True)
class Holding:
    """Holding, turned to the heading `facing` last sent (`TrackReference._close`)."""

    facing: float


@dataclass(frozen=True, eq=False)
class SteppingAside:
    """The target it escorts came at it head-on at `since`, along its way `line` (a unit vector) from `origin`: on
    its way to `aim`, beside that way, to end turned along it (`TrackReference._give_way`)."""

    aim: np.ndarray
    origin: np.ndarray
    line: np.ndarray
    since: float


@dataclass(frozen=True, eq=False)
class LettingPass:
    """Beside the way (`origin`, `line`) of the target it escorts, which came at it head-on at `since`, turned along it:
    holding while the target goes past (`TrackReference._give_way`)."""

    origin: np.ndarray
    line: np.ndarray
    since: float


IDLE, BACKING = Idle(), Backing()
Phase = Idle | Routing | Closing | Backing | Holding | SteppingAside | LettingPass
# Following: each tick's rooms and distances pick the next of these, so any may follow any. Giving way to the target it
# escorts begins from any of them, steps aside before it lets the target pass (and again to give it room), and ends in
# following again.
_FOLLOWING = frozenset({Idle, Routing, Closing, Backing, Holding})
_NEXT: dict[type, frozenset[type]] = {
    Idle: _FOLLOWING | {SteppingAside},
    Routing: _FOLLOWING | {SteppingAside},
    Closing: _FOLLOWING | {SteppingAside},
    Backing: _FOLLOWING | {SteppingAside},
    Holding: _FOLLOWING | {SteppingAside},
    SteppingAside: _FOLLOWING | {LettingPass},
    LettingPass: _FOLLOWING | {SteppingAside},
}


class TrackReference(RouteReference):
    """Goes after `reference.target` (a mover, or a loose object) and stays `standoff_m` from it (centre to centre),
    facing it.

    - **Another room:** while the target is in another room (by the map's regions, the first one holding each, as the
      rammer cheater reads them), or the robot is not well inside any (its radius and INSET_M in: in a doorway, a
      straight line to the target clips a jamb), it walks the graph to the spot nearest the target, the last leg
      ending standoff_m short of it and turned to face it (follow_path, planned again every REPLAN_S, on from the
      spot it is heading for once it is on its way, so a spot beside its way does not turn it back), at `z` for a
      flyer and coming down to `goal_z` on the last leg. It holds for anyone else on its line ahead, as the route
      reference does (clear_m, look_m, hold_max_s), but never for the target.
    - **The same room:** it closes in straight to the point standoff_m short of the target, re-aimed as the target
      moves, once the target is more than BAND_M beyond the standoff, if that way is clear of the layout's walls and
      furniture by the robot's radius (else it walks the graph, as for another room); in between it turns to face the target and
      holds; once the target is more than NEAR_M inside the standoff (a dog that came to it) it moves off, still
      facing it, to the point standoff_m from it straight away from it, or turned up to 90 degrees (along a
      corridor), the first well inside its room; with none, it holds. A flyer is at `goal_z` here (a level
      camera has a dog in view only from low down: 0.6 m up for a 56 degree field of view).
    - **Head-on:** with `escort`, a target that comes at the robot (walking faster than ONCOMING_MPS, the robot ahead
      of it within ONCOMING_M and nearer its way than would let it by without giving way: its yield_m and both radii)
      is given way to, in either room. The robot steps off the target's way, level with where it stands, standoff_m
      beside the way or as far as there is room for it to stand and a clear way there, but no less than ASIDE_MARGIN_M
      more than lets the target by; on its own side of the way if there is room there, else on the other; and ends
      turned along the way, as it will follow (a body that turns slowly, the Microduck, has no time to face the target
      too). There it holds until the target has gone past it along that way, and follows it again; or until GIVE_WAY_S
      after the target came at it. A target that stands still within its release distance there (`_room_for`) is
      waiting for the robot to be farther off, and the robot moves on along the way, away from it, to give it room.
      With no room either side it backs away or holds, as in the same room.
    A mover that yields (yield_m) stops while a robot is within yield_m of it and walks on only once the robot is 0.3
    m further off (rtb/actors/yielding.py): a standoff (centre to centre) under yield_m + 0.3 m and both radii holds
    a wandering target still. One that comes at the robot stops within yield_m, backs off it, and once the robot has
    waited 2 s walks on along its own way, never within 0.15 m of a robot; where its way runs through the robot it
    stands before it for good, which is why the robot steps off its way.
    With `escort`, the target is the one the robot follows on purpose: the reference names it (`escort_for`), and a kit's
    pilot that steps aside from people on its line (the K1's) does not step aside from it, though it still keeps off it.

    `goal` names a spot for the cheaters only (where the target ends, or where it is most often).

    Its `phase`: `Idle` at the start and after a hold for someone on its line in the target's room; `Routing` toward
    the target's room (the follow_path sent or still to send: at a new plan, and after a hold for someone on its line);
    in the target's room `Closing` in, `Backing` away or `Holding`, facing it. Each tick's rooms and distances pick the
    next of these five, so any can follow any. Giving way to the target it escorts, head-on, is `SteppingAside` to its
    aim and then `LettingPass`, from any of the five and back to them. `_phase_to` makes every move, against `_NEXT`. It
    walks its route with follow_path, its own: the route reference's `leg` is not used.

    Case block: reference: {kind: track, target: <mover or object>, goal: <spot>, standoff_m: 1.0,
                            z: <cruise height, flyers>, goal_z: <height near the target, flyers>, escort: false,
                            clear_m: 0.15, look_m: 1.2, hold_max_s: 6}
    """

    REPLAN_S = 0.5  # the route to the target's room is planned again this often
    INSET_M = 0.1  # it goes straight at the target only this far (and its radius) inside the target's room
    ON_EDGE_M = 0.35  # a robot this close to the edge from its nearest spot to the next is on its way along it
    LEAD_M = 0.4  # a route's waypoints this close to the robot are dropped when it is planned (the rammer's)
    PASS_M = 0.3  # a route's waypoint counts as passed this close (for the holds' line ahead)
    BAND_M = 0.3  # it closes in again once the target is this far beyond the standoff
    NEAR_M = 0.35  # it backs away once the target is this far inside the standoff
    SETTLE_M = 0.05  # closing in, it stops re-aiming once it is this close to the standoff
    FACE_RAD = 0.35  # holding, it turns to face the target again once the target's bearing is this far off
    AIM_M = 0.1  # closing in, the aim is sent again once it has moved this far
    BACK_MPS, BACK_TTL_S = 0.2, 0.3  # backing away: its speed, and how long each speed command lasts
    AWAY_DEG = (0, 30, -30, 60, -60, 90, -90)  # backing off, the ways from straight away it tries, in order
    WAY_S = 0.25  # the target's velocity is smoothed over about this long (its way, read from where it is each tick)
    ONCOMING_MPS = 0.2  # a target walking at least this fast toward the robot comes at it
    ONCOMING_M = 2.5  # ... while the robot is ahead of it by no more than this, along its way (centre to centre)
    ASIDE_MARGIN_M = 0.1  # stepping aside, at least this much farther off the target's way than lets it by
    ASIDE_STEP_M = 0.05  # stepping aside where standoff_m off the way has no room: the offsets tried, this far apart
    GIVE_WAY_S = 20.0  # giving way ends this long after the target came at it, gone past or not
    STILL_MPS = 0.05  # letting the target pass, it is standing still below this speed
    ROOM_M = 0.5  # ... and the least the robot moves on along its way to give it room (more than a pilot's arrival)

    @classmethod
    def escort_for(cls, case):
        """The target, with `escort` (the class's text)."""
        ref = case.reference
        return ref["target"] if ref.get("escort") else None

    @classmethod
    def prepare(cls, case, world):
        """The layout's footprints (footprints.py's, once a process), before the episode's first step."""
        obstacle_polygons(case, world)

    def reset(self, case, world, obs):
        ref = case.reference
        if ref.get("kind") != "track":
            raise ValueError(f"TrackReference cannot run reference kind {ref.get('kind')!r}")
        super().reset(case.model_copy(update={"reference": {**ref, "kind": "route"}}), world, obs)
        self.target = ref["target"]
        self.standoff_m = float(ref.get("standoff_m", 1.0))
        self.movers = [n for n in self.movers if n != self.target]  # it holds for others on its line, never for it
        self.solids = Footprints(obstacle_polygons(case, world))  # the walls and furniture it keeps off
        self.escort = bool(ref.get("escort"))
        # the target's; a loose object (a rolling ball) gives way to nobody
        self.yield_m = next((m.yield_m for m in case.movers if m.name == self.target), 0.0)
        self.seen: tuple[float, np.ndarray] | None = None  # the target's place at the last tick, and when
        self.way = np.zeros(2)  # the target's velocity, smoothed (`_watch`)
        self.path = []
        self.phase: Phase = IDLE

    def _phase_to(self, new: Phase) -> None:
        """The phase's one move, against `_NEXT` (the class's text)."""
        if type(new) not in _NEXT[type(self.phase)]:
            raise no_move("TrackReference.phase", self.phase, new)
        self.phase = new

    def _stands(self, point, radius: float) -> bool:
        """Whether a robot of this radius can stand at the point: clear of every wall and piece of furniture."""
        return self.solids.free(point, radius)

    def _clear_in(self, me, p, radius: float) -> bool:
        """Whether the straight way in from `me` to the standoff point short of the target `p` is clear of every wall and
        piece of furniture by the robot's radius. A target inside the standoff has no way in to take."""
        d = p - me
        dist = float(np.linalg.norm(d))
        return dist <= self.standoff_m or self.solids.clear(me, p - d / dist * self.standoff_m, radius)

    def _room(self, p, inset: float = 0.0) -> str | None:
        """The first region holding p, `inset` in from its sides (a robot in a doorway is in no room)."""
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
        # straight at the target only from well inside its room: from a doorway the line clips a jamb
        inset = truth.radius.get("robot", 0.0) + self.INSET_M
        here = self._room(me, inset)
        # ... and only along a way clear of furniture: a region can be as long as a street, with a planter in it
        if here is None or here != self._room(p) or not self._clear_in(me, p, truth.radius.get("robot", 0.0)):
            return self._route(t, dt, me, p, truth)
        return self._close(obs, dt, me, p, truth, inset)

    def _watch(self, t: float, p) -> None:
        """The target's velocity from its place at the last tick, smoothed over about WAY_S."""
        if self.seen is not None and t > self.seen[0]:
            dt = t - self.seen[0]
            a = 1.0 - math.exp(-dt / self.WAY_S)
            self.way = (1.0 - a) * self.way + a * (p - self.seen[1]) / dt
        self.seen = (t, p)

    def _give_way(self, obs, t, me, p, truth) -> list[dict] | None:
        """Giving way to the target it escorts, which came at it head-on (the class's text): this tick's commands, or
        None while it does not give way, or no longer, and follows the target instead."""
        z = self.goal_z if self.goal_z is not None else self.z
        match self.phase:
            case SteppingAside() | LettingPass() as was if (float((me - p) @ was.line) <= 0.0
                                                            or t - was.since >= self.GIVE_WAY_S):
                return None  # it has gone past (or the wait is over): it is followed again, from this tick
            case SteppingAside(origin=origin, line=line, since=since):
                if obs.get("arrived"):
                    self._phase_to(LettingPass(origin, line, since))
                return []
            case LettingPass(origin=origin, line=line, since=since):
                aim = self._room_for(me, p, line, truth)
                if aim is None:
                    return []
                self._phase_to(SteppingAside(aim, origin, line, since))
                return [self._point(aim, z, math.atan2(line[1], line[0]))]
        line = self._oncoming(me, p, truth)
        aim = None if line is None else self._aside(me, p, line, truth)
        if aim is None:
            return None
        self._phase_to(SteppingAside(aim, p, line, t))
        return [self._point(aim, z, math.atan2(line[1], line[0]))]  # turned along its way: ready to follow it

    def _by_m(self, truth) -> float:
        """How near its way may pass the robot (centre to centre) for the target to go by without giving way: its
        yield_m and both radii."""
        return truth.radius.get("robot", 0.0) + truth.radius.get(self.target, 0.0) + self.yield_m

    def _oncoming(self, me, p, truth) -> np.ndarray | None:
        """The target's way (a unit vector) if it comes at the robot (the class's text), else None."""
        speed = float(np.linalg.norm(self.way))
        if speed < self.ONCOMING_MPS:
            return None
        u = self.way / speed
        rel = me - p
        ahead, beside = float(rel @ u), abs(float(u[0] * rel[1] - u[1] * rel[0]))
        return u if 0.0 < ahead <= self.ONCOMING_M and beside < self._by_m(truth) else None

    def _room_for(self, me, p, line, truth) -> np.ndarray | None:
        """Where to move on to, along the target's way (`line`) and away from it, when it stands still within its
        release distance of the robot (its `_by_m`, RELEASE_M and ASIDE_MARGIN_M: a mover that gave way to the robot
        waits there until the robot is that far off, rtb/actors/yielding.py): far enough on to be out of it, and at
        least ROOM_M on. None while the target walks or stands farther off, or where there is no room to stand or no
        clear way there."""
        release, rel = self._by_m(truth) + RELEASE_M + self.ASIDE_MARGIN_M, me - p
        if float(np.linalg.norm(self.way)) >= self.STILL_MPS or float(np.linalg.norm(rel)) >= release:
            return None
        ahead = float(rel @ line)
        beside2 = float(rel @ rel) - ahead * ahead
        q = me + max(self.ROOM_M, math.sqrt(max(release * release - beside2, 0.0)) - ahead) * line
        r = truth.radius.get("robot", 0.0)
        return q if self._stands(q, r) and self.solids.clear(me, q, r) else None

    def _aside(self, me, p, line, truth) -> np.ndarray | None:
        """Where to step aside to from the target's way (`line`, from `p`), level with the robot (the class's text), or
        None where neither side has room."""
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
        """Along the graph toward the target's room, ending standoff_m short of the target."""
        was = self.phase if isinstance(self.phase, Routing) else None
        if was is None or t + 1e-9 >= was.replan_t:
            replan_t = t + self.REPLAN_S
            # on its way along a route it plans on from the spot it is heading for, not the spot nearest it: one
            # beside its way (the living-room rug's, between the hall door and the room's middle) would turn it back
            on_route = was is not None and len(self.path) > 1
            start = self.world.nearest_spot(self.path[0][:2]) if on_route else self.world.nearest_spot(me)
            path = [self.world.spot(n) for n in self.world.route(start, self.world.nearest_spot(p))]
            # the nearest spot is skipped when the robot is on the edge from it to the next one: off that edge (in a
            # doorway, beside a spot round a corner) it goes to the nearest spot first, so it does not cut the corner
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
                # The standoff point is in a wall or a piece of furniture (the dog at the bedroom's far end, seen from
                # its door: the point lies in the wall), or the way to it from the last spot is not clear. The route
                # ends at the last spot at least standoff_m from the target, and the robot closes in from the room: not
                # at the spot nearest the target, which may be where the person it follows walks.
                far = [i for i, q in enumerate(path) if float(np.linalg.norm(q[:2] - p)) >= self.standoff_m]
                path = path[:far[-1] + 1] if far else [np.array([*prev, 0.0])]
            path = [q for q in path if float(np.linalg.norm(q[:2] - me)) > self.LEAD_M] or path[-1:]
            if was is None or np.linalg.norm(path[-1][:2] - was.aim) > self.AIM_M or len(path) != was.planned:
                self.path = path
                was = Routing(path[-1][:2].copy(), len(path), replan_t, sent=False)
                self._phase_to(was)
            else:
                was = replace(was, replan_t=replan_t)
                self._phase_to(was)
        while len(self.path) > 1 and np.linalg.norm(self.path[0][:2] - me) < self.PASS_M:
            self.path.pop(0)
        if self.held_s < self.hold_max_s and self._blocked(truth):
            self.held_s += dt
            if was.sent:
                self._phase_to(replace(was, sent=False))
            return [{"verb": "hold"}]
        if not was.sent:
            self._phase_to(replace(was, sent=True))
            self.held_s = 0.0
            pts = [[float(q[0]), float(q[1])] for q in self.path]
            if self.z is not None:  # a flyer cruises at z and comes down to goal_z on the route's last leg
                pts = [[*q, float(self.z)] for q in pts]
                pts[-1][2] = float(self.goal_z if self.goal_z is not None else self.z)
            end = p - self.path[-1][:2]  # the route ends facing the target, should it wait there
            return [{"verb": "follow_path", "points": pts, "yaw": math.atan2(end[1], end[0])}]
        return []

    def _close(self, obs, dt, me, p, truth, inset) -> list[dict]:
        """In the target's room: close in to the standoff, back away inside it, or hold facing it."""
        d = p - me
        dist = float(np.linalg.norm(d))
        face = math.atan2(d[1], d[0]) if dist > 1e-6 else float(obs["pose"][3])
        z = self.goal_z if self.goal_z is not None else self.z
        far = dist > self.standoff_m + self.BAND_M
        was = self.phase
        closing = isinstance(was, Closing) and not obs.get("arrived") and dist > self.standoff_m + self.SETTLE_M
        if far or closing:
            aim = p - d / dist * self.standoff_m
            self.path = [np.array([*aim, 0.0])]  # the line ahead the holds look along
            if self.held_s < self.hold_max_s and self._blocked(truth):
                self.held_s += dt
                self._phase_to(IDLE)
                return [{"verb": "hold"}]
            if isinstance(was, Closing) and np.linalg.norm(aim - was.aim) <= self.AIM_M:
                return []
            self._phase_to(Closing(aim))
            self.held_s = 0.0
            return [self._point(aim, z, face)]
        backing = isinstance(was, Backing) and dist < self.standoff_m - 2 * self.SETTLE_M
        away = self._away(me, p, dist, inset) if dist < self.standoff_m - self.NEAR_M or backing else None
        if away is not None:  # moves off toward it, still facing the target (a body that walks sideways too)
            self._phase_to(BACKING)
            yaw = float(obs["pose"][3])
            v = (away - me) / max(float(np.linalg.norm(away - me)), 1e-9) * self.BACK_MPS
            cmd = {"verb": "move_by_speed", "vx": float(v[0] * math.cos(yaw) + v[1] * math.sin(yaw)),
                   "vy": float(-v[0] * math.sin(yaw) + v[1] * math.cos(yaw)),
                   "yaw_rate": float(np.clip(2.0 * wrap(face - yaw), -0.8, 0.8)), "ttl_s": self.BACK_TTL_S}
            if z is not None:
                cmd["vz"] = float(np.clip(z - float(truth.pos["robot"][2]), -0.3, 0.3))
            return [cmd]
        if not isinstance(was, Holding) or abs(wrap(face - was.facing)) > self.FACE_RAD:
            self._phase_to(Holding(face))
            return [self._point(me, z, face)]  # turn on the spot to face it (and come to its height)
        return []

    def _away(self, me, p, dist, inset) -> np.ndarray | None:
        """Where to back off to from a target too near: the point standoff_m from it straight away from it, or turned
        up to 90 degrees either way (along a corridor, say), the first one well inside the robot's room with the way to
        it too; None if there is none (it then holds)."""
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
    """Whether p is within `within` of the segment a-b, beside it rather than beyond either end."""
    d = b - a
    n = float(d @ d)
    if n < 1e-12:
        return False
    s = float((p - a) @ d) / n
    return 0.0 < s < 1.0 and float(np.linalg.norm(p - (a + s * d))) < within
