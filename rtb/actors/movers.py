"""Movers: people, pets, cars and objects that move along the world graph as time goes on.

A `Mover` composes a goal policy (where to head next), a walker (the path and the heading) and a yielder (watching
the robot and giving way to it); each part has its own module in this package. The same logic serves every engine.
MuJoCo writes `Mover.pos` into a mocap body each step.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ..core.case import MoverSpec
from ..core.rng import mover_rng
from ..core.world import WorldMap
from ..moves import no_move
from .goals import GoalPolicy
from .kinds import footprint
from .walking import Walker
from .yielding import REACTION_S, Yielder

CAR_LANE_OFFSET_M = 1.65  # right-hand lane shift from carriageway centre line for street traffic
CAR_STOP_GAP_M = 5.8      # centre-to-centre stop distance for a car directly ahead in the same lane
CAR_SLOW_GAP_M = 10.5     # begin smoothly decelerating below this following distance
CAR_CONFLICT_M = 5.0      # minimum safe centre-to-centre clearance during intersection/crossing turns


def _cars_obb_overlap(p1: np.ndarray, yaw1: float, p2: np.ndarray, yaw2: float,
                      hl: float = 2.05, hw: float = 0.96) -> bool:
    """Exact 2D Separating Axis Theorem check between two padded sedan footprints."""
    dx = float(p2[0] - p1[0])
    dy = float(p2[1] - p1[1])
    if dx * dx + dy * dy > (2.0 * (hl + hw)) ** 2:
        return False
    c1, s1 = math.cos(yaw1), math.sin(yaw1)
    c2, s2 = math.cos(yaw2), math.sin(yaw2)
    for ax, ay in ((c1, s1), (-s1, c1), (c2, s2), (-s2, c2)):
        proj = abs(dx * ax + dy * ay)
        r1 = hl * abs(c1 * ax + s1 * ay) + hw * abs(-s1 * ax + c1 * ay)
        r2 = hl * abs(c2 * ax + s2 * ay) + hw * abs(-s2 * ax + c2 * ay)
        if proj >= r1 + r2:
            return False
    return True


@dataclass(frozen=True)
class WaitingForRobot:
    """At its first spot until the solver's robot comes within its `waits_for_robot_m` (the case's word)."""


@dataclass(frozen=True, slots=True)
class SetOff:
    """On its way since `at`: its schedule's times and its dwells count from there."""

    at: float


MoverClock = WaitingForRobot | SetOff


def sets_off(apart_m: float, robot_radius: float, radius: float, waits_for_robot_m: float) -> bool:
    """Whether a mover that waits for the robot sets off for one whose middle is `apart_m` from its own:
    `waits_for_robot_m` is from surface to surface. The one owner of that: a waiting mover's clock asks it, and so
    does the scene rule, of where a robot starts and of each earlier task's way (`scene.plan`)."""
    return apart_m - robot_radius - radius <= waits_for_robot_m


_NEXT: dict[type, frozenset[type]] = {WaitingForRobot: frozenset({SetOff}), SetOff: frozenset()}


class Mover:
    """One mover: its goal policy, walker and yielder (the module's text), and its own clock (`clock`): `SetOff` at 0
    from the start, or first `WaitingForRobot` for a mover that waits for the solver, until the robot comes within its
    `waits_for_robot_m`. `_to` makes the clock's one move, against `_NEXT`."""

    def __init__(self, spec: MoverSpec, world: WorldMap, rng: np.random.Generator, aside_m: float = 0.6,
                 physics: str = "basic"):
        self.spec = spec.picked(rng)  # the seed's choices among listed spots, drawn from this mover's own generator
        self.name, self.kind = spec.name, spec.kind
        self.radius = footprint(spec.kind, spec.radius)
        self._world = world
        self._evade_cooldown_t: float = -1.0
        first = self.spec.first_spot()
        self.walker = Walker(world, first, road_only=(spec.kind == "car"))
        self.goals = GoalPolicy(self.spec, rng, first)  # draws the first dwell after those choices
        # physics calibrated's yielding (yielding.py): a person's reaction time, none for another kind, and a yield whose
        # patience runs to its end
        calibrated = physics == "calibrated"
        self.yielder = Yielder(spec.yield_m, spec.speed, self.radius, aside_m,
                               REACTION_S if calibrated and spec.kind == "person" else 0.0, patient=calibrated)
        self.clock: MoverClock = WaitingForRobot() if spec.waits_for_robot_m > 0 else SetOff(0.0)
        # Right-hand lane keeping & smooth corner steering for road vehicles (`kind == "car"`)
        self._lane_offset = np.zeros(3, dtype=float)
        self._smooth_yaw: float | None = None
        self._traffic_wait_s: float = 0.0
        self._last_speed: float = 0.0

    @property
    def pos(self) -> np.ndarray:
        return self.walker.track + self.yielder.offset + self._lane_offset

    @property
    def track(self) -> np.ndarray:
        return self.walker.track

    @property
    def yaw(self) -> float:
        return self._smooth_yaw if (self.kind == "car" and self._smooth_yaw is not None) else self.walker.yaw

    @property
    def yielding(self) -> bool:
        return self.yielder.yielding

    @property
    def goal(self) -> str | None:
        return self.goals.goal

    @property
    def waiting(self) -> bool:
        """Still at its start, waiting for the robot to come up (`waits_for_robot_m`)."""
        return isinstance(self.clock, WaitingForRobot)

    def _to(self, new: MoverClock) -> None:
        if type(new) not in _NEXT[type(self.clock)]:
            raise no_move(f"mover {self.name}'s clock", self.clock, new)
        self.clock = new

    def _car_heading_hint(self) -> float:
        """Heading toward the next path waypoint (or current yaw when paused)."""
        if self.walker.path:
            d = self.walker.path[0][:2] - self.walker.track[:2]
            if float(np.linalg.norm(d)) > 1e-6:
                return math.atan2(float(d[1]), float(d[0]))
        return self.walker.yaw

    def _traffic_scale(self, self_idx: int, others: Sequence[tuple[int, "Mover"]], desired_speed: float) -> float:
        """Compute deterministic `[0, 1]` speed throttle so street vehicles never collide or clip at junctions."""
        if self.kind != "car" or not others:
            return 1.0
        yaw_ref = self._car_heading_hint()
        fwd = np.array([math.cos(yaw_ref), math.sin(yaw_ref)], dtype=float)
        right = np.array([math.sin(yaw_ref), -math.cos(yaw_ref)], dtype=float)
        my_pos = self.pos[:2]
        scale = 1.0

        for oid, other in others:
            if oid == self_idx or other.kind != "car":
                continue
            opos = other.pos[:2]
            dv = opos - my_pos
            dist = float(np.linalg.norm(dv))
            if dist > CAR_SLOW_GAP_M + 4.0:
                continue

            long_d = float(np.dot(dv, fwd))
            lat_d = abs(float(np.dot(dv, right)))
            oyaw = other._car_heading_hint()
            ofwd = np.array([math.cos(oyaw), math.sin(oyaw)], dtype=float)
            oright = np.array([math.sin(oyaw), -math.cos(oyaw)], dtype=float)
            heading_dot = float(np.dot(fwd, ofwd))
            same_dir = heading_dot > 0.45
            opposite_dir = heading_dot < -0.45

            # Opposing cars cleanly in opposite lanes (lateral gap > 2.35 m) pass freely without braking!
            if opposite_dir and lat_d >= 2.35:
                continue

            # 1. Same-lane following distance (brakes smoothly before rear-ending a slower car ahead)
            if long_d > 0.2 and lat_d < 2.25 and same_dir:
                if long_d <= CAR_STOP_GAP_M:
                    return 0.0
                if long_d < CAR_SLOW_GAP_M:
                    scale = min(scale, (long_d - CAR_STOP_GAP_M) / (CAR_SLOW_GAP_M - CAR_STOP_GAP_M))

            # 2. Exact OBB lookahead for intersections, turns & lane merges (never blocks clean opposite-lane passes)
            my_v = max(desired_speed, 0.5)
            o_v = max(other._last_speed, 0.0)
            conflict = False
            for horizon in (0.0, 0.20, 0.50, 0.85, 1.25):
                pm = my_pos + fwd * (my_v * horizon)
                po = opos + ofwd * (o_v * horizon)
                if _cars_obb_overlap(pm, self.yaw, po, other.yaw, hl=2.35, hw=1.08):
                    conflict = True
                    break

            if conflict:
                # Never drive into another car if advancing immediately overlaps its padded footprint
                if _cars_obb_overlap(my_pos + fwd * (my_v * 0.25), self.yaw, opos, other.yaw, hl=2.15, hw=1.00):
                    return 0.0
                # Deterministic right-of-way: car with the other further ahead yields; tie-break by index
                other_long_to_me = float(np.dot(my_pos - opos, ofwd))
                if long_d > other_long_to_me + 0.4:
                    scale = 0.0
                elif abs(long_d - other_long_to_me) <= 0.4 and self_idx > oid:
                    if self._traffic_wait_s < 2.5:
                        scale = 0.0
        return float(max(0.0, min(1.0, scale)))

    def _update_car_lane(self, dt: float, self_idx: int = -1,
                         others: Sequence[tuple[int, "Mover"]] = ()) -> None:
        if self.kind != "car":
            return
        yaw_ref = self._car_heading_hint()
        target_off = np.array([math.sin(yaw_ref) * CAR_LANE_OFFSET_M, -math.cos(yaw_ref) * CAR_LANE_OFFSET_M, 0.0])
        if self._smooth_yaw is None:
            self._lane_offset = target_off
            self._smooth_yaw = yaw_ref
            return
        alpha_lane = 1.0 - math.exp(-dt / 0.42) if dt > 0 else 1.0
        delta_off = alpha_lane * (target_off - self._lane_offset)
        # Rate-limit corner lane shift (<= 2.0 m/s lateral) so cars curve smoothly instead of teleporting 9.6 m/s sideways!
        if dt > 0:
            max_shift = 2.0 * dt
            dnorm = float(np.linalg.norm(delta_off))
            if dnorm > max_shift > 0.0:
                delta_off = delta_off * (max_shift / dnorm)
        cand_off = self._lane_offset + delta_off
        diff = math.atan2(math.sin(yaw_ref - self._smooth_yaw), math.cos(yaw_ref - self._smooth_yaw))
        alpha_yaw = 1.0 - math.exp(-dt / 0.24) if dt > 0 else 1.0
        cand_yaw = math.atan2(math.sin(self._smooth_yaw + alpha_yaw * diff),
                              math.cos(self._smooth_yaw + alpha_yaw * diff))
        # Hold lane-change sweep briefly if shifting laterally across a junction would clip a passing car
        if others:
            cand_pos = self.walker.track + self.yielder.offset + cand_off
            for oid, other in others:
                if oid != self_idx and other.kind == "car":
                    if _cars_obb_overlap(cand_pos, cand_yaw, other.pos, other.yaw, hl=2.10, hw=0.98):
                        return
        self._lane_offset = cand_off
        self._smooth_yaw = cand_yaw

    def step(
        self,
        t: float,
        dt: float,
        robots: Sequence[tuple[np.ndarray, float]] = (),
        *,
        self_idx: int = 0,
        other_movers: Sequence[tuple[int, "Mover"]] = (),
    ) -> None:
        """Advance one step. `robots`: each robot's (xy, footprint radius), the solver's first. A mover waits for the
        solver (`waits_for_robot_m`) and gives way to whichever robot is nearest."""
        robot = robots[0] if robots else None
        if isinstance(self.clock, WaitingForRobot):
            if robot is None or not self._robot_is_up(*robot):
                return
            self._to(SetOff(t))
        own = t - self.clock.at  # the schedule's times and the dwells count from when it set off
        evading = False
        if self.spec.evade_m > 0.0 and robot is not None:
            rxy = np.asarray(robot[0], dtype=float)[:2]
            dist_xy = float(np.linalg.norm(rxy - self.walker.track[:2]))
            if dist_xy <= self.spec.evade_m:
                evading = True
                # Cancel any idle dwell and dynamically re-route away from the pursuer along the world graph
                self.goals.idle_until = 0.0
                if (not self.walker.path or t >= self._evade_cooldown_t) and self.spec.wander:
                    # Prefer wander spots further from pursuer and not right on top of current location
                    cur = self.walker.track[:2]
                    cands = [s for s in self.spec.wander if s in self._world.spots and s != self.goals.goal]
                    if not cands:
                        cands = [s for s in self.spec.wander if s in self._world.spots]
                    if cands:
                        # Score each candidate by distance from pursuer + small seeded noise so routes vary by seed
                        scored = []
                        for sp in cands:
                            sxy = self._world.spots[sp][:2]
                            away = float(np.linalg.norm(sxy - rxy))
                            step_d = float(np.linalg.norm(sxy - cur))
                            jitter = float(self.goals.rng.uniform(0.0, 2.5))
                            scored.append((away + 0.15 * step_d + jitter, sp))
                        scored.sort(key=lambda item: item[0], reverse=True)
                        best_spot = scored[0][1]
                        self.goals.goal = best_spot
                        self.walker.head_to(best_spot)
                        self._evade_cooldown_t = t + 3.0

        if not evading:
            for spot in self.goals.scheduled(own):
                self.walker.head_to(spot)
            if not self.walker.path:
                spot = self.goals.wander(own)
                if spot is not None:
                    self.walker.head_to(spot)

        speed = (
            float(self.spec.evade_speed if self.spec.evade_speed is not None else self.spec.speed * 1.6)
            if evading
            else float(self.spec.speed)
        )
        t_scale = self._traffic_scale(self_idx, other_movers, speed)
        if t_scale <= 1e-3:
            self._traffic_wait_s += dt
        else:
            self._traffic_wait_s = 0.0
        eff_speed = speed * t_scale
        self._last_speed = eff_speed
        if self.yielder.step(t, dt, self.walker.track, robots):
            if eff_speed > 1e-6 and self.walker.walk(eff_speed, dt, self._may_move):
                self.goals.finished_path(own)
        self._update_car_lane(dt, self_idx=self_idx, others=other_movers)

    def _robot_is_up(self, robot_xy, robot_radius: float) -> bool:
        apart = float(np.linalg.norm(np.asarray(robot_xy, dtype=float)[:2] - self.walker.track[:2]))
        return sets_off(apart, robot_radius, self.radius, self.spec.waits_for_robot_m)

    def _may_move(self, new_track: np.ndarray) -> bool:
        return self.yielder.allows_move(self.walker.track, new_track)


class MoverSet:
    """The case's movers, each on a generator of its own keyed by its place in the case. `physics`: the case's, which
    says how they give way to a robot (yielding.py); where they go of themselves is the same under each."""

    def __init__(self, specs: list[MoverSpec], world: WorldMap, seed: int, physics: str = "basic"):
        self.movers = [Mover(s, world, mover_rng(seed, i), physics=physics)
                       for i, s in enumerate(specs)]
        # Initialize car lanes at t=0 so cars start cleanly in their right-hand traffic lane
        for m in self.movers:
            if m.kind == "car":
                m._update_car_lane(0.0)

    def __iter__(self):
        return iter(self.movers)

    def step(self, t: float, dt: float, robots: Sequence[tuple[np.ndarray, float]] = ()) -> None:
        indexed = list(enumerate(self.movers))
        for i, m in indexed:
            m.step(t, dt, robots, self_idx=i, other_movers=indexed)

    def positions(self) -> dict[str, np.ndarray]:
        return {m.name: m.pos for m in self.movers}

    def radii(self) -> dict[str, float]:
        return {m.name: m.radius for m in self.movers}
