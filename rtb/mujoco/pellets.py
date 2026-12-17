"""Pellets in flight, and the pushes they give: the world's side of a robot's shot. A robot fires (`Robot.fired`: the Crazyflie's launcher deck, rtb/robots/crazyflie/kit.py); the plant hands each
shot here and steps the pellets with its physics.

- **The pellet is a point, not a MuJoCo body:** at 120 m/s it moves 12 cm in a 1 ms step, four times a drone's
  height, and a body would pass through what it should hit. Each step it flies with gravity and quadratic drag (the
  drag's step is exact for a speed-squared law: v / (1 + k |v| dt)), and a ray is cast along that step's path
  (`mj_ray`, as the Crazyflie's rangers cast theirs). It stops at the first thing it meets, with no bounce: a solid
  geom of the world, a mover or another robot (a geom that collides with nothing is passed through, and so are the
  shooter's own), the worlds' invisible ceiling, or another robot's hit sphere. A pellet still flying after MAX_FLIGHT_S is an
  error: every world has a floor.
- **The pushes are applied forces,** through `xfrc_applied` for one physics step: the shot's recoil on the shooter's
  body, along the barrel's line, and at a stop the pellet's momentum on the body it struck, if that body moves: where
  it struck a geom, at that point; where it reached a robot's hit sphere, which is air, through the robot's centre of mass. Pushed at the sphere's edge, up to 6.85 cm from the body's
  centre, a 45 m/s pellet's 8.6 mN s turned a hovering Crazyflie hit 5.7 cm off its line about its yaw (about
  17 rad/s, computed) and brought it down 34 cm in 0.9 s (measured, tests/test_versus_launcher.py's match, seed 0):
  a lever the BB never had, since it struck air. Through the centre it moved the drone 5 cm back and 1 cm down.
- **What it struck,** by entity (the plant's contact names: robots, movers, loose objects), is kept for the shooter
  in `struck` until the plant clears it, as the plant's contacts are; the referee reads it in the shooter's facts.
- **What is drawn** (`drawn`): each shot's streak, a straight line from the muzzle to where its pellet is or stopped,
  for TRAIL_S after the shot, and a mark where it stopped, for TRAIL_S after it stopped. The cameras draw them and the run's record keeps them with the poses, each pellet with its shooter and
  what it stopped on too (`flying`). In the shooter's own camera
  (`own`) a streak starts OWN_CLEAR_M past the muzzle: drawn from the muzzle, the tube's first centimetres, 4 cm in
  front of the lens, are a bright ring some 280 px across round the aim point for the whole second; from 1 m on its
  bright part is 1 x 3 px on the aim point.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

G = np.array([0.0, 0.0, -9.81])
MAX_FLIGHT_S = 10.0
TRAIL_S = 1.0  # how long a streak and a mark are drawn
STREAK_WIDTH_M = 0.045  # the streak's width as drawn
MARK_DIAMETER_M = 0.10  # the mark's
OWN_CLEAR_M = 1.0  # the first metre of a shot is left out of its own shooter's camera
PASS_M = 1e-4  # a ray that met a geom the pellet passes through starts again this far beyond it


@dataclass(frozen=True)
class Pellet:
    """What leaves the barrel, in the world frame."""
    muzzle: np.ndarray  # m
    velocity: np.ndarray  # m/s, the shooter's own velocity included
    mass_kg: float
    drag_per_m: float  # k, of the deceleration k |v| v


@dataclass(frozen=True)
class Shot:
    """A shot as the shooter's robot fires it: the recoil on its body, an impulse (N s, world) along the barrel's line
    through `point`, and the pellet, or None for a dose of gas with no pellet."""
    point: np.ndarray
    recoil: np.ndarray
    pellet: Pellet | None


@dataclass(frozen=True)
class Target:
    """A robot as a pellet meets it: its root body, every body of its own (which its own pellets pass through), and
    the radius of its hit sphere about the root's origin."""
    root: int
    bodies: frozenset[int]
    radius: float


@dataclass
class Flight:
    shooter: str
    t0: float
    start: np.ndarray
    pos: np.ndarray
    vel: np.ndarray
    mass_kg: float
    k: float
    stopped_t: float | None = None
    struck: str | None = None  # the entity it stopped on, if any


@dataclass
class Pellets:
    """The pellets of one episode's robots (see the module's text). `targets`: each robot by entity; `geom_entity`:
    each geom's index in `names`, -1 for none (the plant's contacts' map)."""
    model: mujoco.MjModel
    data: mujoco.MjData
    targets: dict[str, Target]
    geom_entity: np.ndarray
    names: list[str]
    flights: list[Flight] = field(default_factory=list)
    struck: dict[str, set[str]] = field(default_factory=dict)  # by shooter, until the plant clears it
    _pending: list[tuple[int, np.ndarray]] = field(default_factory=list)  # (body, wrench) for the next physics step
    _applied: list[tuple[int, np.ndarray]] = field(default_factory=list)

    def __post_init__(self):
        m = self.model
        self.solid = (m.geom_contype != 0) | (m.geom_conaffinity != 0)
        self.ceiling = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "ceiling")  # -1: an open sky
        self._geom = np.array([-1], dtype=np.int32)

    # ---------------------------------------------------------------- shots in
    def fire(self, shooter: str, shot: Shot, t: float) -> None:
        """A shot at time t: its recoil on the shooter at the next physics step, and its pellet in flight from then."""
        self._push(self.targets[shooter].root, shot.point, shot.recoil)
        p = shot.pellet
        if p is not None:
            self.flights.append(Flight(shooter, t, p.muzzle.copy(), p.muzzle.copy(), p.velocity.copy(), p.mass_kg,
                                       p.drag_per_m))

    def _push(self, body: int, point: np.ndarray, impulse: np.ndarray) -> None:
        """An impulse at a point, as a force and a torque about the body's centre of mass over one physics step."""
        force = impulse / self.model.opt.timestep
        torque = np.cross(point - self.data.xipos[body], force)
        self._pending.append((body, np.concatenate((force, torque))))

    # ---------------------------------------------------------------- around each physics step
    def apply(self) -> None:
        """Before a physics step: this step's pushes, added to whatever else is applied."""
        for body, wrench in self._pending:
            self.data.xfrc_applied[body] += wrench
        self._applied, self._pending = self._pending, []

    def release(self) -> None:
        """After it: the pushes taken off again."""
        for body, wrench in self._applied:
            self.data.xfrc_applied[body] -= wrench
        self._applied = []

    def fly(self, t: float, dt: float) -> None:
        """Every pellet in flight over the step that ended at t."""
        for f in self.flights:
            if f.stopped_t is not None:
                continue
            if t - f.t0 > MAX_FLIGHT_S:
                raise RuntimeError(f"{f.shooter}'s pellet fired at {f.t0:.3f} s has flown {MAX_FLIGHT_S} s without "
                                   f"meeting anything, last at {f.pos.round(3).tolist()}")
            v = f.vel / (1.0 + f.k * float(np.linalg.norm(f.vel)) * dt) + G * dt
            step = v * dt
            hit = self._first_met(f, step)
            if hit is None:
                f.pos, f.vel = f.pos + step, v
                continue
            s, entity, body, sphere = hit
            f.pos, f.vel, f.stopped_t, f.struck = f.pos + s * step, v, t, entity
            if entity is not None:
                self.struck.setdefault(f.shooter, set()).add(entity)
            if body is not None and self.model.body_weldid[body] != 0:  # it moves: the pellet's momentum pushes it
                # on a hit sphere, which is air, through the body's centre of mass; on a geom, where it struck
                self._push(body, self.data.xipos[body] if sphere else f.pos, f.mass_kg * v)
        self.flights = [f for f in self.flights if f.stopped_t is None or t - f.stopped_t < TRAIL_S]

    def _first_met(self, f: Flight, step: np.ndarray) -> tuple[float, str | None, int | None, bool] | None:
        """(the share of `step` at which the pellet stops, the entity it struck or None, the body it struck or None,
        whether that was a robot's hit sphere), or None: it meets nothing in this step."""
        best = self._geom_met(f, step)
        if self.ceiling >= 0:
            zc = float(self.data.geom_xpos[self.ceiling][2] - self.model.geom_size[self.ceiling][2])
            if step[2] > 0.0 and f.pos[2] < zc <= f.pos[2] + step[2]:
                s = (zc - f.pos[2]) / step[2]
                if best is None or s < best[0]:
                    best = (s, None, None, False)
        for entity, target in self.targets.items():
            if entity == f.shooter:
                continue
            s = _sphere(f.pos, step, self.data.xpos[target.root], target.radius)
            if s is not None and (best is None or s < best[0]):
                best = (s, entity, target.root, True)
        return best

    def _geom_met(self, f: Flight, step: np.ndarray) -> tuple[float, str | None, int, bool] | None:
        own = self.targets[f.shooter].bodies
        at, length = 0.0, float(np.linalg.norm(step))
        while True:
            origin = f.pos + at * step
            x = mujoco.mj_ray(self.model, self.data, origin, step, None, 1, -1, self._geom)
            if x < 0.0 or at + x > 1.0:
                return None
            g = int(self._geom[0])
            body = int(self.model.geom_bodyid[g])
            if self.solid[g] and body not in own:
                e = int(self.geom_entity[g])
                return at + x, (self.names[e] if e >= 0 else None), body, False
            at += x + PASS_M / length

    # ---------------------------------------------------------------- what is drawn
    def drawn(self, t: float, own: str | None = None) -> dict[str, list[list[float]]]:
        """The streaks ([x0, y0, z0, x1, y1, z1], the muzzle to the pellet) and marks ([x, y, z]) drawn at time t; for
        robot `own`'s camera, its own shots' streaks start OWN_CLEAR_M past the muzzle (none before the pellet is
        there)."""
        streaks = []
        for f in self.flights:
            if not f.t0 <= t < f.t0 + TRAIL_S:
                continue
            start = f.start
            if f.shooter == own:
                v = f.pos - f.start
                n = float(np.linalg.norm(v))
                if n <= OWN_CLEAR_M:
                    continue
                start = f.start + v * (OWN_CLEAR_M / n)
            streaks.append([*start, *f.pos])
        marks = [list(f.pos) for f in self.flights
                 if f.stopped_t is not None and f.stopped_t <= t < f.stopped_t + TRAIL_S]
        return {"streaks": [[round(float(v), 3) for v in s] for s in streaks],
                "marks": [[round(float(v), 3) for v in m] for m in marks]}

    def flying(self) -> list[list]:
        """Each pellet still kept (in flight, or stopped under TRAIL_S ago), for the run's record: [shooter, fired at,
        muzzle x, y, z, now x, y, z, stopped at or None, the entity it stopped on or None]."""
        return [[f.shooter, round(f.t0, 3), *(round(float(v), 3) for v in f.start), *(round(float(v), 3) for v in f.pos),
                 None if f.stopped_t is None else round(f.stopped_t, 3), f.struck] for f in self.flights]


def _sphere(p: np.ndarray, step: np.ndarray, centre: np.ndarray, radius: float) -> float | None:
    """The share of `step` from `p` at which the segment enters the sphere, or None if it does not within the step (a
    start inside the sphere enters at 0)."""
    d = p - centre
    a = float(step @ step)
    b = float(d @ step)
    c = float(d @ d) - radius * radius
    if c <= 0.0:
        return 0.0
    disc = b * b - a * c
    if disc < 0.0 or a == 0.0:
        return None
    s = (-b - disc ** 0.5) / a
    return s if 0.0 <= s <= 1.0 else None
