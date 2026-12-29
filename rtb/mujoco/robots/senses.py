"""An imported robot's sensors, one class for each `kind` its traits give (`SENSES`), each with its own rate and a real
one's errors. Nobody is ever given more than their readings.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

from ...core.odometry import DeadReckoning, MotionError
from ..geoms import GLASS_ALPHA, colours
from .base import link_motion

M_PER_DEG = 111320.0
AHEAD = "front"
RING = [{"name": AHEAD, "yaw_deg": 0}, {"name": "front_left", "yaw_deg": 38}, {"name": "front_right", "yaw_deg": -38},
        {"name": "left", "yaw_deg": 90}, {"name": "right", "yaw_deg": -90}, {"name": "rear", "yaw_deg": 180}]


@dataclass(frozen=True, slots=True)
class SensorSample:
    t: float
    value: Any


def rounded(values, digits: int = 5) -> list[float]:
    return [round(float(v), digits) for v in values]


class Rays:
    """How far the first solid thing is each way from a point: glass and the robot itself are looked through."""

    def __init__(self, robot):
        m = robot.model
        self.solid = (colours(m)[:, 3] >= GLASS_ALPHA) & ~np.isin(m.geom_bodyid, list(robot.view.bodies))
        self.root = robot.view.root

    def __call__(self, model, data, origin, ways, far: float) -> np.ndarray:
        """Metres for each way (unit vectors, one a row); inf where there is nothing within `far`."""
        n = len(ways)
        geom, dist, ways = np.empty(n, np.int32), np.empty(n), np.ascontiguousarray(ways, dtype=float)
        mujoco.mj_multiRay(model, data, origin, ways.ravel(), None, True, self.root, geom, dist, None, n, far)
        dist[geom < 0] = np.inf
        one = np.empty(1, np.int32)
        for i in np.flatnonzero((geom >= 0) & ~self.solid[geom]):
            while dist[i] < far:
                on = dist[i] + 1e-4
                step = mujoco.mj_ray(model, data, origin + ways[i] * on, ways[i], None, True, self.root, one)
                dist[i] = on + step if step >= 0 else np.inf
                if step >= 0 and self.solid[one[0]]:
                    break
        return np.where(dist <= far, dist, np.inf)


def around(yaw, pitch=0.0) -> np.ndarray:
    """Unit vectors this far round to the left from ahead, and this far up (radians)."""
    return np.stack(np.broadcast_arrays(np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), np.sin(pitch)), axis=-1)


class Sense:
    name = "?"  # what its reading is called
    hz = 10.0  # its rate, where the robot's traits give none
    at = (0.0, 0.0, 0.0)  # where it sits on its body

    def __init__(self, robot, cfg: dict, rng):
        self.cfg, self.rng = cfg, rng
        self.hz, self.last = float(cfg.get("hz", self.hz)), None  # when it last took one, None at first and in a world put back
        self.body = robot.model.body(robot.prefix + cfg["body"]).id if cfg.get("body") else robot.view.root

    def since(self, t: float) -> float:
        """Seconds since the last reading, 0 where there is none or the clock was put back, as after a boot."""
        last, self.last = self.last, t
        return 0.0 if last is None else max(0.0, t - last)

    def take(self, robot, t: float) -> Any:
        raise NotImplementedError


class Fusion:
    """The orientation (w, x, y, z) that an IMU's chip makes of its own readings, for every robot. Gravity shows it which
    way is down, within `tilt` (rad). Only a `compass` shows it which way it faces, within that many rad. Without one it
    adds up its gyroscope's turns from power-on, each `TURNS_OFF` off, and creeps by `drift` (rad/s) more. Each error is a
    standard deviation, drawn once."""

    TURNS_OFF = 0.003  # a gyroscope's sensitivity tolerance: ST's for the LSM6DSV16X (DS13510, G_So%)

    def __init__(self, rng, drift: float, tilt: float = 0.0, compass: float | None = None):
        self.scale, self.drift, *self.tilt = (float(z) for z in rng.standard_normal(4) * (self.TURNS_OFF, drift, tilt, tilt))
        self.north = None if compass is None else float(rng.normal(0, compass))
        self.restart()

    def restart(self) -> None:
        """It counts its heading from the next reading."""
        self.last = None

    def __call__(self, xmat, t: float) -> np.ndarray:
        yaw = math.atan2(xmat[3], xmat[0])
        then, was = self.last or (t, yaw)
        if self.last is None:
            self.off = -yaw
        self.last = t, yaw
        self.off += self.scale * math.remainder(yaw - was, math.tau) + self.drift * max(0.0, t - then)
        half, seen = (self.off if self.north is None else self.north) / 2, np.empty(4)
        mujoco.mju_mat2Quat(seen, xmat)
        mujoco.mju_mulQuat(seen, np.array([math.cos(half), 0.0, 0.0, math.sin(half)]), seen.copy())
        mujoco.mju_mulQuat(seen, seen.copy(), np.array([1.0, self.tilt[0] / 2, self.tilt[1] / 2, 0.0]))
        return seen / np.linalg.norm(seen)


class Imu(Sense):
    """Angular velocity and specific force, with a zero that wanders, and the attitude its chip makes of them. A flyer has
    a compass too."""

    name, hz = "imu", 100.0
    DRIFT, COMPASS = math.radians(0.5) / 60, math.radians(2.0)  # rad/s and rad: a BNO08x's (rtb/kits/bno08x.py)

    def __init__(self, robot, cfg, rng):
        super().__init__(robot, cfg, rng)
        self.gyro_zero, self.accel_zero = rng.normal(0, 0.0015, 3), rng.normal(0, 0.015, 3)
        self.fusion = Fusion(rng, self.DRIFT, compass=self.COMPASS if robot.drive.flies else None)

    def take(self, robot, t):
        d, dt = robot.sensor_geometry.motion_at(robot.model, robot.data), self.since(t)
        rate, force = link_motion(robot.model, d, self.body)
        wander = math.hypot(robot.gyro_walk, robot.imu_bias_drift) * math.sqrt(dt)
        self.gyro_zero = np.clip(self.gyro_zero + self.rng.normal(0, wander, 3), -0.02, 0.02)
        off, seen = np.array([1.0, *(0.5 * self.rng.normal(0, [0.0025, 0.0025, 0.003]))]), np.empty(4)
        mujoco.mju_mulQuat(seen, self.fusion(d.xmat[self.body], t), off / np.linalg.norm(off))
        return {"orientation_xyzw": rounded(seen[[1, 2, 3, 0]]),
                "angular_velocity": rounded(rate + self.gyro_zero + self.rng.normal(0, 0.003, 3)),
                "linear_acceleration": rounded(np.clip(force, -60, 60) + self.accel_zero + self.rng.normal(0, 0.03, 3), 4)}


class Gps(Sense):
    """A satellite receiver. In a canyon the buildings over it make it worse. It has no fix in a denied region or under
    a roof."""

    name, hz = "gps", 5.0
    # metres it is off, how fast that drifts (m per root second), HDOP, and how often a fix jumps
    MODES = {"rtk": (0.05, 0.0, 0.6, 0.0), "field": (0.55, 0.015, 1.4, 0.0), "urban_canyon": (1.6, 0.06, 3.2, 0.05)}

    def __init__(self, robot, cfg, rng):
        super().__init__(robot, cfg, rng)
        self.mode = cfg.get("mode", "field")
        self.off, *self.rest = (float(cfg.get(key, value)) for key, value in
                                zip(("sigma_m", "drift_mps", "hdop", "multipath_prob"), self.MODES[self.mode]))
        self.denied = [robot.world.region(name) for name in cfg.get("denied_regions") or ()]
        self.origin = tuple(float(cfg.get(f"origin_{key}", value)) for key, value in (("lat", 39.1031), ("lon", -84.5120), ("alt", 150.0)))
        self.drift = np.zeros(2)

    def take(self, robot, t):
        here, off, (wander, hdop, jumps), dt = robot.view.pos(), self.off, self.rest, self.since(t)
        denied = any(region.contains(here) for region in self.denied)
        if not denied and self.cfg.get("sky_occlusion", self.mode == "urban_canyon"):
            sky = np.vstack([around(np.arange(6) * math.tau / 6, math.radians(38)), [[0, 0, 1]]])
            far = robot.rays(robot.model, robot.sensor_geometry.at(robot.model, robot.data), here + [0, 0, 0.25], sky, 35.0)
            hidden = int(np.isfinite(far[:6]).sum())
            hdop, off, jumps = hdop * (1 + 0.35 * hidden), off * (1 + 0.25 * hidden), min(0.45, jumps + 0.04 * hidden) if hidden else jumps
            denied = hidden == 6 and far[6] < 15
        fix = {"status": -1 if denied else 0, "denied": denied, "mode": self.mode, "sigma_m": round(off, 3)}
        if denied:
            return {**fix, "lat": math.nan, "lon": math.nan, "alt": math.nan, "enu_m": None, "hdop": 99.9}
        most = 3.5 * max(off, 0.5)
        self.drift = np.clip(math.exp(-dt / 40) * self.drift + self.rng.normal(0, wander * math.sqrt(dt), 2), -most, most)
        error = self.rng.normal(0, [off, off, 1.4 * off])
        error[:2] += self.drift + (self.rng.normal(0, 2.2 * off, 2) if self.rng.random() < jumps else 0.0)
        (x, y, z), (lat, lon, alt) = here + error, self.origin
        return {**fix, "lat": round(lat + y / M_PER_DEG, 8), "lon": round(lon + x / (M_PER_DEG * math.cos(math.radians(lat))), 8),
                "alt": round(alt + z, 3), "enu_m": rounded((x, y, z), 4), "hdop": round(hdop, 2)}


class Ranges(Sense):
    """Ultrasonic or infrared range sensors round the body (`beams`), each with the nearest thing in its cone."""

    name, hz = "proximity", 15.0

    def __init__(self, robot, cfg, rng):
        super().__init__(robot, cfg, rng)
        get = lambda key, value: float(cfg.get(key, value))
        self.near, self.far, self.cone, self.noise = get("min_range_m", 0.03), get("max_range_m", 2.5), math.radians(get("fov_deg", 16)), get("noise_std", 0.01)
        self.beams = cfg.get("beams") or RING
        self.at = np.array([0, 0, get("z_offset_m", max(0.06, robot.half_height * 0.45))])
        self.out = get("mount_radius_m", max(0.03, robot.radius * 0.45))  # how far out from the middle they sit
        turns = [[math.radians(b.get("yaw_deg", 0)) + by * 0.45 * self.cone for by in (-1, 0, 1)] for b in self.beams]
        self.ways = around(np.array(turns), np.radians([[b.get("pitch_deg", 0)] for b in self.beams])).reshape(-1, 3)

    def take(self, robot, t):
        d = robot.sensor_geometry.at(robot.model, robot.data)
        turned = d.xmat[robot.view.root].reshape(3, 3)
        far = robot.rays(robot.model, d, d.xpos[robot.view.root] + turned @ self.at, self.ways @ turned.T, self.far + self.out) - self.out
        noise = self.rng.normal(0, self.noise, len(self.beams))
        return [{"name": beam.get("name", "range"), "range_m": round(min(max(near + by, self.near), self.far), 4), "min_range_m": self.near,
                 "max_range_m": self.far, "fov_rad": round(self.cone, 4), "hit": bool(np.isfinite(near))}
                for beam, near, by in zip(self.beams, far.reshape(-1, 3).min(axis=1), noise)]


class Bumper(Sense):
    """Which side of the body something pushes on. What it stands on does not count."""

    name, hz = "bumper", 20.0

    def take(self, robot, t):
        d, root, sides = robot.data, robot.view.root, dict.fromkeys(("front_left", "front_center", "front_right", "rear"), False)
        for contact in robot.touching(robot.view.bodies):
            if abs(contact.frame[0, 2]) > 0.6:
                continue
            x, y, _ = d.xmat[root].reshape(3, 3).T @ (contact.pos - d.xpos[root])
            way = math.degrees(math.atan2(y, x))
            sides["front_center" if abs(way) <= 25 else "rear" if abs(way) > 105 else "front_left" if way > 0 else "front_right"] = True
        return {**sides, "any": any(sides.values())}


class Wrist(Sense):
    """The force and torque between the body it is on, with all it carries, and the world, in that body's own axes."""

    name, hz = "force_torque", 50.0

    def __init__(self, robot, cfg, rng):
        super().__init__(robot, cfg, rng)
        if not cfg.get("body") and robot.arms:
            self.body = next(iter(robot.arms.values())).body
        parent = robot.model.body_parentid
        self.beyond = {self.body}  # it and everything down the arm from it
        for body in sorted(robot.view.bodies):
            if parent[body] in self.beyond:
                self.beyond.add(body)

    def take(self, robot, t):
        d, total, one = robot.data, np.zeros(6), np.empty(6)
        for contact in robot.touching(self.beyond):
            mujoco.mj_contactForce(robot.model, d, contact.id, one)
            force, twist = contact.frame.T @ one[:3], contact.frame.T @ one[3:]
            total += contact.sign * np.concatenate([force, twist + np.cross(contact.pos - d.xpos[self.body], force)])
        turned = d.xmat[self.body].reshape(3, 3)
        force = turned.T @ total[:3] + self.rng.normal(0, self.cfg.get("force_noise_n", 0.06), 3)
        return {"force": rounded(force, 4), "norm_n": round(float(np.linalg.norm(force)), 4),
                "torque": rounded(turned.T @ total[3:] + self.rng.normal(0, self.cfg.get("torque_noise_nm", 0.004), 3))}


class Lidar(Sense):
    """One turn of a flat laser scanner: metres each way, from ahead and round to the left, inf where nothing
    answers."""

    name, hz = "lidar", 10.0

    def __init__(self, robot, cfg, rng):
        super().__init__(robot, cfg, rng)
        self.at, self.near, self.far = np.array(cfg.get("pos", (0, 0, 0.09)), dtype=float), float(cfg["range_min"]), float(cfg["range_max"])
        self.ways = around(np.arange(cfg["num_rays"]) * math.tau / cfg["num_rays"])

    def take(self, robot, t):
        d = robot.sensor_geometry.at(robot.model, robot.data)
        turned = d.xmat[self.body].reshape(3, 3)
        far = robot.rays(robot.model, d, d.xpos[self.body] + turned @ self.at, self.ways @ turned.T, self.far)
        noisy = np.clip(far + self.rng.normal(0, self.cfg.get("noise_std", 0.006), len(far)), self.near, self.far)
        return np.where(np.isfinite(far) & (far >= self.near), noisy, np.inf).tolist(), self.near, self.far


class Odometry(Sense):
    """The robot's own estimate of its motion since it started. Wheels count theirs. A walker's comes from its legs and
    a flyer's from its cameras, 2% off, as good ones are. The IMU gives the heading, or a flyer's compass, and a flyer's
    barometer its height."""

    name, hz = "odometry", 50.0
    ERRORS = dict(scale_sd=0.02, cross_sd=0.02, turn_scale_sd=0.02, noise=0.03)
    # the air pressure wanders as if a drone did: by how much (m), over how long (s), and under how much jitter
    BARO_M, BARO_S, BARO_NOISE_M, CLIMB_NOISE = 0.25, 60.0, 0.02, 0.05

    def __init__(self, robot, cfg, rng):
        super().__init__(robot, cfg, rng)
        self.here, self.error = DeadReckoning(), MotionError(rng, **self.ERRORS)
        self.air = 0.0

    def take(self, robot, t):
        flies, rolled, imu = robot.drive.flies, robot.drive.travel(robot), robot.samples.get("imu")
        now = np.array([*robot.view.pos(), robot.view.yaw()] if rolled is None else rolled)
        rate = heading = 0.0
        if imu is not None:
            x, y, z, w = imu.value["orientation_xyzw"]
            rate, heading = imu.value["angular_velocity"][2], math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        if self.last is None:
            self.last, self.home_z = (t, now, heading), robot.view.pos()[2]
            if flies:
                self.here.yaw = heading
        (since, was, headed), self.last = self.last, (t, now, heading)
        dt, moved = t - since, now - was
        if rolled is not None:
            dx, dy, turn = moved
        else:
            turn = math.remainder(moved[3], math.tau)
            c, s = math.cos(now[3] - turn / 2), math.sin(now[3] - turn / 2)
            dx, dy, turn = self.error.apply(c * moved[0] + s * moved[1], c * moved[1] - s * moved[0], turn, dt)
        if imu is not None:
            turn = heading - headed
        elif dt > 0:
            rate = turn / dt
        height = climb = 0.0
        if flies:
            keep = math.exp(-dt / self.BARO_S)
            self.air = keep * self.air + self.BARO_M * math.sqrt(1 - keep * keep) * self.rng.normal()
            height = now[2] - self.home_z + self.air + self.rng.normal(0, self.BARO_NOISE_M)
            climb = (moved[2] / dt if dt > 0 else 0.0) + self.rng.normal(0, self.CLIMB_NOISE)
        self.here.add(float(dx), float(dy), float(turn))
        speed = (dx / dt, dy / dt, climb) if dt > 0 else (0.0, 0.0, 0.0)
        return {"position": [self.here.x, self.here.y, float(height)], "yaw": self.here.yaw,
                "velocity": [float(v) for v in speed], "yaw_rate": float(rate)}  # ahead, left, up


SENSES = {"imu": Imu, "gps": Gps, "rangefinder": Ranges, "bumper": Bumper, "force_torque": Wrist, "lidar": Lidar, "odometry": Odometry}
