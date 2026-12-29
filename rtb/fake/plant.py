"""A plant with no physics engine: speed-limited point robots among the case's movers, for tests in milliseconds. It
ignores walls. A robot's option `camera: {"hz": 5, "width": 64, "height": 48}` adds a synthetic front camera: the sky is
coloured by heading and the floor by position, which tell a test when a picture was taken."""

from __future__ import annotations

import base64
import colorsys
import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from ..actors.movers import MoverSet
from ..core.case import Case
from ..core.checks import State
from ..core.commands import DEFAULT_TTL_S
from ..core.plant import Plant
from ..core.png import png
from ..core.world import WorldMap

ARRIVE_M = 0.15
CAMERA_DEFAULTS = {"hz": 5.0, "width": 64, "height": 48}


def camera_options(option) -> dict | None:
    """The camera option in full, or None when the robot has no camera."""
    if option is None or option is False:
        return None
    if not isinstance(option, dict):
        raise ValueError(f"fake plant: robot option camera is a mapping of {sorted(CAMERA_DEFAULTS)}, got {option!r}")
    unknown = set(option) - set(CAMERA_DEFAULTS)
    if unknown:
        raise ValueError(f"fake plant: unknown camera options {sorted(unknown)}; it accepts {sorted(CAMERA_DEFAULTS)}")
    cam = {**CAMERA_DEFAULTS, **option}
    try:
        cam = {"hz": float(cam["hz"]), "width": int(cam["width"]), "height": int(cam["height"])}
    except (TypeError, ValueError) as e:
        raise ValueError(f"fake plant: bad camera options {option!r}: {e}") from None
    if cam["hz"] <= 0 or cam["width"] < 1 or cam["height"] < 1:
        raise ValueError(f"fake plant: camera hz, width and height must be positive, got {option!r}")
    return cam


def encode_png(rgb: np.ndarray) -> bytes:
    h, w, _ = rgb.shape

    rows = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))  # filter type 0 (none) on every row
    return png(w, h, rows, bits=8, colour=2)


@dataclass(frozen=True)
class _Hold:
    active: ClassVar[str] = "hold"


_HOLD = _Hold()


@dataclass(frozen=True)
class _ToPoint:
    """Heading straight for `target` (x, y), and staying there."""

    target: np.ndarray
    active: ClassVar[str] = "move_to_point"


@dataclass(frozen=True)
class _BySpeed:
    """Moving at `speed` (vx, vy in the body frame, yaw rate) until `expires`."""

    speed: np.ndarray
    expires: float
    active: ClassVar[str] = "move_by_speed"


class _Body:
    def __init__(self, xy, yaw: float):
        self.pose = np.array([*xy, 0.0, yaw])
        self.state: _Hold | _ToPoint | _BySpeed = _HOLD

    def command(self, cmd: dict, t: float) -> dict:
        v = cmd["verb"]
        try:  # malformed arguments are refused, as the engines' adapters do
            if v == "move_to_point":
                self.state = _ToPoint(np.array([cmd["x"], cmd["y"]], dtype=float))
            elif v == "move_by_speed":
                speed = np.array([cmd.get("vx", 0.0), cmd.get("vy", 0.0), cmd.get("yaw_rate", 0.0)], dtype=float)
                self.state = _BySpeed(speed, t + float(cmd.get("ttl_s", DEFAULT_TTL_S)))
            elif v in ("stop", "hold"):
                self.state = _HOLD
            else:
                return {"ok": False, "reason": f"{v} not supported by the fake plant"}
        except (KeyError, TypeError, ValueError) as e:
            return {"ok": False, "reason": f"bad {v} arguments: {e!r}"}
        return {"ok": True, "reason": None}

    def move(self, t: float, h: float, max_speed: float) -> None:
        state = self.state
        if isinstance(state, _ToPoint):
            d = state.target - self.pose[:2]
            dist = float(np.linalg.norm(d))
            if dist > 1e-9:
                self.pose[3] = math.atan2(d[1], d[0])
                self.pose[:2] += d / dist * min(dist, max_speed * h)
        elif isinstance(state, _BySpeed):
            if t >= state.expires:
                self.state = _HOLD
                return
            c, s = math.cos(self.pose[3]), math.sin(self.pose[3])
            vx, vy, wz = state.speed
            v = np.array([c * vx - s * vy, s * vx + c * vy])
            sp = float(np.linalg.norm(v))
            if sp > max_speed:
                v *= max_speed / sp
            self.pose[:2] += v * h
            self.pose[3] += wz * h

    def observe(self, t: float) -> dict:
        state = self.state
        arrived = isinstance(state, _ToPoint) and float(np.linalg.norm(state.target - self.pose[:2])) < ARRIVE_M
        return {
            "t": t,
            "pose": np.array([self.pose[0], self.pose[1], 0.0, self.pose[3]]),
            "active": state.active,
            "arrived": bool(arrived),
        }


class KinematicPlant(Plant):
    """Every robot is a point of the same radius and top speed; only a lone solver has a camera."""

    engine = "fake"

    def __init__(self, max_speed: float = 0.6, radius: float = 0.2, physics_dt: float = 0.01, **_):
        self.max_speed, self.robot_radius, self.physics_dt = max_speed, radius, physics_dt
        self.camera: dict | None = None

    @property
    def capabilities(self) -> set[str]:
        return {"base.planar"} | ({"camera.front"} if self.camera else set())

    def reset(self, case: Case, seed: int) -> dict:
        """The first observation, the first solver's."""
        self.case, self.world = case, WorldMap.load(case.world)
        self.t = 0.0
        # the solvers first, as the movers are given the robots
        solvers = [r for r in case.robots if r.role == "solver"]
        self.bodies = {r.entity: _Body(r.start(self.world)[:2], r.yaw) for r in [*solvers, *case.scripted]}
        self.movers = MoverSet(case.movers, self.world, seed)
        self.objects = {o.name: self.world.spot(o.spots()[0]) for o in case.objects}
        if any(r.options for r in case.robots if r.entity != "robot"):
            raise ValueError("fake plant: robot options are a lone solver's alone (its camera)")
        self.camera = None if case.is_multi_robot else camera_options(case.robot.options.get("camera"))
        self.frame: dict | None = None  # none until the first is taken
        self.frames = 0
        self.next_frame_t = 1.0 / self.camera["hz"] if self.camera else math.inf
        return self.observe() if not case.is_multi_robot else self.observe(solvers[0].entity)

    def _body(self, robot: str) -> _Body:
        if robot not in self.bodies:
            raise KeyError(f"the fake plant has no robot {robot!r}; its robots are {sorted(self.bodies)}")
        return self.bodies[robot]

    def command(self, cmd: dict, robot: str = "robot") -> dict:
        return self._body(robot).command(cmd, self.t)

    def step(self, dt: float) -> None:
        n = max(1, round(dt / self.physics_dt))
        h = dt / n
        for _ in range(n):
            for body in self.bodies.values():
                body.move(self.t, h, self.max_speed)
            self.t = round(self.t + h, 9)
            self.movers.step(self.t, h, [(b.pose[:3], self.robot_radius) for b in self.bodies.values()])
            if self.t >= self.next_frame_t - 1e-9:
                self._take_frame()

    def _take_frame(self) -> None:
        """Draws the solver's state now. The next frame is due a period later: missed ones are skipped."""
        pose = self.bodies["robot"].pose
        w, h = self.camera["width"], self.camera["height"]
        sky = colorsys.hsv_to_rgb((pose[3] / math.tau) % 1.0, 0.8, 0.9)
        floor = (128 + 40 * pose[0], 128 + 40 * pose[1], 90)
        rgb = np.empty((h, w, 3), dtype=np.uint8)
        rgb[: h // 2] = np.array(sky) * 255
        rgb[h // 2:] = np.clip(floor, 0, 255)
        png = encode_png(rgb)
        self.frame = {"t": self.t, "format": "png", "width": w, "height": h,
                      "data": base64.b64encode(png).decode("ascii")}
        self.frames += 1
        period = 1.0 / self.camera["hz"]
        while self.next_frame_t <= self.t + 1e-9:
            self.next_frame_t += period

    def observe(self, robot: str = "robot") -> dict:
        obs = self._body(robot).observe(self.t)
        if robot == "robot" and self.frame is not None:
            obs["camera"] = dict(self.frame)
        return obs

    def report(self, robot: str = "robot") -> dict:
        return {"camera_frames": self.frames} if self.camera and robot == "robot" else {}

    def truth(self) -> State:
        robots = {e: np.array([b.pose[0], b.pose[1], 0.0]) for e, b in self.bodies.items()}
        pos = {**robots, **self.movers.positions(), **self.objects}
        radius = {**dict.fromkeys(robots, self.robot_radius), **self.movers.radii()}
        return State(t=self.t, pos=pos, radius=radius)
