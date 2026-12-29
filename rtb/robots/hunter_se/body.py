"""The Hunter SE's body at the far end of its chassis's bus (`bus`), and what its lidar and receiver see.

The chassis asks for the inner front wheel's angle, as AgileX's messages do. The tyres' and the steering's errors stay
through a run and are assumed: AgileX gives no tolerance."""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np

from rtb.kits import motor_bus

from . import bus

MODEL = Path(__file__).with_name("model.xml")
STEP_NS = 2_000_000
WHEELBASE, TRACK, WHEEL_RADIUS = 0.55, 0.52, 0.1375  # AgileX's (hunter_params.hpp), which its driver computes with
RADIUS_SD, TYRE_SD, CENTRE_SD = 0.007, 0.002, math.radians(0.25)  # both tyres together, each its own part, the steering
PACK_V, PACK_OHM, IDLE_A = 27.5, 0.03, 1.2  # a 24 V lithium pack near full, its sag, and what the robot draws at rest
AMPS_PER_NM = 0.45  # a motor's current for its torque at the wheel, through its 30:1 gear
BRAKE_NM = 45.0
ANGLE_NOISE, SPEED_NOISE, STEER_NOISE = 0.0005, 0.02, math.radians(0.1)
AMBIENT_C = 28.0
WHEELS = ("rear_right", "rear_left")  # AgileX's motors 2 and 3
SKY = tuple((math.radians(up), math.radians(360 * k / n)) for up, n in ((20, 6), (45, 5), (80, 1)) for k in range(n))
SKY_M = 120.0  # how far off something still hides it


def linkage(inner: float) -> tuple[float, float]:
    """The left and right front wheels' angles for the inner one's (rad, positive to the left), square to one circle."""
    if abs(inner) < 1e-4:
        return inner, inner
    outer = math.copysign(math.atan(WHEELBASE / (WHEELBASE / math.tan(abs(inner)) + TRACK)), inner)
    return (inner, outer) if inner > 0 else (outer, inner)


class Body(motor_bus.Body):
    """What its chassis asks it does at the next step (`drive`)."""

    down = staticmethod(bus.down)

    def __init__(self, model, data, prefix: str, rng: np.random.Generator):
        self.model, self.data, self.rng = model, data, rng
        self.mounted = model.body(prefix + "kit").id  # the instruments and what holds them, which their own rays pass through
        steer = [model.joint(f"{prefix}front_{side}_steer") for side in ("left", "right")]
        self.steer_q, self.steer_v = ([int(getattr(j, f)[0]) for j in steer] for f in ("qposadr", "dofadr"))
        self.steer_motors = [model.actuator(f"{prefix}{side}_steer").id for side in ("left", "right")]
        wheels = [model.joint(f"{prefix}{name}_wheel") for name in WHEELS]
        self.wheel_q, self.wheel_v = (np.array([getattr(j, f)[0] for j in wheels]) for f in ("qposadr", "dofadr"))
        self.wheel_motors = np.array([model.actuator(prefix + name).id for name in WHEELS])
        self.friction = model.dof_frictionloss[self.wheel_v].copy()
        both, *each = rng.standard_normal(3)
        # each rear tyre's rolling radius over AgileX's: the model's tyres are AgileX's, so an encoder counts this less
        self.tyre = 1 + RADIUS_SD * both + TYRE_SD * np.array(each)
        self.centre = CENTRE_SD * rng.standard_normal()
        self.asked = bus.Asked(0.0, 0.0, 0.0, True)
        self.supply = 1.0
        self.heat = np.zeros(3)
        self.driven = False  # its chassis has taken a command mode since power-on

    def _currents(self) -> np.ndarray:
        """The steering motor's, then the rear motors', A."""
        torque = self.data.actuator_force
        return AMPS_PER_NM * np.array([abs(torque[self.steer_motors]).sum(), *abs(torque[self.wheel_motors])])

    def battery_v(self) -> float:
        return PACK_V * self.supply - PACK_OHM * (IDLE_A + float(self._currents().sum()))

    def publish(self, path: str, t_ns: int) -> bytes:
        q, v, rng = self.data.qpos, self.data.qvel, self.rng
        left, right = (float(q[a]) for a in self.steer_q)
        inner = (left if left + right > 0 else right) - self.centre + rng.normal(0, STEER_NOISE)
        angle = q[self.wheel_q] / self.tyre + rng.normal(0, ANGLE_NOISE, 2)
        speed = v[self.wheel_v] / self.tyre + rng.normal(0, SPEED_NOISE, 2)
        pack = self.battery_v()
        self.told = inner, angle, speed, pack
        return bus.up(t_ns // 1_000_000, pack, inner, (inner, *angle), (float(v[self.steer_v[0]]), *speed), self._currents(),
                      AMBIENT_C + self.heat)

    def ask(self, asked: bus.Asked) -> None:
        self.asked = asked
        self.driven |= not asked.brake

    def drive(self) -> None:
        asked, ctrl = self.asked, self.data.ctrl
        ctrl[self.steer_motors] = linkage(asked.steering + self.centre)
        ctrl[self.wheel_motors] = np.array([asked.right, asked.left]) / WHEEL_RADIUS * self.tyre
        self.model.dof_frictionloss[self.wheel_v] = BRAKE_NM if asked.brake else self.friction
        # a motor warms with the square of its current and cools over ten minutes (assumed)
        self.heat += (0.002 * self._currents() ** 2 - self.heat / 600) * (STEP_NS / 1e9)

    def velocity(self, site: int) -> np.ndarray:
        """Over the ground, in the world's axes."""
        out = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_SITE, site, out, 0)
        return out[3:]

    def covered(self, antenna: np.ndarray) -> float:
        """The share of the sky over the antenna that something hides, of a dozen directions."""
        up = np.array([[math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)] for e, a in SKY])
        geom, dist = np.empty(len(up), np.int32), np.empty(len(up))
        mujoco.mj_multiRay(self.model, self.data, antenna, up.ravel(), None, 1, self.mounted, geom, dist, None, len(up), SKY_M)
        return float((geom >= 0).mean())
