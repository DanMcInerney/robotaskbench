"""A robot's motors, joints and bodies by the names its own model file gives them."""

from __future__ import annotations

import mujoco
import numpy as np


def within(x: float, most: float) -> float:
    return min(max(x, -most), most)


class Motor:
    """One actuator, whatever it takes: a place (a servo), a speed, or a force. `to` and `spin` ask the same of each."""

    def __init__(self, model, data, i: int, prefix: str):
        self.model, self.data, self.id = model, data, i
        self.name = model.actuator(i).name.removeprefix(prefix)
        kind, on = model.actuator_trntype[i], int(model.actuator_trnid[i, 0])
        self.joints: dict[int, float] = {}  # what it moves, each by how much of its own travel
        if kind == mujoco.mjtTrn.mjTRN_JOINT:
            self.joints[on] = 1.0
        elif kind == mujoco.mjtTrn.mjTRN_TENDON:
            wraps = range(model.tendon_adr[on], model.tendon_adr[on] + model.tendon_num[on])
            self.joints = {int(model.wrap_objid[w]): float(model.wrap_prm[w]) for w in wraps if model.wrap_type[w] == mujoco.mjtWrap.mjWRAP_JOINT}
        self.joint = on if kind == mujoco.mjtTrn.mjTRN_JOINT else None
        self.joint_name = " ".join(model.joint(j).name.removeprefix(prefix) for j in self.joints)
        self.gear = float(model.actuator_gear[i, 0]) or 1.0
        self.holds = (50.0, 3.0)  # N m a radian, and a radian a second, where it takes a force
        self.servo, self.paced = model.actuator_biasprm[i, 1] < 0, model.actuator_biasprm[i, 2] < 0
        self.lo, self.hi = map(float, model.actuator_ctrlrange[i]) if model.actuator_ctrllimited[i] else (-np.inf, np.inf)

    @property
    def at(self) -> float:
        return float(self.data.actuator_length[self.id]) / self.gear

    @property
    def speed(self) -> float:
        return float(self.data.actuator_velocity[self.id]) / self.gear

    def put(self, value: float) -> None:
        self.data.ctrl[self.id] = min(max(value, self.lo), self.hi)

    def to(self, place: float) -> None:
        if self.servo:
            self.put(place * self.gear)
        elif self.paced:
            self.spin(5 * (place - self.at))
        else:  # its driver's own loop, which RTB has to stand in for
            stiff, damp = self.holds
            self.put((stiff * (place - self.at) - damp * self.speed) / self.gear)

    def spin(self, speed: float) -> None:
        self.put(speed * self.gear if self.paced else 0.22 * (speed - self.speed) / self.gear)

    def share(self, part: float) -> None:
        """A part of its range: 0 its lowest order, 1 its highest."""
        self.put(self.lo + part * (self.hi - self.lo))


class Parts:
    def __init__(self, model, data, prefix: str):
        free = mujoco.mjtJoint.mjJNT_FREE
        self.joints = {model.joint(j).name.removeprefix(prefix): j for j in range(model.njnt)
                       if model.joint(j).name.startswith(prefix) and model.jnt_type[j] != free}
        self.motors = {m.name: m for i in range(model.nu) if model.actuator(i).name.startswith(prefix)
                       for m in [Motor(model, data, i, prefix)]}
        self.places = {j: int(model.jnt_qposadr[i]) for j, i in self.joints.items()}
        self.speeds = {j: int(model.jnt_dofadr[i]) for j, i in self.joints.items()}

    def named(self, *words: str) -> list[Motor]:
        """The motors whose own name, or their joint's, holds one of these words."""
        return [m for m in self.motors.values() if any(w in f"{m.name} {m.joint_name}".lower() for w in words)]
