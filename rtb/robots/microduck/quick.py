"""The Microduck with no computer (rtb/kits/quick.py), and so with no walk: it stands and is slid along."""

from __future__ import annotations

import math

import numpy as np

from rtb.mujoco.robots.drives import Drive, asked, slippery
from rtb.kits.quick import Driven

from . import kit


class Slide(Drive):
    def __init__(self, robot):
        m = robot.model  # its feet would snag
        slippery(m, [g for g in range(m.ngeom) if m.geom_bodyid[g] in robot.view.bodies])

    def step(self, robot, order, t):
        ahead, left, turn = asked(robot, order, t, sideways=True)
        d, root, kg, yaw = robot.data, robot.view.root, robot.mass, robot.view.yaw()
        c, s, rates, up = math.cos(yaw), math.sin(yaw), d.cvel[root, :3], d.xmat[root].reshape(3, 3)[:, 2]
        d.xfrc_applied[root, :2] = 6 * kg * ([c * ahead - s * left, s * ahead + c * left] - d.cvel[root, 3:5])
        if up[2] > 0.72:  # what its walk would do to stay up and to turn. A real knock still tips it over
            d.xfrc_applied[root, 3:5] = np.clip(kg * (6 * np.cross(up, [0, 0, 1]) - 0.3 * rates), -kg, kg)[:2]
            d.xfrc_applied[root, 5] = min(max(0.35 * kg * (turn - rates[2]), -kg), kg)


class Quick(Driven):
    Kit = kit.Kit
    TRAITS = dict(timestep_s=kit.STEP_NS / 1e9, locomotion=dict(kind="omni", max_speed_mps=0.35, max_yaw_rate_rad_s=2.0), sensors=[dict(name="imu", kind="imu", hz=50)])

    def bind(self, model, data, prefix, rng):
        super().bind(model, data, prefix, rng)
        for motor in self.held:
            motor.holds, motor.lo, motor.hi = (20.0, 2.0), -6.0, 6.0  # N m a radian, and a radian a second; N m

    def make_drive(self):
        return Slide(self)
