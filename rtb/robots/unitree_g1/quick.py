"""The G1 with no computer (rtb/kits/quick.py), so no walk and no balance: its pelvis is kept where it began."""

from __future__ import annotations

from rtb.mujoco.robots.drives import Drive
from rtb.kits.quick import Driven

from . import kit
from .realtime import Body

HOLDS, MOST_NM = (150.0, 4.0), 88.0  # N m a radian, and a radian a second


class Gantry(Drive):
    def __init__(self, robot):
        self.over = robot.view.pos()[:2].copy()

    def step(self, robot, order, t):
        root = robot.view.root
        robot.data.xfrc_applied[root, :2] = robot.mass * (45 * (self.over - robot.view.pos()[:2]) - 14 * robot.data.cvel[root, 3:5])


class Quick(Driven):
    Kit = kit.Kit
    TRAITS = dict(locomotion=dict(kind="legged"), sensors=[dict(name="imu", kind="imu", hz=100)])

    def __init__(self, options=None):
        super().__init__(options)
        self.stands = "the G1 walks on Unitree's own controller, in its container: in this quick mode it only stands"

    def bind(self, model, data, prefix, rng):
        Body(model, data, prefix, rng.spawn(1)[0])  # standing, on its feet
        super().bind(model, data, prefix, rng)
        for motor in self.held:
            motor.holds, motor.lo, motor.hi = HOLDS, -MOST_NM, MOST_NM

    def make_drive(self):
        return Gantry(self)
