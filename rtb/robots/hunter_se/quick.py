"""The Hunter SE with no computer (rtb/kits/quick.py): it stands on its springs, its brakes on."""

from __future__ import annotations

from rtb.mujoco.robots.drives import Drive
from rtb.kits.quick import Driven

from . import kit
from .body import Body


class Parked(Drive):
    def __init__(self, robot):
        self.motors = list(robot.parts.motors.values())
        self.chassis = Body(robot.model, robot.data, robot.prefix, robot.rng.spawn(1)[0])

    def step(self, robot, order, t):
        self.chassis.drive()


class Quick(Driven):
    Kit = kit.Kit
    TRAITS = dict(locomotion=dict(kind="ackermann"))

    def __init__(self, options=None):
        super().__init__(options)
        self.stands = "the Hunter SE drives on AgileX's own driver, in its container: in this quick mode it only stands"

    def make_drive(self):
        return Parked(self)
