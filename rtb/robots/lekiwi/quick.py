"""The LeKiwi with no computer (rtb/kits/quick.py): LeRobot's host, in this process."""

from __future__ import annotations

import math

import numpy as np

from rtb.kits import sts3215
from rtb.kits.so101_quick import Follower
from rtb.kits.quick import WithoutComputer

from . import kit

SPEEDS = ("x.vel", "y.vel", "theta.vel")
FASTEST, WATCHDOG_S = 3000.0, 0.5  # steps a second, and how long the host keeps the wheels turning after an action


class Host(Follower):
    PREFIX = "arm_"

    def __init__(self, robot):
        self.wheels, self.driven_s = [robot.servos[i] for i in kit.WHEEL_IDS], 0.0
        for servo in self.wheels:
            servo.mem[sts3215.MAX_ACCELERATION] = servo.mem[sts3215.ACCELERATION] = 254
        self.roll((0, 0, 0))
        super().__init__(robot)

    def roll(self, speeds) -> None:
        for servo, speed in zip(self.wheels, speeds):
            servo.mem[sts3215.MODE], servo.mem[sts3215.TORQUE] = 1, 1
            servo.put(sts3215.GOAL_VEL, 2, sts3215.sign_magnitude(int(speed), 15))

    def act(self, asked, t):
        super().act(asked, t)
        if any(name in asked for name in SPEEDS):
            x, y, turn = (asked.get(name, 0.0) for name in SPEEDS)
            speeds = np.degrees(kit.KIN @ [x, y, math.radians(turn)] / kit.WHEEL_R) * kit.STEPS_PER_DEG
            self.roll(np.round(speeds * min(1.0, FASTEST / max(np.abs(speeds).max(), 1e-9))))
            self.driven_s = t
        elif t - self.driven_s > WATCHDOG_S:
            self.roll((0, 0, 0))

    def joints(self):
        speeds = kit.body_from_wheels(np.array([servo.present()[1] for servo in self.wheels], dtype=float))
        return {**super().joints(), **dict(zip(SPEEDS, map(float, speeds)))}


class Quick(WithoutComputer, kit.Kit):
    Computer = Host
