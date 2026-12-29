"""LeRobot's follower for an SO-101 arm in this process (quick.py), set up as LeRobot 0.6.1's `configure` does. Its
numbers are LeRobot's: degrees from a joint's middle, and the gripper's opening of 100."""

from __future__ import annotations

from ..mujoco.robots.arm_ik import ARM, GRIP
from .quick import Relay
from . import sts3215


class Follower(Relay):
    PREFIX = ""  # of its joints' names

    def __init__(self, kit):
        super().__init__(kit)
        self.steps = {}  # each joint's servo, its steps a unit of LeRobot's, and its steps at 0
        for name in (*ARM, GRIP):
            of = kit.calibration()[self.PREFIX + name]
            servo, lo, hi = kit.servos[of["id"]], of["range_min"], of["range_max"]
            self.steps[self.PREFIX + name] = (servo, (hi - lo) / 100, lo) if name == GRIP else (servo, 4095 / 360, (lo + hi) / 2)
            servo.mem[sts3215.MAX_ACCELERATION] = servo.mem[sts3215.ACCELERATION] = 254
            servo.mem[sts3215.P_COEFFICIENT], servo.mem[22], servo.mem[23] = 16, 32, 0  # and its D and I
            if name == GRIP:
                servo.put(sts3215.MAX_TORQUE_LIMIT, 2, 500)  # half its torque
                servo.put(sts3215.TORQUE_LIMIT, 2, 500)
                servo.put(sts3215.PROTECTION_CURRENT, 2, 250)  # 1.625 A
                servo.mem[sts3215.OVERLOAD_TORQUE] = 25
            self.turn_to(servo, servo.present()[0])
        self.answer()

    @staticmethod
    def turn_to(servo, steps: int) -> None:
        servo.mem[sts3215.MODE], servo.mem[sts3215.TORQUE] = 0, 1
        servo.put(sts3215.GOAL_POS, 2, sts3215.sign_magnitude(steps, 15))

    def act(self, asked, t):
        for name, (servo, by, zero) in self.steps.items():
            if (value := asked.get(f"{name}.pos")) is not None:
                self.turn_to(servo, round(value * by + zero))

    def joints(self):
        at = {name: (servo.present()[0] - zero) / by for name, (servo, by, zero) in self.steps.items()}
        grip = self.PREFIX + GRIP
        return {f"{name}.pos": value for name, value in {**at, grip: min(max(at[grip], 0.0), 100.0)}.items()}
