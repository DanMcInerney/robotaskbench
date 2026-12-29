"""The reBot B601 with no computer (rtb/kits/quick.py): LeRobot's follower on its motors' bus, in this process."""

from __future__ import annotations

import math

from rtb.kits import damiao as dm
from rtb.kits.quick import Relay, WithoutComputer

from . import body, kit


class Follower(Relay):
    def __init__(self, robot):
        super().__init__(robot)
        self.count = 0
        self.act(self.joints(), 0.0)
        self.answer()

    def act(self, asked, t):
        for name, (*_, mem) in zip((*body.JOINTS, body.GRIPPER), self.kit.motors):
            if (degrees := asked.get(f"{name}.pos")) is None:
                continue
            lo, hi = body.LIMITS_DEG[name]
            goal, self.count = math.radians(min(max(degrees, lo), hi)), self.count + 1
            if name == body.GRIPPER:
                command = dm.Command(enabled=True, mode=dm.FORCE_POS, epoch=1, count=self.count, force_pos=(
                    goal, math.radians(body.GRIP_SPEED_DEG_S), body.GRIP_TORQUE_RATIO * body.PROTOCOL_TMAX_4310))
            else:
                command = dm.Command(enabled=True, mode=dm.MIT, epoch=1, count=self.count, mit=(
                    goal, 0.0, float(body.KP[name]), float(min(body.KD[name], body.KD_MAX)), 0.0))
            mem[:dm.COMMAND.size] = command.pack()

    def joints(self):
        q = self.kit.data.qpos
        return {f"{name}.pos": math.degrees(gear * q[at]) for name, (_, at, _, gear, _, _) in zip((*body.JOINTS, body.GRIPPER), self.kit.motors)}


class Quick(WithoutComputer, kit.Kit):
    Computer = Follower
