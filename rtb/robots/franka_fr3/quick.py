"""The FR3 with no computer (rtb/kits/quick.py): each joint runs to its angle at drive.py's speed and is held against
its weight, with none of the robot's interface, limits or reflexes."""

from __future__ import annotations

import json

import numpy as np

from rtb.kits.quick import WithoutComputer

from . import kit

SPEED, STIFF, DAMP, STEP_S = 1.5, 3000.0, 120.0, 0.001  # rad/s, N m a radian, N m s a radian, s
MOST = np.array([87.0] * 4 + [12.0] * 3)  # N m


class Joints:
    def __init__(self, robot):
        self.kit, self.said, self.q, self.width = robot, {}, robot.joints(), kit.OPEN_M

    def send(self, line: bytes) -> None:
        self.said = json.loads(line)

    def tick(self, t: float) -> None:
        body, asked, step = self.kit.robot, np.zeros((8, 6)), SPEED * STEP_S
        self.q += np.clip(np.asarray(self.said.get("q") or self.q) - self.q, -step, step)
        asked[:7] = np.stack([self.q, 0 * MOST, self.kit.data.qfrc_bias[body.v[:7]], STIFF * MOST / 87, DAMP * MOST / 87, MOST], axis=1)
        width, force = self.said.get("hand") or (kit.OPEN_M, 0.0)
        self.width += min(max(width - self.width, -1e-4), 1e-4)
        asked[7] = (0, 0, -2 * force, 0, 40, 140) if force else (self.width / 2, 0, 0, 4000, 60, 60)
        body.ask(asked)

    def close(self) -> None:
        pass


class Quick(WithoutComputer, kit.Kit):
    Computer = Joints

    def senses(self):
        self.robot.publish("", round(self.data.time * 1e9))
        return super().senses()
