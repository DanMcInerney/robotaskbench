"""ALOHA with no computer (rtb/kits/quick.py): its followers as `setup_follower_bot` leaves them."""

from __future__ import annotations

from rtb.kits import xseries
from rtb.kits.quick import Relay, WithoutComputer

from . import arms, kit

OPEN = arms.GRIP_OPEN - arms.GRIP_SHUT


def _write(servo, name: str, value: int) -> None:
    item = servo.ITEMS[name]
    servo.write(item.addr, int(value).to_bytes(item.size, "little", signed=item.signed))


class Driver(Relay):
    PERIOD_S = 0.02

    def __init__(self, robot):
        super().__init__(robot)
        self.servos = servos = robot.followers.servos
        for side in arms.SIDES:
            for horn in arms.FOLLOWER:
                servo = servos[side, horn.id]
                servo.power_up()
                if (second := horn.settings.get("SECONDARY_ID", 255)) != 255:  # the driver's own calibration of the pair
                    servo.set("HOMING_OFFSET", servo.sign * (servos[side, second].present_position - servo.present_position))
                if horn.joint == arms.FINGER:
                    _write(servo, "OPERATING_MODE", xseries.CURRENT_POSITION_MODE)
            for horn in arms.FOLLOWER:
                _write(servos[side, horn.id], "TORQUE_ENABLE", 1)
        self.goal = self.joints()
        self.answer()

    def joints(self):
        at = [q for side in arms.SIDES for q in self.kit.followers.present(side)]
        return {name: (q - arms.GRIP_SHUT) / OPEN if name.endswith("gripper") else q for name, q in zip(kit.NAMES, at)}

    def act(self, asked, t):
        if not asked:
            return
        self.goal.update(asked)
        for side in arms.SIDES:
            goals = [self.goal[f"{side}_{joint}"] for joint in arms.JOINTS]
            ranges = [self.kit.model.joint(f"{self.kit.view.prefix}{side}/{joint}").range for joint in arms.JOINTS]
            if all(lo <= goal <= hi for goal, (lo, hi) in zip(goals, ranges)):  # Interbotix's API refuses the six together
                for horn, goal in zip(arms.MASTERS, goals):
                    self._aim(side, horn.id, goal)
            self._aim(side, arms.MASTERS[-1].id, arms.GRIP_SHUT + self.goal[f"{side}_gripper"] * OPEN)

    def _aim(self, side: str, master: int, angle: float) -> None:
        for (other, _), servo in self.servos.items():
            if other == side and (servo.id == master or servo.follows(master)):
                _write(servo, "GOAL_POSITION", round(arms.CENTRE + angle * arms.COUNTS_PER_RAD))


class Quick(WithoutComputer, kit.Kit):
    Computer = Driver

    def start(self, case, seed):
        self.followers.step()  # its servos have power, and say where they are
        super().start(case, seed)
