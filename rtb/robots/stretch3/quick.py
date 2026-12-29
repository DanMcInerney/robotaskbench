"""The Stretch 3 with no computer (rtb/kits/quick.py). It orders what `stretch_body` 0.7.31 would by its default speeds,
accelerations, gains and contact thresholds, with none of the driver's modes, refusals, timing or collision guard."""

from __future__ import annotations

import json
import math

from rtb.kits.quick import Relay, WithoutComputer

from . import body, kit
from .ports import COMMAND, GAINS, LIMITS, SYNC
from .realtime import WHEELS_APART_M
from .stepper import (_COMMAND, _GAINS, _LIMITS, BY_INCREMENT, FLASH, LIFT_AMPS, MOST_A, MOTOR, TO_POSITION, VELOCITY, Gains)

WATCHDOG_S = 0.5  # stretch_driver's, on the base's velocity
WHEEL_MPS, WHEEL_MPS2, BASE_AMPS = 0.3, 0.12, 0.6 * MOST_A
# m/s, m/s², and the amps of a guarded contact each way
REACH = {"arm": (0.14, 0.14, 0.55 * MOST_A, 0.55 * MOST_A), "lift": (0.11, 0.2, 0.70 * MOST_A, 0.15 * MOST_A)}
RANGE = {"arm": (0.0, 0.52), "lift": (0.0, 1.1)}
_WHEEL = dict(p=12.0, i=0.01, d=65.0, lpf=80.0, i_most=50.0, vp=0.17, vi=0.005, vlpf=30.0, vi_most=200.0, behind=50.0,
              speed_lpf=10.0, effort_lpf=2.0, safety_stiffness=1.0)
GAINS_OF = {"arm": _WHEEL | dict(p=8.0, i=0.1, d=60.0, lpf=60.0, i_most=150.0, vp=0.2, effort_lpf=10.0),
            "lift": _WHEEL | dict(p=6.0, i=0.05, d=25.0, lpf=100.0, i_most=100.0, vp=0.2, safety_stiffness=0.0),
            "left_wheel": _WHEEL, "right_wheel": _WHEEL}
# rad/s and rad/s² at each servo's joint
SERVO = {"head_pan": (3.0, 8.0), "head_tilt": (3.0, 8.0), "wrist_yaw": (2.0, 3.0), "wrist_pitch": (2.0, 6.0), "wrist_roll": (2.0, 8.0),
         "stretch_gripper": (6.0, 10.0)}
NAMES = {"joint_head_pan": "head_pan", "joint_head_tilt": "head_tilt", "joint_wrist_yaw": "wrist_yaw", "joint_wrist_pitch": "wrist_pitch",
         "joint_wrist_roll": "wrist_roll", "gripper_aperture": "stretch_gripper", "joint_lift": "lift", "wrist_extension": "arm"}
COUNTS_A_METRE = 70.0 * 32.79 / 0.09  # the gripper's servo's, by its aperture


class Driver(Relay):

    def __init__(self, robot):
        super().__init__(robot)
        self.robot, self.boards = robot.robot, robot.robot.boards.boards
        self.said: list[dict] = []
        self.heard, self.driving, self.moves = 0.0, False, 0
        for name, board in self.boards.items():
            config, amps = FLASH[name]
            gains = Gains(*(0.0,) * 22)._replace(**GAINS_OF[name], most_pos=MOST_A, most_neg=-MOST_A, config=config,
                                                 safety_amps=amps)
            board.order(GAINS, _GAINS.pack(*gains))
            if name in RANGE:
                board.order(LIMITS, _LIMITS.pack(*(x / MOTOR[name].ratio for x in RANGE[name])))
        for name, (registers, law, *_) in self.robot.servos.items():
            at = registers.value("PRESENT_POSITION")
            speed, up = (x * body.SERVOS[name].gear * 60.0 / (2.0 * math.pi) for x in SERVO[name])  # rev/min
            for item, value in (("TORQUE_ENABLE", 0), ("OPERATING_MODE", 4 if body.SERVOS[name].range[1] > 4095 else 3),
                                ("TORQUE_ENABLE", 1), ("PROFILE_ACCELERATION", round(up * 60.0 / 214.577)),
                                ("PROFILE_VELOCITY", round(speed / 0.229)), ("GOAL_POSITION", at)):
                self._write(registers, item, value)

    def send(self, line: bytes) -> None:
        self.said.append(json.loads(line))

    def tick(self, t: float) -> None:
        for said in self.said:
            if "velocity" in said:
                self.heard, self.driving = t, True
                self._drive(*said["velocity"])
            else:
                self._reach(said["joints"])
        self.said.clear()
        if self.driving and t - self.heard > WATCHDOG_S:
            self.driving = False
            self._drive(0.0, 0.0)

    def _drive(self, linear: float, angular: float) -> None:
        for wheel, side in (("left_wheel", -1), ("right_wheel", 1)):
            speed = linear + side * angular * WHEELS_APART_M / 2.0
            self._order(wheel, VELOCITY, v=max(-WHEEL_MPS, min(WHEEL_MPS, speed)))

    def _reach(self, joints: dict[str, float]) -> None:
        for joint, x in joints.items():
            if joint in ("translate_mobile_base", "rotate_mobile_base"):
                turns = joint == "rotate_mobile_base"
                self.driving, self.moves = False, (self.moves + 1) & 0xFF
                for wheel, side in (("left_wheel", -1), ("right_wheel", 1)):
                    self._order(wheel, BY_INCREMENT, x=side * x * WHEELS_APART_M / 2.0 if turns else x, v=WHEEL_MPS2)
            elif (name := NAMES[joint]) in REACH:
                self._order(name, TO_POSITION, x=x, v=REACH[name][0])
            else:
                servo, registers = body.SERVOS[name], self.robot.servos[name][0]
                counts = x * COUNTS_A_METRE if name == "stretch_gripper" else x * servo.ratio * 4096.0 / (2.0 * math.pi)
                self._write(registers, "GOAL_POSITION", round(max(servo.range[0], min(servo.range[1], servo.zero + counts))))

    def _order(self, name: str, mode: int, x: float = 0.0, v: float = 0.0) -> None:
        """In metres."""
        metre = 1.0 / MOTOR[name].ratio / (body.WHEEL_R if name in ("left_wheel", "right_wheel") else 1.0)
        a, push, pull = REACH[name][1:] if name in REACH else (WHEEL_MPS2, BASE_AMPS, BASE_AMPS)
        self.boards[name].order(COMMAND, _COMMAND.pack(mode, x * metre, v * metre, a * metre, 1.0, LIFT_AMPS if name == "lift" else 0.0,
                                                       push, -pull, self.moves))
        self.boards[name].order(SYNC, b"")

    @staticmethod
    def _write(registers, item: str, value: int) -> None:
        where = registers.ITEMS[item]
        registers.write(where.addr, (value & (1 << 8 * where.size) - 1).to_bytes(where.size, "little"))


class Quick(WithoutComputer, kit.Kit):
    Computer = Driver
