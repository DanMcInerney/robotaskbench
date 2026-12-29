"""The SO-101 arm on its six Feetech STS3215 servos, for LeKiwi and the SO-101 alone: Menagerie's body (Apache-2.0),
servos 1 to 5 on its joints and 6 on its jaw, as LeRobot numbers them. A joint at the model's angle q reads MID +
round(q * 4096 / 2 pi), and its calibrated range is symmetric about MID, so LeRobot's 0 degrees is the model's 0. The
gripper's 0..100 spans the jaw's travel, from GRIP_MIN up.
"""

from __future__ import annotations

import math
from typing import Sequence

import mujoco
import numpy as np

from ..hosts.realtime.kit import RealtimeKit
from ..hosts.realtime.relay import JsonLines
from ..mujoco.assets import menagerie_spec
from ..mujoco.robots.arm_ik import ARM, GAP, GRIP, GRIP_OPEN, TCP, ArmKinematics
from . import sts3215_devices
from .arm_pilot import shuts
from .sts3215 import Servo
from .sts3215_law import SUPPLY_V, Law, actuator_setup, joint_setup

STEPS_PER_RAD = 4096.0 / (2.0 * math.pi)
MID = 2047  # an arm joint's 0: the middle of its calibrated range
MOVING_RAD_S = 0.2
SQUEEZE_RAD = 0.08  # about 0.7 N m: from 0.09 the overload protection counts
GRIP_LO, GRIP_HI = -0.17, 1.74  # the jaw's travel (rad)
GRIP_MIN = 1424  # the jaw's range_min
GRIP_STEPS = round((GRIP_HI - GRIP_LO) * STEPS_PER_RAD)
HOMING_OFFSETS = (100, -150, 200, -50, 75, 30)  # RTB's, servos 1 to 6: any small ones, of both signs
JOINT_IDS = (1, 2, 3, 4, 5)  # shoulder pan, shoulder lift, elbow flex, wrist flex, wrist roll
GRIP_ID = 6


def percent(jaw_rad: float) -> float:
    """The jaw's angle as `gripper.pos`."""
    return min(max(100.0 * (jaw_rad - GRIP_LO) / (GRIP_HI - GRIP_LO), 0.0), 100.0)


def shut(jaw_rad: float, rad_s: float) -> float:
    """The `gripper.pos` that shuts the jaw: all the way while it moves, then a little further on. A servo told to go on
    would stall, and let go after two seconds to protect itself."""
    return 0.0 if rad_s < -MOVING_RAD_S else percent(jaw_rad - SQUEEZE_RAD)


def sag(so_far: np.ndarray, want: np.ndarray, at: np.ndarray) -> np.ndarray:
    """What to add to the joints' goals (rad) to have the still arm where it is wanted: a loaded servo stops short."""
    return np.clip(so_far + 0.2 * (want - at), -0.2, 0.2)


class Grip:
    """`gripper.pos` as a pilot drives it (`pos`): `shutting`, the jaws close, or hold what is between them."""

    def __init__(self, arm: ArmKinematics):
        self.arm, self.shutting = arm, False
        self.pos = percent(self._jaw()[0])

    def _jaw(self) -> tuple[float, float]:
        arm = self.arm
        return float(arm.data.qpos[arm.gq]), float(arm.data.qvel[arm.gd])

    def take(self, cmd: dict) -> None:
        """A `grip`, open `width` metres. Not wide open unless asked: there the moving jaw swings into a cup."""
        self.shutting = shuts(cmd)
        rad = GRIP_OPEN if "width" not in cmd else float(np.interp(float(cmd["width"]), GAP[:, 1], GAP[:, 0]))
        self.pos = shut(*self._jaw()) if self.shutting else percent(rad)

    def set(self, pos: float) -> None:
        self.pos, self.shutting = float(pos), False

    def follow(self) -> None:
        """Each tick: as the jaws shut."""
        if self.shutting:
            self.pos = shut(*self._jaw())


JAWS = ("gripper", "moving_jaw_so101_v1")  # the bodies it grips with


def spec() -> mujoco.MjSpec:
    """The arm's body, its hand point the site `tcp`."""
    arm = menagerie_spec("robotstudio_so101", "so101")
    for actuator in arm.actuators:
        actuator_setup(actuator)
    for joint in arm.joints:
        joint_setup(joint)
    arm.body("gripper").add_site(name="tcp", pos=list(TCP), group=4)
    return arm


def entry(servo_id: int, homing_offset: int, range_min: int, range_max: int) -> dict:
    return {"id": servo_id, "drive_mode": 0, "homing_offset": homing_offset, "range_min": range_min,
            "range_max": range_max}


def calibration(joint_range: np.ndarray, names: Sequence[str]) -> dict[str, dict]:
    """The arm's part of the file LeRobot's `calibrate` writes: the joints (`joint_range`, rad), then the gripper."""
    cal = {}
    for i, name in enumerate(names[:len(JOINT_IDS)]):
        r = math.ceil(float(np.abs(joint_range[i]).max()) * STEPS_PER_RAD)
        cal[name] = entry(JOINT_IDS[i], HOMING_OFFSETS[i], MID - r, MID + r)
    cal[names[len(JOINT_IDS)]] = entry(GRIP_ID, HOMING_OFFSETS[GRIP_ID - 1], GRIP_MIN, GRIP_MIN + GRIP_STEPS)
    return cal


class Servos:
    """`servos` are register files by id, and may hold more than the arm's six."""

    def __init__(self, servos: dict[int, Servo], kin):
        self.kin = kin
        self.dofs = np.array([*kin.jd, kin.gd])
        self._q_idx = tuple(int(q) for q in (*kin.jq, kin.gq))
        self._d_idx = tuple(int(d) for d in (*kin.jd, kin.gd))
        self._a_idx = tuple(int(a) for a in (*kin.act, kin.gact))
        self._lo = tuple(float(x) - 0.02 for x in kin.lo) + (GRIP_LO,)
        self._hi = tuple(float(x) + 0.02 for x in kin.hi) + (GRIP_HI,)
        self._ordered = tuple(servos[i] for i in (*JOINT_IDS, GRIP_ID))
        self.laws = [Law(float(kin.data.qpos[q])) for q in self._q_idx]
        self.supply_v: float = SUPPLY_V
        self.probes = tuple((a, law.readout) for a, law in zip(self._a_idx, self.laws))

    def sense(self) -> None:
        qpos, qvel = self.kin.data.qpos, self.kin.data.qvel
        for idx, sv in enumerate(self._ordered):
            q, w = float(qpos[self._q_idx[idx]]), float(qvel[self._d_idx[idx]])
            steps = MID + round(q * STEPS_PER_RAD) if idx < 5 else GRIP_MIN + round((q - GRIP_LO) * STEPS_PER_RAD)
            sv.sense(steps, round(w * STEPS_PER_RAD), self.laws[idx])

    def follow(self, dt: float) -> None:
        d = self.kin.data
        for idx, (law, sv) in enumerate(zip(self.laws, self._ordered)):
            servo = sv.snapshot()
            steps = servo.goal_steps()
            goal = (steps - MID) / STEPS_PER_RAD if idx < 5 else GRIP_LO + (steps - GRIP_MIN) / STEPS_PER_RAD
            d.ctrl[self._a_idx[idx]] = law.torque(
                min(max(goal, self._lo[idx]), self._hi[idx]),
                float(d.qpos[self._q_idx[idx]]),
                float(d.qvel[self._d_idx[idx]]),
                servo.p_gain,
                servo.torque,
                dt,
                acceleration=servo.acceleration_steps_s2 / STEPS_PER_RAD,
                max_speed=abs(servo.goal_velocity()) / STEPS_PER_RAD,
                limits=servo.limits,
                volts=self.supply_v,
            )


class Kit(JsonLines, RealtimeKit):
    """A robot whose arm is an SO-101, its servos on one bus that LeRobot reads (sts3215_devices.py)."""

    DEVICES = sts3215_devices.__name__
    ARM = ""  # the arm's prefix in the robot's model
    SERVOS = (*JOINT_IDS, GRIP_ID)  # on the bus, by id
    hands, hand_material = JAWS, "pla_plastic"  # printed

    def calibration(self) -> dict[str, dict]:
        """The file that LeRobot's `calibrate` writes for the robot's servos."""
        return calibration(self.joint_range, [*ARM, GRIP])

    def lie(self) -> None:
        """The arm put where it is at power-on."""
        self.arm.rest()

    def layout(self):
        return sts3215_devices.layout(self.SERVOS)

    def devices_config(self, seed):
        (tty,) = self.REALTIME.nodes
        return {"ids": self.SERVOS, "port": tty.path, **super().devices_config(seed)}

    def bind(self, model, data, prefix, rng):
        super().bind(model, data, prefix, rng)
        prefix += self.ARM
        self.arm = ArmKinematics(model, data, prefix, arm_body=model.body(prefix + "base").id)
        self.joint_range = np.array([model.joint(prefix + n).range for n in ARM])
        self.lie()
        # set up before the devices process exists
        self.servos = {c["id"]: Servo(c["id"], c["homing_offset"], c["range_min"], c["range_max"],
                                      mem=self.tables.registers(sts3215_devices.servo_file(c["id"])))
                       for c in self.calibration().values()}
        self.arm_servos = Servos(self.servos, self.arm)
        self.motor_probes = self.arm_servos.probes

    @property
    def packets(self) -> int:
        """LeRobot's, on the bus."""
        return self.tables.sample(sts3215_devices.BUS).read()[0]

    @property
    def looping(self) -> bool:
        """LeRobot has read the servos with every torque on."""
        return bool(self.tables.sample(sts3215_devices.BUS).read()[1])

    def set_down(self) -> None:
        """The servos take each goal where the physics holds them, as at power-up."""
        self.sense_body()
        for servo in self.servos.values():
            servo.hold()

    def set_supply(self, fraction: float) -> None:
        self.arm_servos.supply_v = SUPPLY_V * fraction

    def sense_body(self) -> None:
        self.arm_servos.sense()

    def step_body(self, moment) -> None:
        self.arm_servos.follow(self.control_dt)

    def own_report(self):
        return {**super().own_report(), "bus_packets": self.packets}

    def hand_pos(self):
        return self.arm.hand_pos()

    def hand_pose(self) -> dict:
        """The hand point, the jaws' axis toward the moving jaw, and the fingers' tilt from straight down."""
        return dict(zip(("x", "y", "z", "yaw", "tilt"), map(float, self.arm.hand())))

    def joints(self) -> np.ndarray:
        return self.data.qpos[self.arm.jq].copy()
