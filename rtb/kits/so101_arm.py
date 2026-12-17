"""The SO-101 arm on its six Feetech STS3215 servos, as the physics sees them. LeKiwi's arm (rtb/robots/lekiwi/kit.py)
and the SO-101 on its own (rtb/robots/so101/kit.py) are one arm: Menagerie's SO-101, whose kinematics are
rtb/mujoco/robots/arm_ik.py's, with servos 1 to 5 on its joints and 6 on its jaw, as LeRobot numbers them.

- **Steps and angles.** An arm joint at the model's angle q reads Present_Position MID + round(q * 4096 / 2 pi), and its
  calibration's range is symmetric about MID, so LeRobot's 0 degrees is the model's 0 (`(steps - mid) * 360 / 4095`,
  LeRobot's own scale, 4095 where the encoder has 4096 steps). The jaw at angle g reads GRIP_MIN + round((g - GRIP_LO) *
  4096 / 2 pi), so the gripper's 0..100 spans its travel, GRIP_LO to GRIP_HI.
- **The calibration** (`calibration`) is the file LeRobot's `calibrate` writes for these servos: each joint's range
  symmetric about MID over its travel, the jaw's over its own, and the homing offsets the servos hold (RTB's: any small
  ones would do, since LeRobot reads positions less the offset; they are not 0 so that the offset's sign bit is read).
- **The body** (`spec`): Menagerie's SO-101 (Apache-2.0), unchanged, with the hand point the IK and the pilots work to.
- **The servos on the body** (`Servos`): `sense` writes each one's present position from its joint; `follow` puts their
  goals on the actuators for the coming step. Under physics basic a servo with its torque on holds its goal (held to the
  joint's limits) and one with it off goes limp: its actuator follows the joint, so only damping slows a fall. Under calibrated
  each is BAM's law (rtb/kits/sts3215_law.py), which reads the servo's P register and gives no torque with it off.
"""

from __future__ import annotations

import math
from typing import Sequence

import mujoco
import numpy as np

from ..mujoco.assets import menagerie_spec
from ..mujoco.robots.arm_ik import TCP
from .sts3215 import Servo
from .sts3215_law import SUPPLY_V, Law, actuator_setup, joint_setup

STEPS_PER_RAD = 4096.0 / (2.0 * math.pi)
MID = 2047  # an arm joint's 0: the middle of its calibrated range
GRIP_LO, GRIP_HI = -0.17, 1.74  # the jaw servo's travel (rad): gripper.pos 0..100
GRIP_MIN = 1424  # the jaw's range_min: its 0..100 spans the travel, GRIP_STEPS steps
GRIP_STEPS = round((GRIP_HI - GRIP_LO) * STEPS_PER_RAD)
HOMING_OFFSETS = (100, -150, 200, -50, 75, 30)  # servos 1 to 6 (the module's text)
JOINT_IDS = (1, 2, 3, 4, 5)  # shoulder pan, shoulder lift, elbow flex, wrist flex, wrist roll
GRIP_ID = 6


def spec(calibrated: bool) -> mujoco.MjSpec:
    """The arm's body (the module's text), its hand point the site `tcp` (arm_ik.py's `TCP`); with `calibrated`, physics calibrated's:
    each servo BAM's STS3215 (rtb/kits/sts3215_law.py), its actuator a torque the kit's law gives and its joint BAM's
    gearbox."""
    arm = menagerie_spec("robotstudio_so101", "so101")
    if calibrated:
        for actuator in arm.actuators:
            actuator_setup(actuator)
        for joint in arm.joints:
            joint_setup(joint)
    arm.body("gripper").add_site(name="tcp", pos=list(TCP), group=4)
    return arm


def entry(servo_id: int, homing_offset: int, range_min: int, range_max: int) -> dict:
    """One servo's entry in LeRobot's calibration file."""
    return {"id": servo_id, "drive_mode": 0, "homing_offset": homing_offset, "range_min": range_min,
            "range_max": range_max}


def calibration(joint_range: np.ndarray, names: Sequence[str]) -> dict[str, dict]:
    """The arm's entries in LeRobot's calibration file (the module's text), by `names`: the five joints', whose ranges
    (rad) are `joint_range`, then the gripper's."""
    cal = {}
    for i, name in enumerate(names[:len(JOINT_IDS)]):
        r = math.ceil(float(np.abs(joint_range[i]).max()) * STEPS_PER_RAD)
        cal[name] = entry(JOINT_IDS[i], HOMING_OFFSETS[i], MID - r, MID + r)
    cal[names[len(JOINT_IDS)]] = entry(GRIP_ID, HOMING_OFFSETS[GRIP_ID - 1], GRIP_MIN, GRIP_MIN + GRIP_STEPS)
    return cal


def sense(servos: dict[int, Servo], q: np.ndarray, kin) -> None:
    """The six's present positions from the joints' angles `q` (the simulation's qpos), in whole encoder steps; `kin` is
    the arm's kinematics (arm_ik.py's `ArmKinematics`), whose addresses say where the joints are."""
    for sid, jq in zip(JOINT_IDS, kin.jq):
        servos[sid].sense(MID + round(float(q[jq]) * STEPS_PER_RAD), 0)
    servos[GRIP_ID].sense(GRIP_MIN + round((float(q[kin.gq]) - GRIP_LO) * STEPS_PER_RAD), 0)


class Servos:
    """The arm's six servos on the body (the module's text): their register files by id (the kit's, which may hold more
    servos than the arm's), the arm's kinematics `kin` for its joints' addresses, and under physics calibrated each one's law,
    made from where its joint is now."""

    def __init__(self, servos: dict[int, Servo], kin, calibrated: bool):
        self.servos, self.kin = servos, kin
        self.dofs = np.array([*kin.jd, kin.gd])
        self._q_idx = tuple(int(q) for q in (*kin.jq, kin.gq))
        self._d_idx = tuple(int(d) for d in (*kin.jd, kin.gd))
        self._a_idx = tuple(int(a) for a in (*kin.act, kin.gact))
        self._lo = tuple(float(x) - 0.02 for x in kin.lo) + (GRIP_LO,)
        self._hi = tuple(float(x) + 0.02 for x in kin.hi) + (GRIP_HI,)
        self._ordered = tuple(servos[i] for i in (*JOINT_IDS, GRIP_ID))
        self.laws = [Law(float(kin.data.qpos[q])) for q in self._q_idx] if calibrated else []
        self.supply_v: float = SUPPLY_V
        self.probes = tuple((a, law.readout) for a, law in zip(self._a_idx, self.laws))

    def angular_controls(self):
        return () if self.laws else self._a_idx

    def sense(self) -> None:
        d, kin, s = self.kin.data, self.kin, self.servos
        if not self.laws:
            sense(s, d.qpos, kin)
            return
        # Under physics calibrated, write actual joint velocities and live motor telemetry (load, current, voltage, temp, overload)
        qpos, qvel = d.qpos, d.qvel
        for idx, sv in enumerate(self._ordered):
            q = float(qpos[self._q_idx[idx]])
            w = float(qvel[self._d_idx[idx]])
            if idx < 5:
                pos_steps = MID + round(q * STEPS_PER_RAD)
            else:
                pos_steps = GRIP_MIN + round((q - GRIP_LO) * STEPS_PER_RAD)
            sv.sense(pos_steps, round(w * STEPS_PER_RAD), self.laws[idx])

    def follow(self, dt: float) -> None:
        """The servos' goals on the actuators for the coming step of `dt` seconds (the module's text)."""
        d, kin = self.kin.data, self.kin
        if self.laws:
            qpos, qvel, ctrl = d.qpos, d.qvel, d.ctrl
            volts = self.supply_v
            inv_spr = 1.0 / STEPS_PER_RAD
            for idx, (law, sv) in enumerate(zip(self.laws, self._ordered)):
                servo = sv.snapshot()
                gs = servo.goal_steps()
                raw_g = (gs - MID) * inv_spr if idx < 5 else GRIP_LO + (gs - GRIP_MIN) * inv_spr
                lo, hi = self._lo[idx], self._hi[idx]
                g = lo if raw_g < lo else (hi if raw_g > hi else raw_g)
                ctrl[self._a_idx[idx]] = law.torque(
                    g,
                    float(qpos[self._q_idx[idx]]),
                    float(qvel[self._d_idx[idx]]),
                    servo.p_gain,
                    servo.torque,
                    dt,
                    acceleration=servo.acceleration_steps_s2 * inv_spr,
                    max_speed=abs(servo.goal_velocity()) * inv_spr,
                    max_torque_ratio=servo.max_torque_ratio,
                    current_limit_a=servo.protection_current_a,
                    overload_threshold=servo.overload_threshold,
                    protective_torque=servo.protective_torque_ratio,
                    protection_time_s=servo.protection_time_s,
                    volts=volts,
                )
        else:
            *arm, jaw = [servo.snapshot() for servo in self._ordered]
            goal = np.clip(np.array([(x.goal_steps() - MID) / STEPS_PER_RAD for x in arm]), kin.lo - 0.02, kin.hi + 0.02)
            jaw_goal = float(np.clip(GRIP_LO + (jaw.goal_steps() - GRIP_MIN) / STEPS_PER_RAD, GRIP_LO, GRIP_HI))
            held = np.array([x.torque for x in arm])
            d.ctrl[kin.act] = np.where(held, goal, d.qpos[kin.jq])
            d.ctrl[kin.gact] = jaw_goal if jaw.torque else float(d.qpos[kin.gq])
