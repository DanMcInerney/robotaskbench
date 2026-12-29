"""A robot whose maker publishes no program for its motors' controller. RTB's own (C++, in the robot's container) swaps a
frame with the body over an SPI node: a magic word, a count, then float32 values. The physics answers it (a `Mailbox`),
so such a robot has no devices module. The frame is RTB's own, and a solver never sees it.

A robot's `bus.py` has its frame's figures, its `Body` senses and is asked, and its `Kit` makes the body as `robot`."""

from __future__ import annotations

import struct

import mujoco
import numpy as np

from rtb.hosts.realtime.kit import RealtimeKit

HEAD = struct.Struct("<II")


def up(magic: int, ms: int, *values: np.ndarray) -> bytes:
    return HEAD.pack(magic, ms & 0xFFFFFFFF) + np.concatenate(values).astype("<f4").tobytes()


def down(magic: int, frame: bytes, drives: int, columns: int, at: int = HEAD.size) -> tuple[int, np.ndarray] | None:
    """The controller's count of its commands, and a row (q, dq, torque, kp, kd, and what else) for each drive, from byte
    `at`. None for another's frame, or one no motor can act on: a gain below zero would break the physics."""
    found, count = HEAD.unpack_from(frame)
    asked = np.frombuffer(frame, "<f4", drives * columns, at).reshape(-1, columns).astype(float)
    return (count, asked) if found == magic and np.isfinite(asked).all() and (asked[:, 3:] >= 0).all() else None


def driven(spec: mujoco.MjSpec, step_ns: int) -> mujoco.MjSpec:
    """Each of its actuators a torque, a spring and a damper, as the controller's frame has them, stepped at its rate."""
    spec.option.timestep, spec.option.integrator = step_ns / 1e9, mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    for a in spec.actuators:
        a.gaintype, a.biastype = mujoco.mjtGain.mjGAIN_FIXED, mujoco.mjtBias.mjBIAS_AFFINE
        a.gainprm, a.biasprm = [1.0] + [0.0] * 9, [0.0] * 10
        a.inheritrange, a.ctrllimited = 0.0, mujoco.mjtLimited.mjLIMITED_FALSE
    for key in list(spec.keys):
        spec.delete(key)
    return spec


class Body:
    """The far end of the bus: `publish` and `command` are the mailbox's (rtb/hosts/realtime/mailbox.py). A robot's own
    gives `publish`, `ask` and `down`, its frame's. `joints` are the motors', in the frame's order."""

    told: tuple | None = None  # what the newest frame said
    count = commands = refused = 0

    def __init__(self, model, data, rng: np.random.Generator, joints):
        self.model, self.data, self.rng = model, data, rng
        ids = [model.joint(name).id for name in joints]
        self.q, self.v = model.jnt_qposadr[ids], model.jnt_dofadr[ids]
        by_joint = {int(model.actuator_trnid[a, 0]): a for a in range(model.nu)
                    if model.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT}
        self.motors = np.array([by_joint[j] for j in ids])

    def command(self, path: str, frame: bytes, t_ns: int) -> None:
        got = self.down(frame)
        if got is None:
            self.refused += 1
            return
        count, *asked = got
        self.commands += count != self.count
        self.count = count
        self.ask(*asked)

    def ask(self, asked: np.ndarray) -> None:
        q, dq, torque, kp, kd = asked.T[:5]
        self.data.ctrl[self.motors] = kp * q + kd * dq + torque
        self.model.actuator_biasprm[self.motors, 1] = -kp
        self.model.actuator_biasprm[self.motors, 2] = -kd


class MotorBusKit(RealtimeKit):
    robot: Body  # made in `bind`

    def mailboxes(self):
        return self.robot

    def own_report(self) -> dict:
        return {**super().own_report(), "body": {"commands": self.robot.commands, "refused": self.robot.refused}}
