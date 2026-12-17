"""Unfitted SO-101 trajectories from cagataydev/so101-tic-tac-toe (see validate/extract/so101).

Replay the published split at 30 Hz on the bare arm at nominal supply. The operator's command
at frame i follows that frame's measurement. There is no table, grasped piece, fitted time shift
or per-device calibration. This measures transfer of joint motion, not contact or torque.
"""

from __future__ import annotations

import hashlib
from contextlib import closing
from pathlib import Path

import mujoco
import numpy as np

from ..kits.so101_arm import GRIP_HI, GRIP_LO, Servos
from ..mujoco.robots.arm_ik import ARM, GRIP
from ..mujoco.robots.direct_dev import make_direct_dev_adapter
from ..robots.so101.kit import Kit
from .sources import Missing
from .table import Row, spread

PIN = "9e8f292e21fdaab1fe765087940f6ff4f8021692f67a197c0987a82f788901a0"
HZ = 30
KEYS = [f"{name}.pos" for name in (*ARM, GRIP)]


def replay(model, initial, commands):
    """One initial pose, then commands alone. Use the same follower registers as direct development."""
    with closing(make_direct_dev_adapter("so101", {"camera": False})) as kit:
        kit.physics = "calibrated"
        data = mujoco.MjData(model)
        kit.bind(model, data, "robot/", np.random.default_rng(0))
        arm = kit.arm
        span = GRIP_HI - GRIP_LO
        data.qpos[arm.jq] = np.deg2rad(initial[:5])
        data.qpos[arm.gq] = GRIP_LO + initial[5] * span / 100
        kit.arm_servos = Servos(kit.servos, arm, True)
        mujoco.mj_forward(model, data)
        kit.start(None, 0)
        predicted = np.empty_like(commands)
        predicted[0] = initial
        tick = 0
        for i, command in enumerate(commands[:-1], 1):
            ack = kit.command({"verb": "send_action", **dict(zip(KEYS, command, strict=True))}, data.time)
            if not ack["ok"]:
                raise ValueError(f"frame {i - 1} at {data.time:.3f} s: {ack}")
            while tick < round(i / (HZ * model.opt.timestep)):
                kit.control(data.time)
                mujoco.mj_step(model, data)
                tick += 1
            kit.observe_state()  # drain the follower link without feeding it back
            predicted[i, :5] = np.rad2deg(data.qpos[arm.jq])
            predicted[i, 5] = (data.qpos[arm.gq] - GRIP_LO) * 100 / span
        return predicted


def measure(path: Path, progress=None):
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != PIN:
        raise Missing("SO-101 held-out recording is missing or does not match its pin")
    spec = mujoco.MjSpec()
    kit = Kit({"camera": False})
    kit.physics = "calibrated"
    kit.build(spec, "robot/", (0, 0, 0), 0)
    model = spec.compile()
    metrics = [
        ("five-joint RMSE", "deg", lambda e: e[:, :5]),
        ("velocity RMSE (100 ms)", "deg/s", lambda e: (e[3:, :5] - e[:-3, :5]) / .1),
        ("jaw RMSE", "% travel", lambda e: e[:, 5]),
        *((f"{name} RMSE", "deg", lambda e, j=j: e[:, j]) for j, name in enumerate(ARM)),
    ]
    errors = []
    with np.load(path, allow_pickle=False) as logs:
        for i, episode in enumerate(logs):
            if progress:
                progress(i, len(logs), episode)
            actual, commands = logs[episode].astype(float).transpose(1, 0, 2)
            pred = replay(model, actual[0], commands)
            errors.append([[np.sqrt(np.mean(metric(diff)**2)) for diff in (pred - actual, actual[0] - actual)]
                           for _, _, metric in metrics])
    n = len(errors)
    values = np.array(errors)  # episode, quantity, simulation or held pose
    return [Row("extract", name, None, *spread(values[:, j, 0]), *spread(values[:, j, 1]), unit, n, n, "so101-ttt")
            for j, (name, unit, _) in enumerate(metrics)]
