"""An SO-101's arm against real ones, from cagataydev/so101-tic-tac-toe (validate/extract/so101). The operator's
commands, at 30 Hz, each follow the measurement of their frame. The arm is bare, at nominal supply, with no fitted time
shift and no calibration of its own. It measures joint motion, not contact or torque."""

from __future__ import annotations

import hashlib
from contextlib import closing
from pathlib import Path

import mujoco
import numpy as np

from ..kits.so101_arm import GRIP_HI, GRIP_LO, Servos
from ..mujoco.robots.arm_ik import ARM, GRIP
from ..mujoco.robots import quick
from ..robots.so101.kit import Kit
from .sources import Missing
from .table import Row, spread

PIN = "9e8f292e21fdaab1fe765087940f6ff4f8021692f67a197c0987a82f788901a0"
HZ = 30
KEYS = [f"{name}.pos" for name in (*ARM, GRIP)]


def replay(model, initial, commands):
    """With the registers of direct development."""
    with closing(quick("so101", {"camera": False})) as kit:
        data = mujoco.MjData(model)
        kit.bind(model, data, "robot/", np.random.default_rng(0))
        arm = kit.arm
        span = GRIP_HI - GRIP_LO
        data.qpos[arm.jq] = np.deg2rad(initial[:5])
        data.qpos[arm.gq] = GRIP_LO + initial[5] * span / 100
        kit.arm_servos = Servos(kit.servos, arm)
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
    spec = mujoco.MjSpec()
    kit = Kit({"camera": False})
    kit.build(spec, "robot/", (0, 0, 0), 0)
    model = spec.compile()
    metrics = [
        ("five-joint RMSE", "deg", lambda e: e[:, :5]),
        ("velocity RMSE (100 ms)", "deg/s", lambda e: (e[3:, :5] - e[:-3, :5]) / .1),
        ("jaw RMSE", "% travel", lambda e: e[:, 5]),
        *((f"{name} RMSE", "deg", lambda e, j=j: e[:, j]) for j, name in enumerate(ARM)),
    ]
    return rows(path, PIN, metrics, lambda initial, commands: replay(model, initial, commands), "so101-ttt", progress)


def rows(path: Path, pin: str, metrics, replay, source: str, progress=None) -> list[Row]:
    """A row for each of `metrics` over the extract's whole episodes: arrays of (frame, state then command, joint)."""
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != pin:
        raise Missing(f"{path} is missing or does not match its pin")
    errors = []
    with np.load(path, allow_pickle=False) as logs:
        for i, episode in enumerate(logs):
            if progress:
                progress(i, len(logs), episode)
            actual, commands = logs[episode].astype(float).transpose(1, 0, 2)
            pred = replay(actual[0], commands)
            errors.append([[np.sqrt(np.mean(metric(diff)**2)) for diff in (pred - actual, actual[0] - actual)]
                           for _, _, metric in metrics])
    n = len(errors)
    values = np.array(errors)  # episode, quantity, simulation or held pose
    return [Row("extract", name, None, *spread(values[:, j, 0]), *spread(values[:, j, 1]), unit, n, n, source)
            for j, (name, unit, _) in enumerate(metrics)]
