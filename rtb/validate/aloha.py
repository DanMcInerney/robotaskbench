"""ALOHA's follower arms against a real pair's, from lerobot/aloha_static_cups_open (validate/extract/aloha). The leader
arms' commands, at 50 Hz, go to RTB's servos with the settings that Interbotix's driver and ALOHA leave, on bare arms at
nominal supply. Nothing is fitted. It measures joint motion, not contact or torque."""

from __future__ import annotations

import json
from contextlib import closing
from pathlib import Path

import mujoco
import numpy as np

from ..mujoco.robots import quick
from ..robots.aloha.arms import JOINTS
from ..robots.aloha.kit import NAMES, Kit
from .so101 import rows

PIN = "ae719b41f9d9e97a9047e16617ab39aeaa9e57e70744e8fdf3b7ae5a3289ef6a"
HZ = 50
ARMS = [i for i, name in enumerate(NAMES) if not name.endswith("gripper")]
JAWS = [i for i, name in enumerate(NAMES) if name.endswith("gripper")]


def replay(model, initial, commands):
    with closing(quick("aloha", {"camera": False})) as kit:
        data = mujoco.MjData(model)
        kit.bind(model, data, "robot/", np.random.default_rng(0))
        for name, q in zip(NAMES, initial, strict=True):
            side, _, joint = name.partition("_")
            if joint in JOINTS:
                data.joint(f"robot/{side}/{joint}").qpos[0] = q
        mujoco.mj_forward(model, data)
        kit.start(None, 0)
        predicted = np.empty_like(commands)
        predicted[0] = initial
        tick = 0
        for i, command in enumerate(commands[:-1], 1):
            kit.relay.send(json.dumps(dict(zip(NAMES, command, strict=True))).encode())
            while tick < round(i / (HZ * model.opt.timestep)):
                kit.control(data.time)
                mujoco.mj_step(model, data)
                tick += 1
            predicted[i] = list(kit.relay.joints().values())
        return predicted


def measure(path: Path, progress=None):
    spec = mujoco.MjSpec()
    kit = Kit({"camera": False})
    kit.build(spec, "robot/", (0, 0, 0), 0)
    model = spec.compile()
    metrics = [
        ("twelve-joint RMSE", "deg", lambda e: np.rad2deg(e[:, ARMS])),
        ("velocity RMSE (100 ms)", "deg/s", lambda e: np.rad2deg(e[5:, ARMS] - e[:-5, ARMS]) / .1),
        ("jaw RMSE", "% travel", lambda e: 100 * e[:, JAWS]),
    ]
    return rows(path, PIN, metrics, lambda initial, commands: replay(model, initial, commands), "aloha-cups-open", progress)
