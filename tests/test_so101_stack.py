"""The SO-101's PC in a sealed episode, reached as its link's text tells a solver: LeRobot's own `SO101Follower` drives
the arm, which lies limp at power-on, and the camera's picture reaches the agent's computer."""

import json
import math

import lerobot_stack as stack
import mujoco
import pytest
from so101_follower import NAMES, OBSERVED, to_value

from rtb.hosts import docker_cli
from rtb.kits.so101_arm import MID, STEPS_PER_RAD
from rtb.kits.sts3215_law import ERROR_GAIN, KT, R_OHM, SUPPLY_V
from rtb.robots.so101 import kit as so101
from rtb.robots.so101 import realtime as pc
from rtb.robots.so101.wire import CAMERA_SNAPSHOT
from rtb.trial import trial as seal

PAN_DEG = 20.0  # the login's second move: the shoulder pan, with the gripper off the board
ELBOW_DEG = round(to_value("elbow_flex", MID + round(float(so101.REST[2]) * STEPS_PER_RAD)), 1)  # the first: REST's elbow
REACH_DEG = 0.5  # each servo's reading at the end, from where it should be: about six of its steps
LIMP_OFF_DEG = 1.0  # each joint's first reading from the recording's, as the arm lies at power-on


@pytest.fixture(scope="module")
def images():
    if not docker_cli.docker_ready():
        pytest.skip("no Docker")
    seal.build("world", "agent", "proxy")
    seal.build("so101")


# A login's program: the elbow unfolded, which takes the gripper off the board, then the pan turned, the rest held
ARM = f"""
import json, time
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

robot = SO101Follower(SO101FollowerConfig(port="{pc.BUS_PORT}", id="{pc.ROBOT_ID}"))
robot.connect()
first = robot.get_observation()
lifted = {{**first, "elbow_flex.pos": {ELBOW_DEG}}}
turned = {{**lifted, "shoulder_pan.pos": first["shoulder_pan.pos"] + {PAN_DEG}}}
for goal in (lifted, turned):
    end = time.monotonic() + 1.5
    while time.monotonic() < end:
        robot.send_action(goal)
        robot.get_observation()
        time.sleep(1 / 30)
reached = robot.get_observation()
robot.disconnect()
print("FIRST", json.dumps(first))
print("REACHED", json.dumps(reached))
"""


def sag_deg(angles: dict) -> float:
    """How far gravity holds the elbow off its goal. The servo has no integral, so it bears a load only by being off its goal:
    LeRobot's P gain of 16, by the C001's bench figures (rtb/kits/sts3215_law.py)."""
    scene = mujoco.MjSpec()
    kit = so101.Kit({})
    kit.build(scene, "robot/", (0.0, 0.0, 0.0), 0.0)
    model = scene.compile()
    data = mujoco.MjData(model)
    for name in NAMES[:5]:
        data.joint(f"robot/{name}").qpos[0] = math.radians(angles[f"{name}.pos"])
    mujoco.mj_forward(model, data)
    nm_per_rad = 16 * ERROR_GAIN * KT * SUPPLY_V / R_OHM
    return -math.degrees(data.joint("robot/elbow_flex").qfrc_bias[0] / nm_per_rad)


@pytest.mark.parametrize("profile", [None, "lab"])
@pytest.mark.manual
@pytest.mark.stack
def test_a_login_drives_the_arm_with_lerobots_own_follower_and_the_camera_reaches_the_agents_computer(images, tmp_path, profile):
    text, result, run = stack.counted_episode(tmp_path, "so101", stack.agent(pc, CAMERA_SNAPSHOT, ARM), profile=profile)
    stack.check_login(text, pc)
    first, reached = json.loads(stack.said(text, "FIRST")), json.loads(stack.said(text, "REACHED"))
    assert sorted(first) == sorted(reached) == sorted(OBSERVED), first
    assert all(abs(first[k] - v) < LIMP_OFF_DEG for k, v in OBSERVED.items()), first  # limp as it lay at power-on
    off = reached["elbow_flex.pos"] - ELBOW_DEG
    assert abs(off) < 8.0 if profile else abs(off - sag_deg(reached)) < REACH_DEG, (first, reached)
    assert abs(reached["shoulder_pan.pos"] - (first["shoulder_pan.pos"] + PAN_DEG)) < REACH_DEG, (first, reached)
    stack.check_camera(text, result, run, pc, so101.SHEET)
