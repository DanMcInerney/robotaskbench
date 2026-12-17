"""The SO-101's wire in a sealed episode (rtb/robots/so101/realtime.py, rtb/robots/so101/wire.py): the arm's PC, reached
as `ABOUT` tells a solver, the steps the agent's own (tests/lerobot_stack.py: the login, the camera's snapshot and its
delay, as for the B601).

- **LeRobot's follower** (`ARM`, a login's program as the link's text gives it): LeRobot 0.6.1's own `SO101Follower`
  connects with no calibration asked and meets the bus, and the arm lies limp as its servos leave it at power-on, read as
  LeRobot read it in the fixture's recording (tests/so101_follower.py's `OBSERVED`: the shoulder on its stop, the
  gripper on the board against it). `send_action` holds it, unfolds the elbow to the pilot's `REST`, which takes the
  gripper off the board and the shoulder before anything else moves (rtb/robots/so101/kit.py's `unfolded`), then turns
  the shoulder pan 20 degrees; each servo's own reading ends within a few steps of its target, as each held its goal
  to within half a step in process (2 December 2026). `disconnect` turns the servos' torque off.
An original episode and a calibrated lab episode; `rtb dev test --manual` alone runs it.
"""

from __future__ import annotations

import json
import os

import lerobot_stack as stack
import pytest
from so101_follower import OBSERVED, to_value

from rtb.hosts import docker_cli
from rtb.kits.so101_arm import MID, STEPS_PER_RAD
from rtb.robots.so101 import realtime as pc
from rtb.robots.so101.kit import REST, SHEET
from rtb.robots.so101.wire import CAMERA_SNAPSHOT
from rtb.trial import trial as seal

PAN_DEG = 20.0  # the login's second move: the shoulder pan, with the gripper off the board
ELBOW_DEG = round(to_value("elbow_flex", MID + round(float(REST[2]) * STEPS_PER_RAD)), 1)  # the first: REST's elbow
REACH_DEG = 0.5  # each servo's reading at the end, from its target: about six of its steps
LIMP_OFF_DEG = 1.0  # each joint's first reading from the recording's, as the arm lies at power-on


@pytest.fixture(scope="module")
def images():
    if not docker_cli.docker_ready():
        pytest.skip("no Docker")
    run_id = os.environ.get("PYTEST_XDIST_TESTRUNUID")
    seal.build("world", "agent", "proxy", once=run_id)
    seal.build("so101", once=run_id)


# A login's program, as the link's text gives it: LeRobot's follower on the PC's bus, the elbow unfolded, then the pan
# turned, the rest held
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


@pytest.mark.parametrize("profile", [None, "lab"])
@pytest.mark.manual  # a slow real-time stack with a renderer: `rtb dev test --manual` alone runs it (rtb/testing/suite.py)
@pytest.mark.stack(lane="seal", robots=("so101",))
def test_a_login_drives_the_arm_with_lerobots_own_follower_and_the_camera_reaches_the_agents_computer(images, tmp_path, profile):
    """The module's text."""
    text, result, run = stack.counted_episode(tmp_path, "so101", stack.agent(pc, CAMERA_SNAPSHOT, ARM), profile=profile)
    stack.check_login(text, pc)
    first, reached = json.loads(stack.said(text, "FIRST")), json.loads(stack.said(text, "REACHED"))
    assert sorted(first) == sorted(reached) == sorted(OBSERVED), first
    assert all(abs(first[k] - v) < LIMP_OFF_DEG for k, v in OBSERVED.items()), first  # limp as it lay at power-on
    # A P-only STS at 16 under gravity sags. The pan below remains unloaded on either arm.
    elbow_limit = 8.0 if profile else REACH_DEG
    assert abs(reached["elbow_flex.pos"] - ELBOW_DEG) < elbow_limit, (first, reached)
    assert abs(reached["shoulder_pan.pos"] - (first["shoulder_pan.pos"] + PAN_DEG)) < REACH_DEG, (first, reached)
    stack.check_camera(text, result, run, pc, SHEET)
