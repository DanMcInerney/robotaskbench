"""LeKiwi's interface script: about 150 actions of 30 kinds through LeRobot's own `LeKiwiClient`, run unchanged against
RTB and a real LeKiwi while `rtb dev record lekiwi` logs them. It imports
only the maker's SDK, `lerobot[lekiwi]==0.6.1`, which needs PyTorch and cannot share RTB's environment (LeRobot pins
Pillow < 13): run it in an environment of its own (the agent's image, or a venv), with the robot at ROBOT_HOST:

    rtb dev record lekiwi --robot-host LEKIWI_IP --case CASE --out lekiwi.jsonl -- /path/to/lerobot-venv/python \\
        rtb/conform/scripts/lekiwi.py

LeRobot's loop observes, then acts, here 10 times a second. In order: the first observation at `connect`, a second of
silence, what the host drops or clamps (no base keys, no arm target, an unknown joint, the gripper past 100, a joint
that is not a number, a base speed past what the wheels can turn, text that is not JSON, JSON that is not an object),
each joint moved 5 degrees from where it stands and back, the gripper, the base forward, left and turning, and then
silence, which the host's watchdog answers by stopping the base after 0.5 s. LeRobot 0.6.1's host drops an action with
no arm target (its write of no goals raises), so every action that should move the base holds the arm where it stood
(`ARM`), as LeRobot's teleoperation sends the arm's targets with every action. The robot needs 1 m clear around it; the
base moves about 0.1 m each way, and the arm only 5 degrees a joint from where it is.
"""

import math
import os
import time

from lerobot.robots.lekiwi import LeKiwiClient, LeKiwiClientConfig

STILL = {"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0}
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
HZ = 10

robot = LeKiwiClient(LeKiwiClientConfig(remote_ip=os.environ["ROBOT_HOST"], id="rtb_interface"))


def hold(seconds: float, action: dict | None = None) -> dict:
    """LeRobot's loop for `seconds`: observe, then send `action` (if any); the last observation's state."""
    end, seen = time.perf_counter() + seconds, {}
    while time.perf_counter() < end:
        step = time.perf_counter()
        seen = robot.get_observation()
        if action is not None:
            robot.send_action(action)
        time.sleep(max(0.0, 1 / HZ - (time.perf_counter() - step)))
    state = {k: round(float(v), 2) for k, v in seen.items() if k.endswith((".pos", ".vel"))}
    print(f"{action} -> {state}", flush=True)
    return state


robot.connect()  # waits for the first observation
start = hold(1.0)
ARM = {k: v for k, v in start.items() if k.endswith(".pos")}  # the arm where it stands
hold(0.5, {"arm_gripper.pos": 50.0})  # no base keys: the host's robot raises, the action is dropped
hold(0.5, {**STILL, "x.vel": 0.1})  # no arm target: the host's write of no goals raises, the action is dropped
hold(0.5, {**STILL, "arm_bogus.pos": 10.0})  # a joint the robot does not have
hold(0.5, {**STILL, "arm_gripper.pos": 150.0})  # past the gripper's 100
hold(0.5, {**STILL, "arm_gripper.pos": math.nan})  # not a number (JSON's NaN)
hold(0.2, {**ARM, **STILL, "x.vel": 2.0})  # past the wheels' 3000 steps/s: LeRobot slows all three together
hold(0.5, {**ARM, **STILL})
robot.zmq_cmd_socket.send_string("not json")  # the SDK's own socket, as `send_action` uses it
hold(0.3)
robot.zmq_cmd_socket.send_string("[1, 2]")
hold(0.3)
for joint in JOINTS:
    key = f"arm_{joint}.pos"
    hold(0.5, {**STILL, key: start[key] + 5.0})
    hold(0.5, {**STILL, key: start[key]})
hold(0.5, {**STILL, "arm_gripper.pos": start["arm_gripper.pos"] + 20.0})
hold(0.5, {**STILL, "arm_gripper.pos": start["arm_gripper.pos"]})
hold(1.0, {**ARM, **STILL, "x.vel": 0.1})
hold(1.0, {**ARM, **STILL, "x.vel": -0.1})
hold(1.0, {**ARM, **STILL, "y.vel": 0.1})
hold(1.0, {**ARM, **STILL, "y.vel": -0.1})
hold(1.0, {**ARM, **STILL, "theta.vel": 30.0})
hold(1.0, {**ARM, **STILL, "theta.vel": -30.0})
hold(0.5, {**ARM, **STILL, "x.vel": 0.1})
hold(1.5)  # silence: the watchdog stops the base after 0.5 s
robot.disconnect()
