"""The Franka Research 3 on the real-time host (rtb/robots/franka_fr3/): RTB's controller behind Franka's interface, the
body and the two cameras. Franka's own examples are in test_drop_in.py. Nothing here is compared with a real FR3."""

from __future__ import annotations

import json
import re
from contextlib import closing

import fr3_tasks
import lerobot_stack as stack
import numpy as np
import pytest

from rtb.core.case import load_case
from rtb.core.root import REPO
from rtb.core.runner import refuse_void, run_episode
from rtb.hosts import docker_cli, gpus
from rtb.kits.wire import relayed
from rtb.mujoco.plant import MujocoPlant
from rtb.robots.franka_fr3.body import START
from rtb.robots.franka_fr3.camera import HZ as CAMERA_HZ
from rtb.robots.franka_fr3.realtime import CAMERA_LATENCY_S
from rtb.trial import trial as seal

CASES = REPO / "suites/standard/cases"
KITTING, PLUCK = CASES / "task-05-workshop-ft-kitting.yaml", CASES / "task-39-pendulum-3d-pluck.yaml"
HAND_KG = 0.73 + 0.072  # the hand, by Franka's figure, and the camera on it

SOLVER = r"""
import atexit, json, math, os, socket, struct, subprocess, sys, time
import pylibfranka as f

host, out = os.environ["ROBOT_HOST"], {}
atexit.register(lambda: print("OUT " + json.dumps(out), flush=True))
JOINT = f.ControllerMode.JointImpedance


def attempt(call):
    try:
        return call()
    except Exception as e:
        return f"{type(e).__name__}: {e}"


# a client of another version, by its first message alone
with socket.create_connection((host, 1337)) as old:
    old.sendall(struct.pack("<IIIHH", 0, 1, 16, 9, 5555))
    out["version_9"] = old.recv(100)[12]
robot = f.Robot(host, f.RealtimeConfig.kIgnore)
out["second_client"] = attempt(lambda: str(f.Robot(host, f.RealtimeConfig.kIgnore)))
s = robot.read_once()
out["rest"] = dict(q=list(s.q), dq=list(s.dq), pose=list(s.O_T_EE), mass=[s.m_ee, s.m_load, s.m_total],
                   wrench=list(s.O_F_ext_hat_K), mode=str(s.robot_mode), errors=str(s.current_errors))


def joints(make, seconds=1.0, silent=None, kind="joint_position", command=f.JointPositions):
    control = getattr(robot, f"start_{kind}_control")(*([] if kind == "torque" else [JOINT]))
    state, period = control.readOnce()
    first, t = list(state.q), 1e-3
    while True:
        asked = command(make(t, first))
        if silent and t > silent:
            time.sleep(0.05)
            silent = None
        asked.motion_finished = t >= seconds
        control.writeOnce(asked)
        if t >= seconds:
            return "finished"
        state, period = control.readOnce()
        t += period.to_sec()


def still(t, q):
    return list(q)


def first_joint(by):
    return lambda t, q: [q[0] + by(t), *q[1:]]


torque, speed = dict(kind="torque", command=f.Torques), dict(kind="joint_velocity", command=f.JointVelocities)
out["still"] = attempt(lambda: joints(still))
out["rules"] = {}
for name, make, how in (
        ("jump", first_joint(lambda t: 0.01 * (t > 0.3)), {}),
        ("elsewhere", first_joint(lambda t: 0.05), {}),
        ("too_fast", first_joint(lambda t: 2.0 * max(0.0, t - 0.6 * (1 - math.exp(-t / 0.6)))), dict(seconds=3.0)),
        ("silent", still, dict(silent=0.3)),
        ("torque_jump", lambda t, q: [5.0 * (t > 0.3), *[0.0] * 6], torque),
        ("speed_jump", lambda t, q: [0.5 * (t > 0.3), *[0.0] * 6], speed),
        ("ends_moving", first_joint(lambda t: 0.2 * t * t), {})):
    said = attempt(lambda: joints(make, **how))
    mode = str(robot.read_once().robot_mode)
    again = attempt(lambda: joints(still, 0.1))
    robot.automatic_error_recovery()
    out["rules"][name] = [said, mode, again, str(robot.read_once().robot_mode)]
out["stiffness"] = attempt(lambda: robot.set_joint_impedance([1e5] * 7))
out["frame"] = attempt(lambda: robot.set_EE([1.0] * 16))

# folded into itself, where it is stopped, and out again
def towards(goal):
    return lambda t, q: [a + (b - a) * (1 - math.cos(math.pi * min(1.0, t / 4.0))) / 2 for a, b in zip(q, goal)]


begin = list(robot.read_once().q)
out["folds"] = attempt(lambda: joints(towards([*begin[:3], -2.95, 0.0, 0.6, begin[6]]), 4.0))
robot.automatic_error_recovery()
out["unfolds"] = attempt(lambda: joints(towards(begin), 4.0))

# half a kilogram said to be in the hand that isn't: the wrench is short of its weight, and it holds still all the same
unloaded = robot.read_once().O_F_ext_hat_K[2]
robot.set_load(0.5, [0.0, 0.0, 0.0], [0.001, 0, 0, 0, 0.001, 0, 0, 0, 0.001])
time.sleep(0.5)
[robot.read_once() for _ in range(2)]
s = robot.read_once()
out["load"] = dict(mass=s.m_total, up=s.O_F_ext_hat_K[2] - unloaded, still=attempt(lambda: joints(still)))
robot.set_load(0.0, [0.0] * 3, [0.0] * 9)


# down onto the bench, at the arm's own left, and stopped by its reflex
def lower(down, seconds):
    control = robot.start_cartesian_pose_control(JOINT)
    state, period = control.readOnce()
    first, t = list(state.O_T_EE_c), 1e-3
    while True:
        pose = list(first)
        pose[14] -= down * (1 - math.cos(math.pi * min(1.0, t / seconds))) / 2
        asked = f.CartesianPose(pose)
        asked.motion_finished = t >= seconds
        control.writeOnce(asked)
        if t >= seconds:
            return "finished"
        state, period = control.readOnce()
        t += period.to_sec()


robot.set_collision_behavior([20.0] * 7, [20.0] * 7, [10.0] * 6, [20.0] * 6)
turn = lambda t, q: [q[0] + (1.45 - q[0]) * (1 - math.cos(math.pi * min(1.0, t / 4.0))) / 2, *q[1:]]
out["aside"] = attempt(lambda: joints(turn, 4.0))
said = attempt(lambda: lower(0.55, 6.0))
s = robot.read_once()
out["contact"] = dict(said=said, pose=list(s.O_T_EE), collision=list(s.cartesian_collision))
time.sleep(0.3)
[robot.read_once() for _ in range(2)]
out["contact"]["eased"] = robot.read_once().O_F_ext_hat_K[2]
robot.automatic_error_recovery()
out["up"] = attempt(lambda: lower(-0.10, 2.0))

# both cameras, and the 1 kHz control beside them
WATCH = '''
import json, time
import rclpy
from sensor_msgs.msg import Image
rclpy.init()
node = rclpy.create_node("viewer")
seen = {"/camera/" + t: [] for t in ("front/color/image_raw", "front/aligned_depth_to_color/image_raw", "wrist/color/image_raw")}
size = {}
def heard(topic):
    def take(msg):
        seen[topic].append((msg.header.stamp.sec + msg.header.stamp.nanosec / 1e9, time.time()))
        size[topic] = [msg.width, msg.height, msg.encoding, msg.header.frame_id, len(msg.data)]
    return take
for topic in seen:
    node.create_subscription(Image, topic, heard(topic), 10)
end = time.monotonic() + 9.0
while time.monotonic() < end:
    rclpy.spin_once(node, timeout_sec=0.05)
out = {}
for topic, rows in seen.items():
    rows = [r for r in rows if r[1] > rows[-1][1] - 5.0] if rows else rows
    out[topic] = dict(n=len(rows), size=size.get(topic), stamps=len({r[0] for r in rows}),
                      soonest=min((b - a for a, b in rows), default=None), late=max((b - a for a, b in rows), default=None))
print(json.dumps(out))
'''
viewer = subprocess.Popen([sys.executable, "-c", WATCH], stdout=subprocess.PIPE, text=True)
time.sleep(3.0)
control = robot.start_joint_position_control(JOINT)
state, period = control.readOnce()
held, n, owed, gap, worst = list(state.q), 0, 0, 0, 1.0
begun = time.monotonic()
while time.monotonic() < begun + 5.0:
    asked = f.JointPositions(held)
    control.writeOnce(asked)
    state, period = control.readOnce()
    n, owed = n + 1, owed + round(period.to_sec() * 1e3)
    gap, worst = max(gap, period.to_sec()), min(worst, state.control_command_success_rate) if n > 200 else worst
asked.motion_finished = True
control.writeOnce(asked)
out["cameras"] = json.loads(viewer.communicate(timeout=30)[0])
out["beside"] = dict(states=n, cycles=owed, gap=gap, success=worst)
subprocess.run(["rtb-task", "close"], capture_output=True)
"""


@pytest.fixture(scope="module")
def images():
    if not docker_cli.docker_ready():
        pytest.skip("no Docker")
    seal.build("world", "agent", "proxy")
    seal.build("franka_fr3")
    if gpus.chosen() == gpus.CPU:
        pytest.skip("Docker cannot give a container the GPU")


@pytest.mark.manual
@pytest.mark.stack
def test_its_interface_keeps_frankas_rules_with_both_cameras_beside_it(images, tmp_path):
    """From a solver's box: the state at rest; the refusals of Franka's own, by its error names, each with no motion
    until a recovery; a contact that stops it; a weight declared at the hand; and both cameras at their rate beside the
    1 kHz control on the same wire, which loses no more than a packet in a hundred."""
    case = load_case(KITTING).legs()[0]
    path = tmp_path / "bench.yaml"
    path.write_text(case.model_dump_json(exclude_none=True, exclude={"part"}), encoding="utf-8")
    text, result, run = stack.counted_episode(tmp_path, "franka_fr3", SOLVER, case=path, limit_s=300.0)
    out = json.loads(stack.said(text, "OUT"))
    assert out["version_9"] == 1 and "TCP connection got interrupted" in out["second_client"]

    rest = out["rest"]
    assert rest["mode"] == "RobotMode.Idle" and rest["errors"] == "[]"
    assert np.allclose(rest["q"], START, atol=0.002) and np.abs(rest["dq"]).max() < 0.005
    assert np.allclose(rest["pose"][12:15], (0.307, 0.0, 0.487), atol=0.002)  # Franka's first pose, and its hand 0.1034 m on
    assert np.abs(rest["wrench"][:3]).max() < 1.5 and np.abs(rest["wrench"][3:]).max() < 0.5
    assert np.allclose(rest["mass"], (HAND_KG, 0.0, HAND_KG), atol=1e-3)

    broken = {name: re.findall(r"[a-z_]{12,}", said.split("[")[-1]) for name, (said, *_) in out["rules"].items()}
    assert {name: set(rules) for name, rules in broken.items()} == {
        "jump": {"joint_motion_generator_velocity_limits_violation", "joint_motion_generator_velocity_discontinuity",
                 "joint_motion_generator_acceleration_discontinuity"},
        "elsewhere": {"joint_position_motion_generator_start_pose_invalid"},
        "too_fast": {"joint_motion_generator_velocity_limits_violation"},
        "silent": {"communication_constraints_violation"},
        "torque_jump": {"controller_torque_discontinuity"},
        "speed_jump": {"joint_motion_generator_velocity_discontinuity", "joint_motion_generator_acceleration_discontinuity"},
        "ends_moving": {"joint_motion_generator_velocity_discontinuity"}}
    for _, mode, again, recovered in out["rules"].values():
        assert mode == "RobotMode.Reflex" and recovered == "RobotMode.Idle"
        assert 'command not possible in the current mode ("Reflex")' in again
    assert all("invalid argument" in out[name] for name in ("stiffness", "frame"))
    assert "self_collision_avoidance_violation" in out["folds"]
    assert out["still"] == out["unfolds"] == out["aside"] == out["up"] == out["load"]["still"] == "finished"

    assert abs(out["load"]["mass"] - HAND_KG - 0.5) < 1e-3
    assert abs(out["load"]["up"] + 0.5 * 9.81) < 0.5  # as if something held it up

    # the fingers' ends, 9 mm beyond the end effector, stop on the bench, which the arm's foot stands on
    assert "cartesian_reflex" in out["contact"]["said"] and out["contact"]["collision"][2] == 1.0
    assert abs(out["contact"]["pose"][14] - 0.009) < 0.006 and abs(out["contact"]["eased"]) < 15.0, out["contact"]

    assert {topic: seen["size"][:3] for topic, seen in out["cameras"].items()} == {
        "/camera/front/color/image_raw": [640, 360, "rgb8"], "/camera/wrist/color/image_raw": [640, 360, "rgb8"],
        "/camera/front/aligned_depth_to_color/image_raw": [640, 360, "16UC1"]}
    for topic, seen in out["cameras"].items():
        assert seen["n"] == seen["stamps"] and abs(seen["n"] - 5 * CAMERA_HZ) <= 2, (topic, seen)
        assert CAMERA_LATENCY_S - 0.002 < seen["soonest"] and seen["late"] < CAMERA_LATENCY_S + 0.08, (topic, seen)
    beside = out["beside"]
    assert abs(beside["cycles"] - 5000) < 25 and beside["states"] > 0.99 * beside["cycles"] and beside["gap"] < 0.02, beside
    assert beside["success"] >= 0.8, beside


@pytest.mark.manual
@pytest.mark.parametrize("robot", ["franka_fr3"])  # so its stack is given it (tests/world_lane.py)
@pytest.mark.parametrize("path", [KITTING, PLUCK], ids=["kitting", "pluck"])
def test_its_missions_can_be_done_on_the_real_clock(robot, path, tmp_path):
    """Through libfranka, by a script that is told where everything is (fr3_tasks.py)."""
    with closing(MujocoPlant(render=False)) as plant:
        result = refuse_void(run_episode(plant, relayed(load_case(path)), 0, fr3_tasks.Script(plant), out_dir=tmp_path / "run",
                                         clock="realtime"))
    assert result["success"] is True, result["score"]
