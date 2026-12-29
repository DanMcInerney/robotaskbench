"""The reBot B601-DM's PC in a sealed episode, reached as its link's text tells a solver: LeRobot's follower drives the
arm, which lies limp at power-on, and the camera's picture reaches the agent's computer."""

import json

import lerobot_stack as stack
import pytest

from rtb.hosts import docker_cli
from rtb.robots.b601 import realtime as pc
from rtb.robots.b601.kit import SHEET
from rtb.robots.b601.wire import CAMERA_SNAPSHOT
from rtb.trial import trial as seal

PAN_DEG = 20.0  # the login's move: the shoulder pan, which carries no weight
REACH_DEG = 1.0  # its motor's feedback at the end, from the target
LIMP_WRIST_DEG, LIMP_OFF_DEG = 50.0, 3.0  # the wrist's flex as the arm lies at power-on (arm.py's `limp`), give or take


@pytest.fixture(scope="module")
def images():
    if not docker_cli.docker_ready():
        pytest.skip("no Docker")
    seal.build("world", "agent", "proxy")
    seal.build("b601")


def check_devices(depth: bool) -> str:
    """The bus is one program's at a time, and the camera gives the case's streams, by Intel's own calls."""
    lock = """import fcntl, os, signal, sys, termios
fd = os.open(sys.argv[1], os.O_RDWR | os.O_NOCTTY)
fcntl.ioctl(fd, termios.TIOCEXCL)
print("ready", flush=True)
signal.pause()"""
    return f"""
import errno, numpy as np, os, subprocess, sys
import pyrealsense2 as rs
port = "{pc.BUS_PORT}"
owner = subprocess.Popen([sys.executable, "-c", {lock!r}, port], stdout=subprocess.PIPE)
try:
    assert owner.stdout.readline().strip() == b"ready"
    try:
        os.open(port, os.O_RDWR | os.O_NOCTTY)
    except OSError as exc:
        assert exc.errno == errno.EBUSY
    else:
        raise AssertionError("live owner lost exclusivity")
finally:
    owner.kill()
    owner.wait()

asked, camera = rs.config(), rs.pipeline()
asked.enable_device("{pc.CAMERA_SERIAL}")
asked.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, 30)
if {depth}:
    asked.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
started = camera.start(asked)
lens = started.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
assert 432 < lens.fx == lens.fy < 434 and (lens.ppx, lens.ppy) == (320, 240)
seen = set()
for _ in range(90):
    frames = camera.wait_for_frames(3000)
    assert np.asanyarray(frames.get_color_frame().get_data()).shape == (480, 640, 3)
    stamp = frames.get_color_frame().get_timestamp()
    assert not seen or stamp >= max(seen)
    if {depth}:
        depth = np.asanyarray(frames.get_depth_frame().get_data())
        assert depth.dtype == np.uint16 and depth.shape == (480, 640) and frames.get_depth_frame().get_timestamp() == stamp
        assert 700 <= depth[depth > 0].min() and depth.max() <= 5000 and (depth == 0).mean() < 0.5  # 7 to 50 cm in 0.1 mm
    else:
        assert not frames.get_depth_frame()
    seen.add(stamp)
    if len(seen) >= 3:
        break
assert len(seen) >= 3
camera.stop()
"""


def arm_program(position: bool) -> str:
    """LeRobot's follower as the link's text gives it: the wrist straightened, the pan turned, the rest held."""
    settings = ', control_mode="pos_vel", pos_vel_velocity=150.' if position else ""
    return f"""
import json, time
from lerobot.robots.rebot_b601_follower import RebotB601Follower, RebotB601FollowerRobotConfig

robot = RebotB601Follower(RebotB601FollowerRobotConfig(port="{pc.BUS_PORT}", id="{pc.ROBOT_ID}"{settings}))
robot.connect()
first = robot.get_observation()
goal = {{**first, "wrist_flex.pos": 0.0, "shoulder_pan.pos": first["shoulder_pan.pos"] + {PAN_DEG}}}
end = time.monotonic() + {5 if position else 3}
while time.monotonic() < end:
    robot.send_action(goal)
    robot.get_observation()
    time.sleep(1 / 30)
reached = robot.get_observation()
robot.disconnect()
print("FIRST", json.dumps(first))
print("REACHED", json.dumps(reached))
"""


@pytest.mark.parametrize("profile", [None, "field"])
@pytest.mark.manual
@pytest.mark.stack
def test_a_login_drives_the_arm_with_lerobots_own_follower_and_the_camera_reaches_the_agents_computer(images, tmp_path, profile):
    program = check_devices(bool(profile)) + arm_program(bool(profile))
    text, result, run = stack.counted_episode(tmp_path, "b601", stack.agent(pc, CAMERA_SNAPSHOT, program),
                                              profile=profile, depth=bool(profile))
    stack.check_login(text, pc)
    first, reached = json.loads(stack.said(text, "FIRST")), json.loads(stack.said(text, "REACHED"))
    assert sorted(first) == sorted(reached) and len(first) == 7 and all(k.endswith(".pos") for k in first), first
    assert abs(first["wrist_flex.pos"] - LIMP_WRIST_DEG) < LIMP_OFF_DEG, first  # limp as it lay at power-on
    assert abs(reached["shoulder_pan.pos"] - (first["shoulder_pan.pos"] + PAN_DEG)) < REACH_DEG, (first, reached)
    if profile:
        assert abs(reached["wrist_flex.pos"]) < REACH_DEG, (first, reached)
    else:
        assert 0.0 < reached["wrist_flex.pos"] < first["wrist_flex.pos"] - 25.0, (first, reached)  # MIT sag
    stack.check_camera(text, result, run, pc, SHEET)
