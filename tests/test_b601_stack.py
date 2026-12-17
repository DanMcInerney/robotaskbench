"""The reBot B601-DM's wire in a sealed episode (rtb/robots/b601/realtime.py, rtb/robots/b601/wire.py): the arm's PC,
reached as `ABOUT` tells a solver, the steps the agent's own (tests/lerobot_stack.py: the login, the camera's snapshot
and its delay, as for the SO-101).

- **LeRobot's follower** (`arm_program`, a login's program as the link's text gives it): `connect` asks for no calibration and
  meets the bus, and the arm lies limp as the motors leave it at power-on (the wrist fallen about 50 degrees onto the
  forearm, rtb/robots/b601/arm.py's `limp`, its fingers on the board). `send_action` holds it, straightens the wrist,
  which lifts the fingers off the board and sags under the hand's weight as MIT mode leaves it, and turns the shoulder
  pan 20 degrees, which no weight loads, so its motor's own feedback ends within a degree of the target; with the
  fingers left on the board their drag held it 3 degrees short (29 November). `disconnect` turns the motors off.
An original episode and a calibrated field episode; `rtb dev test --manual` alone runs it.
"""

from __future__ import annotations

import json
import os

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
    run_id = os.environ.get("PYTEST_XDIST_TESTRUNUID")
    seal.build("world", "agent", "proxy", once=run_id)
    seal.build("b601", once=run_id)


# A login's program, as the link's text gives it: LeRobot's follower on the PC's bus, the wrist straightened, the pan
# turned and the rest held
def check_devices() -> str:
    lock = """import fcntl, os, signal, sys, termios
fd = os.open(sys.argv[1], os.O_RDWR | os.O_NOCTTY)
fcntl.ioctl(fd, termios.TIOCEXCL)
print("ready", flush=True)
signal.pause()"""
    return f"""
import base64, cv2, errno, numpy as np, os, subprocess, sys, zmq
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

camera = zmq.Context.instance().socket(zmq.SUB)
camera.setsockopt_string(zmq.SUBSCRIBE, "")
camera.setsockopt(zmq.RCVTIMEO, 3000)
camera.connect("tcp://127.0.0.1:{pc.FEED_PORT}")
seen = set()
for _ in range(90):
    msg = camera.recv_json()
    rgb, depth = [cv2.imdecode(np.frombuffer(base64.b64decode(msg[k]["wrist"]), np.uint8), -1)
                  for k in ("images", "depth")]
    assert depth.dtype == np.uint16 and rgb.shape[:2] == depth.shape == (480, 640)
    k = msg["camera_info"]["wrist"]["k"]
    assert 432 < k[0] == k[4] < 434 and (k[2], k[5]) == (320, 240)
    assert 0 < depth.max() <= 500
    stamp = msg["timestamps"]["wrist"]
    assert not seen or stamp >= max(seen)
    seen.add(stamp)
    if len(seen) >= 3:
        break
assert len(seen) >= 3
camera.close()
"""


def arm_program(position: bool) -> str:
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
@pytest.mark.manual  # a slow real-time stack with a renderer: `rtb dev test --manual` alone runs it (rtb/testing/suite.py)
@pytest.mark.stack(lane="seal", robots=("b601",))
def test_a_login_drives_the_arm_with_lerobots_own_follower_and_the_camera_reaches_the_agents_computer(images, tmp_path, profile):
    """The module's text."""
    program = (check_devices() if profile else "") + arm_program(bool(profile))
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
