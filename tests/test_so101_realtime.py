"""The SO-101's wire, the parts that need no stack (rtb/robots/so101/realtime.py, rtb/robots/so101/wire.py; RTB's relay
is tests/test_lerobot_relay.py's):

- **The arm's PC**: its calibration file is the kit's, where LeRobot reads it for the follower's id, so `connect` asks
  for none; what a sealed solver is told names the login, LeRobot's own lines and the camera's snapshot, or with the
  camera switched off, that it gives nothing; the camera's feed and sshd are the PC's system services, not the login's.
- **LeRobot's own follower** (tests/fixtures/lerobot_so101.txt, recorded from LeRobot 0.6.1 on RTB's servos lying limp):
  what it read at power-on, in its units, is the limp arm's steps scaled as LeRobot scales them; the stand-in the kit's
  and the stations' tests run the arm by (tests/so101_follower.py) sends its packets byte for byte, reads the limp arm
  as LeRobot did, and leaves each servo's registers as LeRobot's connect left them.
"""

from __future__ import annotations

import json

import mujoco
import numpy as np
import pytest
from so101_follower import NAMES, OBSERVED, PRESENTS, Follower, recorded, sync_read, sync_write, to_steps, to_value

from rtb.core.world import REPO
from rtb.kits import sts3215
from rtb.robots.so101 import kit as so101
from rtb.robots.so101 import realtime as sr
from rtb.robots.so101 import wire as sw

pytestmark = pytest.mark.contract

# Each servo's registers after LeRobot's connect, as the recording read them after disconnect, which wrote only the
# torque and the lock (to 0): its configure's writes, and the gripper's torque limits
CONFIGURED = {"mode": (33, 1, 0), "p": (21, 1, 16), "d": (22, 1, 32), "i": (23, 1, 0), "delay": (7, 1, 0),
              "acceleration": (41, 1, 254), "max_acceleration": (85, 1, 254), "phase": (18, 1, 12)}
GRIPPER = {"max_torque": (16, 2, 500), "protection_current": (28, 2, 250), "overload": (36, 1, 25)}


@pytest.fixture
def kit():
    """The SO-101's kit bound to a model of its own, its servos lying limp, in no stack."""
    k = so101.Kit({})
    spec = mujoco.MjSpec()
    k.build(spec, "", (0.0, 0.0, 0.0), 0.0)
    model = spec.compile()
    k.bind(model, mujoco.MjData(model), "", np.random.default_rng(0))
    k.arm_servos.sense()
    for servo in k.servos.values():
        servo.hold()
    yield k
    k.close()


# ---------------------------------------------------------------- the arm's PC
def test_the_arms_calibration_file_is_the_kits_where_lerobot_reads_it(kit):
    assert json.loads((REPO / "docker" / "so101" / "calibration.json").read_text(encoding="utf-8")) == kit.calibration()
    folder, name = sr.CALIBRATION.rsplit("/", 1)
    dockerfile = (REPO / "docker" / "so101.Dockerfile").read_text(encoding="utf-8")
    assert f"cal={folder};" in dockerfile and f'"$cal/{name}"' in dockerfile and name == f"{sr.ROBOT_ID}.json"


def test_a_sealed_solver_is_told_the_login_lerobots_lines_and_the_camera_or_that_it_is_off():
    told = sw.about({})
    for said in (f"ssh {sr.USER}@$ROBOT_HOST", sr.LEROBOT, f"id='{sr.ROBOT_ID}'", sr.BUS_PORT, "SO101Follower(",
                 "ZMQCameraConfig(", f"port={sr.FEED_PORT}", sw.CAMERA_SNAPSHOT):
        assert said in told, said
    off = sw.about({"camera": False})
    assert sw.CAMERA_SNAPSHOT not in off and "switched off" in off and off.startswith(told[:200])


def test_the_cameras_feed_and_sshd_are_the_pcs_system_services_and_the_feed_serves_the_kits_camera():
    units = {u.name: u for u in sr.realtime().units}
    assert units["feed"].user == units["sshd"].user == "root" != sr.USER
    assert units["feed"].argv[3:] == (sr.FEED, sr.CAMERA, *map(str, sr.CAMERA_SIZE), str(sr.FEED_PORT))
    camera = so101.SHEET.cameras[0]
    assert (camera.width, camera.height) == sr.CAMERA_SIZE and camera.real_hz == sr.CAMERA_FPS


# ---------------------------------------------------------------- LeRobot's own follower, and the stand-in
def test_lerobot_read_the_limp_arm_as_its_steps_scaled_and_the_stand_in_sends_its_packets_byte_for_byte():
    """The fixture's lines after connect: get_observation's SYNC READ, the hold of what it read and the move of the pan
    to 10 degrees and the gripper to 50, each the stand-in's own packet."""
    assert {f"{m}.pos": to_value(m, PRESENTS[i + 1]) for i, m in enumerate(NAMES)} == OBSERVED
    lines = [data for _, data in recorded()]
    assert lines[123] == lines[126] == sync_read(NAMES)
    assert lines[124] == sync_write({m: to_steps(m, OBSERVED[f"{m}.pos"]) for m in NAMES})
    moved = {"shoulder_pan": to_steps("shoulder_pan", 10.0), "gripper": to_steps("gripper", 50)}
    assert lines[125] == sync_write(moved)


def test_the_stand_in_reads_the_limp_arm_as_lerobot_did_and_leaves_the_registers_as_lerobots_connect(kit):
    assert {i: s.present()[0] for i, s in kit.servos.items()} == PRESENTS  # the kit's limp arm, as recorded
    follower = Follower(kit)
    follower.connect()  # LeRobot's bytes, then the relay's first hold
    assert follower.get_observation() == OBSERVED
    for i, servo in kit.servos.items():
        want = {**CONFIGURED, **(GRIPPER if i == 6 else {})}
        got = {k: servo.get(addr, n) for k, (addr, n, _) in want.items()}
        assert got == {k: v for k, (_, _, v) in want.items()}, (i, got)
        assert (servo.mem[sts3215.TORQUE], servo.mem[sts3215.LOCK]) == (1, 1), i  # torque on: the arm holds
        assert servo.goal_steps() == PRESENTS[i], i  # the hold: its goal where it is
