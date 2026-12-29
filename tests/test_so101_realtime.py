"""The SO-101's wire, the parts that need no stack: its PC's calibration, the camera's feed (rtb/kits/zmq_feed.py) with
its encoder stood in for, and the follower's stand-in held to what LeRobot 0.6.1 sent RTB's servos
(fixtures/lerobot_so101.txt)."""

import json
import math
import os

import mujoco
import numpy as np
import pytest
from so101_follower import NAMES, OBSERVED, PRESENTS, Follower, recorded, sync_read, sync_write, to_steps, to_value

from rtb.core.world import REPO
from rtb.hosts.realtime import PICTURES
from rtb.kits import sts3215
from rtb.kits import zmq_feed as feed
from rtb.kits.picture_ring import Crossing
from rtb.robots.so101 import kit as so101
from rtb.robots.so101 import realtime as sr


# Each servo's registers after LeRobot's connect, as the recording read them: its configure's writes, and the gripper's limits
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
def test_the_arms_calibration_file_is_the_kits(kit):
    assert json.loads((REPO / "docker" / "so101" / "calibration.json").read_text(encoding="utf-8")) == kit.calibration()


@pytest.mark.skipif(not hasattr(os, "posix_fallocate"), reason="the ring is Linux's, as the world and the arm's PC are")
@pytest.mark.parametrize("hz", [5, 30])  # a station's case's rate, and the camera's own
def test_the_feed_sends_a_picture_once_it_shows_as_long_ago_as_the_datasheet_says(tmp_path, hz):
    """A message's picture is the newest that shows at least the sheet's `latency_s` ago, whatever the case's rate, and
    the message says when, on the wall's clock."""
    unit = {u.name: u for u in sr.realtime().units}["feed"]
    assert unit.argv[3:] == (sr.FEED, sr.CAMERA, *map(str, sr.CAMERA_SIZE), str(sr.FEED_PORT))  # what it serves
    assert (feed.FPS, feed.RING) == (sr.CAMERA_FPS, PICTURES)
    width, height = sr.CAMERA_SIZE
    delay, ms, start, wall = so101.SHEET.cameras[0].latency_s, 1_000_000, 4_000_000_000_000, 1_700_000_000.0
    path = str(tmp_path / "camera" / "pictures")
    crossing = Crossing(path, lambda t: start + round(t * 1e9), delay, hz)
    pictures = so101.Kit.ring_pictures(None, crossing)  # the kit's parts and its converter, which need none of its state
    robot = feed.Feed(path, sr.CAMERA, width, height, lambda rgb: str(int(rgb[0, 0, 0]) + 1000 * int(rgb[-1, -1, 2])))
    rgb, drawn, sent = np.zeros((height, width, 3), np.uint8), 0, []
    for now in range(10 * ms, 1_000 * ms, feed.PERIOD_NS):  # the first picture is in the ring before the feed looks for it
        while drawn / hz + 0.010 <= now / 1e9:
            rgb[:] = drawn + 1
            pictures(drawn / hz, rgb, {})
            drawn += 1
        told = json.loads(robot.at(start + now, wall + now / 1e9))
        assert set(told) == {"timestamps", "images"} and set(told["timestamps"]) == set(told["images"]) == {sr.CAMERA}
        sent.append((now / 1e9, told["timestamps"][sr.CAMERA] - wall, told["images"][sr.CAMERA]))
    old = [(now, math.floor((now - delay) * hz + 1e-9)) for now, _, _ in sent]  # the newest as old as that, by number
    assert [image for _, _, image in sent] == [str(1001 * (n + 1)) if n >= 0 else "128128" for _, n in old]
    assert all(abs(shows - n / hz) < 1e-5 for (_, shows, _), (_, n) in zip(sent, old) if n >= 0), sent
    assert pictures.report()["failed"] == 0 and robot.ring.torn == 0, pictures.report()
    pictures.close()


# ---------------------------------------------------------------- LeRobot's own follower, and the stand-in
def test_lerobot_read_the_limp_arm_as_its_steps_scaled_and_the_stand_in_sends_its_packets_byte_for_byte():
    """After connect: get_observation's SYNC READ, the hold of what it read, and the move of the pan to 10 degrees and
    the gripper to 50."""
    assert {f"{m}.pos": to_value(m, PRESENTS[i + 1]) for i, m in enumerate(NAMES)} == OBSERVED
    lines = [data for _, data in recorded()]
    assert lines[123] == lines[126] == sync_read(NAMES)
    assert lines[124] == sync_write({m: to_steps(m, OBSERVED[f"{m}.pos"]) for m in NAMES})
    moved = {"shoulder_pan": to_steps("shoulder_pan", 10.0), "gripper": to_steps("gripper", 50)}
    assert lines[125] == sync_write(moved)


def test_the_stand_in_reads_the_limp_arm_as_lerobot_did_and_leaves_the_registers_as_lerobots_connect(kit):
    for i, servo in kit.servos.items():
        assert abs(servo.present()[0] - PRESENTS[i]) <= 2, i  # the kit's limp arm lies as recorded, to an encoder step or two
        servo.sense(PRESENTS[i], 0)
    follower = Follower(kit)
    follower.boot()
    assert follower.get_observation() == OBSERVED
    for i, servo in kit.servos.items():
        want = {**CONFIGURED, **(GRIPPER if i == 6 else {})}
        got = {k: servo.get(addr, n) for k, (addr, n, _) in want.items()}
        assert got == {k: v for k, (_, _, v) in want.items()}, (i, got)
        assert (servo.mem[sts3215.TORQUE], servo.mem[sts3215.LOCK]) == (1, 1), i  # torque on: the arm holds
        assert servo.goal_steps() == PRESENTS[i], i  # the hold: its goal where it is
