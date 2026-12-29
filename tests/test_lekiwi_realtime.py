"""LeKiwi on the real-time host: what crosses between the world's side and the robot's image, and the arm's IK, which
the pilot solves on the world's thread."""

import base64
import io
import json
import math
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
from PIL import Image
from realtime_stall import Stall
from test_kits import held_is_only_lag, left_alone

from rtb.hosts.realtime import PICTURES
from rtb.hosts.realtime import kit as base
from rtb.install.images import robot_files
from rtb.mujoco.robots import arm_ik
from rtb.robots.lekiwi import feed
from rtb.robots.lekiwi import kit as lekiwi
from rtb.robots.lekiwi import realtime as lr

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def bound(tmp_path, monkeypatch):
    """Makes a LeKiwi of the options given, its robot's volume at `tmp_path`, in no stack."""
    monkeypatch.setattr(base, "volume_of", lambda robot: str(tmp_path))
    made = []

    def make(**options):
        spec = mujoco.MjSpec()
        kit = lekiwi.Kit(options)
        kit.build(spec, "r/", (0.0, 0.0, 0.0), 0.0)
        model = spec.compile()
        kit.bind(model, mujoco.MjData(model), "r/", np.random.default_rng(0))
        kit.volume = str(tmp_path)
        made.append(kit)
        return kit

    yield make
    for kit in made:
        kit.close()


@pytest.mark.skipif(not hasattr(os, "posix_fallocate"), reason="the ring is Linux's, as the world and the robot are")
def test_a_pair_reaches_lerobots_host_once_it_shows_as_long_ago_as_the_datasheet_says(tmp_path, bound):
    """The pair the kit's `tap` is given is what the feed in the robot's image sends LeRobot's zmq camera, the sheet's
    `latency_s` after the instant it shows, however late it was drawn, red and blue swapped."""

    assert (feed.PARTS, feed.PORT, feed.RING) == (lr.PARTS, lr.FEED_PORT, PICTURES)
    kit = bound()
    ms = 1_000_000
    power_on, anchor, wall = 5_000_000 * ms, 9_000 * ms, 1_700_000_000.0  # the host's 0, the episode's on it, the wall's

    def sent(t: float) -> tuple[float, dict]:  # what the feed sends at the episode's t: when it says it shows, and what
        told = json.loads(robot.at(power_on + anchor + round(t * 1e9), wall + t))
        assert set(told) == {"timestamps", "images"}
        assert set(told["timestamps"]) == set(told["images"]) == {"front", "wrist"}
        (shows,) = set(told["timestamps"].values())
        return shows - wall, {name: base64.b64decode(data) for name, data in told["images"].items()}

    def drawn(t: float, level: int) -> None:  # the front's picture red, the wrist's blue, each of this brightness
        front, wrist = np.zeros((480, 640, 3), np.uint8), np.zeros((640, 480, 3), np.uint8)
        front[..., 0], wrist[..., 2] = level, level
        tap(t, front, {"wrist": wrist})

    still = {"front": b"still", "wrist": b"too"}
    tap = kit.camera_config({"hz": 30})["tap"]
    kit.clock = base.Clock(power_on + anchor, episode=True)
    robot = feed.Feed(str(tmp_path / "camera" / "pictures"), still)
    drawn(2.0, 200)
    assert sent(2.05)[1] == still
    drawn(2.04, 100)
    assert sent(2.0999)[1] == still
    shows, images = sent(2.1)
    assert abs(shows - 2.0) < 1e-5
    for name, size, channel in (("front", (640, 480), 2), ("wrist", (480, 640), 0)):  # red and blue swapped
        picture = Image.open(io.BytesIO(images[name]))
        assert picture.format == "JPEG" and picture.size == size, (name, picture)
        levels = np.asarray(picture.convert("RGB")).reshape(-1, 3).mean(axis=0)
        assert abs(levels[channel] - 200) < 5 and np.delete(levels, channel).max() < 5, (name, levels)
    assert sent(2.13) == (shows, images)  # sent again until the next is as old
    assert abs(sent(2.14)[0] - 2.04) < 1e-5
    drawn(2.5, 50)
    assert abs(sent(5.5)[0] - 2.5) < 1e-5  # as from a draw done again after a stall of seconds: it shows when it did
    told = kit.pictures.report()
    assert told["written"] == 3 and told["failed"] == 0, told


def test_the_robots_image_holds_the_rings_reader_beside_the_feed(tmp_path):
    """As the unit runs it, `python -I` on the file, with no part of RTB."""
    assert lr.FEED == "/opt/rtb/lekiwi/feed.py"
    for place, source in robot_files("lekiwi"):  # the robot's layer, from its manifest
        if place.startswith("/opt/rtb/lekiwi/"):
            shutil.copy(REPO / source, tmp_path / place.removeprefix("/opt/rtb/lekiwi/"))
    script = "import runpy, sys; runpy.run_path(sys.argv[1], run_name='feed'); print('rtb' in sys.modules)"
    ran = subprocess.run([sys.executable, "-I", "-c", script, str(tmp_path / "feed.py")], capture_output=True,
                         text=True, timeout=60)
    assert ran.returncode == 0 and ran.stdout.split() == ["False"], ran.stdout + ran.stderr


def test_the_robots_calibration_file_is_the_kits(bound):
    assert json.loads((REPO / "docker" / "lekiwi" / "calibration.json").read_text(encoding="utf-8")) == bound().calibration()


DRIVE = {"verb": "send_action", "x.vel": 0.1, "y.vel": 0.0, "theta.vel": 0.0}


def test_a_command_before_the_relay_listens_is_refused_by_name_and_the_first_after_reaches_it(bound):
    kit = bound(relay=True)
    for _ in range(3):
        assert kit.observe() == {"state": {}}
        ack = kit.command(DRIVE, 0.0)
        assert not ack["ok"] and "isn't listening" in ack["reason"], ack
    path = Path(kit.relay.path)
    path.parent.mkdir(parents=True)
    with socket.socket(socket.AF_UNIX) as relay:
        relay.bind(str(path))
        relay.listen()
        assert kit.command(DRIVE, 0.0)["ok"]
        link, _ = relay.accept()
        with link:
            assert json.loads(link.recv(4096))["x.vel"] == 0.1
            link.sendall(b'{"x.vel": 0.1}\n')
            for _ in range(1000):  # the line is the kit's to read once the socket has it
                if (state := kit.observe()["state"]):
                    break
            assert state == {"x.vel": 0.1}


def test_a_line_the_relay_loses_is_refused_and_reported_and_a_held_one_goes_at_the_next_step(bound):
    """The relay never blocks the step: a line its socket has no room for waits for the kit's next step."""
    kit = bound(relay=True)
    path = Path(kit.relay.path)
    path.parent.mkdir(parents=True)
    with socket.socket(socket.AF_UNIX) as relay:
        relay.bind(str(path))
        relay.listen()
        assert kit.command(DRIVE, 0.0)["ok"]
        link, _ = relay.accept()
        with link:
            link.settimeout(2.0)  # a held line that never goes fails here, not by hanging
            sent = 1
            while not kit.relay.out:  # the socket full: a line held
                assert kit.command(DRIVE, 0.0)["ok"]
                sent += 1
            got = b""
            while got.count(b"\n") < sent - 1:  # the relay reads what its socket took
                got += link.recv(1 << 20)
            kit.host, kit.clock = SimpleNamespace(t0=0), base.Clock(0, episode=True)
            kit.step(0.0)
            kit.host = kit.clock = None
            while got.count(b"\n") < sent:
                got += link.recv(1 << 20)
            assert got.count(b"\n") == sent and "relay" not in kit.report(), kit.report()
        ack = kit.command(DRIVE, 0.0)  # the relay's end is closed
    assert not ack["ok"] and "the line was lost" in ack["reason"], ack
    assert kit.report()["relay"] == {"sent": sent + 1, "lost": 1}, kit.report()


def test_the_arms_ik_refuses_a_point_beyond_its_reach_without_a_search(monkeypatch):
    """The search takes about 75 ms on the world's thread, long enough to void a run. Every point the solver reaches
    lies within the reach it is held to."""
    spec = mujoco.MjSpec()
    lekiwi.Kit({}).build(spec, "r/", (0.0, 0.0, 0.0), 0.0)
    model = spec.compile()
    data = mujoco.MjData(model)
    arm = arm_ik.ArmKinematics(model, data, "r/arm/", arm_body=model.body("r/arm/base").id)
    root = int(model.joint("r/root").qposadr[0])
    rng = np.random.default_rng(7)
    solved = 0
    for n in range(40):
        yaw0 = float(rng.uniform(-math.pi, math.pi))
        data.qpos[root:root + 7] = [*rng.uniform(-2.0, 2.0, 2), 0.03, math.cos(yaw0 / 2), 0.0, 0.0, math.sin(yaw0 / 2)]
        mujoco.mj_forward(model, data)
        arm.sync()
        at, base_yaw = arm.base()
        out, ang = float(rng.uniform(0.1, 0.55)), base_yaw + float(rng.uniform(-1.5, 1.5))
        p = np.array([at[0] + out * math.cos(ang), at[1] + out * math.sin(ang), float(rng.uniform(0.0, 0.4))])
        with monkeypatch.context() as m:
            m.setattr(arm, "reach", math.inf)
            found = arm.solve(p, None, data.qpos[arm.jq].copy(), tilts=(0, 45, 90))
        if found is not None:
            solved += 1
            assert np.linalg.norm(p - arm.ik.xanchor[arm.pan_joint]) <= arm.reach, (n, p)
    assert 0 < solved < 40, solved  # both kinds: reached, and not
    monkeypatch.setattr(arm_ik.ArmKinematics, "_dls", lambda *a, **k: pytest.fail("a search beyond the arm's reach"))
    assert arm.solve(arm.ik.xanchor[arm.pan_joint] + [3.0, 0.0, 0.0], None, data.qpos[arm.jq].copy()) is None


HELD_S = 0.2  # the physics thread's hold; the gate's limit is 75 ms
HELD_AT_S = 3.0  # of the episode's clock, inside the ten seconds it is left alone


@pytest.mark.manual
@pytest.mark.parametrize("robot", ["lekiwi"])  # no `host` or `linux` mark: the world lane runs it, a stack of its own
def test_left_alone_with_its_physics_thread_held_200_ms_it_has_not_moved_and_every_answer_is_on_time(robot):
    """One stack, one episode: LeKiwi left alone (test_kits.py's `left_alone`), its physics thread held 200 ms at 3 s.
    The devices process answers from the tables, so no answer is late, LeRobot's host keeps its rate, and the run's only
    mark is the lag, which voids it."""
    stalls = []

    def hold(ep):
        stalls.append(Stall(ep.plant.adapter, HELD_S * 1000, HELD_AT_S))

    def held(ep):
        assert HELD_AT_S <= stalls[0].made[0][0] < HELD_AT_S + 0.1, stalls[0].made
        held_is_only_lag(ep.plant.adapter, stalls[0], answer_ms=5.0, writes=lr.LIMITS.loop_hz)

    left_alone(robot, before=hold, after=held, counted=False)
