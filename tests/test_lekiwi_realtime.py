"""LeKiwi on the real-time host: the contracts between the world's side and the robot's image (rtb/robots/lekiwi/realtime.py).

- The cameras' pair: what the kit hands the ring the kits share (tests/test_picture_ring.py's) is what the robot's feed
  (rtb/robots/lekiwi/feed.py) sends LeRobot's host, red and blue swapped, once it shows as long ago as the datasheet
  says.
- The calibration file in the robot's image (docker/lekiwi/calibration.json) is the kit's own (`Kit.calibration`), so the host
  finds the servos as the world holds them.
- The arm's IK, which the pilot solves on the world's thread at each `move_hand_to`, takes no slow numpy call an iteration,
  and answers bit for bit as the plain numpy form it replaced, so every command, and so every baseline, is as it was.
- The devices process answers the bus whatever the physics thread does: an
  episode whose physics thread is held 200 ms mid-run, a stack of its own, has every answer out in under 5 ms, the host's loop
  at its rate throughout, and no mark on the run but its lag. It is the episode in which LeKiwi is left alone
  (tests/test_kits.py's `left_alone`), so one boot serves both.
"""

import base64
import io
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from rtb.install.images import robot_files
from rtb.robots.lekiwi import feed
from rtb.robots.lekiwi import realtime as lr

REPO = Path(__file__).resolve().parents[1]


def bound_kit(volume):
    """LeKiwi with its robot's volume at `volume`, in no stack."""
    import mujoco
    import numpy as np

    from rtb.robots.lekiwi import kit as lekiwi

    spec = mujoco.MjSpec()
    kit = lekiwi.Kit({})
    kit.build(spec, "", (0.0, 0.0, 0.0), 0.0)
    model = spec.compile()
    kit.bind(model, mujoco.MjData(model), "", np.random.default_rng(0))
    kit.volume = str(volume)
    return kit


@pytest.mark.contract
@pytest.mark.skipif(not hasattr(os, "posix_fallocate"), reason="the ring is Linux's, as the world and the robot are")
def test_a_pair_reaches_lerobots_host_once_it_shows_as_long_ago_as_the_datasheet_says(tmp_path):
    """The world's side and the robot's, end to end on the test's clock: the pair the kit's `tap` is given is what the
    feed in the robot's image sends as LeRobot's zmq camera reads it, 0.1 s (the sheet's `latency_s`) after the instant
    it shows on the host's clock (the episode's anchor and the pair's time), however late it was drawn, and not before:
    50 ms after, the cameras still send what they did. The message says when the pair shows, on the wall's clock. Main's
    feed sent the newest pair at once, from a ring that kept only when it was written."""
    from types import SimpleNamespace

    import numpy as np
    from PIL import Image

    from rtb.hosts.realtime import PICTURES
    from rtb.hosts.realtime.kit import Episode

    assert (feed.PARTS, feed.PORT, feed.RING) == (lr.PARTS, lr.FEED_PORT, PICTURES)
    kit = bound_kit(tmp_path)
    bound, ms = kit.phase, 1_000_000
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
    try:
        tap = kit.camera_config({"hz": 30})["tap"]
        kit.phase = Episode(SimpleNamespace(t0=power_on), anchor)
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
        assert told["encode_ms"] == told["convert_ms"] > 0 and told["max_encode_ms"] == told["max_convert_ms"] > 0, told
    finally:
        kit.phase = bound
        kit.close()


@pytest.mark.contract
def test_the_robots_image_holds_the_rings_reader_beside_the_feed(tmp_path):
    """As the unit runs it, `python -I` on the file: the ring's module beside it, and no part of RTB."""
    assert lr.FEED == "/opt/rtb/lekiwi/feed.py"
    for place, source in robot_files("lekiwi"):  # the robot's layer, from its manifest
        if place.startswith("/opt/rtb/lekiwi/"):
            shutil.copy(REPO / source, tmp_path / place.removeprefix("/opt/rtb/lekiwi/"))
    script = "import runpy, sys; runpy.run_path(sys.argv[1], run_name='feed'); print('rtb' in sys.modules)"
    ran = subprocess.run([sys.executable, "-I", "-c", script, str(tmp_path / "feed.py")], capture_output=True,
                         text=True, timeout=60)
    assert ran.returncode == 0 and ran.stdout.split() == ["False"], ran.stdout + ran.stderr


@pytest.mark.contract
def test_lekiwis_pairs_live_as_every_ring_kits_pictures_do(tmp_path, monkeypatch):
    """LeKiwi gives its pairs (`ring_pictures`) and the kits' base owns their life, as for every kit whose pictures
    cross to its robot (rtb/hosts/realtime/kit.py's text): made once, with the camera, as its `tap`; the first pair in
    the ring before power-on, or the start fails by name before any client is made; and closed with the kit. Main ran
    each step a second time in LeKiwi's own code, in its own words."""
    from rtb.hosts.realtime.client import HostClient
    from rtb.kits.picture_ring import Closed

    monkeypatch.setattr(HostClient, "__init__", lambda *a, **k: pytest.fail("a client made with no first pair"))
    kit = bound_kit(tmp_path)
    try:
        tap = kit.camera_config({"hz": 5})["tap"]
        assert tap is kit.pictures and kit.camera_config({"hz": 5})["tap"] is tap
        kit.camera_feed = lambda t: None  # a plant that renders, whose renderer has handed the kit no pair
        with pytest.raises(RuntimeError, match="^lekiwi: the camera's first picture didn't reach the ring: the renderer"):
            kit.start(None, 0)
    finally:
        kit.close()
    assert isinstance(tap.phase, Closed)


def bus_log_run(seed: int) -> list[str]:
    """Not a test: in the world container (the lane's `call`), every packet on LeKiwi's bus in h1-go's reference run on
    `seed`, "host ns, h2s or s2h, hex", as the world served it."""
    import tempfile

    from rtb.core.agents import Reference
    from rtb.core.runner import run_episode
    from rtb.robots.lekiwi import kit as lekiwi
    from rtb.testing.baselines import case_for, plant_factory

    lekiwi.Kit.records = True
    case = case_for(REPO / "cases" / "h1-go.yaml", "lekiwi")
    plant = plant_factory(case)()
    try:
        run_episode(plant, case, seed, Reference(), counted=True)
        with tempfile.TemporaryDirectory() as out:
            plant.adapter.host.ask_kit({"bus_log": str(Path(out) / "bus.log")})
            return (Path(out) / "bus.log").read_text(encoding="ascii").splitlines()
    finally:
        plant.close()


@pytest.mark.contract
def test_the_robots_calibration_file_is_the_kits(tmp_path):
    import mujoco
    import numpy as np

    from rtb.robots.lekiwi import kit as lekiwi

    spec = mujoco.MjSpec()
    kit = lekiwi.Kit({})
    kit.build(spec, "r/", (0.0, 0.0, 0.0), 0.0)
    model = spec.compile()
    kit.joint_range = np.array([model.joint("r/arm/" + n).range for n in lekiwi.ARM])
    assert json.loads((REPO / "docker" / "lekiwi" / "calibration.json").read_text(encoding="utf-8")) == \
        lekiwi.Kit.calibration(kit)


@pytest.mark.contract
def test_the_link_to_rtbs_relay_is_made_only_once_the_relay_listens(tmp_path, monkeypatch):
    """On an unsealed run the kit's link to RTB's relay on the robot (`Relay`) is made when the relay listens: a look or a
    command before then is nothing to read or a refusal by name, and leaves no socket open behind it; the first command
    once it listens reaches it, and the robot's state it sends back is the kit's to observe. Before, a command at a relay
    not yet listening kept a socket that never connected, so every later command and look raised, and a look dropped
    its socket unclosed each time."""
    import socket
    import warnings

    import mujoco
    import numpy as np

    from rtb.hosts.realtime import kit as base
    from rtb.robots.lekiwi import kit as lekiwi

    monkeypatch.setattr(base, "volume_of", lambda robot: str(tmp_path))  # the robot's volume, as the world reaches it
    spec = mujoco.MjSpec()
    kit = lekiwi.Kit({"relay": True})
    kit.build(spec, "r/", (0.0, 0.0, 0.0), 0.0)
    model = spec.compile()
    kit.bind(model, mujoco.MjData(model), "r/", np.random.default_rng(0))
    drive = {"verb": "send_action", "x.vel": 0.1, "y.vel": 0.0, "theta.vel": 0.0}
    try:
        with warnings.catch_warnings(record=True) as unclosed:  # a socket dropped open, left to the collector to close
            warnings.simplefilter("always", ResourceWarning)
            for _ in range(3):
                assert kit.observe() == {"state": {}}
                ack = kit.command(drive, 0.0)
                assert not ack["ok"] and "isn't listening" in ack["reason"], ack
        assert not unclosed, [str(w.message) for w in unclosed]
        path = Path(kit.in_volume(lr.REFERENCE_SOCKET))
        path.parent.mkdir(parents=True)
        with socket.socket(socket.AF_UNIX) as relay:
            relay.bind(str(path))
            relay.listen()
            assert kit.command(drive, 0.0)["ok"]
            link, _ = relay.accept()
            with link:
                assert json.loads(link.recv(4096))["x.vel"] == 0.1
                link.sendall(b'{"x.vel": 0.1}\n')
                for _ in range(1000):  # the line is the kit's to read once the socket has it
                    if (state := kit.observe()["state"]):
                        break
                assert state == {"x.vel": 0.1}
    finally:
        kit.close()


def _relayed_lekiwi(tmp_path, monkeypatch):
    """An unsealed LeKiwi bound in `tmp_path` as its volume, and the path of its relay's socket there."""
    import mujoco
    import numpy as np

    from rtb.hosts.realtime import kit as base
    from rtb.robots.lekiwi import kit as lekiwi

    monkeypatch.setattr(base, "volume_of", lambda robot: str(tmp_path))
    spec = mujoco.MjSpec()
    kit = lekiwi.Kit({"relay": True})
    kit.build(spec, "r/", (0.0, 0.0, 0.0), 0.0)
    model = spec.compile()
    kit.bind(model, mujoco.MjData(model), "r/", np.random.default_rng(0))
    path = Path(kit.in_volume(lr.REFERENCE_SOCKET))
    path.parent.mkdir(parents=True)
    return kit, path


@pytest.mark.contract
def test_a_line_the_relay_loses_is_refused_and_reported_and_a_held_one_goes_at_the_next_step(tmp_path, monkeypatch):
    """The relay never blocks the step (kit.py's `relay`): a line its socket has no room for is held and goes at the
    kit's next step, and a line sent on a link the relay has closed is lost: the command's answer says so, and the kit's
    report counts it (`relay`: sent and lost), where before it said the line went and nothing reported it."""
    import socket
    from types import SimpleNamespace

    from rtb.hosts.realtime.kit import Episode

    kit, path = _relayed_lekiwi(tmp_path, monkeypatch)
    kit.joint = SimpleNamespace()  # its step without the host's wait: the joint boot's pacer has advanced it
    drive = {"verb": "send_action", "x.vel": 0.1, "y.vel": 0.0, "theta.vel": 0.0}
    try:
        with socket.socket(socket.AF_UNIX) as relay:
            relay.bind(str(path))
            relay.listen()
            assert kit.command(drive, 0.0)["ok"]
            link, _ = relay.accept()
            with link:
                link.settimeout(2.0)  # a held line that never goes fails here, not by hanging
                sent = 1
                while not kit.relay.out:  # the socket full: a line held
                    assert kit.command(drive, 0.0)["ok"]
                    sent += 1
                got = b""
                while got.count(b"\n") < sent - 1:  # the relay reads what its socket took
                    got += link.recv(1 << 20)
                bound, kit.phase = kit.phase, Episode(SimpleNamespace(), 0)  # a step of an episode, and back for the report
                kit.control(0.0)
                kit.phase = bound
                while got.count(b"\n") < sent:
                    got += link.recv(1 << 20)
                assert got.count(b"\n") == sent and "relay" not in kit.report(), kit.report()
            ack = kit.command(drive, 0.0)  # the relay's end is closed
        assert not ack["ok"] and "the line was lost" in ack["reason"], ack
        assert kit.report()["relay"] == {"sent": sent + 1, "lost": 1}, kit.report()
    finally:
        kit.close()


def _plain_dls(self, q, p, rot, use_yaw, w, rot_tol):
    """ArmKinematics._dls as it was until 6 November (55d89d3), in plain numpy: the oracle."""
    import mujoco
    import numpy as np

    from rtb.mujoco.robots import arm_ik

    m, d = self.model, self.ik
    q = np.clip(np.array(q, dtype=float), self.lo, self.hi)
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    eye = np.eye(6) * arm_ik.IK_LAMBDA ** 2
    for _ in range(arm_ik.IK_ITERS):
        d.qpos[self.jq] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        cur = d.site_xmat[self.tcp].reshape(3, 3)
        ep = p - d.site_xpos[self.tcp]
        if use_yaw:
            er = 0.5 * sum(np.cross(cur[:, k], rot[:, k]) for k in range(3))
        else:
            er = np.cross(cur[:, 2], rot[:, 2])
        if np.linalg.norm(ep) < arm_ik.IK_POS_TOL and np.linalg.norm(er) < rot_tol:
            return q, True
        mujoco.mj_jacSite(m, d, jp, jr, self.tcp)
        J = np.vstack([jp[:, self.jd], w * jr[:, self.jd]])
        e = np.concatenate([ep, w * er])
        dq = J.T @ np.linalg.solve(J @ J.T + eye, e)
        big = float(np.abs(dq).max())
        if big > 0.3:
            dq *= 0.3 / big
        q = np.clip(q + dq, self.lo, self.hi)
    return q, False


@pytest.mark.contract
def test_the_arms_ik_takes_no_slow_numpy_call_an_iteration_and_answers_as_its_plain_form(monkeypatch):
    """LeKiwi's pilot solves the arm's IK on the world's thread at each `move_hand_to` (rtb/robots/lekiwi/kit.py), up to 60 DLS
    runs of up to 150 iterations a solve, and the world serves no device meanwhile: carry's first grasp on s1 and d1 takes
    909 iterations, about 50 to 60 ms a tick in the plain form on a quiet machine (H's stand-in, 6 November), which voided
    s1-carry seed 0's runs at t 10 s as `world_late`. Its iteration is lean, with no np.cross, np.vstack or
    np.linalg.norm, at about 37% of the time (20.9 against 56.4 us), and its answers are bit for bit the plain form's
    (`_plain_dls`), failures included, so the pilot's commands are."""
    import math

    import mujoco
    import numpy as np

    from rtb.robots.lekiwi import kit as lekiwi
    from rtb.mujoco.robots import arm_ik

    spec = mujoco.MjSpec()
    lekiwi.Kit({}).build(spec, "r/", (0.0, 0.0, 0.0), 0.0)
    model = spec.compile()
    data = mujoco.MjData(model)
    arm = arm_ik.ArmKinematics(model, data, "r/arm/", arm_body=model.body("r/arm/base").id)
    root = int(model.joint("r/root").qposadr[0])
    rng = np.random.default_rng(6)
    lean = arm_ik.ArmKinematics._dls

    def slow(*args, **kwargs):
        raise AssertionError("a slow numpy call in an IK iteration")

    runs = answered = 0
    for n in range(48):
        yaw0 = float(rng.uniform(-math.pi, math.pi))
        data.qpos[root:root + 7] = [*rng.uniform(-2.0, 2.0, 2), 0.03, math.cos(yaw0 / 2), 0.0, 0.0, math.sin(yaw0 / 2)]
        data.qpos[arm.jq] = rng.uniform(arm.lo, arm.hi)
        mujoco.mj_forward(model, data)
        arm.sync()
        base, base_yaw = arm.base()
        reach, ang = (0.15, 0.25, 0.35, 0.6)[n % 4], base_yaw + float(rng.uniform(-1.2, 1.2))
        p = np.array([base[0] + reach * math.cos(ang), base[1] + reach * math.sin(ang), float(rng.uniform(0.0, 0.35))])
        yaw = None if n % 3 == 0 else float(rng.uniform(-math.pi, math.pi))
        tilt = (0, 30, 60)[n % 3]
        w, tol = (arm_ik.IK_W, arm_ik.IK_ROT_TOL) if tilt == 0 else (arm_ik.IK_W_TILTED, arm_ik.IK_ROT_TOL_TILTED)
        rot = arm._target_rot(p, yaw, math.radians(tilt))
        for q0 in [data.qpos[arm.jq].copy()] + arm._seeds(p, float(data.qpos[arm.jq][4]))[:2]:
            with monkeypatch.context() as m:
                for name in ("cross", "vstack"):
                    m.setattr(arm_ik.np, name, slow)
                m.setattr(arm_ik.np.linalg, "norm", slow)
                got = lean(arm, q0, p, rot, yaw is not None, w, tol)
            want = _plain_dls(arm, q0, p, rot, yaw is not None, w, tol)
            assert (got[0].tobytes(), got[1]) == (want[0].tobytes(), want[1]), (n, p, yaw, tilt)
            runs += 1
            answered += want[1]
    assert runs == 144 and 0 < answered < runs, answered  # both kinds: converged, and given up after IK_ITERS
    data.qpos[arm.jq] = arm_ik.REST
    mujoco.mj_forward(model, data)
    arm.sync()
    base, base_yaw = arm.base()
    q_now = data.qpos[arm.jq].copy()
    for p, yaw in (((base[0] + 0.3 * math.cos(base_yaw), base[1] + 0.3 * math.sin(base_yaw), 0.1), base_yaw + math.pi),
                   ((base[0] + 0.9, base[1], 0.1), 1.0)):  # a grasp's, and one out of reach: every run gives up
        got = arm.solve(np.array(p), yaw, q_now)
        monkeypatch.setattr(arm_ik.ArmKinematics, "_dls", _plain_dls)
        want = arm.solve(np.array(p), yaw, q_now)
        monkeypatch.setattr(arm_ik.ArmKinematics, "_dls", lean)
        assert (None if got is None else got.tobytes()) == (None if want is None else want.tobytes())


@pytest.mark.contract
def test_the_arms_ik_refuses_a_point_beyond_its_reach_without_a_search_and_answers_every_other_as_before(monkeypatch):
    """A point beyond every pose's reach (`ArmKinematics.reach`, its links summed from the pan joint) is refused before
    a single DLS run: the search that could not succeed took about 75 ms on the world's thread, which voided hv-knife's
    reference against itself as `world_late` (versus step 7: a hunt reaching for a knife the other robot had carried
    off, 3 m away). Every point the solver reaches lies within it, and its answers are those it gives with no bound."""
    import math

    import mujoco
    import numpy as np

    from rtb.robots.lekiwi import kit as lekiwi
    from rtb.mujoco.robots import arm_ik

    spec = mujoco.MjSpec()
    lekiwi.Kit({}).build(spec, "r/", (0.0, 0.0, 0.0), 0.0)
    model = spec.compile()
    data = mujoco.MjData(model)
    arm = arm_ik.ArmKinematics(model, data, "r/arm/", arm_body=model.body("r/arm/base").id)
    root = int(model.joint("r/root").qposadr[0])
    rng = np.random.default_rng(7)
    runs = []
    dls = arm_ik.ArmKinematics._dls
    monkeypatch.setattr(arm_ik.ArmKinematics, "_dls", lambda self, *a, **k: (runs.append(1), dls(self, *a, **k))[1])
    solved = 0
    for n in range(40):
        yaw0 = float(rng.uniform(-math.pi, math.pi))
        data.qpos[root:root + 7] = [*rng.uniform(-2.0, 2.0, 2), 0.03, math.cos(yaw0 / 2), 0.0, 0.0, math.sin(yaw0 / 2)]
        mujoco.mj_forward(model, data)
        arm.sync()
        base, base_yaw = arm.base()
        out, ang = float(rng.uniform(0.1, 0.55)), base_yaw + float(rng.uniform(-1.5, 1.5))
        p = np.array([base[0] + out * math.cos(ang), base[1] + out * math.sin(ang), float(rng.uniform(0.0, 0.4))])
        q_now = data.qpos[arm.jq].copy()
        got = arm.solve(p, None, q_now, tilts=(0, 45, 90))
        with monkeypatch.context() as m:
            m.setattr(arm, "reach", math.inf)
            want = arm.solve(p, None, q_now, tilts=(0, 45, 90))
        assert (None if got is None else got.tobytes()) == (None if want is None else want.tobytes()), (n, p)
        if want is not None:
            solved += 1
            assert np.linalg.norm(p - arm.ik.xanchor[arm.pan_joint]) <= arm.reach, (n, p)
    assert 0 < solved < 40, solved  # both kinds: reached, and not
    runs.clear()
    far = arm.ik.xanchor[arm.pan_joint] + [3.0, 0.0, 0.0]
    assert arm.solve(far, None, data.qpos[arm.jq].copy()) is None and runs == []


HELD_S = 0.2  # the physics thread's hold: the Windows host's worst step on 5 November was about this, and the gate's limit is 75 ms
HELD_AT_S = 3.0  # of the episode's clock, inside the ten seconds it is left alone


@pytest.mark.manual  # a slow real-time stack: `rtb dev test --manual` alone runs it (rtb/testing/suite.py)
@pytest.mark.parametrize("robot", ["lekiwi"])  # no `host` or `linux` mark: the world lane runs it, a stack of its own
def test_left_alone_with_its_physics_thread_held_200_ms_it_has_not_moved_and_every_answer_is_on_time(robot):
    """One stack, one episode: LeKiwi left alone (tests/test_kits.py's `left_alone`: it never moves by the referee's
    gate, what is not its own is refused, and it reports no world coordinates), its physics thread held 200 ms at 3 s.
    The devices process serves the bus from the tables, so the hold makes the servos' presents old and no answer late: in
    the seconds around the hold every answer takes under 5 ms (a SYNC READ's own time on the wire is under 1 ms at the
    servos' Return_Delay_Time of 0, which LeRobot sets), the host's loop keeps its rate, and the run's only mark is the
    lag, which the gate voids it for at the robot's limit and not at a looser one."""
    from dataclasses import replace

    from test_kits import left_alone

    from rtb.hosts.realtime import gate
    from rtb.hosts.realtime.kit import Stall

    def hold(ep):
        ep.plant.adapter.stall = Stall(HELD_S * 1000, (HELD_AT_S,))  # this thread is the physics': nothing steps meanwhile

    def held(ep):
        kit = ep.plant.adapter
        (at, held_ms), = kit.stall.made
        assert HELD_AT_S <= at < HELD_AT_S + 0.1 and held_ms >= HELD_S * 1000, kit.stall.made
        began = kit.phase.anchor_ns + round(at * 1e9)
        ended = began + round(held_ms * 1e6)
        report = kit.host.report()
        around = [r for r in report["seconds"] if began // 10**9 <= r[0] <= ended // 10**9 + 1]
        assert max(r[1] for r in around) >= 190.0, around  # the hold was seen, as lag
        for r in around:
            assert r[9] < 5.0 and r[8] == r[10] == r[12] == 0, r  # answers under 5 ms: none late, refused or failed
            assert r[7][0] >= lr.LIMITS.loop_hz, r  # the host's loop wrote at its rate: each of these seconds is whole
        assert kit.host.exits == {} and kit.host.failed is None
        result = kit.report()
        assert result["stall"] == {"ms": HELD_S * 1000, "at_s": [HELD_AT_S], "made": [(at, held_ms)]}, result["stall"]
        verdict = gate.judge(report, kit.REALTIME, kit.phase.anchor_ns)
        assert verdict["void"]["failure"] == "world_late" and verdict["scored"] == [], verdict
        assert result["gate"]["void"]["failure"] == "world_late"
        assert kit.judged(replace(kit.REALTIME.limits, lag_ms=1000.0))["void"] is None  # counted, but for the hold

    left_alone(robot, before=hold, after=held, counted=False)


