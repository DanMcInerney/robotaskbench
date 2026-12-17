"""The reBot B601-DM's wire, the parts that need no stack (rtb/robots/b601/realtime.py, rtb/robots/b601/motors.py, rtb/robots/b601/wire.py;
tests/test_b601_stack.py runs it whole):

- **The arm's PC**: its calibration file is the kit's, where LeRobot reads it for the follower's id, so `connect` asks for
  none; and what a sealed solver is told names the login, LeRobot's own lines and the camera's snapshot, or with the
  camera switched off, that it gives nothing.
- **The camera's feed** (rtb/kits/zmq_feed.py, the PC's unit), its encoder stood in for: the picture the kit hands the
  ring is what it sends, once it shows as long ago as the datasheet says, whatever the case's rate, and never before.
- **The stand-in** (tests/b601_follower.py), which the kit's and the stations' tests run the arm by: its frames are
  motorbridge's own bytes for the same commands (tests/fixtures/motorbridge_b601.txt).
- **The motors' law** (rtb/robots/b601/motors.py's `Law`), on a joint of its own: MIT is the frame's own law up to the
  motor's peak; POS_VEL moves its goal at the frame's speed and holds a load on it; FORCE_POS squeezes with its frame's
  share and no more; VEL never winds up against a stop; disabled is no torque, and enabled again the loop starts where
  the motor is.
"""

from __future__ import annotations

import json
import math
import os

import numpy as np
import pytest
from b601_follower import force_pos, mit, recorded, request

from rtb.core.world import REPO
from rtb.robots.b601 import kit as b601
from rtb.robots.b601 import realtime as br
from rtb.robots.b601 import wire as bw
from rtb.robots.b601.body import GRIPPER, JOINTS, MOTORS, PEAK_NM
from rtb.robots.b601.devices import NAMES
from rtb.robots.b601.motors import OWN, Law
from rtb.kits import zmq_feed as feed
from rtb.kits.damiao import FORCE_POS, MIT, POS_VEL, VEL, Command, Disabled, Following

pytestmark = pytest.mark.contract

GOALS = (0.3, -0.5, -0.4, 0.2, 0.1, -0.1)  # the fixture's probe's targets for the six joints, rad (its text)
DT = 0.002  # the plant's step


# ---------------------------------------------------------------- the arm's PC
def test_the_arms_calibration_file_is_the_kits_where_lerobot_reads_it():
    assert json.loads((REPO / "docker" / "b601" / "calibration.json").read_text(encoding="utf-8")) == br.calibration()
    folder, name = br.CALIBRATION.rsplit("/", 1)
    dockerfile = (REPO / "docker" / "b601.Dockerfile").read_text(encoding="utf-8")
    assert f"cal={folder};" in dockerfile and f'"$cal/{name}"' in dockerfile and name == f"{br.ROBOT_ID}.json"


def test_a_sealed_solver_is_told_the_login_lerobots_lines_and_the_camera_or_that_it_is_off():
    told = bw.about({})
    for said in (f"ssh {br.USER}@$ROBOT_HOST", br.LEROBOT, f"id='{br.ROBOT_ID}'", br.BUS_PORT, "ZMQCameraConfig(",
                 f"port={br.FEED_PORT}", bw.CAMERA_SNAPSHOT):
        assert said in told, said
    off = bw.about({"camera": False})
    assert bw.CAMERA_SNAPSHOT not in off and "switched off" in off and off.startswith(told[:200])


def test_the_cameras_server_is_a_system_service_not_the_logins_own_program_and_the_solver_is_told_so():
    """The real arm's D405 is a USB device: nothing an owner does to their own programs stops it. Until 30 November 2026
    its server here was the login's own process under LeRobot's interpreter, so a solver's `pkill -f lerobot` ended it
    for the rest of the episode (no unit is started again). It is root's now, as sshd is; tests/test_b601_stack.py's
    sealed episode gives that command and takes a picture after it."""
    units = {u.name: u for u in br.realtime().units}
    assert units["feed"].user == units["sshd"].user == "root" != br.USER
    told = bw.about({})
    assert "system service" in told and "nothing starts it again once it is stopped" in told, told


@pytest.mark.skipif(not hasattr(os, "posix_fallocate"), reason="the ring is Linux's, as the world and the arm's PC are")
@pytest.mark.parametrize("hz", [5, 30])  # a station's case's rate, and the D405's own (look calibrated)
def test_the_feed_sends_a_picture_once_it_shows_as_long_ago_as_the_datasheet_says(tmp_path, hz):
    """On the test's clock, the kit's camera drawing `hz` a second, 10 ms each, and the feed's period after period: a
    message's picture is the newest that shows at least 0.07 s ago (the sheet's `latency_s`), and the message says when,
    on the wall's clock. Main's sent one as soon as it was written: 10 ms old at the arm's PC on a DGX Spark, 30 November."""
    from rtb.hosts.realtime import PICTURES
    from rtb.kits.picture_ring import Crossing

    unit = {u.name: u for u in br.realtime().units}["feed"]
    assert unit.argv[3:] == (br.FEED, br.CAMERA, *map(str, br.CAMERA_SIZE), str(br.FEED_PORT))  # what it serves
    assert (feed.FPS, feed.RING) == (br.CAMERA_FPS, PICTURES)
    width, height = br.CAMERA_SIZE
    delay, ms, start, wall = b601.SHEET.cameras[0].latency_s, 1_000_000, 4_000_000_000_000, 1_700_000_000.0
    path = str(tmp_path / "camera" / "pictures")
    crossing = Crossing(path, lambda t: start + round(t * 1e9), delay, hz)
    pictures = b601.Kit.ring_pictures(None, crossing)  # the kit's parts and its converter, which need none of its state
    robot = feed.Feed(path, br.CAMERA, width, height, lambda rgb: str(int(rgb[0, 0, 0]) + 1000 * int(rgb[-1, -1, 2])))
    rgb, drawn, sent = np.zeros((height, width, 3), np.uint8), 0, []
    for now in range(10 * ms, 1_000 * ms, feed.PERIOD_NS):  # the first picture is in the ring before the feed looks for it
        while drawn / hz + 0.010 <= now / 1e9:
            rgb[:] = drawn + 1
            pictures(drawn / hz, rgb, {})
            drawn += 1
        told = json.loads(robot.at(start + now, wall + now / 1e9))
        assert set(told) == {"timestamps", "images"} and set(told["timestamps"]) == set(told["images"]) == {br.CAMERA}
        sent.append((now / 1e9, told["timestamps"][br.CAMERA] - wall, told["images"][br.CAMERA]))
    old = [(now, math.floor((now - delay) * hz + 1e-9)) for now, _, _ in sent]  # the newest as old as that, by number
    assert [image for _, _, image in sent] == [str(1001 * (n + 1)) if n >= 0 else "128128" for _, n in old]
    assert all(abs(shows - n / hz) < 1e-5 for (_, shows, _), (_, n) in zip(sent, old) if n >= 0), sent
    assert pictures.report()["failed"] == 0 and robot.ring.torn == 0, pictures.report()
    pictures.close()


# ---------------------------------------------------------------- the stand-in
def test_the_stand_in_sends_motorbridges_own_bytes():
    """The fixture's three cycles (its text): each joint's MIT frame, the gripper's FORCE_POS and the seven feedback
    requests, byte for byte the stand-in's."""
    frames = [chunk for _, chunk in recorded()]
    cycle = ([mit(n, g) for n, g in zip(JOINTS, GOALS)] + [force_pos(GRIPPER, -2.0, math.radians(900), 0.07)]
             + [request(n) for n in NAMES])
    assert frames[29:43] == frames[43:57] == frames[57:71] == cycle


# ---------------------------------------------------------------- the motors' law
def torque_of(law_now, angle: float, speed: float) -> float:
    """The actuator's torque, as MuJoCo makes it: its affine law, limited."""
    raw = law_now.gain * law_now.ctrl + law_now.b0 + law_now.b1 * angle + law_now.b2 * speed
    return max(-law_now.limit, min(law_now.limit, raw))


def joint(name: str, cmd: Command, seconds: float, inertia: float = 0.05, load: float = 0.0, angle: float = 0.0,
          stop: float | None = None, law: Law | None = None) -> tuple[float, float, list[float]]:
    """A joint of inertia `inertia` (kg m^2) driven by its motor's law under a constant `load` (N m) against it, up to a
    `stop` it can't pass: its angle, its law, and each step's torque (semi-implicit Euler, stable at these gains)."""
    law = law or Law(name)
    speed, torques = 0.0, []
    for _ in range(round(seconds / DT)):
        now = law.torque(cmd, angle, speed, DT)
        t = torque_of(now, angle, speed)
        torques.append(t)
        speed += (t - load) / inertia * DT
        angle += speed * DT
        if stop is not None and angle > stop:
            angle, speed = stop, 0.0
    return angle, law, torques


def test_mit_is_the_frames_own_law_up_to_the_motors_peak():
    law = Law("elbow_flex")
    cmd = Command(Following(MIT), mit=(0.5, 0.2, 45.0, 5.0, 1.5))
    for angle, speed in ((0.1, 0.0), (0.7, -1.0), (-3.0, 0.0)):
        now = law.torque(cmd, angle, speed, DT)
        want = 45.0 * (0.5 - angle) + 5.0 * (0.2 - speed) + 1.5
        assert torque_of(now, angle, speed) == pytest.approx(max(-27.0, min(27.0, want)))
        assert now.limit == PEAK_NM[MOTORS["elbow_flex"]] == 27.0


def test_pos_vel_moves_its_goal_at_the_frames_speed_and_holds_a_load_on_it():
    cmd = Command(Following(POS_VEL), pos_vel=(0.5, 1.0))
    early, _, _ = joint("elbow_flex", cmd, 0.25, load=3.0)
    assert early < 0.25 + 0.01  # the goal at 1 rad/s: a quarter of a radian in a quarter of a second
    held, law, _ = joint("elbow_flex", cmd, 3.0, load=3.0)
    assert abs(held - 0.5) < 0.002 and law.own.goal == pytest.approx(0.5)  # the integral took the load: 3/45 rad without


def test_force_pos_squeezes_with_its_frames_share_and_no_more():
    cmd = Command(Following(FORCE_POS), force_pos=(1.0, math.radians(900), 0.7))
    angle, _, torques = joint(GRIPPER, cmd, 1.0, inertia=0.001, stop=0.2)  # shut on a thing at 0.2 rad
    assert angle == 0.2 and max(abs(t) for t in torques) <= 0.7 + 1e-9 and torques[-1] == pytest.approx(0.7)


def test_vel_never_winds_up_against_a_stop():
    cmd = Command(Following(VEL), vel=2.0)
    _, law, torques = joint("wrist_flex", cmd, 2.0, inertia=0.01, stop=0.1)
    reach = PEAK_NM[MOTORS["wrist_flex"]] / OWN["wrist_flex"][0]
    assert law.own.goal - 0.1 <= reach + 1e-9 and max(abs(t) for t in torques) <= PEAK_NM[MOTORS["wrist_flex"]] + 1e-9


def test_disabled_is_no_torque_and_enabled_again_the_loop_starts_where_the_motor_is():
    law = Law("shoulder_lift")
    on = Command(Following(POS_VEL), pos_vel=(1.0, 0.5))
    law.torque(on, 0.0, 0.0, DT)
    off = law.torque(Command(Disabled(POS_VEL), pos_vel=(1.0, 0.5)), 0.3, 0.0, DT)
    assert torque_of(off, 0.3, 0.0) == 0.0 and law.own is None
    law.torque(on, -0.4, 0.0, DT)  # enabled again where the arm fell to
    assert law.own.goal == pytest.approx(-0.4 + 0.5 * DT)  # from there at the frame's speed, not from where it was
    law.torque(Command(Following(FORCE_POS), epoch=1, force_pos=(1.0, 0.5, 0.5)), -0.2, 0.0, DT)
    assert law.own.epoch == 1 and law.own.goal == pytest.approx(-0.2 + 0.5 * DT)  # a new mode starts again too


def test_a_solver_is_told_what_the_emulated_motors_lack():
    """Sealed, by its link's text, with the camera and without, and everywhere by the sheet. Each limit was silence on the
    bus, and an owner who set the motor's own alarm had no way to know that it never would stop the arm."""
    from rtb.robots.b601 import kit as b601
    from rtb.robots.b601 import wire as b601_wire

    for told in (b601_wire.about({}), b601_wire.about({"camera": False}), " ".join(b601.SHEET.notes)):
        for limit in ("TIMEOUT (register 9) takes only 0", "keeps its last command when the program that sent it ends",
                      "a write of only TIMEOUT, CTRL_MODE, PMAX, VMAX, TMAX", "gets no answer", "temperatures never change",
                      "past 1,000,000 either way", "are RTB's"):
            assert limit in told, (limit, told)
