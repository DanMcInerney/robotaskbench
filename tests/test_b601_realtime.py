"""The reBot B601-DM's wire, the parts that need no stack: its PC's calibration, what a solver is told, the D405 as the
PC's `pyrealsense2` gives it, the follower's stand-in, and the motors' law on a joint of its own."""

import json
import math
import os
import threading
import time

import numpy as np
import pytest
from b601_follower import force_pos, mit, recorded, request

from rtb.core.world import REPO
from rtb.kits import realsense_sdk as sdk
from rtb.kits.damiao import FORCE_POS, MIT, POS_VEL, VEL, Command
from rtb.kits.picture_ring import Crossing
from rtb.kits.ros_camera_feed import lens_fields
from rtb.robots.b601 import kit as b601
from rtb.robots.b601 import realtime as br
from rtb.robots.b601.body import GRIPPER, JOINTS, MOTORS, PEAK_NM
from rtb.robots.b601.devices import NAMES
from rtb.robots.b601.motors import OWN, Law


GOALS = (0.3, -0.5, -0.4, 0.2, 0.1, -0.1)  # the fixture's probe's targets for the six joints, rad (its text)
DT = 0.002  # the plant's step
DELAY_S = b601.SHEET.cameras[0].latency_s
LINUX = pytest.mark.skipif(not hasattr(os, "posix_fallocate"), reason="the ring is Linux's, as the world and the arm's PC are")


# ---------------------------------------------------------------- the arm's PC
def test_the_arms_calibration_file_is_the_kits():
    assert json.loads((REPO / "docker" / "b601" / "calibration.json").read_text(encoding="utf-8")) == br.calibration()


# ---------------------------------------------------------------- the D405
@pytest.fixture
def d405(tmp_path, monkeypatch):
    """The kit's camera drawing into a ring that the PC's `pyrealsense2` reads: `draw(depth)` starts it, a picture each
    20 ms whose counts are its number, its depth 100 mm and as many more."""
    path, drawing, stop = str(tmp_path / "camera" / "pictures"), [], threading.Event()
    monkeypatch.setattr(sdk, "RING", path)

    def draw(depth: bool) -> None:
        width, height = br.CAMERA_SIZE
        start = time.monotonic_ns()
        pictures = b601.Kit.ring_pictures(None, Crossing(path, lambda t: start + round(t * 1e9), DELAY_S, 50))
        if depth:
            pictures.require_depth()
        pictures.lens["camera_info"] = lens_fields(None, width, height, b601.SHEET.cameras[0].fovy_deg)

        def run():
            n = 0
            while not stop.is_set():
                mm = {"width": width, "height": height, "mm": np.full((height, width), 100 + n % 100, "<u2").tobytes()}
                pictures(n / 50, np.full((height, width, 3), n % 100, np.uint8), {}, **({"depth": mm} if depth else {}))
                n += 1
                stop.wait(max(0.0, n / 50 - (time.monotonic_ns() - start) / 1e9))
            pictures.close()

        drawing.append(threading.Thread(target=run))
        drawing[0].start()
        while not os.path.exists(path):
            time.sleep(0.01)

    yield draw
    stop.set()
    for thread in drawing:
        thread.join()


def started(*streams, fps: int = 30, serial: str = br.CAMERA_SERIAL) -> sdk.pipeline:
    asked, camera = sdk.config(), sdk.pipeline()
    sdk.config.enable_device(asked, serial)  # as LeRobot calls it
    for which in streams:
        asked.enable_stream(which, 640, 480, {"color": sdk.format.rgb8, "depth": sdk.format.z16}[which.name], fps)
    camera.start(asked)
    return camera


@LINUX
def test_the_d405_gives_colour_and_its_depth_in_tenths_of_a_millimetre_no_sooner_than_the_datasheet_says(d405):
    d405(depth=True)
    camera = started(sdk.stream.color, sdk.stream.depth)
    seen, begun = [], time.monotonic()
    for _ in range(15):
        ok, frames = camera.try_wait_for_frames(2000)
        color, depth = frames.get_color_frame(), frames.get_depth_frame()
        assert ok and color.get_timestamp() == depth.get_timestamp()
        assert time.time() - color.get_timestamp() / 1000 >= DELAY_S - 0.001
        n = int(color.get_data()[0, 0, 0])
        assert (color.get_data() == n).all() and (depth.get_data() == 10 * (100 + n)).all()  # one picture's, whole
        seen.append((color.get_frame_number(), n))
    assert 0.4 < time.monotonic() - begun < 3.0 and all(a < b for (a, _), (b, _) in zip(seen, seen[1:])), seen  # 30 a second
    color.get_data()[:] = 255  # a program draws on its own copy
    assert not (camera.wait_for_frames().get_color_frame().get_data() == 255).any()
    unit = camera.get_active_profile().get_device().first_depth_sensor().get_depth_scale()
    assert unit * depth.get_data()[0, 0] == pytest.approx((100 + n) / 1000)
    lens = camera.get_active_profile().get_stream(sdk.stream.depth).as_video_stream_profile().get_intrinsics()
    assert (lens.ppx, lens.ppy) == (320, 240) and lens.fx == lens.fy == pytest.approx(432.97, abs=0.01)
    camera.stop()


@LINUX
def test_the_d405_repeats_a_picture_as_it_was_and_drops_a_frame_set_not_taken_in_time(d405):
    d405(depth=False)
    camera = started(sdk.stream.color, fps=30)
    first = camera.wait_for_frames().get_color_frame()
    time.sleep(0.5)
    late = camera.wait_for_frames().get_color_frame()
    assert late.get_frame_number() - first.get_frame_number() >= 14 and late.get_timestamp() > first.get_timestamp() + 400
    camera._on.ring.next = lambda now, into: None  # the world draws nothing new
    again = camera.wait_for_frames().get_color_frame()
    assert again.get_timestamp() == late.get_timestamp() and (again.get_data() == late.get_data()).all()
    assert again.get_frame_number() > late.get_frame_number() and camera.wait_for_frames().get_depth_frame() is None
    camera.stop()


@LINUX
def test_the_d405_refuses_what_it_has_not_and_a_second_program_until_the_first_lets_go(d405, monkeypatch):
    monkeypatch.setattr(sdk, "WAIT_S", 0.0)
    assert sdk.context().query_devices() == []  # the case's camera off: no ring
    with pytest.raises(AttributeError, match="pyrealsense2.pointcloud: not in RTB's stand-in"):
        sdk.pointcloud
    with pytest.raises(RuntimeError, match="No device connected"):
        started(sdk.stream.color)
    d405(depth=False)
    assert [d.get_info(sdk.camera_info.serial_number) for d in sdk.context().query_devices()] == [br.CAMERA_SERIAL]
    with pytest.raises(RuntimeError, match="No device connected"):
        started(sdk.stream.color, serial="233522074606")
    with pytest.raises(RuntimeError, match="Couldn't resolve requests.*640 x 480, 30, 15, 5"):
        started(sdk.stream.color, fps=90)
    with pytest.raises(RuntimeError, match="depth.*it is off in this run"):
        started(sdk.stream.color, sdk.stream.depth)
    camera = started(sdk.stream.color)
    for late in (lambda: camera.start(sdk.config()), lambda: started(sdk.stream.color)):
        with pytest.raises(RuntimeError, match="before stop|busy"):
            late()
    camera.stop()
    camera = started(sdk.stream.color, fps=5)
    threading.Timer(0.02, camera.stop).start()  # well before the first frame set, 0.2 s in
    begun = time.monotonic()
    assert camera.try_wait_for_frames(5000) == (False, None) and time.monotonic() - begun < 1.0
    for early in (camera.stop, camera.wait_for_frames):
        with pytest.raises(RuntimeError, match="before start"):
            early()
    dropped = started(sdk.stream.color)
    del dropped
    started(sdk.stream.color).stop()


# ---------------------------------------------------------------- the stand-in
def test_the_stand_in_sends_motorbridges_own_bytes():
    """Three cycles of the recording: each joint's MIT frame, the gripper's FORCE_POS and seven feedback requests."""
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
    """A joint driven by its motor's law under a constant `load` against it, up to a `stop`: its angle, its law, and
    each step's torque (semi-implicit Euler)."""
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
    cmd = Command(True, MIT, mit=(0.5, 0.2, 45.0, 5.0, 1.5))
    for angle, speed in ((0.1, 0.0), (0.7, -1.0), (-3.0, 0.0)):
        now = law.torque(cmd, angle, speed, DT)
        want = 45.0 * (0.5 - angle) + 5.0 * (0.2 - speed) + 1.5
        assert torque_of(now, angle, speed) == pytest.approx(max(-27.0, min(27.0, want)))
        assert now.limit == PEAK_NM[MOTORS["elbow_flex"]] == 27.0


def test_pos_vel_moves_its_goal_at_the_frames_speed_and_holds_a_load_on_it():
    cmd = Command(True, POS_VEL, pos_vel=(0.5, 1.0))
    early, _, _ = joint("elbow_flex", cmd, 0.25, load=3.0)
    assert early < 0.25 + 0.01  # the goal at 1 rad/s: a quarter of a radian in a quarter of a second
    held, law, _ = joint("elbow_flex", cmd, 3.0, load=3.0)
    assert abs(held - 0.5) < 0.002 and law.own.goal == pytest.approx(0.5)  # the integral took the load: 3/45 rad without


def test_force_pos_squeezes_with_its_frames_share_and_no_more():
    cmd = Command(True, FORCE_POS, force_pos=(1.0, math.radians(900), 0.7))
    angle, _, torques = joint(GRIPPER, cmd, 1.0, inertia=0.001, stop=0.2)  # shut on a thing at 0.2 rad
    assert angle == 0.2 and max(abs(t) for t in torques) <= 0.7 + 1e-9 and torques[-1] == pytest.approx(0.7)


def test_vel_never_winds_up_against_a_stop():
    cmd = Command(True, VEL, vel=2.0)
    _, law, torques = joint("wrist_flex", cmd, 2.0, inertia=0.01, stop=0.1)
    reach = PEAK_NM[MOTORS["wrist_flex"]] / OWN["wrist_flex"][0]
    assert law.own.goal - 0.1 <= reach + 1e-9 and max(abs(t) for t in torques) <= PEAK_NM[MOTORS["wrist_flex"]] + 1e-9
