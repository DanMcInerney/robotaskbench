"""A failure at a robot's camera is the machine's, since the solver saw only a picture that froze or never came: the run
is void, `camera_failed`, and says why (rtb/core/voids.py). The camera here draws through a stand-in for its link to its
renderer, whose own tests are tests/test_renderer.py's."""

from __future__ import annotations

import base64
import errno
import io
import json
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from rtb.core.runner import RunVoid, refuse_void
from rtb.core.voids import void_of
from rtb.trial.classify import classify

POSE = [0.0, 0.0, 1.0, *np.eye(3).ravel()]
NOTHING = np.empty((0, 7))  # the poses of a trial with nothing in its world


def _classified(plant: dict) -> dict:
    record = {"problems": [], "notes": []}
    classify(record, {"client_connected": True, "plant": plant}, "")
    return record


def _void(plant: dict, why: str) -> None:
    """Where a run must count it raises, a run plays it again, and its record is invalid: all by the camera, for
    `why`."""
    result = {"case": "h1-go", "robot": "microduck", "seed": 0, "client_connected": True, "plant": plant}
    with pytest.raises(RunVoid, match="camera_failed"):
        refuse_void(result)
    assert void_of(result)["why"] == why
    record = _classified(plant)
    assert record["valid"] is False and record["problems"] == [f"void, camera_failed: {why}"], record


class _Link:
    """A camera's place on a renderer that draws nothing: its `fail_at`th picture fails, and with `refuse` it takes no
    camera."""

    def __init__(self, fail_at: int):
        self.draws, self.fail_at, self.refuse = 0, fail_at, None
        self.said = {"device": "gpu:0", "gl": "a stand-in"}
        self.closed = threading.Event()

    def join(self, world, models, views: list[dict]) -> _Link:
        if self.refuse:
            raise RuntimeError(f"the renderer took no camera: {self.refuse}")
        self.sizes = [(int(v["width"]), int(v["height"])) for v in views]
        self.depths = [size for size, view in zip(self.sizes, views) if view.get("depth")]
        return self

    def draw(self, poses, cams: list, frame_timing=None) -> tuple[float, list[np.ndarray]]:
        self.draws += 1
        if self.draws == self.fail_at:
            raise RuntimeError("the renderer drew no picture: its worker has ended")
        rgb = [np.zeros((h, w, 3), np.uint8) for w, h in self.sizes]
        return 1.0, rgb + [np.full((h, w), self.draws, np.float32) for w, h in self.depths]

    def close(self) -> None:
        self.closed.set()


def _camera(**how):
    from rtb.render.camera import Camera

    return Camera(Path("a-world.mjb"), [], **{"width": 64, "height": 48, **how})


@pytest.fixture
def stand_in_renderer(monkeypatch) -> _Link:
    from rtb.render import camera

    made = _Link(fail_at=4)
    monkeypatch.setattr(camera, "join", made.join)
    return made


def _png_mm(data: str) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(data))))


def test_a_depth_picture_nobody_takes_compressed_is_the_same_picture_uncompressed() -> None:
    from rtb.render.optics import DepthSensor
    from rtb.render.lens import first_picture

    sensor, lens = DepthSensor((0.1, 6.0), 3), first_picture(64, 48, 60, None)
    plane = np.linspace(0, 7, 64 * 48, dtype=np.float32).reshape(48, 64)
    taken = []
    for sensor.png in (True, False):
        taken.append(sensor.capture(lens, [plane], 100_000_000))
    compressed, plain = taken
    assert plain["mm"] == compressed["mm"] and plain["data"] is None
    mm = np.frombuffer(plain["mm"], "<u2").reshape(48, 64)
    np.testing.assert_array_equal(_png_mm(compressed["data"]), mm)
    assert not mm[:, 0][plane[:, 0] < 0.1].any() and not mm[plane > 6.0].any() and 1000 < np.median(mm) < 6000


def test_a_camera_whose_picture_fails_stops_and_the_run_is_void_naming_it(stand_in_renderer, capsys) -> None:
    camera = _camera()
    try:
        asked = []
        for i in range(6):  # a picture each 0.2 s of the run: the fourth fails
            asked.append(camera.request(0.2 * i, POSE, NOTHING))
            if i < 3:
                assert asked[i].picture(5.0)["t"] == round(0.2 * i, 4)
            elif i == 3:
                with pytest.raises(RuntimeError, match="no picture of t 0.6 s: the renderer drew no picture"):
                    asked[i].picture(5.0)
        report = camera.report()
    finally:
        camera.close()
    assert asked[4:] == [None, None] and stand_in_renderer.draws == 4, asked  # stopped: the rest are skipped
    assert report["frames"] == 3 and report["skipped_requests"] == 2, report
    assert report["error_t"] == 0.6 and "its worker has ended" in report["error"], report
    assert report["device"] == "gpu:0" and report["gl"] == "a stand-in" and report["draw_ms_median"] == 1.0, report
    assert "its worker has ended" in capsys.readouterr().err  # the world's log has how
    assert stand_in_renderer.closed.is_set(), "a stopped camera's part goes"
    _void({"camera": report}, f"the robot's camera stopped at 0.6 s: {report['error']}")
    healthy = {"camera": {**report, "error": None}}
    assert _classified(healthy)["valid"] is True and refuse_void({"plant": healthy}) == {"plant": healthy}


@pytest.mark.parametrize("fails", ["its join", "its first picture"])
def test_a_camera_that_does_not_start_or_draw_its_first_picture_is_a_start_the_machine_failed(
        stand_in_renderer, monkeypatch, fails) -> None:
    """No solver has started, so the run plays it again."""
    from rtb.mujoco.eye import Eye
    from rtb.trial.play import NotStarted, _setup

    if fails == "its join":
        stand_in_renderer.refuse = "it was ending"
    else:
        stand_in_renderer.fail_at = 1
    monkeypatch.setattr("rtb.mujoco.eye.camera_pose", lambda adapter, cfg, data=None: POSE)
    monkeypatch.setattr("rtb.mujoco.eye.world_picture", lambda world, seed: Path("a-world.mjb"))
    monkeypatch.setattr("rtb.mujoco.eye.TrialPicture",
                        lambda model, hidden: SimpleNamespace(models=[], poses=lambda d: NOTHING))
    monkeypatch.setattr(Eye, "housing", lambda self: set())
    adapter = SimpleNamespace(camera_latency_s=0.0, view_poses=lambda **_: [], camera_views=lambda: None,
                              optical_mounts=lambda data, poses: None, camera_name="front")
    plant = SimpleNamespace(data=SimpleNamespace(time=0.0), model=None, adapters={"robot": adapter})
    eye = Eye(plant, "robot", {"hz": 5.0, "width": 64, "height": 48, "fovy": 70.0})
    said = ("the robot's camera did not start: RuntimeError: the renderer took no camera: it was ending"
            if fails == "its join" else "the robot's camera couldn't draw its first picture: RuntimeError")
    try:
        with pytest.raises(NotStarted, match=said) as e, _setup():
            eye.start("house", 0, None)
    finally:
        eye.close()
    assert e.value.void["failure"] == "camera_failed", e.value.void


def test_a_picture_still_owed_as_its_camera_closes_is_drawn_or_said_not_to_be(stand_in_renderer) -> None:
    stand_in_renderer.fail_at = 0
    camera = _camera()
    owed = camera.request(0.5, POSE, NOTHING)
    camera.close()
    try:
        assert owed.picture(0.1)["t"] == 0.5  # begun before the close: drawn
    except RuntimeError as e:
        assert "drew no picture of t 0.5 s: the camera was closed first" in str(e)
    with pytest.raises(RuntimeError, match="took no request for a picture of t 1 s: it is closed"):
        camera.draw(5.0, 1.0, POSE, NOTHING)


@pytest.mark.skipif(not hasattr(os, "posix_fallocate"), reason="the ring needs Linux, as its robots do")
def test_a_ring_takes_its_whole_room_as_it_is_made_and_one_with_none_left_makes_the_run_void(tmp_path, monkeypatch):
    """So a volume that fills up later stops no picture on its way to the robot."""
    from rtb.kits import picture_ring as ring

    def pictures(name: str) -> ring.Pictures:
        crossing = ring.Crossing(str(tmp_path / name / "ring"))
        return ring.Pictures(crossing, ring.raw_parts("head", 640, 480), ring.rgb8(640, 480))

    rgb, made = np.zeros((480, 640, 3), np.uint8), pictures("made")
    made(0.0, rgb)
    held = os.stat(tmp_path / "made" / "ring")
    assert held.st_blocks * 512 >= held.st_size > 3 * rgb.nbytes and made.report()["written"] == 1
    made.close()

    def full(fd, at, size):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(ring.os, "posix_fallocate", full)
    late = pictures("late")
    for t in (0.0, 1 / 30):
        late(t, rgb)
    report = late.report()
    assert (report["written"], report["failed"]) == (0, 2) and "No space left" in report["error"], report
    _void({"pictures": report}, f"2 of the robot's camera's pictures didn't reach its feed: {report['error']}")


def test_the_slowest_pictures_stages_are_in_the_report_and_not_in_what_the_solver_gets(stand_in_renderer, monkeypatch):
    """A picture takes 2 ms in the renderer, 1 of them drawing, and the kit's tap 7; the second is 21 ms late. The
    renderer is told the last one's share of a period, once live."""
    from rtb.render import camera

    now, shares, draw = [0.0], [], stand_in_renderer.draw
    monkeypatch.setattr(camera, "time", SimpleNamespace(perf_counter=lambda: now[0]))

    def drawn(poses, cams, timing):
        shares.append(timing)
        now[0] += .023 if len(shares) == 2 else .002
        return draw(poses, cams, timing)

    monkeypatch.setattr(stand_in_renderer, "draw", drawn)
    stream = _camera(tap=lambda *_: now.__setitem__(0, now[0] + .007))
    stream.live_hz = 5
    try:
        for t in (0.0, .2, .4):
            assert not {"slowest", "frame_timing"} & set(stream.draw(5, t, POSE, NOTHING))
        assert shares == [None, None, pytest.approx([.15, .005])]
        assert stream.report()["slowest"] == {"t": .2, "latency_ms": 30, "dispatch_ms": 0, "draw_ms": 1,
                                              "wait_and_transfer_ms": 22, "process_ms": 7, "publish_ms": 0}
    finally:
        stream.close()


@pytest.mark.parametrize("broken", [False, True])
def test_replay_io_cannot_freeze_the_next_exposure(stand_in_renderer, tmp_path, monkeypatch, broken):
    """A JPEG whose write hangs, and then fails or not: the camera draws on, and a picture lost voids the run."""
    entered, release = threading.Event(), threading.Event()
    write = Path.write_bytes

    def stalled(path, data):
        if path.name == "00001.jpg":
            entered.set()
            assert release.wait(5)
            if broken:
                raise OSError("replay disk error")
        return write(path, data)

    monkeypatch.setattr(Path, "write_bytes", stalled)
    camera = _camera(record_dir=tmp_path)
    try:
        camera.draw(3, 0., POSE, NOTHING)
        second = camera.request(.1, POSE, NOTHING)
        assert entered.wait(3)
        assert second.picture(1)["t"] == .1
        assert camera.draw(1, .2, POSE, NOTHING)["t"] == .2
        release.set()
        camera.settle(time.monotonic() + 3)
        report = camera.report()
        if broken:
            assert report["error_stage"] == "record" and report["error_t"] == .1
            assert void_of({"plant": {"camera": report}})["failure"] == "camera_failed"
        else:
            assert "error" not in report
            frames = (tmp_path / "front" / "index.jsonl").read_text().splitlines()
            assert [json.loads(row)["t"] for row in frames] == [0., .1, .2]
    finally:
        release.set()
        camera.close()
