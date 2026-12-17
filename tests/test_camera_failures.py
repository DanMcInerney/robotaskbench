"""RTB's own failures at a robot's camera make the run void (F15), since the solver saw only a picture that froze or never
came, the machine's doing: played again by a run and the world lane (rtb/core/voids.py's `camera_failed`,
runner.py's `refuse_void`):
- a camera whose picture fails stops, keeps the error with the time of the picture it was for, prints how, and skips
  every later request; the run is void by it, `camera_failed`, its reason naming the camera, and its record invalid
  (rtb/trial/classify.py);
- a camera its renderer takes no part of, or whose first picture fails, starts no solver: its start is the machine's;
- a kit's ring that refused its pictures (rtb/robots/microduck/camera.py's, rtb/robots/lekiwi/realtime.py's) counts
  them, and the run is void by those too;
- a ring takes its whole room as it's made, so a volume filled after it doesn't stop its writes, and one made on a full
  volume reports why (a small tmpfs of its own, filled: `_rings_on_a_device_volume`).

The camera here draws through a stand-in for its link to its renderer (rtb/render/link.py), with no renderer, no GPU
and no visual model: what's tested is its own error path, its report and the classifier's reading of it. What a
renderer does when a picture stalls or its OpenGL fails is tests/test_renderer.py's.
"""

from __future__ import annotations

import base64
import errno
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from rtb.core.runner import RunVoid, refuse_void
from rtb.core.voids import void_of
from rtb.hosts import gpus as machine
from rtb.trial.classify import classify

POSE = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0]


def _classified(plant: dict) -> dict:
    record = {"problems": [], "notes": []}
    classify(record, {"client_connected": True, "plant": plant}, "")
    return record


def _void(plant: dict, why: str) -> None:
    """The run is void by the camera, its reason `why`: where a run must count (a test's, the world lane's, a baseline's)
    it raises, a run plays it again (rtb/core/voids.py's `void_of`), and its record is invalid, saying so."""
    result = {"case": "h1-go", "robot": "microduck", "seed": 0, "client_connected": True, "plant": plant}
    with pytest.raises(RunVoid, match="camera_failed"):
        refuse_void(result)
    assert void_of(result)["why"] == why
    record = _classified(plant)
    assert record["valid"] is False and record["problems"] == [f"void, camera_failed: {why}"], record


class _Link:
    """A camera's part on a renderer that draws nothing (link.py's `Remote` or `Local`): its `fail_at`th picture fails,
    as one whose scene the renderer dropped; `refuse` makes its renderer take no part."""

    def __init__(self, fail_at: int):
        self.draws, self.fail_at, self.refuse = 0, fail_at, None
        self.said = {"device": "gpu:0", "gl": "a stand-in", "scene": {}, "part": {}}
        self.sizes: list[tuple[int, int]] = []
        self.closed = threading.Event()

    def join(self, scene: dict, part: dict, npz: bytes | None = None) -> _Link:
        if self.refuse:
            raise RuntimeError(f"the renderer took no camera: {self.refuse}")
        self.sizes = [(int(v["width"]), int(v["height"])) for v in part["views"]]
        self.depths = [size for size, view in zip(self.sizes, part["views"]) if view.get("depth")]
        return self

    def draw(self, poses: dict) -> tuple[float, list[np.ndarray]]:
        self.draws += 1
        if self.draws == self.fail_at:
            raise RuntimeError("the renderer drew no picture: its scene was dropped")
        rgb = [np.zeros((h, w, 3), np.uint8) for w, h in self.sizes]
        return 1.0, rgb + [np.full((h, w), self.draws, np.float32) for w, h in self.depths]

    def close(self) -> None:
        self.closed.set()


@pytest.fixture
def stand_in_renderer(monkeypatch) -> _Link:
    """The camera's link to its renderer, stood in for (the module's text), and its world's scene named without
    building it."""
    from rtb.render import camera, link

    made = _Link(fail_at=4)
    monkeypatch.setattr(link, "join", made.join)
    monkeypatch.setattr(camera, "scene_of", lambda world, samples, people: {"visual": "v", "people": None,
                                                                             "samples": samples})
    return made


@pytest.mark.contract
def test_observation_never_renders_a_new_pose_to_fill_an_older_frame():
    from types import SimpleNamespace
    from rtb.mujoco.plant import MujocoPlant

    frame = {"t": 0.25, "data": "delivered"}
    eye = SimpleNamespace(cfg={"depth": True}, camera=object(), ready=lambda now: frame)
    plant = SimpleNamespace(body=lambda name: SimpleNamespace(observe=dict), data=SimpleNamespace(time=0.5),
                            eyes={"robot": eye}, _realism=None,
                            render_depth=lambda name: pytest.fail("sensor read performed a new render"))
    assert MujocoPlant.observe(plant)["camera"] is frame


@pytest.mark.contract
def test_delayed_rgb_and_depth_come_from_one_exposure(stand_in_renderer) -> None:
    from rtb.mujoco.camera import FrameDelay, decode_depth_png16
    from rtb.render.camera import Camera

    camera = Camera("house", width=64, height=48, depth=(0.1, 6.0),
                    views=[{"name": "wrist", "width": 16, "height": 12, "fovy": 60}])
    delay = FrameDelay(0.15)
    try:
        for t in (0.0, 0.1):
            delay.push(camera.draw(5, t, POSE))
        assert delay.ready(0.14) is None
        first = delay.ready(0.15)
        assert delay.ready(0.24)["depth"] == first["depth"]
        for i, frame in enumerate([first, delay.ready(0.25)]):
            assert frame["t"] == i * 0.1 and frame["views"]["wrist"]["width"] == 16
            z = decode_depth_png16(base64.b64decode(frame["depth"]["data"]))
            assert z.shape == (48, 64)
            assert np.median(z) == pytest.approx(i + 1, abs=0.01)
        assert stand_in_renderer.draws == 2 and stand_in_renderer.depths == [(64, 48)]
    finally:
        camera.close()


@pytest.mark.contract
def test_a_camera_whose_picture_fails_stops_and_the_run_is_void_naming_it(stand_in_renderer, capsys) -> None:
    from rtb.render.camera import Camera

    camera = Camera("house", width=64, height=48)
    try:
        asked = []
        for i in range(6):  # a picture each 0.2 s of the run: the fourth fails
            asked.append(camera.request(0.2 * i, POSE))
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
    assert report["error_t"] == 0.6 and "its scene was dropped" in report["error"], report
    assert report["device"] == "gpu:0" and report["gl"] == "a stand-in" and report["draw_ms_median"] == 1.0, report
    assert "its scene was dropped" in capsys.readouterr().err  # the world's log has how
    assert stand_in_renderer.closed.is_set(), "a stopped camera's part goes"
    _void({"camera": report}, f"the robot's camera stopped at 0.6 s: {report['error']}")
    healthy = {"camera": {**report, "error": None}}
    assert _classified(healthy)["valid"] is True and refuse_void({"plant": healthy}) == {"plant": healthy}


@pytest.mark.contract
@pytest.mark.parametrize("fails", ["its join", "its first picture"])
def test_a_camera_that_does_not_start_or_draw_its_first_picture_is_a_start_the_machine_failed(
        stand_in_renderer, monkeypatch, fails) -> None:
    """A camera its renderer takes no part of (the renderer gone, or ending as it asked), or whose first picture fails,
    starts no solver: its start is the machine's, named `camera_failed` as in the run, so the episode is a void its run
    plays again (rtb/trial/play.py's `_setup`). Until 1 December 2026 a camera that did not start ended its world with
    a plain error."""
    from types import SimpleNamespace

    from rtb.mujoco.eye import Eye
    from rtb.trial.play import NotStarted, _setup

    if fails == "its join":
        stand_in_renderer.refuse = "it was ending"
    else:
        stand_in_renderer.fail_at = 1
    monkeypatch.setattr("rtb.mujoco.eye.camera_pose", lambda adapter, cfg: POSE)
    monkeypatch.setattr("rtb.mujoco.eye.hidden_models", lambda world, seed: [])
    adapter = SimpleNamespace(camera_latency_s=0.0, camera_housing=(), camera_sees_self=False, view_poses=lambda: None,
                              camera_views=lambda: None, view=SimpleNamespace(bodies=(), prefix=""),
                              camera_name="front")
    plant = SimpleNamespace(data=SimpleNamespace(time=0.0), movers=[], pellets=None, adapters={"robot": adapter},
                            object_bodies={}, station_bodies=[])
    eye = Eye(plant, "robot", {"hz": 5.0, "width": 64, "height": 48, "fovy": 70.0})
    said = ("the robot's camera did not start: RuntimeError: the renderer took no camera: it was ending"
            if fails == "its join" else "the robot's camera couldn't draw its first picture: RuntimeError")
    try:
        with pytest.raises(NotStarted, match=said) as e, _setup():
            eye.start("house", 0, None)
    finally:
        eye.close()
    assert e.value.void["failure"] == "camera_failed", e.value.void


def test_a_raw_camera_whose_kept_picture_fails_to_write_stops_and_the_run_is_void(stand_in_renderer, tmp_path,
                                                                                  capsys) -> None:
    """A raw camera (a kit's `raw`, the Microduck's) keeps a JPEG of its picture in `record_dir` after the kit has the
    picture: a write that fails there stops the camera as a picture that fails does, with the picture's time, and no
    later request is taken."""
    from rtb.render.camera import Camera

    stand_in_renderer.fail_at = 0  # every picture is drawn: the write fails
    given = []
    eyes = tmp_path / "eyes"
    camera = Camera("house", width=64, height=48, encoding="rgb", raw=lambda t, rgb: given.append(t),
                    record_dir=eyes, name="head")
    (eyes / "head").write_bytes(b"")  # a file where its camera's folder goes: the kept picture's write fails
    try:
        camera.draw(5.0, 0.0, POSE)
        camera.settle(time.monotonic() + 5.0)  # includes recording after the raw frame was published
        asked = [camera.request(0.2 * i, POSE) for i in (1, 2)]
        report = camera.report()
    finally:
        camera.close()
    assert given == [0.0] and asked == [None, None], (given, asked)
    assert report["error_t"] == 0.0 and "FileExistsError" in report["error"] and report["skipped_requests"] == 2, report
    assert report["error_stage"] == "record"
    assert "FileExistsError" in capsys.readouterr().err  # the world's log has how
    _void({"camera": report}, f"the robot's camera stopped at 0 s: {report['error']}")


@pytest.mark.contract
def test_a_picture_asked_for_is_its_own_or_why_there_is_none_and_never_the_one_before_it(stand_in_renderer,
                                                                                         tmp_path) -> None:
    """`rtb dev render` draws a world's views one after another: where one can't be drawn it ends by name, with no file for
    that view; until 30 November 2026 it wrote the view before it again, under the failed one's name. And a picture
    still owed when its camera is closed is settled as the camera closes: drawn, where its picture was begun, or said
    not to be; never left waiting, never another's."""
    from rtb.mujoco import stills
    from rtb.render.camera import Camera

    stand_in_renderer.fail_at = 3  # the plan, the first spot's view, then the second's
    with pytest.raises(RuntimeError, match="its scene was dropped"):
        stills.render_stills("house", tmp_path / "stills", width=64, height=48)
    files = sorted(f.name for f in (tmp_path / "stills").iterdir())
    assert len(files) == 2 and files[0].startswith("eye_") and files[1] == "plan.jpg", files

    stand_in_renderer.fail_at = 0
    camera = Camera("house", width=64, height=48)
    owed = camera.request(0.5, POSE)
    camera.close()
    try:
        assert owed.picture(0.1)["t"] == 0.5  # begun before the close: drawn
    except RuntimeError as e:
        assert "drew no picture of t 0.5 s: the camera was closed first" in str(e)
    with pytest.raises(RuntimeError, match="took no request for a picture of t 1 s: it is closed"):
        camera.draw(5.0, 1.0, POSE)


SPARK = [{"software": False, "nvidia": True, "nodes": ["/dev/dri/card1", "/dev/dri/renderD128"]},  # NVIDIA's own
         {"software": False, "nvidia": False, "nodes": ["/dev/dri/card1", "/dev/dri/renderD128"]},  # Mesa's view of it
         {"software": True, "nvidia": False, "nodes": []}]


@pytest.mark.contract
def test_the_egl_device_that_draws_is_the_gpus_own_and_the_cpus_is_mesas_software_one() -> None:
    """EGL lists a machine's devices without saying which a renderer should use, and MuJoCo takes the first that starts.
    On the DGX Spark, on the host and in a container given the GPU, the list is NVIDIA's own device, Mesa's view of
    the same card, which starts no display, and Mesa's software device (read there, 29 November 2026): the GPU's is
    NVIDIA's own and the CPU's the last. A Mesa GPU is found by its node among several; a GPU with no device in the
    list (a container not given it) is an error that says what to do, never the software device; and WSL2's d3d12
    driver draws in the software device's place."""
    from rtb.render import gl

    gb10 = machine.Gpu(0, "nvidia", "NVIDIA GB10", "nvidia", ("/dev/dri/card1", "/dev/dri/renderD128"), None, smi=0)
    assert gl.egl_index(SPARK, gb10) == 0 and gl.egl_index(SPARK, None) == 2
    laptop = [{"software": False, "nvidia": False, "nodes": ["/dev/dri/card0", "/dev/dri/renderD128"]},
              {"software": False, "nvidia": False, "nodes": ["/dev/dri/card1", "/dev/dri/renderD129"]},
              {"software": True, "nvidia": False, "nodes": []}]
    amd = machine.Gpu(1, "amd", "an AMD card", "amdgpu", ("/dev/dri/card1", "/dev/dri/renderD129"), 8.0)
    assert gl.egl_index(laptop, amd) == 1 and gl.egl_index(laptop, None) == 2
    with pytest.raises(gl.NoContext, match=r"EGL shows no device for gpu:1 \(an AMD card, amdgpu, 8 GB\).*it "
                                           r"shows: Mesa's software device.*RTB_CAMERA_DEVICE=cpu"):
        gl.egl_index(laptop[2:], amd)
    with pytest.raises(gl.NoContext, match="NVIDIA Container Toolkit.*RTB_CAMERA_DEVICE=cpu"):
        gl.egl_index(SPARK[1:], gb10)  # NVIDIA's own device not there: never Mesa's view of the card
    old_driver = [{"software": False, "nvidia": True, "nodes": []}, {"software": False, "nvidia": True, "nodes": []}]
    second = machine.Gpu(1, "nvidia", "the second", "nvidia", (), 24.0, smi=1)
    assert gl.egl_index(old_driver, second) == 1, "a driver that names no nodes: nvidia-smi's order"
    wsl = machine.Gpu(0, "d3d12", "NVIDIA GeForce RTX 5090 Laptop GPU", "dxg", ("/dev/dxg",), 24.0, smi=0)
    assert gl.egl_index(SPARK[2:], wsl) == 0
    with pytest.raises(gl.NoContext, match="no software device.*on the CPU.*libegl-mesa0"):
        gl.egl_index(SPARK[:1], None)


@pytest.mark.contract
def test_pictures_a_kits_ring_refused_make_the_run_void(tmp_path: Path) -> None:
    """LeKiwi's pictures for its robot, with a ring that can't be made where it's asked for (a file where its folder
    goes): every pair is counted as failed, by its error, and the run is void by them."""
    root = tmp_path / "not-a-folder"
    root.write_text("")
    pictures, picture = _pictures("lekiwi", root)
    for t in (0.0, 1 / 30):
        picture(t)
    report = pictures.report()
    pictures.close()
    assert report["written"] == 0 and report["failed"] == 2 and report["error"], report
    _void({"pictures": report}, f"2 of the robot's camera's pictures didn't reach its feed: {report['error']}")


def _pictures(robot: str, root: Path):
    """The kit's pictures for its robot at `root`, and a call that hands it one picture (a pair, for LeKiwi)."""
    from rtb.kits.picture_ring import Crossing, Pictures

    crossing = Crossing(str(root / "camera" / "pictures"))
    if robot == "microduck":
        from rtb.robots.microduck import camera as cam

        pictures, rgb = cam.RawPictures(crossing), np.zeros((cam.HEIGHT, cam.WIDTH, 3), np.uint8)
        return pictures, lambda t: pictures(t, rgb)
    from rtb.robots.lekiwi import realtime as cam

    pictures = Pictures(crossing, cam.PARTS, cam.jpeg_pair)
    (fw, fh), (ww, wh) = cam.CAMERA_SIZES[cam.FRONT], cam.CAMERA_SIZES[cam.WRIST]
    front, wrist = np.zeros((fh, fw, 3), np.uint8), np.zeros((wh, ww, 3), np.uint8)
    return pictures, lambda t: pictures(t, front, {cam.WRIST: wrist})


def _fill_rings(robot: str, shm: Path) -> dict:
    """A ring made, the volume then filled (the units' logs) and three more pictures written; then a second ring made on
    the full volume and handed a picture. Both rings' reports, and how many pictures the first had before the fill."""
    shm.mkdir()
    try:
        made, picture = _pictures(robot, shm / "made")
        picture(0.0)
        before = made.report()["written"]
        with open(shm / "filler", "wb", buffering=0) as f:
            try:
                while True:
                    f.write(b"\0" * (1 << 20))
            except OSError as e:
                if e.errno != errno.ENOSPC:
                    raise
        for n in range(1, 4):
            picture(n / 30)
        late, picture = _pictures(robot, shm / "late")
        picture(0.0)
        out = {"before": before, "made": made.report(), "late": late.report()}
        made.close()
        late.close()
        return out
    finally:
        shutil.rmtree(shm, ignore_errors=True)


def _may_unshare() -> bool:
    """Whether this process may make a user and mount namespace of its own (`unshare --map-root-user --mount`). Ubuntu
    refuses an unconfined process's (`kernel.apparmor_restrict_unprivileged_userns`): a shell over ssh, a terminal. It
    allows one under a profile that grants `userns`, as the Claude desktop app's shells run under."""
    return subprocess.run(["unshare", "--map-root-user", "--mount", "true"], capture_output=True).returncode == 0


def _rings_on_a_device_volume(robot: str, scratch: Path) -> dict:
    """`_fill_rings` on a small tmpfs of its own. In a container that is its own /dev/shm. On a Linux host /dev/shm is
    the machine's (61 GB on the DGX Spark, where filling it took 16 s and the memory every other process on the machine
    had), so there it runs in a child with a /dev/shm of its own: a tmpfs the size of a robot's device volume
    (rtb/trial/stack.py's VOLUME_SIZE) in a user and mount namespace where the host allows one
    (`_may_unshare`), else a plain world container's (the world lane's `run`, `scratch` its /out), as where this isn't
    Linux."""
    from rtb.trial.stack import VOLUME_SIZE

    volume = int(VOLUME_SIZE.rstrip("m")) * 2**20
    shm = Path("/dev/shm")
    if os.statvfs(shm).f_blocks * os.statvfs(shm).f_frsize <= volume:
        return _fill_rings(robot, shm / f"rtb-rings-{os.getpid()}")

    def child(tests: str) -> str:  # `_fill_rings` in a fresh interpreter, from the tests' folder as it is there
        return (f"import json, sys; sys.path.insert(0, {tests!r}); "
                f"from test_camera_failures import _fill_rings; from pathlib import Path; "
                f"print(json.dumps(_fill_rings({robot!r}, Path('/dev/shm/rings'))))")

    if _may_unshare():
        run = subprocess.run(["unshare", "--map-root-user", "--mount", "sh", "-c",
                              f'mount -t tmpfs -o size={VOLUME_SIZE} tmpfs /dev/shm && exec "$0" -c "$1"',
                              sys.executable, child(str(Path(__file__).parent))],
                             capture_output=True, text=True, timeout=60)
    else:
        from rtb.hosts import docker_cli
        from rtb.hosts.realtime import lane

        assert docker_cli.docker_ready(), ("this test fills a small /dev/shm of its own: this shell may not make a user "
                                           "namespace for one, and Docker, whose container has one, is not running")
        run = lane.run(lane.image(()), ["-c", child(lane.TESTS)], scratch, timeout_s=300.0)
    assert run.returncode == 0, run.stderr[-3000:]
    return json.loads(run.stdout.splitlines()[-1])


@pytest.mark.linux  # a ring in /dev/shm needs Linux, not a running robot: a plain world container elsewhere
@pytest.mark.parametrize("robot", ["microduck", "lekiwi"])  # their rings
def test_a_ring_keeps_its_room_on_a_volume_filled_after_it_and_one_made_on_a_full_volume_says_why(
        robot: str, tmp_path: Path) -> None:
    rings = _rings_on_a_device_volume(robot, tmp_path)
    assert rings["before"] == 1, rings
    made = rings["made"]  # the ring's room was taken as it was made
    assert made["written"] == 4 and made["failed"] == 0, made
    report = rings["late"]
    assert report["written"] == 0 and report["failed"] == 1 and "No space left" in report["error"], report
    _void({"pictures": report}, f"1 of the robot's camera's pictures didn't reach its feed: {report['error']}")


@pytest.mark.contract
def test_slowest_picture_reports_each_stage_in_ms_only_to_referee(stand_in_renderer, monkeypatch):
    from types import SimpleNamespace

    from rtb.render import camera

    # Control *only* the camera clock. One frame costs 23 ms in the renderer, 1 ms of that is actual drawing,
    # 7 ms for the kit's tap. These observations must survive a later fast picture and a disconnect.
    now = [0.0]
    monkeypatch.setattr(camera, "time", SimpleNamespace(perf_counter=lambda: now[0]))
    draw = stand_in_renderer.draw
    shares = []

    def drawn(poses):
        shares.append(poses.get("frame_timing"))
        now[0] += .023 if poses["t"] == .2 else .002
        return draw(poses)

    def tap(t, *_):
        now[0] += .007

    monkeypatch.setattr(stand_in_renderer, "draw", drawn)
    stream = camera.Camera("house", width=64, height=48, tap=tap)
    stream.live_hz = 5
    try:
        for t in (0.0, .2, .4):
            frame = stream.draw(5, t, POSE)
            assert "slowest" not in frame and "frame_timing" not in frame
        # The first frame is a probe. The next took 30 ms of a 200 ms period, including the tap.
        assert shares == [None, None, pytest.approx([.15, .005])]
        with pytest.raises(RuntimeError):
            stream.draw(5, .6, POSE)
        report = stream.report()
        assert report["slowest"] == {"t": .2, "latency_ms": 30, "dispatch_ms": 0, "draw_ms": 1,
                                      "wait_and_transfer_ms": 22, "process_ms": 7, "publish_ms": 0}
        assert report["error_stage"] == "renderer"
        assert report["error_t"] == .6 and report["frames"] == 3
    finally:
        stream.close()


@pytest.mark.contract
@pytest.mark.parametrize("broken", [False, True])
def test_replay_io_cannot_freeze_the_next_exposure(stand_in_renderer, tmp_path, monkeypatch, broken):
    """A deliberately blocked second JPEG may neither delay the camera nor escape final judging."""
    from rtb.render.camera import Camera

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
    camera = Camera("house", name="front", width=64, height=48, record_dir=tmp_path)
    try:
        camera.draw(3, 0., POSE)
        second = camera.request(.1, POSE)
        assert entered.wait(3)
        assert second.picture(1)["t"] == .1
        assert camera.draw(1, .2, POSE)["t"] == .2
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
