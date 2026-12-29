"""The renderer (rtb/render), from outside: real engines and processes, on what this machine's cameras draw with, a GPU
or the CPU. A camera's own failures are test_camera_failures.py's, and what a GPU must be test_gpu_guard.py's."""

from __future__ import annotations

import base64
import io
import json
import math
import os
import socket
import subprocess
import sys
import threading
import time
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
from PIL import Image

from rtb.core.case import load_case
from rtb.core.episode import Episode
from rtb.core.world import WorldMap
from rtb.hosts import gpus
from rtb.render.optics import look_at, resolve_lens
from rtb.mujoco.picture import TrialPicture, world_picture
from rtb.mujoco.plant import MujocoPlant
from rtb.render import filament, health, link, pool, serve, wire
from rtb.render.camera import Camera

VIEW = {"width": 160, "height": 120, "fovy": 60.0}
DOWN = [0.0, 0.0, 3.0, *np.eye(3).ravel()]  # a camera 3 m up, looking down
AWAY = (50.0, 0.0)


@pytest.fixture(scope="module", autouse=True)
def draws():
    """What draws here, or a skip; its engine ends with the module."""
    device = gpus.chosen()
    if not filament.drivers(device):
        pytest.skip(f"no Vulkan driver of {device} here")
    yield device
    if filament._ENGINE is not None:
        filament._ENGINE.close()


def at(*places: tuple[float, float]) -> np.ndarray:
    """The poses of a trial's boxes, each on the floor at its place."""
    return np.array([[x, y, 0.2, 1.0, 0.0, 0.0, 0.0] for x, y in places])


def world(folder: Path, name: str, rgb=(0.4, 0.4, 0.4)) -> Path:
    """A floor under a lamp, as a world's picture in the render cache at `folder`."""
    spec = mujoco.MjSpec()
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[5, 5, 0.1], pos=[0, 0, -0.1], rgba=[*rgb, 1])
    spec.worldbody.add_light(pos=[0, 0, 4], dir=[0, 0, -1], diffuse=[0.8] * 3, castshadow=False)
    path = folder / "pictures" / f"{name}.mjb"
    path.parent.mkdir(parents=True, exist_ok=True)
    mujoco.mj_saveModel(spec.compile(), str(path), None)
    return path


def box(*rgb) -> bytes:
    """A trial's model of one box, 40 cm wide."""
    spec = mujoco.MjSpec()
    spec.worldbody.add_body(mocap=True).add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.2] * 3, rgba=[*rgb, 1],
                                                 contype=0, conaffinity=0, mass=0.001)
    return filament.model_bytes(spec.compile())


RED, BLUE = box(0.9, 0.05, 0.05), box(0.05, 0.05, 0.9)


def reds(picture) -> int:
    p = picture.astype(int)
    return int((p[..., 0] - p[..., 2] > 60).sum())


def blues(picture) -> int:
    return reds(picture[..., ::-1])


def test_trials_of_one_world_see_their_own_things_alone_where_their_poses_put_them(tmp_path):
    """The world is on the GPU once, and so is a robot two trials have. Neither trial is in the other's pictures."""
    floor = world(tmp_path, "floor")
    with closing(link.Local(floor, [RED], [VIEW])) as a, closing(link.Local(floor, [RED, BLUE], [VIEW])) as b:
        assert a.session.world is b.session.world and a.session.parts[0][0] is b.session.parts[0][0]
        for _ in range(2):  # and again, once the other has been drawn
            (seen,), (both,) = a.draw(at((0, 0)), [DOWN])[1], b.draw(at(AWAY, (1, 0)), [DOWN])[1]
            assert reds(seen) > 100 and not blues(seen)
            assert blues(both) > 100 and not reds(both)
        y, x = np.nonzero(both[..., 2].astype(int) - both[..., 0] > 60)
        k = 60 / math.tan(math.radians(30))
        assert np.mean(x) == pytest.approx(80 + k * 1.0 / 2.7, abs=3) and np.mean(y) == pytest.approx(60, abs=2)
    with closing(link.Local(floor, [], [VIEW])) as empty:
        assert not reds(empty.draw(np.empty((0, 7)), [DOWN])[1][0]), "nothing stays of a trial that has gone"


def test_views_of_other_sizes_are_one_exposure_and_depth_is_in_metres(tmp_path):
    views = [{**VIEW, "depth": True}, {"width": 64, "height": 90, "fovy": 40.0}]
    with closing(link.Local(world(tmp_path, "floor"), [RED], views)) as camera:
        first, second, depth = camera.draw(at((0, 0)), [DOWN, [*DOWN[:2], 9.0, *DOWN[3:]]])[1]
    assert (first.shape, second.shape, depth.shape) == ((120, 160, 3), (90, 64, 3), (120, 160))
    assert depth[60, 80] == pytest.approx(2.6, abs=2e-3) and depth[5, 5] == pytest.approx(3.0, abs=2e-3)
    assert reds(first) > 5 * reds(second) > 0


def test_a_picture_is_whole_or_drawn_again_and_never_joined_from_two():
    """Vulkan's readback can lose a band of a picture: its pixels are then unwritten (alpha 0, NaN). A depth rounded a
    few ULPs past a plane is no loss."""
    engine = object.__new__(filament.Engine)
    engine._ctx, engine._targets, engine.retries = SimpleNamespace(flush=lambda: None), {}, 0
    good = np.full((3, 5, 4), 255, np.uint8)
    good[..., :3] = np.arange(45).reshape(3, 5, 3)
    lost = good.copy()
    lost[1, 4, 3] = 0
    again = iter([lost, good, lost, lost])
    engine._submit = lambda scene, views, depth: lambda: [next(again)]
    np.testing.assert_array_equal(engine._whole(None, {}, lost, depth=False), good[..., :3])
    assert engine.retries == 2
    with pytest.raises(RuntimeError, match="three incomplete colour pictures.*1 pixels of 15 in \\(4,1\\)"):
        engine._whole(None, {}, lost, depth=False)
    for value, metres in ((0.0, 0.0), (1.0000003576278687, filament.NEAR_M), (-1e-7, 0.0)):
        plane = engine._whole(None, {}, np.array([[value]], np.float32), depth=True)
        assert plane[0, 0] == pytest.approx(metres)
    for value in (np.nan, 1.01, np.inf):
        engine._submit = lambda scene, views, depth, value=value: lambda: [np.array([[value]], np.float32)]
        with pytest.raises(RuntimeError, match="three incomplete depth"):
            engine._whole(None, {}, np.array([[value]], np.float32), depth=True)


@pytest.mark.parametrize("case", ["suites/standard/cases/task-06-kitchen-bimanual-cleanup.yaml",
                                  "suites/standard/cases/task-22-hospital-ward-companion.yaml",
                                  "suites/standard/cases/task-24-trail-canopy-patrol.yaml", "cases/h1-go.yaml"])


def test_a_camera_and_a_ray_meet_the_same_world(case):
    """A picture's depth from the robot's start, all round, is what a ray of the physics' measures there."""
    case = load_case(case)
    with closing(MujocoPlant(direct_dev=True)) as plant:
        plant.reset(case, 0)
        m, d = plant.model, plant.data
        start = plant.truth().pos[next(iter(plant.adapters))]
        eye, view = np.array([start[0], start[1], start[2] + 0.9]), {**VIEW, "depth": True}
        hidden = {g for a in plant.adapters.values() for g in range(m.ngeom) if m.geom_bodyid[g] in a.view.bodies}
        folk = people_bodies(m)
        picture = TrialPicture(m, hidden)
        with closing(link.Local(world_picture(plant.world, 0), picture.models, [view] * 4)) as camera:
            cams = [look_at(eye, eye + [math.cos(a), math.sin(a), -0.3]) for a in np.arange(4) * math.pi / 2]
            depths = camera.draw(picture.poses(d), cams)[1][4:]
        off = []
        for cam, depth in zip(cams, depths):
            rot = np.reshape(cam[3:], (3, 3))
            for v, u in np.ndindex(12, 16):
                x, y = 5 + 10 * u, 5 + 10 * v
                k = math.tan(math.radians(30)) / 60
                ray = rot @ [(x + 0.5 - 80) * k, (60 - y - 0.5) * k, -1.0]
                hit = np.array([-1], np.int32)
                seen = mujoco.mj_ray(m, d, eye, ray, np.array([1, 1, 1, 1, 0, 0], np.uint8), 1, -1, hit)
                if hit[0] in hidden or hit[0] >= 0 and m.geom_bodyid[hit[0]] in folk:
                    continue
                near = depth[max(0, y - 1):y + 2, max(0, x - 1):x + 2]
                off.append(np.abs(near - (seen if 0 <= seen < filament.FAR_M else 0.0)).min() / max(1.0, seen))
        assert len(off) > 500 and np.mean(np.array(off) < 0.05) > 0.97, np.quantile(off, [0.5, 0.9, 0.95, 0.97, 0.99])


def people_bodies(model) -> set[int]:
    from rtb.mujoco import people

    return set(people.cast(model))


def test_people_are_drawn_as_people_and_not_as_the_capsules_they_collide_as():
    """One pose of a walker at a time, where the walker is."""
    with closing(MujocoPlant(direct_dev=True)) as plant:
        plant.reset(load_case("suites/standard/cases/task-22-hospital-ward-companion.yaml"), 0)
        picture = TrialPicture(plant.model)
        folk = people_bodies(plant.model)
        assert folk and not folk & {b for b in picture._bodies if (picture._bodies == b).sum() == 1}, "a person has poses"
        body = next(iter(folk))
        poses, mine = picture.poses(plant.data), picture._bodies == body
        assert (poses[mine, 2] == 0).sum() == 1 and (poses[mine, 2] < -100).sum() == mine.sum() - 1
        x, y = plant.data.xpos[body][:2]
        with closing(link.Local(world_picture(plant.world, 0), picture.models, [VIEW])) as camera:
            cam = look_at((x - 2.0, y, 1.0), (x, y, 1.0))
            here = camera.draw(poses, [cam])[1][0].astype(int)
            poses[mine, 2] = filament.PARK_Z
            changed = np.abs(here - camera.draw(poses, [cam])[1][0]).max(axis=2) > 25
        assert 0.02 < changed.mean() < 0.4, changed.mean()


def test_a_spectator_stands_inside_the_room_with_the_robot_in_the_middle():
    from rtb.mujoco.spectator import clear_view, framing, orbit

    case = load_case("suites/standard/cases/task-31-house-inspect-qa.yaml")
    with closing(MujocoPlant(render=False, direct_dev=True)) as plant, \
            closing(Episode(plant, case, seed=0, clock="fast", control_dt=.1)) as ep:
        for _ in range(10):
            ep.tick()
        robot = plant.body().view
        for dx in (0., .5):  # and half a metre nearer the west wall
            plant.data.qpos[robot.qadr] -= dx
            mujoco.mj_forward(plant.model, plant.data)
            focus, distance, heading = framing(plant, case)
            az, el, far = clear_view(plant, plant.body(), focus, heading, -28., distance)
            pose = np.array(orbit(focus, far, az, el))
            assert pose[0] > 0, pose[:3]
            ray = robot.pos() - pose[:3]
            assert np.dot(ray, -pose[3:].reshape(3, 3)[:, 2]) / np.linalg.norm(ray) > math.cos(math.radians(20)), pose


def test_the_fisheye_is_whole_black_outside_its_circle_and_as_a_pinhole_at_its_centre():
    """A double-sphere lens in the street beside a pinhole at the same pose, by the model's published projection
    (Usenko et al., 2018). Past 90 degrees from its axis it sees behind its own plane."""
    lens = SimpleNamespace(**resolve_lens("fisheye", 350, 262))
    fovy = math.degrees(2 * math.atan(lens.height / 2 / lens.fx))
    pose = look_at([20.0, 8.0, 0.3], [21.0, 8.0, 0.3])  # in the middle of the road
    camera = Camera(world_picture(WorldMap.load("street").for_seed(0), 0), [], width=lens.width, height=lens.height,
                    fovy=fovy, lens=vars(lens), encoding="rgb", depth=(0.1, 10.0),
                    views=[{"name": "pinhole", "width": lens.width, "height": lens.height, "fovy": fovy}])
    with closing(camera):
        frame = camera.draw(60.0, 0.1, pose, np.empty((0, 7)), views=[pose])
    fish = np.frombuffer(base64.b64decode(frame["data"]), np.uint8).reshape(lens.height, lens.width, 3).astype(int)
    pin = np.frombuffer(base64.b64decode(frame["views"]["pinhole"]["data"]), np.uint8).reshape(fish.shape).astype(int)

    def ways(lo: float, hi: float) -> np.ndarray:  # unit rays, in the lens's frame (x right, y down, z ahead)
        t, p = np.meshgrid(np.radians(np.linspace(lo, hi, 40)), np.radians(np.arange(0.0, 360.0, 2.0)))
        return np.stack([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)], axis=-1).reshape(-1, 3)

    def fisheye_at(d: np.ndarray) -> np.ndarray:
        x, y, z = d.T
        zx = lens.xi * np.linalg.norm(d, axis=1) + z
        den = lens.alpha * np.sqrt(x * x + y * y + zx * zx) + (1 - lens.alpha) * zx
        return np.stack([lens.fx * x / den + lens.cx, lens.fy * y / den + lens.cy], axis=1)

    edge = np.radians(lens.field_deg / 2)
    radius = fisheye_at(np.array([[np.sin(edge), 0.0, np.cos(edge)]]))[0, 0] - lens.cx
    v, u = np.mgrid[0:lens.height, 0:lens.width]
    outside = np.hypot(u - lens.cx, v - lens.cy) > radius + 1.5
    depth = _picture(base64.b64decode(frame["depth"]["data"]))
    assert not fish[outside].any() and not depth[outside].any() and depth[lens.height * 3 // 4, lens.width // 2] > 0
    rim = np.round(fisheye_at(ways(95.0, 108.0))).astype(int)
    on = (rim >= 0).all(1) & (rim[:, 0] < lens.width) & (rim[:, 1] < lens.height)
    assert on.sum() > 1000 and (fish[rim[on, 1], rim[on, 0]].sum(axis=1) > 0).mean() > 0.99
    d = ways(1.0, 60.0)
    k = lens.height / 2 / math.tan(math.radians(fovy) / 2)
    pu, pv = d[:, 0] / d[:, 2] * k + lens.width / 2 - 0.5, d[:, 1] / d[:, 2] * k + lens.height / 2 - 0.5
    inside = (pu >= 0) & (pu <= lens.width - 1) & (pv >= 0) & (pv <= lens.height - 1)
    f, p = np.round(fisheye_at(d[inside])).astype(int), np.round(np.stack([pv, pu], 1)[inside]).astype(int)
    assert inside.sum() > 4000 and np.abs(fish[f[:, 1], f[:, 0]] - pin[p[:, 0], p[:, 1]]).mean() < 6.0


def _picture(data: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(data)))


def test_lekiwis_camera_streams_pictures_each_of_its_own_moment(held_lekiwi):
    from rtb.testing.baselines import case_for

    with closing(MujocoPlant(render=True)) as plant:
        plant.on_exposure = lambda frame: None  # simulated time waits for each picture
        plant.reset(case_for("cases/h1-go.yaml", "lekiwi"), 0)
        seen = []
        for _ in range(30):
            plant.step(0.05)
            obs = plant.observe()
            if (cam := obs.get("camera")) is not None:  # not before the link's latency has passed
                assert 0 < obs["t"] - cam["t"] <= 0.4, (obs["t"], cam["t"])
                seen.append(cam["t"])
        cfg, report = plant.cam_cfg, plant.report()["camera"]
        assert _picture(base64.b64decode(obs["camera"]["data"])).shape == (cfg["height"], cfg["width"], 3)
    assert sorted(set(seen)) == pytest.approx(np.arange(0.0, max(seen) + 0.1, 0.2)), seen
    assert report["gl"].startswith("Filament on"), report


@pytest.mark.clock
def test_a_raw_camera_keeps_five_of_its_pictures_a_second_and_never_waits_for_the_disk(tmp_path, monkeypatch):
    """One of 30 a second, with a further view: the kit gets every picture of each, and a JPEG of each is kept five
    times a second of the pictures' time."""
    from rtb.render import camera as cameras

    slow, real = 0.3, cameras._jpeg
    monkeypatch.setattr(cameras, "_jpeg", lambda *a: time.sleep(slow) or real(*a))
    given, waits = [], []
    camera = Camera(world(tmp_path, "floor"), [RED], width=64, height=48, raw=True, record_dir=tmp_path / "eyes",
                    views=[{"name": "wrist", "width": 32, "height": 24}],
                    tap=lambda t, rgb, views: given.append((t, rgb.shape, views["wrist"].shape)))
    with closing(camera):
        for k in range(36):  # 1.2 s of pictures at 30 a second
            ticket, a = camera.request(k / 30, DOWN, at((0, 0)), views=[DOWN]), time.perf_counter()
            ticket.picture(60.0)
            waits.append(time.perf_counter() - a)
            assert camera.error is None, camera.error
    assert given == [(pytest.approx(k / 30, abs=1e-9), (48, 64, 3), (24, 32, 3)) for k in range(36)]
    assert max(waits[k] for k in range(0, 36, 6)) < 0.7 * slow, "a picture kept held the camera up"
    for name, shape in (("front", (48, 64, 3)), ("wrist", (24, 32, 3))):
        kept = tmp_path / "eyes" / name
        rows = [json.loads(line) for line in (kept / "index.jsonl").read_text(encoding="utf-8").splitlines()]
        assert [row["t"] for row in rows] == [0.0, 0.2, 0.4, 0.6, 0.8, 1.0], rows
        assert all(_picture((kept / row["file"]).read_bytes()).shape == shape for row in rows)


def _until(true, seconds: float = 5.0) -> bool:
    end = time.monotonic() + seconds
    while not true() and time.monotonic() < end:
        time.sleep(0.02)
    return true()


def test_a_renderers_workers_draw_this_processs_pictures_and_each_draws_one_world(draws, tmp_path, monkeypatch):
    """The door with two real workers. A camera goes to one that draws nothing, the one that drew its world last if it
    can, and then to one that draws its world, since a worker with two worlds draws both far slower. A worker's end
    takes its own cameras alone, and with none left the renderer is to end."""
    monkeypatch.setenv("RTB_CACHE", str(tmp_path))
    one, two, sock = world(tmp_path, "one"), world(tmp_path, "two", (0.1, 0.6, 0.1)), tmp_path / "r.sock"
    monkeypatch.setattr(health, "gpu_now", lambda smi=0: {"free_mb": 40_000.0, "util": 0.0})
    with closing(pool.Door(sock, draws, print, workers=2)) as door:
        first, second = door.workers
        view = {**VIEW, "depth": True}
        with closing(link.Remote(sock, one, [RED], [view])) as a, closing(link.Local(one, [RED], [view])) as here:
            (there, deep), (mine, near) = a.draw(at((0, 0)), [DOWN])[1], here.draw(at((0, 0)), [DOWN])[1]
            assert a.said == here.said and np.abs(there.astype(int) - mine).mean() < 1.0  # each picture is dithered
            np.testing.assert_allclose(deep, near, atol=1e-3)
            assert first.world == "pictures/one.mjb" and not second.open
            with closing(link.Remote(sock, one, [BLUE], [VIEW])) as b:
                assert blues(b.draw(at((0, 0)), [DOWN])[1][0]) > 100
                assert door.status() == {"device": draws, "workers": 2, "open": 2, "worlds": ["pictures/one.mjb"]}
                assert second.open == 1, "side by side, though one worker already has the world"
                for shares, camera, model in (([0.12, 0.10], a, at((0, 0))), ([0.35, 0.30], b, at((0, 0)))):
                    for _ in range(6):
                        camera.draw(model, [DOWN], frame_timing=shares)
                assert not door.idle(60.0) and door.frame_share() == pytest.approx(0.35), "the busiest worker's"
            assert _until(lambda: door.idle(300.0) or second.open == 0)
            with closing(link.Remote(sock, two, [RED], [VIEW])) as c:
                assert second.world == "pictures/two.mjb" and c.draw(at(AWAY), [DOWN])[1][0][60, 80, 1] > 60
                with closing(link.Remote(sock, one, [RED], [VIEW])), closing(link.Remote(sock, one, [RED], [VIEW])):
                    assert first.open == 3, "not the one with fewer, which draws another world"
                second.process.kill()
                assert _until(lambda: door.idle(300.0) or door.workers == [first])
                with pytest.raises((ConnectionError, RuntimeError)):
                    c.draw(at(AWAY), [DOWN])
                assert reds(a.draw(at((0, 0)), [DOWN])[1][0]) > 100
        for bad, why in ((tmp_path / ".." / "elsewhere.mjb", "elsewhere"), (tmp_path / "none.mjb", "failed to load")):
            with pytest.raises(RuntimeError, match=f"took no camera: .*{why}"):
                link.Remote(sock, bad, [], [VIEW])
        first.process.kill()
        assert _until(lambda: door.idle(300.0)), "with no worker left it ends, and the next trial starts another"
    assert not sock.exists()


def test_an_idle_renderer_ends_only_once_no_other_ones_camera_would_feel_it(draws, tmp_path, monkeypatch):
    """Two checkouts share the device. The idle one's end would freeze the other's camera, so it waits for it to go."""
    monkeypatch.setenv("RTB_CACHE", str(tmp_path))
    file, name = world(tmp_path, "floor"), f"{draws.replace(':', '')}.sock"
    socks = [tmp_path / "render" / tree / name for tree in ("mine", "theirs")]
    for sock in socks:
        sock.parent.mkdir(parents=True)
    env = {**os.environ, "RTB_GPU_MIN_FREE_MB": "1e9"}  # one worker each
    renderers = []

    def begin(sock: Path) -> subprocess.Popen:
        renderers.append(subprocess.Popen([sys.executable, "-m", "rtb.render", str(sock), "--device", draws,
                                           "--idle", "2"], env=env))
        assert _until(lambda: wire.status(sock), 30.0), sock.with_suffix(".log").read_text(encoding="utf-8")
        return renderers[-1]

    try:
        begin(socks[0])
        with closing(link.Remote(socks[0], file, [RED], [VIEW])) as camera:
            theirs = begin(socks[1])
            time.sleep(4.0)
            assert theirs.poll() is None and reds(camera.draw(at((0, 0)), [DOWN])[1][0]) > 100
        assert _until(lambda: [one.poll() for one in renderers] == [0, 0], 15.0)
    finally:
        for renderer in renderers:
            renderer.kill()


def test_an_idle_renderer_does_not_end_between_two_trials_of_anothers_run(tmp_path, monkeypatch):
    """It ended at the first look that found no camera open, and froze the trials that began a second later."""
    from rtb.render import __main__ as renderer
    from rtb.render import pool

    looks = []

    def others_draw(_path) -> bool:  # a camera is open at one look in five, till the fiftieth
        looks.append(0)
        return len(looks) % 5 == 0 and len(looks) <= 50

    door = SimpleNamespace(workers=[1], idle=lambda idle_s: True, frame_share=lambda: None, close=lambda: None)
    monkeypatch.setattr(pool, "Door", lambda *a, **kw: door)
    monkeypatch.setattr(renderer, "others_draw", others_draw)
    monkeypatch.setattr(renderer, "LOOK_S", 0.01)
    monkeypatch.setattr(renderer.signal, "signal", lambda *a: None)
    assert renderer.main([str(tmp_path / "gpu0.sock"), "--device", "gpu:0", "--idle", "1"]) == 0
    assert len(looks) > 50


class _Ready:
    """A worker's process that starts, or ends before it is ready."""

    def __init__(self, control, works: bool):
        if works:
            self.control = control.dup()
            self.control.sendall(b"READY")

    poll = terminate = kill = lambda self: None
    wait = lambda self, timeout=None: 0


def test_as_many_workers_start_as_the_gpus_memory_holds_and_one_that_fails_is_left_out(tmp_path, monkeypatch):
    monkeypatch.setattr(health, "min_free_mb", lambda: 4000.0)
    monkeypatch.setattr(pool.os, "cpu_count", lambda: 8)
    monkeypatch.setattr(gpus, "named", lambda device: None if device == "cpu" else SimpleNamespace(smi=0))
    begun = []

    def spawn(path, device, control, works=lambda n: True):
        begun.append(device)
        return _Ready(control, works(len(begun)))

    for device, free, workers in (("gpu:0", None, 1), ("gpu:0", 5000.0, 1), ("gpu:0", 8500.0, 2), ("gpu:0", 9e4, 8),
                                  ("cpu", None, 2)):
        monkeypatch.setattr(health, "gpu_now", lambda smi, free=free: free and {"free_mb": free, "util": 20.0})
        begun.clear()
        with closing(pool.Door(tmp_path / "r.sock", device, print, spawn=spawn)):
            assert len(begun) == workers, (device, free)
    begun.clear()
    said = []
    with closing(pool.Door(tmp_path / "r.sock", "cpu", said.append, workers=4,
                           spawn=lambda *a: spawn(*a, works=lambda n: n % 2))) as door:
        assert len(door.workers) == 2 and len(said) == 2
    with closing(pool.Door(tmp_path / "r.sock", "cpu", said.append, workers=1,
                           spawn=lambda *a: time.sleep(0.3) or spawn(*a))) as door:
        assert time.monotonic() - door.last < 0.3, "what its workers take to start is no idle time"
    with pytest.raises(RuntimeError, match="no renderer worker started"):
        pool.Door(tmp_path / "r.sock", "cpu", said.append, workers=2, spawn=lambda *a: spawn(*a, works=lambda n: False))


def test_a_workers_answer_that_comes_too_late_is_not_taken_for_the_next(monkeypatch):
    monkeypatch.setattr(pool, "STATUS_S", 0.1)
    ours, theirs = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    with ours, theirs:
        worker = pool._Worker(ours, None)
        assert worker.ask() is None and theirs.recv(8) == b"S"
        theirs.sendall(b'{"open": 1}')  # late
        answers = threading.Thread(target=lambda: theirs.recv(8) and theirs.sendall(b'{"open": 2}'))
        answers.start()
        assert worker.ask() == {"open": 2}
        answers.join()


def test_a_workers_shares_are_its_recent_live_frames_and_pass_over_one_slow_one(tmp_path, monkeypatch):
    now = [10.0]
    monkeypatch.setattr(serve, "time", SimpleNamespace(monotonic=lambda: now[0]))
    worker = serve.Worker(None, tmp_path, None, print)
    fast, slow = object(), object()
    worker.frames = {fast: serve.deque(maxlen=120), slow: serve.deque(maxlen=120)}
    for share in [0.1] * 9 + [2.0]:
        worker._timed(fast, [share, 0.08])
    assert worker.snapshot() == {"open": 2, "latency_share": 0.1, "draw_share": 0.08}
    for _ in range(5):
        worker._timed(slow, [0.54, 0.5])
    assert worker.snapshot()["draw_share"] == pytest.approx(0.58), "all that the process draws"
    for bad in (None, [1], ["a", 1], [-1, 1], [math.nan, 1]):  # a camera that isn't live, or no sense
        worker._timed(fast, bad)
    now[0] += 3
    assert worker.snapshot() == {"open": 2, "latency_share": 0.0, "draw_share": 0.0}


def test_the_wire_never_takes_a_missing_view_for_another():
    layout = list(wire.pixel_layout([dict(width=5, height=3, depth=True), dict(width=2, height=4)]))
    planes = [np.full(shape, i + 1, kind) for i, (shape, kind) in enumerate(layout)]
    assert [p.shape for p in planes] == [(3, 5, 3), (4, 2, 3), (3, 5)]
    a, b = socket.socketpair()
    with closing(wire.Pipe(a)) as one, closing(wire.Pipe(b)) as other:
        one.send({"drawn": {}}, planes)
        one.send({"next": 1})
        _, payload = other.receive(2.0)
        assert other.receive(2.0) == ({"next": 1}, None)
    for seen, sent in zip(wire.unpack_pixels(layout, payload), planes, strict=True):
        np.testing.assert_array_equal(seen, sent)
    for broken in (payload[:-1], payload + b"0"):
        with pytest.raises(ValueError):
            wire.unpack_pixels(layout, broken)


def test_a_drawing_renderer_starts_no_program_to_ask_how_its_gpu_is(monkeypatch):
    """It asks every second, and to start nvidia-smi holds up every live camera."""
    if health.gpu_now() is None:
        pytest.skip("no NVIDIA GPU here")
    said = health.gpu_state()
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: pytest.fail(f"it started {a}"))
    now = health.gpu_now()
    assert abs(now["temp_c"] - said["temp_c"]) < 20 and now["free_mb"] == pytest.approx(said["free_mb"], rel=0.5)


def test_a_picture_is_drawn_only_by_the_driver_of_the_gpu_it_was_given(monkeypatch, tmp_path):
    """Mesa's package holds every vendor's, and Filament aborts on one that finds no GPU of its own."""
    for name in ("intel_icd.json", "lvp_icd.json", "nouveau_icd.json", "radeon_icd.json"):
        (tmp_path / name).write_text("{}")
    for name in ("VK_DRIVER_FILES", "VK_ICD_FILENAMES", gpus.GIVEN):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(filament, "DRIVERS", (str(tmp_path),))
    monkeypatch.setattr(gpus, "_FOUND", [gpus.Gpu(i, "any", "a GPU", kernel, (), None)
                                         for i, kernel in enumerate(("nvidia", "xe", "amdgpu"))])
    assert [[p.name for p in filament.drivers(d)] for d in ("cpu", "gpu:0", "gpu:1", "gpu:2")] == [
        ["lvp_icd.json"], [], ["intel_icd.json"], ["radeon_icd.json"]]


@pytest.mark.stack
@pytest.mark.parametrize("on", ["auto", gpus.CPU])
def test_a_trees_renderer_in_its_container_draws_for_the_host_and_says_why_one_cannot(on, monkeypatch, tmp_path):
    """Under a name and render caches of its own: another cache's is another renderer. One whose GPU never reached it
    says so at once, and what to do: a picture never falls from a GPU to the CPU unsaid."""
    from rtb.hosts import docker_cli
    from rtb.install import images
    from rtb.render import start

    if not docker_cli.docker_ready():
        pytest.skip("Docker is not running")
    monkeypatch.setenv(gpus.SETTING, on)
    draws = gpus.chosen()
    if draws == gpus.CPU and not images.present(images.ref("world")):
        pytest.skip("the world's image is not built")
    monkeypatch.setattr(start, "ident", lambda: f"rtb-render-test-{os.getpid()}")
    caches = [tmp_path / "a", tmp_path / "b"]
    try:
        for cache in caches:
            monkeypatch.setenv("RTB_CACHE", str(cache))
            monkeypatch.setenv(wire.SOCKET, str(start.ensure(draws)))
            with closing(link.join(world(cache, "floor"), [RED], [VIEW])) as camera:
                assert reds(camera.draw(at((0, 0)), [DOWN])[1][0]) > 100 and draws in camera.said["gl"]
        monkeypatch.setenv("RTB_CACHE", str(caches[0]))
        assert start.status(draws)["workers"] >= 1, "the first cache's answers still"
        lost = gpus.Gpu(7, "nvidia", "a GPU that never arrived", "nvidia", (), None, smi=7)
        told = gpus.container_args
        monkeypatch.setattr(gpus, "_FOUND", [lost])
        monkeypatch.setattr(health, "check_gpu", lambda *a, **kw: None)
        monkeypatch.setattr(gpus, "container_args", lambda gpu: told(gpu)[2:])  # told, not given
        a = time.monotonic()
        with pytest.raises(start.NoAnswer, match="ended as it started.*") as why:
            start.ensure("gpu:7")
        assert time.monotonic() - a < start.START_S / 2, "it said so at once"
        assert "no Vulkan driver of gpu:7" in start.socket_path("gpu:7").with_suffix(".log").read_text(), why.value
    finally:
        for cache in caches:
            monkeypatch.setenv("RTB_CACHE", str(cache))
            start.stop(draws)


def test_a_worlds_picture_is_made_once_and_goes_once_nobody_has_used_it_for_a_week(tmp_path, monkeypatch):
    from multiprocessing import get_context

    from rtb.places import compiler

    monkeypatch.setenv("RTB_CACHE", str(tmp_path))
    made, build = tmp_path / "made", compiler.picture

    def picture_of(*a):
        with made.open("a") as f:
            f.write("made ")
        return build(*a)

    monkeypatch.setattr(compiler, "picture", picture_of)
    (tmp_path / "bench.yaml").write_text(
        "name: bench\nspots: {}\nplace: {name: bench, rooms: [{name: hall, vertices: [[0, 0], [4, 0], [4, 3], [0, 3]], "
        "floor_material: 'rgb:0.4,0.4,0.4', wall_material: 'rgb:0.8,0.8,0.8'}]}\n")
    bench = WorldMap.load(tmp_path / "bench.yaml")
    old, used = world(tmp_path, "old"), world(tmp_path, "used")
    os.utime(old, (0, time.time() - 8 * 86400))
    with get_context("fork").Pool(3) as trials:  # three trials start together, each in its own process
        picture, *same = trials.starmap(world_picture, [(bench, 0)] * 3, chunksize=1)
    assert same == [picture] * 2 and made.read_text() == "made "
    assert sorted(p.name for p in picture.parent.iterdir()) == sorted([picture.name, used.name])
    os.utime(picture, (0, 0))
    assert world_picture(bench, 0) == picture and time.time() - picture.stat().st_mtime < 60, "used now"
