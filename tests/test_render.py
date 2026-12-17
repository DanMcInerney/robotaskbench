"""The cameras in the worlds as built: each layout world's render scene agrees with MuJoCo's collision, its visual model
leaves out a per-seed thing's unused places as MuJoCo does, a robot camera delivers frames in time (LeKiwi's front one,
on its body held still: tests/conftest.py's `held_lekiwi`), a kit's raw camera keeps five of its pictures a second for
its viewers, a tree's renderer in its own container draws for a camera on the host and refuses one by name when its GPU
never reached it, and a product's fisheye lens is drawn as its own projection says. (LeKiwi's pictures through
LeRobot's own client are tests/test_seal.py's, on the real-time host; a renderer's own life, tests/test_renderer.py's.)

These need Blender 5.2 and the downloaded assets (`rtb dev assets`); they skip when either is missing (a world whose own
assets are missing skips alone). The first run builds each render scene and visual model (about a minute) into the
cache; later runs reuse them.
"""

import base64
from dataclasses import asdict, replace
import json
import math
import os
import shutil
import struct
import time

import numpy as np
import pytest

from rtb.blender import blender_exe, run_script
from rtb.core import yamlfile
from rtb.core.world import REPO, WorldMap
from rtb.core.world_layout import layout_of, resolved_placements

CASE = REPO / "cases" / "h1-go.yaml"


def _ready() -> str | None:
    if blender_exe() is None:
        return "Blender is not installed"
    try:
        from rtb.blender.scene import scene_payload

        scene_payload(WorldMap.load("house"))
    except FileNotFoundError as e:
        return f"assets are not downloaded ({e})"
    return None


# one group with test_record.py: GPU-timed tests run one after another, not beside another camera
pytestmark = [pytest.mark.skipif(_ready() is not None, reason=str(_ready())), pytest.mark.xdist_group("render")]


@pytest.fixture(scope="module")
def scene():
    from rtb.blender.scene import build_scene

    return build_scene("house")


def _layout_worlds() -> list[str]:
    return [p.stem for p in sorted((REPO / "worlds").glob("*.yaml"))
            if "layout" in (yamlfile.load(p) or {})]


@pytest.mark.parametrize("world", _layout_worlds())
def test_every_model_in_the_render_sits_where_mujoco_has_it(world):
    """Each placed model in Blender stands at its placement (position, yaw, scale), and its meshes fill exactly its
    normalised bounding box: the frame MuJoCo's collision shapes are stored in. To 1 cm."""
    from rtb.blender.scene import build_scene, scene_payload

    try:
        scene_payload(WorldMap.load(world))
    except FileNotFoundError as e:
        pytest.skip(f"{world}: assets are not downloaded ({e})")
    blend = build_scene(world)
    places, bbox = resolved_placements(layout_of(WorldMap.load(world)))
    seen = run_script("bl_inspect.py", {"names": [p.name for p in places]}, blend=blend)
    bad = []
    for p in places:
        if p.name not in seen:
            bad.append(f"{p.name} missing from the render")
            continue
        m = np.array(seen[p.name]["matrix"])
        c, s = math.cos(p.yaw) * p.scale, math.sin(p.yaw) * p.scale
        want = np.array([[c, -s, 0, p.x], [s, c, 0, p.y], [0, 0, p.scale, p.z], [0, 0, 0, 1]])
        if np.abs(m - want).max() > 1e-3:
            bad.append(f"{p.name}: placed at {m[:3, 3].round(3)}, not {want[:3, 3]}")
        sx, sy, sz = bbox[p.asset]
        lo, hi = np.array(seen[p.name]["lo"]), np.array(seen[p.name]["hi"])
        err = max(np.abs(lo - [-sx / 2, -sy / 2, 0]).max(), np.abs(hi - [sx / 2, sy / 2, sz]).max())
        if err > 0.01:
            bad.append(f"{p.name}: its meshes miss its bounding box by {err:.3f} m")
    assert not bad, bad


CHOICE_WORLDS = [w for w in _layout_worlds() if layout_of(WorldMap.load(w)).choices]


@pytest.mark.parametrize("world", CHOICE_WORLDS)
def test_the_camera_shows_a_per_seed_thing_only_where_mujoco_has_it(world):
    """A thing placed per seed (layout `choices`) is in the visual model at every place it may take, each place an
    object of its own; the camera's model leaves out every place but the seed's, with everything beneath it, as MuJoCo
    builds only the seed's."""
    from rtb.blender.scene import scene_payload
    from rtb.blender.visual import build_visual
    from rtb.core.layout import chosen, fixture_boxes
    from rtb.mujoco.camera import hidden_models
    from rtb.render.part import Part
    from rtb.render.scene import World

    try:
        scene_payload(WorldMap.load(world))
    except FileNotFoundError as e:
        pytest.skip(f"{world}: assets are not downloaded ({e})")
    visual = build_visual(world)
    groups = json.loads((visual / "model.json").read_text(encoding="utf-8"))["groups"]
    table = np.load(visual / "model.npz")["M"]
    triangles = {g: int(table[table[:, 0] == i, 7].sum()) for i, g in enumerate(groups)}
    layout = layout_of(WorldMap.load(world))
    places = [p for p in resolved_placements(layout)[0] + fixture_boxes(layout)
              if p.choice is not None and getattr(p, "visible", True)]
    assert all(triangles.get(p.name, 0) > 0 for p in places), {p.name: triangles.get(p.name) for p in places}
    view = [{"width": 64, "height": 48, "fovy": 60.0}]
    scene = World(visual, None, samples=0, width=64, height=48)  # its model alone: drawn by nothing here
    faces = scene.model.mesh_facenum[scene.model.geom_dataid[scene.ids]]  # each of the world's pieces' triangles
    assert faces.sum() == sum(triangles.values()), "the world's pieces are its meshes, every triangle"
    for seed in (0, 1):  # two seeds that pick another place in each world
        assert seed == 0 or chosen(layout, seed) != chosen(layout, 0), "the seeds pick the same places"
        pick = chosen(layout, seed)
        left_out = {p.name for p in places if p.option != pick[p.choice]}
        hidden = hidden_models(WorldMap.load(world), seed)
        assert set(hidden) == left_out, f"seed {seed}"  # the places MuJoCo leaves out, by name: each place's model is alike
        drawn = int(faces[~Part(scene, view, hidden=hidden).hidden].sum())  # what a camera of this seed may draw
        assert drawn == sum(triangles.values()) - sum(triangles[n] for n in left_out), f"seed {seed}"


def _jpeg_size(data: bytes) -> tuple[int, int]:
    """(width, height) from a JPEG's start-of-frame marker."""
    assert data[:2] == b"\xff\xd8" and data[-2:] == b"\xff\xd9", "not a complete JPEG"
    i = 2
    while i < len(data):
        marker, length = data[i + 1], struct.unpack(">H", data[i + 2:i + 4])[0]
        if 0xC0 <= marker <= 0xC3:
            h, w = struct.unpack(">HH", data[i + 5:i + 9])
            return w, h
        i += 2 + length
    raise AssertionError("no start-of-frame marker")


def test_lekiwis_camera_streams_frames_while_the_world_runs(scene, held_lekiwi):
    from rtb.mujoco.plant import MujocoPlant
    from rtb.testing.baselines import case_for

    case = case_for(CASE, "lekiwi")
    plant = MujocoPlant(render=True)
    try:
        plant.reset(case, 0)  # the first frame, of t = 0, is delivered once the video link's latency has passed
        cfg = plant.cam_cfg
        frames = set()
        t0 = time.perf_counter()
        for k in range(30):  # 1.5 s of the world in real time, holding still
            plant.step(0.05)
            time.sleep(max(0.0, t0 + 0.05 * (k + 1) - time.perf_counter()))
            obs = plant.observe()
            cam = obs.get("camera")
            if cam is not None:
                assert cam["t"] <= obs["t"] + 1e-9
                frames.add(cam["t"])
        data = base64.b64decode(obs["camera"]["data"])
        assert _jpeg_size(data) == (cfg["width"], cfg["height"])
        report = plant.report()["camera"]
    finally:
        plant.close()
    assert min(frames) == 0.0, "the first frame was not the one taken at reset"
    assert len(frames) >= 6, f"only {len(frames)} distinct frames in 1.5 s at 5 Hz"  # 8 expected
    assert obs["t"] - max(frames) <= 0.4, "the newest frame is stale"
    assert report["render_ms_median"] < 200, report  # 5 frames a second; the suite's other workers load the CPU


SLOW_RECORD_S = 0.5  # a record's JPEG and writes, made slow: what the camera must not wait out


def test_a_raw_camera_keeps_five_of_its_pictures_a_second_for_its_viewers(tmp_path, monkeypatch):
    """A kit's raw camera (the Microduck's, 30 a second) gives every picture to the kit, and keeps a JPEG of one of them
    at most five times a second of the pictures' time in its record, as any camera's record is (rtb/record/senses.py).
    The camera is free for the kit's next request while it writes the record (here a slow one)."""
    from rtb.mujoco.camera import look_at
    from rtb.render import camera as cameras

    real = cameras._jpeg
    monkeypatch.setattr(cameras, "_jpeg", lambda *a: time.sleep(SLOW_RECORD_S) or real(*a))
    given, waits = [], []
    camera = cameras.Camera(WorldMap.load("house"), width=64, height=48, encoding="rgb", record_dir=tmp_path,
                            raw=lambda t, rgb: given.append((t, rgb.shape)))
    try:
        for k in range(36):  # 1.2 s of pictures at 30 a second
            ticket = camera.request(k / 30, look_at((0.0, 0.0, 1.2), (1.0, 0.0, 1.0)))
            a = time.perf_counter()
            ticket.picture(60.0)
            waits.append(time.perf_counter() - a)
            assert camera.error is None, camera.error
    finally:
        camera.close()
    assert len(given) == 36
    for k, (t, shape) in enumerate(given):
        assert abs(t - k / 30) <= .5e-9 and shape == (48, 64, 3), (k, t, shape)
    assert max(waits[k] for k in range(0, 36, 6)) < 0.7 * SLOW_RECORD_S, "a picture kept held the camera up"
    kept = tmp_path / "front"  # the camera's own folder in its record
    rows = [json.loads(line) for line in (kept / "index.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["t"] for row in rows] == [0.0, 0.2, 0.4, 0.6, 0.8, 1.0], rows  # the first picture at or after each 0.2 s
    assert all(_jpeg_size((kept / row["file"]).read_bytes()) == (64, 48) for row in rows)


def test_a_trees_renderer_in_its_container_draws_for_a_camera_on_the_host_and_refuses_one_its_gpu_never_reached(
        monkeypatch, tmp_path):
    """A tree's renderer in a container of its own (rtb/render/start.py), as the world's image runs it: with no GPU
    given, on the CPU, it draws the house for a camera on the host over its socket, the render cache read-only to it,
    and the camera's report names the CPU and the renderer (until 29 November 2026 a camera with no GPU refused,
    which kept camera robots off every machine without an NVIDIA GPU: rtb/hosts/gpus.py). A renderer of another
    render cache is another, answering in that cache's folder while the first still answers in its own (on 1 December
    2026 the first held the name, and the second waited its minute for a socket that never came). Told to draw on a
    GPU that never reached its container, it loads no scene, and refuses each camera by name, saying what to do: a
    picture never falls from a GPU to the CPU unsaid. Its own name here, so a renderer of this tree's trials is never
    touched, and its own folder of the render cache, removed once it passes."""
    from rtb.blender.visual import build_visual
    from rtb.hosts import docker_cli, gpus
    from rtb.mujoco.camera import look_at
    from rtb.render import health, link, start
    from rtb.render.camera import Camera

    if not docker_cli.docker_ready():
        pytest.skip("Docker is not running")
    build_visual("house")  # the renderer finds it in the cache, read-only
    monkeypatch.setattr(start, "ident", lambda: f"rtb-render-test-{os.getpid()}")
    passed = False
    try:
        monkeypatch.setenv(link.SOCKET, str(start.ensure("cpu")))
        camera = Camera(WorldMap.load("house"), width=64, height=48)
        try:
            camera.draw(60.0, 0.0, look_at((0.0, 0.0, 1.2), (1.0, 0.0, 1.0)))
            drew = camera.report()
        finally:
            camera.close()
        print("on the CPU:", {k: drew[k] for k in ("device", "gl", "frames")})
        assert drew["device"] == "cpu" and any(r in drew["gl"] for r in ("llvmpipe", "softpipe", "swrast")), drew
        assert drew["frames"] == 1, drew
        mine = start.socket_path("cpu")
        monkeypatch.setenv("RTB_CACHE", str(tmp_path))
        try:
            theirs = start.ensure("cpu")
            assert theirs.is_relative_to(tmp_path) and start.status("cpu") is not None, theirs
        finally:
            start.stop("cpu")
            monkeypatch.setenv("RTB_CACHE", str(mine.parents[2]))
        assert start.socket_path("cpu") == mine and start.status("cpu") is not None, "the first renderer answers still"
        lost = gpus.Gpu(0, "nvidia", "a GPU that never arrived", "nvidia", ("/dev/dri/renderD128",), None, smi=0)
        told = gpus.container_args
        monkeypatch.setattr(gpus, "_FOUND", [lost])
        monkeypatch.setattr(health, "check_gpu", lambda *a, **kw: None)  # the host's GPU, judged fine
        monkeypatch.setattr(gpus, "container_args", lambda gpu, wsl2=False: told(gpu, wsl2)[2:])  # told, not given
        monkeypatch.setenv(link.SOCKET, str(start.ensure("gpu:0")))
        with pytest.raises(RuntimeError, match="the camera did not start") as refused:
            Camera(WorldMap.load("house"), width=64, height=48)
        print("a GPU that never arrived:", refused.value)
        said = str(refused.value)
        assert "on gpu:0: it did not load: NoContext" in said and "gpu:0 (a GPU that never arrived" in said, said
        assert "RTB_CAMERA_DEVICE=cpu" in said, said
        passed = True
    finally:
        for device in ("cpu", "gpu:0"):
            start.stop(device)
    if passed:  # its folder in the render cache, with its renderers' logs, is kept only where it failed
        shutil.rmtree(start.folder(), ignore_errors=True)


def test_the_fisheye_is_drawn_whole_black_outside_its_circle_and_as_its_pinhole_at_its_centre() -> None:
    """The Pupper's lens (rtb/mujoco/lens.py) at a quarter of its size, drawn in the street by one camera beside the
    pinhole look basic draws for it (a further view at the same pose), judged by the double-sphere model's own projection
    (Usenko et al., 2018), not the module's: past the lens's 222 degree circle the picture is black; at the circle's
    rim, past 90 degrees from the lens's axis, the world behind the lens's plane is drawn, which no pinhole sees; and
    every way within 60 degrees of the axis, over all five of the cube's faces it is drawn from, is as the pinhole
    draws it."""
    from rtb.robots.pupper.realtime import CAMERA_LENS
    from rtb.mujoco.camera import look_at
    from rtb.render.camera import Camera

    lens = replace(CAMERA_LENS, fx=CAMERA_LENS.fx / 4, fy=CAMERA_LENS.fy / 4, cx=CAMERA_LENS.cx / 4,
                   cy=CAMERA_LENS.cy / 4, width=350, height=262)
    fovy = math.degrees(2 * math.atan(lens.height / 2 / lens.fx))
    pose = look_at([20.0, 8.0, 0.3], [21.0, 8.0, 0.3])  # in the middle of the road
    camera = Camera(WorldMap.load("street"), width=lens.width, height=lens.height, fovy=fovy, lens=asdict(lens),
                    views=[{"name": "pinhole", "width": lens.width, "height": lens.height, "fovy": fovy}],
                    encoding="rgb", people=False)
    try:
        frame = camera.draw(30.0, 0.1, pose, views=[pose])
    finally:
        camera.close()
    fish = np.frombuffer(base64.b64decode(frame["data"]), np.uint8).reshape(lens.height, lens.width, 3).astype(int)
    pin = np.frombuffer(base64.b64decode(frame["views"]["pinhole"]["data"]), np.uint8).reshape(fish.shape).astype(int)

    def ways(lo: float, hi: float) -> np.ndarray:  # unit rays, in the lens's frame (x right, y down, z ahead)
        t, p = np.meshgrid(np.radians(np.linspace(lo, hi, 40)), np.radians(np.arange(0.0, 360.0, 2.0)))
        return np.stack([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)], axis=-1).reshape(-1, 3)

    def fisheye_at(d: np.ndarray) -> np.ndarray:  # the double-sphere projection, as published
        x, y, z = d.T
        zx = lens.xi * np.linalg.norm(d, axis=1) + z
        den = lens.alpha * np.sqrt(x * x + y * y + zx * zx) + (1 - lens.alpha) * zx
        return np.stack([lens.fx * x / den + lens.cx, lens.fy * y / den + lens.cy], axis=1)

    edge = np.radians(lens.field_deg / 2)
    radius = fisheye_at(np.array([[np.sin(edge), 0.0, np.cos(edge)]]))[0, 0] - lens.cx  # 110 pixels
    v, u = np.mgrid[0:lens.height, 0:lens.width]
    assert not fish[np.hypot(u - lens.cx, v - lens.cy) > radius + 1.5].any()  # black outside, to the last pixel
    rim = np.round(fisheye_at(ways(95.0, 108.0))).astype(int)
    assert (fish[rim[:, 1], rim[:, 0]].sum(axis=1) > 0).mean() > 0.99  # behind the lens's plane, drawn
    d = ways(1.0, 60.0)
    k = lens.height / 2 / math.tan(math.radians(fovy) / 2)
    pu, pv = d[:, 0] / d[:, 2] * k + lens.width / 2 - 0.5, d[:, 1] / d[:, 2] * k + lens.height / 2 - 0.5
    inside = (pu >= 0) & (pu <= lens.width - 1) & (pv >= 0) & (pv <= lens.height - 1)
    f = np.round(fisheye_at(d[inside])).astype(int)
    p = pin[np.round(pv[inside]).astype(int), np.round(pu[inside]).astype(int)]
    assert inside.sum() > 5000 and np.abs(fish[f[:, 1], f[:, 0]] - p).mean() < 4.0
