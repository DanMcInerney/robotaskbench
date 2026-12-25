"""RTB Balance, 7-Tier Sensor Ladder, Shared-VRAM Place Rendering & Solvability Tests.

Covers:
1. All 7 composable sensor tiers (S0 blind -> S6 outdoor GPS with canopy dropout & true 3D IMU)
2. Universal calibrated 222-deg DoubleSphere fisheye lens & realistic camera degradations
3. Franka Panda unoccluded front RGB-D + wrist cam + 6-axis wrist F/T; ALOHA 3-cam RGB-D + F/T
4. Shared-VRAM PlacePool render daemon serving multiple concurrent Place trials from 1 GPU scene
5. New PBR worlds (`outdoor_trail`, `parking_lot`) & upgraded Ackermann `delivery_rover` control
6. Strict RTB balance invariants (6x6 domains, 13 lean robots, 12 worlds, 100% physics: calibrated,
   0/72 N/A, per-seed randomization, 100% falls_fail on legged, Microduck multi-yaw stability)
7. Live end-to-end physical solvability on Ackermann parking (`task-14`) & Active Inspect QA (`task-31`)
"""

from __future__ import annotations

import base64
import io
import math
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from score_checks import check_pass_score

from rtb.bench.check import check as check_bench
from rtb.bench.suites import audit_suite, resolve_suite_bench, suite_info
from rtb.core.case import Case, load_case
from rtb.core.episode import Episode
from rtb.mujoco.camera import decode_depth_png16, encode_depth_png16
from rtb.mujoco.place_camera import MujocoPlaceCamera
from rtb.mujoco.plant import MujocoPlant
from rtb.render import filament
from rtb.render.serve import Door


def _decode_cam_rgb(cam_frame: dict) -> np.ndarray:
    raw = base64.b64decode(cam_frame["data"]) if isinstance(cam_frame["data"], str) else cam_frame["data"]
    return np.asarray(Image.open(io.BytesIO(raw)))


def test_local_and_shared_place_cameras_deliver_the_same_rgbd_frame(monkeypatch, tmp_path):
    from types import SimpleNamespace
    import mujoco
    from rtb.render.wire import SOCKET

    class Sensor:
        depth = False

        def __init__(self, model, width, height):
            self.model, self.size = model, (height, width)

        def enable_depth_rendering(self):
            self.depth = True

        def disable_depth_rendering(self):
            self.depth = False

        def update_scene(self, data, camera, scene_option):
            assert data.time in (0.0, 0.5) and self.model.geom_group[0] == 5
            self.x = data.cam_xpos[camera, 0]

        def render(self):
            if self.depth:
                return np.full(self.size, self.x, np.float32)
            return np.full((*self.size, 3), int(100 * self.x), np.uint8)

        def close(self):
            pass

    monkeypatch.setattr(mujoco, "Renderer", Sensor)
    monkeypatch.setattr(filament, "is_available", lambda: False)
    monkeypatch.delenv(SOCKET, raising=False)
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><camera name="rtb_eye"/><geom size=".1"/></worldbody></mujoco>')
    plant = SimpleNamespace(model=model, data=mujoco.MjData(model))
    cfg = {"width": 32, "height": 24, "fovy": 72, "depth": True, "seed": 6}
    wrist = {"name": "wrist", "width": 16, "height": 12}
    sock = tmp_path / "place.sock"
    server = Door(SimpleNamespace(device="cpu"), sock, say=lambda _: None)
    frames = []
    try:
        for shared in [False, True]:
            if shared:
                monkeypatch.setenv(SOCKET, str(sock))
            cam = MujocoPlaceCamera(plant, cfg, views=[wrist], hide_geoms={0})
            try:
                assert (cam._remote_pipe is not None) == shared
                pose = [1.0, 0, 0, *np.eye(3).ravel()]
                frames.append(cam.draw(5, 0.5, pose, views=[[2.0, *pose[1:]]]))
            finally:
                cam.close()
        # A renderer can skip an exposure. Neither that nor adding a wrist view may change front sensor noise.
        sampled = []
        for views in ([], [wrist]):
            cam = MujocoPlaceCamera(plant, dict(cfg, noise_std=12), views=views, hide_geoms={0})
            try:
                if views:
                    cam.draw(5, 0, pose)
                frame = cam.draw(5, 0.5, pose)
                sampled.append((frame["data"], frame["depth"]))
            finally:
                cam.close()
        assert sampled[0] == sampled[1]
    finally:
        server.close()
    assert model.geom_group[0] == 0 and model.cam_fovy[0] == 45
    assert frames[0] == frames[1]
    assert _decode_cam_rgb(frames[0]).mean() == 100
    assert _decode_cam_rgb(frames[0]["views"]["wrist"]).mean() == 200
    z = decode_depth_png16(base64.b64decode(frames[0]["depth"]["data"]))
    assert z.shape == (24, 32) and np.median(z) == pytest.approx(1.0, abs=0.005)
    assert z.std() > 0  # the same seeded noise on both paths


def test_mixed_place_views_share_an_atlas_and_keep_depth_in_wire_order():
    from rtb.render import wire
    from rtb.render.place_service import draw_views

    pose = [0, 0, 0, *np.eye(3).ravel()]
    front = dict(width=5, height=3, fovy=60, pose=pose, depth=True)
    wrist = dict(width=2, height=4, fovy=90, pose=pose)
    views = [front, wrist]
    snapshot = object()

    class Atlas:
        def render_rgb_atlas(self, data, tiles, *, depth_indices):
            assert data is snapshot
            assert [(w, h, p[2]) for w, h, p in tiles] == [(5, 3, 60), (2, 4, 90)]
            assert depth_indices == [0]
            rgb = [np.full((h, w, 3), w, np.uint8) for w, h, _ in tiles]
            return [*rgb, np.arange(15, dtype=np.float32).reshape(3, 5)]

    def render(view, *, depth):
        pytest.fail("a Filament exposure must never create a second OpenGL renderer")

    planes = draw_views(Atlas(), snapshot, views, render)
    payload = b"".join(plane.tobytes() for plane in planes)
    layout = list(wire.pixel_layout(views))
    for bottom_up in [False, True]:
        unpacked = wire.unpack_pixels(layout, payload, bottom_up=bottom_up)
        for expected, actual in zip(planes, unpacked, strict=True):
            np.testing.assert_array_equal(actual, expected[::-1] if bottom_up else expected)
    for broken in [payload[:-1], payload + b"0"]:
        with pytest.raises(ValueError):
            wire.unpack_pixels(layout, broken, bottom_up=False)


def test_fisheye_depth_uses_all_faces_and_masks_the_same_pixels_as_rgb():
    from rtb.mujoco.camera import resolve_lens
    from rtb.mujoco.lens import first_picture

    projection = first_picture(64, 48, 60, resolve_lens("fisheye", 64, 48), depth=True)
    planes = [np.ones((v["height"], v["width"]), np.float32) for v in projection.views]
    rgb = projection.picture(lambda i: np.full((*planes[i].shape, 3), 255, np.uint8))
    distance = projection.depth(planes)
    assert len(planes) > 1 and distance.shape == (48, 64)
    np.testing.assert_array_equal(distance > 0, rgb[..., 0] > 0)
    assert distance[0, 0] == 0 and distance[22, 31] == pytest.approx(1, abs=0.01)
    assert 1.3 < distance.max() <= np.sqrt(3)


@pytest.mark.parametrize("ortho,expected", [(False, 1.6), (True, 2.5)])
def test_reverse_z_recovers_metric_camera_depth(ortho, expected):
    from types import SimpleNamespace
    from rtb.render.part import _depth_metres

    camera = SimpleNamespace(frustum_near=1.0, frustum_far=4.0, orthographic=ortho)
    samples = np.array([1.0, 0.5, 0.0], dtype=np.float32)
    _depth_metres(samples, camera)
    np.testing.assert_allclose(samples, [1.0, expected, 4.0])


def test_depth_png_preserves_sensor_millimetres():
    mm = np.arange(10100, dtype=np.uint16).reshape(100, 101)
    depth = encode_depth_png16(mm.astype(np.float32) / 1000)
    with Image.open(io.BytesIO(depth)) as image:
        assert image.format == "PNG"
        expected = np.where((mm >= 50) & (mm <= 10000), mm, 0)
        np.testing.assert_array_equal(np.asarray(image), expected)


@pytest.mark.parametrize("step", [1, 2, 13])
def test_depth_png_handles_byte_wrap_row_boundaries_and_invalid_samples(step):
    # The high byte also changes when a millimetre value crosses 255.
    values = np.array([[65535, 0, 256, 255, 1, 257, 65534, 10, 4096, 0, 100, 512, 256],
                       [1, 65534, 0, 256, 255, 257, 4, 300, 0, 65535, 3, 9, 255]], dtype=np.uint16)
    z = values.astype(np.float32) / 1000
    z[0, 1], z[0, 9], z[1, 8] = np.nan, np.inf, -np.inf
    encoded = encode_depth_png16(z[:, ::step], min_m=.0005, max_m=66)
    with Image.open(io.BytesIO(encoded)) as image:
        image.verify()
    with Image.open(io.BytesIO(encoded)) as image:
        np.testing.assert_array_equal(np.asarray(image), values[:, ::step])


# ------------------------------------------------------------------
# 1. All 7 Composable Sensor Tiers (S0 - S6)
# ------------------------------------------------------------------
@pytest.mark.xdist_group("render")
def test_sensor_ladder_s0_blind_and_s1_degraded_grayscale():
    # S0: Camera-off blind TurtleBot3 (task-13)
    c_s0 = load_case("suites/standard/cases/task-13-office-blind-lidar-mail.yaml").model_copy(update={"limit_s": 2.0})
    p0 = MujocoPlant(render=True, direct_dev=True)
    try:
        ep0 = Episode(p0, c_s0, seed=0, clock="fast", control_dt=0.1, label="s0")
        try:
            ep0.tick()
            obs0 = p0.observe("robot")
            assert obs0.get("camera") is None, "S0 blind task must not expose camera frames"
        finally:
            ep0.close()
    finally:
        p0.close()

    # S1: Degraded 240x180 monochrome/grayscale noisy camera (task-31)
    c_s1 = load_case("suites/standard/cases/task-31-house-inspect-qa.yaml").model_copy(update={"limit_s": 2.0})
    p1 = MujocoPlant(render=True, direct_dev=True)
    try:
        ep1 = Episode(p1, c_s1, seed=0, clock="fast", control_dt=0.1, label="s1")
        try:
            for _ in range(3):
                ep1.tick()
            obs1 = p1.observe("robot")
            cam1 = obs1["camera"]
            rgb1 = _decode_cam_rgb(cam1)
            assert rgb1.shape == (180, 240, 3)
            assert float(rgb1.std()) > 8.0
            # Grayscale image has near-zero chroma spread across R/G/B (allowing minor JPEG chroma rounding)
            chroma = np.abs(rgb1[:, :, 0].astype(float) - rgb1[:, :, 2].astype(float)).mean()
            assert chroma < 4.0, f"Expected grayscale camera, got chroma diff {chroma:.2f}"
        finally:
            ep1.close()
    finally:
        p1.close()


@pytest.mark.xdist_group("render")
def test_sensor_ladder_s2_universal_fisheye_and_s5_rgbd_multicam_ft():
    # S2: Universal calibrated 222-deg DoubleSphere fisheye on Unitree Go2 (task-19)
    c_s2 = load_case("suites/standard/cases/task-19-yard-fisheye-ramp.yaml").model_copy(update={"limit_s": 2.0})
    p2 = MujocoPlant(render=True, direct_dev=True)
    try:
        ep2 = Episode(p2, c_s2, seed=0, clock="fast", control_dt=0.1, label="s2")
        try:
            for _ in range(3):
                ep2.tick()
            obs2 = p2.observe("robot")
            rgb2 = _decode_cam_rgb(obs2["camera"])
            assert rgb2.shape == (360, 480, 3)
            assert float(rgb2.std()) > 20.0
            # Circular 222-deg fisheye mask produces black outer corners and bright active center
            assert float(rgb2[:12, :12].mean()) < 10.0
            assert float(rgb2[150:210, 210:270].mean()) > 30.0
            # LiDAR and GPS explicitly disabled on task-19
            assert "gps" not in obs2
        finally:
            ep2.close()
    finally:
        p2.close()

    # S5: Franka Panda unoccluded front RGB-D + wrist cam + 6-axis wrist Force/Torque (task-05)
    c_s5 = load_case("suites/standard/cases/task-05-workshop-ft-kitting.yaml").model_copy(update={"limit_s": 2.0})
    p5 = MujocoPlant(render=True, direct_dev=True)
    try:
        ep5 = Episode(p5, c_s5, seed=0, clock="fast", control_dt=0.1, label="s5")
        try:
            for _ in range(3):
                ep5.tick()
            obs5 = p5.observe("robot")
            cam5 = obs5["camera"]
            front_rgb = _decode_cam_rgb(cam5)
            wrist_rgb = _decode_cam_rgb(cam5["views"]["wrist"])
            d_raw = cam5["depth"]["data"] if isinstance(cam5["depth"], dict) else cam5["depth"]
            if isinstance(d_raw, str):
                d_raw = base64.b64decode(d_raw)
            depth = decode_depth_png16(d_raw)
            assert front_rgb.shape == (480, 640, 3) and float(front_rgb.std()) > 15.0
            assert wrist_rgb.shape == (480, 640, 3) and float(wrist_rgb.std()) > 10.0
            assert depth.shape == (480, 640)
            assert float(np.median(depth)) > 0.45, f"Panda front camera occluded (median depth={np.median(depth):.3f}m)"
            ft = obs5["force_torque"]
            assert len(ft["force"]) == 3 and len(ft["torque"]) == 3 and ft["norm_n"] >= 0.0
        finally:
            ep5.close()
    finally:
        p5.close()


def test_sensor_ladder_s3_ultrasonic_bumpers_and_s6_gps_canopy_dropout():
    # S3: Delivery Rover RGB + 6-way ultrasonic closeness + directional bumpers (LiDAR & GPS OFF) on parking_lot
    c_s3 = load_case("suites/standard/cases/task-14-lot-ackermann-parking.yaml").model_copy(update={"limit_s": 4.0})
    p3 = MujocoPlant(render=False, direct_dev=True)
    try:
        ep3 = Episode(p3, c_s3, seed=0, clock="fast", control_dt=0.05, label="s3")
        try:
            for _ in range(4):
                ep3.tick()
            obs3 = p3.observe("robot")
            assert "gps" not in obs3, "task-14 explicitly disables GPS"
            assert "proximity" in obs3 and len(obs3["proximity"]) == 6
            assert {r["name"] for r in obs3["proximity"]} == {
                "front", "front_left", "front_right", "left", "right", "rear"
            }
            assert obs3["bumper"]["any"] is False, f"False-positive bumper on flat asphalt: {obs3['bumper']}"
            assert "imu" in obs3 and len(obs3["imu"]["orientation_xyzw"]) == 4

            # Verify Ackermann driving & turning work cleanly
            p0 = p3.truth().pos["robot"].copy()
            yaw0 = float(obs3["pose"][3])
            p3.command({"verb": "drive_ackermann", "speed": 1.4, "steer": 0.35, "ttl_s": 2.0}, robot="robot")
            for _ in range(25):
                ep3.tick()
            p1 = p3.truth().pos["robot"].copy()
            yaw1 = float(p3.observe("robot")["pose"][3])
            assert float(np.hypot(p1[0] - p0[0], p1[1] - p0[1])) > 0.5
            assert abs(yaw1 - yaw0) > 0.15
        finally:
            ep3.close()
    finally:
        p3.close()

    # S6: Outdoor GPS with explicit canopy GPS-denied dropout region on outdoor_trail (task-24)
    c_s6 = load_case("suites/standard/cases/task-24-trail-go2-gps-patrol.yaml").model_copy(update={"limit_s": 2.0})
    p6 = MujocoPlant(render=False, direct_dev=True)
    try:
        ep6 = Episode(p6, c_s6, seed=0, clock="fast", control_dt=0.1, label="s6")
        try:
            ep6.tick()
            gps_open = p6.observe("robot")["gps"]
            assert gps_open["denied"] is False and gps_open["status"] == 0
            assert np.isfinite(gps_open["lat"]) and np.isfinite(gps_open["lon"])

            # Teleport robot inside `canopy_zone` (x=24.8, y=8.2) and verify GPS cleanly drops out
            ad = p6.adapters["robot"]
            qadr = int(ad.view.qadr)
            p6.data.qpos[qadr : qadr + 3] = [24.8, 8.2, 0.35]
            p6.step(0.02)
            gps_denied = p6.observe("robot")["gps"]
            assert gps_denied["denied"] is True and gps_denied["status"] == -1
            assert math.isnan(gps_denied["lat"]) and gps_denied["enu_m"] is None
        finally:
            ep6.close()
    finally:
        p6.close()


# ------------------------------------------------------------------
# 2. Shared-VRAM PlacePool Daemon Serving Concurrent Place Trials
# ------------------------------------------------------------------
@pytest.mark.xdist_group("render")
def test_shared_vram_place_pool_daemon_rgb_and_depth(tmp_path: Path, monkeypatch):
    if not filament.is_available():
        pytest.skip("mujoco.mjrf Filament bindings unavailable on this host")

    import subprocess
    import sys
    import time

    from rtb.render.wire import SOCKET

    sock = tmp_path / "rtb_place_render.sock"
    srv_code = (
        "import signal, time; from pathlib import Path; from rtb.render.serve import Door\n"
        "class _R:\n"
        "  def report(self): return {'ok': True}\n"
        f"d = Door(_R(), Path({str(sock)!r}), say=lambda _m: None)\n"
        "stop = False\n"
        "def _h(*_): global stop; stop = True\n"
        "signal.signal(signal.SIGTERM, _h)\n"
        "while not stop: time.sleep(0.05)\n"
        "d.close()\n"
    )
    proc = subprocess.Popen([sys.executable, "-c", srv_code], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    for _ in range(80):
        if sock.exists():
            break
        time.sleep(0.05)
    assert sock.exists(), f"render daemon failed to bind {sock}: {proc.stderr.read().decode(errors='ignore')}"
    monkeypatch.setenv(SOCKET, str(sock))
    monkeypatch.setenv("RTB_PLACE_SHARED_RENDER", "1")

    case = load_case("suites/standard/cases/task-14-lot-ackermann-parking.yaml").model_copy(update={"limit_s": 2.0})
    p1 = MujocoPlant(render=False, direct_dev=True)
    p2 = MujocoPlant(render=False, direct_dev=True)
    ep1 = Episode(p1, case, seed=0, clock="fast", control_dt=0.1, label="sh1")
    # A different seed randomizes the actual scene lights.
    ep2 = Episode(p2, case, seed=0, clock="fast", control_dt=0.1, label="sh2")
    cam1 = cam2 = None
    try:
        # Join at boot as in the plant. Stepping first changes the compiled model itself
        # (battery sag scales actuator_forcerange), so unequal MJB keys would be correct.
        cfg = {"width": 160, "height": 120, "fovy": 70.0, "depth": True}
        cam1 = MujocoPlaceCamera(p1, cfg, views=[{"name": "wrist"}])
        cam2 = MujocoPlaceCamera(p2, cfg)
        assert cam1._remote_pipe is not None and cam2._remote_pipe is not None
        assert cam1._remote_key == cam2._remote_key
        assert cam1._filament_sess is None and cam2._filament_sess is None  # zero duplicate local GPU contexts!

        p1.step(0.05)
        p2.step(0.10)
        assert not np.array_equal(p1.data.qpos, p2.data.qpos)
        pose = [3.8, 12.0, 0.45, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        rgb1 = cam1._render_pose({}, p1.data, pose, 160, 120, 70.0)
        rgb2 = cam2._render_pose({}, p2.data, pose, 160, 120, 70.0)
        d1 = cam1._render_depth_pose({}, p1.data, pose, 160, 120, 70.0)
        assert rgb1.shape == (120, 160, 3) and float(rgb1.std()) > 12.0
        assert rgb2.shape == (120, 160, 3) and float(rgb2.std()) > 12.0
        assert d1.shape == (120, 160) and np.all(np.isfinite(d1)) and float(d1.max()) > 0.5
        assert "shared" in cam1.ready_info.get("gl", "").lower()
        # The real trial asks for all views together. Check each tile against an independent draw.
        wrist = [pose[0], pose[1], 1.8, *pose[3:]]
        expected = cam1._render_pose({}, p1.data, wrist, 160, 120, 70.0)
        frame = cam1.draw(10, p1.data.time, pose, views=[wrist])
        second = cam2.draw(10, p2.data.time, pose)
        assert _decode_cam_rgb(second).shape == rgb2.shape
        for image in (frame, second):
            depth = decode_depth_png16(base64.b64decode(image["depth"]["data"]))
            assert depth.shape == d1.shape and np.isfinite(depth).all() and depth.max() > .5
        front, aux = _decode_cam_rgb(frame), _decode_cam_rgb(frame["views"]["wrist"])
        assert front.shape == aux.shape == (120, 160, 3)
        assert np.mean(np.abs(front.astype(float) - rgb1)) < np.mean(np.abs(front.astype(float) - expected))
        assert np.mean(np.abs(aux.astype(float) - expected)) < np.mean(np.abs(aux.astype(float) - rgb1))
    finally:
        if cam1 is not None:
            cam1.close()
        if cam2 is not None:
            cam2.close()
        ep1.close()
        ep2.close()
        p1.close()
        p2.close()
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()


# ------------------------------------------------------------------
# 3. Canonical RTB Balance, Randomization & Microduck Stability
# ------------------------------------------------------------------
@pytest.mark.xdist_group("render")
def test_standard_balance_invariants_and_seed_randomization():
    info = suite_info("standard")
    import hashlib

    assert "version" not in info and info["name"] == "standard"
    assert [task["id"].split("-")[:2] for task in info["tasks"]] == [
        ["task", f"{i:02d}"] for i in range(1, 41)
    ]
    suite = Path("suites/standard")
    digest = hashlib.sha256()
    for f in sorted(p for p in suite.rglob("*") if p.suffix in {".yaml", ".xml"}):
        digest.update(f.relative_to(suite).as_posix().encode() + b"\0" + hashlib.sha256(f.read_bytes()).digest())
    assert info["suite_sha256"] == digest.hexdigest()
    assert info["total_tasks"] == 40
    assert len(info["robots"]) == 13
    assert "dexi3" in info["robots"] and "crazyflie" not in info["robots"]
    assert "pupper" not in info["robots"], "Heavy Pupper kit should not be in canonical lean RTB"
    assert len(info["worlds"]) == 16
    assert {"outdoor_trail", "parking_lot", "dining_desk", "turntable_studio", "overhead_monorail", "maritime_deck"}.issubset(set(info["worlds"]))
    assert info["domains"] == {
        "aerial": 6,
        "dexterity": 6,
        "dynamic_manipulation": 4,
        "legged": 6,
        "mobile_manip": 6,
        "perception_and_teams": 6,
        "vehicles": 6,
    }
    assert info["tiers"] == {"1": 6, "2": 9, "3": 9, "4": 9, "5": 7}
    assert set(info["sensor_tiers"].keys()) == {"S0", "S1", "S2", "S3", "S4", "S5", "S6"}
    assert info["chain_lengths"] == {"1": 23, "2": 7, "3": 4, "4": 6}
    chains_info = suite_info("standard-chains")
    assert chains_info["total_tasks"] == 12
    assert chains_info["chain_lengths"] == {"1": 3, "2": 3, "3": 3, "4": 3}

    # Zero N/A across all 80 canonical trials (40 tasks x 2 seeds)
    chk = check_bench(resolve_suite_bench("standard"))
    assert len(chk.trials) == 80
    assert all(not t.na for t in chk.trials)

    # Every single canonical task uses physics: calibrated, >=4 milestones, and legged tasks enforce falls_fail
    suite_root = Path(info["bench_file"]).parent
    for tm in info["tasks"]:
        c = load_case(suite_root / tm["file"])
        assert c.physics == "calibrated", f"{tm['id']} must use physics: calibrated"
        total_ms = len(c.milestones) + sum(len(t.milestones) for t in (c.tasks or []))
        assert total_ms >= 4, f"{tm['id']} must define >= 4 milestones"
        if tm["domain"] == "legged":
            assert c.realism.falls_fail is True, f"Legged task {tm['id']} must enforce falls_fail: true"
        # Every movable object must carry per-seed randomization (multi-spot `at` or `jitter`)
        for obj in c.objects:
            has_rand = isinstance(obj.at, list) or (obj.jitter is not None and any(abs(v) > 0 for v in obj.jitter))
            assert has_rand, f"{tm['id']}: object {obj.name!r} is completely static across seeds!"

    # Fast smoke & sensor-ladder live dual-camera audits must pass 100%
    for sub in ("standard-smoke", "standard-sensors"):
        aud = audit_suite(sub, check_cameras=True)
        assert aud["all_passed"] is True, f"{sub} audit failed: {[r for r in aud['results'] if not r['ok']]}"


# ------------------------------------------------------------------
# 4. Live Physical Solvability: Ackermann Parking & Active Inspect QA
# ------------------------------------------------------------------
def test_live_solvability_ackermann_parking_and_inspect_qa():
    # A. Active Perception Inspect QA (task-31):
    #    1) Blind guessing from the hall without ever viewing the dog must FAIL (anti-cheat gate).
    #    2) Visually sighting the dog (`in_view(pup)`) and THEN reporting the true room succeeds (1.0).
    c_qa = load_case("suites/standard/cases/task-31-house-inspect-qa.yaml")
    from rtb.core.world import WorldMap
    w = WorldMap.load("house")
    room_map = {"bedroom": "bedroom", "study": "study", "dining": "dining room", "kitchen": "kitchen"}

    p_blind = MujocoPlant(render=False, direct_dev=True)
    ep_blind = Episode(p_blind, c_qa, seed=0, clock="fast", control_dt=0.1, label="qa-blind")
    try:
        ep_blind.tick()
        pup_pos = p_blind.truth().pos["pup"]
        true_ans = next(ans for reg, ans in room_map.items() if w.regions[reg].contains(pup_pos))
        ep_blind.solver.report(true_ans)
        ep_blind.tick()
        ep_blind.solver.close()
        for _ in range(20):
            if not ep_blind.running:
                break
            ep_blind.tick()
        res_blind = ep_blind.result("qa-blind")
        assert res_blind["success"] is False, f"Blind guess from hall must fail, got {res_blind}"
    finally:
        ep_blind.close()
        p_blind.close()

    p_qa = MujocoPlant(render=False, direct_dev=True)
    ep_qa = Episode(p_qa, c_qa, seed=0, clock="fast", control_dt=0.1, label="qa")
    try:
        ep_qa.tick()
        pup_pos = p_qa.truth().pos["pup"]
        true_ans = next(ans for reg, ans in room_map.items() if w.regions[reg].contains(pup_pos))
        # Position LeKiwi 1.2 m in front of the dog facing it so `in_view(pup)` holds legitimately
        ad = p_qa.adapters["robot"]
        qadr = int(p_qa.model.jnt_qposadr[int(p_qa.model.body_jntadr[ad.view.root])])
        dx, dy = -1.1, 0.0
        yaw = math.atan2(-dy, -dx)
        p_qa.data.qpos[qadr : qadr + 3] = [float(pup_pos[0] + dx), float(pup_pos[1] + dy), float(p_qa.data.qpos[qadr + 2])]
        p_qa.data.qpos[qadr + 3 : qadr + 7] = [math.cos(yaw * 0.5), 0.0, 0.0, math.sin(yaw * 0.5)]
        p_qa.data.qvel[:] = 0.0
        import mujoco

        mujoco.mj_forward(p_qa.model, p_qa.data)
        ep_qa.tick()
        ep_qa.solver.report(true_ans)
        ep_qa.tick()
        ep_qa.solver.close()
        for _ in range(20):
            if not ep_qa.running:
                break
            ep_qa.tick()
        res = ep_qa.result("qa")
        check_pass_score(res)
    finally:
        ep_qa.close()
        p_qa.close()

    # B. Ackermann Parking (task-14): driving through slalom_aisle and parking aligned in stall_a succeeds (1.0)
    c_lot = load_case("suites/standard/cases/task-14-lot-ackermann-parking.yaml")
    p_lot = MujocoPlant(render=False, direct_dev=True)
    ep_lot = Episode(p_lot, c_lot, seed=0, clock="fast", control_dt=0.1, label="lot")
    try:
        waypoints = [(8.5, 14.8), (12.2, 14.8), (13.1, 16.5), (13.1, 18.6), (13.1, 20.0)]
        wp_idx = 0
        for _ in range(450):
            if not ep_lot.running:
                break
            obs = p_lot.observe("robot")
            x, y, _, yaw = obs["pose"]
            gx, gy = waypoints[wp_idx]
            dist = math.hypot(gx - x, gy - y)
            if dist < 0.65 and wp_idx < len(waypoints) - 1:
                wp_idx += 1
                gx, gy = waypoints[wp_idx]
            yaw_err = abs(math.remainder(yaw - math.pi / 2.0, math.tau))
            if wp_idx == len(waypoints) - 1 and dist < 0.42 and yaw_err < 0.30:
                p_lot.command({"verb": "stop"}, robot="robot")
                for _ in range(10):
                    ep_lot.tick()
                ep_lot.solver.close()
                for _ in range(30):
                    if not ep_lot.running:
                        break
                    ep_lot.tick()
                break
            p_lot.command({"verb": "move_to_point", "x": gx, "y": gy, "yaw": math.pi / 2.0 if wp_idx == len(waypoints) - 1 else None}, robot="robot")
            ep_lot.run_scripted()
            ep_lot.tick()
        res_lot = ep_lot.result("lot")
        assert res_lot["success"] is True, f"task-14 Ackermann parking should be solvable; got {res_lot['score']} / {res_lot.get('partial')}"
        check_pass_score(res_lot)
    finally:
        ep_lot.close()
        p_lot.close()


# ------------------------------------------------------------------
# 5. Sim-to-Real Grip Strength, Cutlery Tribology, Solver & Flight Physics
# ------------------------------------------------------------------
def test_sim2real_grip_tribology_solver_and_vehicle_flight_physics():
    import mujoco

    # A. SO-101 fast/dev relay enforces LeRobot's real hardware registers (P=16, 50% grip torque, 1.625A, 25% overload)
    #    AND dinner_knife blade pairs as steel_smooth (mu=0.17 vs PLA jaws, lower than handle!)
    c_knife = load_case("suites/standard/cases/task-01-desk-thin-knife-align.yaml")
    p = MujocoPlant(render=False, direct_dev=True)
    ep = Episode(p, c_knife, seed=0, clock="fast", control_dt=0.05, label="s2r_so101")
    try:
        ep.tick()
        ad = p.adapters["robot"]
        assert ad.servos[1].p_gain == 16
        assert ad.servos[6].p_gain == 16
        assert abs(ad.servos[6].max_torque_ratio - 0.50) < 1e-3
        assert abs(ad.servos[6].protection_current_a - 1.625) < 0.02
        assert abs(ad.servos[6].overload_threshold - 0.25) < 1e-3
        assert int(p.model.opt.cone) == int(mujoco.mjtCone.mjCONE_ELLIPTIC)
        assert float(p.model.opt.impratio) >= 10.0
        assert int(p.model.opt.noslip_iterations) >= 3
        assert int(p.model.opt.iterations) >= 35
        blade_mus = []
        handle_mus = []
        for pid in range(p.model.npair):
            g1 = mujoco.mj_id2name(p.model, mujoco.mjtObj.mjOBJ_GEOM, int(p.model.pair_geom1[pid])) or ""
            g2 = mujoco.mj_id2name(p.model, mujoco.mjtObj.mjOBJ_GEOM, int(p.model.pair_geom2[pid])) or ""
            s = g1 + " " + g2
            if "fixed_jaw" in s or "moving_jaw" in s:
                if "col_blade" in s:
                    blade_mus.append(float(p.model.pair_friction[pid, 0]))
                elif "col_handle" in s:
                    handle_mus.append(float(p.model.pair_friction[pid, 0]))
        assert blade_mus and max(blade_mus) <= 0.18, f"Expected steel_smooth blade mu~0.17 vs PLA, got {blade_mus}"
        assert handle_mus and min(handle_mus) > max(blade_mus), f"Expected handle mu > steel blade mu: {handle_mus} vs {blade_mus}"
    finally:
        ep.close()
        p.close()

    # B. Imported arms under physics calibrated enforce realistic pinch ceilings, compliant gains & EE pinch site
    p_fp = MujocoPlant(render=False, direct_dev=True)
    try:
        p_fp.reset(load_case("suites/standard/cases/task-05-workshop-ft-kitting.yaml"), seed=0)
        aid8 = mujoco.mj_name2id(p_fp.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "robot/actuator8")
        assert aid8 >= 0 and bool(p_fp.model.actuator_forcelimited[aid8])
        assert float(p_fp.model.actuator_forcerange[aid8, 1]) <= 46.0
        assert "arm" in p_fp.adapters["robot"]._ee_site_ids
        assert float(p_fp.model.opt.impratio) >= 10.0
    finally:
        p_fp.close()

    p_g1 = MujocoPlant(render=False, direct_dev=True)
    try:
        p_g1.reset(load_case("suites/standard/cases/task-11-office-adaptive-mission.yaml"), seed=0)
        aid_f = mujoco.mj_name2id(p_g1.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "robot/left_hand_thumb_0_joint")
        assert aid_f >= 0 and float(p_g1.model.actuator_gainprm[aid_f, 0]) <= 25.0
    finally:
        p_g1.close()

    # C. Delivery rover has all 4 rolling rubber tires paired with real tribology (no μ=0.05 front skids!)
    p_car = MujocoPlant(render=False, direct_dev=True)
    try:
        p_car.reset(load_case("suites/standard/cases/task-14-lot-ackermann-parking.yaml"), seed=0)
        tire_pairs = 0
        for pid in range(p_car.model.npair):
            g1 = mujoco.mj_id2name(p_car.model, mujoco.mjtObj.mjOBJ_GEOM, int(p_car.model.pair_geom1[pid])) or ""
            g2 = mujoco.mj_id2name(p_car.model, mujoco.mjtObj.mjOBJ_GEOM, int(p_car.model.pair_geom2[pid])) or ""
            if "tire_" in g1 or "tire_" in g2:
                tire_pairs += 1
                assert float(p_car.model.pair_friction[pid, 0]) >= 0.70
        assert tire_pairs == 4, f"Expected all 4 rolling tires paired with asphalt, got {tire_pairs}"
    finally:
        p_car.close()

    # D. Microduck DirectDevKit uses real `head_camera` site & Skydio X2 tilts smoothly into forward flight
    p_duck = MujocoPlant(render=False, direct_dev=True)
    try:
        p_duck.reset(load_case("suites/standard/cases/task-22-hospital-ward-companion.yaml"), seed=0)
        assert getattr(p_duck.adapters["robot"], "_cam_site", None) is not None
    finally:
        p_duck.close()

    p_sar = MujocoPlant(render=False, direct_dev=True)
    ep_sar = Episode(p_sar, load_case("suites/standard/cases/task-36-team-trail-rescue.yaml"), seed=0, clock="fast", control_dt=0.1, label="tilt")
    try:
        max_tilt = 0.0
        for _ in range(35):
            p_sar.command({"verb": "move_to_point", "x": 16.0, "y": 14.0, "z": 4.5}, robot="hawk")
            ep_sar.tick()
            rmat = p_sar.data.xmat[p_sar.adapters["hawk"].view.root].reshape(3, 3)
            max_tilt = max(max_tilt, math.degrees(math.acos(max(-1.0, min(1.0, float(rmat[2, 2]))))))
        assert 5.0 <= max_tilt <= 28.0, f"Expected smooth quadrotor pitch tilt in [5, 28] deg, got {max_tilt:.2f}"
    finally:
        ep_sar.close()
        p_sar.close()



@pytest.mark.xdist_group("render")
def test_shared_place_scene_identity_and_concurrent_pose_isolation(tmp_path, monkeypatch):
    """A second client's static rotation and each client's moving marker must survive a warm join."""
    from contextlib import ExitStack
    from types import SimpleNamespace

    import mujoco

    from rtb.render.wire import SOCKET

    def scene(angle, x):
        model = mujoco.MjModel.from_xml_string(f"""
        <mujoco><visual><global offwidth="96" offheight="96"/></visual><worldbody>
          <camera name="rtb_eye"/>
          <geom type="box" size=".4 .04 .05" euler="0 0 {angle}" rgba="1 0 0 1"/>
          <body mocap="true"><geom type="sphere" size=".06" rgba="0 1 0 1"/></body>
        </worldbody></mujoco>""")
        data = mujoco.MjData(model)
        data.mocap_pos[0] = [x, .26, .1]
        return SimpleNamespace(model=model, data=data)

    def check(frame, angle, x):
        rgb = _decode_cam_rgb(frame).astype(float)
        red = rgb[:, :, 0] - rgb[:, :, 1] > 60
        green = rgb[:, :, 1] - rgb[:, :, 0] > 60
        yred, xred = np.nonzero(red)
        assert xred.size > 200 and green.sum() > 30
        assert np.ptp(xred if angle == 0 else yred) > 5 * np.ptp(yred if angle == 0 else xred)
        assert np.sign(np.nonzero(green)[1].mean() - 47.5) == np.sign(x)
        depth = decode_depth_png16(base64.b64decode(frame["depth"]["data"]))
        assert np.median(depth[red]) == pytest.approx(.95, abs=.01)

    with ExitStack() as stack:
        sock = tmp_path / "scene.sock"
        door = Door(SimpleNamespace(device="cpu"), sock, say=lambda _: None)
        stack.callback(door.close)
        monkeypatch.setenv(SOCKET, str(sock))
        cfg = {"width": 96, "height": 96, "fovy": 60, "depth": True}
        pose = [0, 0, 1, *np.eye(3).ravel()]
        cameras = []
        for angle, x in ((0, -.28), (90, .28), (0, .28)):
            cam = MujocoPlaceCamera(scene(angle, x), cfg)
            stack.callback(cam.close)
            check(cam.draw(5, 0, pose), angle, x)
            cameras.append(cam)
        a, b, again = cameras
        assert a._remote_key != b._remote_key and a._remote_key == again._remote_key
        assert len(door.place_pool.status()) == 2
        for i in range(1, 4):
            left = a.request(i, pose)
            right = again.request(i, pose)
            check(right.picture(5), 0, .28)
            check(left.picture(5), 0, -.28)


def test_place_pool_checks_texture_visibility_and_whole_pose():
    import mujoco
    from rtb.render.place_service import PlacePool, model_bytes, scene_key

    model = mujoco.MjModel.from_xml_string("""
    <mujoco><asset>
      <texture name="pattern" type="2d" builtin="checker" width="4" height="4"/>
      <material name="paint" texture="pattern"/>
    </asset><worldbody>
      <light/>
      <body mocap="true"><geom size=".2" material="paint"/></body>
    </worldbody></mujoco>""")
    payload = model_bytes(model).tobytes()
    key = scene_key(payload, [])
    model.tex_data[0] ^= 1
    changed = model_bytes(model).tobytes()
    assert key != scene_key(changed, []) and key != scene_key(payload, [0])
    model.light_intensity[0] += 1
    assert scene_key(changed, []) != scene_key(model_bytes(model), [])
    pool = PlacePool(device="cpu")
    try:
        with pytest.raises(ValueError, match="key"):
            pool.acquire(key, changed, [])
        assert pool.acquire(key, payload, [])["cached"] is False
        with pytest.raises(ValueError, match="visibility"):
            pool.acquire(key, None, [0])
        with pytest.raises(ValueError, match="mocap_pos"):
            pool.draw(key, qpos=[], mocap_pos=None, mocap_quat=None, views=[], t=.5)
    finally:
        pool.close()


@pytest.mark.xdist_group("render")
@pytest.mark.skipif(not hasattr(os, "posix_fallocate"), reason="the native picture ring needs Linux")
@pytest.mark.parametrize("record", [False, True])
def test_delayed_eye_and_native_ring_see_the_same_moving_scene(tmp_path, monkeypatch, record):
    """A camera gliding at 1.5 m/s past a stationary target. Stop polling through two exposures."""
    from types import SimpleNamespace

    import mujoco

    from rtb.kits import picture_ring as ring, ros_camera_feed as ros
    from rtb.mujoco.eye import Eye
    from rtb.render.wire import SOCKET

    monkeypatch.delenv(SOCKET, raising=False)
    monkeypatch.setattr(filament, "is_available", lambda: False)
    model = mujoco.MjModel.from_xml_string("""
    <mujoco><option timestep=".020" gravity="0 0 0"/><worldbody>
      <camera name="rtb_eye"/>
      <geom type="box" pos="1 0 0" size=".05 .06 .08" rgba="1 0 0 1"/>
      <body pos="0 -.15 0"><freejoint/><inertial pos="0 0 0" mass="1" diaginertia=".1 .1 .1"/></body>
    </worldbody></mujoco>""")
    data = mujoco.MjData(model)
    data.qvel[1] = 1.5
    mujoco.mj_forward(model, data)

    class Mount:
        camera_name, camera_latency_s = "camera", .070
        camera_sees_self, camera_housing = False, ()
        view = SimpleNamespace(bodies=[1])
        camera_views = list
        observe = dict

        def view_poses(self, *, data=None):
            return []

        def camera_frame(self, *, data=None):
            d = self.data if data is None else data
            return d.xpos[1], d.xmat[1].reshape(3, 3)

    from rtb.mujoco.body import SensorGeometry

    mount = Mount()
    mount.sensor_geometry = SensorGeometry()
    mount.data = data
    plant = SimpleNamespace(model=model, data=data, adapters={"robot": mount}, body=lambda _: mount,
                            movers=[], object_bodies={}, station_bodies=[], pellets=None, _realism=None)
    path = str(tmp_path / "cam" / "ring")
    crossing = ring.Crossing(path, lambda t: round(t * 1e9), .070, 10)
    pictures = ring.Pictures(crossing, ring.raw_parts("camera", 96, 96), ring.bgr8(96, 96))
    native = ros.Frames(path, 96, 96)
    cfg = dict(hz=10, width=96, height=96, fovy=60, pos=[0, 0, 0], pitch_deg=0, depth=True, tap=pictures)
    eye = Eye(plant, "robot", cfg)
    plant.eyes = {"robot": eye}
    try:
        eye.start(SimpleNamespace(extra={"place": {}}), 0, tmp_path / "log" if record else None)
        assert eye.ready(.06999) is None and native.next(69_990_000) is None
        assert eye.ready(.07)["t"] == native.next(70_000_000).t == 0
        for k in range(1, 4):
            mujoco.mj_step(model, data, nstep=5)
            before = data.xpos.copy()
            eye.tick()
            np.testing.assert_array_equal(data.xpos, before)
            assert eye.camera.asked.picture(5)["t"] == k / 10
        mujoco.mj_step(model, data)
        frame = MujocoPlant.observe(plant)["camera"]
        read = native.next(320_000_000)
        assert frame["t"] == read.t == .2 and read.shown == 200_000_000
        assert native.next(320_000_000) is None
        # From pinhole geometry at the *exposure*, not the read or the last forward dynamics evaluation.
        focal = 48 / math.tan(math.pi / 6)
        u = 47.5 + focal * (-.15 + 1.5 * frame["t"]) / .95
        for rgb in (_decode_cam_rgb(frame), np.frombuffer(native.picture, np.uint8).reshape(96, 96, 3)[:, :, ::-1]):
            red = rgb[:, :, 0].astype(int) - rgb[:, :, 1] > 60
            assert np.nonzero(red)[1].mean() == pytest.approx(u, abs=1.)
            z = decode_depth_png16(base64.b64decode(frame["depth"]["data"]))
            assert np.median(z[red]) == pytest.approx(.95, abs=.01)
        # Native ROS packets (in-process publisher spies) retain the delayed stamp and 16-bit depth samples.
        from unittest.mock import Mock
        from rtb.bridges.imported_ros2_wire import ImportedRos2Wire

        wire = ImportedRos2Wire("localhost")
        wire._cam_enabled = wire._has_depth = True
        wire._node = Mock()
        wire._msgs = {kind: Mock for kind in ("Image", "CameraInfo", "CompressedImage")}
        topics = ("cam_comp", "cam_raw", "cam_info", "depth_info", "depth_raw", "depth_comp")
        wire._pubs = {name: Mock() for name in topics}
        wire._pubs["cam_raw"].get_subscription_count.return_value = 1
        ep = SimpleNamespace(sides={"robot": SimpleNamespace(obs={"t": .32, "camera": frame})}, t=.32)
        wire.send(ep, plant)
        wire.send(ep, plant)
        for pub in wire._pubs.values():
            pub.publish.assert_called_once()
            stamp = pub.publish.call_args.args[0].header.stamp
            assert (stamp.sec, stamp.nanosec) == (0, read.shown)
        raw = wire._pubs["cam_raw"].publish.call_args.args[0]
        depth = wire._pubs["depth_raw"].publish.call_args.args[0]
        assert raw.data == _decode_cam_rgb(frame)[:, :, ::-1].tobytes()
        assert depth.encoding == "16UC1" and depth.data == np.rint(1000 * z).astype(np.uint16).tobytes()
        assert wire._pubs["cam_info"].publish.call_args.args[0].k[0] == pytest.approx(focal)
        frame["depth"]["data"] = "corrupted"
        assert mount.camera_feed(.32)["depth"]["data"] != "corrupted"
        assert mount.camera_feed(.37)["t"] == .3
    finally:
        eye.close()
        pictures.close()
        if isinstance(native.ring.phase, ring.Found):
            os.close(native.ring.phase.fd)


def test_two_rovers_keep_their_samples_across_polling_order_and_reset():
    """Replay the same steps. An observer reads one robot repeatedly while the other misses polls."""
    from contextlib import closing

    roster = [
        dict(id=name, robot="delivery_rover", team="blue", spawn=start,
             success={"inside": {"entity": name, "region": "kitchen"}})
        for name, start in (("west", "living"), ("east", "study"))
    ]

    def trace(plant, robots, *, poll, split=False):
        case = Case.model_validate(dict(
            id="rover-sensing", engine="mujoco", world="house", say="Drive to the kitchen.", category=["go"],
            seeds={"dev": [0]}, limit_s=5, topology="per_team", roster=robots,
            realism={"profile": "field", "obs_dropout_prob": .4},
        ))
        plant.reset(case, 3)
        out = []
        for i in range(16):
            if split:
                plant.step(.02)
                plant.step(.03)
            else:
                plant.step(.05)
            if poll:
                for _ in range(3):
                    noisy = plant.observe("west")
                    noisy["pose"][0] = 1000
                    noisy["imu"]["angular_velocity"][0] = 1000
                plant.observe("east")
            if i % 3:
                continue
            row = []
            for robot in ("west", "east"):
                obs = plant.observe(robot)
                assert obs["pose"][0] < 100 and obs["imu"]["angular_velocity"][0] < 100
                row.append((obs["t"], obs.get("obs_dropped"), obs["pose"].tolist(), obs["imu"], obs["gps"]))
            out.append(row)
        return out, plant.report("west")["realism_engine"]["obs_dropouts"]

    with closing(MujocoPlant(render=False, headless_physics=True)) as plant:
        expected, lost = trace(plant, roster, poll=False)
        assert lost and any(obs[1] for row in expected for obs in row)
        assert trace(plant, roster, poll=True) == (expected, lost)
        assert trace(plant, roster[::-1], poll=True) == (expected, lost)
        assert trace(plant, roster, poll=True, split=True) == (expected, lost)


def test_sensor_traits_set_sampling_rates_without_polling():
    from contextlib import closing

    case = load_case("suites/standard/cases/task-14-lot-ackermann-parking.yaml")
    case.robot.options["sensors"].update(gps=True, lidar=True)
    with closing(MujocoPlant(render=False, headless_physics=True)) as plant:
        plant.reset(case, 4)
        ad = plant.body("robot")
        initial = ad.observe()
        scan = ad.scan_lidar(num_rays=360)
        assert initial["scan"]["mm"] == [round(x * 1000) if np.isfinite(x) else 0 for x in scan[0]]
        assert initial["scan"]["first_deg"] == 0 and not initial["scan"]["clockwise"]
        assert initial["imu"] == ad.sense_imu()
        plant.step(.008)
        assert ad.observe()["imu"] == initial["imu"]  # 100 Hz
        plant.step(.002)
        assert ad.observe()["imu"] != initial["imu"]
        assert ad.scan_lidar(num_rays=360) == scan  # 10 Hz
        plant.step(.1)
        assert ad.scan_lidar(num_rays=360) != scan
        assert ad.observe()["scan"]["t"] > initial["scan"]["t"]
        assert ad.observe()["gps"] == initial["gps"]  # 5 Hz
        plant.step(.09)
        assert ad.observe()["gps"] != initial["gps"]


def test_turning_imu_tracks_the_integrated_pose_at_acquisition():
    """A static IMU cannot reveal a one-step delay. Spin clear of the floor and keep normal sensor noise."""
    from contextlib import closing

    case = load_case("suites/standard/cases/task-14-lot-ackermann-parking.yaml")
    with closing(MujocoPlant(render=False, headless_physics=True)) as plant:
        plant.reset(case, 4)
        robot = plant.body("robot")
        data, view = plant.data, robot.view
        data.qpos[view.qadr + 2] += 2
        data.qvel[view.dadr + 5] = 5
        errors = []
        for _ in range(40):
            plant.step(.01)
            x, y, z, w = robot.sense_imu()["orientation_xyzw"]
            yaw = np.arctan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
            errors.append(view.yaw() - yaw)
        assert view.yaw() > 1.9
        assert abs(np.mean(errors)) < .002  # 2 ms at 5 rad/s would displace the mean by .010 rad


def test_at_rest_the_specific_force_points_up_in_the_reported_attitude_then_vanishes_in_free_fall():
    """Rover inertia axes differ from its sensor axes. Level ground and flight give independent references."""
    from contextlib import closing

    case = load_case("suites/standard/cases/task-14-lot-ackermann-parking.yaml")
    with closing(MujocoPlant(render=False, headless_physics=True)) as plant:
        plant.reset(case, 4)
        ad = plant.body("robot")
        plant.step(.4)
        for _ in range(10):
            plant.step(.01)
            imu = ad.sense_imu()
            x, y, z, w = imu["orientation_xyzw"]
            up = np.array([2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (x*x + y*y)])
            np.testing.assert_allclose(imu["linear_acceleration"], 9.81 * up, atol=.25)
        # Release the unloaded suspension from its spring rest lengths to avoid chassis recoil.
        plant.data.qpos[:] = plant.model.qpos_spring
        plant.data.qvel[:] = 0
        plant.data.qpos[ad.view.qadr + 2] += 1.0
        for _ in range(8):
            plant.step(.01)
            np.testing.assert_allclose(ad.sense_imu()["linear_acceleration"], np.zeros(3), atol=.25)


def test_autopilot_transports_preserve_one_body_imu_sample_in_forward_right_down_axes():
    from contextlib import closing
    from rtb.bridges import ArduPilotJsonBridge, Px4LockstepBridge

    case = load_case("suites/standard/cases/task-14-lot-ackermann-parking.yaml")
    with (closing(MujocoPlant(render=False, headless_physics=True)) as plant,
          closing(ArduPilotJsonBridge(plant)) as ap, closing(Px4LockstepBridge(plant)) as px4):
        plant.reset(case, 4)
        plant.step(.4)
        view = plant.body("robot").view
        plant.data.qpos[view.qadr + 2] += 1
        plant.data.qvel[view.dadr + 5] = 3
        for tick in range(1, 7):
            plant.step(.002)
            imu = plant.body("robot").sense_imu()
            ap_frame = ap.build_sensor_frame()
            px_frame = px4.build_hil_state()
            ap_sample = ap_frame["imu"]
            px_sample = px_frame["HIL_SENSOR"]
            assert px_sample["time_usec"] == 400_000 + tick // 5 * 10_000
            assert px_frame["time_usec"] == px_frame["HIL_STATE_QUATERNION"]["time_usec"] == 400_000 + tick * 2000
            assert ap_frame["timestamp"] == pytest.approx(.4 + tick * .002)
            state = px_frame["HIL_STATE_QUATERNION"]
            np.testing.assert_allclose(state["attitude_quaternion"], plant.data.qpos[view.qadr + 3:view.qadr + 7],
                                       atol=1e-6)
            assert ap_frame["attitude"][2] == pytest.approx(-view.yaw(), abs=1e-6)
            assert state["vz"] == pytest.approx(plant.data.qvel[view.dadr + 2], abs=1e-5)
            for channel, ap_name, px_name in (("linear_acceleration", "accel_body", "acc"),
                                               ("angular_velocity", "gyro", "gyro")):
                expected = np.array(imu[channel]) * [1, -1, -1]
                np.testing.assert_array_equal(ap_sample[ap_name], expected)
                np.testing.assert_array_equal([px_sample[axis + px_name] for axis in "xyz"], expected)


def test_scan_geometry_at_the_native_timestamp():
    """Compare a moving rover's first scan to a separate raycast from the integrated pose."""
    from contextlib import closing
    import mujoco as mj
    from rtb.mujoco.plant import MujocoPlant
    from rtb.core.case import load_case
    import numpy as np

    case = load_case("suites/standard/cases/task-14-lot-ackermann-parking.yaml")
    case.robot.options["sensors"]["lidar"] = {"hz": 10, "num_rays": 64, "noise_std": 0.}
    with closing(MujocoPlant(render=False, headless_physics=True)) as plant:
        plant.reset(case, 4)
        rover, model = plant.body(), plant.model
        plant.data.qvel[:2] = (1.2, .3)
        plant.step(.1)
        ranges, low, high = rover.scan_lidar()
        d = mj.MjData(model)
        d.qpos[:] = plant.data.qpos
        d.mocap_pos[:] = plant.data.mocap_pos
        d.mocap_quat[:] = plant.data.mocap_quat
        mj.mj_forward(model, d)
        bid = rover._lidar_bid
        rot = d.xmat[bid].reshape(3, 3)
        origin = d.xpos[bid] + rot @ rover._lidar_pos
        group = np.array([1, 1, 1, 1, 0, 0], dtype=np.uint8)
        geom = np.zeros(1, dtype=np.int32)
        hits = 0
        for i, measured in enumerate(ranges):
            theta = i * 2 * np.pi / len(ranges)
            ray = rot @ [np.cos(theta), np.sin(theta), 0.]
            expected = mj.mj_ray(model, d, origin, ray, group, 1, bid, geom)
            if low < expected < high and not rover._is_ray_transparent(geom[0]):
                hits += 1
                assert abs(measured - expected) < 1e-6, (plant.data.time, i, measured, expected)
        assert hits > 5
