"""Physical landmarks through the actual GPU, camera link and ROS message builders."""

import io
from contextlib import closing, contextmanager
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import mujoco
import numpy as np
import pytest
from PIL import Image

from rtb.bridges.imported_ros2_wire import ImportedRos2Wire
from rtb.core.agents import DoNothing
from rtb.core.case import load_case
from rtb.core.runner import run_episode
from rtb.core.voids import voids_of
from rtb.mujoco.place_camera import MujocoPlaceCamera
from rtb.mujoco.plant import MujocoPlant


def _case(number):
    return load_case(next(Path("suites/standard/cases").glob(f"task-{number:02}-*.yaml")))


@pytest.mark.xdist_group("render")
@pytest.mark.parametrize("number,landmark,views", [(5, "red_part", 2), (6, "scrap_block", 3)])
def test_rgb_depth_and_tf_locate_the_same_off_axis_part(number, landmark, views):
    with closing(MujocoPlant(render=True, direct_dev=True)) as plant, closing(ImportedRos2Wire("localhost")) as wire:
        plant.build(_case(number), 0)
        frame = plant.eyes["robot"].ready(float("inf"))
        # Replace transport only. Project using exactly what the ROS client receives.
        wire._node = Mock()
        wire._cam_enabled = wire._has_depth = True
        wire._msgs = {kind: Mock for kind in ("CameraInfo", "CompressedImage", "Image", "TransformStamped")}
        wire._msgs["TFMessage"] = lambda: SimpleNamespace(transforms=[])
        topics = ("cam_raw", "cam_info", "cam_comp", "depth_raw", "depth_comp", "depth_info", "tf")
        wire._pubs = {name: Mock() for name in topics}
        wire._pubs["cam_raw"].get_subscription_count.return_value = 1
        obs = {"t": 0.1, "camera": frame, "obs_dropped": True}
        wire.send(SimpleNamespace(sides={"robot": SimpleNamespace(obs=obs)}, t=0.1), plant)

        def received(name):
            return wire._pubs[name].publish.call_args.args[0]

        color, depth, info = map(received, ("cam_raw", "depth_raw", "cam_info"))
        mounts = received("tf").transforms
        assert len(mounts) == views
        tf = next(m for m in mounts if m.child_frame_id == info.header.frame_id)
        assert tf.header.frame_id == "base_link"
        assert depth.header.frame_id == color.header.frame_id == info.header.frame_id
        compressed = received("depth_comp")
        assert compressed.header.frame_id == info.header.frame_id
        for m in (tf, depth, compressed, color):
            assert m.header.stamp.sec == info.header.stamp.sec and m.header.stamp.nanosec == info.header.stamp.nanosec
        assert depth.encoding == "16UC1" and color.encoding == "bgr8"
        bgr = np.frombuffer(color.data, np.uint8).reshape(info.height, info.width, 3)
        mm = np.frombuffer(depth.data, "<u2").reshape(info.height, info.width)
        assert compressed.format == "16UC1; compressedDepth png"
        with Image.open(io.BytesIO(compressed.data[12:])) as png:
            np.testing.assert_array_equal(np.asarray(png), mm)
        base = plant.body().view.root
        point = plant.data.xpos[plant.object_bodies[landmark]]
        local = plant.data.xmat[base].reshape(3, 3).T @ (point - plant.data.xpos[base])
        offset, q = tf.transform.translation, tf.transform.rotation
        rot = np.empty(9)
        mujoco.mju_quat2Mat(rot, np.array([q.w, q.x, q.y, q.z]))
        optical = rot.reshape(3, 3).T @ (local - [offset.x, offset.y, offset.z])
        uvz = np.reshape(info.k, (3, 3)) @ optical
        u, v = np.rint(uvz[:2] / uvz[2]).astype(int)
        assert abs(u - info.width / 2) > 30 and uvz[2] > 0
        blue, green, red = np.median(bgr[v-2:v+3, u-2:u+3], axis=(0, 1))
        assert red > 2 * max(blue, green)
        surface = np.median(mm[v-2:v+3, u-2:u+3])
        assert abs(surface - 1000 * uvz[2]) < 35
        assert np.median(mm[v-2:v+3, u-14:u-10]) > surface + 12  # table behind it


@pytest.mark.xdist_group("render")
def test_a_failed_draw_ends_only_its_own_episode(monkeypatch):
    draw = MujocoPlaceCamera._render
    with closing(MujocoPlant(render=True)) as broken, closing(MujocoPlant(render=True)) as sibling:
        sibling.build(_case(5), 0)

        def fail(camera, renderers, data, req):
            if camera.plant is broken and req["t"] > 0:
                raise RuntimeError("lost readback")
            return draw(camera, renderers, data, req)

        monkeypatch.setattr(MujocoPlaceCamera, "_render", fail)
        result = run_episode(broken, _case(5), 0, DoNothing())
        assert [item["failure"] for item in voids_of(result)] == ["camera_failed"]
        report = result["plant"]["camera"]
        assert "lost readback" in report["error"] and report["frames"] == 1
        assert report["error_t"] <= result["sim_time_s"] < 2
        eye = sibling.eyes["robot"]
        shown = eye._shown()
        shown["t"] += 0.2
        assert eye.camera.draw(10, **shown)["t"] == pytest.approx(0.2)
        assert not sibling.failed()


@pytest.mark.xdist_group("render")
def test_wrist_camera_depth_at_the_red_part_and_the_bench_behind_it():
    import base64
    import io
    import math

    from PIL import Image

    with closing(MujocoPlant(render=True, direct_dev=True)) as plant:
        plant.build(_case(4), 0)
        eye = plant.eyes["robot"]
        frame = eye.ready(float("inf"))
        rgb = np.asarray(Image.open(io.BytesIO(base64.b64decode(frame["data"]))))
        mm = np.asarray(Image.open(io.BytesIO(base64.b64decode(frame["depth"]["data"]))))
        pose = eye.pose()
        xyz = plant.data.xpos[plant.object_bodies["red_part"]]
        x, y, z = (xyz - pose[:3]) @ np.reshape(pose[3:], (3, 3))
        f = 240 / math.tan(math.radians(58 / 2))  # D405 at the sheet's 640 x 480
        u, v = round(320 - x * f / z), round(240 + y * f / z)
        red, green, blue = map(int, rgb[v, u])
        assert u < 220 and red > 2 * max(blue, green)
        surface = np.median(mm[v-2:v+3, u-2:u+3])
        assert 70 < surface < -1000 * z
        assert np.median(mm[v-2:v+3, u+65:u+70]) > surface + 15


def _delay_exposures(monkeypatch, delay):
    @contextmanager
    def source(camera):
        def draw(request):
            if request["t"] > 0:
                delay()
            views = camera.render_views
            rgb = [np.zeros((v["height"], v["width"], 3), np.uint8) for v in views]
            depth = [np.ones((v["height"], v["width"]), np.float32) for v in views if v.get("depth")]
            return 0., rgb + depth

        yield draw

    monkeypatch.setattr(MujocoPlaceCamera, "_source", source)


def test_unfinished_exposure_at_the_finish_line_cannot_produce_a_verdict(monkeypatch):
    started, release = Event(), Event()

    def delay():
        started.set()
        assert release.wait(5)

    _delay_exposures(monkeypatch, delay)
    case = _case(5).legs()[0].model_copy(update={"limit_s": .5, "part": None})
    with closing(MujocoPlant(render=True, direct_dev=True)) as plant:
        try:
            result = run_episode(plant, case, 0, DoNothing(), clock="realtime")
        finally:
            release.set()
        assert started.is_set()
        assert [item["failure"] for item in voids_of(result)] == ["camera_failed"]
        report = result["plant"]["camera"]
        assert report["error_t"] == pytest.approx(.1)
        assert report["error_stage"] == "settle"


@pytest.mark.manual
@pytest.mark.xdist_group("render")
def test_active_rgbd_camera_survives_cold_depot_upload(monkeypatch):
    """Exercise both scene types in one render process. Each view has an independent pose oracle."""
    import time
    from concurrent.futures import ThreadPoolExecutor

    from visuals import at, drawn

    from rtb.core.paths import cache_root
    from rtb.hosts import gpus
    from rtb.render.camera import scene_of
    from rtb.render.place_service import PlacePool, model_bytes, scene_key
    from rtb.render.renderer import Renderer

    device = gpus.chosen()
    if device == "cpu":
        pytest.skip("needs a GPU")
    cold = scene_of("depot", samples=4, people=True)
    model = mujoco.MjModel.from_xml_string("""
        <mujoco><worldbody>
          <camera name="rtb_eye" pos="0 0 1.8"/>
          <light pos="0 0 4"/>
          <geom type="box" size=".25 .25 .25" rgba="1 0 0 1"/>
          <geom type="plane" size="2 2 .1" pos="0 0 -.3" rgba=".2 .3 .8 1"/>
        </worldbody></mujoco>""")
    blob = model_bytes(model)
    key = scene_key(blob, [])
    with closing(Renderer(device, cache_root())) as renderer, closing(PlacePool(device)) as pool:
        info = pool.acquire(key, blob.tobytes(), [])
        assert "Filament" in info["gl"]
        view = {"width": 640, "height": 480, "fovy": 60., "depth": True}

        def expose(i):
            x = .35 if i % 2 else -.35
            pose = [x, 0., 1.8, *np.eye(3).ravel()]
            _, (rgb, depth) = pool.draw(key, qpos=[], mocap_pos=None, mocap_quat=None,
                                        views=[dict(view, pose=pose)], t=i / 10)
            hit, miss = (230, 410) if x > 0 else (410, 230)
            assert rgb[240, hit, 0] > rgb[240, hit, 2] and rgb[240, miss, 2] > rgb[240, miss, 0]
            assert depth[240, hit] == pytest.approx(1.55, abs=.01)
            assert depth[240, miss] == pytest.approx(2.1, abs=.01)

        def no_second_renderer(*args, **kwargs):
            pytest.fail("RGB-D must not start a second GL renderer")

        monkeypatch.setattr("rtb.render.place_service.renderer_for", no_second_renderer)
        sky = dict(view, pose=[0., 0., 1.8, *np.diag([1., -1., -1.]).ravel()])
        _, (empty, depth) = pool.draw(key, qpos=[], mocap_pos=None, mocap_quat=None, views=[sky], t=0.)
        assert not depth.any()
        _, (again, _) = pool.draw(key, qpos=[], mocap_pos=None, mocap_quat=None, views=[sky], t=0.)
        assert np.allclose(empty, again, atol=2) and empty.any()  # allow RGB dithering
        expose(0)
        with ThreadPoolExecutor(1) as executor:
            robot, meshes = drawn([[.2, .2, .2]])
            robot["geoms"][0]["type"] = int(mujoco.mjtGeom.mjGEOM_SPHERE)
            joining = executor.submit(renderer.join, cold, {"views": [view], "drawn": robot}, meshes)
            last = time.monotonic()
            gaps = []
            while True:
                expose(len(gaps) + 1)
                now = time.monotonic()
                gaps.append(now - last)
                last = now
                if joining.done():
                    break
                time.sleep(.05)
            joined = joining.result()
            try:
                # A moving primitive must survive the static mesh upload. Look down from above the roof.
                renderer.draw(joined, {"cams": [at(0., 0., 20.)], "robot": [at(0., 0., 19.)]})
                assert joined.part.depths[0][240, 320] == pytest.approx(.8, abs=.01)
            finally:
                renderer.leave(joined)
        assert len(gaps) >= 2 and max(gaps) < .3, sorted(gaps)[-5:]


@pytest.mark.parametrize("clock", ["realtime", "fast"])
def test_slow_but_live_camera_ends_only_a_realtime_episode(monkeypatch, clock):
    """A working stream that can deliver at most six pictures/s. No exception or disconnected renderer."""
    import time

    _delay_exposures(monkeypatch, lambda: time.sleep(.18))
    case = _case(5).legs()[0].model_copy(update={"limit_s": 3., "part": None})
    with closing(MujocoPlant(render=True, direct_dev=True)) as plant:
        result = run_episode(plant, case, 0, DoNothing(), clock=clock)
    camera = result["plant"]["camera"]
    assert not camera.get("error")
    if clock == "fast":
        assert result["sim_time_s"] >= 3 and not voids_of(result)
    else:
        assert 1 <= result["sim_time_s"] < 1.3
        assert 1 < camera["seconds"][0][2] < 8
        assert [(v["failure"], v["t_s"]) for v in voids_of(result)] == [("camera_late", 0)]


def test_place_cache_reuses_cold_compiles_without_moving_objects_or_lights():
    from rtb.render.place_service import model_bytes

    def compile_at(x, camera="fixed", light="fixed"):
        return mujoco.MjModel.from_xml_string(f"""
          <mujoco>
            <statistic center="0 0 0" extent="4" meaninertia="1" meansize="1"/>
            <worldbody>
              <camera pos="0 0 2" mode="{camera}"/>
              <light pos="0 1 2" mode="{light}"/>
              <body pos="{x} 0 0" euler="0 0 {x * 35}">
                <freejoint/><geom type="box" size=".1 .2 .3"/>
              </body>
            </worldbody>
          </mujoco>""")

    left, right = compile_at(-.4), compile_at(.7)
    starts = [m.qpos0.copy() for m in (left, right)]
    blob = model_bytes(left).tobytes()
    assert blob == model_bytes(right).tobytes()
    shared = mujoco.MjModel.from_binary_path("draw.mjb", assets={"draw.mjb": blob})
    for physics, pose in zip((left, right), starts, strict=True):
        np.testing.assert_array_equal(physics.qpos0, pose)
        np.testing.assert_array_equal(physics.body_pos[1], pose[:3])
        expected, actual = mujoco.MjData(physics), mujoco.MjData(shared)
        actual.qpos[:] = pose
        mujoco.mj_forward(physics, expected)
        mujoco.mj_kinematics(shared, actual)
        mujoco.mj_camlight(shared, actual)
        for field in ("xpos", "xmat", "cam_xpos", "light_xpos"):
            np.testing.assert_allclose(getattr(actual, field), getattr(expected, field))

    for item in ("light", "camera"):
        mode = {item: "trackcom"}
        assert model_bytes(compile_at(-.4, **mode)).tobytes() != model_bytes(compile_at(.7, **mode)).tobytes()


def test_place_cache_shares_only_absolute_start_poses_and_isolates_queued_exposures(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    import time

    from rtb.render.place_service import PlacePool, model_bytes, scene_key

    model = mujoco.MjModel.from_xml_string("""
        <mujoco><worldbody>
          <body><freejoint/><geom size=".1"/></body>
          <body><joint type="hinge"/><geom size=".2"/></body>
        </worldbody></mujoco>""")
    model.qpos0[0] = .25
    blob = model_bytes(model)
    assert model.qpos0[0] == .25
    model.qpos0[0] = -.25
    key = scene_key(blob, [])
    assert key == scene_key(model_bytes(model), [])
    model.qpos0[7] = .1
    assert key != scene_key(model_bytes(model), [])

    # A second behind another scene costs latency but must not count toward this rig's GPU budget.
    now = 0.

    def queued(fn):
        nonlocal now
        now += 1.
        return fn()

    class Atlas:
        def render_rgb_atlas(self, data, tiles, *, depth_indices):
            nonlocal now
            now += .005
            return [*(np.full((h, w, 3), data.qpos[0]) for w, h, _ in tiles),
                    *(np.full((tiles[i][1], tiles[i][0]), data.qpos[0]) for i in depth_indices)]

        def close(self):
            pass

    with closing(PlacePool("cpu")) as pool, ThreadPoolExecutor(3) as workers:
        monkeypatch.setattr("rtb.render.place_service.time", SimpleNamespace(monotonic=lambda: now))
        pool._filament_service = SimpleNamespace(call=queued)
        pool.acquire(key, blob.tobytes(), [])
        entry = pool._entries[key]
        entry.filament_sess = Atlas()

        def draw(x, width, depth):
            view = dict(width=width, height=2, fovy=60., pose=[0, 0, 1, *np.eye(3).ravel()], depth=depth)
            ms, planes = pool.draw(key, qpos=[x, 0, 0, 1, 0, 0, 0, .1], mocap_pos=None, mocap_quat=None,
                                   views=[view], t=.2)
            assert ms == pytest.approx(5.)
            return planes

        with entry.lock:  # simulate a previous exposure using the scene
            jobs = [workers.submit(draw, *args) for args in ((.25, 4, True), (-.25, 5, True), (.25, 6, False))]
            until = time.monotonic() + 3
            while time.monotonic() < until:
                with pool._lock:
                    if sum(map(len, entry.pending.values())) == 3:
                        break
                time.sleep(.01)
        (a, ad), (b, bd), (c,) = [job.result() for job in jobs]
        assert pool.status()[0]["batched"] == 1
        assert now == pytest.approx(2.010)
        assert [im.shape[1] for im in (a, ad, b, bd, c)] == [4, 4, 5, 5, 6]
        assert all(np.all(im == .25) for im in (a, ad, c))
        assert all(np.all(im == -.25) for im in (b, bd))


def test_rgbd_submits_both_before_waiting_and_drains_both_on_failure():
    from rtb.render import filament

    service = object.__new__(filament._FilamentService)
    events = []

    def submit(scene, views, *, depth):
        events.append(("submit", depth))

        def wait():
            events.append(("wait", depth))
            if not depth:
                raise RuntimeError("lost color transfer")

        return wait

    service._submit_views = submit
    with pytest.raises(RuntimeError, match="lost color transfer"):
        service.render_rgbd(None, [1], [1])
    assert events == [("submit", False), ("submit", True), ("wait", False), ("wait", True)]
