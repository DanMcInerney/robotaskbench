"""What a camera sees, by things whose place is known, through the GPU, the camera's link and the ROS message builders;
and a camera that fails or falls behind, which ends its own episode as void."""

import base64
import io
import math
import time
from contextlib import closing
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
from PIL import Image

from rtb.bridges.imported_ros2_wire import stamp
from rtb.core.agents import DoNothing
from rtb.core.case import load_case
from rtb.core.runner import run_episode
from rtb.core.voids import voids_of
from rtb.mujoco.plant import MujocoPlant
from rtb.render import camera as cameras
from tests.ros_node import episode, recorded


def _case(number):
    case = load_case(next(Path("suites/standard/cases").glob(f"task-{number:02}-*.yaml")))
    if number == 6:  # ALOHA's cameras give colour alone: an imported robot with its arms, and RGB-D
        case.robot.name, case.robot.options = "tests/fixtures/robots/two_arms", {"camera": {"depth": True}}
    return case


def test_rgb_depth_and_tf_locate_the_same_off_axis_part():
    """From exactly what a ROS client receives. The compressed depth is made only while someone listens to it."""
    with closing(MujocoPlant(render=True, direct_dev=True)) as plant, closing(recorded()) as wire:
        plant.build(_case(6), 0)
        frame = plant.eyes["robot"].ready(float("inf"))
        wire.attach(plant)
        node = wire.node
        node.readers = {"/camera/image_raw", "/camera/depth/image_raw", "/camera/depth/image_raw/compressedDepth"}
        obs = {"t": 0.1, "camera": frame}
        wire.send(episode(obs), plant)

        color, depth, compressed, info = (node.sent[f"/camera/{topic}"][-1] for topic in (
            "image_raw", "depth/image_raw", "depth/image_raw/compressedDepth", "camera_info"))
        mounts = node.sent["/tf"][-1]["transforms"]
        assert len(mounts) == 3
        tf = next(m for m in mounts if m["child_frame_id"] == info["header"]["frame_id"])
        assert tf["header"] == {**info["header"], "frame_id": "base_link"}
        assert depth["header"] == color["header"] == compressed["header"] == info["header"]
        assert info["header"]["stamp"] == stamp(frame["t"])
        assert depth["encoding"] == "16UC1" and color["encoding"] == "bgr8"
        bgr = np.frombuffer(color["data"], np.uint8).reshape(info["height"], info["width"], 3)
        mm = np.frombuffer(depth["data"], "<u2").reshape(info["height"], info["width"])
        assert compressed["format"] == "16UC1; compressedDepth png"
        with Image.open(io.BytesIO(compressed["data"][12:])) as png:
            np.testing.assert_array_equal(np.asarray(png), mm)
        sensor = plant.eyes["robot"].camera.depth
        assert sensor.png
        node.readers.remove("/camera/depth/image_raw/compressedDepth")
        wire.send(episode({**obs, "t": 0.2, "camera": {**frame, "t": frame["t"] + 0.1}}), plant)
        assert not sensor.png and len(node.sent["/camera/depth/image_raw/compressedDepth"]) == 1
        assert [m["data"] for m in node.sent["/camera/depth/image_raw"]] == [depth["data"]] * 2
        base = plant.body().view.root
        point = plant.data.xpos[plant.object_bodies["scrap_block"]]
        local = plant.data.xmat[base].reshape(3, 3).T @ (point - plant.data.xpos[base])
        offset, q = (SimpleNamespace(**tf["transform"][part]) for part in ("translation", "rotation"))
        rot = np.empty(9)
        mujoco.mju_quat2Mat(rot, np.array([q.w, q.x, q.y, q.z]))
        optical = rot.reshape(3, 3).T @ (local - [offset.x, offset.y, offset.z])
        uvz = np.reshape(info["k"], (3, 3)) @ optical
        u, v = np.rint(uvz[:2] / uvz[2]).astype(int)
        assert abs(u - info["width"] / 2) > 30 and uvz[2] > 0
        blue, green, red = np.median(bgr[v-2:v+3, u-2:u+3], axis=(0, 1))
        assert red > 2 * max(blue, green)
        surface = np.median(mm[v-2:v+3, u-2:u+3])
        assert abs(surface - 1000 * uvz[2]) < 35
        assert np.median(mm[v-2:v+3, u-14:u-10]) > surface + 12  # table behind it


def test_wrist_camera_depth_at_the_red_part_and_the_bench_behind_it():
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


# -------------------------------------------------------------------------------------------------- a camera that fails
def test_a_failed_draw_ends_only_its_own_episode(monkeypatch):
    draw = cameras.Camera._draw
    with closing(MujocoPlant(render=True, direct_dev=True)) as broken, \
            closing(MujocoPlant(render=True, direct_dev=True)) as sibling:
        sibling.build(_case(5), 0)

        def fail(camera, link, ticket):
            if camera is broken.eyes["robot"].camera:  # its first picture is drawn before the eye has it
                raise RuntimeError("lost readback")
            return draw(camera, link, ticket)

        monkeypatch.setattr(cameras.Camera, "_draw", fail)
        result = run_episode(broken, _case(5), 0, DoNothing())
        assert [item["failure"] for item in voids_of(result)] == ["camera_failed"]
        report = result["plant"]["camera"]
        assert "lost readback" in report["error"] and report["frames"] == 1
        assert report["error_t"] <= result["sim_time_s"] < 2
        eye = sibling.eyes["robot"]
        shown = eye._shown(eye.picture, sibling.data)
        shown["t"] += 0.2
        assert eye.camera.draw(10, **shown)["t"] == pytest.approx(0.2)
        assert not sibling.failed()


def _delay_exposures(monkeypatch, delay):
    class Slow:
        """A renderer whose every picture after the first waits for `delay`."""

        said, first = {"device": "gpu:0", "gl": "a stand-in"}, True

        def __init__(self, world, models, views):
            self.views = views

        def draw(self, poses, cams, timing=None):
            if not self.first:
                delay()
            self.first = False
            rgb = [np.zeros((v["height"], v["width"], 3), np.uint8) for v in self.views]
            return 0., rgb + [np.ones((v["height"], v["width"]), np.float32) for v in self.views if v.get("depth")]

        def close(self):
            pass

    monkeypatch.setattr(cameras, "join", Slow)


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
        assert report["error_t"] == pytest.approx(1 / 15, abs=.001)
        assert report["error_stage"] == "settle"


@pytest.mark.parametrize("clock", ["realtime", "fast"])
def test_slow_but_live_camera_ends_only_a_realtime_episode(monkeypatch, clock):
    """A working stream that can deliver at most six pictures a second."""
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
