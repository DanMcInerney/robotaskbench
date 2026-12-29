"""ALOHA on the real-time host (rtb/robots/aloha/): Interbotix's drivers and ALOHA's launch file, unmodified, on its PC.
The maker's own programs run there in test_drop_in.py."""

from __future__ import annotations

import base64
import io
import json

import lerobot_stack as stack
import numpy as np
import pytest
from PIL import Image
from test_aloha import CASE, check_reach, reach, run

from rtb.core.root import REPO
from rtb.core.runner import refuse_void
from rtb.hosts import docker_cli
from rtb.mujoco.plant import MujocoPlant
from rtb.robots.aloha import arms, camera
from rtb.robots.aloha.kit import SHEET
from rtb.trial import trial as seal

AGE_MOST_S = 0.25


@pytest.mark.manual
@pytest.mark.parametrize("robot", ["aloha"])  # so its stack is given it (tests/world_lane.py)
def test_rtbs_relay_carries_both_hands_through_interbotixs_drivers(robot):
    """To the points that the stand-in for the PC carries them to (test_aloha.py), with the servos' settings left as
    ALOHA's configuration has them."""
    plant = MujocoPlant()
    try:
        agent, _ = run(plant, reach, 14.0)
        check_reach(agent)
        for (side, i), servo in agent.kit.followers.servos.items():
            horn = next(h for h in arms.FOLLOWER if h.id == i)
            assert servo.value("HARDWARE_ERROR_STATUS") == 0 and servo.value("TORQUE_ENABLE") == 1, (side, i)
            for name, value in {**arms.COMMON, **horn.settings}.items():
                assert servo.value(name) == value, (side, i, name, servo.value(name))
        refuse_void({"plant": plant.report(), "robot": robot, "seed": 0})
    finally:
        plant.close()


CAMERAS = f"""
import base64, json, subprocess, threading, time
import cv2, numpy as np, rclpy
from cv_bridge import CvBridge
from rclpy.executors import SingleThreadedExecutor
from sensor_msgs.msg import CameraInfo, Image
rclpy.init()
node = rclpy.create_node("viewer")
got, info = {{}}, {{}}
def keep(name, m):
    now = node.get_clock().now().nanoseconds
    got.setdefault(name, []).append((m.header.stamp.sec * 10**9 + m.header.stamp.nanosec, now, m))
for name in {camera.NAMES}:
    node.create_subscription(Image, f"/{{name}}/camera/color/image_rect_raw", lambda m, name=name: keep(name, m), 5)
    node.create_subscription(CameraInfo, f"/{{name}}/camera/color/camera_info", lambda m, name=name: info.update({{name: m}}),
                             5)
end = time.monotonic() + 15.0
while time.monotonic() < end:
    rclpy.spin_once(node, timeout_sec=0.1)
for name, rows in got.items():
    rows = [r for r in rows if r[1] > rows[0][1] + 10**9]  # from a second after the first: the subscriptions are made one by one
    m, k = rows[-1][2], info[name].k
    jpeg = cv2.imencode(".jpg", CvBridge().imgmsg_to_cv2(m, "bgr8"), [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
    print("CAMERA", json.dumps(dict(name=name, hz=(len(rows) - 1) / (rows[-1][0] - rows[0][0]) * 1e9, encoding=m.encoding,
          size=[m.width, m.height], k=list(k), ages=[(now - at) / 1e9 for at, now, _ in rows],
          jpeg=base64.b64encode(jpeg).decode())))
print("DEPTH", json.dumps([t for t, _ in node.get_topic_names_and_types() if "depth" in t]))
print("HOST", json.dumps(subprocess.check_output("hostname; id -un; id -nG", shell=True, text=True).split()))
"""
LOGIN = """
import os, subprocess
subprocess.run(["ssh", "-o", "BatchMode=yes", "aloha@" + os.environ["ROBOT_HOST"], "python3 -"], input=@PROGRAM@, text=True,
               check=True, timeout=60)
subprocess.run(["rtb-task", "close"], check=True, capture_output=True)
"""


@pytest.fixture(scope="module")
def images():
    if not docker_cli.docker_ready():
        pytest.skip("no Docker")
    seal.build("world", "agent", "proxy")
    seal.build("aloha")


@pytest.mark.manual
@pytest.mark.stack
def test_each_of_the_four_cameras_shows_a_login_what_the_world_drew(images, tmp_path):
    """For 15 s at the rate RTB draws, no younger than a D405's delay and no older than a program can use, each picture
    its own camera's, the right way up and in its colours. An ALOHA has no depth."""
    text, result, record = stack.counted_episode(tmp_path, "aloha", LOGIN.replace("@PROGRAM@", repr(CAMERAS)), case=REPO / CASE)
    lines = text.splitlines()
    seen = [json.loads(line[7:]) for line in lines if line.startswith("CAMERA ")]
    assert [s["name"] for s in sorted(seen, key=lambda s: camera.NAMES.index(s["name"]))] == list(camera.NAMES)
    assert "DEPTH []" in lines
    host = json.loads(next(line[5:] for line in lines if line.startswith("HOST ")))
    assert host[:2] == ["aloha-pc", "aloha"] and {"dialout", "sudo"} <= set(host[2:]), host

    def small(picture):
        return np.asarray(picture.convert("RGB").resize((160, 120))).astype(int)

    drawn = {name: np.stack([small(Image.open(p)) for p in sorted((record / "eyes" / name).glob("*.jpg"))])
             for name in camera.NAMES}
    for s in seen:
        ages = s.pop("ages")
        got = Image.open(io.BytesIO(base64.b64decode(s.pop("jpeg"))))
        assert s["encoding"] == "rgb8" and tuple(s["size"]) == (camera.WIDTH, camera.HEIGHT) == got.size
        assert s["hz"] == pytest.approx(camera.HZ, rel=0.05)
        assert SHEET.cameras[0].latency_s <= min(ages) and np.percentile(ages, 95) < AGE_MOST_S, (min(ages), max(ages))
        fy = camera.HEIGHT / 2 / np.tan(np.radians(camera.FOVY_DEG) / 2)
        assert s["k"] == pytest.approx([fy, 0, camera.WIDTH / 2, 0, fy, camera.HEIGHT / 2, 0, 0, 1])
        rgb = small(got)
        off = {(name, turn): float(np.abs(rgb[way] - frames).mean(axis=(1, 2, 3)).min()) for name, frames in drawn.items()
               for turn, way in (("as sent", np.s_[:]), ("mirrored", np.s_[:, ::-1]), ("flipped", np.s_[::-1]),
                                 ("blue for red", np.s_[..., ::-1]))}
        best = min(off, key=off.get)
        assert best == (s["name"], "as sent") and off[best] <= stack.JPEG_OFF, off
    assert result["plant"]["gate"]["void"] is None and result["plant"]["pictures"]["failed"] == 0, result["plant"]
