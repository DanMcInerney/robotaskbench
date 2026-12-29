"""The TurtleBot3 Burger's camera, ROBOTIS's Raspberry Pi camera as its camera.launch.py runs it
(rtb/robots/turtlebot3/camera.py), and its battery."""

from __future__ import annotations

import base64
import io
import json
import textwrap
import time
from pathlib import Path

import numpy as np
import pytest
import turtlebot3_bench
import yaml
from budgets import BUSY_CLIENT
from PIL import Image

from rtb.core.case import Realism, load_case
from rtb.core.runner import refuse_void, until_counted
from rtb.hosts import docker_cli
from rtb.hosts.realtime.kit import Clock
from rtb.kits import ros_camera_feed
from rtb.mujoco.realism import RealismEngine
from rtb.render.optics import camera_pose
from rtb.robots.turtlebot3 import kit as tb
from rtb.robots.turtlebot3 import realtime as tr
from rtb.trial import trial as seal

REPO = Path(__file__).resolve().parents[1]
W01 = REPO / "tests" / "fixtures" / "w01.yaml"
# ROBOTIS's and Raspberry Pi's figures, stated here and not read from the kit
WIDTH, HEIGHT, FOVY_DEG = 640, 480, 48.8
MOUNT = (0.076, 0.0, 0.103)  # in the base's frame: the Gazebo model's camera_link, base_link 0.010 m above the base
URDF_MASS = 1.0017  # kg, the Burger's whole, without a camera


@pytest.fixture
def bound(tmp_path):
    kit, model, data = turtlebot3_bench.bound()
    kit.volume = str(tmp_path)
    yield kit, model, data
    kit.close()


def test_the_picture_is_drawn_from_robotis_mount_with_its_lens_and_the_camera_weighs_nothing(bound):
    kit, model, data = bound
    (camera,) = tb.SHEET.cameras
    assert camera.hz is None  # drawn at the case's rate
    base, site = model.body("tb3/base").id, model.site("tb3/camera").id
    assert model.site_bodyid[site] == base and np.allclose(model.site_pos[site], MOUNT)
    assert float(model.body_subtreemass[base]) == pytest.approx(URDF_MASS, abs=1e-4)
    shot = kit.camera_config({"hz": 5})
    assert [shot[k] for k in ("width", "height", "fovy", "hz")] == [WIDTH, HEIGHT, FOVY_DEG, 5]
    pose = camera_pose(kit, shot)  # x, y, z, then the rotation's rows: it looks along its -z
    assert np.allclose(pose[:3], data.site_xpos[site], atol=1e-9)
    looks = -np.array(pose[3:]).reshape(3, 3)[:, 2]
    assert np.allclose(looks, data.site_xmat[site].reshape(3, 3)[:, 0], atol=1e-9), looks  # level, ahead
    assert kit.camera_config(False) is None


def test_a_picture_reaches_the_robots_camera_node_as_bgr8_with_its_steps_moment_however_late_it_was_drawn(bound, tmp_path):
    kit, _, _ = bound
    (unit,) = [u for u in kit.REALTIME.units if u.name == "camera"]
    args = ros_camera_feed.arguments(list(unit.argv[2:]))
    assert (args.namespace, args.width, args.height, args.fovy_deg) == ("/camera", WIDTH, HEIGHT, FOVY_DEG)
    tap = kit.camera_config({"hz": 5})["tap"]
    power_on, anchor = time.monotonic_ns() - 30 * 10**9, 9 * 10**9  # the host's 0, and the episode's 0 on its clock
    kit.clock = Clock(power_on + anchor, episode=True)
    rgb = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    rgb[..., 0], rgb[:, :, 1], rgb[:HEIGHT // 2, :, 2] = 200, np.arange(WIDTH) % 251, 30  # red, a ramp across, blue above
    tap(12.4, rgb, {})
    tap(12.6, rgb[..., 0], {})  # no picture: counted, which voids a run
    assert (kit.pictures.report()["written"], kit.pictures.report()["failed"]) == (1, 1)
    frames = ros_camera_feed.Frames(str(tmp_path / "camera" / "pictures"), args.width, args.height)
    shows = power_on + anchor + 12_400_000_000
    read = frames.next(shows)
    assert (read.t, read.shown) == (12.4, shows)
    got = np.frombuffer(frames.picture, np.uint8).reshape(HEIGHT, WIDTH, 3)
    assert np.array_equal(got[..., ::-1], rgb)
    assert frames.next(shows + 10**9) is None  # each picture once


def test_the_pack_holds_its_voltage_through_a_field_shift_and_falls_by_the_sag_a_case_forces(bound):
    kit, _, _ = bound
    for path in sorted((REPO / "suites/standard/cases").glob("task-1[67]-*.yaml")):
        case = load_case(path)
        engine = RealismEngine(case.realism, case, 0)
        for t in np.linspace(0, case.limit_s, 31):
            engine.before_control(t, {"robot": kit})
            kit._newest_physics()
            assert kit.pack.read()[0] == pytest.approx(12.0, abs=0.05)
    for sag in (0.0, 18.0):
        kit.set_supply(1.0)
        engine = RealismEngine(Realism.model_validate({"profile": "field", "battery_sag_pct": sag}), case, 0)
        engine.before_control(case.limit_s, {"robot": kit})
        assert kit.pack_v == pytest.approx(12 * (1 - sag / 100))


# ---------------------------------------------------------------- sealed, each run a stack of its own


@pytest.fixture(scope="module")
def images() -> None:
    if not docker_cli.docker_ready():
        pytest.skip("Docker is not running")
    seal.build()
    seal.build("turtlebot3")


AGENT = textwrap.dedent("""
    import base64, json, os, subprocess, time
    import rclpy
    from geometry_msgs.msg import TwistStamped
    from nav_msgs.msg import Odometry
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo, CompressedImage, Image

    rclpy.init()
    node, got, last = rclpy.create_node("agent"), {}, {}
    cmd_vel = node.create_publisher(TwistStamped, "cmd_vel", 10)

    def watch(seconds, **topics):
        # it turns on the spot, so that each picture differs, until `seconds` after the first message of every topic
        def on(kind):
            def take(m):
                got.setdefault(kind, []).append([m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, time.time()])
                last[kind] = m
            return take
        for kind, (topic, message, qos) in topics.items():
            node.create_subscription(message, topic, on(kind), qos)
        deadline, end = time.monotonic() + 120, None
        while end is None or time.monotonic() < end:
            assert time.monotonic() < deadline, list(got)
            twist = TwistStamped()
            twist.header.stamp = node.get_clock().now().to_msg()
            twist.twist.angular.z = 0.5
            cmd_vel.publish(twist)
            rclpy.spin_once(node, timeout_sec=0.05)
            if end is None and set(topics) <= set(got):
                end = time.monotonic() + seconds
                for kind in topics:
                    del got[kind][:-1]

    WATCH_S = float(os.environ["WATCH_S"])
    watch(WATCH_S, jpeg=("/camera/image_raw/compressed", CompressedImage, 1), info=("/camera/camera_info", CameraInfo, 1),
          odom=("odom", Odometry, qos_profile_sensor_data))
    first = {kind: list(rows) for kind, rows in got.items()}
    watch(1.0, raw=("/camera/image_raw", Image, 1))
    jpeg, raw, info = last["jpeg"], last["raw"], last["info"]
    pixels = bytes(raw.data)
    thumb = b"".join(pixels[row * raw.step + col * 3:row * raw.step + col * 3 + 3]
                     for row in range(0, raw.height, 8) for col in range(0, raw.width, 8))
    said = {"heard": first, "jpeg": [jpeg.format, jpeg.header.frame_id], "jpeg_data": base64.b64encode(bytes(jpeg.data)).decode(),
            "raw": [raw.encoding, raw.width, raw.height, raw.step, raw.header.frame_id, len(pixels)],
            "raw_thumb": base64.b64encode(thumb).decode(), "info": [info.width, info.height, *info.k]}
    subprocess.run(["rtb-task", "close"], check=True, capture_output=True)
    print(json.dumps(said), flush=True)
""")
WATCH_S = 8.0
CAMERA_HZ = 5  # w01's: the pictures the world draws a second
ARRIVED = 0.8  # of the camera's rate at least: what a loaded host still draws and a 0.1 % lossy link still carries
LATE_S = 0.5  # a stamp against its message's arrival, on the machine's one clock
NEAR = 4.0  # a picture the agent got against the world's own JPEG of it, in mean counts of 255 at most


@pytest.mark.manual
@pytest.mark.stack
def test_a_sealed_agents_own_ros_2_node_gets_the_pictures_the_world_drew_at_the_cameras_rate_on_the_robots_clock(
        images, tmp_path):
    """Each is stamped before it arrives, on the clock /odom's stamps are on, upright and in its own colours, and no IP
    fragment reaches the agent."""
    tries = iter(range(1, 100))

    def once() -> tuple:
        folder = tmp_path / f"episode{next(tries)}"
        with seal.Trial(W01, 0, folder, robot="turtlebot3", camera=True, share=BUSY_CLIENT) as episode:
            run = episode.run(["python", "-c", AGENT], timeout_s=420,
                              env={"WATCH_S": str(WATCH_S), "ROS_DOMAIN_ID": str(tr.DOMAIN_ID)})
            result = episode.result()
        assert run.returncode == 0 and result is not None, run.stderr[-3000:]
        refuse_void({"case": "w01", "robot": "turtlebot3", "seed": 0, **result})
        return json.loads(run.stdout.strip().splitlines()[-1]), result, folder, episode.sides["robot"].fragments

    said, result, folder, fragments = until_counted(once)
    assert fragments == 0

    odom = np.array(said["heard"]["odom"])  # each message's stamp and its arrival
    for kind in ("jpeg", "info"):
        stamps, arrived = np.array(said["heard"][kind]).T
        age = arrived - stamps
        assert (np.diff(stamps) > 0).all() and 0 < age.min() and age.max() < LATE_S, (kind, age.min(), age.max())
        beside = odom[np.abs(odom[:, 1][None, :] - arrived[:, None]).argmin(axis=1), 0]
        assert np.abs(stamps - beside).max() < 1.0, (kind, np.abs(stamps - beside).max())
        assert len(stamps) >= ARRIVED * CAMERA_HZ * WATCH_S, (kind, len(stamps))
        assert abs(np.median(np.diff(stamps)) - 1 / CAMERA_HZ) < 0.02, kind

    assert said["jpeg"] == ["jpg", "camera"]  # camera_ros's word for it
    assert said["raw"] == ["bgr8", WIDTH, HEIGHT, WIDTH * 3, "camera", WIDTH * HEIGHT * 3]
    focal = HEIGHT / 2 / np.tan(np.radians(FOVY_DEG) / 2)  # a pinhole's, in pixels
    assert said["info"] == pytest.approx([WIDTH, HEIGHT, focal, 0, WIDTH / 2, 0, focal, HEIGHT / 2, 0, 0, 1])

    def thumb(picture) -> np.ndarray:
        return np.asarray(picture.convert("RGB"), dtype=float)[::8, ::8]

    eyes = folder / "eyes" / "front"
    drawn = [thumb(Image.open(eyes / json.loads(line)["file"]))
             for line in (eyes / "index.jsonl").read_text(encoding="utf-8").splitlines()]
    sent = Image.open(io.BytesIO(base64.b64decode(said["jpeg_data"])))
    raw = np.frombuffer(base64.b64decode(said["raw_thumb"]), np.uint8).reshape(HEIGHT // 8, WIDTH // 8, 3)[..., ::-1]
    assert sent.size == (WIDTH, HEIGHT)
    for kind, picture in (("jpeg", thumb(sent)), ("raw", raw.astype(float))):
        off = {name: min(float(np.abs(turned - world).mean()) for world in drawn)
               for name, turned in (("as sent", picture), ("mirrored", picture[:, ::-1]),
                                    ("red and blue swapped", picture[..., ::-1]))}
        assert off["as sent"] < NEAR and min(off["mirrored"], off["red and blue swapped"]) > 2 * NEAR, (kind, off)

    pictures = result["plant"]["pictures"]
    assert pictures["failed"] == 0 and pictures["error"] is None and pictures["written"] >= len(drawn), pictures
    realtime = json.loads((folder / "robot" / "realtime.json").read_text(encoding="utf-8"))
    assert realtime["exits"] == {} and not realtime["refused"], (realtime["exits"], realtime["first_refusals"])


DRIVE = """
import json, rclpy, time
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import TwistStamped
rclpy.init()
node = rclpy.create_node("field_drive")
cmd = node.create_publisher(TwistStamped, "cmd_vel", 10)
start = time.monotonic()
def on_odom(msg):
    p = msg.pose.pose.position
    print("ODOM", json.dumps([time.monotonic() - start, p.x, p.y]), flush=True)
node.create_subscription(Odometry, "odom", on_odom, qos_profile_sensor_data)
while time.monotonic() - start < 16:
    vel = TwistStamped()
    vel.header.stamp = node.get_clock().now().to_msg()
    vel.twist.linear.x = 0.06
    cmd.publish(vel)
    rclpy.spin_once(node, timeout_sec=0.05)
"""


@pytest.mark.manual
@pytest.mark.stack
@pytest.mark.parametrize("sag_pct", [None, 25.0])
def test_it_drives_through_a_field_shift_and_a_pack_under_11_v_voids_the_run_by_its_cause(images, tmp_path, sag_pct):
    """The OpenCR cuts the motors' power under 11 V. A pack that a case forces there is RTB's doing, never the
    solver's."""
    case = tmp_path / "field.yaml"
    profile = {"profile": "field", **({"battery_sag_pct": sag_pct} if sag_pct else {})}
    case.write_text(yaml.safe_dump({**yaml.safe_load(W01.read_bytes()), "realism": profile, "limit_s": 18}),
                    encoding="utf-8")
    with seal.Trial(case, 0, tmp_path / "trial", robot="turtlebot3", camera=False, share=BUSY_CLIENT) as episode:
        ran = episode.run(["python", "-c", DRIVE], timeout_s=120, env={"ROS_DOMAIN_ID": str(tr.DOMAIN_ID)})
        result = episode.result(wait_s=60)
    readings = [json.loads(line[5:]) for line in ran.stdout.splitlines() if line.startswith("ODOM ")]
    assert result is not None and readings, ran.stderr[-1500:]
    plant = result["plant"]
    if sag_pct:
        assert plant["pack_v"] < 11 and result["sim_time_s"] < 18
        assert plant["gate"]["void"]["failure"] == "devices_failed" and "motor power" in plant["gate"]["void"]["why"]
        return
    refuse_void(result)
    assert ran.returncode == 0 and "turtlebot3_node" not in plant["exits"]
    assert plant["pack_v"] == pytest.approx(12.0, abs=0.01)
    places = np.array(readings)[:, 1:]
    assert len(readings) > 100 and readings[-1][0] > 14 and 0.2 < np.linalg.norm(places[-1] - places[0]) < 1.3
    assert np.linalg.norm(np.diff(places, axis=0), axis=1).max() < 0.1
