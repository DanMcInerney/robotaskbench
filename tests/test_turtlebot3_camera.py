"""The TurtleBot3 Burger's camera (rtb/robots/turtlebot3/camera.py): ROBOTIS's
Raspberry Pi camera for the TurtleBot3, as its camera.launch.py runs it.

Without a stack:
- the sheet's camera is the module ROBOTIS documents, and the Burger has it with RTB's tools and sealed, unless the
  case switches it off; a sealed agent is told its topics;
- the body carries it as a site where the mount puts it, the picture is drawn from there, and it weighs nothing;
- a picture the renderer gives reaches the ring as `bgr8`, and the robot's unit, as the kit declares it, reads it.

With one (the manual level):
- a sealed agent's own rclpy node gets the pictures the world drew on camera_ros's topics, at the camera's rate,
  stamped on the robot's clock, as its other topics are;
- h1-go's reference with the camera drawing takes its baseline's time, within the kit's band, so no recorded run moved.
"""

from __future__ import annotations

import base64
import io
import json
import os
import shlex
import time
import textwrap
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from rtb.core.categories import has_camera
from rtb.core.pairs import case_for
from rtb.core.runner import refuse_void, until_counted
from rtb.hosts import docker_cli
from rtb.kits import picture_ring, ros_camera_feed
from rtb.robots.turtlebot3 import kit as tb
from rtb.robots.turtlebot3 import realtime as tr
from rtb.kits.wire import about, carries_camera
from rtb.trial import trial as seal
from rtb.testing.budgets import BUSY_CLIENT

REPO = Path(__file__).resolve().parents[1]
H1_GO = REPO / "cases" / "h1-go.yaml"
W01 = REPO / "tests" / "fixtures" / "w01.yaml"
# ROBOTIS's and Raspberry Pi's figures (the note's §2 to §4), stated here and not read from the kit
WIDTH, HEIGHT, FOVY_DEG = 640, 480, 48.8
MOUNT = (0.076, 0.0, 0.103)  # in the base's frame: the Gazebo model's camera_link, base_link 0.010 m above the base
TOPICS = {"/camera/image_raw": "sensor_msgs/msg/Image", "/camera/image_raw/compressed": "sensor_msgs/msg/CompressedImage",
          "/camera/camera_info": "sensor_msgs/msg/CameraInfo"}
URDF_MASS = 1.0017  # kg, the Burger's whole, as the kit's model has it without a camera (rtb/robots/turtlebot3/kit.py)


def test_the_burger_has_robotis_camera_with_the_tools_and_sealed_unless_the_case_switches_it_off():
    (camera,) = tb.SHEET.cameras
    assert (camera.width, camera.height, camera.fovy_deg) == (WIDTH, HEIGHT, FOVY_DEG)
    assert camera.stamped and camera.hz is None  # a ROS header's stamp; drawn at the case's rate
    assert (camera.link, camera.pos, camera.pitch_deg) == ("base", MOUNT, 0.0)
    case = case_for(H1_GO, "turtlebot3")
    assert has_camera(case) and has_camera(case, sealed=True) and carries_camera("turtlebot3", case.robot.options)
    off = case.model_copy(update={"robot": case.robot.model_copy(update={"options": {"camera": False}})})
    assert not has_camera(off) and not has_camera(off, sealed=True)
    told = about("turtlebot3", case.robot.options)
    assert all(topic in told for topic in TOPICS) and "bgr8" in told and f"{WIDTH} x {HEIGHT}" in told


def bound_kit(tmp_path: Path):
    """The Burger in the bench's room, bound with no robot's programs, its volume a folder here."""
    import mujoco

    scene = mujoco.MjSpec.from_string(tr.room_xml())
    kit = tb.Kit({})
    kit.build(scene, "tb3/", (0.0, 0.0, 0.0), 0.0)
    model = scene.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    kit.bind(model, data, "tb3/", np.random.default_rng(0))
    kit.volume = str(tmp_path)
    return kit, model, data


def test_the_camera_is_a_massless_site_at_the_mount_and_the_picture_is_drawn_from_it(tmp_path):
    from rtb.mujoco.camera import camera_pose

    kit, model, data = bound_kit(tmp_path)
    try:
        base = model.body("tb3/base").id
        site = model.site("tb3/camera").id
        assert model.site_bodyid[site] == base and np.allclose(model.site_pos[site], MOUNT)
        assert float(model.body_subtreemass[base]) == pytest.approx(URDF_MASS, abs=1e-4)
        cfg_default = kit.camera_config({"hz": 5})
        assert (cfg_default["width"], cfg_default["height"], cfg_default["fovy"], cfg_default["hz"]) == (WIDTH, HEIGHT, FOVY_DEG, 5)
        cfg = kit.camera_config({"hz": 5, "width": 320, "height": 240})
        assert (cfg["width"], cfg["height"], cfg["fovy"], cfg["hz"]) == (320, 240, FOVY_DEG, 5)
        pose = camera_pose(kit, cfg)  # x, y, z, then the rotation's rows: the camera looks along its -z
        assert np.allclose(pose[:3], data.site_xpos[site], atol=1e-9)
        looks = -np.array(pose[3:]).reshape(3, 3)[:, 2]
        assert np.allclose(looks, data.site_xmat[site].reshape(3, 3)[:, 0], atol=1e-9), looks  # level, ahead
        assert kit.camera_config(False) is None
    finally:
        kit.close()


def test_a_picture_the_renderer_gives_reaches_the_robots_unit_as_bgr8_with_its_time(tmp_path):
    kit, _, _ = bound_kit(tmp_path)
    try:
        tap = kit.camera_config({"hz": 5})["tap"]
        rgb = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
        rgb[..., 0], rgb[:, :, 1], rgb[:HEIGHT // 2, :, 2] = 200, np.arange(WIDTH) % 251, 30  # red, a ramp across, blue above
        before = time.monotonic_ns()
        tap(12.4, rgb, {})
        assert kit.pictures.report()["written"] == 1 and kit.pictures.report()["failed"] == 0
        tap(12.6, rgb[..., 0], {})  # malformed non-RGB frame: counted, which voids a run (voids.py's `camera_failed`)
        assert kit.pictures.report()["failed"] == 1  # the kit's report carries it as `pictures`
        # the robot's side, as the kit declares its unit: the node's own arguments, the ring where the volume has it
        (unit,) = [u for u in kit.REALTIME.units if u.name == "camera"]
        assert unit.argv[:2] == ("python3", "/opt/rtb/camera/ros_camera_feed.py") and unit.user == "ubuntu"
        args = ros_camera_feed.arguments(list(unit.argv[2:]))
        assert (args.namespace, args.frame_id, args.width, args.height) == ("/camera", "camera", WIDTH, HEIGHT)
        assert args.fovy_deg == FOVY_DEG and args.ring == "/run/rtb/camera/pictures"
        frames = ros_camera_feed.Frames(str(tmp_path / "camera" / "pictures"), args.width, args.height)
        read = frames.next(time.monotonic_ns())
        assert before <= read.shown <= time.monotonic_ns()  # out of an episode the world has no clock: stamped as written
        got = np.frombuffer(frames.picture, np.uint8).reshape(HEIGHT, WIDTH, 3)
        assert read.t == 12.4 and np.array_equal(got[..., ::-1], rgb)
        assert frames.next(time.monotonic_ns()) is None  # each picture once
    finally:
        kit.close()
    assert "camera" not in tr.SOLVER_REACHES and "camera" not in [u.name for u in tr.ROBOTIS_UNITS]  # RTB's own node


AGENT = textwrap.dedent("""
    import base64, json, os, time
    os.environ["ROS_DOMAIN_ID"] = "30"
    import rclpy
    import subprocess
    from geometry_msgs.msg import TwistStamped
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo, CompressedImage, Image


    def ask(op):
        return json.loads(subprocess.run(["rtb-task", json.dumps({"op": op})], capture_output=True, text=True).stdout)

    watch_s = float(os.environ["WATCH_S"])
    rclpy.init()
    node = Node("agent")
    got = {"jpeg": [], "raw": [], "info": [], "odom": []}
    last = {}

    def on(kind):
        def take(m):
            got[kind].append([m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, time.time()])  # and its arrival
            last[kind] = m
        return take

    cmd_vel = node.create_publisher(TwistStamped, "cmd_vel", 10)

    def watch(kinds, seconds):
        # the robot turns on the spot, so each picture differs; from the first message of each kind, `seconds` more
        deadline, begun = time.monotonic() + 120, None
        while time.monotonic() < deadline:
            twist = TwistStamped()
            twist.header.stamp = node.get_clock().now().to_msg()
            twist.twist.angular.z = 0.5
            cmd_vel.publish(twist)
            rclpy.spin_once(node, timeout_sec=0.05)
            if begun is None and all(got[k] for k in kinds):
                begun = time.monotonic()
                for k in kinds:
                    del got[k][:-1]
            if begun is not None and time.monotonic() >= begun + seconds:
                return time.monotonic() - begun
        raise SystemExit(f"no message of {[k for k in kinds if not got[k]]} in 120 s")

    listed = {}
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline and not all(t in listed for t in json.loads(os.environ["WANT_TOPICS"])):
        rclpy.spin_once(node, timeout_sec=0.5)
        listed = {name: types[0] for name, types in node.get_topic_names_and_types()}
    node.create_subscription(CompressedImage, "/camera/image_raw/compressed", on("jpeg"), 1)
    node.create_subscription(CameraInfo, "/camera/camera_info", on("info"), 1)
    node.create_subscription(Odometry, "odom", on("odom"), qos_profile_sensor_data)  # what else the link carries
    first_s = watch(["jpeg", "info", "odom"], watch_s)
    first = {k: list(v) for k, v in got.items()}
    jpeg = last["jpeg"]
    said = {"listed": listed, "first_s": first_s, "first": first,
            "jpeg": {"format": jpeg.format, "frame_id": jpeg.header.frame_id,
                     "data": base64.b64encode(bytes(jpeg.data)).decode()},
            "info": {"k": list(last["info"].k), "width": last["info"].width, "height": last["info"].height}}
    for v in got.values():
        v.clear()
    node.create_subscription(Image, "/camera/image_raw", on("raw"), 1)  # the raw topic beside it: 0.9 MB a picture
    second_s = watch(["raw", "jpeg"], watch_s)
    raw = last["raw"]
    pixels = bytes(raw.data)
    thumb = b"".join(pixels[row * raw.step + col * 3:row * raw.step + col * 3 + 3]
                     for row in range(0, raw.height, 8) for col in range(0, raw.width, 8))
    said.update(second_s=second_s, second={k: list(v) for k, v in got.items()},
                raw={"encoding": raw.encoding, "width": raw.width, "height": raw.height,
                     "step": raw.step, "frame_id": raw.header.frame_id, "bytes": len(pixels),
                     "thumb": base64.b64encode(thumb).decode()})
    twist = TwistStamped()
    twist.header.stamp = node.get_clock().now().to_msg()
    cmd_vel.publish(twist)
    said["closed"] = ask("close")
    print(json.dumps(said), flush=True)
""")
WATCH_S = 8.0
CAMERA_HZ = 5  # w01's, as every case's: the pictures the world draws a second
# of the camera's rate at least, over a watch: what a loaded host still draws and a 0.1 % lossy link still carries
ARRIVED = 0.8
# a stamp against its message's arrival on the agent's clock, which is the robot's (the containers share the machine's):
# the drawing, the ring, the node's look, the JPEG and the radio's few ms, and a loaded machine's more
LATE_S = 0.5
NEAR = 4.0  # a picture the agent got against the world's own JPEG of it, in mean counts of 255 at most: the JPEGs' loss


@pytest.mark.manual  # a slow real-time stack: `rtb dev test --manual` alone runs it (rtb/testing/suite.py)
@pytest.mark.stack(lane="seal", robots=("turtlebot3",))
def test_a_sealed_agents_own_ros_2_node_gets_the_pictures_the_world_drew_at_the_cameras_rate_on_the_robots_clock(
        tmp_path):
    """A sealed Burger with its camera (the seal's `camera=True`) on w01: from the agent's container the three topics
    are listed with camera_ros's types; the compressed topic and camera_info come at the camera's rate, each stamped
    on the robot's clock, the one /odom's stamps are on, and no later than it arrived; the JPEG is a picture the world
    drew, upright; with the raw topic read too, its `bgr8` frame is a picture the world drew, and what
    the link then carries of each topic is printed, not held (the kit's wire says what the raw topic costs the link:
    rtb/robots/turtlebot3/wire.py). The run counts, the ring took every picture, and no IP fragment reached the
    agent."""
    from PIL import Image

    if not docker_cli.docker_ready():
        pytest.skip("Docker is not running")
    seal.build(once=os.environ.get("PYTEST_XDIST_TESTRUNUID"))
    seal.build("turtlebot3", once=os.environ.get("PYTEST_XDIST_TESTRUNUID"))
    tries = iter(range(1, 100))

    def once() -> tuple:
        folder = tmp_path / f"episode{next(tries)}"
        with seal.Trial(W01, 0, folder, robot="turtlebot3", camera=True, share=BUSY_CLIENT) as episode:
            run = episode.run(["python", "-c", AGENT], timeout_s=420,
                                    env={"WATCH_S": str(WATCH_S), "WANT_TOPICS": json.dumps(list(TOPICS))})
            result = episode.result()
        if result is not None:
            refuse_void({"case": "w01", "robot": "turtlebot3", "seed": 0, **result})
        return run, result, folder, episode

    run, result, folder, episode = until_counted(once)
    assert run.returncode == 0, run.stderr[-3000:]
    said = json.loads(run.stdout.strip().splitlines()[-1])
    assert {t: said["listed"].get(t) for t in TOPICS} == TOPICS
    assert said["closed"] == {"ok": True} and episode.fragments["robot"] == 0, episode.fragments["robot"]

    def thumb(picture) -> np.ndarray:
        return np.asarray(picture.convert("RGB"), dtype=float)[::8, ::8]

    # the world's own record of what it drew: each picture's JPEG
    drawn = [thumb(Image.open(folder / "eyes" / "front" / json.loads(line)["file"]))
             for line in (folder / "eyes" / "front" / "index.jsonl").read_text(encoding="utf-8").splitlines()]

    period = 1 / CAMERA_HZ
    for watch, seconds in (("first", said["first_s"]), ("second", said["second_s"])):
        odom = np.array(said[watch]["odom"])  # each message's stamp and its arrival
        assert len(odom), watch
        for kind, rows in said[watch].items():
            print(f"{watch} watch, {kind}: {len(rows)} in {seconds:.2f} s, {len(rows) / seconds:.2f} a second")
            if kind == "odom" or not rows:  # the raw topic's before it is read
                assert rows or (watch, kind) == ("first", "raw")
                continue
            stamps, arrived = np.array(rows).T
            age = arrived - stamps
            print(f"  stamped {np.median(age) * 1e3:.0f} ms before it arrived at the median, {age.max() * 1e3:.0f} at most")
            assert (np.diff(stamps) > 0).all() and (age > 0).all(), (kind, age.min())  # taken before it arrived
            # on the clock /odom's stamps are on: the odometry that arrived with a picture was stamped in the same second
            beside = odom[np.abs(odom[:, 1][None, :] - arrived[:, None]).argmin(axis=1), 0]
            assert np.abs(stamps - beside).max() < 1.0, (kind, np.abs(stamps - beside).max())
            if watch == "first":  # the camera's rate, on the topics a sealed agent is told to take, and fresh
                assert len(rows) >= ARRIVED * CAMERA_HZ * seconds, (watch, kind, len(rows), seconds)
                assert abs(np.median(np.diff(stamps)) - period) < 0.02 and age.max() < LATE_S, (kind, age.max())

    jpeg, raw, info = said["jpeg"], said["raw"], said["info"]
    assert (jpeg["frame_id"], raw["frame_id"]) == ("camera", "camera") and jpeg["format"] == "jpg"  # camera_ros's word for it
    assert (raw["encoding"], raw["width"], raw["height"], raw["step"]) == ("bgr8", WIDTH, HEIGHT, WIDTH * 3)
    assert raw["bytes"] == WIDTH * HEIGHT * 3
    focal = HEIGHT / 2 / np.tan(np.radians(FOVY_DEG) / 2)  # a pinhole's, in pixels
    assert (info["width"], info["height"]) == (WIDTH, HEIGHT)
    assert info["k"] == pytest.approx([focal, 0, WIDTH / 2, 0, focal, HEIGHT / 2, 0, 0, 1])
    sent = Image.open(io.BytesIO(base64.b64decode(jpeg["data"])))
    assert sent.size == (WIDTH, HEIGHT)
    seen = {"jpeg": thumb(sent),
            "raw": np.frombuffer(base64.b64decode(raw["thumb"]), np.uint8).reshape(HEIGHT // 8, WIDTH // 8, 3)[..., ::-1]
            .astype(float)}
    for kind, picture in seen.items():
        # one of the world's pictures, as sent; mirrored, or with red and blue swapped, none of them
        off = {name: min(float(np.abs(turned - world).mean()) for world in drawn)
               for name, turned in (("as sent", picture), ("mirrored", picture[:, ::-1]),
                                    ("red and blue swapped", picture[..., ::-1]))}
        print(kind, off)
        assert off["as sent"] < NEAR and min(off["mirrored"], off["red and blue swapped"]) > 2 * NEAR, (kind, off)

    assert result is not None and "void" not in result, result
    plant = result["plant"]
    assert plant["gate"]["void"] is None and not plant["gate"]["scored"], plant["gate"]
    pictures = plant["pictures"]
    print("pictures", pictures, "camera", plant.get("camera"))
    assert pictures["failed"] == 0 and pictures["error"] is None and pictures["written"] >= len(drawn), pictures
    realtime = json.loads((folder / "robot" / "realtime.json").read_text(encoding="utf-8"))
    assert realtime["exits"] == {} and not realtime["refused"], (realtime["exits"], realtime["first_refusals"])


# ---------------------------------------------------------------- the reference, with the camera drawing

RUNS = 3  # of h1-go's first dev seed, one after another
CGROUP = Path("/sys/fs/cgroup")


def rendered_reference(case: str, seed: int, render: bool) -> dict:
    """In a stack's world container: the reference's result on one seed with the plant drawing the robot's camera
    (`render`), as an agent's episode does and a baseline's run does not (`result`), or its voids (`voids`), and what
    the world's container used: its CPU seconds a second of the episode's wall and its memory's peak (its cgroup's)."""
    import time

    from rtb.core.agents import Reference
    from rtb.core.runner import RunVoid, run_episode
    from rtb.core.world import REPO as HERE
    from rtb.engines import plant_factory
    from rtb.hosts.realtime import WORLD_OUT

    def cpu_s() -> float:
        return int((CGROUP / "cpu.stat").read_text().split("usage_usec ")[1].split()[0]) / 1e6

    body = case_for(HERE / case, "turtlebot3")
    plant = plant_factory(body, render=render)(record_dir=Path(WORLD_OUT))
    began = (time.monotonic(), cpu_s())
    result, voids = {}, []
    try:
        try:
            result = run_episode(plant, body, seed, Reference(), counted=True)
        except RunVoid as e:
            voids = e.voids
        finally:
            plant.save(Path(WORLD_OUT))
    finally:
        wall, cpu = time.monotonic() - began[0], cpu_s() - began[1]
        plant.close()
    return {"result": result, "voids": voids,
            "world": {"wall_s": round(wall, 1), "cpu_s_per_s": round(cpu / wall, 3),
                      "memory_peak_gb": round(int((CGROUP / "memory.peak").read_text()) / 2 ** 30, 2)}}


def reference_stack(out: Path, seed: int, render: bool = True) -> dict:
    """`rendered_reference` in a Burger's stack of its own, its camera drawn by its tree's renderer on its trial's
    device, as a trial's is (rtb/trial/stack.py, rtb/render/start.py): what it returned."""
    from rtb.trial.stack import Stack
    from rtb.hosts.realtime import lane
    from rtb.kits.wire import realtime

    out.mkdir(parents=True)
    call = [lane.PYTHON, *lane.calling(rendered_reference, ["cases/h1-go.yaml", seed, render])]
    if render:
        seal.prepare_camera(H1_GO, seed)
    stack = Stack(realtime("turtlebot3"), out, ["-c", "umask 000 && exec " + shlex.join(call)], world_entrypoint="sh",
                  renderers=int(render),
                  world_args=["-v", f"{REPO / 'tests'}:{lane.TESTS}:ro"])
    with stack:
        stack.wait_world(lane.TIMEOUT_S)
        said = stack.world_log()
    called = lane.take_called(out)
    assert called is not None, said[-3000:]
    return lane.as_counted(called)


def reference_rows(folder: Path, runs: int, *, at_once: int = 1, render: bool = True, seed: int = 0) -> list[dict]:
    """`runs` rounds of `at_once` stacks of h1-go's reference at a time: every run's row, void or counted."""
    rows = []
    for n in range(runs):
        with ThreadPoolExecutor(at_once) as pool:
            got = list(pool.map(lambda k: reference_stack(folder / f"run{n}-{k}", seed, render), range(at_once)))
        for k, (r, voids, world) in enumerate((g["result"], g["voids"], g["world"]) for g in got):
            plant = r.get("plant") or {}
            row = {"run": f"{n}-{k}", "void": [f"{v.get('failure')}: {v.get('why')}" for v in voids],
                   "success": r.get("success"), "time_s": r.get("time_to_success_s"), "world": world,
                   "pictures": plant.get("pictures"), "camera": plant.get("camera"), "result": r}
            print({k: v for k, v in row.items() if k != "result"}, flush=True)
            rows.append(row)
    return rows


@pytest.mark.manual  # slow real-time stacks: `rtb dev test --manual` alone runs it (rtb/testing/suite.py)
@pytest.mark.stack(lane="burger", robots=("turtlebot3",))
def test_h1_gos_reference_with_the_camera_drawing_takes_its_baselines_time(tmp_path):
    """The Burger's baselines are of runs that draw nothing (rtb/mujoco/plant.py), and an agent's episode draws its
    camera. With it drawing, h1-go's reference on its first dev seed still counts and takes the recorded time, within
    the kit's band (`compare`, as the suite holds every reference to its baseline): the site weighs nothing and the
    renderer starves nothing. Each picture went to the ring. A void run is printed and run again, never judged."""
    from rtb.testing.baselines import compare, path_for

    if not docker_cli.docker_ready():
        pytest.skip("Docker is not running")
    seal.build(once=os.environ.get("PYTEST_XDIST_TESTRUNUID"))
    seal.build("turtlebot3", once=os.environ.get("PYTEST_XDIST_TESTRUNUID"))
    counted, tries = [], 0
    while len(counted) < RUNS:
        assert tries < 2 * RUNS, f"{tries - len(counted)} of {tries} runs void"
        (row,) = reference_rows(tmp_path / f"try{tries}", 1)
        tries += 1
        if not row["void"]:
            counted.append(row)
    for row in counted:
        assert compare([row["result"]], path_for("h1-go", "turtlebot3")) == [], row["time_s"]
        pictures = row["pictures"]
        assert pictures["failed"] == 0 and pictures["written"] >= 0.8 * CAMERA_HZ * row["time_s"], pictures


def test_in_an_episode_a_picture_carries_its_steps_moment_on_the_machines_clock_however_late_it_is_drawn(tmp_path):
    """The kit's base turns the picture's time into the machine's monotonic clock with the episode's anchor, as the
    host waits for a step's moment (rtb/hosts/realtime/kit.py's `shown_ns`): a picture of 12.4 s drawn two seconds late
    says 12.4 s, and the report and the close are the base's too."""
    from types import SimpleNamespace

    from rtb.hosts.realtime.kit import Episode

    kit, _, _ = bound_kit(tmp_path)
    bound = kit.phase
    try:
        tap = kit.camera_config({"hz": 5})["tap"]
        assert kit.shown_ns(12.4) is None  # no episode, no moment
        power_on, anchor = time.monotonic_ns() - 30 * 10**9, 9 * 10**9  # the host's 0, and the episode's 0 on its clock
        kit.phase = Episode(SimpleNamespace(t0=power_on), anchor)
        assert kit.shown_ns(12.4) == power_on + anchor + 12_400_000_000
        tap(12.4, np.zeros((HEIGHT, WIDTH, 3), np.uint8), {})
        frames = ros_camera_feed.Frames(str(tmp_path / "camera" / "pictures"), WIDTH, HEIGHT)
        read = frames.next(power_on + anchor + 12_400_000_000)  # its sheet states no delay: there the instant it shows
        assert (read.t, read.shown) == (12.4, power_on + anchor + 12_400_000_000)
    finally:
        kit.phase = bound
        kit.close()
    assert isinstance(kit.pictures.phase, picture_ring.Closed)  # closed with the kit


def test_with_the_camera_switched_off_the_link_says_so_and_names_no_picture_to_take():
    from rtb.robots.turtlebot3 import wire as turtlebot3_wire

    on, off = about("turtlebot3", {}), about("turtlebot3", {"camera": False})
    assert on == turtlebot3_wire.ABOUT
    assert "switched off" in off and "640 x 480" not in off and "Take the compressed topic" not in off
    assert "/cmd_vel" in off and "ROS_DOMAIN_ID" in off and off.endswith("--spin-time 10`.")  # the rest, as it was
    assert "bgra8" in " ".join(tb.SHEET.notes)  # the stated deviation from camera.launch.py's default format
    assert "no RTB node is there but the camera's" in " ".join(tb.SHEET.notes)


def test_the_burger_pack_at_the_end_of_a_field_shift_and_under_forced_undervoltage(tmp_path):
    from rtb.core.case import Realism, load_case
    from rtb.mujoco.realism import RealismEngine

    kit, _, _ = bound_kit(tmp_path)
    try:
        for case_path in sorted((REPO / "suites/standard/cases").glob("task-1[67]-*.yaml")):
            case = load_case(case_path)
            engine = RealismEngine(case.realism, case, 0)
            for t in np.linspace(0, case.limit_s, 31):
                engine.before_control(t, {"robot": kit})
                kit._newest_physics()
                assert kit.pack.read()[0] == pytest.approx(12.0, abs=0.05)
            assert engine.report()["battery_remaining_pct"] is None
            assert kit.pack_v == pytest.approx(12.0)
        for sag in (0.0, 18.0):
            kit.set_supply(1.0)  # a fresh pack for each explicit override
            profile = Realism(profile="field", battery_sag_pct=sag)
            engine = RealismEngine(Realism.model_validate(profile.model_dump()), case, 0)
            engine.before_control(case.limit_s, {"robot": kit})
            assert kit.pack_v == pytest.approx(12 * (1 - sag / 100))
    finally:
        kit.close()


@pytest.mark.manual
@pytest.mark.stack(lane="burger", robots=("turtlebot3",))
@pytest.mark.parametrize("fault", [False, True])
def test_opencr_field_drive_and_deliberate_undervoltage_from_its_ros_client(tmp_path, fault):
    """Run the full profile in a short shift, through the real board and drive node."""
    import yaml

    if not docker_cli.docker_ready():
        pytest.skip("Docker is not running")
    run_id = os.environ.get("PYTEST_XDIST_TESTRUNUID")
    seal.build(once=run_id)
    seal.build("turtlebot3", once=run_id)
    case = tmp_path / "field.yaml"
    profile = {"profile": "field"}
    if fault:
        profile["battery_sag_pct"] = 25.0
    case.write_text(yaml.safe_dump({**yaml.safe_load(W01.read_bytes()), "realism": profile, "limit_s": 18}),
                    encoding="utf-8")
    client = """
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
    with seal.Trial(case, 0, tmp_path / "trial", robot="turtlebot3", camera=False, share=BUSY_CLIENT) as episode:
        ran = episode.run(["python", "-c", client], timeout_s=120, env={"ROS_DOMAIN_ID": str(tr.DOMAIN_ID)})
        result = episode.result(wait_s=60)
    assert result is not None, ran.stderr[-1500:]
    plant = result["plant"]
    readings = [json.loads(line[5:]) for line in ran.stdout.splitlines() if line.startswith("ODOM ")]
    assert readings, ran.stderr[-1500:]
    if fault:
        assert plant["pack_v"] < 11 and result["sim_time_s"] < 18
        assert plant["gate"]["void"]["failure"] == "devices_failed"
        assert "motor power" in plant["gate"]["void"]["why"]
    else:
        refuse_void(result)
        assert ran.returncode == 0 and "turtlebot3_node" not in plant["exits"]
        assert plant["pack_v"] == pytest.approx(12.0, abs=0.01)
        assert len(readings) > 100 and readings[-1][0] > 14
        assert 0.2 < np.linalg.norm(np.subtract(readings[-1][1:], readings[0][1:])) < 1.3
        assert np.max(np.linalg.norm(np.diff(np.array(readings)[:, 1:], axis=0), axis=1)) < 0.1
