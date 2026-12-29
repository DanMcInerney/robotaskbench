"""Short sealed trials with deterministic, credential-free clients. No simulator imports inside a box."""

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, wait
from itertools import pairwise
from pathlib import Path
from threading import Barrier

import pytest
import yaml

from rtb import record
from rtb.box.network import WayOut
from rtb.box.solver import Solver
from rtb.core.case import load_case
from rtb.core.voids import voids_of
from rtb.hosts import docker_cli, gpus
from rtb.hosts.realtime import evidence
from rtb.hosts.realtime.asks import CameraAsk
from rtb.trial import trial as seal
from rtb.trial.play import play


def _case(n):
    return next(Path("suites/standard/cases").glob(f"task-{n:02}-*.yaml"))


# Read the products as advertised in the solver prompt. In particular, ROS topics are local
# to the robot's network, without an extra entity-name prefix, even in a heterogeneous world.
CLIENT = r"""
import json, os, socket, subprocess, sys, time

def task(*args):
    return json.loads(subprocess.check_output(["rtb-task", *args]))

side = sys.argv[1]
host = os.environ["ROBOT_HOST"]
assert not task("status")["over"]
for key in ("from", "range_m"):
    forged = json.dumps({"op": "radio", "text": side, key: "other"})
    reply = subprocess.run(["rtb-task", forged], capture_output=True)
    assert reply.returncode == 1 and json.loads(reply.stdout)["ok"] is False
assert task("radio", side) == {"ok": True}
if side == "scout":
    from mavsdk import Mavsdk, Configuration, ComponentType
    from mavsdk.plugins.telemetry import Telemetry
    sdk = Mavsdk(Configuration.create_with_component_type(ComponentType.GROUND_STATION))
    sdk.add_any_connection("udpout://" + host + ":14550")
    drone = sdk.first_autopilot(5)
    assert drone is not None and drone.is_connected()
    telemetry = Telemetry(drone)
    telemetry.set_rate_position_velocity_ned(5.0)  # PX4 sends the drone's radio link little it isn't asked for
    deadline = time.monotonic() + 5
    while not telemetry.health().is_local_position_ok:
        assert time.monotonic() < deadline
        time.sleep(.1)
    assert not telemetry.health().is_global_position_ok
elif side == "carrier":
    import zmq
    sock = zmq.Context.instance().socket(zmq.PULL)
    sock.setsockopt(zmq.RCVTIMEO, 4000)
    sock.connect("tcp://" + host + ":5556")
    for _ in range(2):
        header, *frames = sock.recv_multipart()
        assert json.loads(header) and len(frames) == 2 and all(f.startswith(b"\xff\xd8") for f in frames)
elif side in ("eagle", "hawk"):
    # MAVLink v2 GCS heartbeat. Check the airborne device clock on its ATTITUDE messages.
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.settimeout(2)
    sock.connect((host, 14550))
    sock.send(bytes.fromhex("fd09000000ffbe0000000000000006080004033d48"))
    times = set()
    deadline = time.monotonic() + 5
    while len(times) < 3:
        assert time.monotonic() < deadline
        pkt = sock.recv(1024)
        if pkt[0] == 253 and int.from_bytes(pkt[7:10], "little") == 30:
            times.add(int.from_bytes(pkt[10:14], "little"))
    # The other robot runs ROS on domain zero. Its graph must stay on its own network.
    import rclpy
    rclpy.init()
    node = rclpy.create_node("isolated")
    deadline = time.monotonic() + 1.5
    while time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=.1)
        assert not any(t.startswith(("/camera/", "/utlidar/")) for t, _ in node.get_topic_names_and_types())
    node.destroy_node()
    rclpy.shutdown()
if side not in ("carrier", "eagle", "hawk"):
    if side == "sweeper":
        os.environ["ROS_DOMAIN_ID"] = "30"
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CompressedImage, Image, LaserScan, PointCloud2
    rclpy.init()
    node = rclpy.create_node("receive")
    channels = {}
    def listen(topic, kind):
        samples = channels[topic] = set()
        def capture(msg):
            stamp = msg.header.stamp
            if topic.endswith("/compressedDepth"):
                assert msg.format == "16UC1; compressedDepth png" and bytes(msg.data[12:16]) == b"\x89PNG"
            elif kind == CompressedImage:
                assert bytes(msg.data[:2]) == b"\xff\xd8"
            if kind == LaserScan:
                assert len(msg.ranges) > 30
            samples.add(stamp.sec * 10**9 + stamp.nanosec)
        node.create_subscription(kind, topic, capture, qos_profile_sensor_data)

    if side == "sweeper":
        listen("/scan", LaserScan)
    elif side == "scout":
        listen("/cam0/image_raw/compressed", CompressedImage)
    elif side in ("loader", "rover"):  # the G1's and the Hunter SE's RealSense, by its driver's own names
        listen("/camera/camera/color/image_raw", Image)
        if side == "loader":
            listen("/camera/camera/aligned_depth_to_color/image_raw", Image)
    elif side == "medic":  # the Go2's lidar, by Unitree's name for it
        listen("/utlidar/cloud", PointCloud2)
    else:
        listen("/camera/image_raw/compressed", CompressedImage)
    deadline = time.monotonic() + 10
    while len(set.intersection(*channels.values())) < 3:
        assert time.monotonic() < deadline, {k: len(v) for k, v in channels.items()}
        rclpy.spin_once(node, timeout_sec=.1)
    # Pieces of a broken datagram wait 30 s in the kernel's 4 MB for them. Once that is full, no picture comes.
    names, counts = (line.split() for line in open("/proc/net/snmp") if line.startswith("Ip:"))
    assert dict(zip(names, counts))["ReasmReqds"] == "0", "the robot's messages were cut into IP fragments"
    node.destroy_node()
    rclpy.shutdown()
time.sleep(.5)
messages = task("radio")["messages"]
if side in ("scout", "carrier", "medic", "hawk"):
    deadline = time.monotonic() + 3
    while not messages and time.monotonic() < deadline:
        time.sleep(.1)
        messages = task("radio")["messages"]
    assert len(messages) == 1, messages
for message in messages:
    assert message["from"] != side and message == {"from": message["text"], "text": message["text"]}
assert task("usage", "tokens_in=" + sys.argv[2])["ok"]
assert task("close")["ok"]
"""


@pytest.fixture(scope="module")
def images():
    if not docker_cli.docker_ready():
        pytest.skip("Docker is unavailable")
    seal.build()
    if gpus.chosen() == gpus.CPU:
        pytest.skip("needs a container GPU")


@pytest.mark.manual
@pytest.mark.stack
@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("number", [33, 34, 35, 36])
def test_official_team_reaches_every_native_interface(images, tmp_path, number, seed):
    spec = yaml.safe_load(_case(number).read_bytes())
    path = tmp_path / "short.yaml"
    path.write_text(yaml.safe_dump({**spec, "limit_s": 20}))
    usage = {r["id"]: i for i, r in enumerate(spec["roster"], 11)}
    solvers = {side: Solver(name=side, internet=False, command=["python", "-c", CLIENT, side, str(value)])
               for side, value in usage.items()}
    out = tmp_path / "team"
    record = play(path, seed, solvers, out)
    assert record["valid"], record["problems"]
    result = record["result"]
    assert result["clock"]["mode"] == "realtime" and not voids_of(result)
    assert result["score"]["value"] == 0 and result["success"] is False
    assert all(side["clock"] == result["clock"] for side in result["sides"].values())
    assert {s: r["cost"]["tokens_in"] for s, r in result["sides"].items()} == usage
    ready = json.loads((out / "world" / "ready.json").read_text())
    assert set(ready["tasks"]) == set(usage) and len(set(ready["tasks"].values())) == len(usage)
    rows = [json.loads(line) for line in (out / "world" / "poses.jsonl").read_bytes().splitlines()]
    end = rows.pop()
    assert end["over"] and end["lines"] == len(rows) > 1 and end["dropped"] == 0
    assert set(rows[0]["robots"]) == set(usage)
    stamps = [r["t"] for r in rows]
    assert 0 < stamps[0] <= .1 and 0 <= result["sim_time_s"] - stamps[-1] <= .1
    assert all(0 < b - a <= .101 for a, b in pairwise(stamps))
    assert result["radio"]["sent"] == 2
    for side in usage:
        prompt = (out / side / "solver" / "prompt.txt").read_text()
        assert f"only the robot named {side}." in prompt and "rtb-task radio" in prompt
        if side in ("scout", "eagle", "hawk"):
            assert "MAVLink" in prompt and "/gps/fix" not in prompt and "ROS 2 interface" not in prompt
        if side in (sees := {"medic": "rt/utlidar/cloud", "loader": "/camera/camera/aligned_depth_to_color/image_raw"}):
            assert sees[side] in prompt


# Each solver measures age on its own clock. The client sees native ROS packets
# only. The parent independently checks clock and camera evidence in the world record.
RGBD = r"""
import json, subprocess, sys, time
import numpy as np, rclpy
from sensor_msgs.msg import Image

# pictures carry the robot's own clock, as a real one's do
began = time.time() - json.loads(subprocess.check_output(["rtb-task", "status"]))["t"]

rclpy.init()
node = rclpy.create_node("rgbd_receiver")
rgb, depth = {}, {}
def listen(topic, samples):
    def capture(msg):
        stamp = msg.header.stamp
        ns = stamp.sec * 10**9 + stamp.nanosec
        assert not samples or ns > max(samples)
        samples[ns] = msg
    node.create_subscription(Image, topic, capture, 10)

listen("/camera/front/color/image_raw", rgb)
listen("/camera/front/aligned_depth_to_color/image_raw", depth)
until = int((began + int(sys.argv[1])) * 10**9)
deadline = time.monotonic() + 18
while time.monotonic() < deadline:
    rclpy.spin_once(node, timeout_sec=.1)
    shared = rgb.keys() & depth.keys()
    if len(shared) >= 3 and max(shared) >= until and max(shared) - min(shared) >= 10**9:
        stamps = sorted(shared)
        assert max(b - a for a, b in zip(stamps, stamps[1:])) < 2 * 10**9, stamps
        stamp = max(shared)
        age = time.time() - stamp / 10**9
        assert -.05 < age < 1, age
        assert (rgb[stamp].encoding, depth[stamp].encoding) == ("rgb8", "16UC1")
        frame = np.frombuffer(rgb[stamp].data, np.uint8).reshape(360, 640, 3)
        mm = np.frombuffer(depth[stamp].data, np.uint16).reshape(360, 640)
        assert frame.std() > 3 and mm.max() > 0
        print(json.dumps({"age": age, "frames": len(shared)}))
        break
else:
    raise AssertionError((len(rgb), len(depth), len(shared)))
"""

# A test-only wrapper runs in one world. Never stop the shared renderer, and never give
# the client a capability to fault it. First prove that both subscriptions were live.
STALL = """
import time
from pathlib import Path
from rtb.render.camera import Camera
from rtb.trial.world import main
draw = Camera._draw
def stalled(self, link, ticket):
    if Path("/out/stall").exists():
        time.sleep(.35)
        raise TimeoutError("injected camera readback timeout")
    if Path("/out/slow").exists():
        time.sleep(.18)
    return draw(self, link, ticket)
Camera._draw = stalled
raise SystemExit(main())
"""


def _start_together(monkeypatch, trials):
    """Have the clocks of so many trials start together: a robot whose boot is over runs on until all of theirs are."""
    together, start = Barrier(trials), seal.Trial._start_box

    def meet(trial, side):
        trial.line.up()  # else the keeper may hold the other's boot back until this one is ready
        together.wait(timeout=240)  # the other may wait for room on the machine
        start(trial, side)

    monkeypatch.setattr(seal.Trial, "_start_box", meet)


def _qualify(path, folder, *, beside=False, fault=None):
    board = fault == "devices_failed"
    role = "turtlebot3" if board else "franka_fr3"
    with seal.Trial(path, 0, folder, robot=role, linger_s=.5, camera=False if board else None,
                    way_out=WayOut(internet=False)) as trial:
        trial.box()
        trial.start_clock()
        start = time.monotonic()
        if board:
            trial.run(["rtb-task", "status"]).check_returncode()
        else:
            if fault is None and beside:
                # Losing the client must not stop the physical clock. Reconnect in the same box.
                lost = trial.run(["sh", "-ec", "rtb-task status && sleep .3 && exit 17"])
                assert lost.returncode == 17
                assert json.loads(trial.run(["rtb-task", "status"]).stdout)["t"] > json.loads(lost.stdout)["t"]
            client = trial.run(["python", "-c", RGBD, "2" if fault else "15"], timeout_s=21)
            assert client.returncode == 0, (client.stdout, client.stderr[-1200:], voids_of(trial.result(5) or {}))
            print(folder.name, client.stdout.strip())
            if fault in ("camera_failed", "camera_late"):
                (folder / ("stall" if fault == "camera_failed" else "slow")).touch()
        result = trial.result(35)
        end = time.monotonic()
    assert result and result["clock"]["mode"] == "realtime"
    failures = [v["failure"] for v in voids_of(result)]
    print(folder.name, result["clock"]["rtf"], result["clock"]["max_lag_s"], failures)
    if fault:
        assert fault in failures and result["sim_time_s"] < result["limit_s"], failures
        if board:
            assert "motor power" in result["plant"]["gate"]["void"]["why"]
        elif fault == "camera_late":
            camera = result["plant"]["camera"]
            miss = next(t for t, _, frames, *_ in camera["seconds"][:-1] if frames < 12)  # of 15
            assert not camera.get("error") and miss >= 2
            assert miss + 1 <= result["sim_time_s"] < miss + 1.3
        else:
            assert "injected camera" in result["plant"]["camera"]["error"]
    else:
        assert not failures, failures
        assert result["sim_time_s"] >= result["limit_s"] and result["plant"]["camera"]["frames"] >= 225
        assert not result["clock"]["lag_flagged"] and .95 <= result["clock"]["rtf"] <= 1.05
        assert result["score"]["value"] == 0 and not result["success"]
    return start, end


@pytest.mark.manual
@pytest.mark.stack
@pytest.mark.parametrize("fault", [None, "camera_failed", "devices_failed"])
def test_sealed_clients_overlap_and_a_fault_in_one_leaves_the_other_whole(images, tmp_path, monkeypatch, fault):
    """RTB_QUALIFY_WORLDS of them, or two of which one fails. Serial execution is not evidence of isolation."""
    seal.build("franka_fr3")
    camera = tmp_path / "rgbd.yaml"
    first = load_case(_case(5)).legs()[0].model_copy(update={"limit_s": 17., "part": None})
    camera.write_text(first.model_dump_json(exclude_none=True, exclude={"part"}))
    paths = [camera] * (2 if fault else int(os.environ.get("RTB_QUALIFY_WORLDS", "2")))
    if fault == "devices_failed":
        seal.build("turtlebot3")
        paths[-1] = tmp_path / "drive.yaml"
        spec = yaml.safe_load(Path("tests/fixtures/w01.yaml").read_bytes())
        paths[-1].write_text(yaml.safe_dump({**spec, "realism": {"profile": "field", "battery_sag_pct": 25}, "limit_s": 18}))
    elif fault == "camera_failed":
        monkeypatch.setattr(seal, "WORLD_MAIN", ["-c", STALL])
    _start_together(monkeypatch, len(paths))
    last = len(paths) - 1
    with ThreadPoolExecutor(len(paths)) as pool:
        windows = list(pool.map(lambda i: _qualify(paths[i], tmp_path / str(i), beside=True,
                                                   fault=fault if i == last else None), range(len(paths))))
    assert min(end for _, end in windows) - max(start for start, _ in windows) > (1 if fault else 10), "no overlap"


@pytest.mark.manual
@pytest.mark.stack
def test_sealed_rgbd_ends_at_first_rate_miss(images, tmp_path, monkeypatch):
    """The world must finish and deliver the timing void while the camera still works."""
    from rtb.keeper.target import What

    seal.build("franka_fr3")
    # The machine's keeper would take the injected delay for its own, and admit fewer trials from then on.
    monkeypatch.setattr(seal.evidence, "completion", lambda verdict, what: (What.OTHER, None))
    monkeypatch.setattr(seal, "WORLD_MAIN", ["-c", STALL])
    _qualify(_case(5), tmp_path / "slow", fault="camera_late")


@pytest.mark.manual
@pytest.mark.stack
@pytest.mark.parametrize("live, seed, joins", [(25, 1, (16, 5)), (4, 0, (4, 10))], ids=["depot", "rgbd"])
def test_sealed_camera_survives_cold_joins(images, tmp_path, monkeypatch, live, seed, joins):
    """Keep the depot live across first Place use, or a B601 across another seed and a new RGB-D model."""
    from contextlib import closing
    from uuid import uuid4

    from rtb.mujoco.plant import MujocoPlant
    from rtb.render import start, wire

    # Always start cold, without stopping the renderer of any other trial. This one ends by itself once nobody draws on
    # the machine: as a renderer ends, every other trial there waits, and may be void.
    name = f"rtb-render-cold-{uuid4().hex[:12]}"
    monkeypatch.setattr(start, "ident", lambda: name)
    path = tmp_path / "live.yaml"
    case = load_case(_case(live)).legs()[0].model_copy(update={"limit_s": 18., "part": None})
    seal.build(robot=case.robot.name)
    path.write_text(case.model_dump_json(exclude_none=True, exclude={"part"}))
    with seal.Trial(path, seed, tmp_path / "live", robot=case.robot.name, way_out=WayOut(internet=False)) as trial:
        device = trial.line.device
        assert device and device.startswith("gpu:")
        monkeypatch.setenv(wire.SOCKET, str(start.socket_path(device)))
        trial.box()
        trial.start_clock()
        trial.run(["rtb-task", "status"]).check_returncode()
        for number in joins:
            with closing(MujocoPlant(render=True, direct_dev=True)) as plant:
                plant.build(load_case(_case(number)).legs()[0], 1)
                eye = plant.eyes["robot"]
                assert "Filament" in eye.report()["gl"]
                if number in (4, 5, 10):
                    assert eye.ready(float("inf"))["depth"]["data"]
                until = time.monotonic() + 5  # it counts its cameras once a second: the last one may still be in
                while (now := start.status(device))["open"] != 2 and time.monotonic() < until:
                    time.sleep(.1)
                assert now["open"] == 2 and len(now["worlds"]) == 1 + (number != live), now  # seeds share a world
        assert not json.loads(trial.run(["rtb-task", "status"]).stdout)["over"]
        result = trial.result(35)
    assert result and result["clock"]["mode"] == "realtime"
    assert result["sim_time_s"] >= 18 and not voids_of(result), voids_of(result)
    camera = result["plant"]["camera"]
    # Cap stalls at three frame periods, including those of a camera faster than 10 Hz.
    hz = 30 if live == 25 else 10
    assert camera["hz"] == hz and camera["slowest"]["latency_ms"] < 3000 / hz, camera


def _camera_row(record):
    """A separate count of every missed second, checking its first against the actual scorer."""
    from rtb.core.voids import CAMERA_SHARE, camera_late

    result = record.get("result") or {}
    clock = result.get("clock") or {}
    camera = (result.get("plant") or {}).get("camera") or {}
    drawn = {second: n for second, _, n, *_ in camera.get("seconds", [])}
    end = max(drawn, default=0)
    if camera.get("error") and camera.get("error_t") is not None:
        end = min(end, int(camera["error_t"]))
    need = int(CAMERA_SHARE * camera.get("hz", 0))
    missed = [t for t in range(end) if drawn.get(t, 0) < need]
    assert (camera_late(camera) or {}).get("t_s") == next(iter(missed), None)
    return {"valid": record["valid"], "problems": record["problems"], "robot": record["robot"],
            "mode": clock.get("mode"), "rtf": clock.get("rtf"), "device": camera.get("device"),
            "hz": camera.get("hz"), "latency_ms_p95": camera.get("latency_ms_p95"), "slowest": camera.get("slowest"),
            "error_stage": camera.get("error_stage"), "draw_s_per_s": evidence.drawing_s(camera),
            "whole_s": end, "missed_s": len(missed), "first_missed_t": next(iter(missed), None)}


def test_release_counter_handles_gaps_and_a_midstream_disconnect():
    camera = {"hz": 10, "seconds": [[0, 10, 8, 12], [2, 6, 6, 200], [3, 2, 1, 400], [4, 0, 0, 0]],
              "error": "renderer closed", "error_t": 3.1}
    row = _camera_row({"valid": False, "robot": "stand-in", "problems": [], "result": {"plant": {"camera": camera}}})
    assert (row["whole_s"], row["missed_s"], row["first_missed_t"]) == (3, 2, 1)


@pytest.mark.manual
@pytest.mark.stack
def test_mixed_camera_release(tmp_path):
    """On an otherwise idle Linux host. Run this node alone with -s to retain the machine-hour report.

    Two Place loads, one native controller and one imported vehicle. Keep the production camera settings, wall
    clock, scoring and keeper. The exact pair runs serially and then together.
    """
    from rtb.hosts.machine import host
    from rtb.keeper.measuring import Probe
    from rtb.render.health import gpu_state

    if not host().linux:
        pytest.skip("release measurements use Linux host CPU and memory counters")
    cases = [(Path(case), robot) for case, robot in (
        ("suites/standard/cases/task-02-kitchen-drawer-rack.yaml", "so101"),
        ("tests/fixtures/robots/custom_rover/parking.yaml", "tests/fixtures/robots/custom_rover"))]
    devices = [g for g in gpus.candidates() if g.smi is not None and g.memory_gb is not None]
    probe = Probe()

    def wave(name, workers, limit_s):
        root = tmp_path / name
        busy0, total0 = probe.cpu_times()
        peak_ram, peak_vram = 0., {}
        start = time.monotonic()
        with ThreadPoolExecutor(max_workers=workers) as jobs:
            runs = [jobs.submit(play, path, 0, "idle", root / robot, robot=robot, camera=True, limit_s=limit_s)
                    for path, robot in cases]
            while wait(runs, timeout=1).not_done:
                ram, free = probe.memory_gb()
                peak_ram = max(peak_ram, ram - free)
                for gpu in devices:
                    state = gpu_state(gpu.smi)
                    if state:
                        peak_vram[gpu.device] = max(peak_vram.get(gpu.device, 0), state["used_mb"])
        elapsed = time.monotonic() - start
        busy, total = probe.cpu_times()
        rows = [_camera_row(run.result()) for run in runs]
        ready = [(record.world(root / robot) / seal.READY).stat().st_mtime for _, robot in cases]
        done = [(record.world(root / robot) / seal.RESULT).stat().st_mtime for _, robot in cases]
        return {"rows": rows, "wall_s": elapsed, "ready_overlap_s": max(0., min(done) - max(ready)),
                "valid_per_machine_hour": 3600 * sum(r["valid"] for r in rows) / elapsed,
                "host_cpu_pct": 100 * (busy - busy0) / (total - total0),
                "peak_host_ram_gib": peak_ram, "peak_dedicated_vram_mib": peak_vram or None}

    report = {"serial": wave("serial", 1, 8.), "mixed": wave("mixed", 2, 25.)}  # one may boot long after the other
    text = json.dumps(report, indent=2)
    print(text)
    (tmp_path / "release.json").write_text(text)
    for sample in report.values():
        for row, (path, _) in zip(sample["rows"], cases, strict=True):
            assert row["valid"] and row["mode"] == "realtime" and row["draw_s_per_s"], row
            assert row["hz"] == CameraAsk.of(load_case(path)).hz, row
            assert row["whole_s"] >= 6 and not row["missed_s"], row
    assert report["mixed"]["ready_overlap_s"] >= 1, "No full second of overlap. Mixed load remains unverified."


def test_release_plan_and_controls(tmp_path):
    from rtb.bench.bench import plan
    from rtb.box.task import first_task
    from rtb.testing.qualification import CLIENTS, controls, keeps_a_few, official, products

    suite = plan(official("standard"))
    assert len(suite) == 80 and sum(len(t.players) for t in suite) == 88
    assert {(t.case, t.seed) for t in suite} == {(t.case, seed) for t in suite for seed in (0, 1)}
    assert all(not t.na and not t.worker_limitation for t in suite)
    assert {s.robot.name for t in suite for s in load_case(t.case).sides()} == CLIENTS.keys()
    drive, idle, race = plan(controls(tmp_path))
    assert load_case(drive.case).success == load_case(idle.case).success
    assert drive.scripted == idle.scripted == ("lekiwi",)
    assert race.case == "cases/versus/sv-race.yaml" and dict(race.players) == {"a": "solver", "b": "solver"}
    # The client knows its robot by its brief's first line, whatever a brief comes to say. It asked for words of its own
    # until 26 December 2026, when a better brief had it take a drone for a ROS robot.
    for seat in [s for t in [*suite, drive, idle, race] for s in load_case(t.case).sides()]:
        first = first_task(seat).splitlines()[0]
        assert [kit for product, kit in products().items() if product in first] == [seat.robot.name], first
    assert {robot for robot in CLIENTS if keeps_a_few(robot)} == {"aloha", "microduck"}  # asked of the X500 too, no kit


def test_a_part_of_the_suite_measures_copies_of_it_and_is_never_the_suite():
    from rtb.bench.bench import plan
    from rtb.testing.qualification import official

    whole, copies, twice = official("standard"), official("standard", (6, 19), 3), official("standard", (), 2)
    assert [(Path(t.case).name[:7], t.seed, t.repeat) for t in plan(copies)] == [
        (f"task-{n}", seed, repeat) for n in ("06", "19") for seed in (0, 1) for repeat in range(3)]
    assert len(plan(twice)) == 2 * len(plan(whole)) and len({whole.hash, copies.hash, twice.hash}) == 3
    with pytest.raises(ValueError, match=r"no mission \[41\]"):
        official("standard", (41,))


def test_admission_counts_the_seconds_a_trial_waited_while_fewer_than_the_cap_ran():
    from rtb.testing.qualification import admission

    def second(states, held_back=(), cpu=50.0):
        return dict(cpu_pct=cpu, gpu=dict(util=20.0), keeper=dict(states=states, share=0.5, frame_share=0.1,
                                                                  held_back=dict(held_back)))

    draws = [("a", "the a cameras would draw for 0.81 s of each second"), ("b", "it needs 3.1 GB, and 2 GB is free")]
    again = [("a", "the a cameras would draw for 0.92 s of each second")]
    said = admission([dict(cpu_pct=99.0, gpu=dict(util=99.0), keeper=None),  # before the run had a keeper
                      second({"Booting": 1, "Up": 1}, draws), second({"Up": 2}, again), second({"Up": 1}),
                      second({"Up": 3}, again), second({"Ended": 1, "Up": 1, "Waiting": 2}, cpu=90.0)], cap=3)
    assert said["seconds"] == 5 and said["held_most"] == 3 and said["held_mean"] == 2.0
    assert said["cpu_pct_mean"] == 58.0 and said["gpu_pct_mean"] == 20.0
    assert said["short_s"] == 2, "neither the full second nor the ones in which nothing was held back"
    assert said["short_why"] == {"the a cameras would draw for N s of each second": 2,
                                 "it needs N GB, and N GB is free": 1}
    assert admission([dict(cpu_pct=1.0, gpu=dict(util=0.0), keeper=None)], cap=3) is None


def test_a_trial_is_as_late_as_its_latest_clock():
    from rtb.testing.qualification import lateness

    robot = {"plant": {"gate": {"worst": {"lag_ms": 31.5}}}}
    assert lateness({"clock": {"max_lag_s": 0.012}, **robot}) == 31.5
    assert lateness({"clock": {"max_lag_s": 0.04}, "sides": {"a": robot, "b": {"plant": {"gate": None}}}}) == 40.0
    assert lateness({"clock": {"max_lag_s": 0.0}, "plant": {"physics": {}}}) == 0.0


def test_release_rejects_changed_content_even_with_a_matching_local_manifest(tmp_path, monkeypatch):
    import shutil

    from rtb.testing import qualification

    # the bench file and its trial counts stay as they were
    root = shutil.copytree("suites/standard", tmp_path / "standard")
    world = root / "worlds" / "maritime_deck.yaml"
    with world.open("a") as stream:
        stream.write("\n# local revision\n")
    monkeypatch.setattr(qualification, "resolve_suite_bench", lambda _: root / "standard.yaml")
    with pytest.raises(ValueError, match="review changed suite content"):
        qualification.official("standard")


def test_long_chains_need_a_late_acknowledged_claim_on_every_assignment():
    from rtb.testing.qualification import check_long_chain

    first = dict(given_t=0, limit_s=100, ended_t=97, success_basis="claim")
    last = dict(given_t=100, limit_s=40, ended_t=137, success_basis="claim")
    check_long_chain([100, 40], [first, last])
    for tasks in (None, [first], [first, dict(last, ended_t=130)], [dict(first, ended_t=20), last],
                  [first, dict(last, ended_t=141)], [first, dict(last, success_basis="limit")],
                  [first, dict(last, limit_s=39)]):
        with pytest.raises(ValueError):
            check_long_chain([100, 40], tasks)


def test_incomplete_replay_cannot_qualify(tmp_path):
    from rtb.testing.qualification import replay

    for name in ("scene.json", "geometry.npz", "physics.bin", "keyframes.mjstate"):
        (tmp_path / name).write_bytes(b"x")
    (tmp_path / "trace.jsonl").write_text('{"pos": {}}\n')
    poses = tmp_path / "poses.jsonl"
    poses.write_text('{"t": 0.05, "bodies": [[1]]}\n{"over": true, "lines": 1, "dropped": 0}\n')
    with pytest.raises(ValueError, match="gap"):
        replay(tmp_path, 10)


@pytest.mark.manual
@pytest.mark.stack
def test_coding_agents_finish_accounting_after_both_boxes_close(images, tmp_path):
    """A solver can finish after its task socket disappears. Each side still owns only its own totals."""
    from rtb.bench.report import measured_usd
    from rtb.box.presets import CLAUDE_CODE_SCRIPT

    fake = r"""
    claude() {
        rtb-task close >/dev/null || return 1
        for i in $(seq 1 100); do
            if ! rtb-task status >/dev/null 2>&1; then
                echo "$EVENT"
                return 0
            fi
            sleep .1
        done
        return 1
    }
    """
    prices = {"a": .01, "b": .02}
    solvers = {side: Solver(name=side, internet=False, command=["sh", "-c", fake + CLAUDE_CODE_SCRIPT],
                            env={"EVENT": json.dumps({"type": "result", "total_cost_usd": usd})})
               for side, usd in prices.items()}
    record = play(Path("cases/versus/sv-race.yaml"), 1, solvers, tmp_path)
    world = json.loads((tmp_path / "world" / "result.json").read_bytes())
    saved = json.loads((tmp_path / "result.json").read_bytes())
    assert record["valid"] and record["result"]["outcome"] == world["outcome"] == "draw"
    for side, usd in prices.items():
        assert record["sides"][side]["agent_exit"] == 0 and world["sides"][side]["cost"]["usd"] is None
        assert saved["result"]["sides"][side]["cost"]["usd"] == usd
    assert measured_usd(record) == measured_usd(saved) == .03
