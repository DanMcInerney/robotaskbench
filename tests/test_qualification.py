"""Short sealed trials with deterministic, credential-free clients. No simulator imports inside a box."""

import json
import time
from concurrent.futures import ThreadPoolExecutor, wait
from itertools import pairwise
from pathlib import Path
from threading import Barrier

import pytest
import yaml

from rtb.box.network import WayOut
from rtb.box.solver import Solver
from rtb.core.case import load_case
from rtb.core.voids import voids_of
from rtb.hosts import docker_cli
from rtb.testing.suite import qualification_loads
from rtb.trial import slot
from rtb.trial import trial as seal
from rtb.trial.play import play_match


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
        assert not any(t.startswith("/camera/") for t, _ in node.get_topic_names_and_types())
    node.destroy_node()
    rclpy.shutdown()
else:
    if side == "sweeper":
        os.environ["ROS_DOMAIN_ID"] = "30"
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CompressedImage, LaserScan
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
    else:
        listen("/camera/image_raw/compressed", CompressedImage)
        if side in ("loader", "medic"):
            listen("/camera/depth/image_raw/compressedDepth", CompressedImage)
    deadline = time.monotonic() + 10
    while len(set.intersection(*channels.values())) < 3:
        assert time.monotonic() < deadline, {k: len(v) for k, v in channels.items()}
        rclpy.spin_once(node, timeout_sec=.1)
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
    if not seal.gpu_ready():
        pytest.skip("needs a container GPU")


@pytest.mark.manual
@pytest.mark.stack(lane="seal", robots=("lekiwi", "turtlebot3"))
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
    record = play_match(path, seed, solvers, out)
    assert record["valid"], record["problems"]
    result = record["result"]
    assert result["clock"]["mode"] == "realtime" and not voids_of(result)
    assert result["score"]["value"] == 0 and result["success"] is False
    assert all(side["clock"] == result["clock"] for side in result["sides"].values())
    assert {s: r["cost"]["tokens_in"] for s, r in result["sides"].items()} == usage
    ready = json.loads((out / "world" / "ready.json").read_text())
    for key in ("tasks", "ready"):
        assert set(ready[key]) == set(usage) and len(set(ready[key].values())) == len(usage)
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
        if side in ("medic", "loader"):
            assert "/camera/depth/image_raw/compressedDepth" in prompt


# Each solver measures age on the trial's own clock. The client sees native ROS packets
# only. The parent independently checks clock and camera evidence in the world record.
RGBD = r"""
import json, subprocess, sys, time
import cv2, numpy as np, rclpy
from sensor_msgs.msg import CompressedImage
from rclpy.qos import qos_profile_sensor_data

def now():
    return json.loads(subprocess.check_output(["rtb-task", "status"]))["t"]

rclpy.init()
node = rclpy.create_node("rgbd_receiver")
rgb, depth = {}, {}
def listen(topic, kind, samples):
    def capture(msg):
        stamp = msg.header.stamp
        ns = stamp.sec * 10**9 + stamp.nanosec
        assert not samples or ns > max(samples)
        samples[ns] = msg
    node.create_subscription(kind, topic, capture, qos_profile_sensor_data)

listen("/camera/image_raw/compressed", CompressedImage, rgb)
listen("/camera/depth/image_raw/compressedDepth", CompressedImage, depth)
until = int(sys.argv[1]) * 10**9
deadline = time.monotonic() + 18
while time.monotonic() < deadline:
    rclpy.spin_once(node, timeout_sec=.1)
    shared = rgb.keys() & depth.keys()
    if len(shared) >= 3 and max(shared) >= until and max(shared) - min(shared) >= 10**9:
        stamps = sorted(shared)
        assert max(b - a for a, b in zip(stamps, stamps[1:])) < 2 * 10**9, stamps
        stamp = max(shared)
        age = now() - stamp / 10**9
        assert -.05 < age < 1, age
        frame = cv2.imdecode(np.frombuffer(rgb[stamp].data, np.uint8), cv2.IMREAD_COLOR)
        msg = depth[stamp]
        assert msg.format == "16UC1; compressedDepth png"
        mm = cv2.imdecode(np.frombuffer(msg.data, np.uint8, offset=12), cv2.IMREAD_UNCHANGED)
        assert frame.shape[:2] == mm.shape == (480, 640) and frame.std() > 3
        assert mm.dtype == np.uint16 and mm.max() > 0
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
from rtb.render.camera import CameraStream
from rtb.trial.world import main
draw = CameraStream._draw
def stalled(self, render, req, ticket):
    if Path("/out/stall").exists():
        time.sleep(.35)
        raise TimeoutError("injected camera readback timeout")
    if Path("/out/slow").exists():
        time.sleep(.18)
    return draw(self, render, req, ticket)
CameraStream._draw = stalled
raise SystemExit(main())
"""


def _qualify(path, folder, *, barrier=None, fault=None):
    board = fault == "devices_failed"
    role = "turtlebot3" if board else "franka_panda"
    with seal.Trial(path, 0, folder, robot=role, linger_s=.5, camera=False if board else None,
                    way_out=WayOut(internet=False)) as trial:
        trial.box()
        if barrier is not None:
            barrier.wait(timeout=60)
        trial.start_clock()
        start = time.monotonic()
        if board:
            trial.run(["rtb-task", "status"]).check_returncode()
        else:
            if fault is None and barrier is not None:
                # Losing the client must not stop the physical clock. Reconnect in the same box.
                lost = trial.run(["sh", "-ec", "rtb-task status && sleep .3 && exit 17"])
                assert lost.returncode == 17
                assert json.loads(trial.run(["rtb-task", "status"]).stdout)["t"] > json.loads(lost.stdout)["t"]
            client = trial.run(["python", "-c", RGBD, "2" if fault else "15"], timeout_s=21)
            assert client.returncode == 0, (client.stdout, client.stderr[-1200:])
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
            miss = next(t for t, _, frames, *_ in camera["seconds"][:-1] if frames < 8)
            assert not camera.get("error") and miss >= 2
            assert miss + 1 <= result["sim_time_s"] < miss + 1.3
        else:
            assert "injected camera" in result["plant"]["camera"]["error"]
    else:
        assert not failures, failures
        assert result["sim_time_s"] >= result["limit_s"] and result["plant"]["camera"]["frames"] >= 150
        assert not result["clock"]["lag_flagged"] and .95 <= result["clock"]["rtf"] <= 1.05
        assert result["score"]["value"] == 0 and not result["success"]
    return start, end


@pytest.mark.manual
@pytest.mark.stack(lane="seal", robots=("turtlebot3",))
def test_sealed_clients_under_load_and_isolated_faults(images, tmp_path, monkeypatch):
    """Baseline, then real overlapping trials. Serial execution is not evidence of isolation."""
    seal.build("turtlebot3")
    camera = tmp_path / "rgbd.yaml"
    first = load_case(_case(5)).legs()[0].model_copy(update={"limit_s": 17., "part": None})
    camera.write_text(first.model_dump_json(exclude_none=True, exclude={"part"}))
    drive = tmp_path / "drive.yaml"
    spec = yaml.safe_load(Path("tests/fixtures/w01.yaml").read_bytes())
    drive.write_text(yaml.safe_dump({**spec, "realism": {"profile": "field", "battery_sag_pct": 25}, "limit_s": 18}))
    _qualify(camera, tmp_path / "single")
    # Increase the load only after the previous level has met the real-time and sensor contracts.
    for count in qualification_loads():
        together = Barrier(count)
        with ThreadPoolExecutor(count) as pool:
            windows = list(pool.map(lambda i: _qualify(camera, tmp_path / f"load-{count}-{i}", barrier=together),
                                    range(count)))
        assert min(end for _, end in windows) - max(start for start, _ in windows) > 10

    for fault in ("camera_failed", "devices_failed"):
        with monkeypatch.context() as patch, ThreadPoolExecutor(2) as pool:
            if fault == "camera_failed":
                patch.setattr(seal, "WORLD_MAIN", ["-c", STALL])
            together = Barrier(2)
            one = pool.submit(_qualify, camera, tmp_path / (fault + "-peer"), barrier=together)
            other = drive if fault == "devices_failed" else camera
            two = pool.submit(_qualify, other, tmp_path / fault, barrier=together, fault=fault)
            (a, b), (c, d) = one.result(), two.result()
            assert min(b, d) - max(a, c) > 1, "no sustained overlap"


@pytest.mark.manual
@pytest.mark.stack(lane="seal", robots=())
def test_sealed_rgbd_ends_at_first_rate_miss(images, tmp_path, monkeypatch):
    """The world must finish and deliver the timing void while the camera still works."""
    from dataclasses import replace

    # Keep injected delays out of the machine's production camera history.
    ask = seal.Trial.ask
    monkeypatch.setattr(seal.Trial, "ask", lambda trial: replace(ask(trial), kind="test slow RGB-D camera"))
    monkeypatch.setattr(seal, "WORLD_MAIN", ["-c", STALL])
    _qualify(_case(5), tmp_path / "slow", fault="camera_late")


@pytest.mark.manual
@pytest.mark.stack(lane="seal", robots=("b601",))
@pytest.mark.parametrize("live, seed, joins", [(25, 1, (16, 5)), (4, 0, (4, 10))], ids=["depot", "rgbd"])
def test_sealed_camera_survives_cold_joins(images, tmp_path, monkeypatch, live, seed, joins):
    """Keep the depot live across first Place use, or a B601 across another seed and a new RGB-D model."""
    from contextlib import closing
    from uuid import uuid4

    from rtb.mujoco.plant import MujocoPlant
    from rtb.render import start, wire

    # Always start cold, without stopping the renderer of any other trial.
    name = f"rtb-render-cold-{uuid4().hex[:12]}"
    monkeypatch.setattr(start, "ident", lambda: name)
    path = tmp_path / "live.yaml"
    case = load_case(_case(live)).legs()[0].model_copy(update={"limit_s": 18., "part": None})
    seal.build(robot=case.robot.name)
    path.write_text(case.model_dump_json(exclude_none=True, exclude={"part"}))
    device = None
    try:
        with seal.Trial(path, seed, tmp_path / "live", robot=case.robot.name, way_out=WayOut(internet=False)) as trial:
            device = trial.line.device
            assert device and device.startswith("gpu:")
            monkeypatch.setenv(wire.SOCKET, str(start.socket_path(device)))
            trial.box()
            trial.start_clock()
            trial.run(["rtb-task", "status"]).check_returncode()
            # A host build and a sealed build can have different textures. Check seed reuse
            # within the host build independently of the sealed camera's resource key.
            keys = {s["key"] for s in start.status(device)["place_scenes"]}
            for number in joins:
                with closing(MujocoPlant(render=True, direct_dev=True)) as plant:
                    plant.build(load_case(_case(number)).legs()[0], 1)
                    eye = plant.eyes["robot"]
                    assert "Filament" in eye.report()["gl"]
                    if number in (4, 5, 10):
                        assert eye.ready(float("inf"))["depth"]["data"]
                    key = eye.camera._remote_key[:16]
                    if number != live:
                        assert key not in keys
                    keys.add(key)
                    assert {s["key"] for s in start.status(device)["place_scenes"]} == keys
                    if live == number:
                        with closing(MujocoPlant(render=True, direct_dev=True)) as other:
                            other.build(load_case(_case(number)).legs()[0], 0)
                            assert other.eyes["robot"].camera._remote_key[:16] == key
                            shared = next(s for s in start.status(device)["place_scenes"] if s["key"] == key)
                            assert shared["parts"] >= 2
            assert not json.loads(trial.run(["rtb-task", "status"]).stdout)["over"]
            result = trial.result(35)
        assert result and result["clock"]["mode"] == "realtime"
        assert result["sim_time_s"] >= 18 and not voids_of(result), voids_of(result)
        camera = result["plant"]["camera"]
        # Cap stalls at three frame periods, including the DEXI's faster 15 Hz camera.
        hz = 15 if live == 25 else 10
        assert camera["hz"] == hz and camera["slowest"]["latency_ms"] < 3000 / hz, camera
    finally:
        if device:
            start.stop(device)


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
            "error_stage": camera.get("error_stage"), "draw_s_per_s": slot.evidence.drawing_s(camera),
            "whole_s": end, "missed_s": len(missed), "first_missed_t": next(iter(missed), None)}


def test_release_counter_handles_gaps_and_a_midstream_disconnect():
    camera = {"hz": 10, "seconds": [[0, 10, 8, 12], [2, 6, 6, 200], [3, 2, 1, 400], [4, 0, 0, 0]],
              "error": "renderer closed", "error_t": 3.1}
    row = _camera_row({"valid": False, "robot": "stand-in", "problems": [], "result": {"plant": {"camera": camera}}})
    assert (row["whole_s"], row["missed_s"], row["first_missed_t"]) == (3, 2, 1)


@pytest.mark.manual
@pytest.mark.stack(lane="stack", robots=("so101",))
def test_mixed_camera_release(tmp_path):
    """On an otherwise idle Linux host. Run this node alone with -s to retain the machine-hour report.

    Two Place loads, one native controller and one imported vehicle. Keep the production camera settings, wall
    clock, scoring and keeper. Cold runs prime both slots. Repeat the exact pair serially and together.
    """
    from rtb.hosts.machine import host
    from rtb.keeper.measuring import Probe
    from rtb.render.health import gpu_state

    if not host().linux:
        pytest.skip("release measurements use Linux host CPU and memory counters")
    cases = [(Path("suites/standard/cases") / f"{case}.yaml", robot) for case, robot in (
        ("task-02-kitchen-drawer-rack", "so101"), ("task-14-lot-ackermann-parking", "delivery_rover"))]
    devices = [g for g in slot.gpus.candidates() if g.smi is not None and g.memory_gb is not None]
    probe, pool = Probe(), slot.SlotPool()

    def wave(name, workers):
        root = tmp_path / name
        busy0, total0 = probe.cpu_times()
        peak_ram, peak_vram = 0., {}
        start = time.monotonic()
        with ThreadPoolExecutor(max_workers=workers) as jobs:
            runs = [jobs.submit(pool.play, path, robot, 0, "idle", root / robot, camera=True, limit_s=8.)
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
        ready = [slot.ready_file(root / robot).stat().st_mtime for _, robot in cases]
        done = [slot.result_file(root / robot).stat().st_mtime for _, robot in cases]
        return {"rows": rows, "wall_s": elapsed, "ready_overlap_s": max(0., min(done) - max(ready)),
                "valid_per_machine_hour": 3600 * sum(r["valid"] for r in rows) / elapsed,
                "host_cpu_pct": 100 * (busy - busy0) / (total - total0),
                "peak_host_ram_gib": peak_ram, "peak_dedicated_vram_mib": peak_vram or None}

    try:
        report = {name: wave(name, n) for name, n in (("cold", 1), ("serial", 1), ("mixed", 2))}
    finally:
        pool.close()
    text = json.dumps(report, indent=2)
    print(text)
    (tmp_path / "release.json").write_text(text)
    for sample in report.values():
        for row, (path, _) in zip(sample["rows"], cases, strict=True):
            assert row["valid"] and row["mode"] == "realtime" and row["draw_s_per_s"], row
            assert row["hz"] == slot.CameraAsk.of(slot.load_case(path)).hz, row
            assert row["whole_s"] >= 6 and not row["missed_s"], row
    assert report["mixed"]["ready_overlap_s"] >= 1, "No full second of overlap. Mixed load remains unverified."


@pytest.mark.manual
@pytest.mark.stack(lane="seal", robots=("lekiwi",))
def test_office_admission_waits_for_live_house_camera(images, tmp_path, monkeypatch):
    """Under classic OpenGL (`RTB_RENDERER=classic`), a cold office must wait without reserving a slot,
    opening a camera or starting a clock."""
    from rtb.keeper import client

    monkeypatch.setenv("RTB_RENDERER", "classic")
    seal.build("lekiwi")
    owner = f"qualification-{tmp_path.name}"

    def play(number, waiting=None):
        with client.asking_for(f"{owner}-{number}"), seal.Trial(
                _case(number), 1, tmp_path / str(number), robot="lekiwi", way_out=WayOut(internet=False)) as trial:
            trial.box()
            trial.start_clock()
            if waiting:
                waiting(trial)
            trial.run(["rtb-task", "close"]).check_returncode()
            result = trial.result(30)
            assert result and not voids_of(result)
            return result["plant"]["camera"]["frames"]

    with ThreadPoolExecutor(1) as pool:
        joining = []

        def check(live):
            joining.append(pool.submit(play, 8))
            until = time.monotonic() + 25
            while time.monotonic() < until:
                others = [row for row in client.status()["trials"] if row["owner"] == f"{owner}-8"]
                if others:
                    break
                time.sleep(.1)
            assert others, "office did not reach admission"
            time.sleep(1.2)
            states = {row["id"]: row["state"] for row in client.status()["trials"]}
            assert states[others[0]["id"]] == "Waiting", states
            assert json.loads(live.run(["rtb-task", "status"]).stdout)["t"] >= 1
            assert not (tmp_path / "8/world/ready.json").exists()

        assert play(7, check) >= 10
        assert joining[0].result() >= 10


def test_release_plan_and_controls(tmp_path):
    from rtb.bench.bench import plan
    from rtb.testing.qualification import CLIENTS, controls, official

    suite = plan(official("standard"))
    assert len(suite) == 80 and sum(len(t.players) for t in suite) == 88
    assert {(t.case, t.seed) for t in suite} == {(t.case, seed) for t in suite for seed in (0, 1)}
    assert all(not t.na and not t.worker_limitation for t in suite)
    assert {s.robot.name for t in suite for s in load_case(t.case).sides()} == CLIENTS.keys()
    drive, idle, race = plan(controls(tmp_path))
    assert load_case(drive.case).success == load_case(idle.case).success
    assert drive.scripted == idle.scripted == ("lekiwi",)
    assert race.case == "cases/versus/sv-race.yaml" and dict(race.players) == {"a": "solver", "b": "solver"}


def test_release_rejects_changed_content_even_with_a_matching_local_manifest(tmp_path, monkeypatch):
    import hashlib
    import shutil

    from rtb.testing import qualification

    # Preserve the bench file and its trial counts. A changed world must still
    # invalidate the release, even after updating the local manifest digest.
    root = shutil.copytree("suites/standard", tmp_path / "standard")
    world = root / "worlds" / "maritime_deck.yaml"
    with world.open("a") as stream:
        stream.write("\n# local revision\n")
    digest = hashlib.sha256()
    for member in sorted(p for p in root.rglob("*") if p.suffix in {".xml", ".yaml"}):
        name = member.relative_to(root).as_posix().encode()
        digest.update(name + b"\0" + hashlib.sha256(member.read_bytes()).digest())
    monkeypatch.setattr(qualification, "resolve_suite_bench", lambda _: root / "standard.yaml")
    monkeypatch.setattr(qualification, "suite_info", lambda _: {"suite_sha256": digest.hexdigest()})
    with pytest.raises(ValueError, match=f"review changed suite content {digest.hexdigest()}"):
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


def test_offline_run_never_retries_lost_leases():
    from rtb.bench.bench import plan
    from rtb.bench.queue import Done, Queue
    from rtb.testing.qualification import official

    trials = plan(official("standard"))[:2]
    queue = Queue(trials, per_host=1, stop_on_void=True)
    queue.join("one")
    assert len(queue.lease("one", {trials[0].kind: 2})) == 1
    assert not queue.lease("one", {trials[0].kind: 2})
    queue.lose("one", "test loss")
    assert isinstance(queue.states[trials[0].id], Done)


@pytest.mark.manual
@pytest.mark.stack(lane="seal", robots=("lekiwi",))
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
    record = play_match(Path("cases/versus/sv-race.yaml"), 1, solvers, tmp_path)
    world = json.loads((tmp_path / "world" / "result.json").read_bytes())
    saved = json.loads((tmp_path / "result.json").read_bytes())
    assert record["valid"] and record["result"]["outcome"] == world["outcome"] == "draw"
    for side, usd in prices.items():
        assert record["sides"][side]["agent_exit"] == 0 and world["sides"][side]["cost"]["usd"] is None
        assert saved["result"]["sides"][side]["cost"]["usd"] == usd
    assert measured_usd(record) == measured_usd(saved) == .03
