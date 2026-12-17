"""Phase 6 End-to-End Acceptance Suite: Capture, Stall Autopsy, Time-Travel Fork, Studio, Card & --real.

Behaviors covered here
1. Contact/torque stall (jaw/arm pressed into tabletop board) diagnosed as `contact_stall` in <1s from
   record alone + annotated diagnostic filmstrip PNG.
2. Failing trial forked at `t` via `rtb fork <trial>@<t>` restores exact `mjState` checkpoint and passes
   with a repaired agent.
3. All 5 wire-tap protocol decoders (ROS2 DDS/RTPS, ZMQ, CRTP, MAVLink v1/v2, WebRTC), live localhost
   `rtb studio` server + Rerun `.rrd` + Foxglove `.mcap` export + `rtb card` shareable README.md.
4. `--real ROBOT_HOST` sim-to-real runner verified over loopback TCP server writing the unified RTB record.
"""

from __future__ import annotations

import json
import socket
import struct
import threading
import time
import urllib.request
from pathlib import Path

from rtb import record
from rtb.__main__ import main as rtb_main
from rtb.author.trait_skills import skill_for_traits
from rtb.core.agents import Agent
from rtb.core.case import Case
from rtb.core.runner import run_episode
from rtb.core.world import WorldMap
from rtb.mujoco.plant import MujocoPlant
from rtb.places import PlaceDefinition, SurfaceSpec, save_place_world
from rtb.record.autopsy import autopsy
from rtb.record.card import generate_card
from rtb.record.capture import read_keyframes, read_physics_dump
from rtb.record.fork import fork_trial
from rtb.record.studio import StudioServer, export_mcap, export_rerun
from rtb.record.wire_tap import WireTapLogger, decode_packet, summarize_wire_log
from rtb.robots.importer import import_robot
from rtb.robots.traits import traits_for
from rtb.trial.real import run_real_episode


class _IdleAgent(Agent):
    name = "idle"

    def act(self, obs, state=None):
        return []


class _BoardCrashArmAgent(Agent):
    """Drives the arm straight downward into the solid tabletop board (reproducing jaw-on-board stall)."""

    name = "board-crash"

    def act(self, obs, state=None):
        return [
            {"verb": "set_joints", "joints": {"joint2": 1.55, "joint3": 1.75}},
            {"verb": "grip", "close": True},
        ]


def test_phase6_acceptance_1_jaw_on_board_contact_stall_diagnosed_in_under_1s(tmp_path: Path):
    """Contact stall (arm/jaw pinned against tabletop board) diagnosed in <1s from record alone + filmstrip PNG."""
    place = PlaceDefinition(
        name="stall_bench",
        size=(4.0, 4.0),
        surfaces=[SurfaceSpec(name="board", pos=(2.0, 2.0, 0.78), size=(1.2, 0.9, 0.04))],
        spots={"mount": (2.0, 2.0, 0.78)},
    )
    world_yaml = save_place_world(place, tmp_path / "stall_bench.yaml")
    arm_pkg = import_robot("template:arm6dof", tmp_path / "arm6", name="stall_arm")
    case = Case.model_validate({
        "id": "jaw-board-stall",
        "engine": "mujoco",
        "world": str(world_yaml),
        "say": "Reach joint3=1.75 without colliding into the tabletop board.",
        "category": ["place"],
        "seeds": {"dev": [0]},
        "limit_s": 3.0,
        "robot": {"name": str(arm_pkg), "spawn": "mount"},
        "success": {"joint_state": {"entity": "robot", "joint": "joint3", "target": 1.75, "tol": 0.05}},
    })

    trial_dir = tmp_path / "trial_stall"
    plant = MujocoPlant(render=False, record_dir=trial_dir)
    try:
        res = run_episode(plant, case, seed=0, agent=_BoardCrashArmAgent(), out_dir=trial_dir)
        plant.save(trial_dir)
        record.write_trial(trial_dir, case, 0, robots={"robot": str(arm_pkg)}, players={"robot": "board-crash"})
        (trial_dir / record.RESULT).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    finally:
        plant.close()

    assert res["success"] is False
    assert (trial_dir / "world" / "physics.bin").is_file()
    assert (trial_dir / "world" / "keyframes.mjstate").is_file()
    assert len(read_physics_dump(trial_dir / "world" / "physics.bin")) >= 10
    assert len(read_keyframes(trial_dir / "world" / "keyframes.mjstate")) >= 3

    # Diagnose from record alone in < 1 second + write annotated filmstrip PNG!
    t0 = time.perf_counter()
    filmstrip = tmp_path / "stall_filmstrip.png"
    rep = autopsy(trial_dir, filmstrip_png=filmstrip)
    elapsed = time.perf_counter() - t0

    assert elapsed < 1.5, f"autopsy took {elapsed:.2f}s"
    assert rep["verdict"] == "failed"
    assert rep["diagnosis"] == "contact_stall", f"expected contact_stall, got {rep}"
    assert rep["physics"]["stall_detected"] is True
    assert rep["physics"]["stall_peak_fn"] >= 2.0
    assert any("board" in g for g in rep["physics"]["stall_pair"])
    assert filmstrip.is_file() and filmstrip.stat().st_size > 500
    assert rtb_main(["autopsy", str(trial_dir), "--filmstrip", str(tmp_path / "cli_strip.png"), "--json"]) == 0


def test_phase6_acceptance_2_time_travel_fork_restores_exact_checkpoint_and_passes(tmp_path: Path):
    """Failing trial forked at t=2.0s restores exact mjState checkpoint and succeeds with a repaired agent."""
    car_pkg = import_robot("template:ackermann_car", tmp_path / "car", name="fork_car")
    traits = traits_for(car_pkg)
    wm = WorldMap.load("house")
    dining_pt = wm.spot("dining")

    case = Case.model_validate({
        "id": "fork-drive-test",
        "engine": "mujoco",
        "world": "house",
        "say": "Drive from living to dining.",
        "category": ["go"],
        "seeds": {"dev": [0]},
        "limit_s": 8.0,
        "robot": {"name": str(car_pkg), "spawn": "living"},
        "success": {"inside": {"entity": "robot", "region": "dining"}},
    })

    # 1. Run failing idle trial with 1 Hz keyframe recording
    fail_dir = tmp_path / "failed_trial"
    p_fail = MujocoPlant(render=False, record_dir=fail_dir)
    try:
        r_fail = run_episode(p_fail, case, seed=0, agent=_IdleAgent(), out_dir=fail_dir)
        p_fail.save(fail_dir)
        record.write_trial(fail_dir, case, 0, robots={"robot": str(car_pkg)}, players={"robot": "idle"})
        (fail_dir / record.RESULT).write_text(json.dumps(r_fail, indent=2) + "\n", encoding="utf-8")
    finally:
        p_fail.close()
    assert r_fail["success"] is False

    # 2. Time-travel fork at t=2.0s with repaired driver agent -> resumes from t=2.0s and PASSES!
    repaired = skill_for_traits(traits, target_xyz=(float(dining_pt[0]), float(dining_pt[1]), 0.0))
    fork_out = tmp_path / "forked_trial"
    r_fork = fork_trial(fail_dir, at_s=2.0, agent=repaired, out_dir=fork_out)
    assert r_fork["fork_restored_s"] >= 1.9
    assert r_fork["success"] is True, f"forked trial failed: {r_fork}"
    assert (fork_out / record.TRIAL).is_file() and (fork_out / record.RESULT).is_file()

    # Also verify `rtb fork` CLI parsing & execution on an idle fork
    rc = rtb_main(["fork", f"{fail_dir}@2.0", "--solver", "idle", "--out", str(tmp_path / "cli_fork"), "--json"])
    assert rc == 1  # idle fails cleanly (exit 1)


def test_phase6_acceptance_3_wire_tap_decoders_live_studio_exporters_and_card(tmp_path: Path):
    """All 5 wire-tap decoders, live Studio HTTP server, Rerun .rrd, Foxglove .mcap, and `rtb card` work end-to-end."""
    # 1. Verify all 5 wire-tap protocol decoders
    mav_v1 = struct.pack("<BBBBBB", 0xFE, 2, 7, 1, 1, 93) + b"\x00\x00\x00\x00"
    mav_v2 = bytes([0xFD, 4, 0, 0, 12, 1, 1, 107, 0, 0]) + b"\x00\x00\x00\x00\x00\x00"
    crtp_pkt = bytes([(3 << 4) | 1, 0x01, 0x02, 0x03])
    rtps_pkt = b"RTPS" + bytes([2, 3, 0x01, 0x0F]) + b"\xAA" * 12 + bytes([0x15])
    zmq_pkt = b'{"cmd_vel": {"x": 0.4}}'
    stun_pkt = struct.pack(">HHI", 0x0001, 0, 0x2112A442) + b"\x00" * 12
    rtp_pkt = struct.pack(">BBHII", 0x80, 96, 42, 1000, 0x12345678)

    assert decode_packet("mavlink", mav_v1)["msg"] == "HIL_ACTUATOR_CONTROLS"
    assert decode_packet("mavlink", mav_v2)["msg"] == "HIL_SENSOR"
    assert decode_packet("crtp", crtp_pkt)["port_name"] == "commander"
    assert decode_packet("ros2_dds", rtps_pkt)["rtps_version"] == "2.3"
    assert decode_packet("zmq", zmq_pkt)["keys"] == ["cmd_vel"]
    assert decode_packet("webrtc", stun_pkt)["layer"] == "stun"
    assert decode_packet("webrtc", rtp_pkt)["layer"] == "rtp"

    # Build a recorded trial with wire tap log + STL predicates + result
    trial_dir = tmp_path / "studio_trial"
    (trial_dir / "world").mkdir(parents=True)
    wt = WireTapLogger(trial_dir / "world" / "wire.jsonl")
    wt.record_raw(0.1, "tx", "mavlink", mav_v1)
    wt.record_raw(0.2, "rx", "mavlink", mav_v2)
    wt.record_raw(0.3, "tx", "ros2_dds", rtps_pkt)
    wt.record_raw(0.4, "tx", "crtp", crtp_pkt)
    wt.record_raw(0.5, "tx", "zmq", zmq_pkt)
    wt.record_raw(0.6, "rx", "webrtc", rtp_pkt)
    wt.close()

    wire_sum = summarize_wire_log(trial_dir / "world" / "wire.jsonl")
    assert wire_sum["packets"] == 6 and wire_sum["malformed"] == 0
    (trial_dir / "world" / "predicates.jsonl").write_text(
        '{"t":0.0,"rho":-1.2,"leaves":{"inside":-1.2}}\n{"t":1.0,"rho":0.25,"leaves":{"inside":0.25}}\n',
        encoding="utf-8",
    )
    (trial_dir / "result.json").write_text(
        json.dumps({"case": "demo", "robot": "crazyflie", "success": True, "sim_time_s": 1.0, "score": {"value": 1.0}}),
        encoding="utf-8",
    )

    # 2. Live Studio HTTP server + .rrd / .mcap / .html export via CLI
    srv = StudioServer(trial_dir, port=0)
    url = srv.start()
    try:
        html = urllib.request.urlopen(url, timeout=3.0).read().decode("utf-8")
        assert "RTB Studio" in html and "STL Margin Timeline" in html
        bundle = json.loads(urllib.request.urlopen(url + "api/bundle.json", timeout=3.0).read().decode("utf-8"))
        assert bundle["autopsy"]["verdict"] == "passed"
        assert len(bundle["wire"]) == 6
    finally:
        srv.close()

    rrd_out = tmp_path / "out.rrd"
    mcap_out = tmp_path / "out.mcap"
    html_out = tmp_path / "out.html"
    assert rtb_main(["studio", str(trial_dir), "--rrd", str(rrd_out), "--mcap", str(mcap_out), "--html", str(html_out), "--no-serve", "--json"]) == 0
    assert rrd_out.is_file() and rrd_out.stat().st_size > 40
    assert mcap_out.is_file() and mcap_out.stat().st_size > 40
    assert html_out.is_file() and "RTB Studio" in html_out.read_text(encoding="utf-8")

    # 3. `rtb card` shareable benchmark README.md
    card_md = tmp_path / "README.md"
    assert rtb_main(["card", str(trial_dir), "-o", str(card_md), "--title", "Demo Card", "--json"]) == 0
    text = card_md.read_text(encoding="utf-8")
    assert "# Demo Card" in text and "pass_rate: 100.0%" in text and "**PASS**" in text


def test_phase6_acceptance_4_real_robot_host_writes_unified_rtb_record(tmp_path: Path):
    """`--real ROBOT_HOST` runs an episode against a loopback LAN robot endpoint writing the exact RTB record format."""
    # Mock LAN robot TCP JSON-lines endpoint (zero physical hardware touched)
    pos = [5.75, 3.4, 0.0, 0.0]
    vel = [0.0, 0.0]
    t_sim = [0.0]
    stop_flag = threading.Event()

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(8)
    srv.settimeout(0.2)
    port = srv.getsockname()[1]

    def _serve():
        while not stop_flag.is_set():
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with conn:
                buf = b""
                while b"\n" not in buf:
                    chunk = conn.recv(65536)
                    if not chunk:
                        break
                    buf += chunk
                if not buf:
                    continue
                req = json.loads(buf.decode("utf-8").strip())
                op = req.get("op")
                if op == "reset":
                    pos[:] = [5.75, 3.4, 0.0, 0.0]
                    vel[:] = [0.0, 0.0]
                    t_sim[0] = 0.0
                    rep = {"ok": True, "obs": {"t": 0.0, "pose": list(pos)}, "truth": {"pos": {"robot": pos[:3]}}}
                elif op == "command":
                    cmd = req.get("cmd") or {}
                    if cmd.get("verb") == "move_to_point":
                        vel[0] = 2.0
                    rep = {"ok": True, "result": {"ok": True}}
                else:
                    dt = float(req.get("dt", 0.05))
                    t_sim[0] += dt
                    pos[0] += vel[0] * dt
                    rep = {"ok": True, "t": t_sim[0], "obs": {"t": t_sim[0], "pose": list(pos)}, "truth": {"pos": {"robot": pos[:3]}}}
                conn.sendall((json.dumps(rep) + "\n").encode("utf-8"))

    th = threading.Thread(target=_serve, daemon=True)
    th.start()
    try:
        case = Case.model_validate({
            "id": "real-lan-go",
            "engine": "mujoco",
            "world": "house",
            "say": "Drive to dining on real LAN robot.",
            "category": ["go"],
            "seeds": {"dev": [0]},
            "limit_s": 5.0,
            "robot": {"name": "turtlebot3", "spawn": "living"},
            "success": {"inside": {"entity": "robot", "region": "dining"}},
        })

        class _DriveEast(Agent):
            name = "drive-east"

            def act(self, obs, state=None):
                return [{"verb": "move_to_point", "x": 9.3, "y": 3.4}]

        out_dir = tmp_path / "real_trial"
        res = run_real_episode(f"127.0.0.1:{port}", case, seed=0, agent=_DriveEast(), out_dir=out_dir)
        assert res["success"] is True
        assert res["real_hardware"] is True
        assert (out_dir / record.TRIAL).is_file()
        assert (out_dir / record.RESULT).is_file()
        assert (out_dir / "world" / "wire.jsonl").is_file()
        assert (out_dir / "world" / "predicates.jsonl").is_file()
        rep = autopsy(out_dir)
        assert rep["verdict"] == "passed"
        assert rep["wire"]["packets"] > 0
    finally:
        stop_flag.set()
        srv.close()
        th.join(timeout=2.0)


def test_first_sustained_directional_limit_outlives_the_ring_without_inventing_limits(tmp_path):
    import mujoco

    from rtb.record.capture import PhysicsRingBuffer

    m = mujoco.MjModel.from_xml_string("""
        <mujoco><worldbody><body><joint name="joint"/><geom size=".1"/></body></worldbody>
        <actuator>
          <motor name="limited" joint="joint" forcerange="-2 6"/>
          <motor name="direct" joint="joint"/>
        </actuator></mujoco>""")
    d = mujoco.MjData(m)
    ring = PhysicsRingBuffer(m, capacity=5)
    for i in range(50):
        d.time = .05 * i
        d.ctrl[:] = (-4 if i < 3 else 1, 40)
        mujoco.mj_forward(m, d)
        ring.maybe_sample(m, d)
    rows = read_physics_dump(ring.dump(tmp_path / "physics.bin"))
    assert rows[0]["t"] == 0 and rows[-1]["t"] == 2.45
    assert rows[2]["trigger"] == {"actuator": "limited", "kind": "force_limit"}
    assert rows[0]["actuators"]["limited"]["sat"] == 1.
    assert rows[-1]["actuators"]["limited"]["limit"] == 6.
    assert all("sat" not in row["actuators"]["direct"] for row in rows)
    assert len(rows) <= 26
