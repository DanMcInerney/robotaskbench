"""Tests for Phase 4.3: L1 wire-compatible family bridges over real loopback TCP & UDP sockets
against live MuJoCo vehicles (ROS2 mobile manipulator, LeRobot arm, ArduPilot copter + Ackermann car, PX4 VTOL)."""

from __future__ import annotations

import json
import socket
import threading
from pathlib import Path

import numpy as np

from rtb.bridges import (
    BRIDGE_RECIPES,
    ArduPilotJsonBridge,
    LeRobotBridge,
    Px4LockstepBridge,
    Ros2ControlBridge,
    pack_servo_packet,
)
from rtb.core.case import Case
from rtb.mujoco.plant import MujocoPlant
from rtb.robots.importer import import_robot


def _case(pkg: Path, cid: str, spawn: str = "living") -> Case:
    return Case.model_validate({
        "id": cid,
        "engine": "mujoco",
        "world": "house",
        "say": f"L1 bridge test {cid}.",
        "category": ["go"],
        "seeds": {"dev": [0]},
        "limit_s": 20.0,
        "robot": {"name": str(pkg), "spawn": spawn},
        "success": {"inside": {"entity": "robot", "region": "dining"}},
    })


def _tcp_exchange(addr: tuple[str, int], payload: dict) -> dict:
    with socket.create_connection(addr, timeout=2.0) as s:
        s.sendall((json.dumps(payload) + "\n").encode("utf-8"))
        buf = b""
        while b"\n" not in buf:
            chunk = s.recv(65536)
            if not chunk:
                break
            buf += chunk
        return json.loads(buf.decode("utf-8").strip())


def test_l1_ros2_control_bridge_over_tcp_on_mobile_manipulator(tmp_path: Path):
    assert set(BRIDGE_RECIPES) == {"ros2", "lerobot", "ardupilot", "px4"}
    pkg = import_robot("template:mobile_manipulator", tmp_path / "mob_manip", bridge="ros2")
    plant = MujocoPlant(render=False)
    bridge = None
    try:
        obs0 = plant.reset(_case(pkg, "b-ros2", spawn="living"), seed=0)
        x0 = float(obs0["pose"][0])
        bridge = Ros2ControlBridge(plant)

        replies: list[dict] = []

        def client():
            for _ in range(15):
                replies.append(_tcp_exchange(bridge.address, {
                    "cmd_vel": {"linear": {"x": 0.6}, "angular": {"z": 0.0}},
                    "joint_trajectory": {"positions": {"arm_j1": 0.7}},
                }))

        th = threading.Thread(target=client, daemon=True)
        th.start()
        for _ in range(15):
            bridge.serve_one(step_dt=0.05)
        th.join(timeout=5.0)

        assert len(replies) == 15
        last = replies[-1]["state"]
        assert last["odom"]["pose"]["x"] > x0 + 0.25
        idx = last["joint_states"]["name"].index("arm_j1")
        assert last["joint_states"]["position"][idx] > 0.35
    finally:
        if bridge is not None:
            bridge.close()
        plant.close()


def test_l1_lerobot_bridge_over_tcp_on_arm6dof(tmp_path: Path):
    pkg = import_robot("template:arm6dof", tmp_path / "arm6", bridge="lerobot")
    plant = MujocoPlant(render=False)
    bridge = None
    try:
        plant.reset(_case(pkg, "b-lerobot", spawn="hall"), seed=0)
        bridge = LeRobotBridge(plant)

        replies: list[dict] = []

        def client():
            for _ in range(10):
                replies.append(_tcp_exchange(bridge.address, {"joint1.pos": 0.9, "joint2.pos": 0.5}))

        th = threading.Thread(target=client, daemon=True)
        th.start()
        for _ in range(10):
            bridge.serve_one(step_dt=0.05)
        th.join(timeout=5.0)

        obs = replies[-1]["observation"]
        assert obs["joint1.pos"] > 0.5
        assert obs["joint2.pos"] > 0.25
    finally:
        if bridge is not None:
            bridge.close()
        plant.close()


def test_l1_ardupilot_sim_json_udp_on_copter_and_ackermann_car(tmp_path: Path):
    # 1. ArduCopter quadrotor climb via real 16-ch binary SIM_JSON UDP packets
    quad = import_robot("template:quadrotor", tmp_path / "ap_quad", bridge="ardupilot")
    plant = MujocoPlant(render=False)
    bridge = None
    try:
        plant.reset(_case(quad, "b-ap-quad", spawn="living"), seed=0)
        bridge = ArduPilotJsonBridge(plant)
        udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        udp.settimeout(2.0)
        frames: list[dict] = []
        try:
            for i in range(25):
                pkt = pack_servo_packet([1850, 1850, 1850, 1850], frame_count=i)
                udp.sendto(pkt, bridge.address)
                bridge.step_once(step_dt=0.04)
                raw, _ = udp.recvfrom(4096)
                frames.append(json.loads(raw.decode("utf-8").strip()))
        finally:
            udp.close()

        last = frames[-1]
        assert "imu" in last and "position" in last and "attitude" in last
        # ArduPilot NED: negative D = positive altitude!
        assert last["position"][2] < -0.45
    finally:
        if bridge is not None:
            bridge.close()
        plant.close()

    # 2. ArduRover Ackermann car steer + throttle via real SIM_JSON UDP packets
    car = import_robot("template:ackermann_car", tmp_path / "ap_car", bridge="ardupilot")
    plant2 = MujocoPlant(render=False)
    bridge2 = None
    try:
        obs0 = plant2.reset(_case(car, "b-ap-car", spawn="living"), seed=0)
        p0 = obs0["pose"][:2].copy()
        bridge2 = ArduPilotJsonBridge(plant2)
        udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        udp.settimeout(2.0)
        frames2: list[dict] = []
        try:
            for i in range(25):
                # ch0=1750 (steer right), ch2=1850 (forward throttle)
                pkt = pack_servo_packet([1750, 1500, 1850, 1500], frame_count=i)
                udp.sendto(pkt, bridge2.address)
                bridge2.step_once(step_dt=0.04)
                raw, _ = udp.recvfrom(4096)
                frames2.append(json.loads(raw.decode("utf-8").strip()))
        finally:
            udp.close()

        p1 = plant2.observe()["pose"][:2]
        assert float(np.linalg.norm(p1 - p0)) > 0.6
        assert abs(frames2[-1]["attitude"][2]) > 0.2
    finally:
        if bridge2 is not None:
            bridge2.close()
        plant2.close()


def test_l1_px4_lockstep_hil_tcp_on_vtol(tmp_path: Path):
    vtol = import_robot("template:vtol", tmp_path / "px4_vtol", bridge="px4")
    plant = MujocoPlant(render=False)
    bridge = None
    try:
        plant.reset(_case(vtol, "b-px4-vtol", spawn="living"), seed=0)
        bridge = Px4LockstepBridge(plant)

        states: list[dict] = []

        def px4_sitl_peer():
            with socket.create_connection(bridge.address, timeout=2.0) as s:
                buf = b""
                for i in range(25):
                    # Vertical climb + forward pusher cruise
                    msg = {"controls": [0.85, 0.85, 0.85, 0.85, 0.70, 0.0] + [0.0] * 10}
                    s.sendall((json.dumps(msg) + "\n").encode("utf-8"))
                    while b"\n" not in buf:
                        buf += s.recv(65536)
                    line, buf = buf.split(b"\n", 1)
                    states.append(json.loads(line.decode("utf-8")))

        th = threading.Thread(target=px4_sitl_peer, daemon=True)
        th.start()
        conn = bridge.accept(timeout=2.0)
        with conn:
            bridge.serve_lockstep(conn, step_dt=0.05, steps=25)
        th.join(timeout=5.0)

        assert len(states) == 25
        last = states[-1]
        assert last["HIL_STATE_QUATERNION"]["z"] > 0.6
        assert last["HIL_STATE_QUATERNION"]["airspeed_mps"] > 1.2
        assert last["flight_mode"] == "cruise"
    finally:
        if bridge is not None:
            bridge.close()
        plant.close()
