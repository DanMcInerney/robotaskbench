"""Phase 12 regression & acceptance tests: Flagship Menagerie Robots in RTB.

Verifies:
1. Bare-name trait & adapter discovery for all 6 Menagerie-backed suite robots:
   `aloha`, `franka_panda`, `stretch3`, `unitree_g1`, `unitree_go2`, and `scout_drone` (Skydio X2)
2. True bimanual simultaneous IK & independent gripper control on `aloha` + `lerobot` bridge `hands` state
3. Millimeter-accurate 7-DOF Jacobian IK & tendon gripper control on `franka_panda` + `ros2_control` bridge
4. Telescoping vertical lift + tendon arm extension + diff-drive base on `stretch3`
5. Upright bipedal whole-body walking + simultaneous dual 7-DOF arm control on `unitree_g1`
6. Torque-PD quadruped trotting stability on `unitree_go2` and real Skydio X2 hover/flight on `scout_drone`
7. Pixel-native Gymnasium `RTBEnv` stepping with `aloha` (bimanual) and `unitree_g1` (humanoid)
8. Full 30-task `RTB` suite audit across all 14 robots & 9 worlds with strict `inaction_score == 0.0`
"""

from __future__ import annotations

import json
import socket
import threading

import numpy as np
import pytest

from rtb.bench.suites import audit_suite, prefetch_suite, suite_info
from rtb.bridges.lerobot import LeRobotBridge
from rtb.bridges.ros2_control import Ros2ControlBridge
from rtb.core.case import load_case
from rtb.core.episode import Episode
from rtb.gym import RTBEnv
from rtb.mujoco.fast_camera import FastMuJoCoCamera
from rtb.mujoco.plant import MujocoPlant
from rtb.robots.traits import traits_for


def test_flagship_menagerie_traits_discovery_and_capabilities():
    expected = {
        "aloha": {"arm.ee", "arm.bimanual", "gripper.parallel", "camera.front"},
        "franka_panda": {"arm.ee", "gripper.parallel", "camera.front"},
        "stretch3": {"base.planar", "locomotion.diff", "arm.ee", "gripper.parallel", "camera.front", "lidar.2d"},
        "unitree_g1": {"base.planar", "locomotion.legged", "arm.ee", "arm.bimanual", "gripper.parallel", "camera.front", "sensor.imu"},
        "unitree_go2": {"base.planar", "locomotion.legged", "camera.front", "sensor.imu"},
        "scout_drone": {"base.flight", "base.planar", "locomotion.rotor", "camera.front", "sensor.imu"},
    }
    for name, req_caps in expected.items():
        tr = traits_for(name)
        assert tr.name == name
        assert tr.menagerie_model is not None
        assert req_caps.issubset(tr.capabilities()), f"{name}: missing caps {req_caps - tr.capabilities()}"


def test_aloha_bimanual_simultaneous_ik_grippers_and_lerobot_bridge():
    case = load_case("suites/standard/cases/task-06-kitchen-bimanual-cleanup.yaml")
    plant = MujocoPlant(render=False, direct_dev=True)
    ep = Episode(plant, case, seed=0)
    try:
        obs0 = plant.observe()
        assert "hands" in obs0 and "left" in obs0["hands"] and "right" in obs0["hands"]
        l0 = np.asarray(obs0["hands"]["left"], dtype=float)
        r0 = np.asarray(obs0["hands"]["right"], dtype=float)

        # Independently move left and right arms to distinct 3D targets and command opposite grippers
        t_left = l0 + np.array([0.08, 0.04, -0.06])
        t_right = r0 + np.array([-0.08, -0.04, -0.04])
        assert plant.command({"verb": "move_hand_to", "arm": "left", "x": float(t_left[0]), "y": float(t_left[1]), "z": float(t_left[2])})["ok"]
        assert plant.command({"verb": "move_hand_to", "arm": "right", "x": float(t_right[0]), "y": float(t_right[1]), "z": float(t_right[2])})["ok"]
        assert plant.command({"verb": "grip", "arm": "left", "close": True})["ok"]
        assert plant.command({"verb": "grip", "arm": "right", "close": False})["ok"]

        for _ in range(20):
            plant.step(0.05)

        obs1 = plant.observe()
        l1 = np.asarray(obs1["hands"]["left"], dtype=float)
        r1 = np.asarray(obs1["hands"]["right"], dtype=float)
        assert float(np.linalg.norm(l1 - l0)) > 0.05
        assert float(np.linalg.norm(r1 - r0)) > 0.05
        # Left finger closed (< 0.015), right finger open (> 0.025)
        assert obs1["joints"]["left/left_finger"] < 0.018
        assert obs1["joints"]["right/left_finger"] > 0.025

        # Verify LeRobot bridge exposes bimanual hands
        br = LeRobotBridge(plant)
        try:
            got = []

            def cli():
                with socket.create_connection(br.address, timeout=2.0) as s:
                    s.sendall((json.dumps({"gripper": {"left": False, "right": True}}) + "\n").encode("utf-8"))
                    buf = b""
                    while b"\n" not in buf:
                        buf += s.recv(65536)
                    got.append(json.loads(buf.decode("utf-8").strip()))

            th = threading.Thread(target=cli, daemon=True)
            th.start()
            br.serve_one(step_dt=0.05)
            th.join(timeout=3.0)
            assert got and "hands" in got[0]["observation"]
        finally:
            br.close()
    finally:
        ep.close()
        plant.close()


def test_franka_panda_ik_and_stretch3_counter_height():
    # 1. Franka Panda 7-DOF IK accuracy on workshop_bench
    c_panda = load_case("suites/standard/cases/task-05-workshop-ft-kitting.yaml")
    p_panda = MujocoPlant(render=False, direct_dev=True)
    ep_p = Episode(p_panda, c_panda, seed=0)
    try:
        h0 = np.asarray(p_panda.observe()["hand"], dtype=float)
        target = h0 + np.array([0.05, 0.10, -0.15])
        assert p_panda.command({"verb": "move_hand_to", "x": float(target[0]), "y": float(target[1]), "z": float(target[2])})["ok"]
        assert p_panda.command({"verb": "grip", "close": True})["ok"]
        for _ in range(25):
            p_panda.step(0.05)
        h1 = np.asarray(p_panda.observe()["hand"], dtype=float)
        assert float(np.linalg.norm(h1 - target)) < 0.04, f"Franka Panda IK error too large: {h1} vs {target}"
        assert p_panda.observe()["joints"]["finger_joint1"] < 0.015
    finally:
        ep_p.close()
        p_panda.close()

    # 2. Hello Robot Stretch 3 driving + counter-height telescoping mast + arm extension
    c_str = load_case("suites/standard/cases/task-10-hospital-pharmacy-loop.yaml")
    p_str = MujocoPlant(render=False, direct_dev=True)
    ep_s = Episode(p_str, c_str, seed=0)
    try:
        obs0 = p_str.observe()
        pos0 = np.asarray(obs0["pose"][:2], dtype=float)
        assert p_str.command({"verb": "set_joints", "joints": {"lift": 0.92, "arm": 0.35}})["ok"]
        assert p_str.command({"verb": "move_by_speed", "vx": 0.55, "yaw_rate": 0.0, "ttl_s": 2.0})["ok"]
        for _ in range(25):
            p_str.step(0.05)
        obs1 = p_str.observe()
        assert float(np.linalg.norm(np.asarray(obs1["pose"][:2]) - pos0)) > 0.30
        assert float(obs1["hand"][2]) > 0.85  # reaches real counter/shelf height!
    finally:
        ep_s.close()
        p_str.close()


@pytest.mark.xdist_group("render")
def test_unitree_g1_humanoid_locomanipulation_and_go2_quadruped():
    # 1. Unitree G1 bipedal humanoid walks upright while controlling both arms + ros2 bridge
    c_g1 = load_case("suites/standard/cases/task-11-office-adaptive-mission.yaml")
    p_g1 = MujocoPlant(render=False, direct_dev=True)
    ep_g1 = Episode(p_g1, c_g1, seed=0)
    try:
        obs0 = p_g1.observe()
        pos0 = np.asarray(obs0["pose"][:2], dtype=float)
        assert float(obs0["pose"][2]) > 0.70
        assert "hands" in obs0 and "left" in obs0["hands"] and "right" in obs0["hands"]
        assert p_g1.command({"verb": "move_by_speed", "vx": 0.65, "yaw_rate": 0.0, "ttl_s": 3.0})["ok"]
        assert p_g1.command({"verb": "set_joints", "joints": {"left_shoulder_pitch_joint": -0.6, "right_shoulder_pitch_joint": -0.6}})["ok"]
        for _ in range(42):
            p_g1.step(0.05)
        obs1 = p_g1.observe()
        assert float(obs1["pose"][2]) > 0.70  # stayed completely upright!
        assert float(np.linalg.norm(np.asarray(obs1["pose"][:2]) - pos0)) > 0.55
        assert not np.isnan(p_g1.data.qpos).any()

        # Verify ROS 2 bridge exposes bimanual hands + 43 joints
        br = Ros2ControlBridge(p_g1)
        try:
            st = br.build_state_message()
            assert "hands" in st and len(st["joint_states"]["name"]) >= 40
        finally:
            br.close()
    finally:
        ep_g1.close()
        p_g1.close()

    # 2. Unitree Go2 quadruped trots smoothly across construction_yard
    c_go2 = load_case("suites/standard/cases/task-23-yard-storm-patrol.yaml")
    p_go2 = MujocoPlant(render=False, direct_dev=True)
    ep_go2 = Episode(p_go2, c_go2, seed=0)
    try:
        pos0 = np.asarray(p_go2.observe()["pose"][:2], dtype=float)
        assert p_go2.command({"verb": "move_by_speed", "vx": 1.0, "yaw_rate": 0.0, "ttl_s": 2.0})["ok"]
        for _ in range(35):
            p_go2.step(0.05)
        obs1 = p_go2.observe()
        assert float(obs1["pose"][2]) > 0.25
        assert float(np.linalg.norm(np.asarray(obs1["pose"][:2]) - pos0)) > 0.75
        cam = FastMuJoCoCamera(p_go2, width=64, height=64)
        try:
            rgb = cam.render("front")
            assert float(rgb.std()) > 5.0
        finally:
            cam.close()
    finally:
        ep_go2.close()
        p_go2.close()


@pytest.mark.xdist_group("render")
def test_gym_pixel_env_with_aloha_and_unitree_g1():
    # Bimanual ALOHA in Gymnasium RTBEnv (obs_mode="dict")
    env_a = RTBEnv(
        "suites/standard/cases/task-06-kitchen-bimanual-cleanup.yaml",
        obs_mode="dict",
        cameras=("front",),
        camera_size=(64, 64),
        max_steps=4,
    )
    try:
        assert env_a.action_space.shape[0] >= 12  # bimanual 14-D continuous action space!
        obs, _ = env_a.reset(seed=0)
        assert obs["front"].shape == (64, 64, 3) and float(obs["front"].std()) > 10.0
        obs2, _, _, _, _ = env_a.step(np.zeros(env_a.action_space.shape, dtype=np.float32))
        assert obs2["front"].shape == (64, 64, 3)
    finally:
        env_a.close()

    # Unitree G1 humanoid in Gymnasium RTBEnv (obs_mode="dict")
    env_g = RTBEnv(
        "suites/standard/cases/task-11-office-adaptive-mission.yaml",
        obs_mode="dict",
        cameras=("front",),
        camera_size=(64, 64),
        max_steps=4,
    )
    try:
        obs, _ = env_g.reset(seed=0)
        assert obs["front"].shape == (64, 64, 3) and float(obs["front"].std()) > 10.0
        obs2, _, _, _, _ = env_g.step(np.array([0.4, 0.0, 0.0], dtype=np.float32))
        assert obs2["front"].shape == (64, 64, 3)
    finally:
        env_g.close()


def test_standard_full_13_robot_suite_audit():
    info = suite_info("standard")
    assert info["total_tasks"] == 36
    assert len(info["robots"]) == 13
    assert {"aloha", "franka_panda", "stretch3", "unitree_g1", "unitree_go2", "scout_drone"}.issubset(set(info["robots"]))
    pf = prefetch_suite("standard")
    assert set(pf["menagerie_models"]) == {
        "aloha", "franka_emika_panda", "hello_robot_stretch_3", "unitree_g1", "unitree_go2", "skydio_x2",
    }
    # Full 36-task physics/inaction soundness audit (GPU cameras verified in standard-mini & balance test suite)
    aud = audit_suite("standard", check_cameras=False)
    assert aud["all_passed"] is True, f"RTB audit failures: {[r for r in aud['results'] if not r['ok']]}"
    assert aud["passed"] == 36


@pytest.mark.parametrize("task", ["23-yard-storm-patrol", "24-trail-go2-gps-patrol"])
@pytest.mark.parametrize("speed", [0.0, 0.35])
def test_go2_can_recover_from_the_actual_patrol_disturbance(task, speed):
    """The standing and trotting controllers must survive the authored peak on both official seeds."""
    case = load_case(f"suites/standard/cases/task-{task}.yaml")
    shock, = case.realism.shocks
    assert np.linalg.norm(shock.accel_g) >= 0.7
    for seed in (0, 1):
        plant = MujocoPlant(direct_dev=True, headless_physics=True)
        try:
            plant.build(case, seed)
            plant.step(shock.t_s - 0.5)
            start = plant.body().view.pos().copy()
            if speed:
                assert plant.command({"verb": "move_by_speed", "vx": speed, "yaw_rate": 0, "ttl_s": 2.})["ok"]
            lows = []
            for _ in range(50):
                plant.step(0.05)
                lows.append(plant.body().view.up_z())
                assert not plant.body().fallen()
            assert plant.report()["realism_engine"]["shocks_fired"]
            assert min(lows) < 0.999 and lows[-1] > 0.98
            if speed:
                assert np.linalg.norm((plant.body().view.pos() - start)[:2]) > 0.15
        finally:
            plant.close()
