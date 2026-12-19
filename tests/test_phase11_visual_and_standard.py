"""Phase 11 regression & acceptance tests: Gap #1 Pixel-Native Visual Robotics + RTB Benchmark Suite.

Covers:
1. GPU FastMuJoCoCamera RGB + metric Depth + spring-arm wall clearance + deterministic VisualDRConfig restore
2. Gymnasium RTBEnv (obs_mode="rgb", "rgbd", "dict", visual_dr=True, render()) & RTBVecEnv batched pixels
3. Step-locked camera capture -> LeRobot v2.1 dataset export with real observation.images.<cam> shapes & stats
4. VLA HTTP bridge (OpenPI / LeRobot) receiving real base64 multi-camera PNG frames
5. Visual World-Model counterfactual evaluation catching nominal_memorizer (high PSNR, 0.0 visual CF sensitivity)
6. Active evasive movers (evade_m, evade_speed) + 3D multi-geom sedan car body + after_acquire/behind follows
7. Articulated push_button / lever_switch clearance & live B601 real-servo actuation + graduated partial scoring
8. Official RTB 30-task suite manifest, rtb suite list/info/audit, rtb check, portable .rtb export & MCP tools
"""

from __future__ import annotations

import base64
import json
import math
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import pytest
from score_checks import check_pass_score

from rtb.bench.check import check as check_bench
from rtb.bench.suites import audit_suite, list_suites, resolve_suite_bench, suite_info
from rtb.bench.worldmodel import evaluate_world_model
from rtb.core.case import load_case
from rtb.core.episode import Episode
from rtb.gym import RTBEnv, RTBVecEnv
from rtb.integrations.lerobot import export_lerobot_dataset
from rtb.integrations.vla import OpenPIClient, evaluate_vla
from rtb.mcp.server import TOOLS, dispatch_jsonrpc
from rtb.mujoco.fast_camera import FastMuJoCoCamera, VisualDRConfig, encode_png
from rtb.mujoco.plant import MujocoPlant
from rtb.share.bundle import export_bundle
from rtb.trial.step_locked import run_step_locked


# ------------------------------------------------------------------
# 1. Gap #1: GPU FastMuJoCoCamera, Depth, Wall Clearance & Visual DR
# ------------------------------------------------------------------
@pytest.mark.xdist_group("render")
def test_fast_camera_rgbd_and_visual_dr_restore():
    case = load_case("suites/standard/cases/task-02-kitchen-drawer-rack.yaml")
    plant = MujocoPlant(render=False, direct_dev=True)
    ep = Episode(plant, case, seed=0)
    try:
        rgba0 = plant.model.geom_rgba.copy()
        light0 = plant.model.light_diffuse.copy()

        cam = FastMuJoCoCamera(plant, width=96, height=96, visual_dr=False)
        try:
            rgb, depth = cam.render("third_person", depth=True)
            assert rgb.shape == (96, 96, 3) and rgb.dtype == np.uint8
            assert depth.shape == (96, 96) and depth.dtype == np.float32
            assert float(rgb.std()) > 10.0
            assert float(depth.min()) > 0.05 and float(depth.max()) < 50.0
            png = encode_png(rgb)
            assert png.startswith(b"\x89PNG\r\n\x1a\n")
        finally:
            cam.close()

        # Visual DR mutates appearance deterministically and restores exact MjModel baseline on close()
        cam_dr = FastMuJoCoCamera(plant, width=64, height=64, visual_dr=VisualDRConfig(), seed=42)
        try:
            rgb_dr = cam_dr.render("third_person")
            assert rgb_dr.shape == (64, 64, 3) and float(rgb_dr.std()) > 5.0
        finally:
            cam_dr.close()

        assert np.allclose(plant.model.geom_rgba, rgba0), "VisualDR must restore geom_rgba cleanly"
        assert np.allclose(plant.model.light_diffuse, light0), "VisualDR must restore light_diffuse cleanly"
    finally:
        ep.close()
        plant.close()


@pytest.mark.xdist_group("render")
def test_spectator_frames_the_robot_inside_the_room():
    """The hall's camera ray hits the wrist PCB before reaching the exterior wall."""
    from contextlib import closing
    import mujoco

    case = load_case("suites/standard/cases/task-31-house-inspect-qa.yaml")
    with closing(MujocoPlant(render=False, direct_dev=True)) as plant, closing(Episode(plant, case, seed=0, clock="fast", control_dt=.1)) as ep:
        for _ in range(10):
            ep.tick()
        with closing(FastMuJoCoCamera(plant, width=96, height=96)) as cam:
            robot = plant.body().view
            # Also start half a metre nearer the west wall. Without obstacle
            # clearance the desired viewpoint would be outside the room.
            for dx in (0., .5):
                plant.data.qpos[robot.qadr] -= dx
                mujoco.mj_forward(plant.model, plant.data)
                view = cam._build_camera("third_person")
                lens = mujoco.mjv_camera2GLCamera(plant.model, plant.data, view)
                assert 0 < lens.pos[0] < robot.pos()[0], lens.pos
                direction = robot.pos() - lens.pos
                cosine = np.dot(direction, lens.forward) / np.linalg.norm(direction)
                assert cosine > math.cos(math.radians(plant.model.vis.global_.fovy) / 2), lens.pos


@pytest.mark.xdist_group("render")
def test_fast_camera_noise_follows_exposures():
    """Spectator views, depth requests and polling must leave other samples and later randomization alone."""
    from contextlib import closing

    case = load_case("suites/standard/cases/task-14-lot-ackermann-parking.yaml")
    case.robot.options["camera"] = {"noise_std": 9}

    def capture(spectator_first):
        with closing(MujocoPlant(render=False, direct_dev=True)) as plant, closing(Episode(plant, case, seed=13)) as ep:
            # Disable GPU multisample rounding differences so exact pixel equality tests the sensor.
            plant.model.vis.quality.offsamples = 0
            with closing(FastMuJoCoCamera(plant, width=96, height=72, visual_dr=True,
                                          seed=13, backend="classic")) as cam:
                views = ("overhead", "front") if spectator_first else ("front", "overhead")
                frames = cam.render_many(views, depth=True)
                if spectator_first:
                    cam.render("front", depth=True)
                ep.tick()
                rgb, depth = cam.render("front", depth=True)
                assert np.array_equal(rgb, cam.render("front"))
                assert np.count_nonzero(depth) and not np.array_equal(depth, frames["front_depth"])
                assert not np.array_equal(rgb, frames["front"])
                return {**frames, "next_rgb": rgb, "next_depth": depth}, cam.randomize()

    expected, params = capture(False)
    actual, after_polling = capture(True)
    for key in expected:
        assert np.array_equal(actual[key], expected[key]), key
    assert after_polling == params


# ------------------------------------------------------------------
# 2. Gap #1: Gymnasium RTBEnv & RTBVecEnv Pixel Observations
# ------------------------------------------------------------------
@pytest.mark.xdist_group("render")
def test_gym_env_pixel_modes_and_vec_env():
    env = RTBEnv(
        "house@hall/0: go:kitchen",
        robot="turtlebot3",
        obs_mode="dict",
        cameras=("front", "third_person"),
        camera_size=(64, 64),
        visual_dr=True,
        max_steps=5,
    )
    try:
        obs, info = env.reset(seed=0)
        assert isinstance(obs, dict)
        assert "state" in obs and "front" in obs and "third_person" in obs
        assert obs["front"].shape == (64, 64, 3)
        assert obs["third_person"].shape == (64, 64, 3)
        assert float(obs["third_person"].std()) > 5.0

        obs2, reward, term, trunc, info2 = env.step(np.array([0.2, 0.0], dtype=np.float32))
        assert obs2["front"].shape == (64, 64, 3)
        rendered = env.render()
        assert rendered is not None and rendered.shape == (64, 64, 3)
    finally:
        env.close()

    # Batched RGB-D VecEnv
    venv = RTBVecEnv(
        "house@hall/0: go:kitchen",
        num_envs=2,
        robot="turtlebot3",
        obs_mode="rgbd",
        cameras=("third_person",),
        camera_size=(48, 48),
        max_steps=4,
    )
    try:
        vobs, _ = venv.reset(seeds=[0, 1])
        assert isinstance(vobs, dict)
        assert vobs["third_person"].shape == (2, 48, 48, 3)
        assert vobs["third_person_depth"].shape == (2, 48, 48)
        vobs2, rews, terms, truncs, _ = venv.step(np.zeros((2, 2), dtype=np.float32))
        assert vobs2["third_person"].shape == (2, 48, 48, 3)
        assert len(rews) == 2
    finally:
        venv.close()


# ------------------------------------------------------------------
# 3. Gap #1: Step-Locked Camera Recording -> LeRobot v2.1 Dataset + VLA
# ------------------------------------------------------------------
@pytest.mark.xdist_group("render")
def test_step_locked_cameras_lerobot_dataset_and_vla(tmp_path: Path):
    from rtb.core.case_arg import resolve_case

    short_case = resolve_case("house@hall/0: go:kitchen", robot="turtlebot3").model_copy(update={"limit_s": 1.2})
    trial_dir = tmp_path / "trial_cam"
    res = run_step_locked(
        short_case,
        robot="turtlebot3",
        seed=0,
        solver="still",
        out_dir=trial_dir,
        cameras=("front", "third_person"),
        camera_size=(64, 64),
        camera_stride=5,
    )
    assert res["status"] in ("ok", "finished", "limit")
    front_pngs = sorted((trial_dir / "world" / "eyes" / "front").glob("*.png"))
    tp_pngs = sorted((trial_dir / "world" / "eyes" / "third_person").glob("*.png"))
    assert len(front_pngs) >= 2 and len(tp_pngs) >= 2

    # Export to LeRobot v2.1 dataset and verify real image features + RGB stats
    ds_dir = tmp_path / "lerobot_ds"
    ds_meta = export_lerobot_dataset([trial_dir], ds_dir, repo_id="test/visual-rtb", fps=10)
    assert ds_meta["episodes"] == 1
    info = json.loads((ds_dir / "meta" / "info.json").read_text())
    assert info["total_episodes"] == 1
    stats = json.loads((ds_dir / "meta" / "stats.json").read_text())
    assert "observation.images.front" in info["features"]
    assert "observation.images.third_person" in info["features"]
    assert info["features"]["observation.images.front"]["shape"] == [3, 64, 64]
    assert "observation.images.front" in stats
    assert len(stats["observation.images.front"]["mean"]) == 3

    # Mock VLA HTTP server verifying real base64 PNG frames arrive from OpenPIClient
    received: list[dict] = []

    class _MockVLA(BaseHTTPRequestHandler):
        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(n).decode("utf-8"))
            received.append(payload)
            body = json.dumps({"actions": [[0.1, 0.0]]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt, *args):
            pass

    srv = HTTPServer(("127.0.0.1", 0), _MockVLA)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        vla_case = resolve_case("house@hall/0: go:kitchen", robot="turtlebot3").model_copy(update={"limit_s": 0.6})
        eval_res = evaluate_vla(
            vla_case,
            f"http://127.0.0.1:{port}/act",
            protocol="openpi",
            robot="turtlebot3",
            seed=0,
            cameras=("front", "wrist"),
            camera_size=(48, 48),
        )
        assert "score" in eval_res
        assert len(received) >= 1
        imgs = (received[0].get("observation") or {}).get("images") or {}
        assert "base_0_rgb" in imgs and "wrist_0_rgb" in imgs
        assert base64.b64decode(imgs["base_0_rgb"]).startswith(b"\x89PNG")
    finally:
        srv.shutdown()
        srv.server_close()


# ------------------------------------------------------------------
# 4. Gap #1: Visual Counterfactual World-Model Evaluation
# ------------------------------------------------------------------
@pytest.mark.xdist_group("render")
def test_visual_worldmodel_catches_nominal_memorizer():
    mem = evaluate_world_model(
        "suites/standard/cases/task-16-hospital-rush-rounds.yaml",
        predictor="nominal_memorizer",
        seed=0,
        horizon_s=1.5,
        interventions=("mass", "shock"),
        visual=True,
        camera_size=(48, 48),
    )
    assert mem["visual"] is True
    assert mem["diagnosis"] == "counterfactual_blind_memorizer"
    assert mem["metrics"]["visual_psnr_db"] is not None and mem["metrics"]["visual_psnr_db"] > 20.0
    assert mem["metrics"]["visual_cf_sensitivity"] == 0.0

    oracle = evaluate_world_model(
        "suites/standard/cases/task-16-hospital-rush-rounds.yaml",
        predictor="oracle",
        seed=0,
        horizon_s=1.5,
        interventions=("mass", "shock"),
        visual=True,
        camera_size=(48, 48),
    )
    assert oracle["visual"] is True
    assert oracle["metrics"]["visual_psnr_db"] >= 59.0
    assert oracle["metrics"]["visual_cf_sensitivity"] == 1.0


# ------------------------------------------------------------------
# 5. RTB Evasive Car Pursuit + 3D Sedan + Full Solvability
# ------------------------------------------------------------------
def test_standard_evasive_car_pursuit_solvable_and_evades():
    case = load_case("suites/standard/cases/task-28-city-evasive-pursuit.yaml")
    plant = MujocoPlant(render=False, direct_dev=True)
    ep = Episode(plant, case, seed=0)
    try:
        m, d = plant.model, plant.data
        car_bid = next(b for b in range(m.nbody) if "suspect_car" in m.body(b).name)
        # Verify 3D sedan has multi-geom body (chassis + cabin + 4 wheels >= 6 geoms)
        car_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == car_bid]
        assert len(car_geoms) >= 6, f"expected multi-geom 3D sedan, got {len(car_geoms)} geoms"

        r_bid = next(b for b in range(m.nbody) if m.body(b).name.startswith("robot/"))
        prev_car = d.xpos[car_bid].copy()
        prev_t = ep.t
        max_car_spd = 0.0

        # Actively pursue suspect_car with scout_drone using independent yaw tracking
        # Follow the street corridor around Carew Tower (y < 36 -> keep x >= 30.5 on Vine St)
        for _ in range(850):
            if not ep.running:
                break
            rpos = d.xpos[r_bid].copy()
            cpos = d.xpos[car_bid].copy()
            dx, dy = cpos[0] - rpos[0], cpos[1] - rpos[1]
            dist = math.hypot(dx, dy)
            ux, uy = dx / max(dist, 1e-3), dy / max(dist, 1e-3)
            tx = float(cpos[0] - 10.5 * ux)
            ty = float(cpos[1] - 10.5 * uy)
            if rpos[1] < 36.0 and tx < 30.5:
                tx = 30.5
            plant.command(
                {
                    "verb": "move_to_point",
                    "x": tx,
                    "y": ty,
                    "z": 6.0,
                    "yaw": float(math.atan2(dy, dx)),
                },
                "robot",
            )
            ep.run_scripted()
            ep.tick()
            dt = max(ep.t - prev_t, 1e-6)
            spd = float(np.linalg.norm(d.xpos[car_bid][:2] - prev_car[:2])) / dt
            max_car_spd = max(max_car_spd, spd)
            prev_car = d.xpos[car_bid].copy()
            prev_t = ep.t

        res = ep.result("test_pursuit")
        assert max_car_spd > 4.8, f"suspect_car failed to accelerate into evasion (max={max_car_spd:.2f} m/s)"
        assert res["success"] is True, f"task-13 should be solvable by active pursuit; got score={res['score']}"
        check_pass_score(res)
        assert all(m["achieved"] for m in res["partial"]["milestones"])
    finally:
        ep.close()
        plant.close()


# ------------------------------------------------------------------
# 6. RTB Articulated Workshop Bench: Zero Gravity Sag + Live B601 Actuation
# ------------------------------------------------------------------
def test_standard_workshop_articulated_physics_and_partial_credit():
    from rtb.robots.b601 import arm as BARM
    from rtb.robots.b601 import body as B

    case = load_case("suites/standard/cases/task-04-workshop-qa-precision.yaml")
    plant = MujocoPlant(render=False, direct_dev=True)
    ep = Episode(plant, case, seed=0)
    try:
        m, d = plant.model, plant.data
        sw_j = next(j for j in range(m.njnt) if "power_switch" in m.joint(j).name)
        btn_j = next(j for j in range(m.njnt) if "qa_button" in m.joint(j).name)

        # Idle check: button must not sag under gravity
        for _ in range(30):
            ep.tick()
        assert float(d.qpos[m.jnt_qposadr[btn_j]]) < 0.005

        kit = plant.adapters["robot"]
        arm = BARM.Arm(kit.view.pos(), kit.view.yaw())
        sw_pos = d.site_xpos[next(s for s in range(m.nsite) if m.site(s).name == "articulated/power_switch/handle")].copy()
        btn_pos = d.site_xpos[next(s for s in range(m.nsite) if m.site(s).name == "articulated/qa_button/handle")].copy()

        def move_to(xyz):
            obs = kit.observe()["state"]
            q_now = np.array([math.radians(obs[f"{j}.pos"]) for j in B.JOINTS])
            p_loc = arm.local(xyz)
            q_sol = arm.solve("grasp", xyz, BARM.hand_down(math.atan2(p_loc[1], p_loc[0])), q_now)
            if q_sol is not None:
                q_cmd = arm.holding(q_sol)
                plant.command(
                    {"verb": "send_action", "gripper.pos": 0.0, **{f"{j}.pos": float(math.degrees(q_cmd[i])) for i, j in enumerate(B.JOINTS)}},
                    "robot",
                )

        for step in range(250):
            if step < 40:
                move_to(sw_pos + np.array([-0.05, 0.0, 0.06]))
            elif step < 85:
                move_to(sw_pos + np.array([-0.05, 0.0, -0.005]))
            elif step < 145:
                # Sweep the lever under sustained contact. A single 120 mm target jump can skim over the handle.
                x = -0.05 + 0.12 * (step - 84) / 60
                move_to(sw_pos + np.array([x, 0.0, -0.005]))
            elif step < 195:
                move_to(btn_pos + np.array([0.0, 0.0, 0.08]))
            else:
                move_to(btn_pos + np.array([0.0, 0.0, -0.025]))
            ep.tick()

        assert d.qpos[m.jnt_qposadr[sw_j]] >= 0.35
        assert d.qpos[m.jnt_qposadr[btn_j]] >= 0.012
        res = ep.result("test_b601")
        ms = {x["name"]: x["achieved"] for x in res["partial"]["milestones"]}
        assert ms["toggle_power_switch"] is True
        assert ms["press_qa_button"] is True
        assert 0.40 <= res["score"]["value"] <= 0.50  # exact partial credit: 0.9 * (0.25 + 0.25) = 0.45
    finally:
        ep.close()
        plant.close()


# ------------------------------------------------------------------
# 7. RTB Official Suite Registry, Check, Audit, Portable Export & MCP
# ------------------------------------------------------------------
@pytest.mark.xdist_group("render")
def test_standard_suite_registry_check_audit_export_and_mcp(tmp_path: Path):
    suites = list_suites()
    names = {s["name"] for s in suites}
    assert {"standard", "standard-mini", "standard-dynamic", "dexterity", "dynamic_grasp"} <= names
    assert all("version" not in item for item in suites)
    assert suite_info() == suite_info("standard")

    info = suite_info("standard")
    assert info["total_tasks"] == 40
    assert len(info["robots"]) == 13
    assert len(info["worlds"]) == 16
    assert info["tiers"] == {"1": 6, "2": 9, "3": 9, "4": 9, "5": 7}
    assert info["domains"] == {
        "aerial": 6,
        "dexterity": 6,
        "dynamic_manipulation": 4,
        "legged": 6,
        "mobile_manip": 6,
        "perception_and_teams": 6,
        "vehicles": 6,
    }

    # Resolve bench path and validate with rtb check
    bench_full = resolve_suite_bench("standard")
    bench_mini = resolve_suite_bench("standard-mini")
    assert bench_full is not None and bench_mini is not None

    chk_full = check_bench(bench_full)
    assert len(chk_full.trials) == 80  # 40 tasks x 2 seeds
    # Every single canonical RTB trial (including station arms) must have zero N/A
    for t in chk_full.trials:
        assert not t.na, f"RTB task {t.id} should have zero N/A, got {t.na}"

    # Audit standard-mini (14 stratified tasks: 2 per domain across all 7 domains & S0-S6 sensor tiers)
    aud = audit_suite("standard-mini", check_cameras=True)
    assert aud["all_passed"] is True, f"Audit failures: {[r for r in aud['results'] if not r['ok']]}"
    assert aud["total"] == 14 and aud["passed"] == 14

    # Portable .rtb bundle export of standard-mini
    out_rtb = tmp_path / "standard_mini.rtb"
    meta = export_bundle(bench_mini, out_rtb)
    assert out_rtb.is_file() and out_rtb.stat().st_size > 2000
    assert len(meta["files"]) >= 15

    # MCP server exposes 24+ tools including rtb_suite_info & rtb_suite_audit
    tool_names = {t["name"] for t in TOOLS}
    assert len(TOOLS) >= 24
    assert {"rtb_suite_info", "rtb_suite_audit", "rtb_worldmodel_eval"}.issubset(tool_names)

    resp = dispatch_jsonrpc({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": "rtb_suite_info", "arguments": {"suite": "standard"}},
    })
    assert resp is not None and not resp["result"]["isError"]
    payload = json.loads(resp["result"]["content"][0]["text"])
    assert payload["total_tasks"] == 40


# ------------------------------------------------------------------
# 8. Zero-Blender GPU MujocoPlaceCamera for Live Sealed Place Eyes
# ------------------------------------------------------------------
@pytest.mark.xdist_group("render")
def test_mujoco_place_camera_live_eye_streaming(tmp_path: Path):
    case = load_case("suites/standard/cases/task-04-workshop-qa-precision.yaml")
    plant = MujocoPlant(render=True, record_dir=tmp_path, direct_dev=True)
    ep = Episode(plant, case, seed=0)
    try:
        for _ in range(4):
            ep.tick()
        eye = plant.eyes["robot"]
        frame = eye.ready(float("inf"))
        assert frame is not None
        assert frame["format"] == "jpeg"
        assert frame["width"] == 640 and frame["height"] == 480
        raw = base64.b64decode(frame["data"])
        assert raw[:2] == b"\xff\xd8"  # valid JPEG SOI
        rep = eye.report()
        assert rep["frames"] >= 1
        assert rep["device"] == "mujoco_gpu"
    finally:
        ep.close()
        plant.close()
