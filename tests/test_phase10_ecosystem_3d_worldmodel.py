"""Phase 10 tests: Unified DirectDevKit Arm-IK/Grasps, Gymnasium/VecEnv, LeRobot v2.1 Export,
OpenPI/LeRobot VLA Bridges, Interactive 3D Orbit Studio, Counterfactual World-Model Eval & 22-Tool MCP."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
from score_checks import check_pass_score

from rtb.__main__ import main
from rtb.bench.stress import stress_test
from rtb.bench.worldmodel import MockWorldModelServer, evaluate_world_model, render_world_model_report
from rtb.exits import Exit
from rtb.gym import RTBEnv, RTBVecEnv, make_env
from rtb.integrations import (
    LeRobotPolicyClient,
    MockVLAServer,
    OpenPIClient,
    evaluate_vla,
    export_lerobot_dataset,
)
from rtb.mcp import TOOLS, dispatch_jsonrpc
from rtb.record.studio import build_studio_html, collect_studio_bundle
from rtb.trial.step_locked import run_step_locked


# ---------------------------------------------------------------- 1. Unified DirectDevKit Arm-IK & Multi-Task Chains

def test_direct_dev_so101_b601_lekiwi_multitask_zero_docker(tmp_path):
    """SO-101, B601, and LeKiwi pass real jaw-contact manipulation & multi-task chains in zero-Docker step_locked."""
    r_so = run_step_locked(
        "house@dining_arm: find:green_tin, place:green_tin>tray",
        robot="so101",
        solver="auto",
        seed=0,
        out_dir=tmp_path / "so101_mt",
    )
    assert r_so["success"] is True
    check_pass_score(r_so)
    assert r_so["score"]["parts_done"] == 2

    r_b6 = run_step_locked(
        "house@dining_arm: place:red_block>tray",
        robot="b601",
        solver="auto",
        seed=0,
        out_dir=tmp_path / "b601_place",
    )
    assert r_b6["success"] is True
    check_pass_score(r_b6)

    r_lk = run_step_locked(
        "house@hall/0: carry:red_cup>kitchen",
        robot="lekiwi",
        solver="auto",
        seed=0,
        out_dir=tmp_path / "lekiwi_carry",
    )
    assert r_lk["success"] is True
    check_pass_score(r_lk)


def test_direct_dev_so101_stress_test_real_arm_physics():
    """`rtb stress` evaluates bolted SO-101 arm with real DirectDevKit servo & contact physics."""
    rep = stress_test(
        "house@dining_arm: place:red_block>tray",
        robot="so101",
        axes=("shock",),
        seeds=(0,),
        workers=2,
    )
    assert 0.95 <= rep["nominal_score"] < 1.0
    assert rep["axes"]["shock"]["augc"] > 0.5


# ---------------------------------------------------------------- 2. Gymnasium / GIL-Free Multi-Core RTBVecEnv

def test_rtb_env_and_parallel_vec_env_reward_modes():
    """RTBEnv supports dense/stl/milestone/sparse rewards across mobile & arm robots; RTBVecEnv runs parallel envs."""
    for mode in ("dense", "stl", "milestone", "sparse"):
        env = make_env("house@hall/0: go:kitchen", robot="turtlebot3", reward_mode=mode, max_steps=5)
        try:
            obs, info = env.reset(seed=0)
            assert obs.shape == (16,)
            assert info["robot"] == "turtlebot3"
            obs2, rew, term, trunc, info2 = env.step(np.array([0.15, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32))
            assert obs2.shape == (16,)
            assert isinstance(rew, float)
            assert isinstance(term, bool) and isinstance(trunc, bool)
            assert "partial" in info2 and "progress" in info2 and "stl_rho" in info2
        finally:
            env.close()

    # Arm robot RTBEnv check
    arm_env = RTBEnv("house@dining_arm: place:red_block>tray", robot="so101", max_steps=4)
    try:
        obs, _ = arm_env.reset(seed=0)
        assert obs.shape == (16,)
        obs2, rew, _, _, _ = arm_env.step(np.zeros(6, dtype=np.float32))
        assert obs2.shape == (16,) and isinstance(rew, float)
    finally:
        arm_env.close()

    # GIL-free parallel VecEnv with auto_reset
    vec = RTBVecEnv(
        "house@hall/0: go:kitchen",
        num_envs=3,
        robot="turtlebot3",
        max_steps=3,
        auto_reset=True,
    )
    try:
        obs, infos = vec.reset(seed=0)
        assert obs.shape == (3, 16) and len(infos) == 3
        saw_final = False
        for _ in range(4):
            actions = np.tile(np.array([0.15, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32), (3, 1))
            obs, rews, terms, truncs, step_infos = vec.step(actions)
            assert obs.shape == (3, 16) and rews.shape == (3,)
            if any("final_info" in inf for inf in step_infos):
                saw_final = True
        assert saw_final, "RTBVecEnv auto_reset should populate final_info upon truncation"
    finally:
        vec.close()


# ---------------------------------------------------------------- 3. LeRobot v2.1 Dataset Export & VLA Policy Bridges

def test_lerobot_dataset_export_and_cli(tmp_path, capsys):
    """`rtb dataset` exports RTB trial directories into HuggingFace / LeRobot v2.1 layout with stats & metadata."""
    trial_dir = tmp_path / "trial_tb3"
    res = run_step_locked(
        "house@hall/0: go:kitchen",
        robot="turtlebot3",
        solver="auto",
        seed=0,
        out_dir=trial_dir,
    )
    assert res["success"] is True

    ds_dir = tmp_path / "lerobot_ds"
    rc = main(["dataset", str(trial_dir), "-o", str(ds_dir), "--repo-id", "rtb/test-ds", "--json"])
    assert rc == Exit.PASSED
    out = json.loads(capsys.readouterr().out)
    assert out["episodes"] == 1
    assert out["frames"] > 10

    info = json.loads((ds_dir / "meta" / "info.json").read_text(encoding="utf-8"))
    assert info["codebase_version"] == "v2.1"
    assert info["repo_id"] == "rtb/test-ds"
    assert info["total_episodes"] == 1
    assert (ds_dir / "meta" / "episodes.jsonl").is_file()
    assert (ds_dir / "meta" / "tasks.jsonl").is_file()
    assert (ds_dir / "meta" / "stats.json").is_file()
    stats = json.loads((ds_dir / "meta" / "stats.json").read_text(encoding="utf-8"))
    assert "observation.state" in stats and "action" in stats
    chunks = list((ds_dir / "data" / "chunk-000").glob("episode_000000.*"))
    assert len(chunks) == 1


def test_openpi_and_lerobot_vla_bridges_live_http():
    """OpenPI (pi0) and LeRobot HTTP VLA policy bridges talk live to a policy server and run in MuJoCo."""
    from rtb.core.case_arg import resolve_case

    short_case = resolve_case("house@hall/0: go:kitchen", robot="turtlebot3").model_copy(update={"limit_s": 0.6})
    with MockVLAServer() as srv:
        rep_pi = evaluate_vla(short_case, srv.url, protocol="openpi", execute_horizon=4)
        calls_after_pi = len(srv.requests)
        assert calls_after_pi >= 1
        assert rep_pi["robot"] == "turtlebot3"

        rep_lr = evaluate_vla(short_case, srv.url, protocol="lerobot", execute_horizon=4)
        assert len(srv.requests) > calls_after_pi
        assert rep_lr["robot"] == "turtlebot3"


# ---------------------------------------------------------------- 4. Interactive 3D Orbit Perspective Studio Viewer

def test_studio_3d_orbit_html_bundle_and_js_syntax(tmp_path):
    """`rtb studio` emits a zero-CDN interactive 3D orbit viewer with 3D scene walls, named regions, Trial B overlay & valid JS."""
    t_a = tmp_path / "trial_a"
    t_b = tmp_path / "trial_b"
    run_step_locked("house@hall/0: go:kitchen", robot="turtlebot3", solver="auto", seed=0, out_dir=t_a)
    run_step_locked("house@hall/0: go:kitchen", robot="turtlebot3", solver="still", seed=0, out_dir=t_b)

    bundle_a = collect_studio_bundle(t_a)
    bundle_b = collect_studio_bundle(t_b)
    assert bundle_a["schema"] == "rtb-studio-3d"
    assert isinstance(bundle_a["scene"].get("regions"), dict) and len(bundle_a["scene"]["regions"]) > 0
    assert isinstance(bundle_a["scene"].get("boxes"), list) and len(bundle_a["scene"]["boxes"]) > 0

    html = build_studio_html(bundle_a, compare_bundle=bundle_b)
    assert "project3D" in html and "3D Orbit" in html and "2D Top" in html and "rtb fork" in html

    # Verify zero JavaScript syntax errors if node is available
    node_bin = shutil.which("node")
    if node_bin:
        m = re.search(r"<script>(.*)</script>", html, re.S)
        assert m is not None
        js_file = tmp_path / "studio_check.js"
        js_file.write_text(m.group(1), encoding="utf-8")
        proc = subprocess.run([node_bin, "--check", str(js_file)], capture_output=True, text=True)
        assert proc.returncode == 0, f"Studio JS syntax error: {proc.stderr}"


# ---------------------------------------------------------------- 5. Counterfactual World-Model / JEPA Eval & 22-Tool MCP

def test_worldmodel_counterfactual_eval_mobile_arm_and_http(tmp_path, capsys):
    """`rtb worldmodel` separates physically grounded predictors from counterfactual-blind memorizers on mobile & arm robots."""
    # Mobile robot (turtlebot3)
    rep_oracle = evaluate_world_model(
        "house@hall/0: go:kitchen", "oracle", robot="turtlebot3", interventions=("mass", "shock"), horizon_s=2.5
    )
    assert rep_oracle["world_model_score"] == 100.0
    assert rep_oracle["diagnosis"] == "physically_grounded"
    assert rep_oracle["metrics"]["counterfactual_sensitivity"] == 1.0

    rep_mem = evaluate_world_model(
        "house@hall/0: go:kitchen", "nominal_memorizer", robot="turtlebot3", interventions=("mass", "shock"), horizon_s=2.5
    )
    assert rep_mem["metrics"]["nominal_ade_m"] == 0.0
    assert rep_mem["metrics"]["counterfactual_sensitivity"] == 0.0
    assert rep_mem["diagnosis"] == "counterfactual_blind_memorizer"

    rep_cv = evaluate_world_model(
        "house@hall/0: go:kitchen", "constant_velocity", robot="turtlebot3", interventions=("shock",), horizon_s=2.5
    )
    assert rep_cv["world_model_score"] < rep_mem["world_model_score"] < rep_oracle["world_model_score"]
    assert "World-Model Physical Eval" in render_world_model_report(rep_mem)

    # Bolted articulated arm (so101): auto-tracks hand + joints and shocks target object
    rep_arm_or = evaluate_world_model(
        "house@dining_arm: place:red_block>tray", "oracle", robot="so101", interventions=("mass", "shock"), horizon_s=2.5
    )
    rep_arm_mem = evaluate_world_model(
        "house@dining_arm: place:red_block>tray", "nominal_memorizer", robot="so101", interventions=("mass", "shock"), horizon_s=2.5
    )
    assert rep_arm_or["world_model_score"] == 100.0
    assert rep_arm_mem["diagnosis"] == "counterfactual_blind_memorizer"

    # Live HTTP worldmodel:// server + CLI --json
    with MockWorldModelServer() as srv:
        rc = main([
            "worldmodel",
            "house@hall/0: go:kitchen",
            "--robot", "turtlebot3",
            "--predictor", srv.url,
            "--interventions", "shock",
            "--horizon-s", "2.0",
            "-o", str(tmp_path / "wm.json"),
            "--json",
        ])
        assert rc == Exit.PASSED
        cli_rep = json.loads(capsys.readouterr().out)
        assert srv.calls == 2
        assert cli_rep["metrics"]["counterfactual_sensitivity"] > 0.2
        assert (tmp_path / "wm.json").is_file()


def test_mcp_22_tools_worldmodel_and_dataset(tmp_path):
    """MCP server exposes 22 tools including live `rtb_worldmodel_eval` and `rtb_export_dataset`."""
    assert len(TOOLS) >= 22
    names = {t["name"] for t in TOOLS}
    assert {"rtb_export_dataset", "rtb_worldmodel_eval"}.issubset(names)

    wm_resp = dispatch_jsonrpc({
        "jsonrpc": "2.0",
        "id": 101,
        "method": "tools/call",
        "params": {
            "name": "rtb_worldmodel_eval",
            "arguments": {
                "case": "house@hall/0: go:kitchen",
                "robot": "turtlebot3",
                "predictor": "nominal_memorizer",
                "interventions": ["shock"],
                "horizon_s": 2.0,
            },
        },
    })
    assert wm_resp["result"]["isError"] is False
    wm_data = json.loads(wm_resp["result"]["content"][0]["text"])
    assert wm_data["diagnosis"] == "counterfactual_blind_memorizer"

    tdir = tmp_path / "mcp_trial"
    run_step_locked("house@hall/0: go:kitchen", robot="turtlebot3", solver="auto", seed=0, out_dir=tdir)
    ds_resp = dispatch_jsonrpc({
        "jsonrpc": "2.0",
        "id": 102,
        "method": "tools/call",
        "params": {
            "name": "rtb_export_dataset",
            "arguments": {
                "sources": [str(tdir)],
                "out_dir": str(tmp_path / "mcp_ds"),
                "repo_id": "rtb/mcp-unit",
            },
        },
    })
    assert ds_resp["result"]["isError"] is False
    ds_data = json.loads(ds_resp["result"]["content"][0]["text"])
    assert ds_data["episodes"] == 1
    assert (tmp_path / "mcp_ds" / "meta" / "info.json").is_file()
