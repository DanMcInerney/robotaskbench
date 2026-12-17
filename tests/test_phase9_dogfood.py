"""Phase 9 dogfood regression tests: DirectDevKit, AutoAgent, mass-normalized shocks, portable export, fork/diff/studio."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from score_checks import check_pass_score

from rtb.author.copilot import compile_intent, diagnose_and_fix
from rtb.author.see import see
from rtb.bench import bench as B
from rtb.bench.diff import diff_runs
from rtb.bench.stress import stress_test
from rtb.core.case import ShockSpec
from rtb.places.importers import import_desk_photo
from rtb.record.autopsy import autopsy, render_autopsy
from rtb.record.fork import fork_trial
from rtb.share.bundle import export_bundle, unpack_bundle
from rtb.trial.step_locked import run_step_locked


def test_direct_dev_step_locked_fork_diff_and_stress_on_turtlebot3(tmp_path: Path):
    """Built-in Docker-stack kits (turtlebot3) run zero-Docker step_locked, fork, single-trial diff, and stress."""
    orig = tmp_path / "tb3_orig"
    res = run_step_locked("house@hall/0: go:kitchen", robot="turtlebot3", out_dir=orig)
    assert res["success"] is True
    check_pass_score(res)
    assert res["leaderboard_eligible"] is False
    assert res["sim_fidelity_mode"] == "direct_dev_physics"

    # Fork from t=5.0s with `still` vs `auto` and diff single trial folders directly
    f_still = tmp_path / "tb3_still"
    f_auto = tmp_path / "tb3_auto"
    r_still = fork_trial(orig, 5.0, agent="still", out_dir=f_still, extra_s=5.0)
    r_auto = fork_trial(orig, 5.0, agent="auto", out_dir=f_auto)
    assert r_still["success"] is False
    assert r_auto["success"] is True

    d = diff_runs(f_still, f_auto)
    assert d["kind"] == "trial"
    assert d["score_delta"] > 0.5
    assert len(d["fixes"]) == 1

    # Mass-normalized shock stress test on turtlebot3 chain string (deduplicated nominal)
    srep = stress_test("house@hall/0: go:kitchen", robot="turtlebot3", axes=("shock",), seeds=(0,), workers=2)
    assert srep["overall_augc"] >= 0.8
    assert srep["world_model_resilience_index"] >= 80.0
    assert srep["throughput"]["trials"] == 4


def test_realism_shocks_release_xfrc_cleanly(tmp_path: Path):
    """RealismEngine shock wrenches must release immediately after mj_step and never accumulate across ticks."""
    from rtb.core.case import Case, Realism
    from rtb.mujoco.plant import MujocoPlant

    case = Case.model_validate({
        "id": "shock-release-check",
        "engine": "mujoco",
        "world": "house",
        "say": "Verify shock release",
        "category": ["go"],
        "seeds": {"dev": [0]},
        "limit_s": 4.0,
        "robot": {"name": "turtlebot3", "spawn": "hall", "yaw": 0.0},
        "success": {"inside": {"entity": "robot", "region": "kitchen"}},
        "realism": Realism(
            shocks=[ShockSpec(t_s=0.2, duration_s=0.2, entity="robot", accel_g=(0.0, 0.5, 0.0), label="pulse")]
        ).model_dump(),
    })
    plant = MujocoPlant(render=False, direct_dev=True)
    try:
        plant.reset(case, 0)
        # Step through the shock window (0.0 -> 0.5 s) and verify zero residual xfrc afterward
        for _ in range(12):
            plant.step(0.05)
        root_id = plant.adapters["robot"].view.root
        assert float(np.linalg.norm(plant.data.xfrc_applied[root_id])) < 1e-6
        rep = plant.report()["realism_engine"]
        assert len(rep["shocks_fired"]) == 1
        assert rep["shocks_fired"][0]["accel_g"] == [0.0, 0.5, 0.0]
        assert rep["shocks_fired"][0]["entity_mass_kg"] > 0.5
    finally:
        plant.close()


def test_create_portable_export_ego_camera_and_from_desk_file_out(tmp_path: Path):
    """rtb create emits portable alias-free YAML that passes check & .rtb export; see camera != overhead; from-desk -o file."""
    out = tmp_path / "created"
    bp = compile_intent(
        "Sort the red mug on the wooden desk into the open trash bin with a mobile manipulator under lab realism",
        out,
        render_preview=True,
    )
    case_text = Path(bp["case_yaml"]).read_text(encoding="utf-8")
    assert "&id001" not in case_text and "*id001" not in case_text
    assert "world: ./world.yaml" in case_text
    assert "name: ./robot_pkg" in case_text
    assert "red_mug" in case_text

    # rtb check accepts external robot package cleanly
    loaded = B.load(bp["bench_yaml"])
    planned = B.plan(loaded)
    assert len(planned) == 2

    # rtb export bundles the imported robot_pkg into .rtb and unpack + check succeeds
    rtb_path = tmp_path / "created.rtb"
    exp = export_bundle(bp["bench_yaml"], rtb_path)
    assert any(f.startswith("content/robots/robot_pkg/") for f in exp["files"])
    unpacked_bench = unpack_bundle(rtb_path, cache_dir=tmp_path / "cache")
    assert len(B.plan(B.load(unpacked_bench))) == 2

    # rtb see --view camera renders true ego camera (visibly distinct from overhead)
    over_png = tmp_path / "over.png"
    cam_png = tmp_path / "cam.png"
    see(bp["case_yaml"], out_png=over_png, view="overhead", width=160, height=120)
    see(bp["case_yaml"], out_png=cam_png, view="camera", width=160, height=120)
    a_over = np.asarray(Image.open(over_png), dtype=float)
    a_cam = np.asarray(Image.open(cam_png), dtype=float)
    assert float(np.abs(a_over - a_cam).mean()) > 15.0

    # rtb scene from-desk with `-o desk.yaml` writes files cleanly (never creates a `desk.yaml/` dir)
    desk_img = tmp_path / "desk.png"
    im = Image.new("RGB", (160, 120), (210, 190, 160))
    for x in range(30, 60):
        for y in range(40, 80):
            im.putpixel((x, y), (220, 30, 30))
    im.save(desk_img)
    desk_out = tmp_path / "desk_clean.yaml"
    res = import_desk_photo(desk_img, desk_out)
    assert desk_out.is_file() and not desk_out.is_dir()
    assert Path(res["case_yaml"]).is_file()


def test_autopsy_shock_divergence_diagnose_fix_and_studio_nonblocking_export(tmp_path: Path):
    """Autopsy detects shock divergence, draws sparkline filmstrip, diagnose_and_fix proposes fork_t, studio --html exits."""
    trial = tmp_path / "shock_trial"
    (trial / "world").mkdir(parents=True)
    (trial / "trial.json").write_text(json.dumps({"case": {"id": "shock-case"}, "robot": "crazyflie", "seed": 0}))
    (trial / "result.json").write_text(json.dumps({
        "case": "shock-case",
        "robot": "crazyflie",
        "seed": 0,
        "success": False,
        "sim_time_s": 10.0,
        "first_motion_t": 0.5,
        "score": {"value": 0.0, "progress": 0.0},
        "partial": {
            "method": "milestones",
            "peak_progress": 0.35,
            "progress_auc": 0.12,
            "milestones": [{"name": "m1", "weight": 1.0, "credit": 0.0, "peak_credit": 0.35, "achieved": False}],
        },
        "metrics": {"max_speed_mps": 65.0},
        "plant": {"realism_engine": {"profile": "field", "control_delay_ms": 55.0, "shocks_fired": [{"t_s": 2.0, "label": "gust"}]}},
        "stl": {"final": -30.0, "min": -30.0, "max": -2.0},
    }))
    preds = [
        {"t": 0.5, "rho": -5.0, "leaves": {"inside(robot,goal)": -5.0}},
        {"t": 2.0, "rho": -2.0, "leaves": {"inside(robot,goal)": -2.0}},
        {"t": 5.0, "rho": -30.0, "leaves": {"inside(robot,goal)": -30.0}},
    ]
    (trial / "world" / "predicates.jsonl").write_text("\n".join(json.dumps(r) for r in preds) + "\n")

    film = tmp_path / "film.png"
    rep = autopsy(trial, filmstrip_png=film)
    assert rep["diagnosis"] == "shock_divergence"
    assert film.is_file() and film.stat().st_size > 1500
    assert "shock-case" in render_autopsy(rep) and "'id':" not in render_autopsy(rep)

    fix = diagnose_and_fix(trial)
    assert fix["diagnosis"] == "shock_divergence"
    assert len(fix["next_commands"]) >= 1

    # Verify `rtb studio --html` exits cleanly without blocking in HTTPServer!
    html_out = tmp_path / "studio.html"
    proc = subprocess.run(
        [sys.executable, "-m", "rtb", "studio", str(trial), "--html", str(html_out)],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0, proc.stderr
    assert html_out.is_file() and html_out.stat().st_size > 1000


def test_dinner_trial_uses_requested_arm_and_preview_has_clean_json(tmp_path):
    import pytest

    from rtb.core.case import load_case
    from rtb.exits import Refused

    project = compile_intent("Use a B601 DM arm to set the placemat with silverware for dinner",
                             tmp_path / "dinner", render_preview=False)
    case = load_case(project["case_yaml"])
    assert case.kit == "b601" and {obj.name for obj in case.objects} == {"fork", "knife", "spoon"}
    assert case.success["held_for"]["seconds"] == 1.5 and len(project["grading"]) == 1
    with pytest.raises(Refused):
        run_step_locked(case, robot="turtlebot3")
    # Capture actual process stdout, including bytes written after Python tears down.
    cli = [sys.executable, "-m", "rtb"]
    out = subprocess.run([*cli, "see", project["case_yaml"], "-o", str(tmp_path / "sheet.png"),
                          "--view", "sheet", "--json"], capture_output=True, text=True, check=True)
    assert json.loads(out.stdout)["ok"] and (tmp_path / "sheet.png").stat().st_size > 1000
    refused = subprocess.run([*cli, "run", project["case_yaml"], "--robot", "turtlebot3", "--clock", "step_locked",
                              "--json"], capture_output=True, text=True)
    assert refused.returncode == 2 and not refused.stdout and json.loads(refused.stderr)["code"] == "refused"
