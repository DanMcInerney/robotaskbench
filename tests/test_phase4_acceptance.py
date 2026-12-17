"""Phase 4 End-to-End Acceptance Suite:
1. One smoke-test vehicle per L1 bridge reaches Qualification Ladder Rung 4 live in MuJoCo:
   - `ros2` (`rtb-bridge-ros2`): mobile manipulator
   - `lerobot` (`rtb-bridge-lerobot`): 6-DOF arm
   - `ardupilot` (`rtb-bridge-ardupilot`): quadrotor copter AND Ackermann car
   - `px4` (`rtb-bridge-px4`): VTOL aircraft
   Every vehicle emits a verified `proof.json` whose `ladder_rung4` gate automatically admits it via `rung4_admitted_kits()`.
2. Arbitrary external `.urdf` reaches Rung 4 via `rtb robots import` + `rtb robots doctor` CLI with zero core-RTB edits.
3. A second vehicle family (marine boat) reaches Rung 4 purely as a self-contained package with zero core-RTB edits.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from score_checks import check_pass_score

from rtb.robots.importer import import_robot
from rtb.robots.ladder import qualify_robot
from rtb.trial.trial import rung4_admitted_kits


def test_phase4_acceptance_1_every_l1_bridge_smoke_vehicle_reaches_rung4(tmp_path: Path):
    """All 5 smoke-test vehicles across all 4 L1 bridges reach Rung 4 and auto-admit via `rung4_admitted_kits`."""
    vehicles = [
        ("template:mobile_manipulator", "ros2_mob_manip", "ros2"),
        ("template:arm6dof", "lerobot_arm6", "lerobot"),
        ("template:quadrotor", "ardupilot_copter", "ardupilot"),
        ("template:ackermann_car", "ardupilot_car", "ardupilot"),
        ("template:vtol", "px4_vtol", "px4"),
    ]

    for tpl, name, bridge in vehicles:
        pkg = import_robot(tpl, tmp_path / name, name=name, bridge=bridge)
        rec = qualify_robot(pkg, max_rung=4)
        assert rec.passed is True, f"{name} ({bridge}) failed ladder: {rec.gates}"
        for rung in range(5):
            g = rec.gates[f"ladder_rung{rung}"]
            assert g.passed is True, f"{name} failed ladder_rung{rung}: {g.detail}"
        assert (pkg / "proof.json").is_file()

    # Dynamic Rung 4 admission from proof.json automatically admits all 5 new vehicles!
    admitted = rung4_admitted_kits(tmp_path)
    for _, name, _ in vehicles:
        assert name in admitted


def test_phase4_acceptance_2_arbitrary_external_urdf_cli_import_and_doctor(tmp_path: Path):
    """Arbitrary external URDF imported and qualified to Rung 4 via `rtb robots import` + `rtb robots doctor` CLI."""
    urdf = tmp_path / "custom_ugv.urdf"
    urdf.write_text(
        """<?xml version="1.0"?>
<robot name="custom_ugv">
  <link name="base_link">
    <inertial>
      <origin xyz="0 0 0.08"/>
      <mass value="2.2"/>
      <inertia ixx="0.03" ixy="0" ixz="0" iyy="0.05" iyz="0" izz="0.06"/>
    </inertial>
    <collision>
      <origin xyz="0 0 0.08"/>
      <geometry><box size="0.34 0.24 0.08"/></geometry>
    </collision>
  </link>
</robot>
""",
        encoding="utf-8",
    )
    pkg_dir = tmp_path / "custom_ugv_pkg"

    p_imp = subprocess.run(
        [
            sys.executable, "-m", "rtb", "robots", "import", str(urdf),
            "--out", str(pkg_dir),
            "--locomotion", "diff",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    imp_data = json.loads(p_imp.stdout)
    assert imp_data["ok"] is True
    assert imp_data["robot"] == "custom_ugv"
    assert imp_data["locomotion"] == "diff"

    p_doc = subprocess.run(
        [
            sys.executable, "-m", "rtb", "robots", "doctor", str(pkg_dir),
            "--max-rung", "4",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    doc_data = json.loads(p_doc.stdout)
    assert doc_data["passed"] is True
    assert doc_data["gates"]["ladder_rung4"]["passed"] is True
    assert "custom_ugv" in rung4_admitted_kits(tmp_path)


def test_phase4_acceptance_3_marine_boat_added_with_zero_core_edits(tmp_path: Path):
    """A new marine surface vessel reaches Rung 4 purely as a self-contained robot package."""
    pkg = import_robot("template:boat", tmp_path / "asv_boat", name="asv_boat", bridge="ardupilot")
    rec = qualify_robot(pkg, max_rung=4)
    assert rec.passed is True, f"asv_boat failed ladder: {rec.gates}"
    assert rec.gates["ladder_rung4"].passed is True
    assert "asv_boat" in rung4_admitted_kits(tmp_path)


@pytest.mark.parametrize("camera", [False, pytest.param(True, marks=pytest.mark.manual)])
def test_custom_rover_chain_survives_export_without_the_source_directory(tmp_path: Path, camera: bool):
    """A new Place, user-supplied body and two assignments outside the suite. Check the score on both fast clocks."""
    import yaml

    from rtb.bench.bench import load, plan
    from rtb.core.case_arg import CaseArg
    from rtb.share.bundle import unpack_bundle

    def cli(*args, code=0):
        proc = subprocess.run([sys.executable, "-m", "rtb", *args, "--json"], text=True, capture_output=True)
        assert proc.returncode == code, proc.stderr or proc.stdout
        return json.loads(proc.stdout)

    src = tmp_path / "source"
    src.mkdir()
    urdf = src / "cart.urdf"
    urdf.write_text("""<robot name="cart"><link name="chassis">
      <inertial><origin xyz="0 0 0.08"/><mass value="2.5"/>
        <inertia ixx="0.04" ixy="0" ixz="0" iyy="0.06" iyz="0" izz="0.08"/></inertial>
      <collision><origin xyz="0 0 0.08"/><geometry><box size="0.32 0.22 0.08"/></geometry></collision>
    </link></robot>""")
    cli("robots", "import", urdf, "--out", src / "cart", "--locomotion", "diff")
    cli("create", "Drive down the street to the finish.", "--name", "road", "--out", src,
        "--robot", "./cart", "--no-preview")
    assert cli("check", src / "bench.yaml")["ok"]
    case = src / "case.yaml"
    body = yaml.safe_load(case.read_text())
    chain = {key: body[key] for key in ("id", "engine", "world", "robot", "seeds")}
    chain["tasks"] = [dict(say=f"Drive to the {goal}.", category="go", limit_s=15,
                           success={"inside": {"entity": "robot", "region": goal}}) for goal in ("midpoint", "finish")]
    if camera:
        chain["robot"]["options"] = {"camera": {"width": 320, "height": 240, "hz": 10}}
    single = CaseArg.of(case).content_digest()
    case.write_text(yaml.safe_dump(chain))
    assert CaseArg.of(case).content_digest() != single
    archive = tmp_path / "route.rtb"
    cli("export", src / "bench.yaml", "--out", archive, "--offline")
    src.rename(tmp_path / "moved")
    bench = unpack_bundle(archive, cache_dir=tmp_path / "receiver")
    trials = plan(load(bench))
    assert [t.seed for t in trials] == [0, 1]
    restored = trials[0].case
    if camera:
        # Even a repeat at one worker can change GPU pixels. Only an exact match may win.
        result = cli("sweep", restored, "--camera", "--count", "2", "--workers", "2", "--tune")
        assert result["errors"] == 0 and result["passed"] == 2
        candidate, = result["tuning"]["candidates"]
        assert not candidate["errors"] and result["tuning"]["mismatched_trials"] == 0
        if candidate["first_mismatch"] is not None:
            assert result["workers"] == 1
            assert candidate["changed_fields"] == {"camera": candidate["mismatched_trials"]}
        else:
            assert not candidate["changed_fields"] and not candidate["mismatched_trials"]
        assert len({row["motion_sha256"] for row in result["trials"]}) == 1
        for trial in result["trials"]:
            sensor = trial["camera"]
            assert (sensor["width"], sensor["height"], sensor["hz"]) == (320, 240, 10)
            assert sensor["frames"] == int(trial["sim_time_s"] * 10) + 1
        return
    idle = cli("run", restored, "--clock", "step_locked", "--solver", "still", code=1)
    assert not idle["success"] and idle["score"]["value"] == 0
    active = cli("run", restored, "--clock", "step_locked", "--solver", "auto")
    check_pass_score(active)
    assert len(active["tasks"]) == 2
    batch = cli("sweep", restored, "--solver", "auto", "--seeds", "0,1", "--workers", "2")
    assert batch["errors"] == 0 and batch["passed"] == batch["count"] == 2
    for trial in batch["trials"]:
        assert len(trial["tasks"]) == 2
        for task in trial["tasks"]:
            check_pass_score(task)
        assert trial["score"] == round(sum(t["score"]["value"] for t in trial["tasks"]) / 2, 4)
    assert batch["backend"] == "process" and batch["trials_per_s"] > 0
    serial = cli("sweep", restored, "--count", "2", "--workers", "1")
    for key in ("seed", "motion_sha256", "ticks", "tasks", "safety", "score"):
        assert [r[key] for r in batch["trials"]] == [r[key] for r in serial["trials"]]
    broken = cli("sweep", restored, "--camera", "--count", "1", code=2)
    assert broken["errors"] == 1 and broken["mean_score"] is None
    assert "no camera" in broken["trials"][0]["error"]
    for result, mode in ((idle, "step_locked"), (active, "step_locked"), (batch, "fast_batch")):
        assert result["clock_mode"] == mode and result["leaderboard_eligible"] is False
