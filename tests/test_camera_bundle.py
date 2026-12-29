"""A robot, world and tasks of one's own, played with a camera once a bundle has taken them elsewhere."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

_SPOTS = {"start": [2.5, 6.0, 0.0], "midpoint": [10.0, 6.0, 0.0], "finish": [17.5, 6.0, 0.0]}
_REGIONS = {"midpoint": {"min": [8.5, 4.0], "max": [11.5, 8.0]}, "finish": {"min": [16.0, 4.0], "max": [19.0, 8.0]}}
_EDGES = [["start", "midpoint"], ["midpoint", "finish"]]
ROAD = {"name": "road_street", "spots": _SPOTS, "regions": _REGIONS, "edges": _EDGES, "place": {
    "name": "road_street", "size": [22.0, 12.0], "outdoor": True, "ceiling": False, "floor_material": "concrete_pavement",
    "spots": _SPOTS, "regions": _REGIONS, "edges": _EDGES}}


@pytest.mark.manual
def test_a_rover_of_ones_own_keeps_its_camera_in_a_bundle_and_is_swept_with_it(tmp_path: Path):
    from rtb.bench.bench import load, plan
    from rtb.core.case_arg import CaseArg
    from rtb.share import unpack_bundle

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
    (src / "world.yaml").write_text(yaml.safe_dump(ROAD))
    (src / "bench.yaml").write_text(yaml.safe_dump({
        "name": "road", "robots": ["./cart"], "trials": [{"case": "./case.yaml", "seeds": [0, 1]}]}))
    (src / "case.yaml").write_text(yaml.safe_dump({
        "id": "road", "engine": "mujoco", "world": "./world.yaml", "seeds": {"dev": [0, 1]},
        "robot": {"name": "./cart", "spawn": "start", "yaw": 0.0}, "say": "Drive down the street to the finish.",
        "category": ["go"], "limit_s": 15.0, "success": {"inside": {"entity": "robot", "region": "finish"}}}))
    assert cli("check", src / "bench.yaml")["ok"]
    case = src / "case.yaml"
    body = yaml.safe_load(case.read_text())
    chain = {key: body[key] for key in ("id", "engine", "world", "robot", "seeds")}
    chain["tasks"] = [dict(say=f"Drive to the {goal}.", category="go", limit_s=15,
                           success={"inside": {"entity": "robot", "region": goal}}) for goal in ("midpoint", "finish")]
    chain["robot"]["options"] = {"camera": {"width": 320, "height": 240, "hz": 10}}
    single = CaseArg.of(case).content_digest()
    case.write_text(yaml.safe_dump(chain))
    assert CaseArg.of(case).content_digest() != single
    archive = tmp_path / "route.rtb"
    cli("export", src / "bench.yaml", "--out", archive)
    src.rename(tmp_path / "moved")
    bench = unpack_bundle(archive)
    trials = plan(load(bench))
    assert [t.seed for t in trials] == [0, 1]
    restored = trials[0].case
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
