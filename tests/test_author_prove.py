"""End-to-end tests for `rtb.author`: ~10-line task-owned Python references, fast soundness proofs (`rtb prove` < 60 s)
for BOTH Phase 2 acceptance benchmarks (SO-101 desk-sort AND LeKiwi `go:study, pickup:trash, place:trash>trash_bin`),
and headless Blender-free `rtb see` PNG previews."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
import yaml
from PIL import Image

from rtb.__main__ import main
from rtb.author import prove, see
from rtb.exits import Exit
from rtb.packages.catalog import proof_level_of

REPO = Path(__file__).resolve().parents[1]


def test_prove_fake_engine_with_custom_python_reference_and_cli(tmp_path, capsys):
    """Task-owned ~8-line Python reference proves cleanly via `rtb prove` CLI and admits external case at `reference` level."""
    ref_py = tmp_path / "go_ref.py"
    ref_py.write_text(
        "from rtb.author import AuthorReference, skills\n\n"
        "class GoKitchen(AuthorReference):\n"
        "    def plan(self, scene):\n"
        "        yield skills.go('kitchen')\n",
        encoding="utf-8",
    )
    case_yaml = tmp_path / "custom_go.yaml"
    case_yaml.write_text(yaml.safe_dump({
        "id": "author-go-kitchen",
        "engine": "fake",
        "world": str(REPO / "tests" / "fixtures" / "flat.yaml"),
        "robot": {"name": "point", "spawn": "hall"},
        "say": "Go to the kitchen.",
        "category": ["go"],
        "success": {"held_for": {"seconds": 1, "check": {"inside": {"entity": "robot", "region": "kitchen"}}}},
        "limit_s": 60,
        "seeds": {"dev": [0, 1], "test": [2]},
        "reference": {"kind": "python", "module": "./go_ref.py"},
    }), encoding="utf-8")

    proof_out = case_yaml.with_suffix(".proof.json")
    rc = main(["prove", str(case_yaml), "--seeds", "0,1", "-o", str(proof_out), "--json"])
    assert rc == Exit.PASSED
    rec = json.loads(capsys.readouterr().out)
    assert rec["passed"] is True and rec["proven_by"] == "reference"
    assert all(g["passed"] for g in rec["gates"].values())
    assert proof_out.is_file()
    assert proof_level_of(case_yaml, "point") == "reference"

    # Preview via `rtb see` on fake engine produces a valid PNG
    png = tmp_path / "preview_fake.png"
    rc_see = main(["see", str(case_yaml), "-o", str(png), "--json"])
    assert rc_see == Exit.PASSED and png.is_file()
    im = Image.open(png)
    assert im.size == (640, 480)


@pytest.mark.mujoco
def test_so101_desk_sort_proven_in_under_60s_with_10_line_reference(tmp_path):
    """Phase 2 Acceptance #1: Custom SO-101 desk-sort task with a ~7-line task-owned Python reference proven end-to-end
    in MuJoCo in well under 60 seconds."""
    ref_py = tmp_path / "desk_sort_ref.py"
    ref_py.write_text(
        "from rtb.author import AuthorReference, skills\n\n"
        "class DeskSort(AuthorReference):\n"
        "    def plan(self, scene):\n"
        "        for item in scene.things(tag='sort_target'):\n"
        "            yield skills.station_place(item.name, 'dining_arm_tray')\n",
        encoding="utf-8",
    )
    # Build a custom desk-sort case on house@dining_arm with SO-101 sorting two tagged objects into the tray
    case_yaml = tmp_path / "desk_sort.yaml"
    case_yaml.write_text(yaml.safe_dump({
        "id": "custom-desk-sort-so101",
        "engine": "mujoco",
        "world": "house",
        "robot": {"name": "so101", "spawn": "dining_arm", "yaw": 3.14159265, "options": {"camera": False}},
        "objects": [
            {"name": "red_block", "at": "dining_arm_ahead", "tags": ["sort_target"],
             "shape": "box", "size": [0.04, 0.04, 0.04], "colour": [0.85, 0.12, 0.10], "mass": 0.05},
            {"name": "green_tin", "at": "dining_arm_left", "tags": ["sort_target"],
             "shape": "cylinder", "size": [0.045, 0.055], "colour": [0.15, 0.65, 0.25], "mass": 0.06},
        ],
        "say": "Sort the red block and green tin into the blue tray.",
        "category": ["place"],
        "mission": {
            "goal": {
                "each": {
                    "tag": "sort_target",
                    "check": {
                        "all": [
                            {"inside": {"entity": "$", "region": "dining_arm_tray", "z": [0.87, 0.94]}},
                            {"at_rest": {"entity": "$"}},
                            {"not": {"contact": {"a": "robot", "b": "$"}}},
                        ],
                    },
                },
            },
        },
        "limit_s": 120,
        "seeds": {"dev": [0], "test": [1]},
        "reference": {"kind": "python", "module": "./desk_sort_ref.py"},
    }), encoding="utf-8")

    t0 = time.monotonic()
    rec = prove(case_yaml, seeds=[0], out_path=tmp_path / "desk_sort.proof.json", cheater_cap_s=5.0)
    elapsed = time.monotonic() - t0
    assert rec.passed is True, f"gates={rec.gates}"
    assert rec.proven_by == "reference"
    assert elapsed < 60.0, f"SO-101 proof took {elapsed:.1f}s (must be < 60s)"
    assert rec.band is not None and rec.band.median_s > 0.0

    # Also verify Blender-free MuJoCo `see` renders a real PNG preview of the desk-sort scene!
    png = tmp_path / "desk_sort.png"
    res = see(case_yaml, out_png=png, seed=0, view="overhead", width=320, height=240)
    assert res["ok"] is True and png.is_file()
    assert Image.open(png).size == (320, 240)


@pytest.mark.mujoco
def test_lekiwi_go_pickup_trash_place_bin_proven_in_under_60s(tmp_path):
    """Phase 2 Acceptance #2: Custom mobile-arm task (`go:study, pickup:trash, place:trash>trash_bin`) on LeKiwi with
    a ~9-line task-owned Python reference proven end-to-end in MuJoCo in well under 60 seconds."""
    ref_py = tmp_path / "trash_ref.py"
    ref_py.write_text(
        "from rtb.author import AuthorReference, skills\n\n"
        "class TrashCleanup(AuthorReference):\n"
        "    def plan(self, scene):\n"
        "        yield skills.go('study', hold_s=1.5)\n"
        "        yield skills.pickup('trash', via='living_e', face=180, hold_s=1.5)\n"
        "        yield skills.place('trash', 'kitchen_drop', via='dining_n', face=90)\n",
        encoding="utf-8",
    )
    case_yaml = tmp_path / "trash_cleanup.yaml"
    case_yaml.write_text(yaml.safe_dump({
        "id": "custom-lekiwi-trash",
        "engine": "mujoco",
        "world": "house",
        "robot": {"name": "lekiwi", "spawn": "hall", "yaw": 0.0, "options": {"camera": False}},
        "objects": [
            {"name": "trash", "at": "living", "tags": ["trash"],
             "shape": "cup", "size": [0.05, 0.07], "colour": [0.75, 0.25, 0.15], "mass": 0.05},
        ],
        "say": "Check the study, pick up the trash, and place it in the kitchen drop bin.",
        "category": ["go", "pickup", "place"],
        "mission": {
            "then": [
                {"stage": "visit_study", "check": {"inside": {"entity": "robot", "region": "study"}}, "hold_s": 1},
                {"stage": "pickup_trash", "check": {"held": {"by": "robot", "entity": "trash"}}, "hold_s": 1},
                {"stage": "place_in_bin", "check": {
                    "all": [
                        {"inside": {"entity": "trash", "region": "kitchen_drop", "z": [0.015, 0.065]}},
                        {"at_rest": {"entity": "trash"}},
                        {"not": {"contact": {"a": "robot", "b": "trash"}}},
                    ]
                }, "hold_s": 1},
            ],
        },
        "limit_s": 240,
        "seeds": {"dev": [0], "test": [1]},
        "reference": {"kind": "python", "module": "./trash_ref.py"},
    }), encoding="utf-8")

    t0 = time.monotonic()
    rec = prove(case_yaml, seeds=[0], out_path=tmp_path / "trash.proof.json", cheater_cap_s=5.0)
    elapsed = time.monotonic() - t0
    assert rec.passed is True, f"gates={rec.gates}"
    assert rec.proven_by == "reference"
    assert elapsed < 60.0, f"LeKiwi proof took {elapsed:.1f}s (must be < 60s)"
    assert rec.band is not None and rec.band.median_s > 0.0
