"""What a proof is worth (rtb/core/proofs.py): it holds for the case, its files and its robot as they were, and a bench
file may refuse a trial with less (`min_proof_level`)."""

from __future__ import annotations

import shutil

import pytest
import yaml
from casefiles import ROOT, flat_task

from rtb.author.prove import prove
from rtb.bench import bench
from rtb.core.case import load_case
from rtb.core.case_arg import CaseArg
from rtb.core.proofs import ProofRecord, proof_level_of
from rtb.exits import Refused


def strict(*cases, level: str = "demonstration", **more):
    return bench.of({"name": "strict", "min_proof_level": level, "trials": [{"case": str(c)} for c in cases], **more})


def test_a_bench_refuses_a_case_with_less_proof_than_it_asks_for(tmp_path):
    """The shipped cases and chains of proven blocks have theirs. One of a person's own has what its proof says."""
    assert bench.plan(strict("h1-go", "house@hall/0: go:kitchen, dock", level="reference", robots=["turtlebot3"]))
    case = flat_task(tmp_path)
    with pytest.raises(Refused, match="below bench min_proof_level 'demonstration'"):
        bench.plan(strict(case))
    prove(case, require_reference=False, out_path=tmp_path / "proof.json")
    assert proof_level_of(case) == "soundness"
    with pytest.raises(Refused, match="below bench min_proof_level 'demonstration'"):
        bench.plan(strict(case))
    ProofRecord(kind="task", target_id="my-go", robot="point", proven_by="demonstration", passed=True,
                content_hash=CaseArg.of(case).content_digest(robot="point")).save(tmp_path / "proof.json")
    assert proof_level_of(case) == "demonstration" and bench.plan(strict(case))


def test_a_proof_ends_with_any_change_to_the_case_its_world_or_its_robot(tmp_path):
    robot = shutil.copytree(ROOT / "tests/fixtures/robots/custom_rover", tmp_path / "rover")
    case = flat_task(tmp_path, robot={"name": "./rover", "spawn": "hall"}, engine="mujoco")
    proof = ProofRecord(kind="task", target_id="my-go", robot="rover", content_hash=CaseArg.of(case).content_digest(),
                        proven_by="demonstration", passed=True)
    path = case.with_suffix(".proof.json")
    for wrong in ({"robot": "another"}, {"target_id": "another"}, {"kind": "match"}, {"passed": False}):
        proof.model_copy(update=wrong).save(path)
        assert proof_level_of(case) == "unproven", wrong
    proof.save(path)
    for file in (case, tmp_path / "flat.yaml", robot / "traits.yaml"):
        was = file.read_bytes()
        file.write_bytes(was + b"\n# edited\n")
        assert proof_level_of(case) == "unproven", file
        file.write_bytes(was)
    assert proof_level_of(case) == "demonstration"
    (robot / "sensor.bin").write_bytes(b"\xff")
    assert proof_level_of(case) == "unproven"


def test_a_shipped_case_that_was_changed_has_not_its_proof_by_its_name(tmp_path):
    data = yaml.safe_load((ROOT / "cases/h1-go.yaml").read_text())
    data["success"] = {"inside": {"entity": "robot", "region": "dining"}}
    (tmp_path / "custom.yaml").write_text(yaml.safe_dump(data))
    assert proof_level_of(ROOT / "cases/h1-go.yaml", "turtlebot3") == "reference"
    for source in (tmp_path / "custom.yaml", load_case(tmp_path / "custom.yaml")):
        assert proof_level_of(source, "turtlebot3") == "unproven"


def test_a_teams_proof_is_of_all_its_robots(tmp_path):
    case = tmp_path / "team.yaml"
    case.write_bytes((ROOT / "suites/standard/cases/task-33-team-dexi-home-retrieve.yaml").read_bytes())
    proof = ProofRecord(kind="task", target_id=load_case(case).id, robot="dexi3", proven_by="reference", passed=True,
                        content_hash=CaseArg.of(case).content_digest())
    proof.save(tmp_path / "proof.json")
    with pytest.raises(Refused, match="below bench min_proof_level"):
        bench.plan(strict(case))
    proof.robot = "dexi3+lekiwi"
    proof.save(tmp_path / "proof.json")
    assert {trial.robot for trial in bench.plan(strict(case))} == {"dexi3+lekiwi"}
