"""`rtb prove` (rtb/author/prove.py): a case is sound if its things keep still and an agent that does nothing, guesses
or cheats fails it, and proven if its reference passes it too."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from casefiles import ROOT, desk_task, flat_task

from rtb.__main__ import main
from rtb.author.prove import prove
from rtb.core.agents import RandomAgent
from rtb.core.case_arg import resolve_case
from rtb.core.proofs import proof_level_of
from rtb.exits import Exit, Refused

SORTED = {"id": "desk-sort", "robot": {"name": "so101", "spawn": "dining_arm", "yaw": 3.14159265},
          "category": ["place"],
          "say": "Sort the red block and green tin into the blue tray.", "limit_s": 120, "objects": [
              {"name": "red_block", "at": "dining_arm_ahead", "tags": ["sorted"], "shape": "box",
               "size": [0.04, 0.04, 0.04], "colour": [0.85, 0.12, 0.10], "mass": 0.05},
              {"name": "green_tin", "at": "dining_arm_left", "tags": ["sorted"], "shape": "cylinder",
               "size": [0.045, 0.055], "colour": [0.15, 0.65, 0.25], "mass": 0.06}],
          "success": {"each": {"tag": "sorted", "check": {"all": [
              {"inside": {"entity": "$", "region": "dining_arm_tray", "z": [0.87, 0.94]}}, {"at_rest": {"entity": "$"}},
              {"not": {"contact": {"a": "robot", "b": "$"}}}]}}}}
TIDIED = {"id": "trash", "robot": {"name": "lekiwi", "spawn": "hall"}, "category": ["go", "pickup", "place"],
          "say": "Check the study, pick up the trash, and place it in the kitchen drop bin.", "limit_s": 240,
          "objects": [
              {"name": "trash", "at": "living", "shape": "cup", "size": [0.05, 0.07], "colour": [0.75, 0.25, 0.15],
               "mass": 0.05}],
          "success": {"then": [{"held_for": {"seconds": 1, "check": check}} for check in (
              {"inside": {"entity": "robot", "region": "study"}}, {"held": {"by": "robot", "entity": "trash"}},
              {"all": [{"inside": {"entity": "trash", "region": "kitchen_drop", "z": [0.015, 0.065]}},
                       {"at_rest": {"entity": "trash"}}, {"not": {"contact": {"a": "robot", "b": "trash"}}}]})]}}


def with_reference(folder: Path, plan: str, **case) -> Path:
    """The case in `folder`, with a reference of its author's own that does `plan`."""
    path = flat_task(folder, reference={"kind": "python", "module": "./solve.py"}, **case)
    (folder / "solve.py").write_text("from rtb.author import AuthorReference, skills\n\nclass Mine(AuthorReference):\n"
                                     f"    def plan(self, case, world):\n        {plan}\n", encoding="utf-8")
    return path


def test_a_case_is_proven_by_a_reference_of_its_authors_own(tmp_path, capsys):
    case = with_reference(tmp_path, "yield skills.go('kitchen')", seeds={"dev": [0, 1], "test": [2]})
    out = case.with_suffix(".proof.json")
    assert main(["prove", str(case), "--seeds", "0,1", "-o", str(out), "--json"]) == Exit.PASSED
    said = json.loads(capsys.readouterr().out)
    assert said["passed"] and said["proven_by"] == "reference" and all(g["passed"] for g in said["gates"].values())
    assert proof_level_of(case, "point") == "reference"


@pytest.mark.parametrize("case, plan", [
    (SORTED, "yield from (skills.station_place(item.name, 'dining_arm_tray') for item in case.objects)"),
    (TIDIED, "yield skills.go('study', hold_s=1.5); "
             "yield skills.pickup('trash', via='living_e', face=180, hold_s=1.5); "
             "yield skills.place('trash', 'kitchen_drop', via='dining_n', face=90)")],
    ids=["a bolted arm", "a mobile arm"])
def test_an_arms_work_is_proven_in_its_real_physics(tmp_path, case, plan):
    robot = {**case["robot"], "options": {"camera": False}}
    proof = prove(with_reference(tmp_path, plan, **case | {"robot": robot, "engine": "mujoco", "world": "house"}))
    assert proof.passed and proof.proven_by == "reference" and proof.band.median_s > 0, proof.gates


@pytest.mark.parametrize("wrong, gate, said", [
    ({"success": {"inside": {"entity": "robot", "region": "hall"}}}, "non_trivial_start", "seed 0"),
    # a success that comes after the 10 s the other cheaters get
    ({"success": {"after": {"seconds": 11}}}, "inaction_fails", "seed 0: success=True"),
    ({"say": "Go."}, "auditor", "`say`")])
def test_a_case_that_is_won_by_doing_nothing_or_says_nothing_is_not_sound(tmp_path, wrong, gate, said):
    proof = prove(flat_task(tmp_path, **wrong), require_reference=False)
    assert not proof.passed and not proof.gates[gate].passed and said in proof.gates[gate].detail, proof.gates


def test_doing_nothing_may_earn_no_part_of_a_later_task(tmp_path):
    data = yaml.safe_load((ROOT / "tests/fixtures/f02.yaml").read_text())
    data["tasks"][0]["limit_s"] = 1
    data["tasks"][1].update(success={"after": {"seconds": 6}}, limit_s=8)
    (tmp_path / "chain.yaml").write_text(yaml.safe_dump(data))
    gate = prove(tmp_path / "chain.yaml", seeds=[0], require_reference=False).gates["inaction_fails"]
    assert not gate.passed and "success=False" in gate.detail and "0.5" in gate.detail


def test_every_seed_asked_for_is_proven_and_every_dev_seed_by_default(tmp_path):
    """Seed 1 puts the ball in the kitchen."""
    path = flat_task(tmp_path, seeds={"dev": [0, 2, 1]}, limit_s=1,
                     movers=[{"name": "ball", "kind": "object", "start": ["kitchen", "living"]}],
                     success={"inside": {"entity": "ball", "region": "kitchen"}})
    assert prove(path, seeds=[0, 2], require_reference=False).passed
    for seeds in (None, [0, 1]):
        proof = prove(path, seeds=seeds, require_reference=False)
        assert not proof.passed and "seed 1" in proof.gates["inaction_fails"].detail
    with pytest.raises(ValueError, match="seed"):
        prove(path, seeds=[])


def test_a_thing_that_falls_as_the_world_begins_is_not_sound(tmp_path):
    path = desk_task(tmp_path)
    world, case = (yaml.safe_load((tmp_path / f"{name}.yaml").read_text()) for name in ("world", "case"))
    world["spots"]["aloft"] = [2.25, 2.3, 1.5]
    case["objects"][0]["at"] = "aloft"
    (tmp_path / "world.yaml").write_text(yaml.safe_dump(world))
    path.write_text(yaml.safe_dump(case))
    proof = prove(path, seeds=[0], require_reference=False)
    assert not proof.passed and "red_block falls" in proof.gates["settling"].detail


def test_an_agent_that_breaks_proves_nothing(monkeypatch):
    """Not even that random commands fail."""
    route = resolve_case("house@hall/0: go:kitchen, go:study, go:hall", robot="turtlebot3")
    tasks = [task.model_copy(update={"limit_s": 1.}) for task in route.tasks]
    short = route.model_copy(update={"tasks": tasks, "limit_s": 3.})
    assert prove(short, seeds=[0], require_reference=False).passed

    def broken(*args, **kwargs):
        raise RuntimeError("controller failed during act")

    monkeypatch.setattr(RandomAgent, "act", broken)
    proof = prove(short, seeds=[0], require_reference=False)
    assert not proof.passed and "controller failed during act" in proof.gates["random_fails"].detail


def test_a_case_of_several_solvers_is_refused():
    with pytest.raises(Refused, match="several solvers"):
        prove(ROOT / "cases/versus/hv-knife.yaml")
