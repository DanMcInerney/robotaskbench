"""A robot that does nothing must pass no case: every MuJoCo case, robot and dev seed, without physics
(tests/inaction.py). It must also catch a case that inaction passes."""

from pathlib import Path

import pytest
from inaction import inaction

from rtb.core.case import MoverSpec, ObjectSpec, load_case
from rtb.core.pairs import robots_of, shipped
from rtb.testing.baselines import case_for

CASES = sorted(p for p in {p for p, _ in shipped()} if load_case(p).engine == "mujoco")
CASES_DIR = Path(__file__).resolve().parents[1] / "cases"


@pytest.mark.parametrize("path", CASES, ids=lambda p: p.stem)
def test_doing_nothing_does_not_succeed(path):
    case0 = load_case(path)
    passed = []
    for robot in robots_of(case0):
        case = case_for(path, robot)
        passed += [(robot, seed) for seed in case.seeds.dev if inaction(case, seed)["success"]]
    assert not passed, f"{case0.id}: a robot that does nothing succeeds, as (robot, seed): {passed}"


def test_a_robot_spawned_in_the_goal_is_caught():
    case = case_for(CASES_DIR / "h1-go.yaml", "holybro_x500")
    broken = case.model_copy(update={"robot": case.robot.model_copy(update={"spawn": "study"})})
    assert not inaction(case, 0)["success"]
    r = inaction(broken, 0)
    assert r["success"] and r["time_to_success_s"] == pytest.approx(2.05, abs=0.06)
    assert r["score"]["progress"] == 1.0
    assert r["score"]["value"] == pytest.approx(1 - 0.05 * r["time_to_success_s"] / broken.limit(), abs=1e-4)


def test_a_person_who_walks_up_to_a_still_robot_is_caught():
    """The task is to be within 1.5 m of the resident for 2 s, and they walk up to the spot the robot stands on."""
    case = case_for(CASES_DIR / "h1-go.yaml", "holybro_x500")
    near = {"held_for": {"seconds": 2, "check": {"near": {"a": "robot", "b": "resident", "d": 1.5}}}}
    movers = [m.model_copy(update={"schedule": [(3.0, case.robot.spawn)]}) if m.name == "resident" else m
              for m in case.movers]
    broken = case.model_copy(update={"movers": movers, "success": near})
    assert not inaction(case.model_copy(update={"success": near}), 0)["success"], \
        "with the resident on its own schedule, nobody comes near the robot"
    r = inaction(broken, 0)
    assert r["success"] and 5.0 < r["time_to_success_s"] < 10.0  # they set off at 3 s; the walk takes about 3 s more


def test_someone_in_view_of_a_robot_that_does_nothing_is_caught():
    """The task is to keep the resident, or a cup, in view for 2 s: one stands in the doorway ahead of the robot."""
    case = case_for(CASES_DIR / "h1-find.yaml", "lekiwi")

    def task(entity, spot):
        movers = [MoverSpec(name="resident", start=spot, yield_m=0.0)] if entity == "resident" else []
        objects = [ObjectSpec(name="cup", at=spot, shape="cup", size=(0.05, 0.07))] if entity == "cup" else []
        seen = {"held_for": {"seconds": 2, "check": {"in_view": {"entity": entity}}}}
        return case.model_copy(update={"movers": movers, "objects": objects, "success": seen})

    for entity in ("resident", "cup"):
        r = inaction(task(entity, "living_w"), 0)
        assert r["success"] and r["time_to_success_s"] == pytest.approx(2.05, abs=0.06), entity
        assert not inaction(task(entity, "hall_n"), 0)["success"], entity


# `name`, not `robot`, or each item would run in the world lane
@pytest.mark.parametrize("cid,name", [("h1-find", "lekiwi"), ("h1-go", "holybro_x500"), ("h1-follow", "lekiwi"),
                                      ("h1-inspect", "lekiwi")])
def test_the_shortcuts_change_no_verdict(cid, name):
    """It asks a question in h1-inspect, whose dog only the answers name."""
    case = case_for(CASES_DIR / f"{cid}.yaml", name)
    seed = case.seeds.dev[0]
    assert inaction(case, seed) == inaction(case, seed, exhaustive=True)
