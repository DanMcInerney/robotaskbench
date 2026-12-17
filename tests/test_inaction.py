"""Inaction without physics (rtb/testing/inaction.py): a robot that does nothing must not pass any case.

The referee's success check, run over a robot frozen at its spawn, the movers walking around it and the
objects at their starts, on no engine: every MuJoCo (case, robot) pair on every dev seed. It stands in for the physics
do-nothing (tests/test_cases.py keeps that one on a representative pair and LeKiwi's h1-push, every pair under
RTB_SWEEP=1, for what only physics sees: a robot that drifts while it stands, a body or an object someone pushes).

It must also catch a case that inaction passes: the robot spawned in the goal, a person who walks up to a robot that
stands still and whose task is to be near them.
"""

from pathlib import Path

import pytest

pytest.importorskip("mujoco")

from rtb.core.case import load_case  # noqa: E402
from rtb.core.pairs import robots_of, shipped  # noqa: E402
from rtb.testing.baselines import case_for  # noqa: E402
from rtb.testing.inaction import inaction  # noqa: E402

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
    """h1-go: go to the study, held for 2 s. Spawned in the study, the robot is done without moving."""
    case = case_for(CASES_DIR / "h1-go.yaml", "crazyflie")
    broken = case.model_copy(update={"robot": case.robot.model_copy(update={"spawn": "study"})})
    assert not inaction(case, 0)["success"]
    r = inaction(broken, 0)
    assert r["success"] and r["time_to_success_s"] == pytest.approx(2.05, abs=0.06)
    # the success is the world's, and a success is full progress to every reader of a score, with no exception to
    # remember (until 15 December 2026 this one read 0 beside a score of 1); that the robot never moved is the
    # record's `first_motion_t` to say
    assert r["score"]["progress"] == 1.0
    assert r["score"]["value"] == pytest.approx(1 - 0.05 * r["time_to_success_s"] / broken.limit(), abs=1e-4)


def test_a_person_who_walks_up_to_a_still_robot_is_caught():
    """h1-go with the task 'be within 1.5 m of the resident for 2 s', and the resident sent to the spot the robot
    stands on: they walk up, stop 1.2 m short of a robot that does not move and wait there, so inaction passes."""
    case = case_for(CASES_DIR / "h1-go.yaml", "crazyflie")
    near = {"held_for": {"seconds": 2, "check": {"near": {"a": "robot", "b": "resident", "d": 1.5}}}}
    movers = [m.model_copy(update={"schedule": [(3.0, case.robot.spawn)]}) if m.name == "resident" else m
              for m in case.movers]
    broken = case.model_copy(update={"movers": movers, "success": near})
    assert not inaction(case.model_copy(update={"success": near}), 0)["success"], \
        "with the resident on its own schedule, nobody comes near the robot"
    r = inaction(broken, 0)
    assert r["success"] and 5.0 < r["time_to_success_s"] < 10.0  # they set off at 3 s; the walk takes about 3 s more


def test_someone_in_view_of_a_robot_that_does_nothing_is_caught():
    """h1-find with the task 'keep the resident (or a cup) in view for 2 s': standing 2.4 m ahead in the living room's
    doorway, in the camera's view at the reset (its lines of sight taken as clear), inaction passes it; beside the
    robot, out of the camera's field, never. The robot starts in the hall, facing the living-room door."""
    from rtb.core.case import MoverSpec, ObjectSpec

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


# `name`, not `robot`: inaction runs no engine, so no item here wants LeKiwi's stack, which the world lane gives an item
# parametrised by `robot` (rtb/testing/world_lane.py)
@pytest.mark.parametrize("cid,name", [("h1-find", "lekiwi"), ("h1-go", "crazyflie"), ("h1-follow", "lekiwi"),
                                      ("h1-inspect", "lekiwi")])
def test_the_shortcuts_change_no_verdict(cid, name):
    """The check tree's shortcuts (a check that can never hold is not evaluated, a mover only it names is not
    stepped, a run ends when nothing can change) give the verdict of evaluating every check and mover to the limit.
    h1-inspect asks a question: the referee evaluates its answers every tick, so the dog, which only they name, is
    stepped too."""
    case = case_for(CASES_DIR / f"{cid}.yaml", name)
    seed = case.seeds.dev[0]
    assert inaction(case, seed) == inaction(case, seed, exhaustive=True)
