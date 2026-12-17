"""Tests for Milestone 8.1: Universal Accurate Partial Scoring, Leaf Breakdowns & Weighted Milestones."""

from __future__ import annotations

import numpy as np
import pytest

from rtb.core.case import Case
from rtb.core.checks import State, compile_check
from rtb.core.referee import PARTIAL_MAX, Referee
from rtb.core.world import MapFile, WorldMap


def _world():
    return WorldMap(MapFile.model_validate({
        "name": "inline",
        "spots": {"start": [0.0, 0.0], "mid": [3.0, 0.0], "goal": [6.0, 0.0]},
        "regions": {
            "mid": {"min": [2.5, -0.5], "max": [3.5, 0.5]},
            "goal": {"min": [5.5, -0.5], "max": [6.5, 0.5]},
        },
        "edges": [["start", "mid"], ["mid", "goal"]],
    }))


def test_joint_state_upright_and_separation_give_exact_continuous_partial_progress():
    """`_JointState`, `_Upright`, and `_Separation` compute exact baseline-normalized partial credit in [0, 1]."""
    w = _world()

    # 1. Articulated drawer joint: starts at 0.0, goal >= 0.20 -> at 0.15 gives exact 0.75 progress!
    jc = compile_check({"joint_state": {"entity": "cabinet", "joint": "drawer", "min": 0.20}}, w)
    s0 = State(t=0.0, pos={"robot": np.zeros(3)}, extra={"objects": {"cabinet": {"joints": {"drawer": 0.0}}}})
    s1 = State(t=0.5, pos={"robot": np.zeros(3)}, extra={"objects": {"cabinet": {"joints": {"drawer": 0.15}}}})
    s2 = State(t=1.0, pos={"robot": np.zeros(3)}, extra={"objects": {"cabinet": {"joints": {"drawer": 0.22}}}})
    assert jc(s0) is False and jc.progress(s0) == pytest.approx(0.0)
    assert jc(s1) is False and jc.progress(s1) == pytest.approx(0.75, abs=1e-4)
    assert jc(s2) is True and jc.progress(s2) == pytest.approx(1.0)

    # 2. Upright recovery: starts tipped at up_z=0.0, goal max_deg=0 (min_up_z=1.0) -> at up_z=0.6 gives 0.60!
    uc = compile_check({"upright": {"entity": "robot", "max_deg": 0.0}}, w)
    u0 = State(t=0.0, pos={"robot": np.zeros(3)}, extra={"robots": {"robot": {"up_z": 0.0}}})
    u1 = State(t=0.5, pos={"robot": np.zeros(3)}, extra={"robots": {"robot": {"up_z": 0.6}}})
    assert uc(u0) is False and uc.progress(u0) == pytest.approx(0.0)
    assert uc(u1) is False and uc.progress(u1) == pytest.approx(0.60, abs=1e-4)

    # 3. Separation: starts at gap 0.5 m, goal >= 2.5 m -> at gap 1.5 m gives exact 0.50!
    sc = compile_check({"separation": {"a": "robot", "b": "hazard", "min_d": 2.5}}, w)
    p0 = State(t=0.0, pos={"robot": np.array([0.0, 0.0, 0.0]), "hazard": np.array([0.5, 0.0, 0.0])})
    p1 = State(t=0.5, pos={"robot": np.array([-1.0, 0.0, 0.0]), "hazard": np.array([0.5, 0.0, 0.0])})
    assert sc(p0) is False and sc.progress(p0) == pytest.approx(0.0)
    assert sc(p1) is False and sc.progress(p1) == pytest.approx(0.50, abs=1e-4)


def test_weighted_milestones_peak_progress_auc_and_leaf_breakdown():
    """Weighted `milestones:` drive accurate latched partial credit + transparent `partial` breakdown, while inaction=0."""
    w = _world()
    case = Case.model_validate({
        "id": "ms-partial-test",
        "engine": "fake",
        "world": "house",
        "say": "Reach mid, open drawer, then reach goal.",
        "category": ["go"],
        "seeds": {"dev": [0]},
        "limit_s": 10.0,
        "robot": {"name": "point", "spawn": "hall"},
        "success": {
            "all": [
                {"inside": {"entity": "robot", "region": "goal"}},
                {"joint_state": {"entity": "cabinet", "joint": "drawer", "min": 0.20}},
            ]
        },
        "milestones": [
            {"name": "reach_mid", "weight": 0.3, "check": {"inside": {"entity": "robot", "region": "mid"}}, "latch": True},
            {"name": "open_drawer", "weight": 0.4, "check": {"joint_state": {"entity": "cabinet", "joint": "drawer", "min": 0.20}}, "latch": True},
            {"name": "reach_goal", "weight": 0.3, "check": {"inside": {"entity": "robot", "region": "goal"}}, "latch": False},
        ],
    })

    # 1. Inaction scores strictly 0.0 (even with milestones)
    ref_idle = Referee(case, w)
    for k in range(1, 20):
        ref_idle.update(State(
            t=k * 0.05,
            pos={"robot": np.array([0.0, 0.0, 0.0])},
            radius={"robot": 0.2},
            extra={"objects": {"cabinet": {"joints": {"drawer": 0.0}}}},
        ))
    res_idle = ref_idle.result()
    assert res_idle["success"] is False
    assert res_idle["score"]["value"] == 0.0
    assert res_idle["partial"]["peak_progress"] == 0.0

    # 2. Robot reaches mid (latched: 0.3 * 1.0 = 0.30), opens drawer halfway (0.4 * 0.5 = 0.20),
    #    and travels halfway to goal (0.3 * 0.545 ≈ 0.1636) -> ~0.6636 progress, never succeeds -> ~0.597 score!
    ref = Referee(case, w)
    # Initial settle at x=0, drawer=0
    ref.update(State(t=0.05, pos={"robot": np.array([0.0, 0.0, 0.0])}, radius={"robot": 0.2},
                     extra={"objects": {"cabinet": {"joints": {"drawer": 0.0}}}}))
    # Pass through mid at x=3.0 (latches reach_mid!), open drawer to 0.10 (50% of 0.20)
    ref.update(State(t=0.50, pos={"robot": np.array([3.0, 0.0, 0.0])}, radius={"robot": 0.2},
                     extra={"objects": {"cabinet": {"joints": {"drawer": 0.10}}}}))
    # Advance to x=4.5 (closer to goal, peak_progress recorded), then slip back to x=3.0
    ref.update(State(t=1.00, pos={"robot": np.array([4.5, 0.0, 0.0])}, radius={"robot": 0.2},
                     extra={"objects": {"cabinet": {"joints": {"drawer": 0.10}}}}))
    ref.update(State(t=1.50, pos={"robot": np.array([3.0, 0.0, 0.0])}, radius={"robot": 0.2},
                     extra={"objects": {"cabinet": {"joints": {"drawer": 0.10}}}}))

    res = ref.result()
    assert res["success"] is False
    assert 0.50 < res["score"]["progress"] < 0.75
    assert res["score"]["value"] == pytest.approx(PARTIAL_MAX * res["score"]["progress"], abs=1e-3)
    p = res["partial"]
    assert p["method"] == "milestones"
    assert p["peak_progress"] > p["final_progress"]  # captured slip-back from x=4.5 -> x=3.0!
    assert 0.0 < p["progress_auc"] <= p["peak_progress"]
    by_name = {m["name"]: m for m in p["milestones"]}
    assert by_name["reach_mid"]["achieved"] is True and by_name["reach_mid"]["credit"] == 1.0
    assert by_name["open_drawer"]["achieved"] is False and by_name["open_drawer"]["credit"] == pytest.approx(0.5, abs=1e-3)
    assert len(p["leaves"]) == 2


# ------------------------------------------------------------------
# Progress agrees with the verdict
# ------------------------------------------------------------------
_MID = {"inside": {"entity": "robot", "region": "mid"}}
_GOAL = {"inside": {"entity": "robot", "region": "goal"}}


def _referee(success, milestones, xs) -> Referee:
    """The referee of a robot stepped along x at `xs`, half a second apart."""
    case = Case.model_validate({
        "id": "progress-agrees", "engine": "fake", "world": "house", "say": "Go.", "category": ["go"],
        "seeds": {"dev": [0]}, "limit_s": 10.0, "robot": {"name": "point", "spawn": "hall"},
        "success": success, "milestones": milestones})
    ref = Referee(case, _world())
    for k, x in enumerate(xs, 1):
        ref.update(State(t=0.5 * k, pos={"robot": np.array([x, 0.0, 0.0])}, radius={"robot": 0.2}))
    return ref


def _result(success, milestones, xs) -> dict:
    """Its result."""
    return _referee(success, milestones, xs).result()


def test_a_success_is_full_progress_even_by_a_way_that_skipped_a_milestone():
    """Milestones are the author's guess at the way to the goal, and the goal's own check is the verdict: a robot at
    the goal that never passed through `mid` has done the whole task. Its breakdown still says which milestone it
    skipped."""
    from types import SimpleNamespace

    from rtb.record.poses import _running

    ref = _referee(_GOAL, [{"name": "via_mid", "weight": 0.5, "check": _MID, "latch": True},
                           {"name": "reach_goal", "weight": 0.5, "check": _GOAL, "latch": True}], [0.0, 6.0, 6.0])
    # while the run goes on, too: what a replay's line and the gym's reward read at a tick where the goal holds
    assert ref.holding and ref.progress() == 1.0 and _running(SimpleNamespace(referee=ref))["progress"] == 1.0
    r = ref.result()
    assert r["success"] and r["score"]["value"] == 0.995
    assert r["score"]["progress"] == 1.0
    assert r["partial"]["final_progress"] == 1.0 and r["partial"]["peak_progress"] == 1.0
    assert r["partial"]["progress_auc"] == pytest.approx(2 / 3, abs=1e-4)  # full for the two ticks of three at the goal
    assert [m["achieved"] for m in r["partial"]["milestones"]] == [False, True]


def test_milestones_all_credited_while_the_goal_never_held_are_short_of_full_progress():
    """Latched milestones can each be met at a different time while the goal needs them together. That run never
    reached the goal, so it shows less than full progress and scores under the most a failed run can."""
    from types import SimpleNamespace

    from rtb.record.poses import _running

    ref = _referee({"all": [_MID, _GOAL]}, [{"name": "at_mid", "weight": 0.5, "check": _MID, "latch": True},
                                            {"name": "at_goal", "weight": 0.5, "check": _GOAL, "latch": True}],
                   [0.0, 3.0, 6.0, 6.0])
    r = ref.result()
    assert not r["success"] and not r["success_reached"]
    assert all(m["achieved"] for m in r["partial"]["milestones"])
    assert r["score"]["progress"] < 1.0 and r["partial"]["peak_progress"] < 1.0
    assert r["partial"]["final_progress"] == r["score"]["progress"]
    assert r["score"]["value"] < PARTIAL_MAX
    # and a replay's line of that tick says what the record says: neither rounds the run up to done
    assert _running(SimpleNamespace(referee=ref))["progress"] == r["score"]["progress"]


def test_a_milestone_short_of_its_check_reads_short_unless_all_it_lacks_is_its_holds_time():
    """A milestone is graded as the goal is. One whose check has a part the robot cannot bring about (a minute
    passing) is not done while that part is false, however complete its other part, and its credit says so beside
    `achieved: false`. One that waits only for its own hold to run is at full credit, since a hold is time and earns
    nothing: declaring the goal as its own milestone changes no score."""
    wait = {"all": [_GOAL, {"after": {"seconds": 60}}]}
    r = _result(wait, [{"name": "there_and_waited", "weight": 1.0, "check": wait, "latch": True}], [0.0, 6.0, 6.0])
    [m] = r["partial"]["milestones"]
    assert not m["achieved"] and 0.99 < m["credit"] < 1.0 and r["score"]["progress"] < 1.0

    hold = {"held_for": {"seconds": 5.0, "check": _GOAL}}
    plain = _result(hold, [], [0.0, 6.0, 6.0])
    declared = _result(hold, [{"name": "at_goal_and_held", "weight": 1.0, "check": hold, "latch": True}],
                       [0.0, 6.0, 6.0])
    [m] = declared["partial"]["milestones"]
    assert not declared["success"] and not m["achieved"] and m["credit"] == 1.0
    assert declared["score"] == plain["score"] and plain["score"]["value"] == PARTIAL_MAX


def _cup_state(t: float, x: float, *, resting: bool, touching: bool) -> State:
    """A robot at `x` and a cup a metre off, on its table (`resting`) or off it, as the engine reports contact."""
    return State(t=t, pos={"robot": np.array([x, 0.0, 0.0]), "cup": np.array([1.0, 0.0, 0.0])},
                 radius={"robot": 0.2, "cup": 0.05}, engine_contacts=True,
                 contacts={frozenset(("robot", "cup"))} if touching else set(),
                 extra={"objects": {"cup": {"touching_static": resting}}})


def test_touching_an_object_that_still_rests_on_its_support_is_half_way_to_holding_it():
    """Coming up to the cup is the reach, and lifting it clear is the hold: a robot that only touches it has done the
    first of the two. A latched grasp milestone keeps no more than that until the cup is held."""
    w = _world()
    held = compile_check({"held": {"by": "robot", "entity": "cup"}}, w)
    walk = [(0.0, 0.0, False, 0.0), (0.5, 0.375, False, 0.25), (1.0, 0.75, True, 0.5)]
    for t, x, touching, progress in walk:
        s = _cup_state(t, x, resting=True, touching=touching)
        assert held(s) is False and held.progress(s) == pytest.approx(progress, abs=1e-4), x
    lifted = _cup_state(1.5, 0.75, resting=False, touching=True)
    assert held(lifted) is True and held.progress(lifted) == 1.0

    case = Case.model_validate({
        "id": "grasp-credit", "engine": "fake", "world": "house", "say": "Lift the cup.", "category": ["pickup"],
        "seeds": {"dev": [0]}, "limit_s": 10.0, "robot": {"name": "point", "spawn": "hall"},
        "success": {"held": {"by": "robot", "entity": "cup"}},
        "milestones": [{"name": "grasp_cup", "weight": 1.0, "latch": True,
                        "check": {"held": {"by": "robot", "entity": "cup"}}}]})
    ref = Referee(case, w)
    for t, x, touching, _ in walk:
        ref.update(_cup_state(t + 0.5, x, resting=True, touching=touching))
    grasp, = ref.result()["partial"]["milestones"]
    assert grasp["achieved"] is False and grasp["peak_credit"] == pytest.approx(0.5, abs=1e-4)


def test_a_leaf_that_does_not_hold_never_shows_full_progress():
    """A leaf measures how far there is to go with a simpler shape than its verdict uses: two footprints can overlap
    with no contact between the bodies. Whatever the distance says, a leaf that does not hold is not complete."""
    contact = compile_check({"contact": {"a": "robot", "b": "cup"}}, _world())
    assert contact(_cup_state(0.0, 0.0, resting=True, touching=False)) is False
    overlapping = _cup_state(0.5, 0.75, resting=True, touching=False)  # footprints meet, the engine reports no contact
    assert contact(overlapping) is False and contact.progress(overlapping) < 1.0
    touching = _cup_state(1.0, 0.75, resting=True, touching=True)
    assert contact(touching) is True and contact.progress(touching) == 1.0
