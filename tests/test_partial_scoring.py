"""Partial credit: a failed run's progress and score, its weighted `milestones:` and its breakdown, which agree with
the verdict."""

from __future__ import annotations

import math
from contextlib import closing
from types import SimpleNamespace

import numpy as np
import pytest
from casefiles import desk_task
from score_checks import check_pass_score

from rtb.core.agents import Agent, DoNothing
from rtb.core.case import Case, load_case
from rtb.core.checks import State, compile_check
from rtb.core.partial import in_earnest
from rtb.core.referee import PARTIAL_MAX, Referee
from rtb.core.runner import run_episode
from rtb.core.world import MapFile, WorldMap
from rtb.mujoco.plant import MujocoPlant
from rtb.places import PlaceDefinition, PropSpec, save_place_world
from rtb.record.poses import _running
from rtb.robots.importer import import_robot

WORLD = WorldMap(MapFile.model_validate({
    "name": "inline", "spots": {"start": [0.0, 0.0], "mid": [3.0, 0.0], "goal": [6.0, 0.0]},
    "regions": {"mid": {"min": [2.5, -0.5], "max": [3.5, 0.5]}, "goal": {"min": [5.5, -0.5], "max": [6.5, 0.5]}},
    "edges": [["start", "mid"], ["mid", "goal"]]}))
MID = {"inside": {"entity": "robot", "region": "mid"}}
GOAL = {"inside": {"entity": "robot", "region": "goal"}}
DRAWER = {"joint_state": {"entity": "cabinet", "joint": "drawer", "min": 0.20}}
HELD = {"held": {"by": "robot", "entity": "cup"}}


def _milestone(name: str, weight: float, check: dict, latch: bool = True) -> dict:
    return {"name": name, "weight": weight, "check": check, "latch": latch}


def _referee(success: dict, milestones: list[dict], states: list[State]) -> Referee:
    """The referee of these states."""
    ref = Referee(Case.model_validate({
        "id": "partial", "engine": "fake", "world": "house", "say": "Go.", "category": ["go"], "seeds": {"dev": [0]},
        "limit_s": 10.0, "robot": {"name": "point", "spawn": "hall"}, "success": success, "milestones": milestones}),
        WORLD)
    for state in states:
        ref.update(state)
    return ref


def _along(xs, drawer=()) -> list[State]:
    """The robot at each `x`, half a second apart, and the cabinet's drawer drawn as far as `drawer` says."""
    return [State(t=0.5 * k, pos={"robot": np.array([x, 0.0, 0.0])}, radius={"robot": 0.2},
                  extra={"objects": {"cabinet": {"joints": {"drawer": drawer[k - 1] if drawer else 0.0}}}})
            for k, x in enumerate(xs, 1)]


@pytest.mark.parametrize("check, states, progress", [
    (DRAWER, _along([0, 0, 0], (0.0, 0.15, 0.22)), [0.0, 0.75, 1.0]),
    ({"upright": {"entity": "robot", "max_deg": 0.0}},
     [State(t=up, pos={"robot": np.zeros(3)}, extra={"robots": {"robot": {"up_z": up}}}) for up in (0.0, 0.6)],
     [0.0, 0.6]),
])
def test_progress_is_the_share_of_the_way_from_the_start(check, states, progress):
    """A drawer to be drawn 0.20 m, drawn 0.15, is three quarters done."""
    check = compile_check(check, WORLD)
    assert [(check(s), check.progress(s)) for s in states] == [(p == 1.0, pytest.approx(p, abs=1e-4)) for p in progress]


def test_milestones_give_weighted_credit_that_a_slip_back_does_not_take_and_doing_nothing_earns_none():
    success = {"all": [GOAL, DRAWER]}
    milestones = [_milestone("reach_mid", 0.3, MID), _milestone("open_drawer", 0.4, DRAWER),
                  _milestone("reach_goal", 0.3, GOAL, latch=False)]
    idle = _referee(success, milestones, _along([0.0] * 19)).result()
    assert not idle["success"] and idle["score"]["value"] == idle["partial"]["peak_progress"] == 0.0
    # through mid, the drawer half drawn, on toward the goal, and back
    r = _referee(success, milestones, _along([0.0, 3.0, 4.5, 3.0], (0.0, 0.1, 0.1, 0.1))).result()
    assert not r["success"] and 0.50 < r["score"]["progress"] < 0.75
    assert r["score"]["value"] == pytest.approx(PARTIAL_MAX * r["score"]["progress"], abs=1e-3)
    p = r["partial"]
    assert p["method"] == "milestones" and len(p["leaves"]) == 2
    assert p["peak_progress"] > p["final_progress"] and 0.0 < p["progress_auc"] <= p["peak_progress"]
    mid, drawer, _ = p["milestones"]
    assert (mid["achieved"], mid["credit"]) == (True, 1.0)
    assert (drawer["achieved"], drawer["credit"]) == (False, pytest.approx(0.5, abs=1e-3))


def test_a_success_is_full_progress_even_by_a_way_that_skipped_a_milestone():
    """Milestones are the author's guess at the way; the goal's own check is the verdict."""
    milestones = [_milestone("via_mid", 0.5, MID), _milestone("reach_goal", 0.5, GOAL)]
    ref = _referee(GOAL, milestones, _along([0.0, 6.0, 6.0]))
    # while the run goes on, too: what a replay's line and the gym's reward read
    assert ref.holding and ref.progress() == 1.0 and _running(SimpleNamespace(referee=ref))["progress"] == 1.0
    r = ref.result()
    assert r["success"] and r["score"]["value"] == 0.995 and r["score"]["progress"] == 1.0
    assert r["partial"]["final_progress"] == 1.0 and r["partial"]["peak_progress"] == 1.0
    assert r["partial"]["progress_auc"] == pytest.approx(2 / 3, abs=1e-4)  # two ticks of three
    assert [m["achieved"] for m in r["partial"]["milestones"]] == [False, True]


def test_milestones_all_credited_while_the_goal_never_held_are_short_of_full_progress():
    """Each was met at a different time, and the goal needs them together."""
    ref = _referee({"all": [MID, GOAL]}, [_milestone("at_mid", 0.5, MID), _milestone("at_goal", 0.5, GOAL)],
                   _along([0.0, 3.0, 6.0, 6.0]))
    r = ref.result()
    assert not r["success"] and not r["success_reached"] and all(m["achieved"] for m in r["partial"]["milestones"])
    assert r["score"]["progress"] < 1.0 and r["partial"]["peak_progress"] < 1.0 and r["score"]["value"] < PARTIAL_MAX
    live = _running(SimpleNamespace(referee=ref))["progress"]
    assert r["partial"]["final_progress"] == r["score"]["progress"] == live


def test_a_milestone_short_of_its_check_reads_short_unless_all_it_lacks_is_its_holds_time():
    """A hold is time and earns nothing, so declaring the goal as its own milestone changes no score."""
    way = _along([0.0, 6.0, 6.0])
    wait = {"all": [GOAL, {"after": {"seconds": 60}}]}
    r = _referee(wait, [_milestone("there_and_waited", 1.0, wait)], way).result()
    [m] = r["partial"]["milestones"]
    assert not m["achieved"] and 0.99 < m["credit"] < 1.0 and r["score"]["progress"] < 1.0

    hold = {"held_for": {"seconds": 5.0, "check": GOAL}}
    plain, declared = (_referee(hold, ms, way).result() for ms in ([], [_milestone("held", 1.0, hold)]))
    [m] = declared["partial"]["milestones"]
    assert not declared["success"] and not m["achieved"] and m["credit"] == 1.0
    assert declared["score"] == plain["score"] and plain["score"]["value"] == PARTIAL_MAX


def _cup(t: float, x: float, *, resting: bool, touching: bool) -> State:
    """A robot at `x` and a cup a metre off, on its table (`resting`) or off it, as the engine reports contact."""
    return State(t=t, pos={"robot": np.array([x, 0.0, 0.0]), "cup": np.array([1.0, 0.0, 0.0])},
                 radius={"robot": 0.2, "cup": 0.05}, engine_contacts=True,
                 contacts={frozenset(("robot", "cup"))} if touching else set(),
                 extra={"objects": {"cup": {"touching_static": resting}}})


def test_touching_an_object_that_still_rests_on_its_support_is_half_way_to_holding_it():
    held = compile_check(HELD, WORLD)
    walk = [_cup(t, x, resting=True, touching=touching) for t, x, touching in ((0, 0, False), (0.5, 0.375, False),
                                                                              (1, 0.75, True))]
    lifted = _cup(1.5, 0.75, resting=False, touching=True)
    assert [(held(s), held.progress(s)) for s in [*walk, lifted]] == [
        (False, 0.0), (False, pytest.approx(0.25, abs=1e-4)), (False, pytest.approx(0.5, abs=1e-4)), (True, 1.0)]
    grasp, = _referee(HELD, [_milestone("grasp_cup", 1.0, HELD)], walk).result()["partial"]["milestones"]
    assert grasp["achieved"] is False and grasp["peak_credit"] == pytest.approx(0.5, abs=1e-4)


@pytest.mark.parametrize("touched_s, grip", [(0.2, False), (0.8, True)])
def test_a_blow_that_sends_a_thing_flying_is_no_grip(touched_s, grip):
    """A thing knocked off its table touches the hand and nothing else for a moment, as a gripped one does."""
    states = [_cup(t, min(0.75, t), resting=t < 1.0, touching=1.0 <= t < 1.0 + touched_s)
              for t in (0.1 * k for k in range(30))]
    ref = _referee({"held_for": {"seconds": 2.0, "check": HELD}}, [_milestone("grasp_cup", 1.0, HELD)], states)
    grasp, = ref.result()["partial"]["milestones"]
    assert grasp["achieved"] is grip and (grasp["credit"] == 1.0) is grip, grasp


@pytest.mark.parametrize("check, left", [
    ({"inside": {"entity": "cup", "region": "kitchen"}}, {"cup"}),
    ({"all": [HELD, {"inside": {"entity": "cup", "region": "kitchen"}}]}, set()),
    ({"not": {"inside": {"entity": "cup", "region": "kitchen"}}}, set()),
    ({"never": {"inside": {"entity": "cup", "region": "kitchen"}}}, set()),
    ({"each": {"tag": "dish", "check": {"inside": {"entity": "$", "region": "kitchen"}}}}, {"cup", "mug"}),
])
def test_a_thing_is_to_be_left_where_it_belongs_unless_it_is_to_be_held_or_taken_away(check, left):
    asks, _ = in_earnest(check, {}, {"cup": {"dish"}, "mug": {"dish"}, "box": set()}, ["robot"])
    at_rest = {a["at_rest"]["entity"] for a in asks if "at_rest" in a}
    let_go = {a["not"]["contact"]["b"] for a in asks if "not" in a}
    assert at_rest == let_go == left


def test_a_leaf_that_does_not_hold_never_shows_full_progress():
    """Two footprints can overlap with no contact between the bodies."""
    contact = compile_check({"contact": {"a": "robot", "b": "cup"}}, WORLD)
    assert contact(_cup(0.0, 0.0, resting=True, touching=False)) is False
    overlapping, touching = (_cup(t, 0.75, resting=True, touching=t > 0.5) for t in (0.5, 1.0))
    assert contact(overlapping) is False and contact.progress(overlapping) < 1.0
    assert contact(touching) is True and contact.progress(touching) == 1.0


def test_a_delivery_needs_an_uninterrupted_release_of_the_right_object(tmp_path):
    case = load_case(desk_task(tmp_path))
    world = WorldMap.load(case.world)
    target, away = world.region("target_zone").center(), np.array(world.spot("left_pick"))
    target[2] = .79  # a block's middle, on the desk
    goal = compile_check(case.success, world)

    def at(t, *, in_tray=True, held=False):
        pos = {"red_block": target if in_tray else away, "other": target, "robot": away}
        touching = {frozenset(("robot", "red_block"))} if held else set()
        return goal(State(t, pos, contacts=touching, engine_contacts=True))

    assert not any(at(i / 10, in_tray=False) for i in range(10))
    assert not at(1.) and not at(1.1, in_tray=False)
    assert not any(at(i / 10, held=True) for i in range(12, 21))
    assert not any(at(i / 10) for i in range(21, 26)) and not at(2.6, held=True)
    assert not any(at(i / 10) for i in range(27, 47)) and at(4.7)


class _OpensTheBin(Agent):
    """Drives up to the bin, and there, unless it `stops`, takes its hand under the lid's front tab and lifts."""

    def __init__(self, stops: bool = False):
        self.stops, self.there_t = stops, None

    def act(self, obs, state=None):
        if self.there_t is None and obs["pose"][0] > 3.51 and obs["t"] <= 2.5:
            return [{"verb": "move_to_point", "x": 3.36, "y": 3.0}]
        if self.there_t is None:
            self.there_t = obs["t"]
        if self.stops or obs["t"] == self.there_t:
            return [{"verb": "stop"}]
        dt = obs["t"] - self.there_t
        x, z = next(at for until, *at in ((0.7, 3.27, 0.33), (1.5, 3.215, 0.335), (2.5, 3.215, 0.50),
                                          (math.inf, 3.15, 0.62)) if dt < until)
        return [{"verb": "stop"}, {"verb": "move_hand_to", "x": x, "y": 3.0, "z": z}]


def test_a_mobile_manipulator_that_opens_a_bin_scores_over_one_that_only_drives_up_to_it(tmp_path):
    """In MuJoCo, on a hinged lid that the robot itself lifts; doing nothing scores 0."""
    room = save_place_world(PlaceDefinition(
        name="partial_lab", size=(8.0, 8.0), spots={"start": (3.95, 3.0, 0.0)},
        props=[PropSpec(name="trash_bin", kind="lidded_bin", pos=(3.0, 3.0, 0.0), size=(0.34, 0.34, 0.34),
                        params={"damping": 0.2})],
        regions={"approach_zone": {"min": [3.2, 2.5], "max": [3.65, 3.5]}}), tmp_path / "partial_lab.yaml")
    robot = import_robot("template:mobile_manipulator", tmp_path / "mm", name="mm_part")
    opened = {"joint_state": {"entity": "trash_bin", "joint": "lid", "min": 0.35}}
    case = Case.model_validate({
        "id": "open-bin", "engine": "mujoco", "world": str(room), "say": "Drive to the lidded bin and open its lid.",
        "category": ["place"], "seeds": {"dev": [0]}, "limit_s": 7.5,
        "robot": {"name": str(robot), "spawn": "start", "yaw": round(math.pi, 4)}, "success": opened,
        "milestones": [_milestone("approach_bin", 0.4, {"inside": {"entity": "robot", "region": "approach_zone"}}),
                       _milestone("open_lid", 0.6, opened, latch=False)]})
    results = []
    for agent in (DoNothing(), _OpensTheBin(stops=True), _OpensTheBin()):
        with closing(MujocoPlant(render=False)) as plant:
            results.append(run_episode(plant, case, seed=0, agent=agent))
    idle, near, done = results
    assert not idle["success"] and idle["score"]["value"] == 0.0
    assert not near["success"] and 0.30 <= near["score"]["value"] <= 0.45 and near["partial"]["peak_progress"] >= 0.39
    assert near["partial"]["milestones"][0]["achieved"]
    check_pass_score(done)
