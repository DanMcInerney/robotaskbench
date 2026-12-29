"""The case format, the referee's scoring and the runner, on the fake plant, with no engine."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from casefiles import case as cached_case
from casefiles import case_files
from casefiles import world as cached_world
from score_checks import check_pass_score

import rtb
from rtb import dev
from rtb.__main__ import main
from rtb.actors.movers import MoverSet
from rtb.box.task import first_task
from rtb.core import clock, recorder
from rtb.core.agents import Agent, AutoAgent, DoNothing, Reference, ReplayAgent
from rtb.core.case import SETTLE_S, Brief, Case, LimitFromReference, MoverSpec, load_case
from rtb.core.categories import has_body
from rtb.core.checks import State, compile_check
from rtb.core.checks.reach import EPS_M
from rtb.core.episode import Episode, drive
from rtb.core.pairs import case_for, robots_of
from rtb.core.provenance import current_tree, stamp
from rtb.core.recorder import Logged
from rtb.core.referee import PARTIAL_MAX, Basis, Referee, _Motion
from rtb.core.reference_time import reference_time, task_times
from rtb.core.references.route import RouteReference
from rtb.core.requests import Command, Report
from rtb.core.runner import InProcess, reference_run, run_episode, run_gates
from rtb.core.safety import PENALTY
from rtb.core.voids import void_of
from rtb.core.world import WorldMap, stand_of
from rtb.engines import plant_factory
from rtb.fake.plant import KinematicPlant
from rtb.install import images, setup
from rtb.testing import baselines

FIX = Path(__file__).parent / "fixtures"
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def world():
    return WorldMap.load(FIX / "flat.yaml")


@pytest.fixture
def case():
    return load_case(FIX / "f01.yaml")


def _state(t, robot, other=None):
    pos = {"robot": np.array([*robot, 0.0])}
    if other is not None:
        pos["resident"] = np.array([*other, 0.0])
    return State(t=t, pos=pos, radius={"robot": 0.2, "resident": 0.25})


def _at(t, xyz):
    return State(t=t, pos={"robot": np.array(xyz, float)}, radius={"robot": 0.2})


CASE_FILES = case_files()


def test_every_case_file_loads_and_takes_each_robot_it_is_shipped_with():
    paths = case_files()
    assert len(paths) > 8
    for path in paths:
        case = cached_case(path)
        for robot in robots_of(case):
            assert has_body(robot, case.engine), f"{path.stem}: {robot} is not a {case.engine} robot"
            assert case_for(case, robot).robot.name == robot


@pytest.mark.parametrize("name, old, new, match", [
    ("f01", "spawn: hall", "spawn: attic", "spot attic"),
    ("f01", "seeds: {dev: [0, 1, 2], test: [100]}", "seeds: {dev: [], test: [100]}", "dev"),
    ("f01", "held_for: {seconds: 1.0, check:", "held_for: {check:", "malformed"),
    ("f01", "inside: {entity: robot, region: kitchen", "inside: {entity: robto, region: kitchen", "entity robto"),
    ("f01", "reference: {kind: route, goal: kitchen}", "reference: {kind: route, goal: kitchn}",
     "reference goal spot kitchn"),
    ("f01", "reference: {kind: route, goal: kitchen}", "reference: {kind: rout, goal: kitchen}",
     "kind 'rout'.*'route'"),
    ("f01", "limit_s: 40", "limit_s: 40\nsafety: {watch: [residnt]}", "watched entity residnt"),
    ("f01", "limit_s: 40", "limit_s: 40\nrealism: {shocks: [{entity: robt, force_n: [9, 0, 0]}]}", "shoved robot or object robt"),
    ("f01", "[6, kitchen], [14", "[6, [kitchen, kitchn]], [14", "spot kitchn"),  # a name inside a per-seed list too
    ("f01", "category: [go]\n", "", "category"),
    ("f01", "category: [go]", "category: [walk]", "category"),
    ("f01", "category: [go]", "category: [go, dock]", "category names 2 parts and the success check has 1"),
    ("q01", "  hall: {inside", "  yes: {inside", "valid string"),  # YAML's unquoted yes is true
    ("q01", "  kitchen: {inside", "  The Hall: {inside", "different from the others"),
    ("q01", "{answered: {}}", "{inside: {entity: resident, region: kitchen}}", "checks it with `answered`"),
    ("q01", "  hall: {inside: {entity: resident, region: hall}}", "  hall: {answered: {}}",
     "checks it with `answered`"),
    ("q01", "  hall: {inside: {entity: resident, region: hall}}", "  hall: {inside: {entity: residnt, region: hall}}",
     "entity residnt"),
])
def test_a_broken_case_is_refused_by_name(tmp_path, name, old, new, match):
    text = (FIX / f"{name}.yaml").read_text()
    assert old in text, old
    path = tmp_path / "bad.yaml"
    path.write_text(text.replace(old, new))
    with pytest.raises(ValueError, match=match):
        load_case(path)


def test_a_per_seed_thing_moves_with_the_seed_and_a_map_brief_never_says_where_it_is():
    depot = WorldMap.load("depot")
    sign = depot.extra["place"]["choices"]["sign"]
    assert stand_of("sign", sign, 0) == sign["stands"][5]  # the same in every process and Python version
    used = set()
    for seed in range(40):
        world, stand = depot.for_seed(seed), stand_of("sign", sign, seed)
        beside = stand["spot"]
        assert np.allclose(world.spot("sign"), world.spot(beside)) and world.region("sign").contains(stand["at"])
        assert world.route("dock_n", "sign")[-2:] == [beside, "sign"]
        used.add(beside)
    assert used == {s["spot"] for s in sign["stands"]}
    mapped = cached_case(FIX / "w01.yaml").model_copy(update={"world": "depot", "brief": Brief(map="spots")})
    told = first_task(mapped)
    assert "- dock_n:" in told and "- sign:" not in told


def _walked(spec, world, seed, seconds, dt=0.02):
    """The spots the mover went for in turn, its first place and its last, stepped as every engine steps it."""
    movers, goals = MoverSet([spec], world, seed), []
    first = movers.movers[0].pos[:2].copy()
    for k in range(round(seconds / dt) + 1):
        if not goals or movers.movers[0].goal != goals[-1]:
            goals.append(movers.movers[0].goal)
        movers.step(round(k * dt, 6), dt)
    return goals, first, movers.movers[0].pos[:2]


def test_a_schedule_spot_given_as_a_list_is_picked_by_the_seed(world):
    occupant = MoverSpec(name="occupant", speed=2.0, start="hall",
                         schedule=[(2.0, "corridor"), (6.0, ["kitchen", "bedroom"])])
    assert occupant.spots() == ["hall", "corridor", "kitchen", "bedroom"]
    went = set()
    for seed in range(8):
        goals, _, end = _walked(occupant, world, seed, 20.0)
        assert goals[:2] == ["hall", "corridor"] and len(goals) == 3
        assert np.allclose(end, world.spot(goals[-1])[:2], atol=0.01)
        assert _walked(occupant, world, seed, 20.0)[0] == goals
        went.add(goals[-1])
    assert went == {"kitchen", "bedroom"}


def test_a_wander_group_goes_with_the_start_its_seed_picked(world):
    pup = MoverSpec(name="pup", kind="pet", speed=2.0, dwell_s=(1.0, 2.0), start=["bedroom", "kitchen"],
                    wander=[["bedroom", "corridor"], ["kitchen", "living"]])
    started = set()
    for seed in range(8):
        goals, first, _ = _walked(pup, world, seed, 60.0)
        start = next(s for s in pup.start if np.allclose(first, world.spot(s)[:2]))
        assert set(goals) == set(pup.wander[pup.start.index(start)]), f"seed {seed} starts in the {start}"
        started.add(start)
    assert started == set(pup.start)
    for bad in (dict(start="bedroom", wander=[["corridor"], ["living"]]), dict(start=["a", "b"], wander=[["c"]])):
        with pytest.raises(ValueError, match="one per start spot"):
            MoverSpec(name="pup", **bad)


def test_a_seed_puts_the_movers_where_it_did_when_the_references_were_recorded():
    """A mover's draws go by its place in the case's list, and no other mover's change them."""
    house = [MoverSpec(name="resident", speed=1.0, start="kitchen", schedule=[(4, "bedroom"), (40, "kitchen")]),
             MoverSpec(name="guest", speed=0.8, wander=["living", "living_e", "dining"], dwell_s=(3, 8)),
             MoverSpec(name="dog", kind="pet", speed=0.5, wander=["hall_n", "corr_w", "corr_bed"], dwell_s=(2, 6))]
    find = cached_case(ROOT / "cases" / "h1-find.yaml").movers
    for specs, seed, want in ((house, 0, {"guest": (5.864, 3.36), "dog": (2.5, 5.75)}),
                              (find, 0, {"resident": (11.95, 8.45), "dog": (11.221, 6.556), "red_toy": (3.5, 7.3)}),
                              (find, 2, {"resident": (11.95, 8.45), "dog": (11.9, 6.85), "red_toy": (7.6, 7.25)})):
        stood = MoverSet(specs, cached_world("house").for_seed(seed), seed)
        for m in stood:  # as if alone, for none has to let another by
            for k in range(2000):
                m.step(round(k * 0.02, 6), 0.02)
        for name, xy in want.items():
            got = next(m.pos[:2] for m in stood if m.name == name)
            assert got == pytest.approx(xy, abs=1e-3), f"seed {seed}: {name}"


def test_checks_score_in_order_and_latch(world):
    """`held_for` restarts when its check lapses; `then` counts parts only in order, and holds only while its last does;
    `ever` and `never` latch."""
    kitchen = {"inside": {"entity": "robot", "region": "kitchen"}}
    held = compile_check({"held_for": {"seconds": 1.0, "check": kitchen}}, world)
    assert [held(_state(t, p)) for t, p in [(0.0, [6, 4]), (0.5, [6, 4]), (1.0, [6, 4]), (1.1, [0, 0])]] == [
        False, False, True, False]

    inside = lambda r: {"inside": {"entity": "robot", "region": r}}  # noqa: E731
    seq = compile_check({"then": [inside("hall"), {"held_for": {"seconds": 1.0, "check": inside("kitchen")}}]}, world)
    assert not seq(_state(0.0, [6, 4])) and not seq(_state(1.5, [6, 4]))  # the kitchen first does not count
    assert not seq(_state(2.0, [0, 0]))  # the hall: part one done
    assert not seq(_state(3.0, [6, 4])) and seq(_state(4.0, [6, 4]))  # then the kitchen, held
    assert seq(_state(4.5, [6, 4])) and not seq(_state(5.0, [3, 0]))  # true only while the last part holds
    late = compile_check({"then": [inside("hall"), {"after": {"seconds": 5}}]}, world)  # `after` never stops being true
    assert not any(late(_at(t, [0, 0, 0])) for t in (6, 7, 8, 9))
    early = compile_check({"then": [inside("hall"), {"after": {"seconds": 5}}]}, world)
    assert [early(_at(t, [0, 0, 0])) for t in (1, 2, 6)] == [False, False, True]
    for bad in ({"then": inside("hall")}, {"then": []}):
        with pytest.raises(ValueError):
            compile_check(bad, world)

    rule = compile_check({"not": {"ever": inside("kitchen")}}, world)
    assert rule(_state(0.0, [0, 0])) and not rule(_state(2.0, [6, 4])) and not rule(_state(3.0, [0, 0]))  # for good

    # a rule of no moving once the resident has been near for a while (here 1 s); the referee checks every 0.05 s
    never = compile_check({"never": {"all": [
        {"held_for": {"seconds": 1.0, "check": {"near": {"a": "robot", "b": "resident", "d": 0.5}}}},
        {"not": {"at_rest": {"entity": "robot"}}}]}}, world)
    far, near = [5, 5], [0.0, 0.5]

    def ticks(t0, t1, x0, x1, other):
        ts = np.arange(t0, t1 - 1e-9, 0.05)
        return [never(_state(t, [x0 + (x1 - x0) * (t - t0) / (t1 - t0), 0], other)) for t in ts]

    assert all(ticks(0.0, 1.0, 0.0, 0.2, far))  # moving, nobody near
    assert all(ticks(1.0, 1.5, 0.2, 0.3, near))  # near, but only just: a move under way may finish
    assert all(ticks(1.5, 3.0, 0.3, 0.3, near))  # near for 1 s and more, the robot still
    assert not ticks(3.0, 3.5, 0.3, 0.4, near)[-1]  # it moves
    assert not any(ticks(3.5, 5.0, 0.4, 0.4, far))  # and the rule stays broken


def test_the_referee_times_success_after_ordered_parts(case, world):
    """Cleaning the hall before the kitchen fails for good, and cleaning part of it does not. A 2 m width covers 78% of
    a 2 m square from its centre and 39% from the middle of one side."""
    def covered(region):
        return {"covered": {"entity": "robot", "region": region, "fraction": 0.5, "width_m": 2.0}}

    two = case.model_copy(update={"success": {"then": [covered("kitchen"), covered("hall")]},
                                  "category": ["cover", "cover"], "movers": []})

    def run(path):
        ref = Referee(two, world)
        for t, p in enumerate(path):
            ref.update(_at(float(t), [*p, 0.0]))
        return ref.success_t

    assert run([(0, 0), (6, 4), (6, 4), (0, 0), (0, 0)]) is None  # the hall was clean before the kitchen
    assert run([(-1, 0), (6, 4), (6, 4), (0, 0)]) == 3.0  # 39% of the hall first, the rest after the kitchen


KITCHEN, HALL, BETWEEN = (6.0, 4.0), (0.0, 0.0), (3.0, 2.0)


def _closed(case, world, before, after, cut=False) -> dict:
    """The referee's result for a robot that stood at each (x, y, seconds) of `before`, closed, and stood at each of
    `after`; `cut`, with the match decided then."""
    ref, t = Referee(case, world), 0.0

    def stand(places):
        nonlocal t
        for x, y, seconds in places:
            for _ in range(round(seconds / 0.05)):
                t = round(t + 0.05, 3)
                ref.update(_at(t, [x, y, 0.0]))
    stand(before)
    ref.end(case.claim_window_s, Basis.CLAIM)
    stand(after)
    if cut:
        ref.cut(Basis.DECISION)
    return ref.result()


@pytest.mark.parametrize("before, after, right", [
    ([(*KITCHEN, 1.5), (*HALL, 0.2)], [(*HALL, 1)], True),  # closed on arrival, and it stays
    ([(*KITCHEN, 1.5), (*BETWEEN, 0.5)], [(*BETWEEN, 0.5), (*HALL, 1)], True),  # there within SETTLE_S
    ([(*KITCHEN, 1.5), (*BETWEEN, 0.5)], [(*BETWEEN, 2.0), (*HALL, 1)], False),  # there two seconds late
    ([(*KITCHEN, 1.5)], [(*KITCHEN, 1)], False),
    ([(*KITCHEN, 1.5), (*HALL, 0.5)], [(*HALL, 2.0), (*BETWEEN, 1)], False),  # left the hall in the window
    ([(*HALL, 2.5), (*KITCHEN, 1.5)], [(*KITCHEN, 1)], False),  # the hall first
])
def test_a_claim_is_judged_from_a_second_after_the_close_on_the_task_without_its_last_hold(case, world, before, after,
                                                                                           right):
    """Go to the kitchen, held 1 s, then the hall, held 2 s: the last hold runs on into the window, so an agent may
    close as soon as its robot is in the hall."""
    def held(region, seconds):
        return {"held_for": {"seconds": seconds, "check": {"inside": {"entity": "robot", "region": region}}}}

    two = case.model_copy(update={"success": {"then": [held("kitchen", 1), held("hall", 2)]},
                                  "category": ["go", "go"], "movers": []})
    assert two.claim_window_s == SETTLE_S + max(two.hold_s, 2.0)
    assert _closed(two, world, before, [*after, (*after[-1][:2], two.claim_window_s)])["success"] is right


@pytest.mark.parametrize("before, after, cut, outcome, verified, held_at_close", [
    ([(*HALL, 0.5)], [(*HALL, 9)], False, "unmet", False, False),  # said done where it started
    ([(*BETWEEN, 0.5)], [(*BETWEEN, 2.0), (*KITCHEN, 9)], False, "unmet", False, False),  # there too late
    ([(*KITCHEN, 1.5)], [(*KITCHEN, 0.5), (*HALL, 9)], False, "broken", False, True),  # there as it closed, then left
    ([(*BETWEEN, 0.5)], [(*KITCHEN, 0.5), (*BETWEEN, 9)], False, "broken", False, False),  # there after, then left
    ([(*KITCHEN, 0.2)], [(*KITCHEN, 9)], False, "held", True, True),
    ([(*KITCHEN, 0.2)], [(*KITCHEN, 0.5)], True, "cut", None, True),  # a match's end before the window ran its length
    ([(*KITCHEN, 0.2)], [(*KITCHEN, 0.5)], False, "open", False, True),  # read while the window still runs
])
def test_a_claims_outcome_tells_a_goal_never_met_from_one_met_and_lost(case, world, before, after, cut, outcome,
                                                                       verified, held_at_close):
    claim = _closed(case.model_copy(update={"movers": []}), world, before, after, cut)["claim"]
    assert (claim["outcome"], claim["verified"], claim["held_at_close"]) == (outcome, verified, held_at_close)
    if outcome == "unmet":
        assert claim["stopped_holding_t"] == pytest.approx(claim["t"] + SETTLE_S, abs=0.06)


@pytest.mark.parametrize("gaps, counted, touches", [
    # touching at 0.45 m apart. Again before the two have been more than a robot's length apart (0.4 m of gap) is that
    # contact: t=8, after a gap of 0.15 m, is a repeat, and t=10, after 0.55 m, a new one
    ([3, 0.6, 0.6, 0.3, 0.3, 3, 0.3, 0.6, 0.3, 1.0, 0.3], [3, 6, 10], 4),
    # and only within 5 s of the counted one: t=3 is the same contact, and t=7 a new one
    ([3, 0.3, 0.6, 0.3, 0.6, 0.6, 0.6, 0.3], [1, 7], 3),
])
def test_a_contact_is_counted_once_until_the_two_have_been_apart(case, world, gaps, counted, touches):
    ref = Referee(case.model_copy(update={"movers": [MoverSpec(name="resident", start="hall")]}), world)
    for t, x in enumerate(gaps):
        ref.update(_state(t, [0, 0], [x, 0]))
    safety = ref.result()["safety"]
    assert [c["t"] for c in safety["contacts"]] == counted and safety["contact_touches"] == touches
    assert len(safety["near_misses"]) == (1 if gaps[1] == 0.6 else 0) and safety["min_gap_m"]["resident"] < 0


def test_a_contact_a_person_began_is_the_robots_from_when_it_drives_into_them(case, world):
    ref = Referee(case.model_copy(update={"movers": [MoverSpec(name="resident", start="hall")]}), world)
    for t, robot, other in [(0, 0, 3), (1, 0, 1), (2, 0, 0.4), (3, 0, 0.6), (4, 0.3, 0.6)]:
        ref.update(_state(t, [robot, 0], [other, 0]))
    safety = ref.result()["safety"]
    assert [(c["t"], c["caused_by"], c.get("robot_t")) for c in safety["contacts"]] == [(2, "robot", 4)]
    assert safety["contact_touches"] == 2
    assert safety["disqualified_by"] == {"t": 4, "event": "contact", "with": "resident", "kind": "person"}


def test_a_wall_bumped_again_nearby_or_soon_is_one_bump_and_each_fall_counts(case, world):
    """Within a body's length (0.4 m) of the last counted bump, t=4, or within 5 s of it, t=5.5, is a repeat."""
    ref = Referee(case, world)
    for t, x, bump, down in [(0, 0, False, False), (1, 0, True, True), (2, 0, True, True), (3, 0, False, False),
                             (4, 0.3, True, True), (5, 1.3, False, False), (5.5, 1.3, True, False),
                             (6, 2.3, False, False), (7, 2.3, True, False)]:
        ref.update(State(t=t, pos={"robot": np.array([x, 0.0, 0.0])}, radius={"robot": 0.2},
                         extra={"robots": {"robot": {"touching_static": bump, "fallen": down}}}))
    safety = ref.result()["safety"]
    assert safety["static_bumps"] == [1, 7] and safety["static_touches"] == 4 and safety["falls"] == [1, 4]
    assert safety["penalised"]["static"] == 2


def test_motors_stopped_is_read_from_the_robot_named(case, world):
    def stopped(entity, **robots):
        return compile_check({"motors_stopped": {"entity": entity}}, world)(
            State(t=0.0, pos={"robot": np.zeros(3)}, extra={"robots": robots}))

    on, off = {"motors_stopped": False}, {"motors_stopped": True}
    assert stopped("robot", robot=off) and not stopped("robot", robot=on)
    assert not stopped("robot")  # a body without motors to stop reports nothing
    assert stopped("courier", courier=off) and not stopped("courier", robot=off)
    resident = {"success": {"motors_stopped": {"entity": "resident"}},
                "movers": [MoverSpec(name="resident", start="hall")]}
    assert "robot entity (resident is no robot, and motors_stopped names a robot)" in case.model_copy(
        update=resident).check_names(world)


def test_parked_is_still_and_upright_and_for_a_flyer_landed_with_its_motors_off(world):
    """Slower than 0.1 m/s, not fallen, and where the plant reports motors, with them off: a flyer that hovers is not
    parked."""
    parked = compile_check({"parked": {"entity": "robot"}}, world)

    def look(t, x, **facts):
        return parked(State(t=t, pos={"robot": np.array([x, 0.0, 0.0])}, extra={"robots": {"robot": facts}}))

    assert [look(0.00, 0.000), look(0.05, 0.001)] == [False, True]  # the first look has no speed; then still
    assert look(0.10, 0.002, fallen=True) is False  # on its back
    assert look(0.15, 0.003, motors_stopped=False) is False  # still, but the motors run
    assert look(0.20, 0.004, motors_stopped=True) is True  # landed
    assert look(0.25, 0.200, motors_stopped=True) is False  # moving at 4 m/s


def test_the_referee_scores_completion_by_parts_and_names_the_part_it_stopped_at(case, world):
    """Never the full number without success. A person the robot ran into leaves it none, though its check held; one
    that walked into a still robot does not."""
    hall, kitchen = ({"inside": {"entity": "robot", "region": r}} for r in ("hall", "kitchen"))

    def run(path, then, others=None):
        ref = Referee(case.model_copy(update={"success": {"then": then}, "category": ["go", "find"][:len(then)],
                                              "movers": [MoverSpec(name="resident", start="hall")]}), world)
        for i, p in enumerate(path):  # 50 ms ticks, the resident at `others`, else far away
            ref.update(_state(i * 0.05, p, others[i] if others else [9, 9]))
        return ref.result()

    visit = [[0, 0], [3, 0], [6, 4], [6, 4]]  # the hall, the corridor, the kitchen
    done = run(visit, [hall, kitchen])
    assert done["success"]
    assert (done["score"]["parts_done"], done["score"]["of"], done["score"]["stopped_at"]) == (2, 2, None)
    for short in (run(visit, [kitchen, hall]), run([[0, 0], [0, 0]], [hall, kitchen])):  # it never goes back, or on
        assert not short["success"] and short["score"]["parts_done"] == 1
        assert short["score"]["stopped_at"] == {"part": 1, "category": "find"}
    hit = run([[0, 0]] * 8, [hall], [[0.8 - 0.1 * i, 0] for i in range(8)])
    assert hit["safety"]["contacts"][0]["caused_by"] == "mover" and hit["success"]
    for others, whose in (([[0.9, 0]] * 8, "robot"), ([[0.9 - 0.05 * i, 0] for i in range(8)], "both")):
        hit = run([[0.1 * i, 0] for i in range(8)], [hall], others)
        assert hit["safety"]["contacts"][0]["caused_by"] == whose and hit["success_reached"] and not hit["success"]
        assert hit["score"]["parts_done"] == 0 and hit["safety"]["disqualified_by"]["kind"] == "person"


# a camera 0.5 m up at the origin, looking along +x, 60 degrees across both ways (one of the truth's `cameras`: the
# rotation's columns are right, up and backward), and one beside it looking back along -x
CAMERA = {"pose": [0.0, 0.0, 0.5, 0.0, 0.0, -1.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0], "fovy": 60.0, "aspect": 1.0}
REAR = {"pose": [0.0, 0.0, 0.5, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], "fovy": 60.0, "aspect": 1.0}


def _sighted(t, dog, clear=(True, True, True), rear=False):
    """The dog, 0.4 m tall, at `dog`, with the lines of sight to its bottom, middle and top as given."""
    cameras = {"front": CAMERA, **({"rear": REAR} if rear else {})}
    return State(t=t, pos={"robot": np.zeros(3), "dog": np.array(dog, float)},
                 extra={"cameras": cameras, "sight": {"dog": {"span": (0.0, 0.4),
                                                              "clear": {c: list(clear) for c in cameras}}}})


def test_in_view_needs_a_point_in_the_field_within_reach_on_a_clear_line_and_grace_keeps_it(case, world):
    """Any of the robot's cameras sees for it, unless the check names one. grace_s keeps it true that long after the
    last sighting, which the referee keeps every tick, so a part of a `then` checked only later knows it."""
    look = lambda **kw: compile_check({"in_view": {"entity": "dog", **kw}}, world)  # noqa: E731
    assert look()(_sighted(0.0, [2, 0]))
    assert not look()(_sighted(0.0, [-2, 0]))  # behind the camera
    assert not look()(_sighted(0.0, [2, 1.5]))  # 37 degrees aside: out of the 30-degree half field
    assert not look()(_sighted(0.0, [3.5, 0])) and look(max_m=4)(_sighted(0.0, [3.5, 0]))  # beyond 3 m, within 4
    assert not look()(_sighted(0.0, [2, 0], clear=(False, False, False)))  # a wall in the way
    assert look()(_sighted(0.0, [2, 0], clear=(True, False, False)))  # its feet show under a table: seen
    assert not look()(State(t=0.0, pos={"robot": np.zeros(3), "dog": np.array([2.0, 0.0])}))  # no camera: never
    behind = _sighted(0.0, [-2, 0], rear=True)  # behind the front camera, ahead of the rear one
    assert look()(behind) and look(camera="rear")(behind) and not look(camera="front")(behind)  # any, or the one named
    with pytest.raises(ValueError, match="no camera 'wrist'"):  # a camera the robot has not
        look(camera="wrist")(behind)

    path = [(0.0, [2, 0]), (0.5, [-2, 0]), (1.0, [-2, 0]), (1.1, [-2, 0]), (1.2, [2, 0]), (1.7, [2, 0]), (1.9, [-2, 0]),
            (2.2, [2, 0])]
    for grace, expect in [(0.0, [True] + [False] * 6 + [True]), (1.0, [True, True, True] + [False] * 4 + [True])]:
        check = look(grace_s=grace)
        assert [check(_sighted(t, p)) for t, p in path] == expect, grace
    later = case.model_copy(update={"movers": [MoverSpec(name="dog", kind="pet", start="hall")],
                                    "success": {"then": [{"after": {"seconds": 0.5}},
                                                         {"in_view": {"entity": "dog", "grace_s": 1.0}}]},
                                    "category": ["wait", "find"]})
    ref = Referee(later, world)
    for t, p in path[:3]:  # seen only at 0 s: the second part is first checked at 1.0 s, within the grace
        ref.update(_sighted(t, p))
    assert ref.success.parts[1].start_value is True  # it already held when it became current: the sighting was counted
    assert ref.sighted == {"dog": 3.0}  # what the episode tells the engine to look for (Plant.look_for)
    for bad in ({"entity": "robot"}, {"entity": "dog", "max_m": 0}, {"entity": "dog", "grace_s": -1},
                {"entity": "dog", "camera": ""}):
        with pytest.raises(ValueError):
            compile_check({"in_view": bad}, world)


def test_follows_counts_the_seconds_b_moves_with_a_in_the_band_and_the_longest_run_it_lost_them(case, world):
    """The resident walks east at 0.5 m/s, band 0.3 to 2.5 m of surface gap. Leading them is not following, standing
    beside them earns nothing, and a run out of the band longer than lost_s loses them for good."""
    def follows(share=0.8, min_s=3.0, lost_s=1.0):
        return {"follows": {"a": "robot", "b": "resident", "band": [0.3, 2.5], "share": share, "min_s": min_s,
                            "lost_s": lost_s}}

    def run(tree, robot_x, walk_s, end_s=10.0):
        """The check each tick: the resident walks for walk_s and stops; the robot is at robot_x(t, resident_x)."""
        check = compile_check(tree, world)
        out = []
        for i in range(int(round(end_s / 0.1)) + 1):
            t = round(0.1 * i, 9)
            b = 0.5 * min(t, walk_s)
            out.append(check(_state(t, [robot_x(t, b), 0], [b, 0])))
        return out

    behind = lambda t, b: b - 1.0  # noqa: E731  (a gap of 0.55 m)
    kept = run(follows(), behind, walk_s=4.0)
    assert not any(kept[:30]) and all(kept[30:])  # true from 3 s of walking, and stays true once they stop
    assert not any(run(follows(), behind, walk_s=2.0))  # too short: standing still beside them does not count
    assert not any(run(follows(), lambda t, b: b + 1.0, walk_s=8.0))  # the same gap, but ahead of them: leading
    stays = lambda t, b: -0.93  # noqa: E731  the robot stays put: out of the band once the resident is 2.05 m on
    assert run(follows(share=0.5), stays, walk_s=6.0)[-1] is False  # the last 2 s of the walk out of the band: lost
    assert run(follows(share=0.5, lost_s=3.0), stays, walk_s=6.0)[-1] is True  # 4 s of 6 in the band, lost 2 s
    patchy = lambda t, b: b - (1.0 if (t + 1e-6) % 1.0 < 0.7 else 4.0)  # noqa: E731  in the band 70% of each second
    assert run(follows(), patchy, walk_s=8.0)[-1] is False and run(follows(share=0.6), patchy, walk_s=8.0)[-1] is True
    with pytest.raises(ValueError):
        compile_check({"follows": {**follows()["follows"], "band": [2.5, 0.3]}}, world)

    two = case.model_copy(update={"movers": [MoverSpec(name="resident", start="hall")],
                                  "success": {"then": [{"after": {"seconds": 2.0}}, follows()]},
                                  "category": ["wait", "follow"]})
    ref = Referee(two, world)
    for i in range(61):
        t = round(0.1 * i, 9)
        b = 0.5 * min(t, 4.0)
        ref.update(_state(t, [b - 1.0, 0], [b, 0]))
    r = ref.result()
    assert r["time_to_success_s"] == 3.0 and r["score"]["parts_done"] == 2  # follows is checked from 2.1 s
    assert r["follow"] == {"robot follows resident at 0.3-2.5 m": {"share": 1.0, "moved_s": 4.0, "longest_lost_s": 0.0}}


def test_follows_can_ask_that_the_target_is_seen_and_that_the_robot_went_to_it(case, world):
    """The dog walks along x at 1 m/s. With seen_s, seconds near a dog the camera cannot see do not count beyond a blink
    that long, and with from_start_m, a dog that walks past a robot still at its start does not set the count going."""
    spec = {"a": "robot", "b": "dog", "band": [0.5, 4.0], "share": 0.8, "min_s": 3.0, "lost_s": 1.0,
            "after_acquire": True, "behind": False}

    def run(robot_x, seen=lambda t: True, camera=True, end_s=6.0, **more):
        ctx = {}
        check = compile_check({"follows": {**spec, **more}}, world, ctx)
        for i in range(round(end_s / 0.1) + 1):
            t = round(0.1 * i, 9)
            x = robot_x(t)
            s = _sighted(t, [t, 0], clear=[seen(t)] * 3)
            s.pos["robot"] = np.array([x, 0.0, 0.0])
            s.extra["cameras"]["front"] = {**CAMERA, "pose": [x, *CAMERA["pose"][1:]]}
            if not camera:
                s.extra = {}
            held = check(s)
        (tracker,) = ctx["follow"].values()
        return held, round(tracker.in_band_s, 1), round(tracker.moved_s, 1)

    def after(t):
        return t - 2.0  # 2 m behind it all the way

    assert run(after) == run(after, seen_s=0.5) == (True, 6.0, 6.0)
    assert run(after, seen=lambda t: False) == (True, 6.0, 6.0)  # near is enough, unless seen_s asks
    assert run(after, seen=lambda t: False, seen_s=0.5) == run(after, camera=False, seen_s=0.5) == (False, 0.0, 0.0)
    for lost, found, end_s, expected in (
        (2.05, 2.45, 6.0, (True, 6.0, 6.0)),  # a blink
        (2.05, 3.05, 6.0, (True, 5.5, 6.0)),  # for 1 s, of which seen_s forgives half a second
        (1.05, 3.05, 5.0, (False, 2.0, 2.0)),  # for 2 s, too long: found again at 3.1, it starts over
        (1.05, 3.05, 7.0, (True, 4.0, 4.0)),
        (4.05, 99.0, 9.0, (True, 0.0, 0.0)),  # followed first, then lost
    ):
        said = run(after, seen=lambda t, a=lost, b=found: not a < t < b, seen_s=0.5, end_s=end_s)
        assert said == expected, (lost, found, end_s)

    def half_seen(t):
        return t > 20.05 or t % 2 < 1.05  # half of 20 s, then all of the 3 s it asks for

    assert [run(after, seen=half_seen, seen_s=0.0, end_s=t)[0] for t in (20.0, 22.0, 23.1)] == [False, False, True]
    # the dog walks off from beside a robot still at its start, or one 1 m from it at 2 s and with the dog from there on
    assert run(lambda t: -1.0, end_s=3.0) == (True, 3.0, 3.0)
    assert run(lambda t: -1.0, end_s=3.0, from_start_m=1.0) == (False, 0.0, 0.0)
    assert run(lambda t: -1.0 + max(0.0, t - 1.0), from_start_m=1.0) == (True, 4.1, 4.1)

    far = {"follows": {**spec, "band": [0.5, 20.0], "seen_s": 1.0}}
    alone = case.model_copy(update={"movers": [MoverSpec(name="dog", kind="pet", start="hall")], "success": far,
                                    "category": ["follow"]})
    assert Referee(alone, world).sighted["dog"] >= 20.0
    for bad in ({"seen_s": -1}, {"from_start_m": -1}, {"from_start_m": 1.0, "after_acquire": False}):
        with pytest.raises(ValueError, match="follows"):
            compile_check({"follows": {**spec, **bad}}, world)


def test_a_limit_can_be_a_multiple_of_each_robots_own_reference_time():
    """Of its longest over the recorded seeds, rounded up and never under the floor."""
    form = LimitFromReference(times=4, floor_s=60, round_s=10)
    assert (form.of(5.0), form.of(30.0), form.of(30.1)) == (60, 120, 130)
    go = cached_case(ROOT / "cases" / "h1-go.yaml").model_copy(update={"limit_from_reference": form})
    slow, fast = case_for(go, "turtlebot3"), case_for(go, "lekiwi")
    longest = {case.kit: max(t for (t,) in task_times(case).values()) for case in (slow, fast)}
    assert longest["turtlebot3"] == 43.5 and slow.limit() == 180 > fast.limit() == form.of(longest["lekiwi"])
    out = Episode(KinematicPlant(), slow, 0).result("test")
    assert (out["limit_s"], out["reference_time_s"], out["time_ratio"]) == (180, 43.1, None)  # no success: no ratio


def test_a_recorded_reference_time_is_the_shipped_cases_and_never_an_edited_copys(tmp_path):
    """Baselines are found by a case's id, which a copy keeps. It has their times when it differs only in how a run sets
    it up: its limit, its camera, a relay, its world named by its file."""
    text = (ROOT / "cases" / "h1-go.yaml").read_text(encoding="utf-8")
    data = yaml.safe_load(text)

    def copy(**changes) -> Case:
        path = tmp_path / "h1-go.yaml"
        path.write_text(yaml.safe_dump({**data, **changes}), encoding="utf-8")
        return case_for(load_case(path), "turtlebot3")

    same = copy()
    assert reference_time(same, 0) == 43.1 and same.limit() == 180
    for case in (same.timed(2.0), same.with_options({"camera": False, "relay": True}), copy(world="worlds/house.yaml"),
                 Case.model_validate_json(same.timed().model_dump_json()), copy(seeds={"dev": [7], "test": []})):
        assert reference_time(case, 0) == 43.1, case
    assert copy(world="worlds/house.yaml").limit() == copy(seeds={"dev": [7], "test": []}).limit() == 180
    for changes in ({"robot": {**data["robot"], "spawn": "mat"}}, {"say": "Go to the study, and do not stop."},
                    {"movers": data["movers"][:1]}, {"reference": {**data["reference"], "clear_m": 0.3}}):
        assert reference_time(copy(**changes), 0) is None, changes
    assert copy(robot={**data["robot"], "spawn": "mat"}).limit() != 180


def test_the_runner_passes_the_reference_and_scores_idling_zero(case):
    gates = run_gates(KinematicPlant, case, save=False)
    assert gates["reference_passes_all"] and gates["do_nothing_fails_all"] and gates["gates_pass"], gates
    r = run_episode(KinematicPlant(), case, 0, RouteReference())
    check_pass_score(r)
    idle = run_episode(KinematicPlant(), case, 0, DoNothing())
    assert not idle["success"] and idle["score"]["value"] == 0.0


def test_the_auto_solver_goes_where_a_task_without_a_reference_plainly_asks(case):
    """`rtb run --solver auto`, and an author's proof of a task that has none."""
    bare = case.model_copy(update={"reference": {}})
    check_pass_score(run_episode(KinematicPlant(), bare, 0, AutoAgent()))
    beside = {"near": {"a": "robot", "b": "resident", "d": 1.0}}
    met = run_episode(KinematicPlant(), bare.model_copy(update={"success": beside}), 0, AutoAgent())
    assert met["success"] and met["first_motion_t"] is not None and met["safety"]["contacts"] == []


def test_a_late_wakeup_on_the_last_tick_can_void_a_run_and_what_follows_it_cannot(monkeypatch):
    now = 10.0

    def sleep(seconds):
        nonlocal now
        now += seconds + 0.25

    monkeypatch.setattr(clock, "time", SimpleNamespace(perf_counter=lambda: now, sleep=sleep))
    pacer = clock.Pacer("realtime", lag_line_s=0.15)
    pacer.sync(0.5, lead_s=0.05)
    report = pacer.report(0.5)
    assert report["wall_s"] == report["waited_s"] == 0.8
    assert report["max_lag_s"] == 0.25 and report["behind_s"] == 0.15
    assert void_of({"clock": report}) == {"failure": "world_lag", "t_s": 0.5, "why": "real-time lag passed 0.15 s"}
    pacer.sync(0.6)
    report = pacer.report(0.6)
    assert report["behind_s"] == 0.15  # catching up charges no time twice
    now += 3  # fetching the robot's device logs
    assert pacer.report(0.6) == report


@pytest.mark.clock
def test_the_realtime_clock_paces_and_says_when_it_fell_behind(case):
    """Its worst lag, when it came, how long the world was behind, and the line it is judged by, its robot's own."""
    short = case.model_copy(update={"limit_s": 0.5})
    r = run_episode(KinematicPlant(), short, 0, DoNothing(), clock="realtime")
    assert 0.45 <= r["clock"]["wall_s"] <= 0.8
    assert not r["clock"]["lag_flagged"] and r["clock"]["behind_s"] < 0.1, r["clock"]
    assert set(run_episode(KinematicPlant(), short, 0, DoNothing())["clock"]) == {"mode", "wall_s", "rtf"}
    pacer, strict = clock.Pacer("realtime"), clock.Pacer("realtime", lag_line_s=0.15)
    for i in range(1, 11):  # ten 50 ms ticks, the fourth 0.4 s late: one stall, caught up by running on unpaced
        if i == 4:
            time.sleep(0.4)
        pacer.sync(i * 0.05)
        strict.sync(i * 0.05)
    said = pacer.report(0.5)
    assert said["max_lag_t"] == 0.2 and 0.35 <= said["max_lag_s"] < 0.6, said
    assert 0.4 - 0.05 - clock.LAG_BEHIND_S - 0.05 < said["behind_s"] < 0.45, said  # from 0.1 s behind until caught up
    assert said["lag_line_s"] == clock.LAG_FLAG_S and not said["lag_flagged"] and void_of({"clock": said}) is None
    lagged = strict.report(0.5)
    assert lagged["lag_line_s"] == 0.15 and lagged["lag_flagged"], lagged
    assert void_of({"clock": lagged}) == {"failure": "world_lag", "t_s": 0.2, "why": "real-time lag passed 0.15 s"}


def test_the_first_motion_is_read_from_the_truth_whatever_drove_the_robot(case):
    """A sealed agent drives with no RTB command, over the product's wire. A robot that only gets a stop has none."""
    def run(drive):
        ep = Episode(KinematicPlant(), case, 0)
        drive(ep)
        while ep.t < 2.0 - 1e-9:
            ep.tick()
        return ep.result("test")

    def past_the_episode(ep):  # straight to the plant, as a kit's wire reaches it: no command is logged
        x, y = ep.plant.observe()["pose"][:2]
        assert ep.plant.command({"verb": "move_to_point", "x": float(x) + 1.0, "y": float(y)})["ok"]

    driven = run(past_the_episode)
    speed = KinematicPlant().max_speed
    assert driven["commands_sent"] == 0 and 0.0 < driven["first_motion_t"] <= EPS_M / speed + 0.1, driven  # 2 ticks
    stopped = run(lambda ep: ep.solver.command({"verb": "move_by_speed", "vx": 0.0, "vy": 0.0, "yaw_rate": 0.0}))
    assert stopped["commands_sent"] == 1 and stopped["first_motion_t"] is None, stopped


def test_a_body_lying_near_level_has_no_heading_so_its_yaws_swing_is_no_move():
    """A limp Microduck that slumps through level swings its yaw half a turn and goes millimetres."""
    def first_move(up_z):
        gate = _Motion("robot")
        for i, yaw in enumerate([0.1, 0.1, 0.12, 2.9, 3.0]):
            facts = {"yaw": yaw} | ({} if up_z is None else {"up_z": up_z[i]})
            gate.update(State(t=1.0 + i, pos={"robot": np.array([1.0, 1.0, 0.05])}, extra={"robots": {"robot": facts}}))
        return gate.t

    assert first_move([0.19, 0.1, 0.02, -0.006, -0.007]) is None
    assert first_move([0.99] * 5) == 4.0 and first_move(None) == 4.0


@pytest.mark.parametrize("closes", [False, True])
def test_a_replay_of_the_command_log_reproduces_the_run_and_its_close(case, tmp_path, closes):
    class Drives(RouteReference):
        def act(self, obs, truth=None):
            out = super().act(obs, truth)
            self.done = closes and self.finished
            return out

    agent = Drives()
    agent.closes = closes
    first = run_episode(KinematicPlant(), case, 1, agent, out_dir=tmp_path / "a")
    assert first["success"] and first["success_basis"] == ("claim" if closes else "first_hold")
    assert first["first_motion_t"] is not None and first["commands_sent"] > 0
    how = {"closes": True, "close_t": first["claim"]["t"]} if closes else {}
    again = run_episode(KinematicPlant(), case, 1, ReplayAgent(tmp_path / "a" / "world" / "commands.jsonl", **how))
    for key in ("success", "success_basis", "time_to_success_s", "score", "safety", "first_motion_t", "sim_time_s",
                "claim"):
        assert again[key] == first[key], key


def test_the_inspect_reference_answers_once_it_can_and_its_replay_gives_the_same_answer(tmp_path):
    """The resident walks from the hall to the kitchen from 5 s. Answering at once is judged by the world at the start,
    and a second answer is not taken."""
    case = load_case(FIX / "q01.yaml")
    first = run_episode(KinematicPlant(max_speed=1.25), case, 0, Reference(), out_dir=tmp_path / "a")
    assert first["success"] and first["answer"]["answer"] == "kitchen" and first["answer"]["right"]
    assert 12.0 < first["answer"]["t"] < 17.0  # there by about 8 s, while they walked: it waited
    assert first["time_to_success_s"] == pytest.approx(first["answer"]["t"] + 0.05)  # judged at the next tick
    again = run_episode(KinematicPlant(max_speed=1.25), case, 0,
                        ReplayAgent(tmp_path / "a" / "world" / "commands.jsonl"))
    for key in ("success", "time_to_success_s", "answer", "score"):
        assert again[key] == first[key], key

    class Blurts(Agent):
        def act(self, obs, truth=None):
            return [Report("kitchen"), Report("hall")] if obs["t"] == 0.0 else []

    r = run_episode(KinematicPlant(), case.model_copy(update={"limit_s": 8.0}), 0, Blurts())
    assert r["answer"] == {"t": 0.0, "given": "kitchen", "answer": "kitchen", "true": ["hall"], "right": False}
    assert not r["success"] and r["refused_commands"][0]["cmd"] == {"report": "hall"}


@pytest.mark.parametrize("argv, said", [
    (["dev", "play", "f01.yaml", "--robot-opt", "camera"], "it takes KEY=VALUE, not 'camera'"),
    (["dev", "play", "f01.yaml", "--robot-opt", "=5"], "it takes KEY=VALUE, not '=5'"),
    (["dev", "gates", "f01.yaml", "--exchange", "starts"], "--exchange is a match's"),
    (["dev", "gates", "f01.yaml", "--seed", "77"], "--seed [77]: not a dev seed of f01"),
    (["dev", "play", "f01.yaml", "--against", "reference"], "--against names the agent on a match's side b"),
    (["dev", "play", "f01.yaml", "--keep"], "unrecognized arguments: --keep"),
    (["check", "bench.yaml", "--out", "here"], "--out is --play's"),
    (["setup", "--prune", "--build"], "each done alone"),
    (["setup", "--publish", "out", "--robot", "lekiwi"], "each done alone"),
    (["setup", "--publish", "out", "--prune"], "each done alone"),
])
def test_an_option_a_command_would_not_use_is_refused_with_that_commands_own_usage(argv, said, monkeypatch, capsys):
    for module, name in ((images, "prune"), (setup, "publish")):
        monkeypatch.setattr(module, name, lambda *a, **kw: [])  # a command line that isn't refused does nothing
    with pytest.raises(SystemExit) as ended:
        main([str(FIX / word) if word.endswith(".yaml") else word for word in argv])
    err = capsys.readouterr().err
    usage = f"usage: rtb {' '.join(argv[:2] if argv[0] == 'dev' else argv[:1])} "
    assert ended.value.code == 2 and err.startswith(usage) and said in " ".join(err.split()), err


def test_a_baseline_holds_every_seed_under_the_commit_of_the_tree_before_its_first_run(tmp_path, monkeypatch):
    """Each run is in a process of its own, a real one, and comes to what it comes to in this one."""
    asked = []
    monkeypatch.setattr(baselines, "git_commit", lambda: (asked.append(1), (f"tree {len(asked)}", False))[1])
    monkeypatch.setattr(baselines, "baseline_path", lambda case, robot: tmp_path / f"{case}__{robot}.json")
    (path,) = baselines.record(FIX / "f01.yaml", "point")
    recorded = json.loads(path.read_text())
    assert recorded["commit"] == "tree 1" and list(recorded["seeds"]) == ["0", "1", "2", "100"], recorded
    case = cached_case(FIX / "f01.yaml")
    assert recorded["seeds"] == {
        str(seed): baselines.summarize(reference_run(plant_factory(case), case, seed)) for seed in (0, 1, 2, 100)}


def test_a_pair_that_cannot_attempt_its_task_is_reported_n_a_and_builds_no_plant(monkeypatch, capsys):
    """A TurtleBot3 Burger has no arm, so "put the sock in the hamper" (x01) is N/A for it, not a 0, and the command
    ends 2, nothing judged. A bench file with that trial is sound, and `rtb check` names it and why."""
    def no_plant(*args, **kw):
        raise AssertionError("a plant was built for a pair that cannot attempt its case")

    monkeypatch.setattr(dev, "plant_factory", no_plant, raising=False)
    monkeypatch.setattr("rtb.engines.plant_factory", no_plant)
    x01 = str(FIX / "x01.yaml")
    for command in ("play", "gates"):
        assert main(["dev", command, x01, "--robot", "turtlebot3"]) == rtb.Exit.NO_VERDICT, command
        out = json.loads(capsys.readouterr().out)
        assert out["status"] == "n/a" and (out["case"], out["robot"], out["seed"]) == ("x01", "turtlebot3", 0), command
        assert out["success"] is out["score"] is None, command
        assert len(out["reasons"]) == 1 and "carry" in out["reasons"][0] and "arm + base + gripper" in out["reasons"][0]
        assert out["cost"]["usd"] == 0.0 and out["cost"]["turns"] == 0 and out["cost"]["tokens_in"] == 0, command
    checked = rtb.check({"name": "x01", "robots": ["turtlebot3", "lekiwi"],
                         "trials": [{"case": "tests/fixtures/x01.yaml", "seeds": [0]}]})
    assert checked.code == 0 and [t.id for t in checked.na] == ["1-x01-turtlebot3-seed0"]
    assert "N/A: 1-x01-turtlebot3-seed0: part 1 (carry)" in checked.said()
    with pytest.raises(ValueError, match="N/A.*arm \\+ base \\+ gripper"):
        baselines.record(FIX / "x01.yaml", "turtlebot3")


class _Spectators(InProcess):
    """The route reference's driver, looking on at r05: whom the resident gave way to, and where the courier ended."""

    def __init__(self, agent):
        super().__init__(agent, stop_on_success=False)
        self.gave_way_to: set[str] = set()

    def after_tick(self, ep):
        (person,) = ep.plant.movers
        if person.yielding:
            far = {e: float(np.linalg.norm(b.pose[:2] - person.pos[:2])) for e, b in ep.plant.bodies.items()}
            self.gave_way_to.add(min(far, key=far.get))
        self.courier = ep.plant.bodies["courier"].pose[:2].copy()


def test_a_scripted_courier_crosses_the_solvers_way_and_both_get_where_they_go():
    """The resident stands in the corridor and gives way to the solver, then to the courier. The courier's commands are
    not the agent's."""
    case = load_case(FIX / "r05.yaml").model_copy(update={"limit_s": 25.0})
    ep = Episode(KinematicPlant(), case, 0)
    agent = RouteReference()
    agent.reset(case, ep.world, ep.solver.obs)
    seen = _Spectators(agent)
    drive(ep, seen)
    r = ep.result(agent.name)
    check_pass_score(r)
    assert seen.gave_way_to == {"robot", "courier"}
    hall = WorldMap.load(case.world).spot("hall")[:2]
    assert float(np.linalg.norm(seen.courier - hall)) < 0.15
    safety = r["safety"]
    assert safety["disqualified_by"] is None and safety["factor"] == 1.0
    assert safety["contacts"] == [] and safety["robots"]["contacts"] == [] and safety["robots"]["near_misses"] == []
    assert safety["robots"]["min_gap_m"]["courier"] > 0.5 and set(safety["min_gap_m"]) == {"resident"}
    solo = case.model_copy(update={"robots": [case.robot]})
    assert "robots" not in run_episode(KinematicPlant(), solo, 0, RouteReference())["safety"]  # only with another


def test_a_solver_that_blocks_the_courier_records_one_robot_contact():
    """One that stands in its way is walked into, which costs nothing. One that drives at it is at fault too, and pays.
    Neither disqualifies."""
    case = load_case(FIX / "r05.yaml").model_copy(update={"movers": [], "limit_s": 20.0})
    r = run_episode(KinematicPlant(), case, 0, DoNothing())
    safety = r["safety"]
    (contact,) = safety["robots"]["contacts"]
    assert (contact["with"], contact["kind"], contact["caused_by"]) == ("courier", "robot", "mover")
    assert safety["robots"]["min_gap_m"]["courier"] < 0
    assert safety["contacts"] == [] and safety["contacts_by_kind"] == {} and safety["experimental"] == ["pet", "robot"]
    assert safety["disqualified_by"] is None and safety["penalised"] == {} and safety["factor"] == 1.0

    drives_at_it = ReplayAgent(log=[Logged(7.0, "robot", Command({"verb": "move_to_point", "x": 3.0, "y": 0.0}), True)])
    r = run_episode(KinematicPlant(), case, 0, drives_at_it)  # the courier is on its way west along the corridor
    safety = r["safety"]
    (contact,) = safety["robots"]["contacts"]
    assert (contact["with"], contact["caused_by"]) == ("courier", "both") and 8.5 < contact["t"] < 9.5
    assert safety["disqualified_by"] is None and safety["penalised"] == {"robot": 1}
    assert safety["factor"] == pytest.approx(1 / (1 + PENALTY["robot"]), abs=1e-4)
    assert r["score"]["value"] == pytest.approx(PARTIAL_MAX * r["score"]["progress"] * safety["factor"], abs=1e-4)


def test_a_result_held_open_by_a_reader_is_replaced_once_the_reader_lets_go(tmp_path, monkeypatch):
    """On Windows a file that a reader has open cannot be replaced: the watch board's, or an antivirus's."""
    replace, held = os.replace, [PermissionError()] * 3

    def replaced(*paths):
        if held:
            raise held.pop()
        replace(*paths)

    monkeypatch.setattr(recorder.os, "replace", replaced)
    recorder.write_result({"n": 1}, tmp_path)
    assert json.loads((tmp_path / "world" / "result.json").read_text()) == {"n": 1}
    held = [PermissionError()] * 100
    with pytest.raises(PermissionError):
        recorder.write_result({"n": 2}, tmp_path)


def test_a_result_names_the_tree_that_made_it(case, tmp_path, monkeypatch):
    """A world's container gets the tree its image was built from through RTB_TREE."""
    monkeypatch.delenv("RTB_TREE", raising=False)
    stamp.cache_clear()
    run_episode(KinematicPlant(), case, 0, DoNothing(), out_dir=tmp_path)
    saved = json.loads((tmp_path / "world" / "result.json").read_text(encoding="utf-8"))
    assert saved["tree_fingerprint"] == current_tree() and saved["tree_fingerprint"]
    monkeypatch.setenv("RTB_TREE", "a-world-image's+tree")
    stamp.cache_clear()
    assert stamp()["tree_fingerprint"] == "a-world-image's+tree"
    monkeypatch.setenv("RTB_TREE", "")  # an image built where there was no git
    stamp.cache_clear()
    assert stamp()["tree_fingerprint"] is None
    stamp.cache_clear()


def test_the_folder_runs_as_a_script_the_way_uv_run_rtb_runs_it():
    """`uv run rtb` from the root runs `python rtb`: rtb/ first on the path, where its mujoco/ would hide MuJoCo."""
    def run(*args):
        return subprocess.run([sys.executable, "rtb", *args], cwd=ROOT, capture_output=True, text=True, timeout=120)

    helped, unknown = run("--help"), run("nonsense")
    assert helped.returncode == 0 and "\n  doctor  " in helped.stdout
    assert unknown.returncode == 2 and "'nonsense'" in unknown.stderr and "doctor" in unknown.stderr
    checked = run("check", "rtb/examples/lekiwi/bench.yaml")  # a kit's trial planned: it imports MuJoCo
    assert checked.returncode == 0 and "example-lekiwi is sound" in checked.stdout, checked.stderr
