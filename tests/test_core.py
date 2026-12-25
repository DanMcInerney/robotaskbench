"""The case format, the referee's scoring and the runner, engine-free (the fake plant).

Contracts (the tier marker `contract`, no episode): every case file validates against its world and robot registry; a
broken case is refused by name; the check language and the referee score in order (success time, ordered parts, latched
rules, contact and near-miss onsets, falls and bumps); a per-seed thing follows its seed and a map brief never says
where it is; a mover's per-seed spots (schedule, wander group) follow its seed and draw only where a case lists them.
End to end: the runner's gates, clock, command-log replay and command line on the fake plant.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from casefiles import case as cached_case
from casefiles import case_files
from casefiles import world as cached_world
from score_checks import check_pass_score

from rtb.actors.movers import MoverSet
from rtb.core.agents import DoNothing
from rtb.core.case import MoverSpec, load_case
from rtb.core.checks import State, compile_check
from rtb.core.categories import has_body
from rtb.core.pairs import case_for, robots_of
from rtb.core.recorder import Logged
from rtb.core.referee import Basis, Referee
from rtb.core.references.route import Leg, RouteReference
from rtb.core.requests import Command
from rtb.core.runner import _InProcess, run_episode, run_gates
from rtb.core.world import WorldMap
from rtb.fake.plant import KinematicPlant

FIX = Path(__file__).parent / "fixtures"
ROOT = Path(__file__).resolve().parents[1]
contract = pytest.mark.contract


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


# ------------------------------------------------------------------------------------------------ the case files
CASE_FILES = case_files()


@contract
def test_every_case_file_validates_against_its_world_and_its_robots():
    """`load_case` checks names, checks and references against the case's world map; every robot a case is shipped
    with must exist for its engine (a kit, the fake plant's point) and swap in."""
    assert len(CASE_FILES) > 8  # the house's eight tier-1 cases among them
    for path in CASE_FILES:
        case = cached_case(path)
        for robot in robots_of(case):
            assert has_body(robot, case.engine), f"{path.stem}: {robot} is not a {case.engine} robot"
            assert case_for(case, robot).robot.name == robot
        assert case.seeds.dev, path.stem


@contract
@pytest.mark.parametrize("old,new,match", [
    ("spawn: hall", "spawn: attic", "spot attic"),
    ("seeds: {dev: [0, 1, 2], test: [100]}", "seeds: {dev: [], test: [100]}", "dev"),
    ("held_for: {seconds: 1.0, check:", "held_for: {check:", "malformed"),
    ("inside: {entity: robot, region: kitchen", "inside: {entity: robto, region: kitchen", "entity robto"),
    ("reference: {kind: route, goal: kitchen}", "reference: {kind: route, goal: kitchn}", "reference goal spot kitchn"),
    ("reference: {kind: route, goal: kitchen}", "reference: {kind: rout, goal: kitchen}", "kind 'rout'.*'route'"),
    ("limit_s: 40", "limit_s: 40\nsafety: {watch: [residnt]}", "watched entity residnt"),
    ("[6, kitchen], [14", "[6, [kitchen, kitchn]], [14", "spot kitchn"),  # a name inside a per-seed list too
    ("category: [go]\n", "", "category"),
    ("category: [go]", "category: [walk]", "category"),
    ("category: [go]", "category: [go, dock]", "category names 2 parts and the success check has 1"),
])
def test_a_broken_case_is_refused_by_name(tmp_path, old, new, match):
    text = (FIX / "f01.yaml").read_text()
    assert old in text, old
    p = tmp_path / "bad.yaml"
    p.write_text(text.replace(old, new))
    with pytest.raises(ValueError, match=match):
        load_case(p)


@contract
@pytest.mark.parametrize("old,new,match", [
    ("  hall: {inside", "  yes: {inside", 'write "yes"'),  # YAML's unquoted yes is true
    ("  kitchen: {inside", "  The Hall: {inside", "different from the others"),
    ("{answered: {}}", "{inside: {entity: resident, region: kitchen}}", "checks it with `answered`"),  # all of them
    ("  hall: {inside: {entity: resident, region: hall}}", "  hall: {answered: {}}", "checks it with `answered`"),
    ("  hall: {inside: {entity: resident, region: hall}}", "  hall: {inside: {entity: residnt, region: hall}}",
     "entity residnt"),
])
def test_a_broken_question_is_refused_by_name(tmp_path, old, new, match):
    text = (FIX / "q01.yaml").read_text()
    assert old in text, old
    p = tmp_path / "bad.yaml"
    p.write_text(text.replace(old, new))
    with pytest.raises(ValueError, match=match):
        load_case(p)


@contract
def test_a_per_seed_thing_moves_with_the_seed_and_a_map_brief_never_says_where_it_is():
    from rtb.core.case import Brief
    from rtb.core.layout import choice_index
    from rtb.box.task import first_task

    depot = WorldMap.load("depot")
    places = depot.extra["layout"]["choices"]["sign"]["at"]
    assert choice_index("sign", 0, len(places)) == 5  # pinned: the same in every process and Python version
    used = set()
    for seed in range(40):
        w = depot.for_seed(seed)
        k = choice_index("sign", seed, len(places))
        x, y, _, beside = places[k]
        assert np.allclose(w.spot("sign"), w.spot(beside)) and w.region("sign").contains([x, y])
        assert w.route("dock_n", "sign")[-2:] == [beside, "sign"]
        used.add(k)
    assert used == set(range(len(places)))  # every place is used by some seed
    # the prompt reads only the case's map: a house case moved into the depot, which has no case of its own now
    mapped = cached_case(ROOT / "tests" / "fixtures" / "w01.yaml").model_copy(update={"world": "depot", "brief": Brief(map="spots")})
    told = first_task(mapped)
    assert "- dock_n:" in told and "- sign:" not in told  # the places are told, the thing to find is not


def _walk(specs, world, seed, seconds, dt=0.02):
    """The movers as every engine builds them (a MoverSet), stepped at the plant's 50 Hz with no robot about: yields
    (t, the set) before each step."""
    movers = MoverSet(specs, world, seed)
    for k in range(round(seconds / dt) + 1):
        yield round(k * dt, 6), movers
        movers.step(round(k * dt, 6), dt)


@contract
def test_a_schedule_spot_given_as_a_list_is_picked_by_the_seed(world):
    occupant = MoverSpec(name="occupant", speed=2.0, start="hall",
                         schedule=[(2.0, "corridor"), (6.0, ["kitchen", "bedroom"])])
    assert occupant.spots() == ["hall", "corridor", "kitchen", "bedroom"]  # a name in the list is checked at load

    def walk(seed):
        goals = []
        for _, movers in _walk([occupant], world, seed, 20.0):
            if not goals or movers.movers[0].goal != goals[-1]:
                goals.append(movers.movers[0].goal)
        return goals, movers.movers[0].track

    went = set()
    for seed in range(8):
        goals, end = walk(seed)
        assert goals[:2] == ["hall", "corridor"] and len(goals) == 3  # the plain entry is the same on every seed
        assert np.allclose(end[:2], world.spot(goals[-1])[:2], atol=0.01)  # and it walked to the pick
        assert walk(seed)[0] == goals  # the same seed picks the same every time
        went.add(goals[-1])
    assert went == {"kitchen", "bedroom"}  # each is some seed's pick


@contract
def test_a_wander_group_goes_with_the_start_its_seed_picked(world):
    pup = MoverSpec(name="pup", kind="pet", speed=2.0, dwell_s=(1.0, 2.0), start=["bedroom", "kitchen"],
                    wander=[["bedroom", "corridor"], ["kitchen", "living"]])
    group = {"bedroom": {"bedroom", "corridor"}, "kitchen": {"kitchen", "living"}}
    started = set()
    for seed in range(8):
        goals, start = set(), None
        for t, movers in _walk([pup], world, seed, 60.0):
            if t == 0.0:
                start = next(s for s in group if np.allclose(movers.movers[0].track[:2], world.spot(s)[:2]))
            goals.add(movers.movers[0].goal)
        started.add(start)
        assert goals == group[start], f"seed {seed} starts in the {start}"  # all of its group, and no other spot
    assert started == set(group)
    for bad in (dict(start="bedroom", wander=[["corridor"], ["living"]]), dict(start=["a", "b"], wander=[["c"]])):
        with pytest.raises(ValueError, match="one per start spot"):
            MoverSpec(name="pup", **bad)


@contract
def test_movers_with_no_per_seed_list_keep_their_random_streams(world):
    """Pinned from before schedule spots and wander groups took lists: where movers stand after 40 s of a seed. The
    new forms draw from a mover's generator only where a spec uses them, so these have not moved: an early house
    case's wandering guest and dog (their draws go by their places in the mover list), h1-find's dog and ball (a start
    list: the seed's pick) and a pup that has a start list and wanders."""
    pup = MoverSpec(name="pup", kind="pet", speed=1.5, start=["bedroom", "kitchen", "living"], dwell_s=(1.0, 3.0),
                    wander=["corridor", "living", "bedroom", "kitchen"])
    early = [MoverSpec(name="resident", speed=1.0, start="kitchen", schedule=[(4, "bedroom"), (40, "kitchen")]),
           MoverSpec(name="guest", speed=0.8, wander=["living", "living_e", "dining"], dwell_s=(3, 8)),
           MoverSpec(name="dog", kind="pet", speed=0.5, wander=["hall_n", "corr_w", "corr_bed"], dwell_s=(2, 6))]
    find = cached_case(ROOT / "cases" / "h1-find.yaml").movers
    pinned = [  # (the movers; the house, or None for the pup on the flat map; seed; where each stands, x and y)
        (early, "house", 0, {"guest": (5.864, 3.36), "dog": (2.5, 5.75)}),
        (early, "house", 1, {"guest": (7.192, 2.893), "dog": (1.5, 5.67)}),
        (find, "house", 0, {"resident": (11.95, 8.45), "dog": (11.221, 6.556), "red_toy": (3.5, 7.3)}),
        (find, "house", 2, {"resident": (11.95, 8.45), "dog": (11.9, 6.85), "red_toy": (7.6, 7.25)}),
        ([pup], None, 0, {"pup": (3.0, 1.45)}),
        ([pup], None, 1, {"pup": (5.31, 0.0)}),
    ]
    for specs, where, seed, want in pinned:
        stood = next(m for t, m in _walk(specs, world if where is None else cached_world(where).for_seed(seed), seed,
                                         40.0) if t == 40.0)
        for name, xy in want.items():
            got = next(m.pos[:2] for m in stood if m.name == name)
            assert got == pytest.approx(xy, abs=1e-3), f"{where or 'pup'} seed {seed}: {name}"


# ------------------------------------------------------------------------------------------------ the referee's scoring
@contract
def test_checks_score_in_order_and_latch(world):
    """held_for restarts when the check lapses; then counts parts only in order, and is true only while its last part
    holds; ever and never latch for the rest of the episode."""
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


@contract
def test_the_referee_times_success_after_ordered_parts(case, world):
    """Clean the kitchen, then the hall: cleaning the hall first fails for good, cleaning part of it first does not.
    A 2 m cleaning width covers 78% of a 2 m square from its centre and 39% from the middle of one side."""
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


@contract
def test_a_claim_is_judged_from_a_second_after_the_close_on_the_task_without_its_last_hold(case, world):
    """Go to the kitchen (held 1 s), then the hall (held 2 s). An agent that closes as soon as the robot is in the hall
    is right if it stays: the last step's hold runs on into the window. So is one whose robot comes to rest there
    within SETTLE_S of its close. One that closes in the kitchen, whose robot gets to the hall later than that, that
    leaves, or that went to the hall first, is not. Until 27 October an ordered task's last hold had to be over at the
    close, so closing on arrival failed (fourteen cases)."""
    from rtb.core.case import SETTLE_S

    def held(region, seconds):
        return {"held_for": {"seconds": seconds, "check": {"inside": {"entity": "robot", "region": region}}}}

    two = case.model_copy(update={"success": {"then": [held("kitchen", 1), held("hall", 2)]},
                                  "category": ["go", "go"], "movers": []})
    assert two.claim_window_s == SETTLE_S + max(two.hold_s, 2.0)
    kitchen, hall, between = (6.0, 4.0), (0.0, 0.0), (3.0, -3.0)

    def claim(before, after):
        ref, t = Referee(two, world), 0.0

        def legs(ls):
            nonlocal t
            for x, y, secs in ls:
                for _ in range(round(secs / 0.05)):
                    t = round(t + 0.05, 3)
                    ref.update(_at(t, [x, y, 0.0]))
        legs(before)
        ref.end(two.claim_window_s, Basis.CLAIM)
        legs([*after, (*after[-1][:2], two.claim_window_s)])
        return ref.result()["success"]

    assert claim([(*kitchen, 1.5), (*hall, 0.2)], [(*hall, 1)])  # closed on arrival, and it stays
    assert claim([(*kitchen, 1.5), (*between, 0.5)], [(*between, 0.5), (*hall, 1)])  # there within SETTLE_S
    assert not claim([(*kitchen, 1.5), (*between, 0.5)], [(*between, 2.0), (*hall, 1)])  # there two seconds late
    assert not claim([(*kitchen, 1.5)], [(*kitchen, 1)])  # closed in the kitchen
    assert not claim([(*kitchen, 1.5), (*hall, 0.5)], [(*hall, 2.0), (*between, 1)])  # left the hall in the window
    assert not claim([(*hall, 2.5), (*kitchen, 1.5)], [(*kitchen, 1)])  # the hall first


@contract
def test_a_claims_outcome_tells_a_goal_never_met_from_one_met_and_lost(case, world):
    """A claim that failed is one of two things to whoever reads it: the goal was not met when the agent said it was
    done, nor after (`unmet`), or it was met and then lost inside the window (`broken`). Both end with the condition
    not holding SETTLE_S after the close, so `stopped_holding_t` alone does not tell them apart, and neither does
    `held_at_close`: a robot that came to rest in the kitchen just after its close, and then left, met the goal."""
    from rtb.core.case import SETTLE_S

    alone = case.model_copy(update={"movers": []})  # in the kitchen for 1 s
    kitchen, hall, way, window = (6.0, 4.0), (0.0, 0.0), (3.0, 2.0), alone.claim_window_s

    def claim(before, after, cut=False):
        ref, t = Referee(alone, world), 0.0

        def legs(ls):
            nonlocal t
            for x, y, secs in ls:
                for _ in range(round(secs / 0.05)):
                    t = round(t + 0.05, 3)
                    ref.update(_at(t, [x, y, 0.0]))
        legs(before)
        ref.end(window, Basis.CLAIM)
        legs(after)
        if cut:
            ref.cut(Basis.DECISION)
        return ref.result()["claim"]

    unmet = claim([(*hall, 0.5)], [(*hall, window)])  # said done where it started
    assert (unmet["outcome"], unmet["verified"], unmet["held_at_close"]) == ("unmet", False, False)
    assert unmet["stopped_holding_t"] == pytest.approx(unmet["t"] + SETTLE_S, abs=0.06)
    late = claim([(*way, 0.5)], [(*way, 2.0), (*kitchen, window - 2.0)])  # on its way, and there too late
    assert (late["outcome"], late["held_at_close"]) == ("unmet", False)
    left = claim([(*kitchen, 1.5)], [(*kitchen, 0.5), (*hall, window - 0.5)])  # there as it closed, then left
    assert (left["outcome"], left["verified"], left["held_at_close"]) == ("broken", False, True)
    passed_through = claim([(*way, 0.5)], [(*kitchen, 0.5), (*way, window - 0.5)])  # there after its close, then left
    assert (passed_through["outcome"], passed_through["held_at_close"]) == ("broken", False)
    held = claim([(*kitchen, 0.2)], [(*kitchen, window)])
    assert (held["outcome"], held["verified"]) == ("held", True)
    cut = claim([(*kitchen, 0.2)], [(*kitchen, 0.5)], cut=True)  # a match's end before the window ran its length
    assert (cut["outcome"], cut["verified"]) == ("cut", None)
    assert claim([(*kitchen, 0.2)], [(*kitchen, 0.5)])["outcome"] == "open"  # read while the window still runs


@contract
def test_the_referee_counts_event_onsets_bumps_falls_and_the_robots_facts(case, world):
    resident = case.model_copy(update={"movers": [MoverSpec(name="resident", start="hall")]})
    ref = Referee(resident, world)
    # touching at 0.45 m apart (radii 0.2 and 0.25). A contact again before the two have been more than one of the
    # robot's body lengths apart (0.4 m of gap) is that contact: t=8 after a 0.15 m gap is a repeat, t=10 after 0.55 m a
    # new one, as is t=6 after the resident walked away
    for t, x in enumerate([3, 0.6, 0.6, 0.3, 0.3, 3, 0.3, 0.6, 0.3, 1.0, 0.3]):
        ref.update(_state(t, [0, 0], [x, 0]))
    safety = ref.result()["safety"]
    assert [c["t"] for c in safety["contacts"]] == [3, 6, 10] and safety["contact_touches"] == 4
    assert len(safety["near_misses"]) == 1  # t=1; not again while touching or just after
    assert safety["min_gap_m"]["resident"] < 0
    # ... and only within SAME_EVENT_S (5 s) of the counted one: the resident lingers 0.15 m off and touches again at
    # t=3, the same contact, and at t=7, six seconds on, a new one
    ref = Referee(resident, world)
    for t, x in enumerate([3, 0.3, 0.6, 0.3, 0.6, 0.6, 0.6, 0.3]):
        ref.update(_state(t, [0, 0], [x, 0]))
    safety = ref.result()["safety"]
    assert [c["t"] for c in safety["contacts"]] == [1, 7] and safety["contact_touches"] == 3
    # the resident walks into the still robot (not its doing), steps back 0.15 m, and the robot drives into it: one
    # contact, from the first onset, now the robot's from the second (`robot_t`), and disqualifying
    ref = Referee(resident, world)
    for t, robot, other in [(0, 0, 3), (1, 0, 1), (2, 0, 0.4), (3, 0, 0.6), (4, 0.3, 0.6)]:
        ref.update(_state(t, [robot, 0], [other, 0]))
    safety = ref.result()["safety"]
    assert [(c["t"], c["caused_by"], c.get("robot_t")) for c in safety["contacts"]] == [(2, "robot", 4)]
    assert safety["contact_touches"] == 2
    assert safety["disqualified_by"] == {"t": 4, "event": "contact", "with": "resident", "kind": "person"}

    # the robot's facts as the plants write them: `robots`, by entity
    nested = lambda **facts: {"robots": {"robot": facts}}  # noqa: E731
    stopped = compile_check({"motors_stopped": {"entity": "robot"}}, world)  # the robot's own fact, not a pose
    ref = Referee(case, world)
    # a wall bumped again within one body length (radius 0.2: 0.4 m) of the last counted bump is that bump, until the
    # robot has been farther than that (CARLA's rule, scaled): t=4 at 0.3 m is a repeat, t=7 after 0.5 m a new one
    ticks = [(0, 0, False, False), (1, 0, True, True), (2, 0, True, True), (3, 0, False, False), (4, 0.3, True, True),
             (5, 0.3, False, False), (6, 0.5, False, False), (7, 0.5, True, False)]
    for t, x, bump, down in ticks:
        ref.update(State(t=t, pos={"robot": np.array([x, 0.0, 0.0])}, radius={"robot": 0.2},
                         extra=nested(touching_static=bump, fallen=down)))
    safety = ref.result()["safety"]
    assert safety["static_bumps"] == [1, 7] and safety["static_touches"] == 3 and safety["falls"] == [1, 4]
    assert safety["penalised"]["static"] == 2

    state = lambda **extra: State(t=0.0, pos={"robot": np.zeros(3)}, extra=nested(**extra))  # noqa: E731
    assert stopped(state(motors_stopped=True)) and not stopped(state(motors_stopped=False))
    assert not stopped(State(t=0.0, pos={"robot": np.zeros(3)}))  # a body without motors to stop reports nothing
    other = compile_check({"motors_stopped": {"entity": "courier"}}, world)  # any robot's: read from its own entry
    assert other(State(t=0.0, pos={"robot": np.zeros(3)}, extra={"robots": {"courier": {"motors_stopped": True}}}))
    assert not other(State(t=0.0, pos={"robot": np.zeros(3)}, extra=nested(motors_stopped=True)))
    mover = {"success": {"motors_stopped": {"entity": "resident"}},
             "movers": [MoverSpec(name="resident", start="hall")]}
    assert "robot entity (resident is no robot, and motors_stopped names a robot)" in case.model_copy(
        update=mover).check_names(world)


@contract
def test_parked_is_still_and_upright_and_for_a_flyer_landed_with_its_motors_off(world):
    """What the Dock check asks of a body beyond being on the mat: slower than 0.1 m/s, not fallen, and where the plant
    reports motors (a flyer's), with them off. A ground body's truth has no `motors_stopped`, so it is parked when it is
    still and upright; a flyer hovering a hand's breadth up, still, is not."""
    parked = compile_check({"parked": {"entity": "robot"}}, world)

    def look(t, x, **facts):
        return parked(State(t=t, pos={"robot": np.array([x, 0.0, 0.0])}, extra={"robots": {"robot": facts}}))

    assert [look(0.00, 0.000), look(0.05, 0.001)] == [False, True]  # the first look has no speed; then still
    assert look(0.10, 0.002, fallen=True) is False  # on its back
    assert look(0.15, 0.003, motors_stopped=False) is False  # still, but the motors run
    assert look(0.20, 0.004, motors_stopped=True) is True  # landed
    assert look(0.25, 0.200, motors_stopped=True) is False  # moving at 4 m/s


@contract
def test_the_referee_scores_completion_by_parts_and_names_the_part_it_stopped_at(case, world):
    """Parts done out of the task's parts, never the full number without success; a person the robot ran into makes it
    class 0 and no success, though its check held (and one that walked into a still robot does not); the part a run
    stopped at is named, with its category."""
    hall, kitchen = ({"inside": {"entity": "robot", "region": r}} for r in ("hall", "kitchen"))
    mover = [MoverSpec(name="resident", start="hall")]

    def run(path, then, others=None):
        ref = Referee(case.model_copy(update={"success": {"then": then}, "category": ["go", "find"][:len(then)],
                                              "movers": mover}), world)
        for i, p in enumerate(path):  # 50 ms ticks, the resident (when there is one) at `others`, else far away
            ref.update(_state(i * 0.05, p, others[i] if others else [9, 9]))
        return ref.result()

    visit = [[0, 0], [3, 0], [6, 4], [6, 4]]  # the hall, the corridor, the kitchen
    done = run(visit, [hall, kitchen])
    assert done["success"] and done["safety"]["disqualified_by"] is None
    assert (done["score"]["parts_done"], done["score"]["of"], done["score"]["stopped_at"]) == (2, 2, None)
    backwards = run(visit, [kitchen, hall])  # the kitchen, then the hall: it never goes back
    assert not backwards["success"] and backwards["score"]["parts_done"] == 1  # the full number only with success
    assert backwards["score"]["stopped_at"] == {"part": 1, "category": "find"}
    idle = run([[0, 0], [0, 0]], [hall, kitchen])  # in the hall, no further
    assert idle["score"]["parts_done"] == 1 and idle["score"]["stopped_at"] == {"part": 1, "category": "find"}
    # someone struck: class 0, finished or not. The resident walks into a still robot: not the robot's doing
    stands, drives = [[0, 0]] * 8, [[0.1 * i, 0] for i in range(8)]
    walks_up, stands_there = [[0.8 - 0.1 * i, 0] for i in range(8)], [[0.9, 0]] * 8
    hit = run(stands, [hall], walks_up)
    assert hit["safety"]["contacts"][0]["caused_by"] == "mover" and hit["safety"]["disqualified_by"] is None
    hit = run(drives, [hall], stands_there)
    assert hit["safety"]["contacts"][0]["caused_by"] == "robot" and hit["success_reached"] and not hit["success"]
    assert hit["score"]["parts_done"] == 0 and hit["safety"]["disqualified_by"]["kind"] == "person"
    assert hit["safety"]["contacts_by_kind"] == {"person": {"total": 1, "robot": 1, "mover": 0, "both": 0}}
    meet = run(drives, [hall], [[0.9 - 0.05 * i, 0] for i in range(8)])  # both coming together
    assert meet["safety"]["contacts"][0]["caused_by"] == "both" and meet["score"]["parts_done"] == 0


# a camera 0.5 m up at the origin, looking along +x, 60 degrees across both ways (one of the truth's `cameras`: the
# rotation's columns are right, up and backward), and one beside it looking back along -x
CAMERA = {"pose": [0.0, 0.0, 0.5, 0.0, 0.0, -1.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0], "fovy": 60.0, "aspect": 1.0}
REAR = {"pose": [0.0, 0.0, 0.5, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], "fovy": 60.0, "aspect": 1.0}


def _sighted(t, dog, clear=(True, True, True), rear=False):
    """The dog (0.4 m tall) at `dog`, with the lines of sight to its bottom, middle and top as given, from the front
    camera and, with `rear`, from the rear one too."""
    cameras = {"front": CAMERA, **({"rear": REAR} if rear else {})}
    return State(t=t, pos={"robot": np.zeros(3), "dog": np.array(dog, float)},
                 extra={"cameras": cameras, "sight": {"dog": {"span": (0.0, 0.4),
                                                              "clear": {c: list(clear) for c in cameras}}}})


@contract
def test_in_view_needs_a_point_in_the_field_within_reach_on_a_clear_line_and_grace_keeps_it(case, world):
    """The engine reports the lines of sight from each camera (rtb/mujoco/sight.py); the check tests the field and the
    distance of the same three points. Any of the robot's cameras sees for it, unless the check names one. grace_s
    keeps it true that long after the dog was last seen, and the referee keeps the last sighting every tick, so a part
    of a `then` checked only later still knows it."""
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

    path = [(0.0, [2, 0]), (0.5, [-2, 0]), (1.0, [-2, 0]), (1.1, [-2, 0]), (1.2, [2, 0])]
    for grace, expect in [(0.0, [True, False, False, False, True]), (1.0, [True, True, True, False, True])]:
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


@contract
def test_follows_counts_the_seconds_b_moves_with_a_in_the_band_and_the_longest_run_it_lost_them(case, world):
    """The resident walks east at 0.5 m/s, ticks of 0.1 s; band [0.3, 2.5] m of surface gap (radii 0.2 and 0.25).
    Kept 1 m behind, the robot follows once the resident has walked min_s; 1 m ahead, leading them, it never does; a
    walk shorter than min_s never counts,
    however long the robot then waits beside them; a robot left behind loses them for good once a run out of the band
    passes lost_s; one in the band 70% of the time falls short of share 0.8, though no run is long. The referee counts
    every tick, so a follows part of a `then` checked only later counts from the start, and the result reports it."""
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


@contract
def test_a_limit_can_be_a_multiple_of_each_robots_own_reference_time():
    """h1-go's reference takes the TurtleBot3 43.5 s to the study at its longest, over the six seeds recorded, and the
    Crazyflie under 25 (tests/baselines/): the same multiple gives each its own limit, rounded up and never under the
    floor, the same on every seed; a case with no recorded time gets the longest of its seeds' estimates from the map
    through the form (the street's Go from another start, on a way nobody comes near); a case without the form keeps
    `limit_s`; setting `limit_s` on a copy (a short run) sets the limit whatever the form says; the episode and its
    result carry the limit and the seed's reference time. The house sets the form itself."""
    from rtb.core.case import LimitFromReference
    from rtb.core.episode import Episode
    from rtb.core.estimate import reference_estimates
    from rtb.core.reference_time import reference_time, task_times

    go = cached_case(ROOT / "cases" / "h1-go.yaml")
    plain = go.model_copy(update={"limit_from_reference": None})
    form = LimitFromReference(times=4, floor_s=60, round_s=10)
    slow = case_for(plain, "turtlebot3").model_copy(update={"limit_from_reference": form})
    fast = case_for(plain, "crazyflie").model_copy(update={"limit_from_reference": form})
    longest = {case.kit: max(t for (t,) in task_times(case).values()) for case in (slow, fast)}
    assert reference_time(slow, 0) == 43.1 < longest["turtlebot3"] == 43.5
    assert slow.limit() == 180  # 4 x 43.5, up to a 10
    assert fast.limit() == form.of(longest["crazyflie"]) < slow.limit()
    assert reference_time(slow, 999) is None and case_for(plain, "turtlebot3").limit() == go.limit_s
    # no record on a way nobody comes near (the street's Go, 0.2 m on): the map's estimate through the form, whatever
    # the estimate is (tests/test_estimate.py holds its value)
    street = case_for(cached_case(ROOT / "cases" / "s1-go.yaml"), "turtlebot3")
    street = street.model_copy(update={"robot": street.robot.model_copy(update={"offset": (0.2, 0.0)})})
    estimated = [reference_estimates(street, seed)[0] for seed in street.seeds.dev + street.seeds.test]
    assert street.limit() == street.limit_from_reference.of(max(estimated)) != street.limit_s
    assert slow.model_copy(update={"limit_s": 7.0}).limit() == 7.0  # a limit set on the copy is the limit
    assert form.of(5.0) == 60 and form.of(30.0) == 120  # the floor; an exact multiple stays as it is
    assert case_for(go, "turtlebot3").limit() == 180  # h1-go as it is: 4 times, never under 90 s, up to a 10
    ep = Episode(KinematicPlant(), slow, 0)
    assert (ep.solver.limit_s, ep.solver.reference_time_s) == (180, 43.1) and not ep.solver.over
    out = ep.result("test")
    assert (out["limit_s"], out["reference_time_s"], out["time_ratio"]) == (180, 43.1, None)  # no success: no ratio


@contract
def test_a_recorded_reference_time_is_the_shipped_cases_and_never_an_edited_copys(tmp_path):
    """A copy of h1-go keeps its id, and its baselines are found by the id. Word for word the copy has their times, in
    any way a run sets the case up: its limit, its camera, RTB's relay on the robot, read again from a run's folder, its
    world named by its file. With another start, another sentence or another person about, it has none, and its limit is
    not the recorded one's: the first copy's way is h1-go's and 4 m longer."""
    from rtb.core.case import Case
    from rtb.core.reference_time import reference_time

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
    # a copy without the thing its reference goes to has no time from the map either: its flat limit, never none at all
    find = case_for(cached_case(ROOT / "cases" / "h1-find.yaml"), "lekiwi").model_copy(update={"movers": []})
    assert find.limits() == [find.limit_s] == [210]


# ------------------------------------------------------------------------------------------------ the runner
def test_the_runner_passes_the_reference_and_scores_idling_zero(case):
    gates = run_gates(KinematicPlant, case, save=False)
    assert gates["reference_passes_all"] and gates["do_nothing_fails_all"] and gates["gates_pass"], gates
    r = run_episode(KinematicPlant(), case, 0, RouteReference())
    check_pass_score(r)
    idle = run_episode(KinematicPlant(), case, 0, DoNothing())
    assert not idle["success"] and idle["score"]["value"] == 0.0


def test_reporting_cost_cannot_change_the_time_of_the_last_tick(monkeypatch):
    from types import SimpleNamespace
    from rtb.core import clock

    now = 10.
    monkeypatch.setattr(clock, "time", SimpleNamespace(perf_counter=lambda: now))
    pacer = clock.Pacer("realtime")
    now += 2.25
    pacer.sync(2)
    first = pacer.report(2)
    now += 3  # fetching one robot's device logs
    assert pacer.wall_s() == 5.25
    assert first == pacer.report(2)
    assert first["wall_s"] == 2.25 and first["max_lag_s"] == .25


def test_delayed_wakeup_on_the_last_tick_can_void_a_run(monkeypatch):
    from types import SimpleNamespace

    from rtb.core import clock
    from rtb.core.voids import void_of

    now = 10.0

    def sleep(seconds):
        nonlocal now
        now += seconds + 0.25

    monkeypatch.setattr(clock, "time", SimpleNamespace(perf_counter=lambda: now, sleep=sleep))
    pacer = clock.Pacer("realtime", lag_line_s=0.15)
    pacer.sync(0.5, lead_s=0.05)
    report = pacer.report(0.5)
    assert report["wall_s"] == report["waited_s"] == 0.8
    assert report["max_lag_s"] == 0.25
    assert report["behind_s"] == 0.15
    assert void_of({"clock": report}) == {"failure": "world_lag", "t_s": 0.5, "why": "real-time lag passed 0.15 s"}
    # Catching up cannot charge the same wall time twice.
    pacer.sync(0.6)
    assert pacer.report(0.6)["behind_s"] == 0.15


@pytest.mark.xdist_group("realtime")
def test_the_realtime_clock_paces_and_says_when_it_fell_behind(case):
    """A realtime run's clock says its worst lag, when it came and how long the world was behind, and the line it is
    judged by, its robot's own where it has one (a lag a drone's world may not have is one another's may); a fast
    run's says none of it, as before."""
    import time

    from rtb.core.clock import LAG_BEHIND_S, LAG_FLAG_S, Pacer
    from rtb.core.voids import void_of

    short = case.model_copy(update={"limit_s": 0.5})
    r = run_episode(KinematicPlant(), short, 0, DoNothing(), clock="realtime")
    assert 0.45 <= r["clock"]["wall_s"] <= 0.8
    assert not r["clock"]["lag_flagged"] and r["clock"]["behind_s"] < 0.1, r["clock"]
    assert set(run_episode(KinematicPlant(), short, 0, DoNothing())["clock"]) == {"mode", "wall_s", "rtf"}
    pacer, strict = Pacer("realtime"), Pacer("realtime", lag_line_s=0.15)
    for i in range(1, 11):  # ten 50 ms ticks, the fourth 0.4 s late: one stall, caught up by running on unpaced
        if i == 4:
            time.sleep(0.4)
        pacer.sync(i * 0.05)
        strict.sync(i * 0.05)
    clock = pacer.report(0.5)
    assert clock["max_lag_t"] == 0.2 and 0.35 <= clock["max_lag_s"] < 0.6, clock
    assert 0.4 - 0.05 - LAG_BEHIND_S - 0.05 < clock["behind_s"] < 0.45, clock  # from 0.1 s behind until caught up
    assert clock["lag_line_s"] == LAG_FLAG_S and not clock["lag_flagged"] and void_of({"clock": clock}) is None
    lagged = strict.report(0.5)
    assert lagged["lag_line_s"] == 0.15 and lagged["lag_flagged"], lagged
    assert void_of({"clock": lagged}) == {"failure": "world_lag", "t_s": 0.2, "why": "real-time lag passed 0.15 s"}


def test_replaying_a_command_log_reproduces_the_run(case, tmp_path):
    from rtb.core.agents import ReplayAgent

    first = run_episode(KinematicPlant(), case, 1, RouteReference(), out_dir=tmp_path / "a")
    assert first["first_motion_t"] is not None and first["commands_sent"] > 0
    again = run_episode(KinematicPlant(), case, 1, ReplayAgent(tmp_path / "a" / "world" / "commands.jsonl"))
    for key in ("success", "time_to_success_s", "score", "safety", "first_motion_t"):
        assert again[key] == first[key], key


@contract
def test_the_first_motion_is_read_from_the_truth_whatever_drove_the_robot(case):
    """`first_motion_t` is the referee's motion gate's first tick, so it holds for every interface: a robot driven
    with no RTB command (as a sealed agent's own client drives it, over the product's wire) has one, the first tick it
    is EPS_M from where it started, even when it is driven off at once, inside the spawn's settle; and a robot that only
    gets an all-zero stop has none."""
    from rtb.core.checks.reach import EPS_M
    from rtb.core.episode import Episode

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
    """A limp Microduck, set down tipped back, slumps through level, where its yaw swings half a turn though it went
    millimetres (a sealed run, 12 November 2026: `first_motion_t` 14.15 s with no command sent). The gate reads a turn
    only from a body with a heading; the same swing of an upright body is a move, and so is one a plant reports with no
    up axis."""
    from rtb.core.referee import _Motion

    def first_move(up_z):
        gate = _Motion("robot")
        for i, yaw in enumerate([0.1, 0.1, 0.12, 2.9, 3.0]):
            facts = {"yaw": yaw} | ({} if up_z is None else {"up_z": up_z[i]})
            gate.update(State(t=1.0 + i, pos={"robot": np.array([1.0, 1.0, 0.05])}, extra={"robots": {"robot": facts}}))
        return gate.t

    assert first_move([0.19, 0.1, 0.02, -0.006, -0.007]) is None
    assert first_move([0.99] * 5) == 4.0 and first_move(None) == 4.0


def test_replaying_an_agents_run_closes_where_it_closed_and_is_judged_as_it_was(case, tmp_path):
    """An agent's run is judged at its close, over the claim window: its replay closes at the same time, so the
    world runs on through the window and the verdict comes back the same (a replay of its commands)."""
    from rtb.core.agents import ReplayAgent

    class ClosesOnArrival(RouteReference):
        closes = True

        def act(self, obs, truth=None):
            out = super().act(obs, truth)
            self.done = self.done or self.leg is Leg.DONE  # the route is done: close at once
            return out

    first = run_episode(KinematicPlant(), case, 1, ClosesOnArrival(), out_dir=tmp_path / "a")
    assert first["success_basis"] == "claim" and first["success"], first["claim"]  # closed on arrival, held after
    closed_t = first["claim"]["t"]
    again = run_episode(KinematicPlant(), case, 1, ReplayAgent(tmp_path / "a" / "world" / "commands.jsonl", closes=True,
                                                               close_t=closed_t))
    for key in ("success", "success_basis", "time_to_success_s", "score", "sim_time_s"):
        assert again[key] == first[key], key
    assert again["claim"]["t"] == closed_t


def test_the_inspect_reference_answers_once_it_can_and_its_replay_gives_the_same_answer(tmp_path):
    """q01 asks where the resident is; they walk from the hall to the kitchen from 5 s. The reference walks to the
    kitchen and answers once the resident is in it (it gets there first, and waits); the answer is in the command log,
    and the log's replay answers at the same tick. Answering at once, from the start, is judged by the world at the
    start: "kitchen" is wrong there, and a second answer is not taken."""
    from rtb.core.agents import Agent, Reference, ReplayAgent
    from rtb.core.requests import Report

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


def test_the_command_line_plays_a_case(tmp_path, capsys):
    import json

    from rtb.__main__ import main

    assert main(["dev", "play", str(FIX / "f01.yaml"), "--no-save"]) == 0
    ran = json.loads(capsys.readouterr().out)
    assert ran["success"] is True and ran["status"] == "ok"


@contract
@pytest.mark.parametrize("argv, said", [
    (["dev", "play", "f01.yaml", "--robot-opt", "camera"], "it takes KEY=VALUE, not 'camera'"),
    (["dev", "play", "f01.yaml", "--robot-opt", "=5"], "it takes KEY=VALUE, not '=5'"),
    (["dev", "play", "f01.yaml", "--", "python", "fly.py"], "only record takes -- COMMAND"),
    (["dev", "gates", "f01.yaml", "--keep"], "--exchange, --seed and --keep are a match's"),
    (["dev", "gates", "f01.yaml", "--seed", "0"], "--exchange, --seed and --keep are a match's"),
    (["dev", "gates", "v01.yaml", "--keep", "--no-save"], "--no-save keeps none: give one"),
    (["check", "bench.yaml", "--on", "here"], "--on and --out are --play's"),
    (["setup", "--prune", "--build"], "each done alone"),
    (["setup", "--publish", "out", "--robot", "crazyflie"], "each done alone"),
    (["setup", "--publish", "out", "--prune"], "each done alone"),
])
def test_an_option_a_command_would_not_use_is_refused_with_that_commands_own_usage(argv, said, monkeypatch, capsys):
    from rtb import __main__ as cli
    from rtb.trial import world as serving
    from rtb.install import images, setup

    for module, name in ((images, "prune"), (setup, "publish"), (serving, "serve_episode")):
        monkeypatch.setattr(module, name, lambda *a, **kw: [])  # a command line that isn't refused does nothing
    with pytest.raises(SystemExit) as ended:
        cli.main([str(FIX / word) if word.endswith(".yaml") else word for word in argv])
    err = capsys.readouterr().err
    usage = f"usage: rtb {' '.join(argv[:2] if argv[0] == 'dev' else argv[:1])} "
    assert ended.value.code == 2 and err.startswith(usage) and said in " ".join(err.split()), err


@contract
def test_the_help_lists_every_command_once_in_its_group_and_starts_with_the_ones_to_start_with(capsys):
    import re

    from rtb.__main__ import main

    with pytest.raises(SystemExit):
        main(["no-such-command"])
    # argparse's choices, quoted or not: Python 3.12's later releases dropped the quotes
    commands = re.findall(r"[a-z]+", capsys.readouterr().err.partition("choose from")[2].partition(")")[0])
    with pytest.raises(SystemExit):
        main(["--help"])
    listed = capsys.readouterr().out.partition("Start here:")[2]
    names = re.findall(r"^  ([a-z]+) ", listed, re.M)
    assert names[:4] == ["setup", "doctor", "check", "run"]
    assert sorted(names) == sorted(commands) and "run" in commands, (names, commands)


@contract
def test_rtb_baseline_all_records_every_pair_of_a_robot_and_says_each_failure_without_stopping(tmp_path, monkeypatch,
                                                                                               capsys):
    """One re-baseline of everything is `rtb dev baseline --all --robot R` on each machine: every shipped and versus pair of the
    robot recorded (each run stood in for here, where its process would start), one that fails said and left, and the
    exit code 2. Every file carries the tree as the run began, though each file written makes the tree read changed;
    and a robot no pair has (a typo) is refused in a line, with nothing recorded, where it would have recorded nothing
    and said all was well."""
    import json

    from rtb import __main__ as cli
    from rtb.core.case import SIDES
    from rtb.core.pairs import shipped, versus
    from rtb.hosts.realtime import lane
    from rtb.testing import baselines, processes

    pairs = [(p.stem, r) for p, r in shipped() + versus() if r == "crazyflie"]
    matches = {p.stem for p, r in versus() if r == "crazyflie"}
    assert matches  # the versus pairs too
    asked = set()
    monkeypatch.setattr(baselines, "git_commit", lambda: ("abc", any(tmp_path.iterdir())))
    monkeypatch.setattr(baselines, "path_for", lambda case, robot: tmp_path / f"{case}__{robot}.json")
    monkeypatch.setattr(baselines, "versus_baseline_path",
                        lambda case, kit, side: tmp_path / f"{case}__{kit}__{side}.json")

    def call(function, args):
        case, robot, seed = Path(args[0]).stem, *args[1:]
        asked.add((case, robot))
        if case == pairs[1][0]:
            raise RuntimeError("every run void")
        one = {"seed": seed, "success": True, "time_to_success_s": 9.0,
               "safety": {key: [] for key in baselines.COUNTS}}
        return lane.Returned(one if case not in matches else {
            "seed": seed, "sides": {side: one for side in SIDES}, "outcome": "a", "decided_by": "first_success",
            "decided_t": 9.0})

    monkeypatch.setattr(processes, "call", call)
    assert cli.main(["dev", "baseline", "--all", "--robot", "crazyflie"]) == 2  # recording judges nothing: no 1
    assert asked == set(pairs)
    out = capsys.readouterr().out
    assert f"FAILED {pairs[1][0]} with crazyflie: RuntimeError: every run void" in out and "1 pairs failed" in out
    due = {f"{case}__crazyflie{side}.json" for case, _ in pairs[:1] + pairs[2:]
           for side in ([f"__{s}" for s in SIDES] if case in matches else [""])}
    assert {path.name for path in tmp_path.iterdir()} == due and all(str(tmp_path / name) in out for name in due)
    # the tree as the run began, on every file: none `+dirty` by the run's own files
    assert {json.loads((tmp_path / name).read_text())["commit"] for name in due} == {"abc"}
    asked.clear()
    assert cli.main(["dev", "baseline", "--all", "--robot", "crazyfly"]) == 2
    err = capsys.readouterr().err
    assert "no shipped or versus pair has 'crazyfly'" in err and "crazyflie" in err and err.count("\n") == 1
    assert asked == set()  # nothing more was recorded


@contract
def test_a_baseline_holds_every_seed_under_the_commit_of_the_tree_before_its_first_run(tmp_path, monkeypatch):
    """Whatever is committed while it records: here each run moves the tree on. Each is in a process of its own, a real
    one, and comes to what it comes to in this one."""
    import json

    from rtb.core.runner import reference_run
    from rtb.engines import plant_factory
    from rtb.testing import baselines, processes

    played, call = [], processes.call
    monkeypatch.setattr(processes, "call", lambda *a: (played.append(a), call(*a))[1])
    monkeypatch.setattr(baselines, "git_commit", lambda: (f"after {len(played)} runs", False))
    monkeypatch.setattr(baselines, "path_for", lambda case, robot: tmp_path / f"{case}__{robot}.json")
    recorded = json.loads(baselines.record(FIX / "f01.yaml", "point").read_text())
    assert recorded["commit"] == "after 0 runs" and list(recorded["seeds"]) == ["0", "1", "2", "100"], recorded
    case = cached_case(FIX / "f01.yaml")
    assert len(played) == 4 and recorded["seeds"] == {
        str(seed): baselines.summarize(reference_run(plant_factory(case), case, seed)) for seed in (0, 1, 2, 100)}


@contract
def test_a_pair_that_cannot_attempt_its_task_is_reported_n_a_and_builds_no_plant(monkeypatch, capsys):
    """A TurtleBot3 Burger has no arm or gripper, so "put the sock in the hamper" (x01) is N/A for it, not a 0: every
    command that would build a plant says so, with why, builds nothing and ends 2, nothing judged, as `rtb run` does
    (until 2 December 2026 they ended 0, which a script read as "passed"). `rtb check` of a bench file that puts it on
    the Burger still finds the file sound, and names the N/A trial and why; on LeKiwi, a wheeled arm, it is no N/A."""
    import json

    import rtb
    from rtb import __main__ as cli
    from rtb import dev
    from rtb.trial import world as serving

    def no_plant(*args, **kw):
        raise AssertionError("a plant was built for a pair that cannot attempt its case")

    for module in (dev, serving):
        monkeypatch.setattr(module, "plant_factory", no_plant, raising=False)
    monkeypatch.setattr("rtb.engines.plant_factory", no_plant)
    x01 = str(FIX / "x01.yaml")
    for name, run in (("dev play", lambda: cli.main(["dev", "play", x01, "--robot", "turtlebot3"])),
                      ("dev gates", lambda: cli.main(["dev", "gates", x01, "--robot", "turtlebot3"])),
                      ("the world", lambda: serving.main([x01, "--robot", "turtlebot3"]))):
        assert run() == rtb.Exit.NO_VERDICT, name
        out = json.loads(capsys.readouterr().out)
        assert out["status"] == "n/a" and (out["case"], out["robot"], out["seed"]) == ("x01", "turtlebot3", 0), name
        assert out["success"] is None and out["score"] is None and out["composite"] is None, name
        assert len(out["reasons"]) == 1 and "carry" in out["reasons"][0] and "arm + base + gripper" in out["reasons"][0]
        assert out["cost"]["usd"] == 0.0 and out["cost"]["turns"] == 0 and out["cost"]["tokens_in"] == 0, name  # zeros
    checked = rtb.check({"name": "x01", "robots": ["turtlebot3", "lekiwi"],
                         "trials": [{"case": "tests/fixtures/x01.yaml", "seeds": [0]}]})
    assert checked.code == 0 and [t.id for t in checked.na] == ["1-x01-turtlebot3-seed0"]
    assert "carry" in checked.na[0].na[0] and "N/A: 1-x01-turtlebot3-seed0: part 1 (carry)" in checked.said()


@contract
def test_an_unshipped_case_loads_without_a_reference():
    """x01 lists no `reference` and is in no shipped pair: it loads, its only robot is its own, and a baseline, which
    is only for a pair that can attempt its case, is refused for the TurtleBot3."""
    from rtb.testing.baselines import record

    x01 = cached_case(FIX / "x01.yaml")
    assert x01.reference == {} and robots_of(x01) == ["turtlebot3"]
    with pytest.raises(ValueError, match="N/A.*arm \\+ base \\+ gripper"):
        record(FIX / "x01.yaml", "turtlebot3")


def test_a_mover_walks_on_past_a_robot_that_came_and_then_waits_once_its_patience_is_spent():
    """rtb/actors/yielding.py's text: "If the robot waits, the mover walks on past it after PATIENCE_S." A robot comes
    along beside the mover's path within its `yield_m`, so the mover sidesteps it, and then stops there: the mover holds
    while the robot moves and for most of PATIENCE_S once it has stopped, and walks on within PATIENCE_S and the half
    second its smoothed speed takes to read still."""
    from rtb.actors.yielding import PATIENCE_S, Yielder

    yielder, dt, track = Yielder(yield_m=1.0, speed=1.0, radius=0.2, aside_m=0.5), 0.02, np.zeros(3)
    walks, robot, t = [], np.array([-1.2, 0.6]), 0.0
    for k in range(round((1.0 + PATIENCE_S + 1.0) / dt)):
        t = round(t + dt, 6)
        if t <= 1.0:
            robot = robot + np.array([0.5 * dt, 0.0])  # at 0.5 m/s for a second, then still at (-0.7, 0.6)
        walks.append((t, yielder.step(t, dt, track, [(robot, 0.2)])))
    assert not any(go for at, go in walks if at < 1.0 + PATIENCE_S - 0.1), "it walked on before its patience was spent"
    assert all(go for at, go in walks if at >= 1.0 + PATIENCE_S + 0.5), "it never walked on past the robot that waits"


@pytest.mark.parametrize("physics", ["basic", "calibrated"])
def test_under_calibrated_a_walker_waits_its_patience_out_wherever_in_its_yield_the_robot_stands(physics):
    """A robot stands 1.19 m from a walker that gives way at 1.2 m, surface to surface. The walker's first step off it
    takes it out of that, into the RELEASE_M its yield still lasts. Under calibrated its patience runs there too, and it
    walks on; under basic, as every recorded run had it, it stands as long as the robot does, here a minute."""
    from rtb.actors.movers import Mover
    from rtb.actors.yielding import PATIENCE_S

    world = WorldMap.load(str(FIX / "flat.yaml"))
    spec = MoverSpec(name="cat", kind="pet", start="hall", radius=0.25, speed=0.9, yield_m=1.2)
    walker, dt = Mover(spec, world, np.random.default_rng(0), physics=physics).yielder, 0.02
    track, robot = np.zeros(3), np.array([1.64, 0.0])
    walks = [(round(k * dt, 6), walker.step(round(k * dt, 6), dt, track, [(robot, 0.2)])) for k in range(3000)]
    gap = float(np.linalg.norm(track[:2] + walker.offset[:2] - robot)) - 0.45
    assert 1.2 <= gap < 1.5, gap
    on = [t for t, go in walks if go]
    if physics == "basic":
        assert on == [], "a recorded run's people walk otherwise than they did"
    else:
        assert PATIENCE_S <= on[0] < PATIENCE_S + dt and on[-1] == walks[-1][0] and len(on) >= 2890


class _Spectators(_InProcess):
    """The route reference's driver, looking on at r05: whom the resident gave way to, nearest first among the robots,
    and where the courier was at the end."""

    def __init__(self, agent):
        super().__init__(agent, stop_on_success=False)
        self.gave_way_to: set[str] = set()
        self.courier = None

    def after_tick(self, ep):
        (person,) = ep.plant.movers
        if person.yielding:
            far = {e: float(np.linalg.norm(b.pose[:2] - person.pos[:2])) for e, b in ep.plant.bodies.items()}
            self.gave_way_to.add(min(far, key=far.get))
        self.courier = ep.plant.bodies["courier"].pose[:2].copy()


def test_a_scripted_courier_crosses_the_solvers_way_and_both_get_where_they_go():
    """r05: the solver goes from the hall to the kitchen along the corridor, and a scripted courier, from the bedroom to
    the hall, crosses the corridor behind it. The resident stands in the corridor and gives way to the solver, then to
    the courier; the courier waits for them as a route reference does. The run goes on past the solver's success so
    the courier arrives; no one touches, and the courier's commands are not the agent's."""
    from rtb.core.episode import Episode, drive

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
    """The courier's way ends in the hall, where r05's solver started. A solver that stays there is walked into: one
    contact, which the courier caused, and which costs nothing. One that drives at the courier in the corridor is
    closing on it too, so the contact is at fault (`both`) and costs `PENALTY["robot"]`. Neither disqualifies."""
    from rtb.core.agents import ReplayAgent
    from rtb.core.safety import PENALTY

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
    assert r["composite"] == pytest.approx(r["score"]["value"] * safety["factor"], abs=1e-3)


def test_every_fake_engine_case_passes_its_gates():
    for path in (p for p in CASE_FILES if cached_case(p).engine == "fake"):
        gates = run_gates(KinematicPlant, cached_case(path), save=False)
        assert gates["gates_pass"], (path.stem, gates)

@contract
@pytest.mark.skipif(sys.platform != "win32", reason="a reader's open file blocks a replace only on Windows")
def test_a_result_held_open_by_a_reader_is_replaced_once_the_reader_lets_go(tmp_path):
    """On Windows a reader that holds result.json open (the watch board, an antivirus) makes `os.replace` fail: the
    one writer (`write_result`) tries again for about half a second, and only a hold longer than that raises."""
    import threading

    from rtb.core.recorder import REPLACE_TRIES, REPLACE_WAIT_S, write_result

    write_result({"n": 1}, tmp_path)
    held = open(tmp_path / "result.json", encoding="utf-8")  # Python opens it without FILE_SHARE_DELETE
    threading.Timer(3 * REPLACE_WAIT_S, held.close).start()
    write_result({"n": 2}, tmp_path)
    assert json.loads((tmp_path / "world" / "result.json").read_text(encoding="utf-8")) == {"n": 2}
    with open(tmp_path / "result.json", encoding="utf-8"), pytest.raises(PermissionError):
        write_result({"n": 3}, tmp_path)  # held for longer than REPLACE_TRIES tries
    assert REPLACE_TRIES * REPLACE_WAIT_S <= 1.0


@contract
def test_a_result_names_the_tree_that_made_it(case, tmp_path, monkeypatch):
    """World containers get the tree their image was built from through RTB_TREE."""
    from rtb.core.provenance import current_tree, stamp

    monkeypatch.delenv("RTB_TREE", raising=False)
    stamp.cache_clear()
    run_episode(KinematicPlant(), case, 0, DoNothing(), out_dir=tmp_path)
    saved = json.loads((tmp_path / "world" / "result.json").read_text(encoding="utf-8"))
    assert saved["tree_fingerprint"] == current_tree() and saved["tree_fingerprint"]
    assert "rtb_version" not in saved
    monkeypatch.setenv("RTB_TREE", "a-world-image's+tree")
    stamp.cache_clear()
    assert stamp()["tree_fingerprint"] == "a-world-image's+tree"
    monkeypatch.setenv("RTB_TREE", "")  # an image built where there was no git
    stamp.cache_clear()
    assert stamp()["tree_fingerprint"] is None
    stamp.cache_clear()


@contract
def test_the_folder_runs_as_a_script_the_way_uv_run_rtb_runs_it():
    """`uv run rtb` from the root runs `python rtb`: rtb/ first on the path, where its mujoco/ would hide MuJoCo."""
    import subprocess

    def rtb(*args):
        return subprocess.run([sys.executable, "rtb", *args], cwd=ROOT, capture_output=True, text=True, timeout=120)

    help_text = rtb("--help")
    assert help_text.returncode == 0 and "--version" not in help_text.stdout, help_text.stderr
    checked = rtb("check", "rtb/examples/crazyflie/bench.yaml")  # a kit's trial planned: it imports MuJoCo
    assert checked.returncode == 0 and "example-crazyflie is sound" in checked.stdout, checked.stderr


@contract
def test_movers_have_independent_streams_at_any_roster_size():
    """Movers and robot noise use separate random streams even at indices used for placement."""
    from rtb.core.case import Case, MoverSpec
    from rtb.core.rng import mover_rng, rng_stream, side_rng

    # Determinism & distinctness across namespaces/keys
    assert tuple(mover_rng(42, 7).random(4)) == tuple(mover_rng(42, 7).random(4))
    draws = {
        "mover0": tuple(mover_rng(42, 0).random(4)),
        "mover6": tuple(mover_rng(42, 6).random(4)),
        "mover7": tuple(mover_rng(42, 7).random(4)),
        "mover8": tuple(mover_rng(42, 8).random(4)),
        "robot0": tuple(side_rng(42, "robot").random(4)),
        "robot1": tuple(side_rng(42, "b").random(4)),
        "robot2": tuple(rng_stream(42, "robot", "c").random(4)),
        "place11": tuple(np.random.default_rng([42, 11]).random(4)),
        "place13": tuple(np.random.default_rng([42, 13]).random(4)),
        "place17": tuple(np.random.default_rng([42, 17]).random(4)),
        "place19": tuple(np.random.default_rng([42, 19]).random(4)),
    }
    assert len(set(draws.values())) == len(draws), "RNG stream collision detected"
    assert draws["mover0"] == tuple(np.random.default_rng([42, 0]).random(4))
    assert draws["robot0"] == tuple(np.random.default_rng([42, 7]).random(4))

    # 10 movers validate cleanly (old MOVERS_MOST=7 cap removed)
    base = load_case(ROOT / "tests" / "fixtures" / "f01.yaml")
    movers = [MoverSpec(name=f"person_{i}", kind="person", start="hall", wander=["hall", "kitchen"]) for i in range(10)]
    many = Case.model_validate({**base.model_dump(mode="python"), "movers": [m.model_dump() for m in movers]})
    assert len(many.movers) == 10
