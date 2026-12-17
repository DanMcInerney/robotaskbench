"""A task's time limit: one on every seed, from the recorded runs, and from the map where none is recorded
(rtb/core/estimate.py, `Case.limits`).

Against the recorded runs: the estimate of every recorded Go, Dock and Find in tests/baselines/ is close enough to the
time the reference took to set a limit by, and where a baseline exists every limit is the one its longest time gives.
Against F2's drawn chains on LeKiwi: the way there a Push far from its crate is given on top of its
flat limit, and the task after a Carry, timed from where the Carry backed out. After a Cover, a Push and a Follow, which
may end at several places: every later limit is for the longest way from any of them, measured along the references'
own paths. On the fake plant and the flat map: the estimate of f02's chain, a Pickup's way there and a Go's from the
corners of a Cover's floor against the map's own distances, the estimate against the reference's run, and the one
number reaching the prompt, `status`, the world and the result.
"""

import itertools
import json
import math
import socket
import threading
import time
from collections import Counter
from pathlib import Path
from typing import get_args

import numpy as np
import pytest
import yaml
from casefiles import case as cached_case

from rtb.core.abilities import STATION, setting_of
from rtb.core.agents import DoNothing, Reference
from rtb.core.bridge import serve_episode
from rtb.core.bridge_client import BridgeClient
from rtb.core.case import SETTLE_S, Category, LimitFromReference, load_case
from rtb.core.checks import regions_in
from rtb.core.episode import Episode
from rtb.core.estimate import estimates, pace_for, reference_estimates
from rtb.core.pairs import case_for, shipped
from rtb.core.references import DockReference, RouteReference
from rtb.core.runner import run_episode
from rtb.core.world import WorldMap
from rtb.fake.plant import KinematicPlant
from rtb.kits.sheet import Pace
from rtb.box import task as task_text
from rtb.kits import KITS
from rtb.testing.pace import MOST_TIMES, outside

ROOT = Path(__file__).resolve().parents[1]
FIX = Path(__file__).parent / "fixtures"
BASELINES = ROOT / "tests" / "baselines"
contract = pytest.mark.contract


def _baselines() -> list[dict]:
    return [json.loads(f.read_text(encoding="utf-8")) for f in sorted(BASELINES.glob("*.json"))]


def _recorded(row: dict) -> list[float] | None:
    """A baseline's seed: the reference's time over each task, or None where it did not succeed."""
    if not row.get("success") or row.get("time_to_success_s") is None:
        return None
    return [float(x) for x in row["parts_s"]] if row.get("parts_s") else [float(row["time_to_success_s"])]


# ------------------------------------------------------------------------------------------------ against the recorded runs
# What is required of an estimate, and it is one-sided: on every recorded Go, Dock and Find, the limit the estimate
# gives through the case's own form is never under the limit the recorded time gives. A limit from too short an
# estimate is tighter than a recording's would be, and a chain ends at the first task that runs out of time; too long
# a one harms nobody, so the only bound above is a pin against a way read wrongly (`pace.MOST_TIMES`). Both numbers
# compared come from the baseline and the case's form; `pace.outside` is the one owner of the verdict, `rtb dev pace`'s too.
#
# The tasks whose way a person of the case may come within the scene rule's 1.5 m of, which have no estimate: the
# reference waits for whoever is in its way, and no map says how long. The first seven are cases written to send the
# robot past people (h1-go-b's guest stands in the kitchen's doorway until the robot is 1.5 m off); the last is one
# seed of the office's Find, where the box lies 1.35 m from where the cook stands.
# And, since the tempo cases (28 November 2026): the two Finds of a thing that does not stay put, o1-find-c's visitor
# who walks from room to room and d1-find-c's ball that rolls off when the robot comes up, whose reference goes
# after the thing (`track`) and has no one way a map could measure. And o1-go-b, a Go whose reference waits for the
# two who cross its way (`crossing`).
PEOPLE_NEAR = {("h1-go", 0), ("h1-go-b", 0), ("h2-go-go", 0), ("h2-go-go", 1), ("h2-go-go-b", 0), ("h2-go-go-b", 1),
               ("o1-go", 0), ("o1-find-c", 0), ("d1-find-c", 0), ("o1-go-b", 0)}
PEOPLE_NEAR_ON_A_SEED = {("o1-find", 0, 103)}
# The requirement: Go, Dock and Find have an estimate, and no other block has. The others are whatever blocks there
# are (`Category`), so a block added later is held to having none until this line says it has one.
NO_ESTIMATE = set(get_args(Category)) - {"go", "dock", "find"}
# Of those, the blocks whose end the map places, so that the task after one has a start known: a Carry and a Pickup
# end backed out from their last step. The task after any other has none, nor has every task after it.
PLACED = {"carry", "pickup"}
ONE_SENTENCE = {"h3-go-go-go-b"}  # its rooms are one sentence's stops, with no one way: no estimate, and one limit
# The robots bolted to a station (the reBot B601-DM and the SO-101; rtb/core/abilities.py): they go no way along the
# map and have no pace, so no task of theirs has an estimate, a Find at a station neither
AT_STATION = {robot for robot in KITS if setting_of(robot) == STATION}


def _blocks(case_id: str) -> list[str]:
    """The blocks a shipped case's id names, one a task: `h3-go-find-dock` has go, find and dock, `h1-go-b` go."""
    head, *names = case_id.split("-")
    return names[:int(head[1:])]


def _runs(base: dict) -> int:
    """The seeds of a baseline file on which its reference succeeded, by the file's own word."""
    return sum(1 for row in base["seeds"].values() if row["success"])


def _tasks_with_an_estimate() -> Counter:
    """The recorded tasks of each block that must have an estimate, counted from the baseline files and the cases'
    ids alone, so the count moves with the recordings: every task of a successful run of a block with one, up to the
    first whose end the map does not place (a task after it has none, since where it starts is not known)."""
    tasks: Counter = Counter()
    for base in _baselines():
        if base["case"] in ONE_SENTENCE or base["robot"] in AT_STATION:
            continue
        blocks = _blocks(base["case"])
        known = next((i for i, block in enumerate(blocks) if block in NO_ESTIMATE - PLACED), len(blocks))
        for part, block in enumerate(blocks[:known]):
            if block not in NO_ESTIMATE and (base["case"], part) not in PEOPLE_NEAR:
                tasks[block] += _runs(base) - sum(1 for seed, row in base["seeds"].items() if row["success"]
                                                  and (base["case"], part, int(seed)) in PEOPLE_NEAR_ON_A_SEED)
    return tasks


@contract
def test_no_estimate_of_a_recorded_go_dock_or_find_gives_a_limit_under_the_recorded_times():
    seen, kits, wrong = Counter(), Counter(), []
    for base in _baselines():
        case = case_for(cached_case(ROOT / "cases" / f"{base['case']}.yaml"), base["robot"])
        for seed, row in base["seeds"].items():
            took = _recorded(row)
            if took is None:
                continue
            estimates = reference_estimates(case, int(seed))
            assert len(estimates) == len(took) == len(case.legs())
            if base["robot"] in AT_STATION:
                assert estimates == [None] * len(took), (case.id, int(seed))
                continue
            for part, (leg, estimate, t) in enumerate(zip(case.legs(), estimates, took)):
                block, where = leg.category[0], (case.id, base["robot"], int(seed), part)
                if leg.reference.get("kind") == "stops":  # one sentence in parts (h3-go-go-go-b): no one way
                    assert estimate is None, where
                    continue
                # its start not known
                after = any(before.category[0] in NO_ESTIMATE - PLACED for before in case.legs()[:part])
                near = (case.id, part) in PEOPLE_NEAR or (case.id, part, int(seed)) in PEOPLE_NEAR_ON_A_SEED
                assert (estimate is None) == (block in NO_ESTIMATE or after or near), where
                if estimate is None:
                    continue
                seen[block] += 1
                kits[base["robot"]] += 1
                why = outside(case.tasks[part].limit_from_reference or case.limit_from_reference if case.tasks
                              else case.limit_from_reference, estimate, t)
                if why is not None:
                    wrong.append((*where, why))
    assert wrong == []
    assert seen == _tasks_with_an_estimate() and set(seen) == {"go", "dock", "find"}
    assert set(kits) == set(KITS) - AT_STATION and min(kits.values()) >= 12  # each kit of the floor, the Pupper on 12
    assert AT_STATION == {"b601", "so101"}


def test_the_verdict_is_the_limits_through_the_form_and_a_pin_above():
    """4 times, never under 90 s, up to a 10: 20 s and 22 s both give 90 s; 24 s gives 100 s where 26 s gives 110."""
    form = LimitFromReference(times=4, floor_s=90, round_s=10)
    assert outside(form, 20.0, 22.0) is None and outside(form, 26.0, 26.0) is None
    assert "under the 110 s" in outside(form, 24.0, 26.0)
    assert outside(form, 3 * 26.0, 26.0) is None and "over 3 times" in outside(form, 3 * 26.0 + 1, 26.0)


def test_rtb_pace_says_inside_only_of_a_pace_that_is(monkeypatch, capsys):
    import dataclasses

    from rtb.robots.turtlebot3 import kit as turtlebot3
    from rtb.testing.pace import report

    assert report(["turtlebot3"]) == 0
    said = capsys.readouterr().out
    assert ": 0 outside what is required" in said and "OUTSIDE" not in said
    short = dataclasses.replace(turtlebot3.SHEET.pace, margin=0.9)  # every estimate a tenth under its fit
    monkeypatch.setattr(turtlebot3, "SHEET", dataclasses.replace(turtlebot3.SHEET, pace=short))
    assert report(["turtlebot3"]) == 1
    said = capsys.readouterr().out
    assert "OUTSIDE" in said and ": 0 outside what is required\n    the fit" not in said.split("fitted:")[0]
    with pytest.raises(ValueError, match="no kit"):
        report(["nope"])


def _unrecorded(case, monkeypatch):
    """The case as it would be with no baseline: every seed's limit from the map."""
    monkeypatch.setattr("rtb.core.case.task_times", lambda case: {})
    return case


@contract
def test_a_task_whose_way_people_may_come_near_has_no_estimate_and_keeps_its_files_limit(monkeypatch):
    """h1-go-b: the guest stands in the kitchen's doorway, on the way, and the reference may wait 40 s for them. With
    no recorded run the limit is the file's 300 s, as before there was an estimate."""
    blocked = _unrecorded(case_for(cached_case(ROOT / "cases" / "h1-go-b.yaml"), "crazyflie"), monkeypatch)
    assert reference_estimates(blocked, 999) == [None] and blocked.limit() == blocked.limit_s == 300
    # in a chain, the task after one with people near still has its estimate: where it starts is known
    chain = case_for(cached_case(ROOT / "cases" / "h2-go-go.yaml"), "lekiwi")
    assert reference_estimates(chain, 999) == [None, None]  # both of its ways pass the kitchen's people
    office = case_for(cached_case(ROOT / "cases" / "o1-find.yaml"), "lekiwi")
    assert reference_estimates(office, 103) == [None] and reference_estimates(office, 0) != [None]


@contract
@pytest.mark.parametrize("case", ["cases/o2-go-find.yaml", "cases/d1-find.yaml",
                                  "house@hall/0: go:kitchen, find:red_toy, dock"])
def test_a_limit_is_one_on_every_seed_and_says_nothing_of_where_the_seed_put_the_thing(case):
    """The prompt states the limit, and the reference's time is short where the thing is near: limits of each seed's
    own were 364 to 514 s on o2-go-find's six recorded seeds and 564 s on 999, and the chain's, from the map, were 538
    to 778 s. The seed puts its thing in several places here, and the episode's limit is one."""
    case = case_for(load_case(str(ROOT / case) if case.endswith(".yaml") else case), "lekiwi")
    seeds = [*case.seeds.dev, *case.seeds.test, 3, 999]
    assert len({tuple(t for e in estimates(case, seed) for t in (e.whole, e.there)) for seed in seeds}) > 1
    assert len({Episode(KinematicPlant(), case, seed).limit_s for seed in seeds}) == 1


@contract
def test_where_a_baseline_records_its_times_every_limit_is_what_the_longest_gives():
    """Every shipped pair, whole cases and each task of the chains: the limit is the case file's multiple of the longest
    time recorded, worked out here from the baseline's own numbers. LeKiwi's Find in o2-go-find, whose box the seed puts
    near or far, took 18 to 54.15 s: its limit, which the prompt states, was 90 to 220 s by the seed, and is 220 s."""
    checked = 0
    for path, robot in shipped():
        case = case_for(cached_case(path), robot)
        base = json.loads((BASELINES / f"{case.id}__{robot}.json").read_text(encoding="utf-8"))
        # each task's own form, or its case's (a composed Cover's is not a Go's)
        forms = [task.limit_from_reference or case.limit_from_reference for task in case.tasks or [case]]
        took = [_recorded(base["seeds"][str(seed)]) for seed in [*case.seeds.dev, *case.seeds.test]]
        assert None not in took, (case.id, robot)  # every seed of every pair is recorded
        if None in forms:
            continue
        limits = [max(form.floor_s, math.ceil(form.times * max(times) / form.round_s - 1e-9) * form.round_s)
                  for form, times in zip(forms, zip(*took))]
        assert case.limits() == limits, (case.id, robot)
        assert case.limit() == sum(limits) + sum(leg.claim_window_s for leg in case.legs()[:-1])
        assert [leg.limit_s for leg in case.timed().legs()] == limits
        checked += len(limits) * len(took)
    lekiwi = case_for(cached_case(ROOT / "cases" / "o2-go-find.yaml"), "lekiwi")
    assert lekiwi.limits()[1] == 220
    # every shipped pair's recorded seeds, a chain's tasks counted one by one: from the manifest, the baseline files and
    # the cases' ids, and none of it from the cases as loaded
    manifest = yaml.safe_load((ROOT / "cases" / "shipped.yaml").read_text(encoding="utf-8"))
    recorded = sum(_runs(json.loads((BASELINES / f"{case_id}__{robot}.json").read_text(encoding="utf-8")))
                   * (1 if case_id in ONE_SENTENCE else len(_blocks(case_id)))
                   for case_id, robots in manifest.items() for robot in robots)
    assert checked == recorded and recorded >= 810  # 810 on 27 November 2026, before the chains pinned that day


@contract
def test_a_block_with_no_estimate_has_its_way_there_on_top_of_limit_s_and_a_case_with_no_form_keeps_limit_s(monkeypatch):
    """With no baseline, a shipped case of a block with no estimate of its own is given its file's `limit_s` with the
    map's time for its way there on top, the longest of its seeds', rounded up as its form rounds; h1-inspect's person
    walks off before the robot comes, where no map says, so it keeps its `limit_s`. So does every case of an arm at a
    station, which goes nowhere."""
    given, kept = Counter(), set()
    for path, robot in shipped():
        case = _unrecorded(case_for(cached_case(path), robot), monkeypatch)
        if case.tasks or case.category[0] not in NO_ESTIMATE:
            continue
        found = [e for seed in case.seeds.dev + case.seeds.test for e in estimates(case, seed)]
        limit, flat = case.limit(), case.limit_s
        assert {e.whole for e in found} == {None}, case.id
        there = {e.there for e in found}
        if robot in AT_STATION or there == {None}:
            assert there == {None} and limit == flat, case.id
            kept |= {case.id} if robot not in AT_STATION else set()
            continue
        assert flat + max(there) <= limit < flat + max(there) + case.limit_from_reference.round_s, case.id
        assert case.model_copy(update={"limit_from_reference": None}).limit() == flat  # no form: its own
        given[case.category[0]] += 1
    assert kept == {"h1-inspect"}
    assert set(given) == {"carry", "cover", "follow", "inspect", "pickup", "push"} and sum(given.values()) >= 40
    go = case_for(cached_case(ROOT / "cases" / "s1-go.yaml"), "turtlebot3")
    longest = max(reference_estimates(go, seed)[0] for seed in go.seeds.dev + go.seeds.test)
    assert go.limit() == go.limit_from_reference.of(longest) != go.limit_s
    assert go.model_copy(update={"limit_from_reference": None}).limit() == go.limit_s
    assert go.model_copy(update={"limit_s": 7.0}).limit() == 7.0  # a limit set on a copy is the limit


def test_a_robot_with_no_pace_keeps_limit_s(monkeypatch):
    import dataclasses

    from rtb.robots.turtlebot3 import kit as turtlebot3

    go = case_for(cached_case(ROOT / "cases" / "s1-go.yaml"), "turtlebot3")
    monkeypatch.setattr(turtlebot3, "SHEET", dataclasses.replace(turtlebot3.SHEET, pace=None))
    assert go.limit() == 350  # its recorded times', as ever: 4 times 85.1 s, up to a 10
    assert reference_estimates(go, 999) == [None] and _unrecorded(go, monkeypatch).limit() == go.limit_s


# ------------------------------------------------------------------------------------------------ against F2's chains
# F2's drawn chains on LeKiwi, run by the reference on 29 November 2026. Chain 13 ran out of time on every seed: its Push began 25 m from its crate,
# across the depot, and the crate first moved 151.3, 144.3 and 139.2 s after the Push was given, of its flat 240 s.
CHAIN_13 = "depot@ws_in/135: carry:parts_box>charging, push:blue_crate>blue_barrel"
CRATE_REACHED_S = {0: 151.3, 1: 144.3, 2: 139.2}
# The seconds the reference took over the task after a Carry, on each seed it got that far. Each starts where the
# Carry backed out from putting its thing down, and has its estimate:
AFTER_A_CARRY = {"house@corr_bath/180: carry:red_cup>kitchen, dock": {0: 26.15, 1: 24.4, 2: 24.4},
                 "street@florist_door/135: carry:packet>blue_door, dock": {0: 23.2, 1: 22.2},
                 "office@lobby_w/135: carry:red_cup>kitchen, go:meeting_a": {0: 102.85, 2: 93.75}}
# and two have none: the depot's Dock, whose way runs over the box its Carry put down on the charging square (the
# reference shoved it aside, where the estimate from the map is 17.6 s), and the house's Go after a Push, which starts
# behind the carton wherever the Push left it.
NOT_ESTIMATED = {"depot@bench/135: carry:parts_box>charging, dock": {0: 24.35, 1: 22.8, 2: 21.6},
                 "house@bathroom/135: push:carton>dining, go:bathroom": {0: 67.55}}


@contract
def test_a_push_far_from_its_crate_is_given_the_way_there_on_top_of_its_flat_limit():
    case = load_case(CHAIN_13)
    assert case.robot.name == "lekiwi" and [leg.limit_s for leg in case.legs()] == [300, 240]
    carry, push = case.limits()
    for seed, reached in CRATE_REACHED_S.items():
        assert 240 + reached <= push <= 240 + MOST_TIMES * reached, (seed, push)  # the pin: a way read wrongly
    assert carry > 300  # its way to the box, from the chain's start, on top too


@contract
def test_the_task_after_a_carry_starts_where_it_backed_out_and_its_estimate_holds_against_f2s_runs():
    for text, took in AFTER_A_CARRY.items():
        case = load_case(text)
        form = case.tasks[1].limit_from_reference or case.limit_from_reference
        for seed, t in took.items():
            carry, after = estimates(case, seed)
            assert carry.there is not None and after.whole is not None, (text, seed)
            assert outside(form, after.whole, t) is None, (text, seed)
    for text, took in NOT_ESTIMATED.items():
        case = load_case(text)
        form = case.tasks[1].limit_from_reference or case.limit_from_reference
        for seed, t in took.items():
            assert estimates(case, seed)[1].whole is None, (text, seed)
            assert case.limits()[1] == case.legs()[1].limit_s >= form.of(t), (text, seed)


# ------------------------------------------------------------------------------- after a task that may end anywhere of some
WALK = ((11.5, 12.0), (11.5, 15.85), (16.0, 12.0), (16.0, 15.85))  # the corners of the street's `black_door_walk`
AFTER_AN_OPEN_END = [("street@green_door_n/180: cover:black_door_walk, dock, go:cafe_door", WALK),
                     ("street@n_blue/-45: follow:walker, dock, go:blue_door", ("n_mid", "n_red")),  # its walk's stops
                     ("depot@ws_in/135: push:blue_crate>blue_barrel, go:shutter", ("barrel",))]


@contract
@pytest.mark.parametrize("body", ["microduck", "turtlebot3", "lekiwi"])  # not `robot`, which has an item run in its world
@pytest.mark.parametrize("text, ends", AFTER_AN_OPEN_END)
def test_after_a_task_that_may_end_at_several_places_each_limit_is_for_the_longest_way_from_any(body, text, ends):
    """Each task after it is given at least four times what the body takes at its pace's speed, and nothing for its
    legs or its start, along the longest of its reference's own paths from where the robot may stand when it is given
    (`RouteReference.reset`, cut where it enters the task's region), and never less than its flat 300 s. Four is a Go's
    and a Dock's form's. Each of these had its 300 s alone until 30 November 2026, whatever the way: a Microduck's Go to
    the cafe was given 1.5 times what that path takes it at that speed. The robots are the slow three; each chain is
    read as one given to each."""
    case = case_for(load_case(text), body)
    world, speed = WorldMap.load(case.world), pace_for(body).speed_mps
    stands = [world.spot(end)[:2] if isinstance(end, str) else np.array(end) for end in ends]
    longer = []
    for leg, limit in zip(case.legs()[1:], case.limits()[1:], strict=True):
        region, lengths, entered = world.region(regions_in(leg.success)[0]), [], []
        for here in stands:
            reference = DockReference() if leg.category == ["dock"] else RouteReference()
            reference.reset(leg, world, {"pose": np.array([*here, 0.0, 0.0])})
            line = np.concatenate([np.linspace(a, b, 200) for a, b in itertools.pairwise(
                [here, *(np.asarray(p, dtype=float)[:2] for p in reference.path)])])
            line = line[:next(i for i, p in enumerate(line) if region.contains(p)) + 1]
            lengths.append(float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum()))
            entered.append(line[-1])
        assert limit >= max(leg.limit_s, 4 * max(lengths) / speed), (leg.id, limit, max(lengths))
        longer.append(limit > leg.limit_s)
        stands = entered
    assert case.legs()[1].limit_s == 300 and any(longer)


def test_the_tasks_after_a_cover_are_timed_from_its_floors_farthest_corner(tmp_path, monkeypatch):
    """The flat with a court east of the living room, (8, -3) to (12, 3), reached by `court_w` (8, 0), for LeKiwi. From
    either far corner, (12, 3) or (12, -3), the way to the kitchen is 5 m to `court_w`, 2 m to the living room and 3 m
    north to (6, 3), where it enters the kitchen: 10 m in three legs, and less from the two near corners. From there the
    way back enters the hall's region at (1, 0), 3 + 2 + 3 m on in three legs, or farther, from where the robot came to
    rest after the check's hold. At a body's slow pace each limit is four times its way's time, and at LeKiwi's own the
    way's time gives less than the flat 300 s, and the limit stays there."""
    flat = yaml.safe_load((FIX / "flat.yaml").read_text(encoding="utf-8"))
    flat["spots"]["court_w"] = [8, 0]
    flat["edges"].append(["living", "court_w"])
    flat["regions"]["court"] = {"min": [8, -3], "max": [12, 3]}
    flat["vocabulary"] |= {"areas": {"court": {"say": "the whole court", "via": "court_w"}}, "cast": {}}
    path = tmp_path / "flat.yaml"
    path.write_text(yaml.safe_dump(flat), encoding="utf-8")
    text = f"{path}@hall: cover:court, go:kitchen, go:hall"

    def to_kitchen(pace: Pace) -> float:
        return pace.margin * (pace.start_s + 10.0 / pace.speed_mps + 2 * pace.leg_s)

    case, own = load_case(text), pace_for("lekiwi")
    assert case.robot.name == "lekiwi" and [leg.limit_s for leg in case.legs()[1:]] == [300, 300]
    cover, kitchen, hall = estimates(case, 0)
    assert kitchen.whole is None and kitchen.farthest == pytest.approx(to_kitchen(own)) and 4 * kitchen.farthest < 300
    assert reference_estimates(case, 0) == [None, None, None]  # no time of the reference's, where its start is not known
    assert case.limits()[1:] == [300, 300]
    slow = Pace(start_s=3.0, speed_mps=0.05, leg_s=2.0, margin=1.1)
    monkeypatch.setattr("rtb.core.estimate.pace_for", lambda robot: slow)
    assert estimates(case, 0)[1].farthest == pytest.approx(to_kitchen(slow))
    assert case.limits()[1] == math.ceil(4 * to_kitchen(slow) / 10) * 10
    assert case.limits()[2] >= 4 * 8.0 / slow.speed_mps


# ------------------------------------------------------------------------------------------------ on the fake plant
FORM = {"times": 4, "floor_s": 5, "round_s": 1}


def _chain(tmp_path, form: dict | None = FORM, **changes):
    """f02, the flat map's chain (to the kitchen, and back to the hall), with a limit from the reference's time. No
    baseline records f02, so the time is the estimate. Without f02's resident, who walks from the living room to the
    bedroom, over the robot's way, unless `movers` gives them back."""
    data = {**yaml.safe_load((FIX / "f02.yaml").read_text(encoding="utf-8")), "movers": [], **changes}
    data["world"] = str(FIX / "flat.yaml")
    if form is not None:
        data["limit_from_reference"] = form
    path = tmp_path / "f02.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return load_case(path)


def _pace():
    from rtb.fake.plant import PACE

    return PACE


def test_the_estimate_of_a_chain_is_the_maps_own_distances_over_the_pace(tmp_path):
    """flat.yaml: from the hall (0, 0) by the corridor (3, 0) and the living room (6, 0) to the kitchen's region, which
    the way enters at (6, 3): 9 m. The point goes on for the check's one second, 0.6 m, and the way back from (6, 3.6)
    by the living room and the corridor enters the hall's region at (1, 0): 3.6 + 3 + 2 = 8.6 m."""
    case, pace = _chain(tmp_path), _pace()
    assert pace.speed_mps == 0.6
    there, back = pace.start_s + 9.0 / 0.6, pace.start_s + 8.6 / 0.6
    assert reference_estimates(case, 0) == pytest.approx([there, back])
    limits = [math.ceil(4 * there), math.ceil(4 * back)]
    assert case.limits() == limits != [40, 30]
    assert case.limit() == sum(limits) + case.legs()[0].claim_window_s
    assert _chain(tmp_path, form=None).limits() == [40, 30]  # no form: the file's own, untouched
    # with f02's resident, who crosses both ways: no estimate, and the file's limits
    crossed = _chain(tmp_path, movers=yaml.safe_load((FIX / "f02.yaml").read_text(encoding="utf-8"))["movers"])
    assert reference_estimates(crossed, 0) == [None, None] and crossed.limits() == [40, 30]
    # a block with no estimate and no way there the map gives (a Cover whose reference is no sweep's) keeps its
    # `limit_s`, and so does the task after it, whose start nothing says
    go, back_home = yaml.safe_load((FIX / "f02.yaml").read_text(encoding="utf-8"))["tasks"]
    swept = _chain(tmp_path, tasks=[{**go, "category": "cover"}, back_home])
    assert reference_estimates(swept, 0) == [None, None] and swept.limits() == [40, 30]
    last = _chain(tmp_path, tasks=[go, {**back_home, "category": "cover"}])
    assert last.limits() == [limits[0], 30]
    with pytest.raises(ValueError, match="its case's to give"):
        case.legs()[1].limit()  # a task alone does not know where the one before it ended


def test_each_straight_leg_after_the_first_costs_the_paces_leg_s(tmp_path, monkeypatch):
    """The way to the kitchen enters its region on the third leg (hall, corridor, living room, kitchen), and so does
    the way back into the hall's (the living room, the corridor, the hall): two further legs each."""
    monkeypatch.setattr("rtb.fake.plant.PACE", Pace(start_s=1.8, speed_mps=0.6, leg_s=2.5))
    assert reference_estimates(_chain(tmp_path), 0) == pytest.approx([1.8 + 9.0 / 0.6 + 5.0, 1.8 + 8.6 / 0.6 + 5.0])


def test_a_pickups_way_there_and_where_it_ends_are_the_flat_maps_own_distances():
    """tests/fixtures/flat.yaml, LeKiwi: from the hall (0, 0) to the corridor (3, 0), the cup's `via`; north to (3, 3.4),
    where the robot turns to the cup in the bedroom (3, 4), `stand_m` and `APPROACH_M` short of it; and in to where it
    stands to take it, 0.3 m on: 6.7 m in three legs. The Go back to the hall starts where the Pickup backs out to,
    (3, 3.4), and its way enters the hall's region at (1, 0): 3.4 + 2 = 5.4 m in two."""
    case, pace = load_case(f"{FIX / 'flat.yaml'}@hall: pickup:red_cup, go:hall"), pace_for("lekiwi")
    assert case.robot.name == "lekiwi" and [leg.limit_s for leg in case.legs()] == [180, 300]
    there = pace.margin * (pace.start_s + 6.7 / pace.speed_mps + 2 * pace.leg_s)
    back = pace.margin * (pace.start_s + 5.4 / pace.speed_mps + pace.leg_s)
    pickup, go = estimates(case, 0)
    assert pickup.whole is None and pickup.there == pytest.approx(there)
    assert go.whole == pytest.approx(back) and go.there is None
    assert case.limits() == [math.ceil((180 + there) / 10) * 10, max(90, math.ceil(4 * back / 10) * 10)]


def test_the_estimate_is_near_what_the_reference_takes_and_is_never_reported_as_its_time(tmp_path):
    case = _chain(tmp_path)
    for seed in case.seeds.dev:
        r = run_episode(KinematicPlant(), case, seed, Reference())
        assert r["success"] and r["limit_s"] == case.limit()
        for task, estimate in zip(r["tasks"], reference_estimates(case, seed)):
            assert 0.9 <= estimate / task["time_s"] <= 1.1, (seed, task["time_s"], estimate)
        assert r["reference_time_s"] is None and r["time_ratio"] is None  # no baseline: an estimate is no record


def test_the_prompt_the_world_and_the_result_have_the_one_limit(tmp_path):
    case = _chain(tmp_path)
    first, second = case.limits()
    assert task_text._limit(case.timed()) == f"{first:g} s for this first task"
    ep = Episode(KinematicPlant(), case, 0)
    assert ep.limit_s == case.limit() and ep.solver.leg_limit_s == first
    r = run_episode(KinematicPlant(), case, 0, DoNothing())
    one, two = r["tasks"]
    assert one["limit_s"] == first and two["limit_s"] == second and r["limit_s"] == case.limit()
    assert two["given_t"] == pytest.approx(first)
    # The return goal already holds at handoff. Its hold still has to finish.
    assert two["held_when_given"] and r["sim_time_s"] == pytest.approx(first + 1.05)
    assert not r["success"] and r["score"]["value"] == 0
    done = run_episode(KinematicPlant(), case, 0, Reference())
    assert [t["limit_s"] for t in done["tasks"]] == [first, second]


@pytest.mark.xdist_group("realtime")
def test_status_reports_each_tasks_limit_from_the_estimate(tmp_path, monkeypatch):
    """Over the bridge, on the real clock: a pace of 30 m/s makes the two limits about a second each."""
    monkeypatch.setattr("rtb.fake.plant.PACE", Pace(start_s=0.2, speed_mps=30.0))
    case = _chain(tmp_path, form={"times": 2, "floor_s": 0.1, "round_s": 0.1}, movers=[]).model_copy(
        update={"hold_s": 0.5})
    first, second = case.limits()
    assert first == pytest.approx(1.0) and second == pytest.approx(1.0) and first != 40
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        endpoint = f"tcp://127.0.0.1:{s.getsockname()[1]}"
    out = {}
    server = threading.Thread(target=lambda: out.update(serve_episode(KinematicPlant(), case, 0, endpoint=endpoint,
                                                                      linger_s=0.0)))
    server.start()
    client = BridgeClient(endpoint)
    try:
        assert client.ask("hello")["ok"]
        status = client.status()
        assert status["task"]["n"] == 1 and status["limit_s"] == pytest.approx(first)
        end = time.monotonic() + 20
        while status["task"]["n"] == 1 and time.monotonic() < end:  # it never closes: the first ends at its limit
            time.sleep(0.02)
            status = client.status()
        assert status["task"]["n"] == 2
        assert status["task"]["given_t"] == pytest.approx(first + SETTLE_S + 1.0, abs=0.2)
        assert status["limit_s"] == pytest.approx(status["task"]["given_t"] + second)
    finally:
        client.close()
    server.join(timeout=15)
    assert [t["limit_s"] for t in out["tasks"]] == [first, second]
