"""A task's time limit (rtb/core/estimate.py, `Case.limits`): one on every seed, from the longest recorded run, and from
the map where none is recorded. The estimate from the map is held to the recorded times, to drawn chains that were run,
and on the flat map to distances worked out by hand."""

import dataclasses
import itertools
import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import get_args

import numpy as np
import pytest
import yaml
from casefiles import case as cached_case

from rtb.box import task as task_text
from rtb.core.abilities import STATION, setting_of
from rtb.core.agents import DoNothing, Reference
from rtb.core.case import SETTLE_S, Category, LimitFromReference, load_case
from rtb.core.checks import regions_in
from rtb.core.episode import Episode
from rtb.core.estimate import PACE, estimates, pace_for, reference_estimates
from rtb.core.pairs import case_for, shipped
from rtb.core.references import DockReference, RouteReference
from rtb.core.runner import run_episode
from rtb.core.world import WorldMap
from rtb.fake.plant import KinematicPlant
from rtb.kits.sheet import Pace
from rtb.robots import KITS
from rtb.robots.turtlebot3 import kit as turtlebot3
from rtb.testing.pace import MOST_TIMES, outside, report
from tests.live import Ask, living

ROOT = Path(__file__).resolve().parents[1]
FIX = Path(__file__).parent / "fixtures"
BASELINES = ROOT / "tests" / "baselines"


def _baselines() -> list[dict]:
    return [json.loads(f.read_text(encoding="utf-8")) for f in sorted(BASELINES.glob("*.json"))]


def _recorded(row: dict) -> list[float] | None:
    """A baseline's seed: the reference's seconds over each task, or None where it did not succeed."""
    if not row.get("success") or row.get("time_to_success_s") is None:
        return None
    return [float(x) for x in row["parts_s"]] if row.get("parts_s") else [float(row["time_to_success_s"])]


# ---- against the recorded runs
# The tasks whose way a person of the case may come near, or whose thing walks or rolls off: they have no estimate, for
# no map says how long the reference waits or how far it goes after the thing. The last is one seed's.
UNKNOWN_WAY = {("h1-go", 0), ("h1-go-b", 0), ("h2-go-go", 0), ("h2-go-go", 1), ("h2-go-go-b", 0), ("h2-go-go-b", 1),
               ("o1-go", 0), ("o1-find-c", 0), ("d1-find-c", 0), ("o1-go-b", 0), ("o1-find", 0, 103)}
NO_ESTIMATE = set(get_args(Category)) - {"go", "dock", "find"}  # a block added later has none until this line says so
PLACED = {"carry", "pickup"}  # of those, the ones whose end the map places: the task after one has a start known
AT_STATION = {robot for robot in KITS if setting_of(robot) == STATION}  # bolted down: no way, no pace, no estimate


def test_no_estimate_of_a_recorded_go_dock_or_find_gives_a_limit_under_the_recorded_times():
    """A limit from too short an estimate would be tighter than a recording's, and a chain ends at the first task that
    runs out of time. Too long a one harms nobody, short of a way read wrongly (`MOST_TIMES`)."""
    seen, kits, wrong = set(), Counter(), []
    for base in _baselines():
        case = case_for(cached_case(ROOT / "cases" / f"{base['case']}.yaml"), base["robot"])
        legs = case.legs()
        forms = [task.limit_from_reference or case.limit_from_reference for task in case.tasks or [case]]
        for seed, took in ((int(s), _recorded(row)) for s, row in base["seeds"].items()):
            if took is None:
                continue
            found = reference_estimates(case, seed)
            assert len(found) == len(took) == len(legs)
            for part, (leg, estimate, t) in enumerate(zip(legs, found, took)):
                where = (case.id, base["robot"], seed, part)
                none = (base["robot"] in AT_STATION or leg.category[0] in NO_ESTIMATE
                        or leg.reference.get("kind") == "stops"  # one sentence of several rooms, in any order
                        or any(before.category[0] in NO_ESTIMATE - PLACED for before in legs[:part])
                        or {(case.id, part), (case.id, part, seed)} & UNKNOWN_WAY)
                assert (estimate is None) == bool(none), where
                if estimate is not None:
                    seen.add(leg.category[0])
                    kits[base["robot"]] += 1
                    why = outside(forms[part], estimate, t)
                    wrong += [(*where, why)] if why else []
    assert wrong == [] and seen == {"go", "dock", "find"}
    assert set(kits) == {base["robot"] for base in _baselines()} - AT_STATION and min(kits.values()) >= 12


def test_an_estimate_is_judged_by_the_limit_it_gives():
    """4 times, never under 90 s, up to a 10: 20 s and 22 s both give 90 s; 24 s gives 100 s where 26 s gives 110."""
    form = LimitFromReference(times=4, floor_s=90, round_s=10)
    assert outside(form, 20.0, 22.0) is None and outside(form, 26.0, 26.0) is None
    assert "under the 110 s" in outside(form, 24.0, 26.0)
    assert outside(form, 3 * 26.0, 26.0) is None and "over 3 times" in outside(form, 3 * 26.0 + 1, 26.0)


def test_rtb_dev_pace_says_inside_only_of_a_pace_that_is(monkeypatch, capsys):
    assert report(["turtlebot3"]) == 0
    said = capsys.readouterr().out
    assert ": 0 outside what is required" in said and "OUTSIDE" not in said
    short = dataclasses.replace(turtlebot3.SHEET.pace, margin=0.9)  # every estimate a tenth under its fit
    monkeypatch.setattr(turtlebot3, "SHEET", dataclasses.replace(turtlebot3.SHEET, pace=short))
    assert report(["turtlebot3"]) == 1
    assert "OUTSIDE" in capsys.readouterr().out
    with pytest.raises(ValueError, match="no kit"):
        report(["nope"])


def _unrecorded(case, monkeypatch):
    monkeypatch.setattr("rtb.core.case.task_times", lambda case: {})
    return case


@pytest.mark.parametrize("case", [ROOT / "cases" / "o2-go-find.yaml", "house@hall/0: go:kitchen, find:red_toy, dock"],
                         ids=["recorded", "from the map"])
def test_a_limit_is_one_on_every_seed_and_says_nothing_of_where_the_seed_put_the_thing(case):
    """The prompt states the limit, and the reference's time is short where the seed put the thing near."""
    case = case_for(load_case(case), "lekiwi")
    seeds = [*case.seeds.dev, *case.seeds.test, 3, 999]
    assert len({tuple(t for e in estimates(case, seed) for t in (e.whole, e.there)) for seed in seeds}) > 1
    assert len({Episode(KinematicPlant(), case, seed).limit_s for seed in seeds}) == 1


def test_where_a_baseline_records_its_times_every_limit_is_what_the_longest_gives():
    """Every shipped pair, whole cases and each task of the chains: the case file's multiple of the longest time
    recorded, worked out here from the baseline's own numbers."""
    checked = 0
    for path, robot in shipped():
        case = case_for(cached_case(path), robot)
        base = json.loads((BASELINES / f"{case.id}__{robot}.json").read_text(encoding="utf-8"))
        forms = [task.limit_from_reference or case.limit_from_reference for task in case.tasks or [case]]
        took = [_recorded(base["seeds"][str(seed)]) for seed in [*case.seeds.dev, *case.seeds.test]]
        assert None not in took, (case.id, robot)
        if None in forms:
            continue
        limits = [max(form.floor_s, math.ceil(form.times * max(times) / form.round_s - 1e-9) * form.round_s)
                  for form, times in zip(forms, zip(*took))]
        assert case.limits() == limits == [leg.limit_s for leg in case.timed().legs()], (case.id, robot)
        assert case.limit() == sum(limits) + sum(leg.claim_window_s for leg in case.legs()[:-1])
        checked += 1
    assert checked > 100


def test_with_no_recorded_run_a_block_with_no_estimate_has_its_way_there_on_top_of_its_files_limit(monkeypatch):
    """The longest of its seeds', rounded up as its form rounds. h1-inspect's person walks off before the robot comes,
    where no map says, so it keeps its `limit_s`, as does every case of an arm at a station, which goes nowhere."""
    given, kept = set(), set()
    for path, robot in shipped():
        case = _unrecorded(case_for(cached_case(path), robot), monkeypatch)
        if case.tasks or case.category[0] not in NO_ESTIMATE:
            continue
        found = [e for seed in case.seeds.dev + case.seeds.test for e in estimates(case, seed)]
        there, limit, flat = {e.there for e in found}, case.limit(), case.limit_s
        assert {e.whole for e in found} == {None}, case.id
        if robot in AT_STATION or there == {None}:
            assert there == {None} and limit == flat, case.id
            kept |= {case.id} if robot not in AT_STATION else set()
            continue
        assert flat + max(there) <= limit < flat + max(there) + case.limit_from_reference.round_s, case.id
        assert case.model_copy(update={"limit_from_reference": None}).limit() == flat
        given.add(case.category[0])
    assert kept == {"h1-inspect"} and given == {"carry", "cover", "follow", "inspect", "pickup", "push"}


def test_a_go_with_no_recorded_run_has_its_limit_from_the_map_and_its_files_where_nothing_says_more(monkeypatch):
    """Nothing says more with no form in the case, with a limit set on a copy, or with a robot that has no pace."""
    go = _unrecorded(case_for(cached_case(ROOT / "cases" / "s1-go.yaml"), "turtlebot3"), monkeypatch)
    longest = max(reference_estimates(go, seed)[0] for seed in go.seeds.dev + go.seeds.test)
    assert go.limit() == go.limit_from_reference.of(longest) != go.limit_s
    assert go.model_copy(update={"limit_from_reference": None}).limit() == go.limit_s
    assert go.model_copy(update={"limit_s": 7.0}).limit() == 7.0
    monkeypatch.setattr(turtlebot3, "SHEET", dataclasses.replace(turtlebot3.SHEET, pace=None))
    assert reference_estimates(go, 999) == [None] and go.limit() == go.limit_s


# ---- drawn chains, as LeKiwi's reference ran them
# From when this Push was given to when its crate first moved, by seed: the crate stood 25 m off, across the depot.
FAR_PUSH = "depot@ws_in/135: carry:parts_box>charging, push:blue_crate>blue_barrel"
CRATE_REACHED_S = {0: 151.3, 1: 144.3, 2: 139.2}
# The seconds taken over the task after a Carry, by seed. It starts where the Carry backed out from its last step.
AFTER_A_CARRY = {"house@corr_bath/180: carry:red_cup>kitchen, dock": {0: 26.15, 1: 24.4, 2: 24.4},
                 "street@florist_door/135: carry:packet>blue_door, dock": {0: 23.2, 1: 22.2},
                 "office@lobby_w/135: carry:red_cup>kitchen, go:meeting_a": {0: 102.85, 2: 93.75}}
# These have no estimate: the depot's Dock goes over the box put down on its square, and the house's Go starts wherever
# the Push left the carton.
NOT_ESTIMATED = {"depot@bench/135: carry:parts_box>charging, dock": {0: 24.35, 1: 22.8, 2: 21.6},
                 "house@bathroom/135: push:carton>dining, go:bathroom": {0: 67.55}}


def test_a_drawn_chains_limits_leave_room_for_what_its_reference_took():
    case = load_case(FAR_PUSH)
    carry, push = case.limits()
    assert case.robot.name == "lekiwi" and [leg.limit_s for leg in case.legs()] == [300, 240]
    assert carry > 300 and all(240 + t <= push <= 240 + MOST_TIMES * t for t in CRATE_REACHED_S.values()), push
    for text, took in (AFTER_A_CARRY | NOT_ESTIMATED).items():
        case = load_case(text)
        form = case.tasks[1].limit_from_reference or case.limit_from_reference
        for seed, t in took.items():
            before, after = estimates(case, seed)
            assert before.there is not None, (text, seed)
            if text in AFTER_A_CARRY:
                assert after.whole is not None and outside(form, after.whole, t) is None, (text, seed)
            else:
                assert after.whole is None and case.limits()[1] == case.legs()[1].limit_s >= form.of(t), (text, seed)


WALK = ((11.5, 12.0), (11.5, 15.85), (16.0, 12.0), (16.0, 15.85))  # the corners of the street's `black_door_walk`


@pytest.mark.parametrize("text, ends", [
    ("street@green_door_n/180: cover:black_door_walk, dock, go:cafe_door", WALK),
    ("street@n_blue/-45: follow:walker, dock, go:blue_door", ("n_mid", "n_red")),  # its walk's stops
    ("depot@ws_in/135: push:blue_crate>blue_barrel, go:shutter", ("barrel",))])
def test_after_a_task_that_may_end_at_several_places_each_limit_is_for_the_longest_way_from_any(text, ends):
    """At least four times (a Go's and a Dock's form) what the Microduck, the slowest, takes at its pace's speed along
    the longest of its reference's own paths, each cut where it enters the task's region, and never less than the flat
    300 s."""
    case = case_for(load_case(text), "microduck")
    world, speed = WorldMap.load(case.world), pace_for("microduck").speed_mps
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
    """The flat with a court east of the living room, (8, -3) to (12, 3), reached by `court_w` (8, 0). From a far corner
    the way to the kitchen is 5 m to `court_w`, 2 m to the living room and 3 m north to (6, 3), where it enters: 10 m in
    three legs. The way back enters the hall's region at (1, 0), 8 m on in three legs."""
    flat = yaml.safe_load((FIX / "flat.yaml").read_text(encoding="utf-8"))
    flat["spots"]["court_w"] = [8, 0]
    flat["edges"].append(["living", "court_w"])
    flat["regions"]["court"] = {"min": [8, -3], "max": [12, 3]}
    flat["vocabulary"] |= {"areas": {"court": {"say": "the whole court", "via": "court_w"}}, "cast": {}}
    path = tmp_path / "flat.yaml"
    path.write_text(yaml.safe_dump(flat), encoding="utf-8")
    case = load_case(f"{path}@hall: cover:court, go:kitchen, go:hall")
    assert reference_estimates(case, 0) == [None, None, None]  # no time where its start is not known
    assert case.limits()[1:] == [leg.limit_s for leg in case.legs()[1:]] == [300, 300]  # LeKiwi's pace needs less
    slow = Pace(start_s=3.0, speed_mps=0.05, leg_s=2.0, margin=1.1)
    monkeypatch.setattr("rtb.core.estimate.pace_for", lambda robot: slow)
    assert case.limits()[1] == math.ceil(4 * 1.1 * (3.0 + 10.0 / 0.05 + 2 * 2.0) / 10) * 10
    assert case.limits()[2] >= 4 * 8.0 / slow.speed_mps


# ---- on the fake plant
def _chain(tmp_path, form: dict | None = {"times": 4, "floor_s": 5, "round_s": 1}, **changes):
    """f02, the flat map's chain (to the kitchen, and back to the hall), which no baseline records, without its
    resident, who walks over the robot's way."""
    data = {**yaml.safe_load((FIX / "f02.yaml").read_text(encoding="utf-8")), "movers": [], **changes}
    data["world"] = str(FIX / "flat.yaml")
    if form is not None:
        data["limit_from_reference"] = form
    path = tmp_path / "f02.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return load_case(path)


def test_the_estimate_of_a_chain_is_the_maps_own_distances_over_the_pace(tmp_path, monkeypatch):
    """flat.yaml: from the hall (0, 0) by the corridor (3, 0) and the living room (6, 0) to the kitchen's region, which
    the way enters at (6, 3): 9 m. The point goes on for the check's one second, 0.6 m, and the way back enters the
    hall's region at (1, 0): 3.6 + 3 + 2 = 8.6 m. Each has two legs after its first."""
    f02 = yaml.safe_load((FIX / "f02.yaml").read_text(encoding="utf-8"))
    case = _chain(tmp_path)
    there, back = PACE.start_s + 9.0 / 0.6, PACE.start_s + 8.6 / 0.6
    assert PACE.speed_mps == 0.6 and reference_estimates(case, 0) == pytest.approx([there, back])
    limits = [math.ceil(4 * there), math.ceil(4 * back)]
    assert case.limits() == limits != [40, 30] and case.limit() == sum(limits) + case.legs()[0].claim_window_s
    with pytest.raises(ValueError, match="its case's to give"):
        case.legs()[1].limit()  # a task alone does not know where the one before it ended
    assert _chain(tmp_path, form=None).limits() == [40, 30]  # the file's own
    crossed = _chain(tmp_path, movers=f02["movers"])  # its resident crosses both ways
    assert reference_estimates(crossed, 0) == [None, None] and crossed.limits() == [40, 30]
    go, back_home = f02["tasks"]  # a Cover here has no estimate and no way there, and the task after it no start known
    assert _chain(tmp_path, tasks=[{**go, "category": "cover"}, back_home]).limits() == [40, 30]
    assert _chain(tmp_path, tasks=[go, {**back_home, "category": "cover"}]).limits() == [limits[0], 30]
    monkeypatch.setattr("rtb.core.estimate.PACE", dataclasses.replace(PACE, leg_s=2.5))
    assert reference_estimates(case, 0) == pytest.approx([there + 5.0, back + 5.0])


def test_a_pickups_way_there_and_where_it_ends_are_the_flat_maps_own_distances():
    """LeKiwi goes from the hall (0, 0) to the corridor (3, 0), the cup's `via`; north to (3, 3.4), where it turns to
    the cup in the bedroom (3, 4), `stand_m` and `APPROACH_M` short of it; and in to where it takes it, 0.3 m on: 6.7 m
    in three legs. The Go starts where the Pickup backs out to, (3, 3.4), and enters the hall's region at (1, 0): 5.4 m
    in two."""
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


@pytest.mark.clock
def test_a_solvers_status_gives_the_end_of_the_task_it_is_on(tmp_path, monkeypatch):
    """A pace of 30 m/s makes each limit a second. It never closes, so the first task ends at its limit."""
    monkeypatch.setattr("rtb.core.estimate.PACE", Pace(start_s=0.2, speed_mps=30.0))
    case = _chain(tmp_path, form={"times": 2, "floor_s": 1, "round_s": 0.1}).model_copy(update={"hold_s": 0.5})
    first, second = case.limits()
    assert first == second == 1.0
    with living(KinematicPlant(), case) as (at, out), Ask(at["robot"]) as ask:
        status = ask("status")
        assert status["task"]["n"] == 1 and status["limit_s"] == first
        while status["task"]["n"] == 1:
            time.sleep(0.02)
            status = ask("status")
        assert status["task"]["given_t"] == pytest.approx(first + SETTLE_S + 1.0, abs=0.2)
        assert status["limit_s"] == pytest.approx(status["task"]["given_t"] + second)
    assert [t["limit_s"] for t in out["tasks"]] == [first, second]
