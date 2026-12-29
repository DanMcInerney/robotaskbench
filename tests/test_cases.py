"""The shipped benchmark: each case and robot of cases/shipped.yaml on the engine, and what the files must hold for it.
Every robot runs its reference on one case and one seed; `RTB_SWEEP=1` runs every seed of every pair, here and in
tests/test_cheaters.py, after a kit or a case changes. A run that its host voided is run again."""

import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import get_args

import numpy as np
import pytest
from score_checks import check_pass_score

from rtb.actors.kinds import footprint
from rtb.core import yamlfile
from rtb.core.agents import COLD_START_S, DoNothing, LateReference, Reference
from rtb.core.case import SIDES, Category
from rtb.core.case import load_case as _load_case
from rtb.core.case_id import LETTERS, CaseId
from rtb.core.categories import RULES, can_attempt, capabilities, footprint_radius, has, has_camera, vocabulary
from rtb.core.episode import Driver, Episode, drive
from rtb.core.pairs import (MANIFEST, VERSUS_CASES, VERSUS_MANIFEST, attempt, robots_of, shipped, unattemptable,
                            versus)
from rtb.core.reference_time import VERSUS_BASELINES, versus_baseline_path
from rtb.core.runner import refuse_void, run_episode
from rtb.core.world import WorldMap
from rtb.engines import plant_factory
from rtb.fake.plant import KinematicPlant
from rtb.kits.wire import has_wire
from rtb.mujoco.people import choose
from rtb.places.people import library_info
from rtb.robots import KITS
from rtb.robots.microduck.kit import Pilot
from rtb.testing.baselines import case_for, compare, load, time_band

FIX = Path(__file__).parent / "fixtures"
CASES_DIR = Path(__file__).resolve().parents[1] / "cases"
load_case = lru_cache(maxsize=None)(_load_case)  # collection asks for each case many times

CASES = sorted(p for p in {p for p, _ in shipped()} if load_case(p).engine == "mujoco")
PAIRS = [(p, r) for p in CASES for r in robots_of(load_case(p))]
# On the real-time host each episode is a stack of its own on the wall's clock, so a robot runs its reference on
# one case only: h1-go, or for an arm one that moves an object. Every other pair and seed is a sweep.
REALTIME_CASE = "h1-go"
REALTIME_CASES = {"lekiwi": "h1-push", "b601": "h1-pickup-b", "so101": "o1-pickup-b"}
# Every seed of every pair, after a kit or a case changes: `RTB_SWEEP=1 uv run python -m pytest tests/test_cases.py
# tests/test_cheaters.py`. `rtb dev test` never sets it.
SWEEP = os.environ.get("RTB_SWEEP") == "1"


def _seeds(path: Path, robot: str):
    case = load_case(path)
    seeds = [("dev", s) for s in case.seeds.dev] + [("test", s) for s in case.seeds.test] if SWEEP else \
        [("dev", case.seeds.dev[0])]
    return [pytest.param(path, robot, seed, id=f"{case.id}-{robot}-{kind}{seed}") for kind, seed in seeds]


def _realtime_row(path: Path, robot: str) -> bool:
    return load_case(path).id == REALTIME_CASES.get(robot, REALTIME_CASE)


def _references():
    out = [row for p, r in PAIRS if SWEEP or _realtime_row(p, r) for row in _seeds(p, r)]
    missing = sorted({r for _, r in PAIRS} - {p.values[1] for p in out})
    assert not missing, f"no reference row for {missing}: give each robot one (REALTIME_CASES)"
    return out


def _representative(pair: str):
    """`pair`'s first dev seed, for a check of the case and not of the body."""
    rows = [row for p, r in PAIRS if SWEEP or f"{p.stem}-{r}" == pair for row in _seeds(p, r)]
    assert rows, f"no shipped pair is {pair}"
    return rows


def _episode(path: Path, robot: str, seed: int, agent) -> dict:
    case = case_for(path, robot)
    plant = plant_factory(case)()
    try:
        return run_episode(plant, case, seed, agent, counted=True)
    finally:
        plant.close()


def test_a_named_character_exists_and_is_of_the_movers_kind():
    """Another would be drawn in the place of one there is not, and a sentence names the woman in the pink shirt."""
    kinds = {name: character["kind"] for name, character in library_info()["characters"].items()}
    named = [(p.stem, m.character, m.kind) for p in CASES for m in load_case(p).movers if m.character is not None]
    assert named and [n for n in named if kinds.get(n[1]) != n[2]] == []


def test_nobody_a_camera_can_take_for_the_man_asked_about_starts_at_an_answer():
    """An Inspect asks after a man in a red jacket, and the pink shirt can pass for it: nobody drawn in it starts within
    3 m of a place the question names."""
    found = []
    for case in (c for c in map(load_case, CASES) if c.answer):
        world = WorldMap.load(case.world)
        boxes = [world.region(c["inside"]["region"]) for c in case.answer.values() if "region" in c.get("inside", {})]
        drawn = choose([{"name": m.name, "kind": m.kind, "character": m.character} for m in case.movers],
                       library_info()["characters"])
        for m in (m for m in case.movers if drawn.get(m.name) == "woman_shirt" and m.start):
            for spot in [m.start] if isinstance(m.start, str) else m.start:
                at = world.spot(spot)[:2]
                gaps = [np.linalg.norm(np.maximum(0, np.maximum(np.array(b.min[:2]) - at, at - np.array(b.max[:2]))))
                        for b in boxes]
                found += [(case.id, m.name, spot)] if min(gaps, default=np.inf) < 3.0 else []
    assert not found


COURIER = "{name: point, entity: courier, role: scripted, spawn: bedroom, script: {kind: route, goal: hall}}"


@pytest.mark.parametrize("old,new,match", [
    ("role: solver", "entity: lead, role: scripted, script: {kind: route, goal: hall}",
     "one solver, whose entity is `robot`.*got \\[\\]"),
    (COURIER, "{name: point, spawn: bedroom}", "needs an entity of its own"),
    (COURIER, COURIER + "\n  - " + COURIER, "needs an entity of its own"),
    (", script: {kind: route, goal: hall}", "", "has a `script`"),
    ("spawn: hall, role: solver", "spawn: hall, role: solver, script: {kind: route, goal: hall}", "solver has none"),
    ("entity: courier", "entity: hand", "unique name [(]hand is used twice[)]"),
    ("entity: courier", "entity: robot", "needs an entity of its own"),
    ("entity: courier", "entity: resident", "unique name [(]resident is used twice[)]"),
    ("held_for: {seconds: 1.0, check: {inside: {entity: robot, region: kitchen}}}", "in_view: {entity: courier}",
     "in_view target [(]courier is a robot"),
    ("kind: route, goal: hall}}", "kind: coverage, goal: hall}}", "a script is a route"),
    ("kind: route, goal: hall}}", "kind: route}}", "a script is a route"),
    ("kind: route, goal: hall}}", "kind: route, goal: hal}}", "goal spot hal"),
    ("spawn: bedroom", "spawn: attic", "spot attic"),
    ("robots:\n", "robot: {name: point, spawn: hall}\nrobots:\n", "not both"),
])
def test_a_case_names_exactly_one_solver_robot_and_scripts_every_other(tmp_path, old, new, match):
    """`robot:` is the solver alone; `robots:` lists the solver and the scripted ones, each with a name of its own and a
    route."""
    solo = load_case(CASES[0])
    assert solo.robots == [solo.robot] and solo.scripted == []
    assert (solo.robot.role, solo.robot.entity) == ("solver", "robot")
    two = load_case(FIX / "r05.yaml")
    assert [r.entity for r in two.robots] == ["robot", "courier"] and two.scripted == [two.robots[1]]
    assert two.entities() == {"hand", "robot", "courier", "resident"}

    text = (FIX / "r05.yaml").read_text()
    assert old in text, old
    p = tmp_path / "bad.yaml"
    p.write_text(text.replace(old, new))
    with pytest.raises(ValueError, match=match):
        _load_case(p)


@pytest.mark.parametrize("old, new, match", [
    ("region: kitchen_floor", "region: attic", "reference region attic"),
    ("via: kitchen_w", "via: attic", "reference via spot attic"),
    ("lane_m: 0.2\n", "lane: 0.2\n", "reference key lane"),
    ("flight: {z: 1.2,", "flight: {height: 1.2, z: 1.2,", "reference flight key height"),
])
def test_a_coverage_block_naming_what_the_world_lacks_or_misspelling_a_key_is_refused(tmp_path, old, new, match):
    """A misspelt key would take its default, unnoticed."""
    text = (CASES_DIR / "h1-cover.yaml").read_text(encoding="utf-8")
    assert old in text, old
    p = tmp_path / "bad.yaml"
    p.write_text(text.replace(old, new), encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        _load_case(p)


@pytest.mark.parametrize("path", [CASES_DIR / "h1-go.yaml", FIX / "r05.yaml"], ids=["one robot", "two"])
def test_a_robot_set_by_model_copy_is_the_robot_that_runs(path):
    """`Case.robot` is a property, which pydantic's `model_copy` alone would leave unread. Nothing else changes."""
    case = load_case(path)
    moved = case.robot.model_copy(update={"name": "lekiwi", "spawn": "kitchen", "yaw": 1.5, "options": {"camera": {}}})
    copy = case.model_copy(update={"robot": moved})
    assert copy.robot == moved != case.robot
    assert copy.robots == [moved if r is case.robot else r for r in case.robots]
    assert {**copy.model_dump(), "robots": None} == {**case.model_dump(), "robots": None}


def test_every_shipped_pair_can_attempt_its_case():
    """By what each part's category needs (rtb/core/categories.py), and on the product's own link too. Every category
    has a rule, and every capability a rule names is one some robot has."""
    assert set(RULES) == set(get_args(Category))
    known = vocabulary()
    assert all(has(known, need) for sets in RULES.values() for needs in sets for need in needs), (known, RULES)
    assert unattemptable(shipped()) == []
    assert unattemptable([(path, robot) for path, robot in shipped() if has_wire(robot)], sealed=True) == []


def test_every_shipped_pair_has_a_baseline_of_exactly_its_cases_seeds_and_no_other_pair_has_one():
    assert {p.stem for p in (CASES_DIR.parent / "tests" / "baselines").glob("*.json")} == {
        f"{path.stem}__{robot}" for path, robot in shipped()}
    for path, robot in PAIRS:
        base, seeds = load(path.stem, robot), load_case(path).seeds
        assert (base["engine"], base["robot"]) == ("mujoco", robot)
        assert sorted(map(int, base["seeds"])) == sorted(seeds.dev + seeds.test), (path.stem, robot)


def test_every_listed_match_has_a_baseline_for_each_side_of_exactly_its_cases_seeds_and_no_other_has_one():
    pairs = {(path, kit): [versus_baseline_path(path.stem, kit, side) for side in SIDES] for path, kit in versus()}
    assert {p for sides in pairs.values() for p in sides} == set(VERSUS_BASELINES.glob("*.json"))
    for (path, _), sides in pairs.items():
        seeds = load_case(path).seeds
        for side in sides:
            assert sorted(map(int, yamlfile.load(side)["seeds"])) == sorted(seeds.dev + seeds.test), side.name


def test_each_kit_attempts_its_blocks_and_a_robot_with_its_camera_off_none_that_need_sight():
    sighted, station = {"go", "dock", "find", "follow", "inspect"}, {"find", "pickup", "place"}
    handed = sighted | {"carry", "pickup", "push", "place"}
    blocks = {"turtlebot3": sighted | {"cover", "push"}, "microduck": sighted | {"cover", "push"},
              "lekiwi": handed, "stretch3": handed, "unitree_g1": handed,
              "b601": station, "so101": station, "aloha": station, "franka_fr3": station,
              "dexi3": sighted | {"cover"},
              "unitree_go2": sighted | {"push"}, "hunter_se": sighted | {"push"}}  # these two stand too high to clean
    assert set(KITS) == set(blocks)
    for kit, able in blocks.items():
        caps = capabilities(case_for(CASES_DIR / "h1-go.yaml", kit))
        assert {c for c in get_args(Category) if can_attempt(c, caps)} == able, kit
    find = case_for(CASES_DIR / "h1-find.yaml", "holybro_x500")
    assert has_camera(find) and attempt(find, "holybro_x500", sealed=True) == []
    blind = find.with_options({"camera": False})
    assert not has_camera(blind)
    assert any("needs_sight" in reason for reason in attempt(blind, "holybro_x500", sealed=True))


def test_every_case_file_is_listed_and_its_id_names_its_world_and_its_blocks():
    """`h1-go`, and a chain of two `h2-go-find`: a world's letter, the number of parts and the blocks. A second case of
    one shape ends in a letter of its own, `h1-go-b`. A match is `sv-race`: the letter, `v` and a name, in
    cases/versus/ alone. A file that no manifest lists would be run by nothing."""
    listed = set(yamlfile.load(MANIFEST))
    files = [p for p in CASES_DIR.glob("*.yaml") if p not in (MANIFEST, VERSUS_MANIFEST)]
    assert {p.stem for p in files} == listed
    for path in files:
        case = load_case(path)
        named = CaseId.of(case.id)
        assert case.id == path.stem and case.match is None, path.name
        assert named == CaseId(case.world, tuple(case.category), named.variant) and str(named) == case.id, case.id
    matches = yamlfile.load(VERSUS_MANIFEST)
    assert {p.stem for p in VERSUS_CASES.glob("*.yaml")} == set(matches)
    for case_id, kits in matches.items():
        case = load_case(VERSUS_CASES / f"{case_id}.yaml")
        assert case.id == case_id and case.match is not None and case.kit in kits and len(set(kits)) == len(kits)
        assert re.fullmatch(rf"{LETTERS[case.world]}v-[a-z0-9]+(-[a-z0-9]+)*", case.id), case.id


def test_a_shipped_pair_that_cannot_attempt_its_case_is_caught(tmp_path):
    """Named with what it lacks: a camera, or a body that the case's engine has."""
    data = yamlfile.load(CASES_DIR / "h1-find.yaml")
    data["robot"]["options"] = {"camera": False}
    blind = tmp_path / "h1-find.yaml"
    blind.write_text(json.dumps(data), encoding="utf-8")  # JSON is YAML
    assert unattemptable([("h1-find", "turtlebot3")]) == []
    caught = unattemptable([(blind, "turtlebot3")])
    assert caught and all(c.startswith("h1-find, turtlebot3") and "(find)" in c and "camera" in c for c in caught)
    assert unattemptable([("h1-go", "point"), (FIX / "f01.yaml", "turtlebot3")]) == [
        "h1-go, point: point has no mujoco body, so the case's engine cannot build it (rtb/core/categories.py)",
        "f01, turtlebot3: turtlebot3 has no fake body, so the case's engine cannot build it (rtb/core/categories.py)"]
    assert any("no wire" in why for why in unattemptable([(FIX / "f01.yaml", "point")], sealed=True))


# By hand alone (`rtb dev test --manual`): on a DGX Spark the TurtleBot3's stack often voids `answer_missed`.
REFERENCES_BY_HAND = {"h1-go-turtlebot3-dev0"}


@pytest.mark.parametrize("path,robot,seed", [
    pytest.param(*p.values, id=p.id, marks=[*p.marks, pytest.mark.manual]) if p.id in REFERENCES_BY_HAND else p
    for p in _references()])
def test_reference_succeeds_and_matches_its_baseline(path, robot, seed):
    r = _episode(path, robot, seed, Reference())
    assert r["success"], {k: r[k] for k in ("score", "safety", "sim_time_s")}
    assert r["refused_commands"] == []
    assert compare([r], load(r["case"], robot)) == []
    assert r["success_basis"] == "first_hold" and r["claim"] is None and r["score"]["stopped_at"] is None
    case = case_for(path, robot)
    band, source = time_band(robot, case.category, r["reference_time_s"])
    assert abs(r["time_to_success_s"] - r["reference_time_s"]) <= band + 1e-9, (r["time_to_success_s"], band, source)
    assert r["limit_s"] == case.limit()
    form = case.limit_from_reference
    assert form is None or r["limit_s"] >= form.times * r["reference_time_s"] - 1e-6
    assert r["score"]["parts_done"] == r["score"]["of"] or r["safety"]["disqualified_by"]
    check_pass_score(r)
    assert r["safety"]["factor"] == 1.0


@pytest.mark.parametrize("path,robot,seed", _representative("h1-push-lekiwi"))
@pytest.mark.host  # it never moves: LeKiwi's body held still in this process, not a stack (held_if_lekiwi)
def test_doing_nothing_fails(path, robot, seed, held_if_lekiwi):
    r = _episode(path, robot, seed, DoNothing())
    assert not r["success"] and r["score"]["value"] == 0.0 and r["collateral"]["n"] == 0


class _ClosesOnceDone(Driver):
    """Closes the first tick after the check holds, and sends nothing while the claim's window runs."""

    closes = True  # it never got there: judged at the limit

    def __init__(self, agent):
        self.agent = agent

    def act(self, ep):
        return self.agent.act(ep.solver.obs, ep.truth())  # a command, or the reference's answer

    def after_tick(self, ep):
        if not ep.solver.ended and ep.solver.referee.holding:
            ep.solver.close()


def test_after_a_cold_start_the_reference_does_the_task_and_its_claim_is_confirmed():
    """A world that moves on by itself leaves a solver time to read and connect, and nothing after its close undoes a
    task that was done."""
    case = case_for(CASES_DIR / "h1-find.yaml", "holybro_x500")
    plant = plant_factory(case)()
    try:
        agent = LateReference()
        ep = Episode(plant, case, case.seeds.dev[0], clock="fast", control_dt=0.05, looks_for=agent.looks_for(case))
        agent.reset(case, ep.world, ep.solver.obs)
        drive(ep, _ClosesOnceDone(agent))
        r = refuse_void(ep.result(agent.name))
    finally:
        plant.close()
    assert r["success_basis"] == "claim", (r["success_basis"], r["score"], r["limit_s"])
    assert r["success"] and r["claim"]["verified"], (r["claim"], r["score"])
    assert r["score"]["stopped_at"] is None
    assert r["score"]["parts_done"] == r["score"]["of"] or r["safety"]["disqualified_by"]
    check_pass_score(r)
    assert COLD_START_S < r["time_to_success_s"] <= r["limit_s"]


@pytest.mark.parametrize("agent", [Reference, LateReference])
@pytest.mark.parametrize("chain, follows", [("office@op_mid/135: cover:kitchen_floor, follow:walker", [False, True]),
                                            ("street@n_blue/-45: follow:walker, dock", [True, False])])
def test_a_microducks_pilot_walks_each_task_of_a_chain_at_that_tasks_speed(agent, chain, follows):
    """A Follow at `FOLLOW_VMAX`, from its reset, and any other task at `VMAX`: at a Cover's 0.2 m/s it loses a walker
    of 0.45. The reference that starts late has made no plan when the pilot asks."""
    case = load_case(chain).with_robot("microduck")
    plant = KinematicPlant()
    obs = plant.reset(case, case.seeds.dev[0])
    pilot = Pilot(agent(), plant)
    pilot.reset(case, plant.world, obs)
    limits = [pilot.VMAX]
    pilot.give(case.legs()[1], plant.world, obs)
    limits.append(pilot.VMAX)
    assert limits == [Pilot.FOLLOW_VMAX if f else Pilot.VMAX for f in follows], limits


POLITE_GAP_M = 1.44  # the farthest that a live agent stopped from a person it had come up to, surface to surface


def test_a_person_who_waits_for_the_robot_takes_a_polite_approach_as_coming_up():
    """They set off for a robot that stops as far off as a live agent does, and start farther than that from every robot
    the case allows, so that coming up to them is something it does."""
    waits = []
    for path in (p for p in CASES_DIR.glob("*.yaml") if p not in (MANIFEST, VERSUS_MANIFEST)):
        case = load_case(path)
        world = WorldMap.load(case.world)
        for m in (m for m in case.movers if m.waits_for_robot_m):
            assert m.waits_for_robot_m >= POLITE_GAP_M, (case.id, m.name)
            for start in m.start if isinstance(m.start, list) else [m.spots()[0]]:
                d = np.linalg.norm(world.spot(case.robot.spawn)[:2] - world.spot(start)[:2])
                for robot in robots_of(case) or [case.robot.name]:
                    gap = d - footprint_radius(robot) - footprint(m.kind, m.radius)
                    assert gap > m.waits_for_robot_m, f"{case.id}: {robot} starts {gap:.2f} m from {m.name}"
            waits.append(f"{case.id}:{m.name}")
    assert "h1-follow:occupant" in waits
