"""Case validity: the shipped MuJoCo pairs (cases/shipped.yaml), each on its first dev seed.

- The reference succeeds, and matches the recorded baseline (tests/baselines/<case>__<robot>.json). MuJoCo repeats
  exactly, so each run must match its seed's baseline exactly (time within 0.1 s; contacts, near misses, static bumps
  and falls equal); a robot on the real-time host, on the wall's clock, has its time within its kit's band
  (`baselines.time_band`), the rest exact. Each pair's first dev seed; a robot on the real-time host's on one case
  (REALTIME_CASES: h1-go, LeKiwi's h1-push, the reBot B601-DM's h1-pickup-b, the SO-101's o1-pickup-b), every robot at
  least once.
- Doing nothing does not succeed, in the physics, to the limit, on the arm's pair (LeKiwi's h1-push, its body held
  still in this process: `held_if_lekiwi`). The check without physics, tests/test_inaction.py, covers every dev seed
  of every pair. (A Crazyflie doing nothing, the other representative until 22 November, sat 90 s on the floor: that
  it never moves by itself is tests/test_kits.py's left-alone test.)
- The reference, started after a live agent's cold start (COLD_START_S), still does the task within the limit, closes
  the moment it is done, and has its claim confirmed through the window after: a world that moves on by itself must
  leave an agent time to read the SDK and connect, and nothing after the close undoes a task that was done. On a
  representative pair only: the arm's, LeKiwi's on the real-time host, left the suite on 8 November, the longest stack
  in it (159-307 s) when the suite ran 704 s against its 10 minutes; RTB_SWEEP runs it. A person who waits for the robot
  takes a polite approach as coming up (a contract).
- The baselines cover exactly the cases' seeds, a named character exists, every shipped pair has a baseline and can
  attempt each part of its case by the part's category, every baseline is a shipped pair, every case file is listed in
  cases/shipped.yaml, and a case's id names its world, its tier and its blocks (contracts).
- Versus has a home of its own, never mixed with the shipped pairs: its case files in cases/versus/, each listed in
  cases/versus.yaml with an id that names its world (`sv-race-air`), and its baselines in tests/baselines/versus/, each
  of a listed case, kit and side (contracts). No shipped case is a match.

Every other seed and pair is a sweep, benchmark maintenance and not a test (rtb/testing/suite.py): `RTB_SWEEP=1` (never
set by `rtb dev test`) parametrises these tests and tests/test_cheaters.py over every seed of every pair, to run after a kit
or case changes. One test per episode, so they spread
across workers. Each judges only a run that counts: a run its host voided raises `RunVoid` (`run_episode(counted=True)`,
`refuse_void`), and the world lane runs it again.
"""

import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
from score_checks import check_pass_score

pytest.importorskip("mujoco")

from rtb.core.agents import COLD_START_S, DoNothing, LateReference, Reference  # noqa: E402
from rtb.core.case import load_case as _load_case  # noqa: E402
from rtb.core.case_id import LETTERS, CaseId  # noqa: E402
from rtb.core.episode import Driver, Episode, drive  # noqa: E402
from rtb.core import yamlfile  # noqa: E402
from rtb.core.pairs import MANIFEST, VERSUS_CASES, VERSUS_MANIFEST, robots_of, shipped, unattemptable, versus  # noqa: E402
from rtb.core.runner import refuse_void, run_episode  # noqa: E402
from rtb.engines import plant_factory  # noqa: E402
from rtb.kits.wire import realtime  # noqa: E402
from rtb.testing.baselines import case_for, compare, load, path_for, time_band  # noqa: E402

load_case = lru_cache(maxsize=None)(_load_case)  # collection asks for each case many times

CASES = sorted(p for p in {p for p, _ in shipped()} if load_case(p).engine == "mujoco")
PAIRS = [(p, r) for p in CASES for r in robots_of(load_case(p))]
# A robot on the real-time host runs its reference on one case only, since each episode of it is a stack of its own,
# booted in its turn at the machine's keeper's door (about 20 s each) and run on the wall's clock: h1-go's first dev
# seed, and for LeKiwi, an arm on a base, h1-push (27.1 s, its shortest; h1-go is
# 36.75 s), so a test runs an arm on a case that moves an object, as paid runs do; and for the reBot B601-DM, bolted
# to a station, which has no Go, h1-pickup-b (about 7 s, LeRobot's own follower on its PC since 30 November); and for
# the SO-101, bolted beside it, o1-pickup-b (6.85 s on the real clock, LeRobot 0.6.1's follower, 2 December), which it
# is offered where h1-pickup-b is not (cases/shipped.yaml). Every other pair and seed is a sweep (RTB_SWEEP), not a test.
REALTIME_CASE = "h1-go"
REALTIME_CASES = {"lekiwi": "h1-push", "b601": "h1-pickup-b", "so101": "o1-pickup-b"}
# Every seed of every pair, for benchmark maintenance after a kit or case changes: `RTB_SWEEP=1 uv run python -m pytest
# tests/test_cases.py tests/test_cheaters.py`. `rtb dev test` never sets it.
SWEEP = os.environ.get("RTB_SWEEP") == "1"


def _seeds(path: Path, robot: str):
    case = load_case(path)
    seeds = [("dev", s) for s in case.seeds.dev] + [("test", s) for s in case.seeds.test] if SWEEP else \
        [("dev", case.seeds.dev[0])]
    return [pytest.param(path, robot, seed, id=f"{case.id}-{robot}-{kind}{seed}") for kind, seed in seeds]


def _realtime_row(path: Path, robot: str) -> bool:
    return load_case(path).id == REALTIME_CASES.get(robot, REALTIME_CASE)


def _references():
    """Each pair's first dev seed; a robot on the real-time host's on its REALTIME_CASES case alone, and none of the
    pairs kept for the sweep (REFERENCES_IN_THE_SWEEP). Every robot has one. Under RTB_SWEEP, every seed of every
    pair."""
    out = [row for p, r in PAIRS
           if SWEEP or (p.stem, r) not in REFERENCES_IN_THE_SWEEP and (realtime(r) is None or _realtime_row(p, r))
           for row in _seeds(p, r)]
    missing = sorted({r for _, r in PAIRS} - {p.values[1] for p in out})
    assert not missing, f"no reference row for {missing}: give each robot one (REALTIME_CASES)"
    return out


def _representative(pair: str):
    """`pair`'s first dev seed, for a check of the case, not of the body: a pair named by hand, so every checkout runs
    the same one. Under RTB_SWEEP, every seed of every pair."""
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


@pytest.mark.contract
def test_there_are_mujoco_cases():
    assert PAIRS, "no MuJoCo case in cases/"


@pytest.mark.contract
def test_a_named_character_exists_and_is_of_the_movers_kind():
    from rtb.blender.people import CHARACTERS

    named = [(p.stem, m) for p in CASES for m in load_case(p).movers if m.character is not None]
    for case_id, m in named:
        assert m.character in CHARACTERS, f"{case_id}: {m.name} names an unknown character {m.character!r}"
        assert CHARACTERS[m.character]["kind"] == m.kind, f"{case_id}: {m.name} is a {m.kind}"


@pytest.mark.contract
def test_nobody_a_camera_can_take_for_the_man_asked_about_starts_at_an_answer():
    """An Inspect case's question names a man in a red jacket. The one other person in red tones, the pink shirt, starts
    or waits at no place the question names, nor within 3 m of one: on the street a paid run took her for him."""
    from rtb.blender.people import CHARACTERS
    from rtb.core.world import WorldMap
    from rtb.render.part import choose

    near_m, found = 3.0, []
    for p in CASES:
        case = load_case(p)
        if not case.answer:
            continue
        world = WorldMap.load(case.world)
        boxes = [world.region(c["inside"]["region"]) for c in case.answer.values() if "region" in c.get("inside", {})]
        drawn = choose([{"name": m.name, "kind": m.kind, "character": m.character} for m in case.movers], CHARACTERS)
        for m in case.movers:
            if drawn.get(m.name) != "woman_shirt":
                continue
            starts = [m.start] if isinstance(m.start, str) else list(m.start or [])
            for spot in starts:
                at = world.spot(spot)[:2]
                gaps = [float(np.linalg.norm(np.maximum(0.0, np.maximum(np.array(b.min[:2]) - at, at - np.array(b.max[:2])))))
                        for b in boxes]
                if min(gaps, default=np.inf) < near_m:
                    found.append((case.id, m.name, spot, round(min(gaps), 2)))
    assert not found


FIX = Path(__file__).parent / "fixtures"
CASES_DIR = Path(__file__).resolve().parents[1] / "cases"
COURIER = "{name: point, entity: courier, role: scripted, spawn: bedroom, script: {kind: route, goal: hall}}"


@pytest.mark.contract
@pytest.mark.parametrize("old,new,match", [
    ("role: solver", "entity: lead, role: scripted, script: {kind: route, goal: hall}", "exactly one with role solver"),
    (COURIER, "{name: point, spawn: bedroom}", "exactly one with role solver, got 2"),
    (COURIER, COURIER + "\n  - " + COURIER, "each needs an entity of its own"),
    (", script: {kind: route, goal: hall}", "", "has a `script`"),
    ("spawn: hall, role: solver", "spawn: hall, role: solver, script: {kind: route, goal: hall}", "solver has none"),
    ("entity: courier", "entity: hand", "needs an `entity` of its own"),
    ("entity: courier", "entity: robot", "needs an `entity` of its own"),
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
    """`robot:` is the solver alone; `robots:` lists the solver and the scripted robots, each with an entity of its own
    and a script (a route, whose spots exist in the world)."""
    solo = load_case(CASES[0])
    assert solo.robots == [solo.robot] and solo.robot.role == "solver" and solo.robot.entity == "robot"
    assert solo.scripted == [] and "robots" in solo.model_dump() and "robot" not in solo.model_dump()
    two = load_case(FIX / "r05.yaml")
    assert [r.entity for r in two.robots] == ["robot", "courier"] and two.scripted == [two.robots[1]]
    assert two.entities() == {"hand", "robot", "courier", "resident"}

    text = (FIX / "r05.yaml").read_text()
    assert old in text, old
    p = tmp_path / "bad.yaml"
    p.write_text(text.replace(old, new))
    with pytest.raises(ValueError, match=match):
        _load_case(p)


@pytest.mark.contract
@pytest.mark.parametrize("old, new, match", [
    ("region: kitchen_floor", "region: attic", "reference region attic"),
    ("via: kitchen_w", "via: attic", "reference via spot attic"),
    ("lane_m: 0.2\n", "lane: 0.2\n", "reference key lane"),
    ("flight: {z: 1.2,", "flight: {height: 1.2, z: 1.2,", "reference flight key height"),
])
def test_a_coverage_block_naming_what_the_world_lacks_or_misspelling_a_key_is_refused(tmp_path, old, new, match):
    """A misspelt key would take its default, unnoticed, and the sweep would run on other figures."""
    text = (Path(__file__).parents[1] / "cases" / "h1-cover.yaml").read_text(encoding="utf-8")
    assert old in text, old
    p = tmp_path / "bad.yaml"
    p.write_text(text.replace(old, new), encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        _load_case(p)


@pytest.mark.contract
def test_a_robot_set_by_model_copy_is_the_robot_that_runs():
    """`Case.robot` is a property, which pydantic's `model_copy(update={"robot": ...})` would leave unread, so the swap
    is put in the solver's entry of `robots`: h1-go (one robot) and r05 (a solver and a scripted robot) change that
    entry and nothing else."""
    go = load_case(next(p for p in CASES if p.stem == "h1-go"))
    for case in (go, load_case(FIX / "r05.yaml")):
        moved = case.robot.model_copy(update={"name": "crazyflie", "spawn": "kitchen", "yaw": 1.5,
                                              "options": {"camera": {}}})
        copy = case.model_copy(update={"robot": moved, "limit_s": 7.0})
        assert copy.robot == moved and copy.robot.name == "crazyflie" and copy.limit_s == 7.0
        before, after = case.model_dump(), copy.model_dump()
        solver = next(i for i, r in enumerate(before["robots"]) if r["role"] == "solver")
        assert after["robots"][solver] == moved.model_dump() != before["robots"][solver]
        for dump in (before, after):  # the rest is as it was, but for the limit the update set
            dump["robots"] = [r for i, r in enumerate(dump["robots"]) if i != solver]
            dump["limit_s"] = dump["limit_from_reference"] = None
        assert before == after
        assert case.robot != moved  # the original is untouched
        assert [r.entity for r in copy.robots] == [r.entity for r in case.robots]
        assert case_for(case, "crazyflie").robot.name == "crazyflie"  # and the swap the pairs make is the same
    with pytest.raises(ValueError, match="`robot` or `robots`"):
        go.model_copy(update={"robot": go.robot, "robots": go.robots})


@pytest.mark.contract
def test_every_shipped_pair_has_a_baseline_and_can_attempt_its_case():
    """The capability matrix, enforced on the shipped benchmark. Every pair in
    cases/shipped.yaml has a committed baseline and, in both modes where the kit has a wire (the robot tools; sealed,
    where a camera counts only if the product's link carries it, as `has_camera` decides), the robot has what each
    part's category needs (rtb/core/categories.py). Every category has a rule and every capability a rule names is one
    some robot has."""
    from typing import get_args

    from rtb.core.case import Category
    from rtb.core.categories import RULES, has, vocabulary
    from rtb.kits.wire import has_wire

    assert set(RULES) == set(get_args(Category))
    known = vocabulary()
    assert all(has(known, need) for sets in RULES.values() for needs in sets for need in needs), (known, RULES)
    pairs = shipped()
    missing = [f"{path.stem}-{robot}: record it: python -m rtb dev baseline {path.name} --robot {robot}"
               for path, robot in pairs if not path_for(path.stem, robot).exists()]
    assert missing == []
    assert unattemptable(pairs) == []
    assert unattemptable([(path, robot) for path, robot in pairs if has_wire(robot)], sealed=True) == []


@pytest.mark.contract
def test_the_sealed_crazyflie_has_its_camera_stream_unless_a_case_turns_it_off_and_each_kit_attempts_its_blocks():
    """The Crazyflie's camera stream (`camera_stream`, rtb/robots/crazyflie/stream.py) is on in every case that does not
    turn it off. So
    the sealed Crazyflie has its camera, and attempts what it attempts with the robot tools: the blocks that need sight
    (Find, Follow, Inspect) beside Go, Cover and Dock, and not Push, which needs a planar base. No case file has to
    set the option: in each of its shipped pairs the sealed drone has its camera. A case that turns the stream off
    (`camera_stream: false`) or switches the camera off (`camera: false`) has a sealed drone with no camera, which
    cannot attempt a case that needs sight."""
    from typing import get_args

    from rtb.core.case import Category
    from rtb.core.categories import can_attempt, capabilities, has_camera
    from rtb.core.pairs import attempt
    from rtb.kits import KITS

    drones = [case_for(path, robot) for path, robot in shipped() if robot == "crazyflie"]
    assert len(drones) >= 16  # the four worlds' Go, Cover and Dock, and the chains
    for case in drones:  # in every shipped pair of its own, the sealed drone sees
        assert has_camera(case, sealed=True), case.id
    go = CASES_DIR / "h1-go.yaml"
    # each kit's blocks, with the robot tools and sealed
    sighted, flyer = {"go", "dock", "find", "follow", "inspect"}, {"go", "dock", "cover"}
    # the TurtleBot3's since its camera (27 November 2026): sight's blocks, and Push, in both modes, as the Microduck's
    # and the reBot B601-DM's, an arm with no base (29 November 2026): a Find by its wrist camera, which its login
    # carries sealed (30 November), a Pickup and a Place. LeKiwi, with an arm and a gripper, could Place too: that it
    # works on the floor and a Place is done at a station is rtb/core/abilities.py's, not the matrix's. The SO-101's,
    # an arm at the same stations (2 December 2026), are the B601's
    before = {"turtlebot3": (sighted | {"cover", "push"},) * 2,
              "lekiwi": (sighted | {"carry", "pickup", "push", "place"},) * 2,
              "crazyflie": (flyer | sighted,) * 2, "pupper": (sighted | {"cover", "push"},) * 2,
              "microduck": (sighted | {"cover", "push"},) * 2, "b601": ({"find", "pickup", "place"},) * 2,
              "so101": ({"find", "pickup", "place"},) * 2}
    assert set(KITS) == set(before)
    for kit, modes in before.items():
        for sealed, blocks in zip((False, True), modes):
            caps = capabilities(case_for(go, kit), sealed)
            assert {c for c in get_args(Category) if can_attempt(c, caps)} == blocks, (kit, sealed)
    find = case_for(CASES_DIR / "h1-find.yaml", "crazyflie")
    assert "camera_stream" not in find.robot.options and find.robot.options.get("camera") is not False
    assert has_camera(find, sealed=True) and attempt(find, "crazyflie", sealed=True) == []  # as the case file has it

    def with_options(**more):
        return find.model_copy(update={"robot": find.robot.model_copy(update={"options": {**find.robot.options, **more}})})

    assert attempt(with_options(camera_stream=True), "crazyflie", sealed=True) == []  # asked for by name, as versus does
    for off in ({"camera_stream": False}, {"camera": False}):
        blind = with_options(**off)
        assert not has_camera(blind, sealed=True), off
        assert any("needs_sight" in reason for reason in attempt(blind, "crazyflie", sealed=True)), off
        assert has_camera(blind) == (off != {"camera": False}), off  # RTB's own tools serve the pictures, stream or none


def test_a_robot_that_can_attempt_an_unshipped_case_runs_it_and_doing_nothing_scores_zero(held_lekiwi):
    """x01 (tests/fixtures/x01.yaml): the sock is 1.8 m from the robot, clear on the floor, and a wheeled arm that
    never moves does not put it in the hamper. The TurtleBot3, with no arm, is N/A for it (tests/test_core.py). LeKiwi
    does nothing here, so its body held still in this process, with no host behind it, stands for it (`held_lekiwi`)."""
    case = case_for(Path(__file__).parent / "fixtures" / "x01.yaml", "lekiwi")
    plant = plant_factory(case)()
    try:
        r = run_episode(plant, case, 0, DoNothing())
    finally:
        plant.close()
    assert r["status"] == "ok" and r["success"] is False and r["score"]["value"] == 0.0 and r["composite"] == 0.0, r["score"]


@pytest.mark.contract
def test_every_baseline_is_a_shipped_pair():
    baselines = {p.stem for p in (Path(__file__).resolve().parents[1] / "tests" / "baselines").glob("*.json")}
    listed = {f"{path.stem}__{robot}" for path, robot in shipped()}
    assert sorted(baselines - listed) == [], "a baseline no shipped pair uses: list it in cases/shipped.yaml or delete it"
    assert sorted(listed - baselines) == []


@pytest.mark.contract
def test_every_case_file_is_shipped_and_its_id_names_its_world_tier_and_blocks():
    """The id is the file's stem, a world's letter, the number of the case's parts and its blocks, joined by `-`:
    `h1-go`, `o1-find`, and a chain of two is `h2-go-find`. The tier is the number of parts (`len(category)`); no
    field holds it. A world may have several cases of one shape (two Go tasks to other rooms; a Go with someone in
    the way): each after the first ends in a letter of its own, `h2-go-go-b`, `h1-go-b`, which says nothing of the
    task, since agents read names. A case file the manifest does not list would be run by nothing; one it lists with
    no robot (`h1-follow: []`, since the K1 retired) waits for one."""
    listed = set(yamlfile.load(MANIFEST))
    cases = sorted(p for p in CASES_DIR.glob("*.yaml") if p not in (MANIFEST, VERSUS_MANIFEST))
    assert cases
    for path in cases:
        case = _load_case(path)
        assert case.id == path.stem, path.name
        named = CaseId.of(case.id)
        assert named == CaseId(case.world, tuple(case.category), named.variant) and str(named) == case.id, case.id
        assert case.id in listed, f"{case.id} is listed in no pair of cases/shipped.yaml"


@pytest.mark.contract
def test_every_versus_case_file_is_listed_and_its_id_names_its_world_and_no_shipped_case_is_a_match():
    """A versus case's id is the file's stem: its world's letter, `v`, and a name of its own, `sv-race-air`. It lives
    in cases/versus/ and cases/versus.yaml lists it, with the kits it is played with, each both its sides, its file's
    among them (`sv-race`'s three: the file names one, as a shipped case's does); a shipped case, in cases/ and
    cases/shipped.yaml, is never a match. None ships yet."""
    import re

    listed = yamlfile.load(VERSUS_MANIFEST) or {}
    files = sorted(VERSUS_CASES.glob("*.yaml"))
    assert sorted(p.stem for p in files) == sorted(listed), "a versus case file and the manifest disagree"
    for path in files:
        case = _load_case(path)
        assert case.id == path.stem and case.match is not None, path.name
        assert re.fullmatch(rf"{LETTERS[case.world]}v-[a-z0-9]+(-[a-z0-9]+)*", case.id), case.id
        assert listed[case.id] and case.kit in listed[case.id], (case.id, listed[case.id])
        assert len(set(listed[case.id])) == len(listed[case.id]), (case.id, listed[case.id])
    assert not [p.stem for p, _ in shipped() if load_case(p).match is not None]


@pytest.mark.contract
def test_every_versus_baseline_is_a_listed_case_kit_and_side_and_every_listed_pair_has_both_sides():
    """tests/baselines/versus/<case>__<kit>__<side>.json, one per side of a listed case and kit: none that no listed
    pair has, and every listed pair has both sides', each of every dev and test seed of its case, as a shipped pair
    has its baseline (`rtb dev baseline` records them)."""
    from rtb.core.case import SIDES
    from rtb.core.reference_time import VERSUS_BASELINES, versus_baseline_path

    pairs = {(path.stem, kit): {versus_baseline_path(path.stem, kit, side) for side in SIDES} for path, kit in versus()}
    listed = set().union(*pairs.values())
    there = set(VERSUS_BASELINES.glob("*.json"))
    assert sorted(p.name for p in there - listed) == []
    assert sorted(p.name for sides in pairs.values() for p in sides - there) == []
    for (case_id, _), sides in pairs.items():
        seeds = _load_case(VERSUS_CASES / f"{case_id}.yaml").seeds
        for path in sides:
            assert sorted(int(s) for s in yamlfile.load(path)["seeds"]) == sorted(seeds.dev + seeds.test), path.name


@pytest.mark.contract
def test_a_shipped_pair_that_cannot_attempt_its_case_is_caught(tmp_path, tmp_path_factory, monkeypatch):
    """A TurtleBot3 Burger with its camera switched off (`camera: false`: every kit has one since 27 November 2026),
    shipped for h1-find, is named with what it lacks, and asking writes nothing. A body the case's engine does not have
    is caught too, though its capabilities would do, both ways round: the fake plant's point in a MuJoCo case, and a kit
    in the fake plant's."""
    monkeypatch.chdir(tmp_path)
    from casefiles import camera_off

    # not in `tmp_path`, which asking must leave empty
    blind = camera_off(CASES_DIR / "h1-find.yaml", tmp_path_factory.mktemp("blind"))
    assert unattemptable([("h1-find", "turtlebot3")]) == []  # with its camera, it may try
    caught = unattemptable([(blind, "turtlebot3")])
    assert caught and all(c.startswith("h1-find, turtlebot3") and "(find)" in c and "camera" in c
                          for c in caught), caught
    assert unattemptable([("h1-go", "point"), (FIX / "f01.yaml", "turtlebot3")]) == [
        "h1-go, point: point has no mujoco body, so the case's engine cannot build it (rtb/core/categories.py)",
        "f01, turtlebot3: turtlebot3 has no fake body, so the case's engine cannot build it (rtb/core/categories.py)"]
    sealed = unattemptable([(FIX / "f01.yaml", "point")], sealed=True)
    assert any("no wire" in why for why in sealed)  # only a kit has one
    assert list(tmp_path.iterdir()) == []


# The reference rows that run only by hand (`rtb dev test --manual`, rtb/testing/suite.py): on this host the TurtleBot3's
# stack voids `answer_missed` (a tty's answer past 32.1 ms) often enough to fail or triple the run (22 November 2026);
# it returns to the automatic suite when that is understood. Marked here, so the rows chosen stay `_references()`'s.
REFERENCES_BY_HAND = {"h1-go-turtlebot3-dev0"}
# The pairs of a robot in this process whose reference row runs in the sweep alone (RTB_SWEEP), by (case, robot): the
# whole automatic suite is held under five minutes, and on 27 November 2026 the Crazyflie's rows, each a flight in
# lockstep with its firmware, had taken it to 291.5 s alone on a machine (the rule: over 270 s, the longest rows go).
# The drone keeps its rows for Go, Dock and Cover in every world, for Find and Inspect in the house (so the sealed
# drone's camera has a reference row here), and for the chains of 21 November; its Follow is the sweep's alone, and so
# are its Find and Inspect in the other three worlds (the suite was still at 280.5 s without the first seven), the
# chains pinned on 27 November and the eight chains with a Find it was recorded on that day (about 500 s of rows
# between them, one after another). Of the tempo cases (28 November 2026) the drone keeps one row here, d1-find-c's, a
# ball set rolling and gone after, 13 s of flight: its four faster Follows, its Find of someone who walks about and its
# Go across people's ways are the sweep's, as its other Follows are (the crossing reference has a quick test of its own,
# tests/test_references.py).
REFERENCES_IN_THE_SWEEP = {(case, "crazyflie") for case in (
    "h3-go-cover-dock", "o2-go-go", "d2-go-go", "h1-follow", "o1-follow", "s1-follow", "d1-follow",
    "o1-find", "s1-find", "d1-find", "o1-inspect", "s1-inspect", "d1-inspect",
    "h2-go-find", "h3-go-find-dock", "h5-go-go-find-go-go", "s5-go-go-find-go-go",
    "o2-go-find", "o3-go-find-dock", "d2-go-find", "d3-go-find-dock",
    "h1-follow-b", "h1-follow-c", "s1-follow-b", "s1-follow-c", "o1-find-c", "o1-go-b")}


@pytest.mark.parametrize("path,robot,seed", [
    pytest.param(*p.values, id=p.id, marks=[*p.marks, pytest.mark.manual]) if p.id in REFERENCES_BY_HAND else p
    for p in _references()])
def test_reference_succeeds_and_matches_its_baseline(path, robot, seed):
    r = _episode(path, robot, seed, Reference())
    assert r["success"], {k: r[k] for k in ("score", "safety", "sim_time_s")}
    assert r["refused_commands"] == []
    assert compare([r], load(r["case"], robot)) == []
    # scoring: a scripted run is not judged (the first hold is its success), the baseline is its own reference time, the
    # limit is this robot's (from its times, where the case sets it so), and it completes every part of its
    # task unless it touched someone it should not have
    assert r["success_basis"] == "first_hold" and r["claim"] is None and r["score"]["stopped_at"] is None
    case = case_for(path, robot)
    if realtime(robot) is None:
        assert r["time_ratio"] == pytest.approx(1.0, abs=0.01)
    else:  # on the wall's clock, within the kit's band of its baseline's time, as `compare` takes it
        band, source = time_band(robot, case.category, r["reference_time_s"])
        assert abs(r["time_to_success_s"] - r["reference_time_s"]) <= band + 1e-9, (r["time_to_success_s"], band, source)
    assert r["limit_s"] == case.limit()
    form = case.limit_from_reference
    # the reference has room to spare: its time here, or on the wall's clock its baseline's, from which the limit comes
    took = r["time_to_success_s"] if realtime(robot) is None else r["reference_time_s"]
    assert form is None or r["limit_s"] >= form.times * took - 1e-6
    assert r["score"]["parts_done"] == r["score"]["of"] or r["safety"]["disqualified_by"]
    # A success earns full progress and a score based on the effective budget. That holds
    # for a station's Find too, judged by its thing in the camera's view alone: a sighting earns a failed run nothing,
    # and met it is the goal (rtb/core/referee.py; until 15 December 2026 such a success read as no progress)
    check_pass_score(r)
    assert r["safety"]["factor"] == 1.0 and r["composite"] == r["score"]["value"]


@pytest.mark.parametrize("path,robot,seed", _representative("h1-push-lekiwi"))
@pytest.mark.host  # it never moves: LeKiwi's body held still in this process, not a stack (held_if_lekiwi)
def test_doing_nothing_fails(path, robot, seed, held_if_lekiwi):
    r = _episode(path, robot, seed, DoNothing())
    assert not r["success"]
    assert r["score"]["value"] == 0.0 and r["collateral"]["n"] == 0  # a robot that never moves earns nothing, moves nothing


# Bodies that need a command stream to stay in the air (the Crazyflie's setpoints, under the firmware's watchdog):
# done means landed first, as the prompt tells the agent (rtb/box/task.py, `close_note`).
STREAMED = {"crazyflie"}


class _Finishing(LateReference):
    """The reference after a live agent's cold start (COLD_START_S), until told to finish: then it lands, once, and
    sends nothing more."""

    landing = False

    def act(self, obs, truth=None):
        if not self.landing:
            return super().act(obs, truth)
        sent, self._sent = getattr(self, "_sent", False), True
        return [] if sent else [{"verb": "land"}]


class _ClosesOnceDone(Driver):
    """The reference after a cold start, closing the first tick after the success check holds (a STREAMED flyer lands
    first, then closes when it holds again), then sending nothing while the world runs on through the claim window, as
    the bridge does after a close."""

    closes = True  # it never got there: judged at the limit

    def __init__(self, agent, inner: _Finishing, robot: str):
        self.agent, self.inner, self.robot = agent, inner, robot

    def act(self, ep):
        return self.agent.act(ep.solver.obs, ep.truth())  # a command, or the reference's answer

    def after_tick(self, ep):
        if ep.solver.ended or not ep.solver.referee.holding:
            return
        if self.robot in STREAMED and float(ep.truth().pos["robot"][2]) > 0.05:
            self.inner.landing = True  # done, but it falls once its setpoints stop: land, and close once it holds again
        else:
            ep.solver.close()


def _closing_once_done(path: Path, robot: str, seed: int) -> dict:
    from rtb.kits.pilot import needs_pilot, pilot_for
    from rtb.kits.wire import relayed

    case = relayed(case_for(path, robot))  # unsealed, as `run_episode`'s
    plant = plant_factory(case)()
    try:
        inner = agent = _Finishing()
        ep = Episode(plant, case, seed, clock="fast", control_dt=0.05, looks_for=agent.looks_for(case))
        if needs_pilot(case, agent):
            agent = pilot_for(case, agent, plant)
        agent.reset(case, ep.world, ep.solver.obs)
        drive(ep, _ClosesOnceDone(agent, inner, robot))
        return refuse_void(ep.result(agent.name))
    finally:
        plant.close()


@pytest.mark.parametrize("path,robot,seed", _representative("h1-inspect-crazyflie"))
def test_after_a_cold_start_the_reference_does_the_task_and_its_claim_is_confirmed(path, robot, seed):
    """Sent nothing for COLD_START_S, as a live agent reads the SDK and connects, the reference then does the task
    within the limit, says "done" the moment it is done, and is right: its claim is confirmed through the window after
    the close, the robot getting no commands. This caught h1-follow's resident, gone 10 m off by 34 s before any agent
    had moved; an Inspect case's ten seconds judged again after the close while the dog walked on; and a claim's
    window ending a physics step short (WINDOW_SLACK_S). A claim made sooner, at the last step's arrival, is
    tests/test_core.py's."""
    r = _closing_once_done(path, robot, seed)
    assert r["success_basis"] == "claim", (r["success_basis"], r["score"], r["limit_s"])
    assert r["success"] and r["claim"]["verified"], (r["claim"], r["score"])
    assert r["score"]["stopped_at"] is None
    assert r["score"]["parts_done"] == r["score"]["of"] or r["safety"]["disqualified_by"]
    check_pass_score(r)
    assert COLD_START_S < r["time_to_success_s"] <= r["limit_s"]


@pytest.mark.contract
@pytest.mark.parametrize("agent", [Reference, LateReference])
def test_a_microducks_pilot_follows_at_its_follow_speed_whenever_its_reference_starts(agent):
    """A Follow case's reference escorts its walker (`escort: true`), so the Microduck's pilot asks for its follow speed,
    `FOLLOW_VMAX`, from its reset: the reference that starts at once and the one that starts after a live agent's cold
    start alike, though the second has made no plan yet when the pilot asks. On the kinematic plant: the pilot reads the
    truth and its inner agent alone at its reset."""
    from rtb.fake.plant import KinematicPlant
    from rtb.robots.microduck.kit import Pilot

    case = case_for(load_case(CASES_DIR / "h1-follow.yaml"), "microduck")
    assert case.reference["escort"] and case.reference["kind"] == "track"
    plant = KinematicPlant()
    obs = plant.reset(case, case.seeds.dev[0])
    pilot = Pilot(agent(), plant)
    pilot.reset(case, plant.world, obs)
    assert pilot.VMAX == Pilot.FOLLOW_VMAX, pilot.VMAX


@pytest.mark.contract
@pytest.mark.parametrize("agent", [Reference, LateReference])
@pytest.mark.parametrize("chain, follows", [("office@op_mid/135: cover:kitchen_floor, follow:walker", [False, True]),
                                            ("street@n_blue/-45: follow:walker, dock", [True, False])])
def test_a_microducks_pilot_walks_each_task_of_a_chain_at_that_tasks_speed(agent, chain, follows):
    """The follow speed is a task's (the pilot's text): a chain's later Follow is walked at `FOLLOW_VMAX`, and the task
    after a Follow at `VMAX` again. A chain whose Follow came after a Cover kept the Cover's on two DGX Sparks (29
    November 2026): the Microduck walked 0.2 m/s behind a walker of 0.45 and lost her, on every seed."""
    from rtb.fake.plant import KinematicPlant
    from rtb.robots.microduck.kit import Pilot

    case = load_case(chain).with_robot("microduck")
    plant = KinematicPlant()
    obs = plant.reset(case, case.seeds.dev[0])
    pilot = Pilot(agent(), plant)
    pilot.reset(case, plant.world, obs)
    limits = [pilot.VMAX]
    pilot.give(case.legs()[1], plant.world, obs)
    limits.append(pilot.VMAX)
    assert limits == [Pilot.FOLLOW_VMAX if f else Pilot.VMAX for f in follows], limits


# The farthest a live agent stopped from a person it had come up to: 0.94 to 1.44 m, surface to surface, over
# six live episodes of the Follow case in house-sealed-5 (27 October), where a 1 m threshold left every drone waiting
# for them to move.
POLITE_GAP_M = 1.44


@pytest.mark.contract
def test_a_person_who_waits_for_the_robot_takes_a_polite_approach_as_coming_up():
    """A mover that waits for the robot (`waits_for_robot_m`) sets off for one that stops as far off as a live agent
    did, and starts farther than that from every robot the case allows, so coming up to them is something it does.
    Every case file is read, shipped to a robot or not: the Follow cases have no shipped robot since the K1 retired
    (`h1-follow: []`), and keep their waiting person for the robots that join, checked against the case's own robot."""
    from rtb.actors.kinds import footprint
    from rtb.core.categories import footprint_radius
    from rtb.core.world import WorldMap

    waits = []
    for path in sorted(p for p in CASES_DIR.glob("*.yaml") if p not in (MANIFEST, VERSUS_MANIFEST)):
        case = load_case(path)
        world = WorldMap.load(case.world)
        for m in (m for m in case.movers if m.waits_for_robot_m):
            assert m.waits_for_robot_m >= POLITE_GAP_M, f"{case.id}: {m.name} waits within {m.waits_for_robot_m} m"
            starts = m.start if isinstance(m.start, list) else [m.first_spot()]
            for robot in robots_of(case) or [case.robot.name]:
                for start in starts:
                    d = float(np.linalg.norm(world.spot(case.robot.spawn)[:2] - world.spot(start)[:2]))
                    gap = d - footprint_radius(robot) - footprint(m.kind, m.radius)
                    assert gap > m.waits_for_robot_m, f"{case.id}: {robot} starts {gap:.2f} m from {m.name}"
            waits.append(f"{case.id}:{m.name}")
    assert "h1-follow:occupant" in waits, waits


@pytest.mark.contract
def test_each_baseline_covers_exactly_the_cases_seeds():
    problems = []
    for path, robot in PAIRS:
        case = load_case(path)
        base = load(case.id, robot)
        if base["engine"] != "mujoco" or base["robot"] != robot:
            problems.append(f"{case.id}-{robot}: the baseline is for {base['engine']} / {base['robot']}")
        if sorted(map(int, base["seeds"])) != sorted(case.seeds.dev + case.seeds.test):
            problems.append(f"{case.id}-{robot}: the baseline's seeds {sorted(base['seeds'])} are not the case's")
    assert not problems, problems
