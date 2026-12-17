"""A case named by its blocks (rtb/core/compose.py): a chain's text or a case file's short form, expanded into the
`Case` a file written out gives.

Through `load_case`, the one seam, on the fixture flat (tests/fixtures/flat.yaml, whose `vocabulary:` is the composer's)
and the fake plant; and on the house's map, where the expected values are the case files' own: what their authors
wrote out by hand is what the blocks and the scene rule (rtb/core/scene.py) must make. The four worlds' own
vocabularies (worlds/*.yaml) are held to every case file by `differences`, below.

The scene rule's clearances are stated here as the numbers the specification gives, 1.5 m for a person and 1 m for a
thing, on maps small enough to measure by hand: the flat with a few more spots.
"""

import itertools
import re
from pathlib import Path
from typing import get_args

import numpy as np
import pytest
import yaml

from rtb.core.agents import DoNothing, Reference
from rtb.core.blocks import BLOCKS
from rtb.core.case import Category, load_case
from rtb.core.categories import RULES
from rtb.core.checks import leaf_args
from rtb.core.compose import chain_id, expand, is_chain, parse
from rtb.core.references import RouteReference
from rtb.core.runner import run_episode
from rtb.core.scene import plan
from rtb.core.station_blocks import STATION_BLOCKS, TRAY
from rtb.core.stations import station_at
from rtb.core.vocabulary import Vocabulary
from rtb.core.world import WorldMap
from rtb.fake.plant import KinematicPlant

REPO = Path(__file__).resolve().parents[1]
FIX, CASES = REPO / "tests" / "fixtures", REPO / "cases"
FLAT = "tests/fixtures/flat.yaml"
# f02 (tests/fixtures/f02.yaml) in the short form: its own robot, movers, engine and seeds, and its two tasks by name,
# with what it changes of the Go block (its limits, and the second task's sentence)
F02_SHORT = {
    "id": "f02", "engine": "fake", "world": FLAT, "robot": {"name": "point", "spawn": "hall"},
    "movers": [{"name": "resident", "kind": "person", "speed": 1.0, "schedule": [[0, "living"], [6, "bedroom"]]}],
    "tasks": [{"go": "kitchen", "limit_s": 40}, {"go": "hall", "say": "Go back to the hall.", "limit_s": 30}],
    "seeds": {"dev": [0, 1, 2], "test": [100]},
}
# The existing chains, written out by hand
CHAINS = ["h2-go-find", "h2-go-go", "h2-go-go-b", "h3-go-find-dock", "h3-go-go-go", "h5-go-go-find-go-go", "s2-go-go",
          "s3-go-go-go", "s5-go-go-find-go-go"]
PERSON_CLEAR_M, THING_CLEAR_M = 1.5, 1.0  # the specification's (the rule sheet's I5), not the code's


def _yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _file(tmp_path, data: dict, name: str = "case.yaml") -> Path:
    path = tmp_path / name
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")  # a cast's order is its characters' turn
    return path


def _changed(tmp_path, case_id: str, change) -> Path:
    """A case file of cases/, copied with `change` made to it."""
    data = _yaml(CASES / f"{case_id}.yaml")
    change(data)
    return _file(tmp_path, data, f"{case_id}.yaml")


# ------------------------------------------------------------------------------------------------ the short form
def test_the_short_form_of_a_case_of_two_gos_expands_to_the_tasks_its_file_writes_out(tmp_path):
    """f02's two tasks, named, are f02's two tasks, written out: each sentence, category, region, goal and limit. The
    Go block is the shipped cases' (`held_for 2`, a route with `clear_m: 0.15, hold_max_s: 4`), where f02, a fixture
    older than they, holds for 1 s and gives its route no keys: those are set here by hand."""
    written = _yaml(FIX / "f02.yaml")["tasks"]
    for task in written:
        assert task["success"]["held_for"]["seconds"] == 1.0 and set(task["reference"]) == {"kind", "goal"}
        task["success"]["held_for"]["seconds"] = 2
        task["reference"] |= {"clear_m": 0.15, "hold_max_s": 4}
    short = load_case(_file(tmp_path, F02_SHORT))
    assert [t.model_dump(exclude_defaults=True) for t in short.tasks] == written
    f02 = load_case(FIX / "f02.yaml")
    assert (short.robots, short.movers, short.seeds, short.engine) == (f02.robots, f02.movers, f02.seeds, f02.engine)
    assert short.category == ["go", "go"] and short.say == "Go to the kitchen." and short.limit_s == 70


def test_a_chain_runs_on_the_fake_plant_task_by_task_and_doing_nothing_fails_the_first(tmp_path):
    case = load_case(_file(tmp_path, F02_SHORT))
    r = run_episode(KinematicPlant(), case, 0, Reference())
    assert r["success"] and [t["success"] for t in r["tasks"]] == [True, True]
    assert r["score"]["parts_done"] == 2 and [t["category"] for t in r["tasks"]] == ["go", "go"]
    idle = run_episode(KinematicPlant(), case, 0, DoNothing())
    assert not idle["success"] and len(idle["tasks"]) == 2 and idle["score"]["stopped_at"] == {"part": 0, "category": "go"}


def test_a_case_gives_what_it_changes_of_a_block_and_a_thing_it_places_itself_lies_where_it_says(tmp_path):
    ball = {"name": "red_ball", "kind": "object", "radius": 0.2, "yield_m": 0, "start": ["corridor", "living"]}
    data = {"id": "f09", "engine": "fake", "world": FLAT, "robot": {"name": "point", "spawn": "hall"},
            "movers": [ball], "seeds": {"dev": [0]},
            "tasks": ["go:kitchen", {"find": "red_ball", "directions": "It is on your way back.", "hold_s": 1.5,
                                     "reference": {"approach_m": 0.6, "look_m": 2.0}}]}
    case = load_case(_file(tmp_path, data))
    find = case.tasks[1]
    assert find.brief.directions == "It is on your way back." and find.hold_s == 1.5 and find.limit_s == 300
    assert (find.reference["approach_m"], find.reference["look_m"], find.reference["goal"]) == (0.6, 2.0, "corridor")
    # on the way to the kitchen, where the scene rule would have it nowhere: the case's own are taken as given
    assert [m.start for m in case.movers] == [["corridor", "living"]] and case.movers[0].radius == 0.2
    assert case.safety.watch == [] and case.seeds.test == [] and case.engine == "fake"
    one = load_case(_file(tmp_path, {**data, "movers": [], "tasks": [{"go": "kitchen", "limit_s": 50}]}))
    assert one.tasks is None and one.category == ["go"] and one.limit_s == 50 and one.reference["goal"] == "kitchen"
    with pytest.raises(ValueError, match=r"case f09: task 2 \(find:red_ball\): `at` gives red_ball's places a second time"):
        load_case(_file(tmp_path, {**data, "tasks": ["go:kitchen", {"find": "red_ball", "at": ["bedroom"]}]}))
    with pytest.raises(ValueError, match=r"case f09: task 1: a task names one block, with any of say, directions"):
        load_case(_file(tmp_path, {**data, "tasks": [{"go": "kitchen", "success": {}}, "go:hall"]}))


# ------------------------------------------------------------------------------------------------ chain text
def test_a_chain_is_text_with_a_start_and_tasks_and_a_path_is_never_one(tmp_path):
    named = tmp_path / "f02@home"  # a file there is, whatever its name, is a file
    named.write_text((FIX / "f02.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    assert not is_chain(str(named)) and load_case(str(named)) == load_case(FIX / "f02.yaml")
    assert is_chain("house@hall/0: go:kitchen, find:red_toy, dock") and is_chain("office@lobby:go:meeting_b")
    assert not is_chain(Path("cases/h1-go.yaml")) and not is_chain("cases/h1-go.yaml")
    assert not is_chain("runs/me@host:8/case.yaml") and not is_chain("house: go:kitchen")
    assert is_chain("house@hall")  # a chain begun: the composer says what it lacks, and not that no such file is there
    with pytest.raises(ValueError, match="chain 'house@hall': no `:` after its start, 'hall'"):
        load_case("house@hall")


@pytest.mark.parametrize("text, why", [
    ("house: go:kitchen", "no `@` between its world and its start spot"),
    ("house@hall", "no `:` after its start, 'hall'"),
    ("house@/0: go:kitchen", "its start spot, '', is not a spot's name"),
    ("house: go:kitchen@hall", "no `@` between its world and its start spot before its first `:`"),
    ("/@hall: go:kitchen", "its world, '/', is not one name; the worlds are city, depot, house, office, street"),
    (".@hall: go:kitchen", "its world, '.', is not one name; the worlds are city, depot, house, office, street"),
    ("house@hall/north: go:kitchen", "its heading, 'north', is not a number of degrees"),
    ("house@hall: go:kitchen,, dock", "task 2, '', is not `block`"),
    ("house@hall: go:kitchen, find red_toy", "task 2, 'find red_toy', is not `block`"),
])
def test_a_chain_that_is_not_one_is_refused_with_what_is_wrong_and_where(text, why):
    with pytest.raises(ValueError, match=why):
        parse(text)


def test_a_chain_on_the_house_is_the_case_its_file_writes_out():
    """`house@dining/180: go:kitchen, go:front_door` is cases/h2-go-go.yaml's robot and tasks: each task's sentence,
    category, check and reference (but the flyers' `z`, which is the house's vocabulary's to give), and the file's
    engine, seeds and limit from the reference. What a chain cannot say is the file's own: its directions and limits."""
    text = "house@dining/180: go:kitchen, go:front_door"
    chain, written = load_case(text), load_case(CASES / "h2-go-go.yaml")
    assert chain.id == chain_id(text) and "~" in chain.id and chain.world == "house"
    assert chain.robot.model_dump(exclude={"yaw", "options"}) == written.robot.model_dump(exclude={"yaw", "options"})
    assert chain.robot.options == {"camera": {"hz": 5}}
    assert chain.robot.yaw == pytest.approx(written.robot.yaw, abs=1e-4)
    assert (chain.engine, chain.seeds, chain.limit_from_reference) == (written.engine, written.seeds, written.limit_from_reference)
    for mine, theirs in zip(chain.tasks, written.tasks, strict=True):
        assert (mine.say, mine.category, mine.success, mine.needs_sight) == (theirs.say, theirs.category, theirs.success, False)
        assert {k: v for k, v in mine.reference.items() if k != "z"} == {k: v for k, v in theirs.reference.items() if k != "z"}
        assert mine.limit_s == 300


# ------------------------------------------------------------------------------------------------ the flat
def test_a_chain_on_the_flat_has_its_people_and_its_thing_placed_off_its_ways():
    """From the hall to the kitchen the way is the corridor and the living room (tests/fixtures/flat.yaml). The resident's
    first haunt, the living room, is on it, so they stand in the bedroom, 3 m off; the cat's haunts are both on it, so
    there is no cat. The ball's places are the living room and the corridor, on the way, and the bedroom: it lies in
    the bedroom, and the resident, whose only clear haunt that was, is left out."""
    gos = load_case(f"{FLAT}@hall: go:kitchen, go:hall")
    assert [m.model_dump(exclude_defaults=True) for m in gos.movers] == [{"name": "resident", "start": "bedroom"}]
    assert gos.safety.watch is None and gos.objects == []
    found = load_case(f"{FLAT}@hall/90: go:kitchen, find:red_ball")
    assert [m.model_dump(exclude_defaults=True) for m in found.movers] == [
        {"name": "red_ball", "kind": "object", "start": ["bedroom"], "colour": (0.75, 0.05, 0.04), "yield_m": 0.0,
         "radius": 0.11}]
    assert found.safety.watch == [] and found.needs_sight and found.category == ["go", "find"]
    # the Find is the house's (cases/h2-go-find.yaml), with the flat's names and no flyer's heights
    theirs = load_case(CASES / "h2-go-find.yaml").tasks[1]
    mine = found.tasks[1]
    assert (mine.say, mine.category, mine.needs_sight) == (theirs.say, theirs.category, True)
    assert mine.success == yaml.safe_load(yaml.safe_dump(theirs.success).replace("red_toy", "red_ball"))
    assert mine.reference == {**{k: v for k, v in theirs.reference.items() if k not in ("z", "goal_z")},
                              "goal_mover": "red_ball", "goal": "bedroom"}


@pytest.mark.parametrize("spawn, tasks, why", [
    ("hall", ["fly:kitchen"], r"task 1 \(fly:kitchen\): no block 'fly'; the blocks are go, find, dock, pickup, cover"),
    ("hall", ["go:attic"], r"task 1 \(go:attic\): no place 'attic' in world flat; its places: hall, kitchen"),
    ("hall", ["go:kitchen", "find:sock"], r"task 2 \(find:sock\): no thing 'sock' in world flat; its things: red_ball, red_cup"),
    ("hall", ["pickup:red_cup", "find:red_cup"],
     r"task 2 \(find:red_cup\): red_cup was moved by task 1 \(pickup:red_cup\), and no later task may name"),
    ("hall", ["go:hall"], r"task 1 \(go:hall\): its goal already holds when it is given: the robot starts in hall"),
    ("hall", ["go:kitchen", "go:kitchen"],
     r"task 2 \(go:kitchen\): its goal already holds when it is given: the robot may end the task before it in kitchen"),
    ("hall", ["go:kitchen", {"find": "red_ball", "at": ["living", "corridor"]}],
     r"task 2 \(find:red_ball\): none of red_ball's places is left: living, corridor each lie within 1 m"),
    ("bedroom", ["go:hall", "pickup:red_cup"],
     r"task 2 \(pickup:red_cup\): red_cup has no pick at any place left \(living\)"),
    ("hall", ["pickup:red_ball"], r"task 1 \(pickup:red_ball\): red_ball is a mover, and only a loose object can be held"),
    ("hall", ["go:kitchen", "dock"], r"task 2 \(dock\): world flat has no mat to dock on"),
    ("hall", ["go"], r"task 1 \(go\): a go is written `go:<place>`, with 1 name; got 0"),
    ("attic", ["go:kitchen"], r"case f08: its robot's `spawn`, 'attic', names no spot of world flat a robot can start "
                              r"at; the spots are bedroom, corridor, hall, kitchen, living$"),
    ("kitchen", ["find:red_cup"], r"task 1 \(find:red_cup\): nothing says how red_cup is found: a Find names a thing "
                                  r"that gives `near_m` and `approach_m` .* those of world flat that do: red_ball"),
    ("hall", ["push:red_cup>kitchen"], r"task 1 \(push:red_cup>kitchen\): nothing says red_cup can be pushed: a Push "
                                       r"names a thing that gives `push: true` .* those of world flat that do: none"),
    ("hall", [{"find": "red_ball", "at": ["bedroom"]}, "go:kitchen", "find:red_ball"],
     r"task 3 \(find:red_ball\): its goal already holds or is known when it is given: task 1 \(find:red_ball\) found"),
])
def test_a_case_the_composer_cannot_make_is_refused_by_its_name_and_its_task(tmp_path, spawn, tasks, why):
    data = {"id": "f08", "engine": "fake", "world": FLAT, "robot": {"name": "point", "spawn": spawn}, "tasks": tasks}
    with pytest.raises(ValueError, match=why):
        load_case(_file(tmp_path, data))


@pytest.mark.parametrize("tasks, why", [
    ("pickup:red_cup, pickup:blue_cup", r"task 2 \(pickup:blue_cup\): the hand holds red_cup, and takes one thing at a "
                                        r"time: put red_cup down first \(`place:red_cup><place>`\)"),
    ("pickup:red_cup, go:hall, carry:blue_cup>kitchen", r"task 3 \(carry:blue_cup>kitchen\): the hand holds red_cup"),
])
def test_a_second_thing_for_a_full_hand_is_refused_on_the_floor_as_at_a_station(tmp_path, tasks, why):
    """The house with a second cup in its bedroom: a Carry, which puts its cup down, leaves the hand free for the other,
    and a Pickup does not."""
    world = _yaml(REPO / "worlds" / "house.yaml")
    cup = world["vocabulary"]["things"]["red_cup"]
    world["vocabulary"]["things"]["blue_cup"] = {**cup, "say": "the blue cup", "at": {"study": {"via": "hall", "face": 90}}}
    path = _file(tmp_path, world, "two_cups.yaml")
    assert load_case(f"{path}@living_e/180: carry:red_cup>kitchen, pickup:blue_cup").category == ["carry", "pickup"]
    with pytest.raises(ValueError, match=why):
        load_case(f"{path}@living_e/180: {tasks}")


def test_each_block_is_a_category_with_what_it_needs_and_each_category_but_inspect_is_a_block():
    """A block's name is its category's: what a robot needs to attempt it (`categories.RULES`) and the parts of a case's
    id are read by that name. An Inspect's question is a case's own, written out."""
    blocks = {*BLOCKS, *STATION_BLOCKS}
    assert blocks == set(get_args(Category)) - {"inspect"} and blocks <= set(RULES)


def test_a_chains_refusal_names_its_text():
    with pytest.raises(ValueError, match=r"chain '.*flat.yaml@hall: go:attic': case f1-go~[0-9a-f]{6}: task 1 \(go:attic\): no place"):
        load_case(f"{FLAT}@hall: go:attic")


# ------------------------------------------------------------------------------------------------ Pickup
def test_a_pickup_is_a_fetch_of_one_pick_step_that_only_a_robot_with_an_arm_and_a_gripper_can_attempt():
    """`pickup:red_cup` on the flat: the cup can be taken from the bedroom alone (the living room has no pick), so it
    lies there. Its reference has the carry cases' arm geometry (cases/h1-carry.yaml's) and one pick step. Of the
    kits, LeKiwi alone has an arm and a gripper."""
    from rtb.core.pairs import attempt

    case = load_case(f"{FLAT}@hall: pickup:red_cup")
    carry = _yaml(CASES / "h1-carry.yaml")["reference"]
    assert case.tasks is None and case.category == ["pickup"] and case.say == "Pick up the red cup."
    assert case.needs_sight and case.limit_s == 180 and case.robot.name == "lekiwi"
    assert case.success == {"held_for": {"seconds": 2, "check": {"held": {"by": "robot", "entity": "red_cup"}}}}
    assert case.reference == {**carry, "steps": [{"pick": "red_cup", "via": "corridor", "face": 90}]}  # its one place's
    assert [(o.name, o.at, o.shape) for o in case.objects] == [("red_cup", ["bedroom"], "cup")]
    assert attempt(case, "lekiwi") == []
    for kit in ("turtlebot3", "crazyflie", "pupper", "microduck"):
        (why,) = [r for r in attempt(case, kit) if "pickup" in r]
        assert "part 1 (pickup) needs arm + gripper" in why


# ------------------------------------------------------------------------------------------------ the blocks and the files
def test_the_blocks_make_the_tasks_the_house_chains_write_out_and_each_difference_is_named(tmp_path):
    """With the house's ball and cruise height in its vocabulary, the Go, Find and Dock blocks make every task of
    h3-go-find-dock and h2-go-find as those files have them. h3-go-go-go says "Go back to" of its last task, which no
    block does; an Inspect has no block, nor has one sentence in parts; and a check or a reference changed by hand
    is named by its key."""
    assert differences(CASES / "h3-go-find-dock.yaml") == []
    assert differences(CASES / "h2-go-find.yaml") == []
    assert differences(CASES / "h3-go-go-go.yaml") == [
        "task 3 (go:front_door): say: the file has 'Go back to the front door.', the block makes 'Go to the front door.'"]
    assert differences(CASES / "h1-inspect.yaml") == ["task 1 (inspect): no block of that name"]
    assert differences(CASES / "h3-go-go-go-b.yaml") == ["task 1: one sentence in 3 parts (go-go-go) is no block's"]

    def change(data):
        find = data["tasks"][1]
        find["success"]["held_for"]["check"]["all"][0]["near"]["d"] = 0.9
        del find["reference"]["approach_m"], find["needs_sight"]
        find["reference"] |= {"look_m": 2.0, "goal": "hall"}  # the goal is the file's to choose
        data["tasks"][0]["reference"]["z"] = 1.2
        data["tasks"][0]["limit_from_reference"] = {"times": 2, "floor_s": 90, "round_s": 10}

    found = differences(_changed(tmp_path, "h2-go-find", change))
    assert found.pop(0) == ("task 1 (go:study): limit_from_reference: the file has {'times': 2, 'floor_s': 90, "
                            "'round_s': 10}, the block makes {'times': 4, 'floor_s': 90, 'round_s': 10}")
    assert found[0] == "task 1 (go:study): reference.z: the file has 1.2, the block makes 1.9"
    assert [line.split(": the file has")[0] for line in found[1:]] == [
        "task 2 (find:red_toy): success", "task 2 (find:red_toy): needs_sight",
        "task 2 (find:red_toy): reference.approach_m", "task 2 (find:red_toy): reference.look_m"]
    assert found[3:] == ["task 2 (find:red_toy): reference.approach_m: the file has none, the block makes 0.4",
                         "task 2 (find:red_toy): reference.look_m: the file has 2.0, the block makes none"]


# ------------------------------------------------------------------------------------------------ the scene rule
def _scene(case_id: str) -> tuple[WorldMap, np.ndarray, list[dict], dict[str, list[str]]]:
    """A chain file's world, its robot's start, its tasks and the places it gives each thing a task goes to."""
    data = _yaml(CASES / f"{case_id}.yaml")
    world = WorldMap.load(data["world"])
    lying = {m["name"]: m["start"] for m in data.get("movers", []) if m.get("kind") == "object"}
    lying |= {o["name"]: o["at"] for o in data.get("objects", [])}
    named = {t["reference"]["goal_mover"] for t in data["tasks"] if "goal_mover" in t["reference"]}
    return world, world.spot(data["robot"]["spawn"])[:2], data["tasks"], {n: lying[n] for n in named}


@pytest.mark.parametrize("case_id", CHAINS)
def test_the_scene_rule_keeps_every_place_the_chains_authors_gave_a_thing(case_id):
    world, start, tasks, things = _scene(case_id)
    made = plan(world, start, tasks, things)
    assert made.places == things and len(made.ways) == len(tasks) and all(made.ways)


def test_the_scene_rule_drops_the_places_on_the_way_to_the_kitchen():
    """h1-find's four places, in a chain that first goes from the hall to the kitchen: the ball on `dining_n` lay in
    the reference's way, and the rule drops it. It
    drops `living` too, which the same way drives over, as the author of h3-go-find-dock did by hand ("never on a spot
    the way to the kitchen drives over")."""
    find = _yaml(CASES / "h1-find.yaml")
    places = next(m["start"] for m in find["movers"] if m["name"] == "red_toy")
    assert places == ["living", "dining_n", "bedroom", "study"]
    world = WorldMap.load("house")
    made = plan(world, world.spot("hall")[:2], [{"reference": {"kind": "route", "goal": "kitchen"}},
                                                {"reference": find["reference"]}], {"red_toy": places})
    assert {"living", "dining_n"} <= set(world.route("hall", "kitchen"))  # the map's own way goes over both
    assert made.places == {"red_toy": ["bedroom", "study"]}


def _sampled(world: WorldMap, points) -> np.ndarray:
    """Points every 5 cm along the straight lines between `points`."""
    points = [np.asarray(p, dtype=float)[:2] for p in points]
    lines = [np.linspace(a, b, max(2, int(np.linalg.norm(b - a) / 0.05) + 1)) for a, b in zip(points, points[1:])]
    return np.concatenate(lines or [np.array(points)])


def test_a_chain_on_the_house_has_its_ball_where_its_file_has_it_and_its_people_clear_of_every_way():
    """`go:kitchen, find:red_toy, dock` from the hall is cases/h3-go-find-dock.yaml. Its tasks are the file's. The ball
    keeps each place the file gives it and loses the two on the way to the kitchen, the hall and the dining room's
    north side. Each of the cast is somewhere, `PERSON_CLEAR_M` from every way a reference may take (measured here
    along the map's own routes: to the kitchen, on to each of the ball's places, and from each to the mat), nobody
    standing on a spot of another's haunt, and they are who the safety watch names, the ball not being one."""
    case = load_case("house@hall/0: go:kitchen, find:red_toy, dock")
    written = load_case(CASES / "h3-go-find-dock.yaml")
    world = WorldMap.load("house")
    cast = _yaml(REPO / "worlds" / "house.yaml")["vocabulary"]["cast"]
    for mine, theirs in zip(case.tasks, written.tasks, strict=True):
        mine, theirs = (t.model_dump(exclude={"brief", "limit_s"}) for t in (mine, theirs))
        if "goal_mover" in theirs["reference"]:  # the spot the cheaters head for is each file's to choose
            del mine["reference"]["goal"], theirs["reference"]["goal"]
        assert mine == theirs
    ball = next(m for m in case.movers if m.name == "red_toy")
    theirs = next(m for m in written.movers if m.name == "red_toy")
    assert set(theirs.start) <= set(ball.start) and not {"dining_n", "hall"} & set(ball.start)
    assert ball.model_dump(exclude={"start"}) == theirs.model_dump(exclude={"start"})
    people = [m for m in case.movers if m.name != "red_toy"]
    assert case.safety.watch == [m.name for m in people] and {m.name for m in people} <= set(cast)
    haunts = [m.spots() for m in people]
    assert all(h in cast[m.name]["haunts"] for m, h in zip(people, haunts))
    assert not any(len(a) == 1 and a[0] in b for a in haunts for b in haunts if a is not b)  # nobody is stood on
    # and here they are the file's own people, each where its author put them: the resident and the dog share k_walk_n
    assert people == [m for m in written.movers if m.name != "red_toy"]
    legs = [("hall", "kitchen")] + [leg for place in ball.start for leg in (("kitchen", place), (place, "mat"))]
    _clear_of(world, people, legs)
    # To the kitchen and then the front door, the guest's first haunt is the second task's goal, their second, the
    # living room's west end, is on the way to it, and their third (h2-go-go's) is the resident's own, both its spots:
    # they wait by the bed, and the kitchen's two keep to its far side.
    case = load_case("house@dining/180: go:kitchen, go:front_door")
    assert "living_w" in world.route("kitchen", "front_door") and case.safety.watch is None
    assert [(m.name, m.spots()) for m in case.movers] == [
        ("resident", ["k_walk_n", "k_counter"]), ("guest", ["bed_foot"]), ("dog", ["k_walk_s", "k_walk_n"])]
    _clear_of(world, case.movers, [("dining", "kitchen"), ("kitchen", "front_door")])


def _clear_of(world: WorldMap, people, legs, also=()) -> None:
    """Each of the people, at each spot of theirs and on the movers' way between any two, is 1.5 m from
    every leg, each the map's own way from one spot to another, and from the sampled lines in `also` (give or take
    the 5 cm between samples)."""
    way = np.concatenate([_sampled(world, [world.spot(a), *world.path_points(world.spot(a), b)]) for a, b in legs]
                         + list(also))
    for person in people:
        spots = person.spots()
        for walk in [[world.spot(n) for n in world.route(a, b, walkways=True)] for a in spots for b in spots]:
            gaps = np.linalg.norm(_sampled(world, walk)[:, None, :] - way[None, :, :], axis=2)
            assert gaps.min() >= PERSON_CLEAR_M - 0.05, (person.name, spots, gaps.min())


def test_a_drawn_chains_people_and_its_first_thing_keep_clear_of_every_way_before_measured_along_the_map():
    """The scene rule's clearances on 60 chains the sampler draws for LeKiwi in the four worlds (rtb/core/chains.py),
    measured here by points 5 cm apart and not by the rule's own segment geometry, along the map's way from the start,
    and from each goal, to the next Go's or Dock's (a place's spot, or the mat), up to the first task that names a
    thing: every person 1.5 m from each such way, at each spot of theirs and on their way between any two, and every
    place that thing may lie at 1 m from the start and from each way before it."""
    from rtb.core.chains import sample
    from rtb.core.layout import MAT
    from rtb.core.scene import THING_CLEAR_M, lies_at

    things = 0
    for chain in sample(60, seed=0, blocks=["go", "dock", "find", "pickup"], tasks=(1, 4)):
        case = load_case(chain)
        world = WorldMap.load(case.world)
        head, _, body = chain.partition(": ")
        spots, named = [head.partition("@")[2].partition("/")[0]], None
        for task in body.split(", "):
            block, _, name = task.partition(":")
            if block not in ("go", "dock"):
                named = name
                break
            spots.append(MAT if block == "dock" else Vocabulary.of(world).place(name, world)[2])
        legs = list(zip(spots, spots[1:]))
        if legs:
            _clear_of(world, [m for m in case.movers if m.kind != "object"], legs)
        if named is None:
            continue
        lying = [lies_at(world, s, o.offset) for o in case.objects if o.name == named for s in o.spots()]
        lying += [world.spot(s)[:2] for m in case.movers if m.name == named for s in m.spots()]
        way = np.concatenate([world.spot(spots[0])[None, :2]]
                             + [_sampled(world, [world.spot(a), *world.path_points(world.spot(a), b)]) for a, b in legs])
        assert lying and min(np.linalg.norm(way - p, axis=1).min() for p in lying) >= THING_CLEAR_M - 0.05, chain
        things += 1
    assert things > 20


# ------------------------------------------------------------------------------------------------ every case file
def _says(task: str, file: str, block: str) -> str:
    return f"{task}: say: the file has {file!r}, the block makes {block!r}"


def _paced(person: str, file_min_s, block_min_s) -> str:
    """The line `differences` gives of a Follow whose person walks at another pace than the vocabulary's: the block's
    check with `min_s` for that pace, and nothing else of it changed."""
    def check(min_s):
        return {"held_for": {"seconds": 5, "check": {"all": [
            {"follows": {"a": "robot", "b": person, "band": [0.3, 2.5], "share": 0.8, "min_s": min_s, "lost_s": 8}},
            {"at_rest": {"entity": person, "speed": 0.05}}, {"near": {"a": "robot", "b": person, "d": 2.5}},
            {"at_rest": {"entity": "robot", "speed": 0.1}}]}}}

    return f"task 1 (follow:{person}): success: the file has {check(file_min_s)!r}, the block makes {check(block_min_s)!r}"


PACED = "tempo: the same walk at another pace, and `min_s` scaled with it, so the check asks the same share of the walk"
_IN_A = {"held_for": {"seconds": 2, "check": {"inside": {"entity": "robot", "region": "meeting_a"}}}}
# Where a case file departs from what its blocks make, on purpose: each line `differences` gives of it, and why the
# file has it so. A departure not listed here fails the test below, and so does one listed that a file no longer makes.
DEPARTURES: dict[str, list[tuple[str, str]]] = {
    # The tempo cases: a Follow at another pace, a Go whose check forbids
    # touching the two who cross its way and whose reference waits for them, and two Finds of a thing that does not
    # stay put, which no vocabulary lists (a thing there lies at a spot).
    "h1-follow-b": [(_paced("occupant", 9, 16), PACED)],
    "h1-follow-c": [(_paced("occupant", 7.2, 16), PACED)],
    "h1-follow-d": [("task 1 (follow): no person 'hound' to follow in world house; its people: occupant",
                     "tempo: the one followed is a dog slower than LeKiwi, which no vocabulary's person is")],
    "h1-follow-e": [("task 1 (follow): no person 'hound' to follow in world house; its people: occupant", "as h1-follow-d's")],
    "s1-follow-b": [(_paced("walker", 17, 30), PACED)],
    "s1-follow-c": [(_paced("walker", 13.5, 30), PACED)],
    "o1-follow-b": [(_paced("walker", 24, 16), PACED)],
    "o1-follow-c": [(_paced("walker", 13.8, 16), PACED)],
    "o1-go-b": [
        (f"task 1 (go:meeting_a): success: the file has "
         f"{ {'all': [_IN_A, {'never': {'contact': {'a': 'robot', 'b': 'copier_hand'}}}, {'never': {'contact': {'a': 'robot', 'b': 'clerk'}}}]}!r}"
         f", the block makes {_IN_A!r}", "yielding is the task: one touch of either who crosses the way fails it"),
        ("task 1 (go:meeting_a): reference.clear_m: the file has 0.3, the block makes 0.15",
         "the reference is over a line once this far past the two who may touch, with room to spare"),
        ("task 1 (go:meeting_a): reference.crossings: the file has {'c_c': 'copier_hand', 'c_b': 'clerk'}, "
         "the block makes none", "where the two cross the way, and who"),
        ("task 1 (go:meeting_a): reference.hold_max_s: the file has 20, the block makes 4",
         "up to about 15 s pass between two crossings of a line: the reference waits them out"),
        ("task 1 (go:meeting_a): reference.kind: the file has 'crossing', the block makes 'route'",
         "it waits short of each line and goes over just after its person has, which a route does not"),
        ("task 1 (go:meeting_a): reference.wait_m: the file has 1.1, the block makes none",
         "a body that stops here is a near miss's half metre or more from whoever crosses"),
        ("task 1 (go:meeting_a): reference.z: the file has 1.0, the block makes 1.9",
         "a flyer at its cruise height passes over their heads and yields to no one: it flies below head height")],
    "o1-find-c": [("task 1 (find): no thing 'caller' in world office; its things: carton, red_box, red_cup",
                   "the one sought is a person who walks about, and a vocabulary's thing lies at a spot")],
    "d1-find-c": [("task 1 (find): no thing 'red_ball' in world depot; its things: blue_crate, green_tote, parts_box",
                   "the ball is set rolling when the robot comes up, and a vocabulary's thing lies where it is put")],
    "h1-go-b": [("task 1 (go:kitchen): reference.hold_max_s: the file has 40, the block makes 4",
                 "the guest waits in the kitchen's doorway, and the reference waits for them to go")],
    "h3-go-go-go": [(_says("task 3 (go:front_door)", "Go back to the front door.", "Go to the front door."),
                     "the robot started there: the sentence says it is the way back")],
    "h5-go-go-find-go-go": [(_says("task 5 (go:front_door)", "Go back to the front door.", "Go to the front door."),
                             "the robot started there")],
    "s2-go-go": [(_says("task 2 (go:bakery_door)", "Go back to the bakery's door.", "Go to the bakery's door."),
                  "the robot started there")],
    "s3-go-go-go": [(_says("task 3 (go:bakery_door)", "Go back to the bakery's door.", "Go to the bakery's door."),
                     "the robot started there")],
    "s5-go-go-find-go-go": [
        (_says("task 4 (go:bakery_door)", "Go back to the bakery's door.", "Go to the bakery's door."),
         "the robot started there"),
        (_says("task 5 (go:cafe_door)", "Go back to the cafe's door.", "Go to the cafe's door."),
         "the first task went there")],
    "o2-go-go": [(_says("task 2 (go:lobby)", "Go back to the lift lobby.", "Go to the lift lobby."),
                  "the robot started there")],
    "d2-go-go": [(_says("task 2 (go:workshop)", "Go back to the workshop.", "Go to the workshop."),
                  "the robot started there")],
    "h1-push": [(_says("task 1 (push:carton>front_door)", "Push the box to the front door, at the end of the entry hall.",
                       "Push the box to the front door."), "the sentence says where the door is: there is no map")],
    "d1-push": [(_says("task 1 (push:blue_crate>shutter)",
                       "Push the blue crate up to the roller shutter it stands in front of.",
                       "Push the blue crate to the south roller shutter."),
                 "the sentence names the shutter by the crate before it, and not by the compass")],
    "o1-push": [(_says("task 1 (push:carton>desk_front)", "Push the box to the reception desk.",
                       "Push the cardboard box to the reception desk."),
                 "it is the one box in the case, where a chain may put the office's red box beside it")],
    "h1-carry": [(_says("task 1 (carry:red_cup>kitchen)",
                        "Bring the red cup from the living-room floor to the kitchen and put it down on the floor there.",
                        "Bring the red cup to the kitchen and put it down there."),
                  "the sentence says where the cup is, so no search is needed, and that it goes on the floor")],
    "o1-carry": [(_says("task 1 (carry:red_cup>kitchen)",
                        "Take the red cup on the floor ahead of you to the kitchen and put it down on the floor there.",
                        "Bring the red cup to the kitchen and put it down there."), "as h1-carry's")],
    "s1-carry": [(_says("task 1 (carry:packet>blue_door)",
                        "Take the small yellow packet from the black door's step to the blue door's step and put it "
                        "down there.", "Bring the small yellow packet to the blue door's step and put it down there."),
                  "as h1-carry's")],
    "d1-carry": [(_says("task 1 (carry:parts_box>charging)",
                        "Bring the small red box on the floor ahead of you to the charging room, and put it down on "
                        "the floor there.", "Bring the small red box to the charging room and put it down there."),
                  "as h1-carry's")],
}
# The case files no block makes: an Inspect asks a question, and one sentence in parts is one task
NO_BLOCK = {**{f"{w}1-inspect": "task 1 (inspect): no block of that name" for w in "hosd"},
            "h3-go-go-go-b": "task 1: one sentence in 3 parts (go-go-go) is no block's"}


def test_every_case_file_is_what_its_blocks_make_of_its_worlds_vocabulary_but_for_the_departures_listed():
    """The eight blocks and the four worlds' vocabularies, held to all the case files written out by hand: each task's
    sentence, category, check, reference, `needs_sight` and a Cover's standing text are the block's, to the key. A case
    at a station is held to the station's three blocks (rtb/core/station_blocks.py)."""
    files = sorted(p for p in CASES.glob("*.yaml") if p.stem not in ("shipped", "versus"))
    assert len(files) >= 55 and set(DEPARTURES) | set(NO_BLOCK) <= {p.stem for p in files}
    for path in files:
        expected = [NO_BLOCK[path.stem]] if path.stem in NO_BLOCK else [line for line, _ in DEPARTURES.get(path.stem, [])]
        assert differences(path) == expected, path.stem


def test_no_worlds_word_for_a_thing_fits_another_of_its_things_too():
    """A chain may name any of its world's things, and the agent has their names alone to tell them apart. The office's
    Push was told of "the box" beside a Find of "the red box": which is a box too. A name fits another thing where all
    its words are in that thing's."""
    said = {}
    for world in ("house", "office", "street", "depot"):
        things = Vocabulary.of(WorldMap.load(world)).things
        said[world] = {name: set(thing.say.split()) - {"the", "a", "an"} for name, thing in things.items()}
        assert len(things) == 3
        for a, b in itertools.permutations(things, 2):
            assert not said[world][a] <= said[world][b], (world, things[a].say, things[b].say)
    legs = load_case("office@lobby/0: push:carton>kitchen, find:red_box").legs()
    assert [leg.say for leg in legs] == ["Push the cardboard box to the kitchen.", "Find the red box and stop next to it."]


# ------------------------------------------------------------------------------------------------ Cover, Push, Carry, Follow
def _as_written(case, written, but=()) -> None:
    """The chain's one task is the file's, but for the fields in `but`."""
    for key in {"say", "category", "success", "reference", "needs_sight"} - set(but):
        assert getattr(case, key) == getattr(written, key), key


def _to_box(world: WorldMap, people, region: str) -> float:
    """How near any of the people's spots is to a region's box."""
    box = world.region(region)
    lo, hi = np.array(box.min[:2]), np.array(box.max[:2])
    return min(float(np.linalg.norm(np.maximum(0, np.maximum(lo - world.spot(s)[:2], world.spot(s)[:2] - hi))))
               for person in people for s in person.spots())


def test_a_cover_is_the_files_and_nobody_is_within_reach_of_its_floor():
    """`cover:kitchen_floor` from the dining room is cases/h1-cover.yaml: its sentence, check, reference and the text on
    strip widths. Nobody is put within `PERSON_CLEAR_M` of the floor or of the way to where the sweep starts; as a
    later task, between a Go and a Dock, the same holds."""
    world = WorldMap.load("house")
    case, written = load_case("house@dining/55.6: cover:kitchen_floor"), load_case(CASES / "h1-cover.yaml")
    _as_written(case, written)
    assert case.brief.text == written.brief.text and case.brief.directions == "" and case.limit_s == 540
    assert case.movers and _to_box(world, case.movers, "kitchen_floor") >= PERSON_CLEAR_M
    _clear_of(world, case.movers, [("dining", "kitchen_w")])
    chain = load_case("house@hall/0: go:kitchen, cover:kitchen_floor, dock")
    assert chain.category == ["go", "cover", "dock"] and chain.tasks[1].brief.text == written.brief.text
    assert chain.movers and _to_box(world, chain.movers, "kitchen_floor") >= PERSON_CLEAR_M
    _clear_of(world, chain.movers, [("hall", "kitchen"), ("kitchen", "kitchen_w"), ("kitchen_w", "mat")])
    with pytest.raises(ValueError, match=r"task 1 \(cover:attic\): no area 'attic' in world house; its areas: kitchen_floor"):
        load_case("house@dining/0: cover:attic")


def test_a_push_is_the_files_but_for_its_sentence_and_moves_its_thing():
    world = WorldMap.load("house")
    case, written = load_case("house@living_w/180: push:carton>front_door"), load_case(CASES / "h1-push.yaml")
    _as_written(case, written, but=["say"])
    assert case.say == "Push the box to the front door." and case.limit_s == 240
    assert [(o.spots(), o.model_dump(exclude={"at"})) for o in case.objects] == [
        (o.spots(), o.model_dump(exclude={"at"})) for o in written.objects]
    _clear_of(world, case.movers, [("living_w", "hall"), ("hall", "front_door")])
    with pytest.raises(ValueError, match=r"task 2 \(find:carton\): carton was moved by task 1 \(push:carton>front_door\)"):
        load_case("house@living_w/180: push:carton>front_door, find:carton")
    with pytest.raises(ValueError, match=r"task 1 \(push:red_toy>front_door\): red_toy is a mover"):
        load_case("house@living_w/180: push:red_toy>front_door")


def test_a_carry_is_the_files_but_for_its_sentence_and_names_the_rooms_its_way_passes():
    """`carry:red_cup>kitchen` is cases/h1-carry.yaml: picked up in the living room, carried through the dining room and
    set down in the kitchen's drop place, lifted in any of the three rooms. A place with no `drop` takes no Carry."""
    world = WorldMap.load("house")
    case, written = load_case("house@living_e/180: carry:red_cup>kitchen"), load_case(CASES / "h1-carry.yaml")
    _as_written(case, written, but=["say"])
    assert case.say == "Bring the red cup to the kitchen and put it down there." and case.limit_s == 300
    assert [(o.spots(), o.model_dump(exclude={"at"})) for o in case.objects] == [
        (o.spots(), o.model_dump(exclude={"at"})) for o in written.objects]
    drop = _sampled(world, [world.spot("dining_n"), world.region("kitchen_drop").center()])
    _clear_of(world, case.movers, [("living_e", "living"), ("living_e", "dining_n")], also=[drop])
    with pytest.raises(ValueError, match=r"task 1 \(carry:red_cup>study\): place 'study' in world house has no `drop`"):
        load_case("house@living_e/180: carry:red_cup>study")
    with pytest.raises(ValueError, match=r"task 2 \(pickup:red_cup\): red_cup was moved by task 1 \(carry:red_cup>kitchen\)"):
        load_case("house@living_e/180: carry:red_cup>kitchen, pickup:red_cup")


def test_a_follow_is_the_files_and_its_person_is_in_the_scene_once_with_everyone_else_off_every_walk():
    """`follow:occupant` is cases/h1-follow.yaml, and the person followed is the vocabulary's, as the file has them.
    The others keep off the way to where the person waits and off both walks the seed may pick. The depot's picker is
    one of its cast too, and is in the scene once: as the person followed."""
    world = WorldMap.load("house")
    case, written = load_case("house@front_door/90: follow:occupant"), load_case(CASES / "h1-follow.yaml")
    _as_written(case, written)
    assert case.movers[0] == written.movers[0] and case.movers[0].name == "occupant" and case.limit_s == 300
    walks = [_sampled(world, [world.spot(n) for a, b in zip(walk, walk[1:]) for n in world.route(a, b, walkways=True)])
             for walk in (["hall_n", "corr_bed", "study"], ["hall_n", "corr_bed", "kitchen"])]
    assert len(case.movers) > 1
    _clear_of(world, case.movers[1:], [("front_door", "hall_n")], also=walks)
    depot, written = load_case("depot@a1_w/0: follow:stocker"), load_case(CASES / "d1-follow.yaml")
    _as_written(depot, written)
    assert [m for m in depot.movers if m.name == "stocker"] == [written.movers[0]] and len(depot.movers) > 1
    with pytest.raises(ValueError, match=r"task 1 \(follow:nobody\): no person 'nobody' to follow in world house; its "
                                         r"people: occupant"):
        load_case("house@front_door/90: follow:nobody")


@pytest.mark.parametrize("chain, first, then", [
    # the walk's end on one of the seed's two branches, which the robot's own way to the person never nears
    ("front_door/90: follow:occupant", "study", "living_e"),
    # and on the other branch
    ("front_door/90: follow:occupant", "kitchen", "living_e"),
    # on the way from the pick to the drop, and off the way to the pick
    ("living_e/180: carry:red_cup>kitchen", "dining", "bedroom"),
    # where the box is pushed to
    ("living_w/180: push:carton>front_door", "front_door", "bedroom"),
    # on the floor to go over, and not on the way to where the sweep starts
    ("dining/55.6: cover:kitchen_floor", "k_walk_s", "bedroom"),
])
def test_a_person_whose_first_haunt_is_on_a_tasks_way_takes_their_next(tmp_path, chain, first, then):
    """The house with a cast of two: a sitter with two haunts, and the house's person to follow as a character too.
    Each task's own kind of way refuses the sitter's first haunt. The person followed is in the scene once, as that
    person, and elsewhere as the character they also are."""
    words = _yaml(REPO / "worlds" / "house.yaml")
    words["vocabulary"]["cast"] = {"sitter": {"speed": 0.8, "haunts": [[first], [then]]},
                                   "occupant": {"speed": 0.8, "haunts": [["bed_foot"]]}}
    case = load_case(f"{_file(tmp_path, words, 'house.yaml')}@{chain}")
    follows = "follow" in chain
    assert [(m.name, m.spots()[0]) for m in case.movers] == [("occupant", "hall_n" if follows else "bed_foot"),
                                                             ("sitter", then)][::1 if follows else -1]


# ------------------------------------------------------------------------------------------------ the way to a thing
def test_the_reference_stops_short_of_a_thing_where_the_map_says(tmp_path):
    """A Find's reference on the fake plant, the ball in the bedroom at (3, 4): its way is the hall's spot, the
    corridor's at (3, 0) and then straight up, and the last point it heads for is `approach_m`, 0.4 m, short of the
    ball: (3, 3.6). (The fake plant has no camera, so the Find itself is not met; the way is what `way_to_thing`
    owns, for the reference, the scene rule and the estimate alike.)"""
    import json

    data = {"id": "f06", "engine": "fake", "world": FLAT, "robot": {"name": "point", "spawn": "hall"},
            "tasks": [{"find": "red_ball", "at": ["bedroom"], "limit_s": 40}], "seeds": {"dev": [0]}}
    plant = KinematicPlant()
    r = run_episode(plant, load_case(_file(tmp_path, data)), 0, Reference(), out_dir=tmp_path / "run")
    assert not r["success"] and plant.truth().pos["red_ball"][:2] == pytest.approx([3.0, 4.0])
    sent = [json.loads(line)["cmd"]
            for line in (tmp_path / "run" / "world" / "commands.jsonl").read_text().splitlines()]
    heads_for = [(c["x"], c["y"]) for c in sent if c["verb"] == "move_to_point"]
    assert list(dict.fromkeys(heads_for)) == [(0.0, 0.0), (3.0, 0.0), pytest.approx((3.0, 3.6))]


# ------------------------------------------------------------------------------------------------ a thing beside its spot
@pytest.mark.parametrize("case_id, heads", [("d1-carry", (0, 1)), ("o1-carry", (-1, 0))])
def test_the_plan_aims_at_where_a_thing_lies_beside_its_spot_as_the_reference_does(case_id, heads):
    """The depot's box lies 1.6 m north of `ax_w1`, where the robot starts, and the office's cup 1 m east of `op_mid`
    (their files' `offset`). The planned way of each file's own reference comes in to where the thing lies, on the
    side its pick faces from, and stands `stand_m` short of it; and the box, 1.6 m from the start and not on it,
    keeps its place."""
    data = _yaml(CASES / f"{case_id}.yaml")
    world = WorldMap.load(data["world"])
    thing = data["objects"][0]
    lies = world.spot(thing["at"])[:2] + thing["offset"]
    made = plan(world, world.spot(data["robot"]["spawn"])[:2], [{"reference": data["reference"]}],
                {thing["name"]: [thing["at"]]}, offsets={thing["name"]: thing["offset"]})
    assert made.places == {thing["name"]: [thing["at"]]} and np.allclose(made.lies, [lies])
    (way,) = made.ways[0]
    nearest = way[np.argmin(np.linalg.norm(way - lies, axis=1))]
    assert lies - nearest == pytest.approx(np.array(heads) * data["reference"]["stand_m"])


def test_a_pickup_of_the_depots_box_from_where_its_carry_starts_is_composed():
    """cases/d1-carry.yaml's layout: the robot at `ax_w1`, the box at the same spot's place, 1.6 m north by its offset."""
    case = load_case("depot@ax_w1/90: pickup:parts_box")
    written = load_case(CASES / "d1-carry.yaml")
    assert [(o.name, o.spots(), o.offset) for o in case.objects] == [(o.name, o.spots(), o.offset) for o in written.objects]
    assert case.reference["steps"] == written.reference["steps"][:1]


# ------------------------------------------------------------------------------------------------ a file against its blocks
def differences(case_file: Path) -> list[str]:
    """Where a case file's tasks differ from what its blocks make of the same names, each difference as a line: the
    task, what differs (`say`, `category`, `success`, `needs_sight`, a key of `reference`, `limit_from_reference` as
    it is in force for the task: its own, else the case's), what the file has and what the block makes, and
    `brief.text`, which a Cover's block gives. The names are read from the file's own checks, and a thing's places
    from the file's scene. A Find's reference `goal` is not compared: it only names a spot for the cheaters, which
    each file chose by hand. A task no block makes (a category with none yet, one sentence in parts) is a line too."""
    data = yaml.safe_load(Path(case_file).read_text(encoding="utf-8"))
    world = WorldMap.load(data["world"])
    data = expand(data, world)
    station = station_at(world, (data.get("robot") or {}).get("spawn"))  # a case at a station: its blocks are its
    vocabulary = Vocabulary.of(world)
    given = {o["name"]: [o["at"]] if isinstance(o["at"], str) else o["at"] for o in data.get("objects") or []}
    given |= {m["name"]: [m["start"]] if isinstance(m["start"], str) else m["start"]
              for m in data.get("movers") or [] if m.get("kind") == "object"}
    parts = data.get("category") or []
    out = []
    for i, task in enumerate(data.get("tasks") or [{**data, "category": parts[0] if len(parts) == 1 else parts}], 1):
        category = task["category"]
        if isinstance(category, list):
            out.append(f"task {i}: one sentence in {len(category)} parts ({'-'.join(category)}) is no block's")
            continue
        if category not in (BLOCKS if station is None else STATION_BLOCKS):
            out.append(f"task {i} ({category}): no block of that name")
            continue
        try:
            if station is not None:
                names = _station_names_in(category, task)
                block = STATION_BLOCKS[category]
                draft = block.make(*station, names)
            else:
                names = _names_in(category, task, vocabulary)
                block = BLOCKS[category]
                draft = block.make(vocabulary, world, names)
                if draft.things and draft.things[0] in given:
                    draft = block.make(vocabulary, world, names, at=given[draft.things[0]])
        except ValueError as e:
            out.append(f"task {i} ({category}): {e}")
            continue
        label = f"task {i} ({category}{':' + '>'.join(names) if names else ''})"
        for key in ("say", "category", "success", "needs_sight"):
            theirs, mine = task.get(key, False), draft.task.get(key, False)
            if theirs != mine:
                out.append(f"{label}: {key}: the file has {theirs!r}, the block makes {mine!r}")
        theirs, mine = ((t.get("brief") or {}).get("text", "") for t in (task, draft.task))
        if theirs != mine:
            out.append(f"{label}: brief.text: the file has {theirs!r}, the block makes {mine!r}")
        theirs = (task.get("limit_from_reference") if data.get("tasks") else None) or data.get("limit_from_reference")
        if theirs != block.limit_from:
            out.append(f"{label}: limit_from_reference: the file has {theirs!r}, the block makes {block.limit_from!r}")
        theirs, mine = task.get("reference") or {}, draft.task["reference"]
        for key in sorted(set(theirs) | set(mine)):
            if theirs.get(key) != mine.get(key) and not (key == "goal" and "goal_mover" in mine):
                has, makes = (repr(r[key]) if key in r else "none" for r in (theirs, mine))
                out.append(f"{label}: reference.{key}: the file has {has}, the block makes {makes}")
    return out


def _station_names_in(block: str, task: dict) -> tuple[str, ...]:
    """The names a file's task at a station would give its block, read from its success check: a Find's thing by
    `in_view`, a Pickup's by `held`, a Place's by its `inside`, into the tray."""
    leaf, field = {"find": ("in_view", "entity"), "pickup": ("held", "entity"), "place": ("inside", "entity")}[block]
    args = leaf_args(task.get("success") or {}, leaf)
    if not args or field not in args[0]:
        raise ValueError(f"its success check has no `{leaf}` to name its {field} by")
    return (args[0][field], TRAY) if block == "place" else (args[0][field],)


def _names_in(block: str, task: dict, vocabulary: Vocabulary) -> tuple[str, ...]:
    """The names a file's task would give its block, read from its success check: a place by the region of its first
    `inside` (of the vocabulary's places with that region, the one whose spot the reference goes to; for a Carry, one
    with a `drop`), a Cover's area by the region of its `covered`, a Find's thing by `near`, a Pickup's by `held`, a
    Push's and a Carry's by that `inside`, a Follow's person by `follows`."""
    success, reference = task.get("success") or {}, task.get("reference") or {}

    def arg(leaf: str, field: str) -> str:
        args = leaf_args(success, leaf)
        if not args or field not in args[0]:
            raise ValueError(f"its success check has no `{leaf}` to name its {field} by")
        return args[0][field]

    def place() -> str:
        region = arg("inside", "region")
        places = [k for k, p in vocabulary.places.items()
                  if (p.region or k) == region and (block != "carry" or p.drop is not None)]
        return next((k for k in places if (vocabulary.places[k].spot or k) == reference.get("goal")), (places or [region])[0])

    if block == "go":
        return (place(),)
    if block == "find":
        return (arg("near", "b"),)
    if block == "pickup":
        return (arg("held", "entity"),)
    if block == "cover":
        region = arg("covered", "region")
        return (next((k for k, a in vocabulary.areas.items() if (a.region or k) == region), region),)
    if block in ("push", "carry"):
        return (arg("inside", "entity"), place())
    if block == "follow":
        return (arg("follows", "b"),)
    return ()


def test_a_block_gives_its_tasks_limit_the_form_its_hand_written_files_set_and_a_chain_mixes_them(tmp_path):
    """The limit from the reference's time is the block's: 4 times and 90 s at least for a Go, a Find and a Dock (as
    cases/h1-go.yaml), 2.5 times and 120 s for a Cover (h1-cover), 3 times and 120 s for a Push (h1-push), 3 times and
    180 s for a Carry (h1-carry) and for a Pickup, which is a Carry's first step, and twice and 120 s for a Follow
    (h1-follow). In a chain each task has its block's; a case that gives a form itself gives it to every task. With a
    reference time of 20 s recorded for a Pickup the agent has 180 s, where the Go's form would give 90."""
    files = {"go": "h1-go", "find": "h1-find", "dock": "h1-dock", "cover": "h1-cover", "push": "h1-push",
             "carry": "h1-carry", "pickup": "h1-carry", "place": "h1-carry", "follow": "h1-follow"}
    forms = {block: load_case(CASES / f"{name}.yaml").limit_from_reference for block, name in files.items()}
    assert forms["cover"].times == 2.5 and forms["carry"].floor_s == 180 and forms["go"].floor_s == 90
    chains = {"go": "house@hall/0: go:kitchen", "find": "house@hall/0: find:red_toy", "dock": "house@hall/0: dock",
              "cover": "house@dining/55.6: cover:kitchen_floor", "push": "house@living_w/180: push:carton>front_door",
              "carry": "house@living_e/180: carry:red_cup>kitchen", "pickup": "house@living_e/180: pickup:red_cup",
              "place": "house@living_e/180: place:red_cup>kitchen", "follow": "house@front_door/90: follow:occupant"}
    assert set(chains) == set(BLOCKS)
    for block, text in chains.items():
        assert load_case(text).limit_from_reference == forms[block], block
    mixed = load_case("house@hall/0: go:kitchen, cover:kitchen_floor, dock")
    assert mixed.limit_from_reference == forms["go"]
    assert [t.limit_from_reference for t in mixed.tasks] == [None, forms["cover"], None]
    own = {"id": "f30", "world": "house", "robot": {"name": "lekiwi", "spawn": "hall"},
           "limit_from_reference": {"times": 5, "floor_s": 60}, "tasks": ["go:kitchen", "cover:kitchen_floor"]}
    given = load_case(_file(tmp_path, own))
    assert given.limit_from_reference.times == 5 and [t.limit_from_reference for t in given.tasks] == [None, None]
    # the form in use: `limits` with a recorded time (none is recorded for these ids, so the times are planted)
    from rtb.core import case as case_module

    def limits(case, monkey_times):
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(case_module, "task_times",
                          lambda case: dict.fromkeys(case.seeds.dev + case.seeds.test, monkey_times))
            return case.limits()

    assert limits(load_case(chains["pickup"]), [20.0]) == [180.0]  # 3 x 20 is under the arm's floor
    assert limits(load_case(chains["pickup"]), [70.0]) == [210.0]
    assert limits(mixed, [20.0, 100.0, 30.0]) == [90.0, 250.0, 120.0]  # 4 x 20 under 90; 2.5 x 100; 4 x 30
    # a limit worked out, or set by hand, is each task's own: no form is laid over it again
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(case_module, "task_times",
                      lambda case: dict.fromkeys(case.seeds.dev + case.seeds.test, [20.0, 100.0, 30.0]))
        timed = mixed.timed()
    assert [t.limit_s for t in timed.tasks] == [90.0, 250.0, 120.0]
    assert limits(timed, [50.0, 200.0, 50.0]) == [90.0, 250.0, 120.0]
    assert limits(mixed.model_copy(update={"limit_s": 50}), [20.0, 100.0, 30.0]) == [50.0, 50.0, 50.0]
    # and the shipped Pickup, whose recorded reference takes under a minute: the arm's floor, not the Go's 90 s
    assert load_case(CASES / "h1-pickup.yaml").limits() == [180.0]


# ------------------------------------------------------------------------------------------------ a chain's id and its text
def test_a_chains_id_is_one_for_a_case_however_it_is_written_and_two_for_two_cases(tmp_path):
    tidy = "house@hall/0: go:kitchen, find:red_toy, dock"
    assert re.fullmatch(r"h3-go-find-dock~[0-9a-f]{6}", chain_id(tidy))
    for same in [" house @ hall :go : kitchen,find:red_toy ,dock", "house@hall/-0: go:kitchen, find:red_toy, dock",
                 "house@hall/360: go:kitchen, find:red_toy, dock", "house@hall/0.0: go:kitchen, find:red_toy, dock",
                 "worlds/house.yaml@hall: go:kitchen, find:red_toy, dock",
                 f"{REPO / 'worlds' / 'house.yaml'}@hall/-360: go:kitchen, find:red_toy, dock"]:
        assert chain_id(same) == chain_id(tidy), same
    assert load_case("house@hall/360: go:kitchen") == load_case("house@hall/-0: go:kitchen") == load_case("house@hall: go:kitchen")
    assert load_case("house@hall/270: go:kitchen").robot.yaw == pytest.approx(-np.pi / 2)
    others = ["house@hall/90: go:kitchen, find:red_toy, dock", "house@hall/90.0000001: go:kitchen, find:red_toy, dock",
              "house@dining/0: go:kitchen, find:red_toy, dock", "house@hall/0: go:study, find:red_toy, dock",
              "office@hall/0: go:kitchen, find:red_toy, dock", "house@hall/0: go:kitchen, find:red_toy",
              f"{FLAT}@hall/0: go:kitchen, find:red_toy, dock"]
    assert len({chain_id(t) for t in [tidy, *others]}) == 8
    # a map that is no shipped world's has its own id though its file has a shipped world's name
    other_house = _file(tmp_path, _yaml(REPO / "worlds" / "house.yaml"), "house.yaml")
    assert chain_id(f"{other_house}@hall/0: go:kitchen, find:red_toy, dock") != chain_id(tidy)
    assert chain_id("office@lobby/180: go:meeting_b, go:lobby").startswith("o2-go-go~")
    assert chain_id("house@living_w/180: push:carton>front_door").startswith("h1-push~")
    assert parse("house@living_w/180: push:carton > front_door")["tasks"] == ["push:carton>front_door"]
    # however many tasks, an id is short enough to be a file's name (255 bytes), and still says how many they are
    long = chain_id("house@hall/0: " + ", ".join(["go:kitchen", "find:red_toy", "go:study", "dock"] * 30))
    assert re.fullmatch(r"h120-go-find-go-dock(-[a-z]+)*-and\d+~[0-9a-f]{6}", long) and len(long) <= 80
    longer = chain_id("house@hall/0: " + ", ".join(["go:kitchen", "find:red_toy", "go:study", "dock"] * 30 + ["go:hall"]))
    assert longer != long and len(longer) <= 80


def test_a_worlds_path_may_have_an_at_sign_in_it(tmp_path):
    (tmp_path / "me@host").mkdir()
    world = tmp_path / "me@host" / "flat.yaml"
    world.write_text((FIX / "flat.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    case = load_case(f"{world}@hall/90: go:kitchen")
    assert case.world == str(world) and case.robot.spawn == "hall" and case.say == "Go to the kitchen."


def test_a_case_files_id_has_no_tilde_so_a_chains_id_is_no_files(tmp_path):
    data = {**_yaml(FIX / "f02.yaml"), "id": "h1-go~9ae32e"}
    with pytest.raises(ValueError, match=r"case h1-go~9ae32e: a case file's `id` has no `~`"):
        load_case(_file(tmp_path, data))
    with pytest.raises(ValueError, match=r"case f1~x: a case file's `id` has no `~`"):
        load_case(_file(tmp_path, {**F02_SHORT, "id": "f1~x"}))


@pytest.mark.parametrize("text, why", [
    ("mars@hall/0: go:kitchen", r"chain 'mars@hall/0: go:kitchen': no world 'mars'; the worlds are city, depot, house, "
                                r"office, street, or the path of a map's file"),
    ("no/such/map.yaml@hall: go:kitchen", r"no world 'no/such/map.yaml'; the worlds are city, depot, house"),
    ("house@attic: go:kitchen", r"its robot's `spawn`, 'attic', names no spot of world house a robot can start at; the "
                                r"spots are bathroom, bedroom, corr_bath, .*, study$"),
    # a walkway's spot is a person's and no robot's; a place is named by its spot
    ("house@k_counter: go:study", r"its robot's `spawn`, 'k_counter', names no spot of world house a robot can start at"),
    ("street@bus_stop: go:cafe_door", r"its robot's `spawn`, 'bus_stop', names no spot .* \(bus_stop is a place, and "
                                      r"its spot is n_bus\); the spots are"),
])
def test_a_chain_of_no_world_or_no_start_is_refused_with_the_worlds_and_the_spots_there_are(text, why):
    with pytest.raises(ValueError, match=why):
        load_case(text)


# ------------------------------------------------------------------------------------------------ a Go names a place
@pytest.mark.parametrize("text", ["office@lobby: go:printer", "house@hall: go:kitchen_drop", "house@hall: go:takeoff",
                                  "house@hall: go:mat", "house@hall: go:kitchen_floor", "depot@a1: go:sign"])
def test_a_go_names_a_place_of_the_vocabulary_and_no_other_region_of_the_map(text):
    """Each of these is a region of its map with no entry in `places`: one the seed moves (the office's printer), one a
    check alone names (a drop, the take-off pad, the mat, a Cover's floor, the depot's sign)."""
    world, name = text.split("@")[0], text.rsplit(":", 1)[1]
    assert name in WorldMap.load(world).regions and name not in _yaml(REPO / "worlds" / f"{world}.yaml")["vocabulary"]["places"]
    with pytest.raises(ValueError, match=rf"task 1 \(go:{name}\): no place '{name}' in world {world}; its places: .* "
                                         rf"\(a place is an entry of `places` in the world's `vocabulary`\)"):
        load_case(text)


# ------------------------------------------------------------------------------------------------ the vocabulary
@pytest.mark.parametrize("change, unknown", [
    (lambda v: v["places"].update(attic={"say": "the attic"}), "region attic, spot attic"),
    (lambda v: v["places"]["kitchen"].update(spot="stove"), "spot stove"),
    (lambda v: v["places"]["kitchen"].update(drop={"region": "counter", "via": "living", "face": 90}), "region counter"),
    (lambda v: v["things"]["red_ball"].update(at=["living", "loft"]), "spot loft"),
    (lambda v: v["things"]["red_cup"].update(at={"bedroom": {"via": "landing", "face": 90}}), "spot landing"),
    (lambda v: v["things"]["red_cup"]["object"].update(offset={"bedroom": [0, 1], "cellar": [0, 0]}), "spot cellar"),
    (lambda v: v.update(areas={"yard": {"say": "the yard", "via": "hall"}}), "region yard"),
    (lambda v: v.update(areas={"hall": {"say": "the hall's floor", "via": "porch"}}), "spot porch"),
    (lambda v: v["cast"]["cat"].update(haunts=[["kitchen"], ["roof"]]), "spot roof"),
    (lambda v: v["people"]["walker"]["mover"].update(start="gate"), "spot gate"),
    (lambda v: v["people"]["walker"]["mover"].update(schedule=[[0, ["bedroom", "shed"]]]), "spot shed"),
    (lambda v: v["people"]["walker"]["reference"].update(goal="pond"), "spot pond"),
])
def test_a_vocabulary_that_names_a_spot_or_a_region_its_map_lacks_is_refused(tmp_path, change, unknown):
    flat = _yaml(FIX / "flat.yaml")
    flat["vocabulary"]["people"] = {"walker": {
        "say": "Follow the person in the corridor.", "reference": {"goal": "bedroom", "standoff_m": 1.2},
        "mover": {"kind": "person", "start": "corridor", "speed": 0.5, "schedule": [[0, "bedroom"]]}}}
    assert load_case(f"{_file(tmp_path, flat, 'flat.yaml')}@hall: go:kitchen").say == "Go to the kitchen."
    change(flat["vocabulary"])
    with pytest.raises(ValueError, match=rf"world flat: vocabulary names unknown {unknown}$"):
        load_case(f"{_file(tmp_path, flat, 'flat.yaml')}@hall: go:kitchen")


def test_a_thing_says_what_can_be_done_with_it_and_a_block_refuses_one_that_does_not():
    """In the four worlds a Find names the thing a `*1-find` file finds and a Push the box a `*1-push` file pushes, and
    no other: the house's carton gives nothing of a Find, nor its cup, and the cup is no thing to push. A thing gives
    both of a Find's distances or neither."""
    finds = {"house": "red_toy", "office": "red_box", "street": "parcel", "depot": "green_tote"}
    pushes = {"house": "carton", "office": "carton", "street": "carton", "depot": "blue_crate"}
    for name in finds:
        world = WorldMap.load(name)
        things = Vocabulary.of(world).things
        assert [k for k, t in things.items() if t.near_m is not None and t.approach_m is not None] == [finds[name]]
        assert [k for k, t in things.items() if t.push] == [pushes[name]]
        file = _yaml(CASES / f"{name[0]}1-find.yaml")
        assert things[finds[name]].near_m == leaf_args(file["success"], "near")[0]["d"]
        assert things[finds[name]].approach_m == file["reference"]["approach_m"]
        assert _yaml(CASES / f"{name[0]}1-push.yaml")["reference"]["object"] == pushes[name]
    with pytest.raises(ValueError, match=r"task 1 \(find:carton\): nothing says how carton is found: .* those of world "
                                         r"house that do: red_toy$"):
        load_case("house@front_door/0: find:carton")
    with pytest.raises(ValueError, match=r"task 1 \(push:red_cup>kitchen\): nothing says red_cup can be pushed: .* "
                                         r"those of world house that do: carton$"):
        load_case("house@hall/0: push:red_cup>kitchen")
    flat = _yaml(FIX / "flat.yaml")
    del flat["vocabulary"]["things"]["red_ball"]["approach_m"]
    with pytest.raises(ValueError, match="a thing a Find can name gives `near_m` and `approach_m`"):
        Vocabulary.model_validate(flat["vocabulary"])


# ------------------------------------------------------------------------------------------------ the scene rule, measured
def _flat(tmp_path, spots=None, edges=(), walkways=(), regions=None, **words) -> Path:
    """The flat (tests/fixtures/flat.yaml: hall (0, 0), corridor (3, 0), living (6, 0), kitchen (6, 4), bedroom (3, 4),
    joined hall, corridor, living, kitchen and corridor, bedroom) with more spots, edges, walkways and regions, and
    `words` in place of its vocabulary's sections of those names."""
    flat = _yaml(FIX / "flat.yaml")
    flat["spots"] |= spots or {}
    flat["edges"] += [list(e) for e in edges]
    flat["walkways"] = [list(e) for e in walkways]
    flat["regions"] |= regions or {}
    flat["vocabulary"] |= words
    return _file(tmp_path, flat, "flat.yaml")


def _composed(tmp_path, world: Path, spawn: str, tasks: list) -> dict[str, list[str]]:
    """Where a short form on `world` has everyone and everything: each mover's and each object's spots, by name."""
    case = load_case(_file(tmp_path, {"id": "f20", "world": str(world), "robot": {"name": "lekiwi", "spawn": spawn},
                                      "tasks": tasks}))
    return {m.name: m.spots() for m in case.movers} | {o.name: o.spots() for o in case.objects}


def test_a_person_keeps_a_metre_and_a_half_from_a_way_and_a_thing_a_metre(tmp_path):
    """The way from the hall to the kitchen runs along y = 0 to (6, 0) and then north. A stool 1.2 m north of it is too
    near for a person and one 1.6 m south is not; the ball's place 0.8 m north of it is dropped and the one 1.1 m
    south is kept."""
    world = _flat(tmp_path, spots={"stool_near": [4.5, 1.2], "stool_far": [4.5, -1.6], "ball_near": [1.5, 0.8],
                                   "ball_far": [1.5, -1.1], "seat": [9, 9]},
                  edges=[("corridor", "ball_near"), ("corridor", "ball_far")],
                  walkways=[("stool_near", "seat"), ("stool_far", "seat")],
                  cast={"sitter": {"speed": 0.8, "haunts": [["stool_near"], ["stool_far"]]}})
    there = _composed(tmp_path, world, "hall", ["go:kitchen", {"find": "red_ball", "at": ["ball_near", "ball_far"]}])
    assert there == {"sitter": ["stool_far"], "red_ball": ["ball_far"]}


def test_a_thing_is_not_put_within_a_metre_of_where_the_robot_starts(tmp_path):
    """The robot starts in the bedroom, (3, 4); the ball's first place is 0.78 m from it, (3.6, 4.5)."""
    world = _flat(tmp_path, spots={"by_bed": [3.6, 4.5]}, edges=[("bedroom", "by_bed")], cast={})
    assert _composed(tmp_path, world, "bedroom", [{"find": "red_ball", "at": ["by_bed", "living"]}]) == {"red_ball": ["living"]}


def test_a_person_keeps_off_a_finds_way_and_off_the_thing_it_goes_to(tmp_path):
    """The ball lies in the bedroom, (3, 4), and the Find's way goes hall, corridor (3, 0), and north to 0.4 m short of
    it, (3, 3.6). A chair at (4.2, 2) is 1.2 m east of that last leg and 2 m from the leg before it. A perch at
    (3, 5.3) is 1.7 m beyond the way's end, but 1.3 m from the ball. Nobody is put on either."""
    world = _flat(tmp_path, spots={"chair": [4.2, 2.0], "perch": [3.0, 5.3], "seat": [9, 9]},
                  walkways=[("chair", "seat"), ("perch", "seat")],
                  cast={"reader": {"speed": 0.8, "haunts": [["chair"], ["living"]]},
                        "bird": {"kind": "pet", "speed": 0.5, "haunts": [["perch"], ["kitchen"]]}})
    there = _composed(tmp_path, world, "hall", [{"find": "red_ball", "at": ["bedroom"]}])
    assert there == {"reader": ["living"], "bird": ["kitchen"], "red_ball": ["bedroom"]}


@pytest.mark.parametrize("cast, there", [
    # one who stands in the bedroom, then one whose first haunt wanders through it
    ({"a": [["bedroom"]], "b": [["bedroom", "kitchen"], ["living"]]}, {"a": ["bedroom"], "b": ["living"]}),
    # one who wanders through the bedroom, then one who would stand in it
    ({"b": [["bedroom", "kitchen"]], "a": [["bedroom"], ["living"]]}, {"b": ["bedroom", "kitchen"], "a": ["living"]}),
    # one whose two spots are each 2 m from the way, (1.5, 2) and (1.5, -2), and whose walk between them crosses it
    ({"c": [["north", "south"], ["kitchen"]]}, {"c": ["kitchen"]}),
])
def test_nobody_stands_where_another_wanders_or_wanders_across_a_way(tmp_path, cast, there):
    """The way is from the corridor, (3, 0), west to the hall. The bedroom and the kitchen, 4 m north of it, are
    joined by a walk of their own."""
    world = _flat(tmp_path, spots={"north": [1.5, 2.0], "south": [1.5, -2.0]},
                  walkways=[("bedroom", "kitchen"), ("north", "south")],
                  cast={name: {"speed": 0.8, "haunts": haunts} for name, haunts in cast.items()})
    assert _composed(tmp_path, world, "corridor", ["go:hall"]) == there


COURT = {"spots": {"court_w": [8, 0], "middle": [11.5, 0], "ledge": [9.5, 4.7], "seat": [20, 20], "ne": [13, 4]},
         "edges": [("living", "court_w"), ("ne", "kitchen")], "walkways": [("middle", "seat"), ("ledge", "seat")],
         "regions": {"court": {"min": [8, -3], "max": [12, 3]}},
         "areas": {"court": {"say": "the whole court", "via": "court_w"}}}


def test_nobody_is_put_on_a_floor_a_cover_goes_over(tmp_path):
    """The court is 4 m by 6 m, (8, -3) to (12, 3), swept from the middle of its west side. Its middle's east end,
    (11.5, 0), is 3 m from every corner and 2.1 m from the straight lines from where the sweep starts to the corners:
    only the lanes pass it."""
    world = _flat(tmp_path, **COURT, cast={"sweeper": {"speed": 0.8, "haunts": [["middle"], ["bedroom"]]}})
    assert _composed(tmp_path, world, "living", ["cover:court"]) == {"sweeper": ["bedroom"]}


def test_the_task_after_a_cover_is_planned_from_each_corner_of_its_floor(tmp_path):
    """A Cover may end anywhere on its floor. From the court's north-east corner, (12, 3), the map's way to the kitchen
    is straight to (6, 4): nearest that corner is the spot `ne`, (13, 4), which a way to the kitchen skips, since the
    kitchen is nearer the corner than it is to `ne` (`WorldMap.path_points`). A ledge at (9.5, 4.7) is 1.3 m from that
    line, 1.7 m north of the court and over 2 m from the way out of every other corner."""
    world_file = _flat(tmp_path, **COURT, cast={"watcher": {"speed": 0.8, "haunts": [["ledge"], ["hall"]]}})
    world = WorldMap.load(world_file)
    from_ne = _sampled(world, [[12, 3], *world.path_points([12, 3], "kitchen")])
    others = [_sampled(world, [c, *world.path_points(c, "kitchen")]) for c in ([8, -3], [8, 3], [12, -3])]
    ledge = world.spot("ledge")[:2]
    assert np.linalg.norm(from_ne - ledge, axis=1).min() < 1.4
    assert min(np.linalg.norm(way - ledge, axis=1).min() for way in others) > 2.0 and ledge[1] - 3 >= 1.5
    assert _composed(tmp_path, world_file, "living", ["go:kitchen"]) == {"watcher": ["ledge"]}
    assert _composed(tmp_path, world_file, "living", ["cover:court", "go:kitchen"]) == {"watcher": ["hall"]}


def test_the_next_task_is_planned_from_where_a_go_ends_and_not_from_its_goals_spot():
    """`depot@a1: go:floor, go:shutter`. The first Go's check holds once the robot is inside the open floor, metres
    short of the floor's spot, and the second task's reference sets off from where the robot then stands
    (`RouteReference.reset`). Here that reference is asked for its own path from where the first one's path enters the
    region, from 0.5 m and 1.7 m further along it (two seconds of hold at LeKiwi's pace and at the Crazyflie's), and
    from the spot: whoever the chain puts in the depot is 1.5 m from every one of them, and somebody is there."""
    case = load_case("depot@a1: go:floor, go:shutter")
    world = WorldMap.load("depot")
    first, second = case.legs()

    def driven(leg, here) -> np.ndarray:
        reference = RouteReference()
        reference.reset(leg, world, {"pose": np.array([here[0], here[1], 0.0, 0.0])})
        return _sampled(world, [here, *reference.path])

    way = driven(first, case.robot.start(world))
    region = world.region(first.success["held_for"]["check"]["inside"]["region"])
    entry = next(i for i, p in enumerate(way) if region.contains(p))
    assert entry > 0 and np.linalg.norm(way[entry] - way[-1]) > 3.0  # it enters well short of the spot
    stands = [way[min(i, len(way) - 1)] for i in (entry, entry + 10, entry + 34, len(way) - 1)]
    assert len(case.movers) >= 2
    _clear_of(world, case.movers, [], also=[way, *(driven(second, here) for here in stands)])


# ------------------------------------------------------------------------------------------------ what holds already
def test_a_thing_loses_the_places_that_would_end_its_find_in_the_next_gos_room(tmp_path):
    """`find:red_toy, go:study`: with the ball in the study the Find ends in the study, and the Go would be done as it
    is given. The ball keeps its other places (and loses the hall, where the robot starts). When the study is the only
    place it has, the chain is refused."""
    world = WorldMap.load("house")
    places = _yaml(REPO / "worlds" / "house.yaml")["vocabulary"]["things"]["red_toy"]["at"]
    in_study = [s for s in places if world.region("study").contains(world.spot(s))]
    assert in_study == ["study"] and "bedroom" in places
    ball = next(m for m in load_case("house@hall/0: find:red_toy, go:study").movers if m.name == "red_toy")
    assert ball.start == [s for s in places if s not in ("study", "hall")]
    ball = next(m for m in load_case("house@hall/0: find:red_toy, go:kitchen").movers if m.name == "red_toy")
    assert "study" in ball.start
    in_house = {"id": "f21", "world": "house", "robot": {"name": "lekiwi", "spawn": "hall"}}
    with pytest.raises(ValueError, match=r"task 2 \(go:study\): its goal already holds when it is given: the task before "
                                         r"it ends beside red_toy, in study, at every place it has left \(study\)"):
        load_case(_file(tmp_path, {**in_house, "tasks": [{"find": "red_toy", "at": ["study"]}, "go:study"]}))
    with pytest.raises(ValueError, match=r"task 2 \(go:study\): its goal already holds when it is given: the task before "
                                         r"it ends beside red_toy, in study, where the case's own `objects` or `movers`"):
        load_case(_file(tmp_path, {**in_house, "tasks": ["find:red_toy", "go:study"], "movers": [
            {"name": "red_toy", "kind": "object", "radius": 0.11, "yield_m": 0, "start": ["study", "bedroom"]}]}))


@pytest.mark.parametrize("text, why", [
    # the carton lies in the hall (0.3 m south of its middle)
    ("house@living_w/180: push:carton>hall", r"task 1 \(push:carton>hall\): its goal already holds when it is given: "
                                             r"carton lies in hall, at every place it has left \(hall\)"),
    ("house@hall/0: find:red_toy, find:red_toy", r"task 2 \(find:red_toy\): its goal already holds or is known"),
    # a Cover may end anywhere on the kitchen's floor, which is in the kitchen
    ("house@hall/0: go:study, cover:kitchen_floor, go:kitchen",
     r"task 3 \(go:kitchen\): its goal already holds when it is given: the robot may end the task before it in kitchen"),
    ("house@hall/0: dock, dock", r"task 2 \(dock\): its goal already holds when it is given: the robot may end the task "
                                 r"before it in mat"),
])
def test_a_task_whose_check_holds_when_it_is_given_is_refused(text, why):
    with pytest.raises(ValueError, match=why):
        load_case(text)


def test_a_floor_is_covered_once_in_a_chain(tmp_path):
    """What a Cover has gone over stays gone over, so a second Cover of it is refused, right after the first or not,
    by another of the world's names for the same floor too. A Cover of another floor is planned."""
    areas = {"court": {"say": "the whole court", "via": "court_w"},
             "yard": {"say": "the yard", "via": "court_w", "region": "court"},
             "pitch": {"say": "the whole pitch", "via": "seat"}}
    regions = {**COURT["regions"], "pitch": {"min": [18, 18], "max": [22, 22]}}
    world = _flat(tmp_path, **{**COURT, "regions": regions, "areas": areas,
                               "edges": [*COURT["edges"], ("court_w", "seat")]}, cast={})

    def chain(*tasks):
        return load_case(_file(tmp_path, {"id": "f24", "world": str(world), "tasks": list(tasks),
                                          "robot": {"name": "lekiwi", "spawn": "hall"}}))

    for tasks, again in [(("cover:court", "cover:court"), "task 2 (cover:court)"),
                         (("cover:court", "go:kitchen", "cover:court"), "task 3 (cover:court)"),
                         (("cover:court", "cover:pitch", "cover:yard"), "task 3 (cover:yard)")]:
        with pytest.raises(ValueError, match=re.escape(f"{again}: it is done already when it is given: task 1 "
                                                       f"(cover:court) covered court: leave this task out")):
            chain(*tasks)
    assert [leg.say for leg in chain("cover:court", "go:hall", "cover:pitch").legs()] == [
        "Go over the whole court.", "Go to the hall.", "Go over the whole pitch."]


# ------------------------------------------------------------------------------------------------ the person followed
def test_a_follow_is_refused_when_its_person_waits_where_the_robot_starts_or_has_passed_and_once_followed_is_used():
    """The house's person waits at `hall_n`, over 1.5 m from the front door, where cases/h1-follow.yaml starts. A
    robot that starts on that spot, or whose way from the hall to the study passes it, has no Follow of them; nor has
    one that starts in the hall, or whose way from the front door to the mat goes by them, 1.7 m off: they would set
    off for it (the test below). Flown on 30 November 2026 (one seed, a Crazyflie), the Follow after that Dock ran out
    of time: the person walked for 1.8 s of it, where the check needs 16 s. When they set off was not recorded. Nor has
    one that has followed them already, since they are where their walk took them."""
    world = WorldMap.load("house")
    waits = _yaml(REPO / "worlds" / "house.yaml")["vocabulary"]["people"]["occupant"]["mover"]["start"]
    assert waits == "hall_n" and np.linalg.norm(world.spot("front_door") - world.spot(waits)) > 1.5
    assert waits in world.route("hall", "study")
    assert load_case("house@front_door/90: follow:occupant").category == ["follow"]
    for text, task, apart in [("house@hall_n/0: follow:occupant", 1, "0.00"),
                              ("house@hall/0: go:study, follow:occupant", 2, "0.00"),
                              ("house@hall/90: follow:occupant", 1, "1.70"),
                              ("house@front_door/-45: dock, follow:occupant", 2, "1.70")]:
        with pytest.raises(ValueError, match=rf"task {task} \(follow:occupant\): occupant waits {apart} m from where the "
                                             rf"robot starts or from an earlier task's way, and would set off"):
            load_case(text)
    with pytest.raises(ValueError, match=r"task 2 \(follow:occupant\): occupant was moved by task 1 \(follow:occupant\), "
                                         r"and no later task may name a thing or a person an earlier one moved"):
        load_case("house@front_door/90: follow:occupant, follow:occupant")


@pytest.mark.parametrize("tasks, robot_at", [(["go:kitchen", "follow:stroller"], 1.5), (["follow:stroller"], 0.0)])
def test_no_robot_sets_off_the_person_of_a_follow_before_it_is_given(tmp_path, tasks, robot_at):
    """Someone waits `north` of the flat's corridor, off the way from the hall to the kitchen (y = 0), or of where the
    robot starts, and sets off for a robot 1.5 m away, surface to surface. A chain is one for every robot, and the
    widest is the Pupper, 0.2 m: 1.5 + 0.2 + the walker's own 0.25 is 1.95 m. At 1.9 m the chain is refused, and there
    the Pupper, going by, does set them off, by their own clock. At 2 m it is planned, and no robot does."""
    from rtb.actors.movers import Mover
    from rtb.core.abilities import FLOOR, setting_of
    from rtb.core.categories import footprint_radius
    from rtb.kits import KITS

    walker = {"speed": 0.5, "start": "north", "waits_for_robot_m": 1.5, "schedule": [[1, "far"]]}

    def flat(north: float) -> Path:
        return _flat(tmp_path, spots={"north": [robot_at, north], "far": [robot_at, 9.0]},
                     edges=[("north", "kitchen")], walkways=[("north", "far")], cast={},
                     people={"stroller": {"say": "Follow the walker.", "mover": walker, "reference": {"goal": "far"}}})

    def set_off_by(north: float) -> set[str]:
        case = load_case(_file(tmp_path, {"id": "f23", "world": str(flat(2.0)), "tasks": tasks,
                                          "robot": {"name": "lekiwi", "spawn": "hall"}}))
        spec, world, gone = next(m for m in case.movers if m.name == "stroller"), WorldMap.load(flat(north)), set()
        for robot in KITS:
            if setting_of(robot) != FLOOR:
                continue
            waits = Mover(spec, world, np.random.default_rng(0))
            for x in np.linspace(0.0, 6.0 if len(tasks) > 1 else 0.0, 121):  # the way there, or standing at the start
                waits.step(0.0, 0.02, [(np.array([x, 0.0]), footprint_radius(robot))])
            if not waits.waiting:
                gone.add(robot)
        return gone

    assert set_off_by(2.0) == set() and "pupper" in set_off_by(1.9)
    with pytest.raises(ValueError, match=rf"task {len(tasks)} \(follow:stroller\): stroller waits 1.90 m from"):
        load_case(_file(tmp_path, {"id": "f23", "world": str(flat(1.9)), "tasks": tasks,
                                   "robot": {"name": "lekiwi", "spawn": "hall"}}))


def test_no_sentence_of_a_composed_case_names_one_of_its_movers(tmp_path):
    """The house's Follow says "The resident will set off ...", and one of the house's cast is the mover `resident`:
    the cast of a chain with that sentence is without them, and has them otherwise. A short form that gives a mover
    itself and names it in a sentence or in its directions is refused."""
    follow = load_case("house@front_door/90: follow:occupant")
    assert "resident" in follow.say.lower() and "resident" not in [m.name for m in follow.movers]
    assert {"guest", "dog"} <= {m.name for m in follow.movers}
    assert "resident" in [m.name for m in load_case("house@front_door/90: go:kitchen").movers]
    data = {"id": "f22", "world": FLAT, "robot": {"name": "lekiwi", "spawn": "hall"},
            "movers": [{"name": "cat", "kind": "pet", "speed": 0.5, "start": "bedroom"}], "tasks": ["go:kitchen"]}
    assert load_case(_file(tmp_path, data)).movers[0].name == "cat"
    for change in ({"say": "Go to the kitchen, where the Cat's bowl is."}, {"directions": "Past the cat, on the left."}):
        with pytest.raises(ValueError, match=r"case f22: its task names cat in what it tells the agent .* and no sentence "
                                             r"an agent reads names a mover"):
            load_case(_file(tmp_path, {**data, "tasks": [{"go": "kitchen", **change}]}))
    two = {**data, "tasks": ["go:kitchen", {"go": "hall", "say": "Go back to the hall; mind the cat."}]}
    with pytest.raises(ValueError, match=r"case f22: task 2 names cat in what it tells the agent"):
        load_case(_file(tmp_path, two))
    # a word that only has the name in it names nobody
    assert load_case(_file(tmp_path, {**data, "tasks": [{"go": "kitchen", "say": "Go to the kitchen's catflap."}]})).movers


# ------------------------------------------------------------------------------------------------ a thing that was moved
def test_no_later_way_passes_where_a_push_or_a_carry_left_its_thing():
    """The house's carton is pushed to the front door's spot and its cup carried to the kitchen's drop place. A Go
    that leaves either behind is planned; one to the front door after the push, or one whose way to the kitchen's
    spot comes back within 1 m of the cup, is refused."""
    world = WorldMap.load("house")
    assert load_case("house@living_w/180: push:carton>front_door, go:kitchen").category == ["push", "go"]
    assert load_case("house@living_e/180: carry:red_cup>kitchen, go:study").category == ["carry", "go"]
    cup = world.region("kitchen_drop").center()[:2]
    assert np.linalg.norm(world.spot("kitchen")[:2] - cup) < 1.0  # the kitchen's spot is beside where the cup stands
    for text in ("house@living_w/180: push:carton>front_door, go:front_door",
                 "house@living_e/180: carry:red_cup>kitchen, go:kitchen"):
        with pytest.raises(ValueError, match=r"task 2 \(go:\w+\): its way passes within 1 m of where task 1 leaves its "
                                             r"thing, or ends there"):
            load_case(text)
