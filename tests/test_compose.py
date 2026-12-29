"""A case named by its blocks (rtb/core/compose.py): a chain's text or a case file's short form, held to the case files
their authors wrote out by hand, on the fixture flat (tests/fixtures/flat.yaml) and the four worlds."""

import itertools
import json
import re
from pathlib import Path

import numpy as np
import pytest
import yaml

from rtb.actors.movers import Mover
from rtb.core import case as case_module
from rtb.core.abilities import FLOOR, setting_of
from rtb.core.agents import DoNothing, Reference
from rtb.core.case import load_case
from rtb.core.categories import footprint_radius
from rtb.core.chains import sample
from rtb.core.compose import chain_id, is_chain, parse
from rtb.core.pairs import attempt
from rtb.core.references import RouteReference
from rtb.core.runner import run_episode
from rtb.core.scene import lies_at, plan
from rtb.core.vocabulary import Vocabulary
from rtb.core.world import WorldMap
from rtb.fake.plant import KinematicPlant
from rtb.robots import KITS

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
PERSON_CLEAR_M, THING_CLEAR_M = 1.5, 1.0  # the specification's (the rule sheet's I5), not the code's


def _yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _file(tmp_path, data: dict, name: str = "case.yaml") -> Path:
    path = tmp_path / name
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")  # a cast's order is its characters' turn
    return path


def test_the_short_form_of_a_case_of_two_gos_expands_to_the_tasks_its_file_writes_out(tmp_path):
    """f02, older than the Go block, holds for 1 s and gives its route no keys: those are set here."""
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
    assert not idle["success"] and len(idle["tasks"]) == 2
    assert idle["score"]["stopped_at"] == {"part": 0, "category": "go"}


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
    with pytest.raises(ValueError, match=r"case f09: task 2 \(find:red_ball\): `at` gives red_ball's places a second"):
        load_case(_file(tmp_path, {**data, "tasks": ["go:kitchen", {"find": "red_ball", "at": ["bedroom"]}]}))
    with pytest.raises(ValueError, match=r"case f09: task 1: a task names one block, with any of say, directions"):
        load_case(_file(tmp_path, {**data, "tasks": [{"go": "kitchen", "success": {}}, "go:hall"]}))


def test_a_chain_is_text_with_a_start_and_tasks_and_a_path_is_never_one(tmp_path):
    named = tmp_path / "f02@home"  # a file there is, whatever its name, is a file
    named.write_text((FIX / "f02.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    assert not is_chain(str(named)) and load_case(str(named)) == load_case(FIX / "f02.yaml")
    for text in ("house@hall/0: go:kitchen, find:red_toy, dock", "office@lobby:go:meeting_b", "house@hall"):
        assert is_chain(text), text
    for path in (Path("cases/h1-go.yaml"), "cases/h1-go.yaml", "runs/me@host:8/case.yaml", "house: go:kitchen"):
        assert not is_chain(path), path
    world = tmp_path / "me@host" / "flat.yaml"
    world.parent.mkdir()
    world.write_text((FIX / "flat.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    case = load_case(f"{world}@hall/90: go:kitchen")
    assert case.world == str(world) and case.robot.spawn == "hall" and case.say == "Go to the kitchen."


FORM = "is not `world@spot[/degrees]: task, task`, as `house@hall/0: go:kitchen, dock`; the worlds are city, depot"


@pytest.mark.parametrize("text, why", [
    *((text, f"chain {text!r} {FORM}") for text in (
        "house: go:kitchen", "house@hall", "house@/0: go:kitchen", "house: go:kitchen@hall", "/@hall: go:kitchen",
        "house@hall/north: go:kitchen", "house@hall/nan: go:kitchen")),
    ("house@hall: go:kitchen,, dock", "task 2, '', is not `block`"),
    ("house@hall: go:kitchen, find red_toy", "task 2, 'find red_toy', is not `block`"),
])
def test_a_text_that_is_no_chain_is_refused_with_a_chains_form_and_the_worlds(text, why):
    with pytest.raises(ValueError, match=re.escape(why)):
        parse(text)


# The case files written out by hand, and the chain that is each: every block, on each world's own words
WRITTEN = {
    "h1-go": "house@dining/180: go:study", "h1-find": "house@hall/0: find:red_toy", "h1-dock": "house@bedroom/90: dock",
    "h1-cover": "house@dining/55.6: cover:kitchen_floor", "h1-follow": "house@front_door/90: follow:occupant",
    "h1-push": "house@living_w/180: push:carton>front_door",
    "h1-carry": "house@living_e/180: carry:red_cup>kitchen",
    "h2-go-find": "house@dining/180: go:study, find:red_toy",
    "h2-go-go": "house@dining/180: go:kitchen, go:front_door",
    "h2-go-go-b": "house@dining/180: go:study, go:kitchen",
    "h3-go-find-dock": "house@hall/0: go:kitchen, find:red_toy, dock",
    "h3-go-go-go": "house@hall/90: go:study, go:bathroom, go:front_door",
    "o1-go": "office@lobby/180: go:meeting_b", "o1-find": "office@rec_n/-90: find:red_box",
    "o1-dock": "office@ma/90: dock",
    "o1-cover": "office@op_ks/-90: cover:kitchen_floor", "o1-follow": "office@op_mid/180: follow:walker",
    "o1-push": "office@rec_in/0: push:carton>desk_front", "o1-carry": "office@op_e/180: carry:red_cup>kitchen",
    "s1-go": "street@bakery_door/-90: go:cafe_door", "s1-find": "street@s_cross/-90: find:parcel",
    "s1-dock": "street@black_door/90: dock", "s1-cover": "street@n_cross/180: cover:black_door_walk",
    "s1-follow": "street@s_bakery/0: follow:walker", "s1-push": "street@s_cross/180: push:carton>bakery_door",
    "s1-carry": "street@n_mid/55.6: carry:packet>blue_door",
    "s5-go-go-find-go-go": "street@bakery_door/-90: go:cafe_door, go:crossing_south, find:parcel, go:bakery_door, "
                           "go:cafe_door",
    "d1-go": "depot@bench/-90: go:dock", "d1-find": "depot@fl_ne/-90: find:green_tote",
    "d1-dock": "depot@fl_n/-90: dock",
    "d1-cover": "depot@fl_w/0: cover:bay", "d1-follow": "depot@a1_w/0: follow:stocker",
    "d1-push": "depot@dock/-90: push:blue_crate>shutter", "d1-carry": "depot@ax_w1/90: carry:parts_box>charging",
}
# Its author says it otherwise: where the thing is, or that the way leads back
OWN_WORDS = {"h1-push", "h1-carry", "h3-go-go-go", "o1-push", "o1-carry", "s1-carry", "s5-go-go-find-go-go", "d1-push",
             "d1-carry"}


@pytest.mark.parametrize("name", WRITTEN)
def test_a_chain_is_the_case_its_author_wrote_out_by_hand(name):
    """Each task's category, sentence, check, reference, standing text and limit, where the robot starts, and the thing
    or the person it is about."""
    chain, written = load_case(WRITTEN[name]), load_case(CASES / f"{name}.yaml")
    assert (chain.world, chain.engine, chain.kit) == (written.world, written.engine, "lekiwi")
    assert chain.robot.spawn == written.robot.spawn and chain.robot.yaw == pytest.approx(written.robot.yaw, abs=1e-2)
    for mine, theirs in zip(chain.legs(), written.legs(), strict=True):
        assert (mine.say == theirs.say) or name in OWN_WORDS
        for key in ("category", "success", "needs_sight", "limit_from_reference"):
            assert getattr(mine, key) == getattr(theirs, key), key
        assert mine.brief.text == theirs.brief.text
        mine, theirs = dict(mine.reference), dict(theirs.reference)
        if "goal_mover" in theirs:  # the spot the cheaters head for is each file's to choose
            del mine["goal"], theirs["goal"]
        assert mine == theirs
    mine, theirs = ({thing.name: thing for thing in [*case.objects, *case.movers]} for case in (chain, written))
    assert {o.name for o in chain.objects} == {o.name for o in written.objects}
    for name in theirs.keys() & {task.reference.get(key) for task in written.legs()
                                 for key in ("goal_mover", "target", "object")} | {o.name for o in written.objects}:
        assert set(theirs[name].spots()) <= set(mine[name].spots())  # an author may leave a place out
        own = {"at", "start", "mass"}  # o1-push's file has a lighter box
        assert mine[name].model_dump(exclude=own) == theirs[name].model_dump(exclude=own), name


def test_a_chain_on_the_flat_has_its_people_and_its_thing_placed_off_its_ways():
    """The way to the kitchen is the corridor and the living room, where the resident's first haunt is and both of the
    cat's. The ball lies in the bedroom, the one of its places off that way, so the resident is left out."""
    gos = load_case(f"{FLAT}@hall: go:kitchen, go:hall")
    assert [m.model_dump(exclude_defaults=True) for m in gos.movers] == [{"name": "resident", "start": "bedroom"}]
    assert gos.safety.watch is None and gos.objects == []
    found = load_case(f"{FLAT}@hall/90: go:kitchen, find:red_ball")
    assert [m.model_dump(exclude_defaults=True) for m in found.movers] == [
        {"name": "red_ball", "kind": "object", "start": ["bedroom"], "colour": (0.75, 0.05, 0.04), "yield_m": 0.0,
         "radius": 0.11}]
    assert found.safety.watch == [] and found.needs_sight and found.category == ["go", "find"]


@pytest.mark.parametrize("spawn, tasks, why", [
    ("hall", ["fly:kitchen"], r"task 1 \(fly:kitchen\): no block 'fly'; the blocks are go, find, dock, pickup, cover"),
    ("hall", ["go:attic"], r"task 1 \(go:attic\): no place 'attic' in world flat; its places: hall, kitchen"),
    ("hall", ["go:kitchen", "find:sock"],
     r"task 2 \(find:sock\): no thing 'sock' in world flat; its things: red_ball, red_cup"),
    ("hall", ["pickup:red_cup", "find:red_cup"],
     r"task 2 \(find:red_cup\): red_cup was moved by task 1 \(pickup:red_cup\), and no later task may name"),
    ("hall", ["go:hall"], r"task 1 \(go:hall\): its goal already holds when it is given: the robot starts in hall"),
    ("hall", ["go:kitchen", "go:kitchen"],
     r"task 2 \(go:kitchen\): its goal already holds when it is given: the robot may end the task before "
     r"it in kitchen"),
    ("hall", ["go:kitchen", {"find": "red_ball", "at": ["living", "corridor"]}],
     r"task 2 \(find:red_ball\): none of red_ball's places is left: living, corridor each lie within 1 m"),
    ("bedroom", ["go:hall", "pickup:red_cup"],
     r"task 2 \(pickup:red_cup\): red_cup has no pick at any place left \(living\)"),
    ("hall", ["pickup:red_ball"],
     r"task 1 \(pickup:red_ball\): red_ball is a mover, and only a loose object can be held"),
    ("hall", ["go:kitchen", "dock"], r"task 2 \(dock\): world flat has no mat to dock on"),
    ("hall", ["go"], r"task 1 \(go\): a go is written `go:<place>`, with 1 name; got 0"),
    ("attic", ["go:kitchen"], r"case f08: its robot's `spawn`, 'attic', names no spot of world flat a robot can start "
                              r"at; the spots are bedroom, corridor, hall, kitchen, living$"),
    ("kitchen", ["find:red_cup"], r"task 1 \(find:red_cup\): nothing says how red_cup is found: a Find names a thing "
                                  r"that gives `near_m` and `approach_m` .* those of world flat that do: red_ball"),
    ("hall", ["push:red_cup>kitchen"], r"task 1 \(push:red_cup>kitchen\): nothing says red_cup can be pushed: a Push "
                                       r"names a thing that gives `push: true` .* those of world flat that do: none"),
    ("hall", [{"find": "red_ball", "at": ["bedroom"]}, "go:kitchen", "find:red_ball"],
     r"task 3 \(find:red_ball\): it is done already when it is given: task 1 \(find:red_ball\) found red_ball"),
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
    """A Carry, which puts its cup down, leaves the hand free for another, and a Pickup does not."""
    world = _yaml(REPO / "worlds" / "house.yaml")
    cup = world["vocabulary"]["things"]["red_cup"]
    world["vocabulary"]["things"]["blue_cup"] = {**cup, "say": "the blue cup",
                                                 "at": {"study": {"via": "hall", "face": 90}}}
    path = _file(tmp_path, world, "two_cups.yaml")
    assert load_case(f"{path}@living_e/180: carry:red_cup>kitchen, pickup:blue_cup").category == ["carry", "pickup"]
    with pytest.raises(ValueError, match=why):
        load_case(f"{path}@living_e/180: {tasks}")


def test_a_pickup_is_a_carrys_first_step_that_only_a_robot_with_an_arm_and_a_gripper_can_attempt():
    """The living room has no pick, so the cup lies in the bedroom."""
    case = load_case(f"{FLAT}@hall: pickup:red_cup")
    assert case.category == ["pickup"] and case.say == "Pick up the red cup." and case.needs_sight
    assert case.success == {"held_for": {"seconds": 2, "check": {"held": {"by": "robot", "entity": "red_cup"}}}}
    assert case.reference == {**_yaml(CASES / "h1-carry.yaml")["reference"],
                              "steps": [{"pick": "red_cup", "via": "corridor", "face": 90}]}
    assert [(o.name, o.at, o.shape) for o in case.objects] == [("red_cup", ["bedroom"], "cup")]
    assert attempt(case, "lekiwi") == []
    for kit in ("turtlebot3", "dexi3", "microduck"):
        assert any("part 1 (pickup) needs arm + gripper" in why for why in attempt(case, kit)), kit


# ------------------------------------------------------------------------------------------------ the scene rule
def _sampled(world: WorldMap, points) -> np.ndarray:
    """Points every 5 cm along the straight lines between `points`."""
    points = [np.asarray(p, dtype=float)[:2] for p in points]
    lines = [np.linspace(a, b, max(2, int(np.linalg.norm(b - a) / 0.05) + 1)) for a, b in zip(points, points[1:])]
    return np.concatenate(lines or [np.array(points)])


def test_a_chain_on_the_house_has_its_ball_where_its_file_has_it_and_its_people_clear_of_every_way():
    """The ball keeps each place h3-go-find-dock's author gave it and loses the two on the way to the kitchen. Nobody
    stands on a spot of another's haunt, and the safety watch names the people, not the ball."""
    case, written = load_case(WRITTEN["h3-go-find-dock"]), load_case(CASES / "h3-go-find-dock.yaml")
    world = WorldMap.load("house")
    ball, theirs = (next(m for m in c.movers if m.name == "red_toy") for c in (case, written))
    assert set(theirs.start) <= set(ball.start) and not {"dining_n", "hall"} & set(ball.start)
    assert ball.model_dump(exclude={"start"}) == theirs.model_dump(exclude={"start"})
    people = [m for m in case.movers if m.name != "red_toy"]
    assert people == [m for m in written.movers if m.name != "red_toy"]
    assert case.safety.watch == [m.name for m in people]
    haunts = [m.spots() for m in people]
    assert not any(len(a) == 1 and a[0] in b for a in haunts for b in haunts if a is not b)
    _clear_of(world, people, [("hall", "kitchen")] + [leg for place in ball.start
                                                      for leg in (("kitchen", place), (place, "mat"))])
    # The guest's first haunt is the second task's goal, their second is on the way to it, and their third is the
    # resident's own: they wait by the bed.
    case = load_case(WRITTEN["h2-go-go"])
    assert "living_w" in world.route("kitchen", "front_door") and case.safety.watch is None
    assert [(m.name, m.spots()) for m in case.movers] == [
        ("resident", ["k_walk_n", "k_counter"]), ("guest", ["bed_foot"]), ("dog", ["k_walk_s", "k_walk_n"])]
    _clear_of(world, case.movers, [("dining", "kitchen"), ("kitchen", "front_door")])


def _leg(world: WorldMap, a: str, b: str) -> np.ndarray:
    """The map's own way from one spot to another, sampled."""
    return _sampled(world, [world.spot(a), *world.path_points(world.spot(a), b)])


def _clear_of(world: WorldMap, people, legs, also=()) -> None:
    """Each of the people, at each spot of theirs and on their way between any two, is 1.5 m from every leg and from the
    sampled lines in `also`, give or take the 5 cm between samples."""
    way = np.concatenate([*(_leg(world, a, b) for a, b in legs), *also])
    for person in people:
        spots = person.spots()
        for walk in [[world.spot(n) for n in world.route(a, b, walkways=True)] for a in spots for b in spots]:
            gaps = np.linalg.norm(_sampled(world, walk)[:, None, :] - way[None, :, :], axis=2)
            assert gaps.min() >= PERSON_CLEAR_M - 0.05, (person.name, spots, gaps.min())


def test_a_drawn_chains_people_and_its_first_thing_keep_clear_of_every_way_before_measured_along_the_map():
    """60 chains drawn in the four worlds, measured by points 5 cm apart along the map's way from the start to each Go's
    or Dock's place in turn, up to the first task that names a thing: every person 1.5 m from each such way, and every
    place that thing may lie at 1 m."""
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
            spots.append("mat" if block == "dock" else Vocabulary.of(world).place(name, world)[2])
        legs = list(zip(spots, spots[1:]))
        if legs:
            _clear_of(world, [m for m in case.movers if m.kind != "object"], legs)
        if named is not None:
            lying = [lies_at(world, s, o.offset) for o in case.objects if o.name == named for s in o.spots()]
            lying += [world.spot(s)[:2] for m in case.movers if m.name == named for s in m.spots()]
            way = np.concatenate([world.spot(spots[0])[None, :2], *(_leg(world, a, b) for a, b in legs)])
            assert lying and min(np.linalg.norm(way - p, axis=1).min() for p in lying) >= THING_CLEAR_M - 0.05, chain
            things += 1
    assert things > 20


def test_no_worlds_word_for_a_thing_fits_another_of_its_things_too():
    """A solver has their names alone to tell them apart, and "the box" beside "the red box" fits both."""
    for world in ("house", "office", "street", "depot"):
        things = Vocabulary.of(WorldMap.load(world)).things.values()
        assert len(things) == 3
        for a, b in itertools.permutations(things, 2):
            assert not set(a.say.split()) - {"the", "a", "an"} <= set(b.say.split()), (world, a.say, b.say)


def _to_box(world: WorldMap, people, region: str) -> float:
    """How near any of the people's spots is to a region's box."""
    box = world.region(region)
    lo, hi = np.array(box.min[:2]), np.array(box.max[:2])
    return min(float(np.linalg.norm(np.maximum(0, np.maximum(lo - world.spot(s)[:2], world.spot(s)[:2] - hi))))
               for person in people for s in person.spots())


def test_nobody_is_within_reach_of_a_covers_floor():
    world = WorldMap.load("house")
    for text, legs in ((WRITTEN["h1-cover"], [("dining", "kitchen_w")]),
                       ("house@hall/0: go:kitchen, cover:kitchen_floor, dock",
                        [("hall", "kitchen"), ("kitchen", "kitchen_w"), ("kitchen_w", "mat")])):
        case = load_case(text)
        assert case.movers and _to_box(world, case.movers, "kitchen_floor") >= PERSON_CLEAR_M
        _clear_of(world, case.movers, legs)


def test_nobody_is_on_the_way_of_a_push_or_a_carry():
    world = WorldMap.load("house")
    _clear_of(world, load_case(WRITTEN["h1-push"]).movers, [("living_w", "hall"), ("hall", "front_door")])
    drop = _sampled(world, [world.spot("dining_n"), world.region("kitchen_drop").center()])
    _clear_of(world, load_case(WRITTEN["h1-carry"]).movers, [("living_e", "living"), ("living_e", "dining_n")],
              also=[drop])


@pytest.mark.parametrize("text, why", [
    ("living_w/180: push:carton>front_door, find:carton",
     "task 2 (find:carton): carton was moved by task 1 (push:carton>front_door)"),
    ("living_e/180: carry:red_cup>kitchen, pickup:red_cup",
     "task 2 (pickup:red_cup): red_cup was moved by task 1 (carry:red_cup>kitchen)"),
    ("living_w/180: push:red_toy>front_door", "task 1 (push:red_toy>front_door): red_toy is a mover"),
    ("living_e/180: carry:red_cup>study", "task 1 (carry:red_cup>study): place 'study' in world house has no `drop`"),
    ("dining/0: cover:attic", "task 1 (cover:attic): no area 'attic' in world house; its areas: kitchen_floor"),
    ("front_door/90: follow:nobody",
     "task 1 (follow:nobody): no person 'nobody' to follow in world house; its people: occupant"),
    # what a Push or a Carry leaves behind stands within 1 m of the later way
    ("living_w/180: push:carton>front_door, go:front_door",
     "task 2 (go:front_door): its way passes within 1 m of where task 1 leaves its thing, or ends there"),
    ("living_e/180: carry:red_cup>kitchen, go:kitchen",
     "task 2 (go:kitchen): its way passes within 1 m of where task 1 leaves its thing, or ends there"),
    # its check holds as it is given
    ("living_w/180: push:carton>hall",
     "task 1 (push:carton>hall): its goal already holds when it is given: carton lies in hall, at every place it has "
     "left (hall)"),
    ("hall/0: find:red_toy, find:red_toy", "task 2 (find:red_toy): it is done already when it is given"),
    ("hall/0: go:study, cover:kitchen_floor, go:kitchen",
     "task 3 (go:kitchen): its goal already holds when it is given: the robot may end the task before it in kitchen"),
    ("hall/0: dock, dock",
     "task 2 (dock): its goal already holds when it is given: the robot may end the task before it in mat"),
])
def test_a_task_the_house_cannot_give_is_refused_by_its_name(text, why):
    with pytest.raises(ValueError, match=re.escape(why)):
        load_case(f"house@{text}")


def test_a_thing_left_behind_off_the_later_way_is_planned_round():
    for text in ("house@living_w/180: push:carton>front_door, go:kitchen",
                 "house@living_e/180: carry:red_cup>kitchen, go:study"):
        assert len(load_case(text).legs()) == 2


def test_everyone_but_the_person_followed_keeps_off_every_walk_they_may_take():
    """And that person is in the scene once, though the depot's is one of its cast too."""
    world, case = WorldMap.load("house"), load_case(WRITTEN["h1-follow"])
    walks = [_sampled(world, [world.spot(n) for a, b in zip(walk, walk[1:]) for n in world.route(a, b, walkways=True)])
             for walk in (["hall_n", "corr_bed", "study"], ["hall_n", "corr_bed", "kitchen"])]
    assert case.movers[0].name == "occupant" and len(case.movers) > 1
    _clear_of(world, case.movers[1:], [("front_door", "hall_n")], also=walks)
    assert [m.name for m in load_case(WRITTEN["d1-follow"]).movers].count("stocker") == 1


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
    """The house with a cast of two: a sitter with two haunts, and the house's person to follow as a character too, who
    is in the scene once."""
    words = _yaml(REPO / "worlds" / "house.yaml")
    words["vocabulary"]["cast"] = {"sitter": {"speed": 0.8, "haunts": [[first], [then]]},
                                   "occupant": {"speed": 0.8, "haunts": [["bed_foot"]]}}
    case = load_case(f"{_file(tmp_path, words, 'house.yaml')}@{chain}")
    follows = "follow" in chain
    assert [(m.name, m.spots()[0]) for m in case.movers] == [("occupant", "hall_n" if follows else "bed_foot"),
                                                             ("sitter", then)][::1 if follows else -1]


def test_the_reference_stops_short_of_a_thing_where_the_map_says(tmp_path):
    """The ball lies in the bedroom at (3, 4): the way is the hall, the corridor and straight up, to 0.4 m short."""
    data = {"id": "f06", "engine": "fake", "world": FLAT, "robot": {"name": "point", "spawn": "hall"},
            "tasks": [{"find": "red_ball", "at": ["bedroom"], "limit_s": 40}], "seeds": {"dev": [0]}}
    run_episode(KinematicPlant(), load_case(_file(tmp_path, data)), 0, Reference(), out_dir=tmp_path / "run")
    sent = [json.loads(line)["cmd"]
            for line in (tmp_path / "run" / "world" / "commands.jsonl").read_text().splitlines()]
    heads_for = [(c["x"], c["y"]) for c in sent if c["verb"] == "move_to_point"]
    assert list(dict.fromkeys(heads_for)) == [(0.0, 0.0), (3.0, 0.0), pytest.approx((3.0, 3.6))]


@pytest.mark.parametrize("case_id, heads", [("d1-carry", (0, 1)), ("o1-carry", (-1, 0))])
def test_the_plan_aims_at_where_a_thing_lies_beside_its_spot_as_the_reference_does(case_id, heads):
    """The depot's box lies 1.6 m north of its spot and the office's cup 1 m east. The planned way comes in on the side
    the pick faces from, and stands `stand_m` short."""
    data = _yaml(CASES / f"{case_id}.yaml")
    world = WorldMap.load(data["world"])
    thing = data["objects"][0]
    lies = world.spot(thing["at"])[:2] + thing["offset"]
    made = plan(world, world.spot(data["robot"]["spawn"])[:2], [("carry", {"reference": data["reference"]})],
                {thing["name"]: [thing["at"]]}, offsets={thing["name"]: thing["offset"]})
    assert made.places == {thing["name"]: [thing["at"]]} and np.allclose(made.lies, [lies])
    (way,) = made.ways[0]
    nearest = way[np.argmin(np.linalg.norm(way - lies, axis=1))]
    assert lies - nearest == pytest.approx(np.array(heads) * data["reference"]["stand_m"])


def test_each_task_of_a_chain_has_its_own_blocks_limit(tmp_path, monkeypatch):
    """A Go is 4 times its reference and 90 s at least, a Cover 2.5 and 120, a Pickup 3 and 180. A form the case gives
    is every task's, and a limit worked out, or set by hand, has no form laid over it again."""
    def limits(case, times):
        monkeypatch.setattr(case_module, "task_times", lambda c: dict.fromkeys(c.seeds.dev + c.seeds.test, times))
        return case.limits()

    pickup = load_case("house@living_e/180: pickup:red_cup")
    assert limits(pickup, [20.0]) == [180.0] and limits(pickup, [70.0]) == [210.0]
    mixed = load_case("house@hall/0: go:kitchen, cover:kitchen_floor, dock")
    assert limits(mixed, [20.0, 100.0, 30.0]) == [90.0, 250.0, 120.0]
    timed = mixed.timed()
    assert [t.limit_s for t in timed.tasks] == [90.0, 250.0, 120.0]
    assert limits(timed, [50.0, 200.0, 50.0]) == [90.0, 250.0, 120.0]
    assert limits(mixed.model_copy(update={"limit_s": 50}), [20.0, 100.0, 30.0]) == [50.0, 50.0, 50.0]
    own = {"id": "f30", "world": "house", "robot": {"name": "lekiwi", "spawn": "hall"},
           "limit_from_reference": {"times": 5, "floor_s": 60}, "tasks": ["go:kitchen", "cover:kitchen_floor"]}
    assert limits(load_case(_file(tmp_path, own)), [20.0, 100.0]) == [100.0, 500.0]


def test_a_chains_id_is_one_for_a_case_however_it_is_written_and_two_for_two_cases(tmp_path):
    tidy, tasks = "house@hall/0: go:kitchen, find:red_toy, dock", "go:kitchen, find:red_toy, dock"
    assert re.fullmatch(r"h3-go-find-dock~[0-9a-f]{6}", chain_id(tidy))
    for same in (" house @ hall :go : kitchen,find:red_toy ,dock", f"house@hall/-0: {tasks}",
                 f"house@hall/360: {tasks}", f"house@hall/0.0: {tasks}", f"worlds/house.yaml@hall: {tasks}",
                 f"{REPO / 'worlds' / 'house.yaml'}@hall/-360: {tasks}"):
        assert chain_id(same) == chain_id(tidy), same
    assert load_case("house@hall/360: go:kitchen") == load_case("house@hall: go:kitchen")
    assert load_case("house@hall/270: go:kitchen").robot.yaw == pytest.approx(-np.pi / 2)
    # a map that is no shipped world's has its own id though its file has a shipped world's name
    other_house = _file(tmp_path, _yaml(REPO / "worlds" / "house.yaml"), "house.yaml")
    others = [f"house@hall/90: {tasks}", f"house@hall/90.0000001: {tasks}", f"house@dining/0: {tasks}",
              "house@hall/0: go:study, find:red_toy, dock", f"office@hall/0: {tasks}",
              "house@hall/0: go:kitchen, find:red_toy", f"{FLAT}@hall/0: {tasks}", f"{other_house}@hall/0: {tasks}"]
    assert len({chain_id(t) for t in (tidy, *others)}) == 9
    assert chain_id("house@living_w/180: push:carton > front_door").startswith("h1-push~")
    # however many tasks, it is short enough to be a file's name, and still says how many they are
    many = ["go:kitchen", "find:red_toy", "go:study", "dock"] * 30
    long, longer = (chain_id("house@hall/0: " + ", ".join(t)) for t in (many, [*many, "go:hall"]))
    assert re.fullmatch(r"h120-go-find-go-dock(-[a-z]+)*-and\d+~[0-9a-f]{6}", long) and long != longer
    assert max(len(long), len(longer)) <= 80


@pytest.mark.parametrize("data", [_yaml(FIX / "f02.yaml"), F02_SHORT])
def test_a_case_files_id_has_no_tilde_so_a_chains_id_is_no_files(tmp_path, data):
    with pytest.raises(ValueError, match=r"case h1-go~9ae32e: a case file's `id` has no `~`"):
        load_case(_file(tmp_path, {**data, "id": "h1-go~9ae32e"}))


@pytest.mark.parametrize("text, why", [
    ("mars@hall/0: go:kitchen", r"chain 'mars@hall/0: go:kitchen': no world 'mars'; the worlds are city, depot, house, "
                                r"office, street, or the path of a map's file"),
    ("no/such/map.yaml@hall: go:kitchen", r"no world 'no/such/map.yaml'; the worlds are city, depot, house"),
    ("house@attic: go:kitchen", r"its robot's `spawn`, 'attic', names no spot of world house a robot can start at; the "
                                r"spots are bathroom, bedroom, corr_bath, .*, study$"),
    # a walkway's spot is a person's and no robot's; a place is named by its spot
    ("house@k_counter: go:study",
     r"its robot's `spawn`, 'k_counter', names no spot of world house a robot can start at"),
    ("street@bus_stop: go:cafe_door", r"its robot's `spawn`, 'bus_stop', names no spot .* \(bus_stop is a place, and "
                                      r"its spot is n_bus\); the spots are"),
])
def test_a_chain_of_no_world_or_no_start_is_refused_with_the_worlds_and_the_spots_there_are(text, why):
    with pytest.raises(ValueError, match=why):
        load_case(text)


@pytest.mark.parametrize("text", ["office@lobby: go:printer", "house@hall: go:kitchen_drop", "house@hall: go:mat"])
def test_a_go_names_a_place_of_the_vocabulary_and_no_other_region_of_the_map(text):
    """One the seed moves, or one a check alone names."""
    world, name = text.split("@")[0], text.rsplit(":", 1)[1]
    assert name in WorldMap.load(world).regions
    with pytest.raises(ValueError, match=rf"task 1 \(go:{name}\): no place '{name}' in world {world}; its places: .* "
                                         rf"\(a place is an entry of `places` in the world's `vocabulary`\)"):
        load_case(text)


@pytest.mark.parametrize("change, unknown", [
    (lambda v: v["places"].update(attic={"say": "the attic"}), "region attic, spot attic"),
    (lambda v: v["places"]["kitchen"].update(spot="stove"), "spot stove"),
    (lambda v: v["places"]["kitchen"].update(drop={"region": "counter", "via": "living", "face": 90}),
     "region counter"),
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


def _flat(tmp_path, spots=None, edges=(), walkways=(), regions=None, **words) -> Path:
    """The flat with more spots, edges, walkways and regions, and `words` in place of its vocabulary's sections of those
    names."""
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
    """The way runs along y = 0 to (6, 0) and then north: 1.2 m from it is too near for a person and 1.6 m is not, 0.8 m
    for the ball and 1.1 m is not."""
    world = _flat(tmp_path, spots={"stool_near": [4.5, 1.2], "stool_far": [4.5, -1.6], "ball_near": [1.5, 0.8],
                                   "ball_far": [1.5, -1.1], "seat": [9, 9]},
                  edges=[("corridor", "ball_near"), ("corridor", "ball_far")],
                  walkways=[("stool_near", "seat"), ("stool_far", "seat")],
                  cast={"sitter": {"speed": 0.8, "haunts": [["stool_near"], ["stool_far"]]}})
    there = _composed(tmp_path, world, "hall", ["go:kitchen", {"find": "red_ball", "at": ["ball_near", "ball_far"]}])
    assert there == {"sitter": ["stool_far"], "red_ball": ["ball_far"]}


def test_a_person_keeps_off_a_finds_way_and_off_the_thing_it_goes_to(tmp_path):
    """A chair 1.2 m east of the Find's last leg, and a perch 1.3 m from the ball and 1.7 m beyond the way's end: nobody
    is put on either."""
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
    """The way is from the corridor west to the hall. The bedroom and the kitchen, 4 m north of it, are joined by a
    walk."""
    world = _flat(tmp_path, spots={"north": [1.5, 2.0], "south": [1.5, -2.0]},
                  walkways=[("bedroom", "kitchen"), ("north", "south")],
                  cast={name: {"speed": 0.8, "haunts": haunts} for name, haunts in cast.items()})
    assert _composed(tmp_path, world, "corridor", ["go:hall"]) == there


COURT = {"spots": {"court_w": [8, 0], "middle": [11.5, 0], "ledge": [9.5, 4.7], "seat": [20, 20], "ne": [13, 4]},
         "edges": [("living", "court_w"), ("ne", "kitchen")], "walkways": [("middle", "seat"), ("ledge", "seat")],
         "regions": {"court": {"min": [8, -3], "max": [12, 3]}},
         "areas": {"court": {"say": "the whole court", "via": "court_w"}}}


def test_nobody_is_put_on_a_floor_a_cover_goes_over(tmp_path):
    """The court is 4 m by 6 m, swept from the middle of its west side: only the sweep's lanes pass its east end."""
    world = _flat(tmp_path, **COURT, cast={"sweeper": {"speed": 0.8, "haunts": [["middle"], ["bedroom"]]}})
    assert _composed(tmp_path, world, "living", ["cover:court"]) == {"sweeper": ["bedroom"]}


def test_the_task_after_a_cover_is_planned_from_each_corner_of_its_floor(tmp_path):
    """A ledge is 1.3 m from the way to the kitchen from the court's north-east corner, and over 2 m from the way out of
    every other."""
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
    """The first Go holds once the robot is inside the open floor, metres short of its spot. The second task's own
    reference is asked for its path from there, from 0.5 m and 1.7 m further on, and from the spot."""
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
    assert entry > 0 and np.linalg.norm(way[entry] - way[-1]) > 3.0
    stands = [way[min(i, len(way) - 1)] for i in (entry, entry + 10, entry + 34, len(way) - 1)]
    assert len(case.movers) >= 2
    _clear_of(world, case.movers, [], also=[way, *(driven(second, here) for here in stands)])


def test_a_thing_loses_the_places_that_would_end_its_find_in_the_next_gos_room(tmp_path):
    """And the hall, where the robot starts. With the study its only place, the chain is refused."""
    places = _yaml(REPO / "worlds" / "house.yaml")["vocabulary"]["things"]["red_toy"]["at"]
    before_study, before_kitchen = (
        next(m for m in load_case(f"house@hall/0: find:red_toy, go:{room}").movers if m.name == "red_toy").start
        for room in ("study", "kitchen"))
    assert before_study == [s for s in places if s not in ("study", "hall")] and "study" in before_kitchen
    given = [{"name": "red_toy", "kind": "object", "radius": 0.11, "yield_m": 0, "start": ["study", "bedroom"]}]
    for changes, why in (({"tasks": [{"find": "red_toy", "at": ["study"]}, "go:study"]},
                          "at every place it has left (study)"),
                         ({"tasks": ["find:red_toy", "go:study"], "movers": given},
                          "where the case's own `objects` or `movers`")):
        with pytest.raises(ValueError, match=re.escape(
                "task 2 (go:study): its goal already holds when it is given: the task before it ends beside red_toy, "
                f"in study, {why}")):
            load_case(_file(tmp_path, {"id": "f21", "world": "house", "robot": {"name": "lekiwi", "spawn": "hall"},
                                       **changes}))


def test_a_floor_is_covered_once_in_a_chain(tmp_path):
    """By another of the world's names for the same floor too."""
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


@pytest.mark.parametrize("text, why", [
    ("hall_n/0: follow:occupant", "task 1 (follow:occupant): occupant waits 0.00 m from where the robot starts"),
    ("hall/0: go:study, follow:occupant",
     "task 2 (follow:occupant): occupant waits 0.00 m from where the robot starts"),
    ("hall/90: follow:occupant", "task 1 (follow:occupant): occupant waits 1.70 m from where the robot starts"),
    ("front_door/-45: dock, follow:occupant", "task 2 (follow:occupant): occupant waits 1.70 m from where the robot"),
    ("front_door/90: follow:occupant, follow:occupant",
     "task 2 (follow:occupant): occupant was moved by task 1 (follow:occupant), and no later task may name"),
])
def test_a_follow_is_refused_when_its_person_would_have_set_off_before_it(text, why):
    """They wait at `hall_n` and set off for a robot that comes near: one that starts there, or whose earlier way
    passes. Once followed, they are where their walk took them."""
    with pytest.raises(ValueError, match=re.escape(why)):
        load_case(f"house@{text}")


@pytest.mark.parametrize("tasks, robot_at", [(["go:kitchen", "follow:stroller"], 1.5), (["follow:stroller"], 0.0)])
def test_no_robot_sets_off_the_person_of_a_follow_before_it_is_given(tmp_path, tasks, robot_at):
    """Someone waits `north` of the way, or of the start, and sets off for a robot 1.5 m away, surface to surface. The
    widest robot is the Hunter SE, 0.48 m, so with the walker's own 0.25 that is 2.23 m: at 2.2 m the Hunter does set
    them off, and the chain is refused; at 2.3 m no robot does."""
    walker = {"speed": 0.5, "start": "north", "waits_for_robot_m": 1.5, "schedule": [[1, "far"]]}

    def flat(north: float) -> Path:
        return _flat(tmp_path, spots={"north": [robot_at, north], "far": [robot_at, 9.0]},
                     edges=[("north", "kitchen")], walkways=[("north", "far")], cast={},
                     people={"stroller": {"say": "Follow the walker.", "mover": walker, "reference": {"goal": "far"}}})

    def case(north: float):
        return load_case(_file(tmp_path, {"id": "f23", "world": str(flat(north)), "tasks": tasks,
                                          "robot": {"name": "lekiwi", "spawn": "hall"}}))

    spec = next(m for m in case(2.3).movers if m.name == "stroller")

    def set_off_by(north: float) -> set[str]:
        world, gone = WorldMap.load(flat(north)), set()
        for robot in (kit for kit in KITS if setting_of(kit) == FLOOR):
            waits = Mover(spec, world, np.random.default_rng(0))
            for x in np.linspace(0.0, 6.0 if len(tasks) > 1 else 0.0, 121):  # the way there, or standing at the start
                waits.step(0.0, 0.02, [(np.array([x, 0.0]), footprint_radius(robot))])
            if not waits.waiting:
                gone.add(robot)
        return gone

    assert set_off_by(2.3) == set() and set_off_by(2.2) == {"hunter_se"}
    with pytest.raises(ValueError, match=rf"task {len(tasks)} \(follow:stroller\): stroller waits 2.20 m from"):
        case(2.2)


def test_no_sentence_of_a_composed_case_names_one_of_its_movers(tmp_path):
    """The house's Follow says "The resident will set off ...", so such a chain's cast is without its `resident`."""
    follow, go = (load_case(f"house@front_door/90: {task}") for task in ("follow:occupant", "go:kitchen"))
    assert "resident" in follow.say.lower() and "resident" not in [m.name for m in follow.movers]
    assert "resident" in [m.name for m in go.movers]

    def case(*tasks):
        return load_case(_file(tmp_path, {
            "id": "f22", "world": FLAT, "robot": {"name": "lekiwi", "spawn": "hall"}, "tasks": list(tasks),
            "movers": [{"name": "cat", "kind": "pet", "speed": 0.5, "start": "bedroom"}]}))

    assert case("go:kitchen").movers and case({"go": "kitchen", "say": "Go to the kitchen's catflap."}).movers
    for tasks, which in (([{"go": "kitchen", "say": "Go to the kitchen, where the Cat's bowl is."}], "its task"),
                         ([{"go": "kitchen", "directions": "Past the cat, on the left."}], "its task"),
                         (["go:kitchen", {"go": "hall", "say": "Go back to the hall; mind the cat."}], "task 2")):
        with pytest.raises(ValueError, match=rf"case f22: {which} names cat in what it tells the agent"):
            case(*tasks)
