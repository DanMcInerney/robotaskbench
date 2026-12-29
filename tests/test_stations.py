"""Stations (rtb/core/stations.py, rtb/mujoco/stations.py): where an arm is bolted in each world, by the world's map,
held to what the reBot B601-DM and the SO-101 do there."""

import json
import math

import numpy as np
import pytest
from b601_follower import held_b601  # noqa: F401  (a fixture: the arm's follower in this process)
from so101_follower import held_so101  # noqa: F401  (a fixture: the arm's follower in this process)

from rtb.core.agents import Agent, Reference
from rtb.core.case import Case, load_case
from rtb.core.checks import seen
from rtb.core.compose import start_spots
from rtb.core.pairs import attempt, case_for
from rtb.core.runner import run_episode
from rtb.core.stations import TRAY_PLATE_M, heading, stations_in, worked
from rtb.core.world import MapFile, WorldMap
from rtb.engines import plant_factory
from rtb.mujoco.robots.arm_ik import ARM, REST
from rtb.robots.b601 import kit as b601
from rtb.robots.b601.kit import READY
from rtb.robots.b601.arm import Arm, hand_down
from rtb.robots.b601.body import JOINTS
from rtb.mujoco.picture import TrialPicture
from rtb.mujoco.plant import MujocoPlant
from rtb.mujoco.stations import PREFIX
from rtb.robots.so101 import kit as so101

WORLDS = ("house", "office", "street", "depot")
BLOCK = 0.04  # each place's thing: a 4 cm block


def station_case(world: str, name: str, station, arm: str = "b601") -> Case:
    objects = [{"name": f"p_{k}", "at": station.place_spot(k, name), "size": [BLOCK] * 3, "mass": 0.05}
               for k in station.places]
    return Case.model_validate({
        "id": "blocks", "engine": "mujoco", "world": world, "say": "Find the block.", "category": ["find"],
        "robot": {"name": arm, "spawn": name, "yaw": heading(station), "options": {"camera": {"hz": 5}}},
        "objects": objects, "success": {"in_view": {"entity": objects[0]["name"]}}, "limit_s": 10,
        "seeds": {"dev": [0], "test": [1]}})


def test_a_station_joins_its_worlds_map_off_the_graph_and_a_name_the_map_has_is_refused():
    for w in WORLDS:
        world = WorldMap.load(w)
        stations = stations_in(world)
        assert len(stations) == 1, w
        for name, st in stations.items():
            assert np.allclose(world.spot(name), [*st.mount, st.surface])
            for k, p in st.places.items():
                assert np.allclose(world.spot(st.place_spot(k, name)), [*p, st.surface])
            tray = world.regions[st.tray_region(name)]
            assert np.allclose([*tray.min[:2], *tray.max[:2]], st.tray) and tray.min[2] == st.surface
            ours = {name, *st.place_spots(name)}
            assert not ours & set(start_spots(world)) and not ours & set(world.graph)
            assert world.nearest_spot([*st.mount, 0.0]) not in ours  # the floor's lookups never land on one
    station = {"say": "a bench", "robots": ["b601"], "mount": [1.0, 1.0], "yaw": 0, "surface": 0.8,
               "places": {"ahead": [1.3, 1.0]}, "tray": [1.2, 0.7, 1.36, 0.86],
               "things": {"block": {"say": "the block", "object": {"size": [0.04]}}}}
    WorldMap(MapFile.model_validate({"name": "t", "spots": {"a": [0, 0]}, "stations": {"bench": station}}))
    with pytest.raises(ValueError, match="station bench names bench_ahead, which the map has"):
        WorldMap(MapFile.model_validate({"name": "t", "spots": {"a": [0, 0], "bench_ahead": [5, 5]},
                                         "stations": {"bench": station}}))


def touched(plant) -> set[tuple[str, str]]:
    """What the arm's bodies touch, by name: (the other's, the arm's)."""
    m, d, own = plant.model, plant.data, set(plant.body("robot").view.bodies)
    pairs = set()
    for c in d.contact[:d.ncon]:
        a, b = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
        if {a, b} & own:
            other, arm = (a, b) if b in own else (b, a)
            pairs.add((m.body(other).name, m.body(arm).name))
    return pairs


def test_at_each_station_the_b601_lies_limp_seeing_no_place_and_ready_rests_clear_sees_the_places_ahead_and_reaches_all(
        held_b601):
    """So no Find is done at power-on. The pilot's first move is `READY`, and from there the hand reaches, fingers down,
    every place and every corner of the tray."""
    floor = MujocoPlant()
    floor.build(load_case("cases/h1-find.yaml"), 0)
    assert not floor.station_bodies  # a case on the floor has no station
    floor.close()
    for w in WORLDS:
        world = WorldMap.load(w)
        name, st = next(iter(stations_in(world).items()))
        plant = MujocoPlant()
        try:
            plant.reset(station_case(w, name, st), 0)
            things = [f"p_{k}" for k in st.places]
            plant.look_for({o: 0.6 for o in things})
            for _ in range(25):
                plant.step(0.02)
            m, kit = plant.model, plant.body("robot")
            assert plant.station_bodies == [m.body(PREFIX + name).id]
            assert set(plant.station_bodies) <= set(TrialPicture(m)._bodies)  # a camera draws it
            board = PREFIX + name
            assert touched(plant) == {(board, "robot/finger_left_link"), (board, "robot/finger_right_link")}, w
            s = plant.truth()
            assert not [k for k in st.places if seen(s, f"p_{k}", 0.6)], w  # limp: no place in sight
            arm = Arm(kit.base_pos, kit.base_yaw)
            ready = {f"{n}.pos": math.degrees(v) for n, v in zip(JOINTS, arm.holding(READY))}
            assert plant.command({"verb": "send_action", **ready})["ok"]
            for _ in range(100):
                plant.step(0.02)
            assert not touched(plant), (w, touched(plant))
            s = plant.truth()
            q, yaw = kit.joints(), heading(st) + math.pi / 2
            for k in st.places:
                p = s.pos[f"p_{k}"]
                assert abs(p[2] - (st.surface + BLOCK / 2)) < 0.002, (w, k, p)  # on the board
                assert seen(s, f"p_{k}", 0.6) == (k not in st.unseen), (w, k)
                for dz in (0.0, 0.12):  # the grip, and above it
                    assert arm.solve("grasp", p + [0, 0, dz], hand_down(yaw), q) is not None, (w, k, dz)
            x0, y0, x1, y1 = st.tray
            for fx, fy in ((0.2, 0.2), (0.8, 0.2), (0.2, 0.8), (0.8, 0.8)):
                p = np.array([x0 + fx * (x1 - x0), y0 + fy * (y1 - y0), st.surface + 0.008 + BLOCK / 2 + 0.01])
                assert arm.solve("grasp", p, hand_down(yaw), q) is not None, (w, fx, fy)
        finally:
            plant.close()


def test_at_each_station_the_so101_lies_limp_seeing_no_place_and_at_rest_rests_clear_seeing_only_the_place_ahead(
        held_so101):
    """The pilot's first move unfolds the elbow and then goes to `REST`, so a Find is no more done by it than at
    power-on."""
    for w in WORLDS:
        name, st = next(iter(stations_in(WorldMap.load(w)).items()))
        plant = MujocoPlant()
        try:
            plant.reset(station_case(w, name, st, "so101"), 0)
            plant.look_for({f"p_{k}": 0.6 for k in st.places})
            for _ in range(25):
                plant.step(0.02)
            assert touched(plant) == {(PREFIX + name, "robot/gripper")}, (w, touched(plant))
            assert not [k for k in st.places if seen(plant.truth(), f"p_{k}", 0.6)], w  # limp: no place in sight
            for q in (so101.unfolded(plant.body("robot").joints()), REST):  # the first move's stages, in turn
                action = {f"{n}.pos": math.degrees(v) for n, v in zip(ARM, q)}
                assert plant.command({"verb": "send_action", **action})["ok"]
                for _ in range(75):
                    plant.step(0.02)
            assert not touched(plant), (w, touched(plant))
            s = plant.truth()
            assert [k for k in st.places if seen(s, f"p_{k}", 0.6)] == ["ahead"], w
            assert all(abs(s.pos[f"p_{k}"][2] - (st.surface + BLOCK / 2)) < 0.002 for k in st.places), w  # on the board
        finally:
            plant.close()


@pytest.mark.parametrize("tasks, why", [
    ("/90: find:red_block", "dining_arm is a station, where b601 is bolted facing 180 degrees: leave the heading out"),
    (": go:kitchen", r"task 1 \(go:kitchen\): no block 'go' \(it is done on the floor, and the arm at dining_arm is "
                     r"bolted to the dining table\); the blocks are find, pickup, place"),
    (": find:blue_block", r"task 1 \(find:blue_block\): no thing 'blue_block' at the station; its things: red_block, "
                          r"green_tin"),
    (": place:red_block>shelf", r"a station's Place puts a thing in its tray: `place:red_block>tray`, not `>shelf`"),
    (": pickup:red_block, pickup:green_tin", r"task 2 \(pickup:green_tin\): the hand holds red_block, and takes one "
                                             r"thing at a time: put it in the tray first \(place:red_block>tray\)"),
    (": pickup:red_block, place:green_tin>tray", r"task 2 \(place:green_tin>tray\): the hand holds red_block"),
    (": find:red_block, find:red_block", r"task 2 \(find:red_block\): its goal may already hold when it is given"),
    (": pickup:green_tin, find:red_block", r"task 2 \(find:red_block\): its goal may already hold when it is given: "
                                           r"the arm has moved"),
    (": place:red_block>tray, pickup:red_block", r"task 2 \(pickup:red_block\): red_block was put in the tray by "
                                                 r"task 1 \(place:red_block>tray\)"),
])
def test_a_station_chain_the_composer_cannot_make_is_refused_by_its_task_and_why(tasks, why):
    with pytest.raises(ValueError, match=why):
        load_case("house@dining_arm" + tasks)


def test_a_station_case_file_gives_robots_or_is_refused_by_its_task_and_why(tmp_path):
    arm = {"name": "b601", "spawn": "dining_arm"}
    courier = {"name": "point", "entity": "courier", "role": "scripted", "spawn": "hall",
               "script": {"kind": "route", "goal": "kitchen"}}

    def case(**fields) -> Case:
        data = {"id": "arm", "world": "house", "tasks": ["find:red_block", "pickup:green_tin"], **fields}
        path = tmp_path / "case.yaml"
        path.write_text(json.dumps(data if "robots" in data else {**data, "robot": arm}), encoding="utf-8")
        return load_case(path)

    alone, both = case(), case(robots=[courier, arm])
    assert (both.robot, both.tasks, both.objects) == (alone.robot, alone.tasks, alone.objects)
    assert [r.entity for r in both.robots] == ["courier", "robot"]
    for task, why in (({"find": "red_block", "reference": "fast"}, "`reference` gives keys to lay over the block's; got 'fast'"),
                      ({"find": "red_block", "at": []}, r"`at` at a station lists one or more spots of its places; got \[\]")):
        with pytest.raises(ValueError, match=rf"case arm: task 1 \(find:red_block\): {why}"):
            case(tasks=[task, "pickup:green_tin"])
    thing = {"name": "red_block", "size": [0.04], "mass": 0.05}
    assert case(objects=[{**thing, "at": "dining_arm_left"}]).objects[0].at == "dining_arm_left"
    with pytest.raises(ValueError, match="the case's own `objects` put red_block at dining_arm_ahead"):
        case(objects=[{**thing, "at": ["dining_arm_ahead", "dining_arm_left"]}])


def test_only_the_stations_own_robots_attempt_its_cases_and_an_arm_bolted_down_none_on_the_floor():
    at_table = load_case("house@dining_arm: find:red_block, pickup:green_tin, place:green_tin>tray")
    assert attempt(at_table, "b601") == attempt(at_table, "so101") == []
    assert attempt(at_table, "lekiwi") == ["the case is at station dining_arm, on the dining table, where b601 or "
                                           "so101 is bolted, not lekiwi (rtb/core/abilities.py)"]
    floor = load_case("cases/h1-find.yaml")
    for arm in ("b601", "so101"):
        assert any(r.startswith(f"{arm} works at a station, bolted down") for r in attempt(floor, arm)), arm
    # `place` is unified across stations and floors: on the floor it names floor places, not `tray`.
    with pytest.raises(ValueError, match=r"no place 'tray' in world house"):
        load_case("house@hall/0: place:red_cup>tray")


@pytest.mark.parametrize("arm", ["b601", "so101"])
def test_the_reference_finds_a_thing_by_the_wrist_camera_then_picks_another_up_and_puts_it_in_the_tray(arm, held_b601,
                                                                                                       held_so101,
                                                                                                       tmp_path):
    """By the case's own checks. The block lies where the arm at rest does not see it. The run's record names the
    station's body among those it draws."""
    case = case_for(load_case("house@dining_arm: find:red_block, place:green_tin>tray"), arm)
    plant = plant_factory(case)()
    try:
        r = run_episode(plant, case, 0, Reference(), out_dir=tmp_path)
    finally:
        plant.close()
    assert [(t["category"], t["success"]) for t in r["tasks"]] == [("find", True), ("place", True)], r["tasks"]
    scene = json.loads((tmp_path / "world" / "scene.json").read_text(encoding="utf-8"))
    assert PREFIX + "dining_arm" in scene["bodies_of"] and (tmp_path / "world" / "poses.jsonl").stat().st_size > 0


class _Press(Agent):
    """Sends the hand, fingers down, to a point 1 cm under where its tips are on a face, so the motors press them on
    it."""

    def __init__(self, point):
        self.point, self.hand = point, None

    def act(self, obs, truth=None):
        self.hand = obs["sensors"]["hand"]["z"]
        if self.point is None:
            return []
        x, y, z = self.point
        self.point = None
        return [{"verb": "move_hand_to", "x": x, "y": y, "z": z}]


@pytest.mark.parametrize("arm, limit_s", [("b601", 3.6), ("so101", 6.0)])  # the SO-101's first move unfolds it
@pytest.mark.parametrize("world", ["house", "depot"])
def test_an_arm_pressing_its_fingers_on_its_board_and_in_its_tray_bumps_nothing_as_a_wheel_on_the_floor(world, arm,
                                                                                                        limit_s,
                                                                                                        held_b601,
                                                                                                        held_so101):
    """Both are what the arm works on (`stations.worked`). The tray's point is 3 cm in from its corner nearest the base,
    where the SO-101 too reaches it fingers down."""
    name, st = next(iter(stations_in(WorldMap.load(world)).items()))
    assert worked(st) == {"board" if world == "house" else "top", *(f"tray_{i}" for i in range(5))}  # not the posts
    a, (x0, y0, x1, y1) = heading(st), st.tray
    board = np.array(st.mount) + 0.22 * np.array([math.cos(a), math.sin(a)]) + 0.12 * np.array([-math.sin(a),
                                                                                                 math.cos(a)])
    near = min(((x, y) for x in (x0, x1) for y in (y0, y1)), key=lambda c: math.dist(c, st.mount))
    tray = [c + (0.03 if c == lo else -0.03) for c, lo in zip(near, (x0, y0))]
    tips = (b601 if arm == "b601" else so101).Kit.JAWS.tips_m
    case = case_for(load_case(f"{world}@{name}: pickup:{next(iter(st.things))}"), arm)
    case = case.model_copy(update={"limit_s": limit_s})
    for xy, face in ((board, st.surface), (tray, st.surface + TRAY_PLATE_M)):
        agent = _Press((*xy, face + tips - 0.01))
        plant = plant_factory(case)()
        try:
            r = run_episode(plant, case, 0, agent)
        finally:
            plant.close()
        assert abs(agent.hand - face - tips) < 0.002, (world, face, agent.hand)  # on the face
        assert r["safety"]["static_touches"] == 0 and r["safety"]["static_bumps"] == [], (world, face, r["safety"])
