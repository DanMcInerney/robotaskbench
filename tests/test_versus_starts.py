"""Each versus start is fair, or its unfairness is measured. Engine-free: the starts, goals and
references' waypoints on the world's map.

A race's gates play the references, and each reference drives its own lane (its route set off by its own offset), so
the gates see only whether the two lanes are as long as each other. A free agent goes its own way: a start that is
nearer its goal by a straight line, though both lanes are equal, favours the side an agent puts there, and no gate sees
it. So for every race this checks both, each side to its own goal (the region its success check enters, moved with its
start where the case says so): along its reference's lane to where it first enters it, and by the map's shortest way
from its start to the nearest point of it (`WorldMap.travel_m`, through doorways between rooms). A flyer's lane in the
city keeps clear of the painted floors, which are plain to its Flow deck (rtb/robots/crazyflie/sensing.py), so neither
drone flies blind where the other sees.

The duels have no goal place. The hunt's starts and pads mirror each other through the arena's middle on every seed;
the balloon duel's two rooms differ, and every seed is the one start, so its asymmetry is measured and kept here as
figures.
"""

import numpy as np
import pytest

from rtb.blender.city import PAINT
from rtb.core import yamlfile
from rtb.core.agents import Reference
from rtb.core.case import load_case
from rtb.core.footprints import Footprints, obstacle_polygons, segment_polygon_distance
from rtb.core.pairs import VERSUS_CASES
from rtb.core.placement import object_starts
from rtb.core.referee import Referee
from rtb.core.runner import exchange_starts
from rtb.core.world import WORLDS_DIR, WorldMap
from rtb.core.world_layout import layout_of

FAIR_M = 0.03  # two sides' distances to their goals agree to this: a few centimetres, a tick's travel or less
PAINT_CLEAR_M = 0.2  # a flyer's line from the nearest paint: half a zebra's 0.5 m gap, less a little
RACES = sorted(p.stem for p in VERSUS_CASES.glob("*.yaml") if load_case(p).match.kind == "race")


def _goal(side, world):
    """The region a side's success check asks it to be inside, as its referee has it (moved with its start where the
    check says `with_offset`)."""
    check = Referee(side, world, seed=0).success
    while not hasattr(check, "region"):
        check = check.part  # the hold round it
    assert check.entity == side.robot.entity
    return check.region


def _lanes(case) -> dict[str, tuple[list[np.ndarray], object]]:
    """Each side's lane, its start then its reference's waypoints, and its own goal."""
    world = WorldMap.load(case.world)
    lanes = {}
    for side in case.sides():
        start = side.robot.start(world)
        ref = Reference.made_for(side)
        ref.reset(side, world, {"pose": np.array([*start[:2], 0.0]), "t": 0.0})
        lanes[side.robot.entity] = ([np.asarray(start[:2], float)] + [np.asarray(p[:2], float) for p in ref.path],
                                    _goal(side, world))
    return lanes


def _to_entry(points: list[np.ndarray], region) -> float:
    """How far along the polyline it first enters the region's box (slabs, segment by segment)."""
    lo, hi = np.asarray(region.min[:2], float), np.asarray(region.max[:2], float)
    done = 0.0
    for p, q in zip(points, points[1:]):
        d = q - p
        t0, t1 = 0.0, 1.0
        for k in range(2):
            if abs(d[k]) < 1e-12:
                if not lo[k] <= p[k] <= hi[k]:
                    t0, t1 = 1.0, 0.0
            else:
                a, b = sorted(((lo[k] - p[k]) / d[k], (hi[k] - p[k]) / d[k]))
                t0, t1 = max(t0, a), min(t1, b)
        if t0 <= t1:
            return done + t0 * float(np.linalg.norm(d))
        done += float(np.linalg.norm(d))
    raise AssertionError(f"the lane never enters {region}")


def test_every_race_is_checked():
    """The five races, and any race added later, are found by their kind."""
    assert {"sv-race-air", "sv-race", "cv-race-air", "cv-race", "cv-race-long"} <= set(RACES), RACES


@pytest.mark.parametrize("race", RACES)
def test_each_side_is_as_far_from_its_own_goal_by_its_lane_and_by_any_way(race):
    """From each side's start to its own goal: along its reference's lane to where it first enters it (what the gates
    play), and by the map's shortest way to its nearest point (what a free agent can do). Each pair agrees to FAIR_M,
    each is the race's length, not a hop, and the two starts are two lanes, not one. The same with the starts
    exchanged, as the mirror gate plays them (`exchange_starts`): a goal moved with a start goes with it."""
    case = load_case(VERSUS_CASES / f"{race}.yaml")
    world = WorldMap.load(case.world)
    for played in (case, exchange_starts(case)):
        lanes = _lanes(played)
        lane = {side: round(_to_entry(points, goal), 4) for side, (points, goal) in lanes.items()}
        free = {side: round(world.travel_m(points[0], goal), 4) for side, (points, goal) in lanes.items()}
        assert abs(lane["a"] - lane["b"]) < FAIR_M, ("lanes", lane)
        assert abs(free["a"] - free["b"]) < FAIR_M, ("free", free)
        assert min(lane.values()) > 10.0 and min(free.values()) > 10.0, (lane, free)
        starts = [points[0] for points, _ in lanes.values()]
        assert float(np.linalg.norm(starts[0] - starts[1])) > 0.5, starts


def test_neither_drone_s_lane_crosses_paint():
    """Each drone's line, start to goal, keeps PAINT_CLEAR_M from every painted floor (zebra stripes, centre lines)."""
    case = load_case(VERSUS_CASES / "cv-race-air.yaml")
    floors = [f for f in yamlfile.load(WORLDS_DIR / f"{case.world}.yaml")["layout"]["floors"] if f[4] == PAINT]
    assert floors
    for side, (points, _) in _lanes(case).items():
        for p, q in zip(points, points[1:]):
            for s in np.linspace(0.0, 1.0, int(np.linalg.norm(q - p) / 0.02) + 2):
                x, y = p + s * (q - p)
                near = [f for f in floors if f[0] - PAINT_CLEAR_M < x < f[2] + PAINT_CLEAR_M and
                        f[1] - PAINT_CLEAR_M < y < f[3] + PAINT_CLEAR_M]
                assert not near, (side, (round(x, 2), round(y, 2)), near)


def _starts(case, world) -> dict[str, np.ndarray]:
    return {side.robot.entity: np.asarray(side.robot.start(world)[:2], float) for side in case.sides()}


def test_the_hunt_s_starts_and_pads_mirror_on_every_seed():
    """cv-hunt: each drone is as far from the other's start as the other from its, and on every seed as far from each
    pad as the other drone is from the other pad (pad_a is a's near one), so the nearest pad is as near to each."""
    case = load_case(VERSUS_CASES / "cv-hunt.yaml")
    world = WorldMap.load(case.world)
    at = _starts(case, world)
    assert abs(world.travel_m(at["a"], at["b"]) - world.travel_m(at["b"], at["a"])) < FAIR_M
    for seed in case.seeds.dev + case.seeds.test:
        pads = {name: np.asarray(p[:2], float) for name, p in object_starts(case, world, seed).items()}
        d = {(e, pad): world.travel_m(at[e], p) for e in at for pad, p in pads.items()}
        assert abs(d["a", "pad_a"] - d["b", "pad_b"]) < FAIR_M, (seed, d)
        assert abs(d["a", "pad_b"] - d["b", "pad_a"]) < FAIR_M, (seed, d)
        assert d["a", "pad_a"] < d["a", "pad_b"], (seed, d)


# hv-balloon's two starts, as measured by the test below (metres, square metres): each is as far from the other as the
# other from it, and the rest differ. a starts in the living room, b in the dining room, each facing into its own.
BALLOON = {
    "a": {"room": "living", "to_other": 3.62, "to_opening": 2.75, "to_room_edge": 1.6, "clear": 1.02,
          "room_m2": 27.5, "free_m2": 14.7},
    "b": {"room": "dining", "to_other": 3.62, "to_opening": 0.8, "to_room_edge": 0.8, "clear": 0.79,
          "room_m2": 22.5, "free_m2": 10.6},
}
ROBOT_KEEP_M = 0.25  # floor a robot's middle can stand on: this far from everything it could hit


def test_the_balloon_duel_s_starts_are_as_measured():
    """hv-balloon: each start's way to the other's start (fair: the same both ways), and what differs between the
    rooms: the way to the opening between them, to its own room's edge, the clearance from the nearest thing it could
    hit, its room's floor and the part of it a robot's middle can stand on. Kept as figures (BALLOON), so a change to
    the house or the starts shows here."""
    case = load_case(VERSUS_CASES / "hv-balloon.yaml")
    world = WorldMap.load(case.world)
    layout = layout_of(world)
    polys = obstacle_polygons(case, world)
    free = Footprints(polys)
    at = _starts(case, world)
    x, y, w = layout.doors["living_dining"][:3]
    opening = (np.array([x, y - w / 2]), np.array([x, y + w / 2]))
    measured = {}
    for e, p in at.items():
        room = world.room_of(p)
        x0, y0, x1, y1 = layout.rooms[room]
        cells = [(cx, cy) for cx in np.arange(x0 + 0.05, x1, 0.1) for cy in np.arange(y0 + 0.05, y1, 0.1)]
        measured[e] = {
            "room": room,
            "to_other": round(float(world.travel_m(p, at["b" if e == "a" else "a"])), 2),
            "to_opening": round(_point_segment(p, *opening), 2),
            "to_room_edge": round(float(min(p[0] - x0, x1 - p[0], p[1] - y0, y1 - p[1])), 2),
            "clear": round(float(min(segment_polygon_distance(p, p, q) for q in polys)), 2),
            "room_m2": round(float((x1 - x0) * (y1 - y0)), 1),
            "free_m2": round(0.01 * sum(free.free(np.array(c), ROBOT_KEEP_M) for c in cells), 1),
        }
    assert measured["a"]["to_other"] == measured["b"]["to_other"], measured
    assert measured == BALLOON, repr(measured)


def _point_segment(p, a, b) -> float:
    t = float(np.clip(np.dot(p - a, b - a) / np.dot(b - a, b - a), 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * (b - a))))


def test_a_goal_moved_with_a_start_is_a_robot_s(tmp_path):
    """`with_offset` moves a region by a robot's start offset: on anything else it is refused by name."""
    text = (VERSUS_CASES / "sv-race.yaml").read_text(encoding="utf-8")
    old = "{inside: {entity: b, region: cafe_door, with_offset: true}}"
    assert old in text
    text = text.replace(old, "{all: [{inside: {entity: b, region: cafe_door}}, "
                             "{inside: {entity: shopper, region: road, with_offset: true}}]}")
    path = tmp_path / "sv-race.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=r"shopper is no robot, and an inside with_offset"):
        load_case(path)
