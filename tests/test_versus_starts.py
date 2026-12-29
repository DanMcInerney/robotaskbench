"""Each race's starts are fair (cases/versus.yaml), on the world's map with no engine. The gates play the references,
each down its own lane, so they see only whether the lanes are as long as each other. A free agent goes its own way: a
start nearer its goal by a straight line favours its side, and no gate sees it."""

import numpy as np
import pytest

from rtb.core.agents import Reference
from rtb.core.case import load_case
from rtb.core.pairs import VERSUS_CASES
from rtb.core.referee import Referee
from rtb.core.runner import exchange_starts
from rtb.core.world import WorldMap

FAIR_M = 0.03  # two sides' distances to their goals agree to this: a few centimetres, a tick's travel or less
RACES = sorted(p.stem for p in VERSUS_CASES.glob("*.yaml") if load_case(p).match.kind == "race")


def _goal(side, world):
    """The region a side's success check asks it to be inside, moved with its start where the check says
    `with_offset`."""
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
    """How far along the polyline it first enters the region's box."""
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
    assert {"sv-race", "cv-race", "cv-race-long"} <= set(RACES), RACES


@pytest.mark.parametrize("race", RACES)
def test_each_side_is_as_far_from_its_own_goal_by_its_lane_and_by_any_way(race):
    """By the map's shortest way too, and with the starts exchanged, as the mirror gate plays them."""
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


def test_a_goal_moved_with_a_start_is_a_robot_s(tmp_path):
    text = (VERSUS_CASES / "sv-race.yaml").read_text(encoding="utf-8")
    old = "{inside: {entity: b, region: cafe_door, with_offset: true}}"
    assert old in text
    text = text.replace(old, "{all: [{inside: {entity: b, region: cafe_door}}, "
                             "{inside: {entity: shopper, region: road, with_offset: true}}]}")
    path = tmp_path / "sv-race.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=r"shopper is no robot, and an inside with_offset"):
        load_case(path)
