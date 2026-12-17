"""Where a case's loose objects start (rtb/core/placement.py): no two on one spot or in one another, on any seed, and a
case with no room for them is refused by name when it is loaded. An engine given two bodies in one another throws them
apart at its first step. That no shipped case's object moved when this rule came in (30 November 2026) was checked by
comparing every case's placements on its own seeds and 0-59, 100-139 and 999, before and after."""

import json

import pytest

from rtb.core.case import load_case
from rtb.core.placement import object_starts
from rtb.core.world import WorldMap

pytestmark = pytest.mark.contract
HOUSE = WorldMap.load("house")
SPOTS = ["living", "study", "bedroom"]


def loaded(tmp_path, *objects: dict, **fields):
    path = tmp_path / "case.yaml"
    path.write_text(json.dumps({
        "id": "things", "engine": "mujoco", "world": "house", "robot": {"name": "lekiwi", "spawn": "hall"},
        "objects": list(objects), "say": "Wait.", "category": ["go"], "success": {"never": {"near": {
            "a": "robot", "b": objects[0]["name"], "d": 0.1}}}, "limit_s": 10, "seeds": {"dev": [0], "test": [1]},
        **fields}), encoding="utf-8")
    return load_case(path)


def starts(case, seed: int) -> dict[str, tuple[float, float]]:
    return {name: at[:2] for name, at in object_starts(case, HOUSE.for_seed(seed), seed).items()}


def test_a_thing_is_never_put_on_the_one_spot_of_another_or_the_last_spot_one_has_left(tmp_path):
    """A station's tin pinned to one place with `at`, the block beside it free to lie at any: and three things where the
    first to be placed may lie at three spots and the others at two of them, so it has to leave them theirs."""
    path = tmp_path / "pinned.yaml"
    path.write_text(json.dumps({"id": "pinned", "world": "house", "robot": {"name": "b601", "spawn": "dining_arm"}, "tasks": [
        "pickup:red_block", "place:red_block>tray", {"pickup": "green_tin", "at": ["dining_arm_ahead"]}]}), encoding="utf-8")
    case = load_case(path)
    box = {"size": [0.1], "mass": 0.1}
    three = loaded(tmp_path, {**box, "name": "a", "at": SPOTS}, {**box, "name": "b", "at": SPOTS[:2]},
                   {**box, "name": "c", "at": SPOTS[:2]})
    ahead = HOUSE.spot("dining_arm_ahead")[:2]
    for seed in range(40):
        at = starts(case, seed)
        assert abs(at["green_tin"] - ahead).max() <= 0.03 < abs(at["red_block"] - ahead).max(), seed
        assert len(set(starts(three, seed).values())) == 3, seed


@pytest.mark.parametrize("objects, why", [
    ([{"at": ["living"]}, {"at": ["living"]}], "no room for it at living on seed 0: it would start in a"),
    ([{"at": SPOTS[:2]}, {"at": "living"}, {"at": SPOTS[:2]}], "object a: no spot of its own on seed 0: .*living, study"),
    ([{"at": "living"}, {"at": "living", "offset": [0.05, 0.0]}], "no room for it at living on seed 0"),
])
def test_things_there_is_no_room_for_are_refused_by_name_when_the_case_is_loaded(tmp_path, objects, why):
    named = [{"name": n, "size": [0.1], "mass": 0.1, **o} for n, o in zip("abc", objects)]
    with pytest.raises(ValueError, match=f"case things: .*{why}"):
        loaded(tmp_path, *named)


def test_things_side_by_side_or_one_above_the_other_are_not_in_one_another(tmp_path):
    """Two planks 2 cm apart, whose bounding circles overlap by 16 cm: their outlines do not. Turned across each other
    they do, and the second is refused. A thing on a spot above another's is clear of it."""
    plank = {"size": [0.2, 0.04, 0.04], "mass": 0.1, "at": "living"}
    beside = {**plank, "name": "b", "offset": [0.0, 0.06]}
    assert len(loaded(tmp_path, {**plank, "name": "a"}, beside).objects) == 2
    with pytest.raises(ValueError, match="object b: no room for it at living on seed 0: it would start in a"):
        loaded(tmp_path, {**plank, "name": "a"}, {**beside, "yaw": 90})
    station = WorldMap.load("house").spot("dining_arm_ahead")
    below = {"name": "a", "size": [0.1], "mass": 0.1, "at": "dining", "offset": [float(v) for v in (
        station[:2] - HOUSE.spot("dining")[:2])]}
    assert len(loaded(tmp_path, below, {**below, "name": "b", "at": "dining_arm_ahead", "offset": [0, 0]}).objects) == 2
