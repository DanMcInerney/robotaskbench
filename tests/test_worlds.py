"""The world maps against what they describe, one test per world that has rules of its own (the checks every layout
world gets, test_layout_worlds.py, cover the rest): a layout world's refusal of options it does not know, the
street's one crossing and one blue door."""

from pathlib import Path

import numpy as np
import pytest
from casefiles import case as cached_case

from rtb.core.layout import wall_boxes
from rtb.core.world import WorldMap
from rtb.core.world_layout import layout_of

ROOT = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.contract


def test_a_layout_world_refuses_case_options_it_does_not_know():
    pytest.importorskip("mujoco")
    from rtb.mujoco.plant import MujocoPlant

    case = cached_case(ROOT / "tests" / "fixtures" / "w01.yaml").model_copy(update={"options": {"lights": "evening"}})
    with pytest.raises(ValueError, match="unknown case options"):
        MujocoPlant().reset(case, 0)


def test_mujoco_refuses_a_scripted_point_without_a_physical_adapter():
    pytest.importorskip("mujoco")
    from rtb.mujoco.plant import MujocoPlant

    case = cached_case(ROOT / "tests" / "fixtures" / "w01.yaml")
    point = cached_case(ROOT / "tests" / "fixtures" / "r05.yaml").scripted[0]
    with pytest.raises(ValueError, match="no MuJoCo adapter for robot 'point'"):
        MujocoPlant().build(case.model_copy(update={"robots": [case.robot, point]}), 0)


def test_the_streets_graph_crosses_the_road_only_at_the_crosswalk_and_only_one_door_is_blue():
    world = WorldMap.load("street")
    layout = layout_of(world)
    road, crosswalk = world.regions["road"], world.regions["crosswalk"]
    for a, b in world.graph.edges:
        pa, pb = world.spot(a)[:2], world.spot(b)[:2]
        for t in np.linspace(0, 1, 101):
            p = pa + t * (pb - pa)
            assert not road.contains(p) or crosswalk.contains(p), f"edge {a}-{b} crosses the road at {p.round(2)}"
    leaves = {b.name.split("_", 3)[-1]: b.material for b in wall_boxes(layout) if b.part == "door"}
    assert len(leaves) == len(layout.doors)
    blue = [n for n, m in leaves.items() if m.startswith("rgb:") and
            (lambda r, g, bl: bl > 0.4 and bl > 2 * r and bl > 2 * g)(*map(float, m[4:].split(",")))]
    assert blue == ["blue_door"], leaves
