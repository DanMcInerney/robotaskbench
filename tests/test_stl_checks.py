"""How far each check is from turning over: its margin beside its verdict, and the record of both through a run."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from rtb.core.agents import Reference
from rtb.core.case import load_case
from rtb.core.checks import STLTracker, State, compile_check, leaf_margins
from rtb.core.runner import run_episode
from rtb.core.world import MapFile, Region, WorldMap
from rtb.fake.plant import KinematicPlant

WORLD = WorldMap(MapFile(
    name="mini", spots={"start": (0.0, 0.0), "goal": (3.0, 0.0)}, edges=[("start", "goal")],
    regions={"zone": Region(min=(2.0, -1.0), max=(4.0, 1.0)), "pad": Region(min=(2.0, -1.0, 0.0), max=(4.0, 1.0, 6.5)),
             "deck": Region(min=(2.0, -1.0, 0.3), max=(4.0, 1.0, 2.5))}))
IN_ZONE = {"inside": {"entity": "robot", "region": "zone"}}
EACH_IN = {"inside": {"entity": "$", "region": "zone"}}
SLIDE = {"joint_state": {"entity": "drawer", "joint": "slide", "target": 0.25, "tol": 0.05}}
UPRIGHT = {"upright": {"entity": "robot", "max_deg": 30.0}}
RED = {"objects": {name: {"red"} for name in ("a", "b", "c")}}
CUPS = {"a": [3.0, 0.2], "b": [2.2], "c": [1.0]}  # 0.8 m and 0.2 m in, and 1 m out
# either way round, as a fork is the same turned by 180 degrees
FORK = {"aligned": {"entity": "fork", "yaw_deg": 90.0, "tol_deg": 15.0, "symmetry_deg": 180.0}}
SPOON = {"aligned": {"entity": "spoon", "with_entity": "knife", "tol_deg": 12.0, "symmetry_deg": 180.0}}
RIGHT_OF = {"relative": {"a": "spoon", "b": "knife", "axis": "x", "min_m": 0.03}}


def _at(t: float = 0.0, extra: dict | None = None, **pos) -> State:
    return State(t=t, pos={name: np.array([*p, 0.0, 0.0][:3]) for name, p in pos.items()}, extra=extra or {})


def _turned(**yaw_deg) -> State:
    turned = {name: {"yaw": math.radians(deg)} for name, deg in yaw_deg.items()}
    return _at(**dict.fromkeys(yaw_deg, [0.0]), extra={"objects": turned})


@pytest.mark.parametrize("check, state, margin", [
    (IN_ZONE, _at(robot=[1.5]), -0.5),
    (IN_ZONE, _at(robot=[3.0]), 1.0),  # to the nearest wall
    ({"near": {"a": "robot", "b": "box", "d": 0.5}}, _at(robot=[1.5], box=[1.7]), 0.3),
    (SLIDE, _at(extra={"objects": {"drawer": {"joints": {"slide": 0.24}}}}), 0.04),
    (SLIDE, _at(extra={"objects": {"drawer": {"joints": {"slide": 0.0}}}}), -0.20),
    (UPRIGHT, _at(extra={"robots": {"robot": {"up_z": 0.98}}}), 0.98 - math.cos(math.radians(30))),
    (UPRIGHT, _at(extra={"robots": {"robot": {"up_z": 0.5}}}), 0.5 - math.cos(math.radians(30))),
    ({"each": {"entities": ["a", "b"], "check": EACH_IN}}, _at(**CUPS), 0.2),
    ({"count": {"tag": "red", "at_least": 2, "check": EACH_IN}}, _at(**CUPS), 0.2),
    ({"count": {"tag": "red", "at_least": 3, "check": EACH_IN}}, _at(**CUPS), -1.0),
    (FORK, _turned(fork=10), math.radians(-65)),
    (FORK, _turned(fork=-85), math.radians(10)),
    (SPOON, _turned(spoon=88, knife=-94), math.radians(10)),
    (RIGHT_OF, _at(spoon=[2.50], knife=[2.55]), -0.08),
    (RIGHT_OF, _at(spoon=[2.62], knife=[2.55]), 0.04),
    # a landed body rests a hair into the ground it stands on, and is in the place that starts there
    ({"inside": {"entity": "robot", "region": "pad"}}, _at(robot=[3.0, 0.0, -0.0002]), 1.0),
    ({"inside": {"entity": "robot", "region": "deck"}}, _at(robot=[3.0, 0.0, -0.0002]), -0.3),
])
def test_a_checks_margin_is_how_far_it_is_from_turning_over(check, state, margin):
    check = compile_check(check, WORLD, RED)
    assert check(state) is (margin >= 0) and check.margin(state) == pytest.approx(margin, abs=1e-3)


def test_a_thing_to_be_seen_whole_is_not_seen_while_its_top_is_hidden():
    camera = {"pose": [1.5, 2.5, 0.15, 0, 0, -1, -1, 0, 0, 0, 1, 0], "fovy": 60.0, "aspect": 4 / 3}  # looks along +x
    state = State(t=1.0, pos={"robot": (1.5, 2.5, 0.05), "tree": (4.5, 2.5, 1.1)}, radius={"robot": 0.15, "tree": 0.55},
                  extra={"cameras": {"front": camera},
                         "sight": {"tree": {"span": (0.18, 2.16), "clear": {"front": [True, True, False]}}}})
    look = {"entity": "tree", "max_m": 5.0}
    assert compile_check({"in_view": look}, WORLD)(state)
    assert not compile_check({"in_view": {**look, "full": True}}, WORLD)(state)


def test_always_stays_broken_at_its_worst_margin():
    always = compile_check({"always": {"near": {"a": "robot", "b": "person", "d": 1.5}}}, WORLD)
    seen = [(always(s), round(always.margin(s), 6))
            for s in (_at(0.1 * k, robot=[0.0], person=[x]) for k, x in enumerate((1.0, 1.8, 0.2)))]
    assert seen == [(True, 0.5), (False, -0.3), (False, -0.3)]


def test_the_margins_are_sampled_at_20_hz_and_name_the_worst_leaf():
    check = compile_check({"all": [IN_ZONE, UPRIGHT]}, WORLD)
    tracker = STLTracker(check)
    for k in range(21):  # 0.2 s at 100 Hz
        s = _at(k * 0.01, {"robots": {"robot": {"up_z": 1.0}}}, robot=[1.0 + k * 0.05])
        check(s)
        tracker.update(s)
    summary = tracker.summary()
    assert 4 <= len(tracker.rows) <= 6 and summary["min"] < 0.0 <= summary["final"]
    assert (summary["worst_leaf"]["name"], summary["worst_leaf"]["t"]) == ("inside(robot,zone)", 0.0)
    assert "inside(robot,zone)" in leaf_margins(check, s)


def test_a_run_keeps_its_margins(tmp_path):
    case = load_case(Path(__file__).parent / "fixtures" / "f01.yaml").model_copy(update={"movers": []})
    result = run_episode(KinematicPlant(), case, seed=0, agent=Reference(), out_dir=tmp_path)
    assert result["success"] is True and result["stl"]["final"] >= 0.0
    rows = [json.loads(line) for line in (tmp_path / "world" / "predicates.jsonl").read_text().splitlines()]
    assert len(rows) > 5 and {"rho", "leaves"} <= set(rows[0])


def test_pending_samples_do_not_break_an_invariant_or_arm_a_sequence():
    parked = {"parked": {"entity": "robot"}}
    checks = [compile_check(tree, WORLD) for tree in (
        {"always": parked}, {"never": parked}, {"then": [{"after": {"seconds": 0}}, parked]})]
    for t, x, expected in ((0, 0, [None, None, False]), (.05, 0, [True, False, None]), (.10, 0, [True, False, False]),
                           (.50, 0, [None, False, None]),  # a gap is also inconclusive
                           (.55, 0, [True, False, False]), (.60, .1, [False, False, False]),
                           (.65, .1, [False, False, True])):
        assert [check.sample(_at(t, robot=[x])) for check in checks] == expected, t
