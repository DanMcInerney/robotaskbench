"""Continuous STL robustness margins, 5 new check leaves (`each`, `count`, `upright`, `separation`, `joint_state`),
`always`, and 20 Hz `world/predicates.jsonl` recording."""

from __future__ import annotations

import json
import math

import numpy as np

from rtb.core.checks import STLTracker, State, compile_check, leaf_margins
from rtb.core.world import MapFile, Region, WorldMap


def _world() -> WorldMap:
    return WorldMap(MapFile(
        name="mini",
        spots={"start": (0.0, 0.0), "goal": (3.0, 0.0)},
        regions={"zone": Region(min=(2.0, -1.0), max=(4.0, 1.0))},
        edges=[("start", "goal")],
    ))


def test_inside_and_near_and_separation_continuous_margins():
    w = _world()
    c_in = compile_check({"inside": {"entity": "robot", "region": "zone"}}, w)
    c_near = compile_check({"near": {"a": "robot", "b": "box", "d": 0.5}}, w)
    c_sep = compile_check({"separation": {"a": "robot", "b": "person", "min_d": 1.0}}, w)

    # Outside zone by 0.5 m (x=1.5), near box by 0.3 m (gap=0.2 <= 0.5), separated from person by 1.5 m
    s1 = State(t=0.0, pos={"robot": np.array([1.5, 0.0, 0.0]), "box": np.array([1.7, 0.0, 0.0]),
                           "person": np.array([0.0, 0.0, 0.0])})
    assert not c_in(s1) and math.isclose(c_in.margin(s1), -0.5, abs_tol=1e-6)
    assert c_near(s1) and math.isclose(c_near.margin(s1), 0.3, abs_tol=1e-6)
    assert c_sep(s1) and math.isclose(c_sep.margin(s1), 0.5, abs_tol=1e-6)

    # Inside zone centered at (3.0, 0.0) -> 1.0 m margin to nearest wall; too close to person (0.4 m -> -0.6 m)
    s2 = State(t=0.1, pos={"robot": np.array([3.0, 0.0, 0.0]), "box": np.array([1.7, 0.0, 0.0]),
                           "person": np.array([2.6, 0.0, 0.0])})
    assert c_in(s2) and math.isclose(c_in.margin(s2), 1.0, abs_tol=1e-6)
    assert not c_sep(s2) and math.isclose(c_sep.margin(s2), -0.6, abs_tol=1e-6)


def test_upright_and_joint_state_leaves():
    w = _world()
    up = compile_check({"upright": {"entity": "robot", "max_deg": 30.0}}, w)
    js = compile_check({"joint_state": {"entity": "drawer", "joint": "slide", "target": 0.25, "tol": 0.05}}, w)

    s_ok = State(t=0.0, pos={"robot": np.zeros(3), "drawer": np.zeros(3)},
                 extra={"robots": {"robot": {"up_z": 0.98}}, "joints": {"drawer/slide": 0.24}})
    assert up(s_ok) and up.margin(s_ok) > 0.1
    assert js(s_ok) and math.isclose(js.margin(s_ok), 0.04, abs_tol=1e-6)

    s_bad = State(t=0.1, pos={"robot": np.zeros(3), "drawer": np.zeros(3)},
                  extra={"robots": {"robot": {"up_z": 0.5}}, "joints": {"drawer/slide": 0.0}})
    assert not up(s_bad) and up.margin(s_bad) < 0.0
    assert not js(s_bad) and math.isclose(js.margin(s_bad), -0.20, abs_tol=1e-6)


def test_each_count_and_always_combinators_stl_semantics():
    w = _world()
    ctx = {"objects": {"a": {"red"}, "b": {"red"}, "c": {"red"}}}
    c_each = compile_check({"each": {"entities": ["a", "b"], "check": {"inside": {"entity": "$", "region": "zone"}}}}, w, ctx)
    c_count = compile_check({"count": {"tag": "red", "at_least": 2, "check": {"inside": {"entity": "$", "region": "zone"}}}}, w, ctx)
    c_always = compile_check({"always": {"separation": {"a": "robot", "b": "person", "min_d": 0.5}}}, w, ctx)

    # a inside (margin +0.8), b inside (margin +0.2), c outside (margin -1.0)
    s0 = State(t=0.0, pos={
        "robot": np.array([0.0, 0.0, 0.0]), "person": np.array([1.0, 0.0, 0.0]),
        "a": np.array([3.0, 0.2, 0.0]), "b": np.array([2.2, 0.0, 0.0]), "c": np.array([1.0, 0.0, 0.0]),
    })
    assert c_each(s0) and math.isclose(c_each.margin(s0), 0.2, abs_tol=1e-6)
    assert c_count(s0) and math.isclose(c_count.margin(s0), 0.2, abs_tol=1e-6)  # 2nd largest of (+0.8, +0.2, -1.0)
    assert c_always(s0) and math.isclose(c_always.margin(s0), 0.5, abs_tol=1e-6)

    # Violate separation on tick 1, then recover on tick 2 -> `always` stays False with negative min margin!
    s1 = State(t=0.1, pos={**s0.pos, "person": np.array([0.2, 0.0, 0.0])})
    assert not c_always(s1) and math.isclose(c_always.margin(s1), -0.3, abs_tol=1e-6)
    s2 = State(t=0.2, pos={**s0.pos, "person": np.array([5.0, 0.0, 0.0])})
    assert not c_always(s2) and math.isclose(c_always.margin(s2), -0.3, abs_tol=1e-6)


def test_stl_tracker_samples_at_20hz_and_identifies_worst_leaf():
    w = _world()
    check = compile_check({"all": [
        {"inside": {"entity": "robot", "region": "zone"}},
        {"upright": {"entity": "robot", "max_deg": 20.0}},
    ]}, w)
    tracker = STLTracker(check, hz=20.0)
    for k in range(21):  # 0.00 to 0.20 at 100 Hz -> should sample ~5 rows at 20 Hz
        t = k * 0.01
        s = State(t=t, pos={"robot": np.array([1.0 + t * 5.0, 0.0, 0.0])},
                  extra={"robots": {"robot": {"up_z": 1.0}}})
        check(s)
        tracker.update(s)
    assert 4 <= len(tracker.rows) <= 6
    summary = tracker.summary()
    assert summary is not None
    assert summary["min"] < 0.0 and summary["final"] >= 0.0
    assert summary["worst_leaf"]["name"] == "inside(robot,zone)"
    assert summary["worst_leaf"]["t"] == 0.0
    assert "inside(robot,zone)" in leaf_margins(check, s)


def test_fake_episode_writes_predicates_jsonl_and_stl_summary(tmp_path):
    from pathlib import Path

    from rtb.core.agents import Reference
    from rtb.core.case import load_case
    from rtb.core.runner import run_episode
    from rtb.fake.plant import KinematicPlant

    case = load_case(Path(__file__).parent / "fixtures" / "f01.yaml").model_copy(update={"movers": []})
    res = run_episode(KinematicPlant(), case, seed=0, agent=Reference(), out_dir=tmp_path)
    assert res["success"] is True
    assert "stl" in res and res["stl"]["final"] >= 0.0
    pred = tmp_path / "world" / "predicates.jsonl"
    assert pred.exists()
    lines = [json.loads(ln) for ln in pred.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) > 5 and "rho" in lines[0] and "leaves" in lines[0]


def test_pending_samples_do_not_latch_a_branch_break_an_invariant_or_arm_a_sequence():
    world = _world()
    parked = {"parked": {"entity": "robot"}}
    later = {"after": {"seconds": 10}}
    checks = [compile_check(tree, world) for tree in (
        {"if": {"cond": parked, "then": later}},
        {"always": parked},
        {"never": parked},
        {"then": [{"after": {"seconds": 0}}, parked]},
    )]

    def tick(t, x):
        s = State(t=t, pos={"robot": np.array([x, 0., 0.])})
        return [check.sample(s) for check in checks]

    assert tick(0, 0) == [None, None, None, False]
    assert tick(.05, 0) == [False, True, False, None]
    assert tick(.10, 0) == [False, True, False, False]
    assert tick(.50, 0) == [False, None, False, None]  # a gap is also inconclusive
    assert tick(.55, 0) == [False, True, False, False]
    assert tick(.60, .1) == [False, False, False, False]
    assert tick(.65, .1) == [False, False, False, True]
