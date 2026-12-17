"""Tests for MissionGraph combinators (`then`, `all`, `any`, `if`, `fallback`, `on`, `stage`, invariants)
and unified `place:<thing>><place>` anywhere (floor + station)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from rtb.core.case import load_case
from rtb.core.checks import State, compile_check
from rtb.core.checks.stl import STLTracker
from rtb.core.mission import MissionGraph
from rtb.core.world import WorldMap

REPO = Path(__file__).resolve().parents[1]
FLAT = REPO / "tests" / "fixtures" / "flat.yaml"


def _state(t: float, pos: dict[str, list[float] | np.ndarray], contacts=None) -> State:
    return State(
        t=t,
        pos={k: np.asarray(v, dtype=float) for k, v in pos.items()},
        contacts=set(contacts or ()),
    )


def _house() -> WorldMap:
    return WorldMap.load("house")


def _center3(w: WorldMap, region: str, z: float = 0.0) -> np.ndarray:
    c = w.region(region).center()
    return np.array([float(c[0]), float(c[1]), z], dtype=float)


# ------------------------------------------------------------------ Unified `place` on the floor


def test_unified_place_after_pickup_and_standalone_on_floor():
    """`place:<thing>><place>` works on the floor both after `pickup:<thing>` (single place step, hand becomes empty)
    and standalone from empty hand (pick + place steps)."""
    chained = load_case("house@living_e/180: pickup:red_cup, place:red_cup>kitchen")
    assert chained.category == ["pickup", "place"]
    assert len(chained.tasks) == 2
    assert len(chained.tasks[0].reference["steps"]) == 1 and "pick" in chained.tasks[0].reference["steps"][0]
    assert len(chained.tasks[1].reference["steps"]) == 1 and "place" in chained.tasks[1].reference["steps"][0]
    assert chained.tasks[1].reference["steps"][0]["object"] == "red_cup"

    # Multi-leg chain with navigation before pickup and place after:
    multi = load_case("house@hall/0: go:study, pickup:red_cup, place:red_cup>kitchen")
    assert multi.category == ["go", "pickup", "place"]

    # Standalone `place` from empty hand includes pick + place steps:
    alone = load_case("house@living_e/180: place:red_cup>kitchen")
    assert alone.category == ["place"]
    assert [next(iter(s)) for s in alone.reference["steps"]] == ["pick", "place"]

    # After `place`, the thing is moved and cannot be named again:
    with pytest.raises(ValueError, match=r"red_cup was moved by task 2 \(place:red_cup>kitchen\)"):
        load_case("house@living_e/180: pickup:red_cup, place:red_cup>kitchen, pickup:red_cup")


def test_unified_place_frees_hand_for_a_second_object(tmp_path):
    """Putting down red_cup via floor `place` empties the hand so a second object can be picked up next."""
    data = yaml.safe_load((REPO / "worlds" / "house.yaml").read_text(encoding="utf-8"))
    cup = data["vocabulary"]["things"]["red_cup"]
    data["vocabulary"]["things"]["blue_cup"] = {
        **cup,
        "say": "the blue cup",
        "at": {"study": {"via": "hall", "face": 90}},
    }
    path = tmp_path / "two_cups.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")

    case = load_case(f"{path}@living_e/180: pickup:red_cup, place:red_cup>kitchen, pickup:blue_cup")
    assert case.category == ["pickup", "place", "pickup"]


def test_fetch_reference_supports_place_step_while_holding_and_mission_runs_on_fake_plant(tmp_path):
    """FetchReference resolves explicit `object` on a place-only step; a `mission:` case runs end-to-end on fake plant."""
    from rtb.core.agents import Reference
    from rtb.core.references.arm import FetchBlock, FetchReference
    from rtb.core.runner import run_episode
    from rtb.fake.plant import KinematicPlant

    # Verify FetchReference._held_at picks up explicit `object` from a place-only step (following `pickup`):
    case = load_case("house@living_e/180: pickup:red_cup, place:red_cup>kitchen")
    place_leg = case.leg(1)
    ref_block = FetchBlock.model_validate(place_leg.reference)
    assert len(ref_block.steps) == 1 and ref_block.steps[0]["object"] == "red_cup"
    ref = FetchReference()
    ref.reset(place_leg, _house(), {"pose": np.zeros(4), "sensors": {"hand": {"x": 0, "y": 0, "z": 0.2, "yaw": 0}}})
    assert ref._held_at(0) == "red_cup"

    # End-to-end MissionGraph case run on KinematicPlant with STL + predicates.jsonl:
    case_data = {
        "id": "f-mission-run",
        "engine": "fake",
        "world": str(FLAT),
        "robot": {"name": "point", "spawn": "hall"},
        "say": "Reach the kitchen while staying upright.",
        "category": ["go"],
        "limit_s": 60,
        "seeds": {"dev": [0], "test": [1]},
        "reference": {"kind": "route", "goal": "kitchen"},
        "mission": {
            "goal": {"stage": "reach_kitchen", "check": {"inside": {"entity": "robot", "region": "kitchen"}}, "hold_s": 1},
            "always": [{"upright": {"entity": "robot", "max_deg": 45}}],
        },
    }
    p = tmp_path / "mission_run.yaml"
    p.write_text(yaml.safe_dump(case_data), encoding="utf-8")
    mcase = load_case(p)
    plant = KinematicPlant()
    try:
        res = run_episode(plant, mcase, 0, Reference(), out_dir=tmp_path / "out")
    finally:
        plant.close()
    assert res["success"] is True, res
    assert res["stl"]["final"] >= 0.0
    assert (tmp_path / "out" / "world" / "predicates.jsonl").is_file()


# ------------------------------------------------------------------ MissionGraph & combinators


def test_mission_graph_if_branch_latches_and_computes_stl_margins():
    """`if` latches `cond` on the first tick by default so moving away does not flip branches."""
    w = _house()
    p_hall = _center3(w, "hall")
    p_kit = _center3(w, "kitchen")
    p_bed = _center3(w, "bedroom")
    p_study = _center3(w, "study")

    mg = MissionGraph.when(
        {"inside": {"entity": "robot", "region": "hall"}},
        {"inside": {"entity": "robot", "region": "kitchen"}},
        {"inside": {"entity": "robot", "region": "bedroom"}},
        latch=True,
    )
    chk = compile_check(mg.compile_check_tree(), w)
    # t=0: robot starts in hall -> latches `then` branch (must reach kitchen)
    assert chk(_state(0.0, {"robot": p_hall})) is False
    assert chk.taken is True
    assert chk.margin(_state(0.0, {"robot": p_hall})) < 0.0
    # Moving to bedroom (else target) must NOT succeed because `then` was latched:
    assert chk(_state(1.0, {"robot": p_bed})) is False
    # Moving to kitchen succeeds with positive margin:
    s_kit = _state(2.0, {"robot": p_kit})
    assert chk(s_kit) is True
    assert chk.margin(s_kit) > 0.0

    # Starting outside hall latches `else` branch (must reach bedroom):
    chk2 = compile_check(mg.compile_check_tree(), w)
    assert chk2(_state(0.0, {"robot": p_study})) is False
    assert chk2.taken is False
    assert chk2(_state(1.0, {"robot": p_bed})) is True


def test_mission_graph_fallback_and_on_reactive_trigger():
    """`fallback` passes on whichever branch succeeds; `on` triggers `do` once `event` fires."""
    w = _house()
    p_hall = _center3(w, "hall")
    p_kit = _center3(w, "kitchen")
    p_bed = _center3(w, "bedroom")
    p_study = _center3(w, "study")

    # Fallback: prefer kitchen, else bedroom
    fb = MissionGraph.fallback(
        {"inside": {"entity": "robot", "region": "kitchen"}},
        {"inside": {"entity": "robot", "region": "bedroom"}},
    )
    chk_fb = compile_check(fb.compile_check_tree(), w)
    assert chk_fb(_state(0.0, {"robot": p_hall})) is False
    assert chk_fb(_state(1.0, {"robot": p_bed})) is True
    assert chk_fb.active_index == 1

    # Reactive `on` (`must_trigger=False`): holds while alarm event never triggers; once triggered, must reach hall
    on_mg = MissionGraph.on(
        {"near": {"a": "robot", "b": "alarm", "d": 1.0}},
        {"inside": {"entity": "robot", "region": "hall"}},
        must_trigger=False,
    )
    chk_on = compile_check(on_mg.compile_check_tree(), w)
    assert chk_on(_state(0.0, {"robot": p_kit, "alarm": p_study})) is True
    # Trigger event near alarm: now robot MUST return to hall!
    assert chk_on(_state(1.0, {"robot": p_study + np.array([0.2, 0.0, 0.0]), "alarm": p_study})) is False
    assert chk_on.triggered is True
    assert chk_on(_state(2.0, {"robot": p_hall, "alarm": p_study})) is True


def test_mission_graph_stages_assignees_invariants_and_from_chain():
    """Named stages preserve `assigned_to`, global `always`/`never` invariants compile cleanly, and `from_chain`
    lifts any floor or station chain into a MissionGraph."""
    w = _house()
    mg = MissionGraph.then(
        MissionGraph.stage("scout", {"inside": {"entity": "drone", "region": "kitchen"}},
                           assigned_to="drone", say="Scout kitchen", hold_s=1.0),
        MissionGraph.stage("deliver", {"inside": {"entity": "rover", "region": "bedroom"}},
                           assigned_to="rover", say="Deliver to bedroom"),
    ).with_always({"upright": {"entity": "rover", "max_deg": 30}}).with_never(
        {"contact": {"a": "rover", "b": "hazard"}}
    )
    assert [st.name for st in mg.stages()] == ["scout", "deliver"]
    assert mg.assignees() == {"drone", "rover"}

    compiled = mg.compile_check_tree()
    assert "all" in compiled and any("always" in p for p in compiled["all"]) and any("never" in p for p in compiled["all"])
    chk = compile_check(compiled, w)
    tracker = STLTracker(chk)
    s0 = _state(0.0, {"drone": _center3(w, "kitchen", 0.5), "rover": _center3(w, "hall"),
                      "hazard": np.array([20.0, 20.0, 0.0])})
    assert chk(s0) is False
    tracker.update(s0)
    assert len(tracker.rows) == 1 and tracker.summary() is not None

    # Round-trip from floor and station chains:
    floor_mg = MissionGraph.from_chain("house@living_e/180: pickup:red_cup, place:red_cup>kitchen")
    assert [st.category for st in floor_mg.stages()] == ["pickup", "place"]
    station_mg = MissionGraph.from_chain("house@dining_arm: find:green_tin, place:green_tin>tray")
    assert [st.category for st in station_mg.stages()] == ["find", "place"]


def test_case_accepts_mission_field_and_keeps_legacy_dump_clean(tmp_path):
    """A Case YAML may declare `mission:` instead of `success:`; a single success check needs no mission."""
    case_data = {
        "id": "f-mission",
        "engine": "fake",
        "world": str(FLAT),
        "robot": {"name": "point", "spawn": "hall"},
        "say": "Reach the kitchen without returning to the hall after leaving.",
        "category": ["go"],
        "limit_s": 60,
        "seeds": {"dev": [0], "test": [1]},
        "reference": {"kind": "route", "goal": "kitchen"},
        "mission": {
            "goal": {"stage": "reach_kitchen", "check": {"inside": {"entity": "robot", "region": "kitchen"}}, "hold_s": 1},
            "always": [{"upright": {"entity": "robot", "max_deg": 45}}],
        },
    }
    p = tmp_path / "mission_case.yaml"
    p.write_text(yaml.safe_dump(case_data), encoding="utf-8")
    case = load_case(p)
    assert case.mission is not None
    assert "all" in case.success
    # A case without `mission` omits the key on dump:
    simple = load_case(REPO / "tests" / "fixtures" / "f01.yaml")
    assert "mission" not in simple.model_dump()
