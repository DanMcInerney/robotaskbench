"""Tests for Phase 3.4: mount-point attachments, privileged World Tick API (`ArenaRule`),
custom Python arena rules (~20 lines), and ALL 12 built-in data-driven game templates."""

from __future__ import annotations

from pathlib import Path

import pytest

from rtb.arena import EQUIPMENT, ROBOT_MOUNTS, TEMPLATES, resolve_mount
from rtb.core.agents import Agent
from rtb.core.case import Case, load_case
from rtb.core.runner import run_roster
from rtb.core.world import WorldMap
from rtb.fake.plant import KinematicPlant


class _Waypoints(Agent):
    def __init__(self, name: str, points: list[tuple[float, float]]):
        self.name = name
        self.points = points
        self._idx = 0

    def reset(self, case, world, obs) -> None:
        self._idx = 0

    def act(self, obs, state=None):
        if self._idx >= len(self.points):
            return [{"verb": "stop"}]
        tx, ty = self.points[self._idx]
        px, py = float(obs["pose"][0]), float(obs["pose"][1])
        if ((px - tx) ** 2 + (py - ty) ** 2) ** 0.5 < 0.25:
            self._idx += 1
            if self._idx >= len(self.points):
                return [{"verb": "stop"}]
            tx, ty = self.points[self._idx]
        return [{"verb": "move_to_point", "x": tx, "y": ty}]


class _Idle(Agent):
    def __init__(self, name: str = "idle"):
        self.name = name

    def act(self, obs, state=None):
        return []


def _xy(spot: str) -> tuple[float, float]:
    w = WorldMap.load("house")
    p = w.spot(spot)
    return (float(p[0]), float(p[1]))


def _make_arena_case(cid: str, roster: list[dict], arena: dict, limit_s: float = 15.0) -> Case:
    return Case.model_validate({
        "id": cid,
        "engine": "fake",
        "world": "house",
        "say": f"Arena test {cid}.",
        "category": ["go"],
        "seeds": {"dev": [0]},
        "limit_s": limit_s,
        "roster": roster,
        "arena": arena,
    })


def test_mount_point_registry_and_validation():
    assert len(TEMPLATES) == 12
    assert {"top_deck", "front_bumper", "mast"}.issubset(ROBOT_MOUNTS["turtlebot3"])
    assert "wrist" in ROBOT_MOUNTS["so101"]
    assert "payload_bay" in ROBOT_MOUNTS["crazyflie"]
    assert {"flag", "beacon", "bumper", "balloon", "needle", "cargo_hook", "sensor_pod"}.issubset(EQUIPMENT)

    site, eq = resolve_mount("lekiwi", "flag")
    assert site.name == "mast" and eq.mass_g == 8.0

    site_cf, eq_cf = resolve_mount("crazyflie", "cargo_hook")
    assert site_cf.name == "payload_bay" and eq_cf.mass_g <= site_cf.max_mass_g

    # Incompatible mount (SO-101 has no front_bumper) raises cleanly
    with pytest.raises(ValueError, match="no 'front_bumper' mount"):
        resolve_mount("so101", "bumper")

    # Mass limit check (Crazyflie mast limit 10g, bumper doesn't mount anyway, test unknown)
    with pytest.raises(ValueError, match="unknown equipment"):
        resolve_mount("turtlebot3", "jetpack")


@pytest.mark.parametrize("finish_all", [False, True])
def test_template_01_race_full_podium(finish_all):
    case = _make_arena_case(
        "t-race",
        [
            {"id": "r1", "robot": "point", "spawn": "hall"},
            {"id": "r2", "robot": "point", "spawn": "hall"},
            {"id": "r3", "robot": "point", "spawn": "hall"},
            {"id": "r4", "robot": "point", "spawn": "hall"},
        ],
        {"template": "race", "checkpoints": ["living", "dining"], "radius_m": 0.6, "finish_all": finish_all},
        limit_s=15.0,
    )
    rec = run_roster(
        KinematicPlant(max_speed=2.0),
        case,
        seed=0,
        agents={
            "r1": _Waypoints("fast", [_xy("living"), _xy("dining")]),
            "r2": _Waypoints("mid", [_xy("living")]),
            "r3": _Idle("slow3"),
            "r4": _Idle("slow4"),
        },
    )
    assert rec["outcome"] == "r1"
    assert rec["arena"]["template"] == "race"
    assert rec["arena"]["winner"] == "r1"
    finish = rec["arena"]["details"]["finish_t"]["r1"]
    assert rec["winner_score"] == round(1 - 0.05 * finish / rec["limit_s"], 4)
    assert rec["decided_t"] == (15 if finish_all else finish)
    assert rec["arena"]["podium"][0] == "r1"
    assert rec["arena"]["podium"][1] == "r2"
    assert len(rec["arena"]["podium"]) == 4


class _WaitThenGo(Agent):
    def __init__(self, name: str, wait_for: str, goal_xy: tuple[float, float], handoff_m: float = 0.8):
        self.name = name
        self.wait_for = wait_for
        self.goal_xy = goal_xy
        self.handoff_m = handoff_m
        self._go = False

    def act(self, obs, state=None):
        if not self._go and state is not None and self.wait_for in state.pos:
            px, py = float(obs["pose"][0]), float(obs["pose"][1])
            ox, oy = float(state.pos[self.wait_for][0]), float(state.pos[self.wait_for][1])
            if ((px - ox) ** 2 + (py - oy) ** 2) ** 0.5 <= self.handoff_m:
                self._go = True
        if self._go:
            return [{"verb": "move_to_point", "x": self.goal_xy[0], "y": self.goal_xy[1]}]
        return []


def test_template_02_relay():
    case = _make_arena_case(
        "t-relay",
        [
            {"id": "b1", "robot": "point", "team": "blue", "spawn": "hall"},
            {"id": "b2", "robot": "point", "team": "blue", "spawn": "living"},
            {"id": "r1", "robot": "point", "team": "red", "spawn": "study"},
        ],
        {
            "template": "relay",
            "handoff_m": 1.0,
            "stages": [
                {"team": "blue", "entity": "b1", "target": "living"},
                {"team": "blue", "entity": "b2", "target": "dining"},
                {"team": "red", "entity": "r1", "target": "kitchen"},
            ],
        },
    )
    rec = run_roster(
        KinematicPlant(max_speed=2.0),
        case,
        seed=0,
        agents={
            "b1": _Waypoints("b1", [_xy("living")]),
            "b2": _WaitThenGo("b2", "b1", _xy("dining"), handoff_m=0.8),
            "r1": _Idle("r1"),
        },
    )
    assert rec["outcome"] == "blue"
    assert rec["arena"]["winner"] == "blue"


def test_template_03_tag():
    case = _make_arena_case(
        "t-tag",
        [
            {"id": "chaser", "robot": "point", "spawn": "hall"},
            {"id": "runner", "robot": "point", "spawn": "living"},
        ],
        {"template": "tag", "chasers": ["chaser"], "tag_m": 0.6},
    )
    rec = run_roster(
        KinematicPlant(max_speed=2.0),
        case,
        seed=0,
        agents={"chaser": _Waypoints("chaser", [_xy("living")]), "runner": _Idle("runner")},
    )
    assert rec["outcome"] == "chaser"
    assert "runner" in rec["arena"]["details"]["tagged"]


def test_template_04_ctf():
    case = _make_arena_case(
        "t-ctf",
        [
            {"id": "b1", "robot": "point", "team": "blue", "spawn": "hall"},
            {"id": "r1", "robot": "point", "team": "red", "spawn": "bedroom"},
        ],
        {
            "template": "ctf",
            "flags": {"blue": "hall", "red": "living"},
            "bases": {"blue": "hall", "red": "bedroom"},
            "capture_m": 0.6,
            "score_to_win": 1,
        },
    )
    rec = run_roster(
        KinematicPlant(max_speed=2.5),
        case,
        seed=0,
        agents={"b1": _Waypoints("b1", [_xy("living"), _xy("hall")]), "r1": _Idle("r1")},
    )
    assert rec["outcome"] == "blue"
    assert rec["arena"]["scores"]["blue"] == 1.0
    assert rec["winner_score"] == round(1 - 0.05 * rec["decided_t"] / rec["limit_s"], 4)


def test_template_05_sumo():
    case = _make_arena_case(
        "t-sumo",
        [
            {"id": "s1", "robot": "point", "spawn": "living"},
            {"id": "s2", "robot": "point", "spawn": "living"},
        ],
        {"template": "sumo", "ring_center": "living", "ring_radius_m": 1.2},
    )
    # s2 drives outside the ring; s1 stays inside -> s1 wins
    rec = run_roster(
        KinematicPlant(max_speed=2.0),
        case,
        seed=0,
        agents={"s1": _Idle("s1"), "s2": _Waypoints("s2", [_xy("dining")])},
    )
    assert rec["outcome"] == "s1"
    assert rec["arena"]["podium"] == ["s1", "s2"]


def test_template_06_koth():
    case = _make_arena_case(
        "t-koth",
        [
            {"id": "k1", "robot": "point", "spawn": "hall"},
            {"id": "k2", "robot": "point", "spawn": "study"},
        ],
        {"template": "koth", "hill_spot": "living", "hill_radius_m": 1.0, "score_to_win": 1.0},
    )
    rec = run_roster(
        KinematicPlant(max_speed=2.5),
        case,
        seed=0,
        agents={"k1": _Waypoints("k1", [_xy("living")]), "k2": _Idle("k2")},
    )
    assert rec["outcome"] == "k1"
    assert rec["arena"]["scores"]["k1"] >= 1.0


def test_template_07_escort():
    case = _make_arena_case(
        "t-escort",
        [
            {"id": "vip", "robot": "point", "team": "escort", "spawn": "hall"},
            {"id": "bad", "robot": "point", "team": "interceptors", "spawn": "bedroom"},
        ],
        {"template": "escort", "vip": "vip", "goal": "living", "interceptors": ["bad"]},
    )
    rec = run_roster(
        KinematicPlant(max_speed=2.0),
        case,
        seed=0,
        agents={"vip": _Waypoints("vip", [_xy("living")]), "bad": _Idle("bad")},
    )
    assert rec["outcome"] == "escort"


def test_template_08_pursuit():
    case = _make_arena_case(
        "t-pursuit",
        [
            {"id": "p", "robot": "point", "spawn": "hall"},
            {"id": "e", "robot": "point", "spawn": "bedroom"},
        ],
        {"template": "pursuit", "pursuers": ["p"], "evaders": ["e"], "catch_m": 0.5},
        limit_s=1.0,
    )
    # Evader survives until limit -> evader wins
    rec = run_roster(
        KinematicPlant(max_speed=1.0),
        case,
        seed=0,
        agents={"p": _Idle("p"), "e": _Idle("e")},
    )
    assert rec["outcome"] == "e"
    assert rec["winner_score"] == 1.0


def test_template_09_shared_carry():
    case = _make_arena_case(
        "t-carry",
        [
            {"id": "c1", "robot": "point", "team": "coop", "spawn": "hall"},
            {"id": "c2", "robot": "point", "team": "coop", "spawn": "hall"},
        ],
        {
            "template": "shared_carry",
            "carriers": ["c1", "c2"],
            "goal": "living",
            "min_carriers": 2,
            "max_carrier_dist_m": 1.0,
            "team": "coop",
        },
    )
    rec = run_roster(
        KinematicPlant(max_speed=2.0),
        case,
        seed=0,
        agents={"c1": _Waypoints("c1", [_xy("living")]), "c2": _Waypoints("c2", [_xy("living")])},
    )
    assert rec["outcome"] == "coop"
    assert rec["arena"]["details"]["delivered"] is True


def test_template_10_cooperative_all():
    case = _make_arena_case(
        "t-coop-all",
        [
            {"id": "a1", "robot": "point", "team": "squad", "spawn": "hall"},
            {"id": "a2", "robot": "point", "team": "squad", "spawn": "living"},
        ],
        {
            "template": "cooperative_all",
            "team": "squad",
            "goals": [
                {"inside": {"entity": "a1", "region": "living"}},
                {"inside": {"entity": "a2", "region": "dining"}},
            ],
        },
    )
    rec = run_roster(
        KinematicPlant(max_speed=2.5),
        case,
        seed=0,
        agents={"a1": _Waypoints("a1", [_xy("living")]), "a2": _Waypoints("a2", [_xy("dining")])},
    )
    assert rec["outcome"] == "squad"
    assert rec["arena"]["scores"]["squad"] == 1.0


def test_template_11_last_standing():
    case = _make_arena_case(
        "t-last-standing",
        [
            {"id": "u1", "robot": "point", "spawn": "living"},
            {"id": "u2", "robot": "point", "spawn": "living"},
        ],
        {"template": "last_standing", "bounds_region": "living"},
    )
    rec = run_roster(
        KinematicPlant(max_speed=2.0),
        case,
        seed=0,
        agents={"u1": _Idle("u1"), "u2": _Waypoints("u2", [_xy("dining")])},
    )
    assert rec["outcome"] == "u1"
    assert rec["arena"]["podium"] == ["u1", "u2"]


def test_template_12_score_at_limit():
    case = _make_arena_case(
        "t-score-limit",
        [
            {"id": "p1", "robot": "point", "spawn": "hall"},
            {"id": "p2", "robot": "point", "spawn": "bedroom"},
        ],
        {
            "template": "score_at_limit",
            "collectibles": [{"id": "gem", "spot": "living", "points": 5.0, "radius_m": 0.6}],
            "zones": [{"region": "living", "points_per_s": 2.0}],
        },
        limit_s=4.0,
    )
    rec = run_roster(
        KinematicPlant(max_speed=2.5),
        case,
        seed=0,
        agents={"p1": _Waypoints("p1", [_xy("living")]), "p2": _Idle("p2")},
    )
    assert rec["outcome"] == "p1"
    assert rec["arena"]["scores"]["p1"] >= 5.0
    assert rec["winner_score"] == 1.0
    assert rec["arena"]["podium"] == ["p1", "p2"]


def test_custom_python_arena_rule_in_20_lines(tmp_path: Path):
    """A custom multi-robot game written in ~20 lines of Python loads from external YAML and runs cleanly."""
    rule_py = tmp_path / "hot_potato.py"
    rule_py.write_text(
        """from rtb.arena.tick_api import ArenaRule

class ProximitySprint(ArenaRule):
    template = "proximity_sprint"

    def on_reset(self, ctx):
        self.target = ctx.spot(self.params["target"])
        self.best = {e: 0.0 for e in ctx.entities}

    def on_tick(self, ctx, state, dt):
        for e in ctx.entities:
            d = ctx.distance(e, self.target, xy=True)
            self.best[e] = max(self.best[e], 1.0 / (1.0 + d))
            if d <= float(self.params.get("radius_m", 0.5)):
                self.finish(e, ctx.t)
                return

    def scores(self):
        return dict(self.best)
""",
        encoding="utf-8",
    )
    case_yaml = tmp_path / "sprint.yaml"
    case_yaml.write_text(
        """id: custom-sprint
engine: fake
world: house
say: Custom Python arena game.
category: [go]
seeds: {dev: [0]}
limit_s: 15.0
roster:
  - id: a
    robot: point
    spawn: hall
  - id: b
    robot: point
    spawn: bedroom
arena:
  kind: python
  module: ./hot_potato.py
  class: ProximitySprint
  target: living
  radius_m: 0.6
""",
        encoding="utf-8",
    )
    case = load_case(case_yaml)
    rec = run_roster(
        KinematicPlant(max_speed=2.5),
        case,
        seed=0,
        agents={"a": _Waypoints("a", [_xy("living")]), "b": _Idle("b")},
    )
    assert rec["outcome"] == "a"
    assert rec["arena"]["template"] == "proximity_sprint"
    assert rec["winner_score"] == round(1 - 0.05 * rec["decided_t"] / rec["limit_s"], 4)
    assert rec["arena"]["podium"][0] == "a"
