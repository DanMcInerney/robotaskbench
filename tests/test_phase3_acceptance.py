"""Phase 3 End-to-End Acceptance Proof Suite:
1. Live MuJoCo 4-robot heterogeneous cooperative handoff (2 Crazyflies + 1 LeKiwi + 1 bolted SO-101)
   in ONE MjSpec with GCD multi-rate stepping and world-shaped MuJoCo raycast `RadioMedium`.
2. 4 distinct solvers competing in a 4-robot `race` and `sumo` + `koth` battle with full 4-place podiums,
   OpenSkill standings, and Melting-Pot cross-play matrix.
3. All 8 existing shipped versus matches (`cases/versus/*.yaml`) load and preserve their contracts unchanged.
"""

from __future__ import annotations

import contextlib
import json
import math
from pathlib import Path

from rtb.bench.tournament import run_tournament
from rtb.core.agents import Agent
from rtb.core.case import Case, load_case
from rtb.core.references.station import StationReference
from rtb.core.runner import run_match, run_roster
from rtb.core.world import WorldMap
from rtb.fake.plant import KinematicPlant
from rtb.mujoco.plant import MujocoPlant

REPO = Path(__file__).resolve().parents[1]


class _Scout1Agent(Agent):
    """Crazyflie #1: takes off in living room, climbs to hover, and radios scout_2 over world-shaped radio."""

    name = "scout_1_agent"

    def __init__(self):
        self._cmd_sent = False
        self._radio_sent = False

    def act(self, obs, state=None):
        cmds = []
        if not self._cmd_sent:
            self._cmd_sent = True
            cmds.append({"verb": "move_to_point", "x": 7.6, "y": 2.9, "z": 0.6})
        if not self._radio_sent and float(obs["pose"][2]) >= 0.35:
            self._radio_sent = True
            cmds.append({
                "verb": "radio_send",
                "to": "scout_2",
                "channel": "ops",
                "payload": {"phase": "relay", "target": "red_block", "zone": "dining"},
            })
        return cmds


class _Scout2Agent(Agent):
    """Crazyflie #2: waits for scout_1's radio message, takes off toward dining, and broadcasts handoff cue."""

    name = "scout_2_agent"

    def __init__(self):
        self._cue_received = False
        self._flying = False
        self._broadcast_sent = False

    def act(self, obs, state=None):
        cmds = []
        for pkt in obs.get("radio") or ():
            if pkt.get("payload", {}).get("phase") == "relay":
                self._cue_received = True
        if self._cue_received and not self._flying:
            self._flying = True
            # Climb to z=1.2 m (above the 0.86 m dining table!) for unobstructed 3D LOS to bolted SO-101 at dining_arm
            cmds.append({"verb": "move_to_point", "x": 9.8, "y": 3.0, "z": 1.2})
        if self._flying and not self._broadcast_sent and float(obs["pose"][2]) >= 1.05:
            self._broadcast_sent = True
            cmds.append({
                "verb": "radio_send",
                "to": "*",
                "channel": "ops",
                "payload": {"phase": "handoff", "sort": "red_block", "handoff_xy": [10.0, 3.2]},
            })
        return cmds


class _CarrierAgent(Agent):
    """LeKiwi mobile manipulator: waits for scout_2's radio handoff, then drives to the dining handoff spot."""

    name = "carrier_agent"

    def __init__(self):
        self._dispatched = False

    def act(self, obs, state=None):
        if not self._dispatched:
            for pkt in obs.get("radio") or ():
                if pkt.get("payload", {}).get("phase") == "handoff":
                    self._dispatched = True
                    hx, hy = pkt["payload"]["handoff_xy"]
                    return [{"verb": "move_to_point", "x": hx, "y": hy}]
        return []


class _RadioTriggeredSorter(Agent):
    """Bolted SO-101 arm at dining_arm: waits for radio handoff cue, then runs StationReference to place red_block."""

    name = "sorter_agent"
    privileged = True

    def __init__(self):
        self._inner = StationReference()
        self._triggered = False

    def reset(self, case, world, obs) -> None:
        self._triggered = False
        self._inner.reset(case, world, obs)

    def act(self, obs, state=None):
        if not self._triggered:
            for pkt in obs.get("radio") or ():
                if pkt.get("payload", {}).get("phase") == "handoff":
                    self._triggered = True
                    break
        if not self._triggered:
            return []
        return self._inner.act(obs, state)


def test_phase3_acceptance_1_live_mujoco_4robot_heterogeneous_handoff_over_radio(tmp_path: Path):
    """Phase 3 Acceptance #1:
    Live MuJoCo 4-robot heterogeneous cooperative handoff:
    2 Crazyflies (1 ms firmware) + 1 LeKiwi (5 ms) + 1 SO-101 at dining_arm (5 ms) in ONE unified MjSpec,
    stepping at GCD 1 ms (dividers 1/1/5/5) and coordinating over MuJoCo raycast-shaped RadioMedium
    (`through_walls=False`)."""
    case = Case.model_validate({
        "id": "p3-accept-4bot-handoff",
        "engine": "mujoco",
        "world": "house",
        "say": "Scouts relay dining target over LOS radio; LeKiwi moves to handoff; SO-101 sorts red_block into tray.",
        "category": ["go"],
        "seeds": {"dev": [0]},
        "limit_s": 25.0,
        "topology": "per_team",
        "radio": {
            "range_m": 15.0,
            "through_walls": False,
            "latency_ms": 20.0,
            "kbps": 250.0,
        },
        "objects": [
            {
                "name": "red_block",
                "at": "dining_arm_ahead",
                "shape": "box",
                "size": [0.04, 0.04, 0.04],
                "colour": [0.85, 0.12, 0.10],
                "mass": 0.05,
            }
        ],
        "roster": [
            {
                "id": "scout_1",
                "robot": "crazyflie",
                "team": "blue_squad",
                "spawn": "living",
                "offset": [0.8, 0.2],
                "options": {"camera": False},
            },
            {
                "id": "scout_2",
                "robot": "crazyflie",
                "team": "blue_squad",
                "spawn": "dining",
                "offset": [-0.8, -0.4],
                "options": {"camera": False},
            },
            {
                "id": "carrier",
                "robot": "lekiwi",
                "team": "blue_squad",
                "spawn": "dining",
                "offset": [0.0, 0.2],
                "options": {"camera": False},
            },
            {
                "id": "sorter",
                "robot": "so101",
                "team": "blue_squad",
                "spawn": "dining_arm",
                "yaw": math.pi,
                "options": {"camera": False},
                "reference": {"kind": "station", "place": "red_block", "tray": "dining_arm_tray"},
            },
        ],
        "arena": {
            "template": "cooperative_all",
            "team": "blue_squad",
            "require_radio": True,
            "goals": [
                {"inside": {"entity": "scout_1", "region": "living"}},
                {"inside": {"entity": "scout_2", "region": "dining"}},
                {"inside": {"entity": "carrier", "region": "dining"}},
                {"inside": {"entity": "red_block", "region": "dining_arm_tray"}},
            ],
        },
    })

    out_dir = tmp_path / "handoff_4bot"
    plant = MujocoPlant(render=False, direct_dev=True)
    try:
        record = run_roster(
            plant,
            case,
            seed=0,
            agents={
                "scout_1": _Scout1Agent(),
                "scout_2": _Scout2Agent(),
                "carrier": _CarrierAgent(),
                "sorter": _RadioTriggeredSorter(),
            },
            out_dir=out_dir,
        )
        assert plant.schedule is not None
        assert plant.schedule.dividers == {
            "scout_1": 1,
            "scout_2": 1,
            "carrier": 5,
            "sorter": 5,
        }
    finally:
        plant.close()

    assert record["status"] == "ok"
    assert record["outcome"] == "blue_squad"
    assert record["arena"]["done"] is True
    assert record["arena"]["winner"] == "blue_squad"
    assert record["arena"]["scores"]["blue_squad"] == 1.0
    # Real MuJoCo LOS-raycasted radio messages were queued & delivered!
    assert record["radio"]["delivered"] >= 3
    assert record["radio"]["dropped_wall_occluded"] == 0

    # Artifacts: radio.jsonl + per-entity predicates-<entity>.jsonl + world/result.json
    rlog = out_dir / "world" / "radio.jsonl"
    assert rlog.is_file()
    radio_events = [json.loads(line) for line in rlog.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert any(e["event"] == "delivered" and e["from"] == "scout_1" and e["to"] == "scout_2" for e in radio_events)
    assert any(e["event"] == "delivered" and e["from"] == "scout_2" and e["to"] == "sorter" for e in radio_events)
    for ent in ("scout_1", "scout_2", "carrier", "sorter"):
        assert (out_dir / "world" / f"predicates-{ent}.jsonl").is_file()


class _ArenaBot(Agent):
    """Parameterizable solver for 4-solver race + battle tournament acceptance test."""

    def __init__(self, name: str, speed_mps: float, targets: list[tuple[float, float]]):
        self.name = name
        self.speed_mps = speed_mps
        self.targets = targets
        self._i = 0

    def reset(self, case, world, obs) -> None:
        self._i = 0

    def act(self, obs, state=None):
        if self._i >= len(self.targets):
            return [{"verb": "stop"}]
        tx, ty = self.targets[self._i]
        px, py, yaw = float(obs["pose"][0]), float(obs["pose"][1]), float(obs["pose"][3])
        dx, dy = tx - px, ty - py
        dist = math.hypot(dx, dy)
        if dist < 0.35:
            self._i += 1
            if self._i >= len(self.targets):
                return [{"verb": "stop"}]
            tx, ty = self.targets[self._i]
            dx, dy = tx - px, ty - py
            dist = math.hypot(dx, dy)
        if dist < 1e-6 or self.speed_mps <= 0.0:
            return [{"verb": "stop"}]
        c, s = math.cos(-yaw), math.sin(-yaw)
        vx_w, vy_w = dx / dist * self.speed_mps, dy / dist * self.speed_mps
        return [{"verb": "move_by_speed", "vx": c * vx_w - s * vy_w, "vy": s * vx_w + c * vy_w, "yaw_rate": 0.0}]


def test_phase3_acceptance_2_four_solvers_race_and_battle_podium_openskill(tmp_path: Path):
    """Phase 3 Acceptance #2:
    4 distinct solvers compete in a 4-robot race AND 4-robot KOTH + Sumo battle via `run_tournament`,
    producing full 4-place podiums, OpenSkill standings, and Melting-Pot cross-play matrix."""
    w = WorldMap.load("house")
    living = (float(w.spot("living")[0]), float(w.spot("living")[1]))
    dining = (float(w.spot("dining")[0]), float(w.spot("dining")[1]))
    bedroom = (float(w.spot("bedroom")[0]), float(w.spot("bedroom")[1]))

    race = Case.model_validate({
        "id": "accept-race-4",
        "engine": "fake",
        "world": "house",
        "say": "4-solver race.",
        "category": ["go"],
        "seeds": {"dev": [0]},
        "limit_s": 14.0,
        "roster": [{"id": f"r{i}", "robot": "point", "spawn": "hall"} for i in range(1, 5)],
        "arena": {"template": "race", "checkpoints": ["living", "dining"], "radius_m": 0.6},
    })
    koth = Case.model_validate({
        "id": "accept-koth-4",
        "engine": "fake",
        "world": "house",
        "say": "4-solver KOTH battle.",
        "category": ["go"],
        "seeds": {"dev": [0]},
        "limit_s": 10.0,
        "roster": [{"id": f"r{i}", "robot": "point", "spawn": "hall"} for i in range(1, 5)],
        "arena": {"template": "koth", "hill_spot": "living", "hill_radius_m": 1.0, "score_to_win": 1.5},
    })
    sumo = Case.model_validate({
        "id": "accept-sumo-4",
        "engine": "fake",
        "world": "house",
        "say": "4-solver Sumo ring battle.",
        "category": ["go"],
        "seeds": {"dev": [0]},
        "limit_s": 6.0,
        "roster": [{"id": f"r{i}", "robot": "point", "spawn": "living"} for i in range(1, 5)],
        "arena": {"template": "sumo", "ring_center": "living", "ring_radius_m": 1.2},
    })

    # Distinct skill tiers: alpha (strongest) > beta > gamma > delta (weakest, walks out of sumo ring)
    def make_solver(name: str):
        def _fac(_ent: str, case: Case) -> Agent:
            if case.id == "accept-sumo-4":
                if name == "alpha":
                    return _ArenaBot(name, 0.0, [])
                if name == "beta":
                    return _ArenaBot(name, 0.4, [bedroom])
                if name == "gamma":
                    return _ArenaBot(name, 1.0, [bedroom])
                return _ArenaBot(name, 2.2, [bedroom])
            spd = {"alpha": 2.4, "beta": 1.6, "gamma": 1.0, "delta": 0.25}[name]
            pts = [living, dining] if case.id == "accept-race-4" else [living]
            return _ArenaBot(name, spd, pts)
        return _fac

    out_dir = tmp_path / "phase3_tournament"
    summary = run_tournament(
        [race, koth, sumo],
        {n: make_solver(n) for n in ("alpha", "beta", "gamma", "delta")},
        seeds=[0],
        rotations=2,
        plant_factory=lambda _c: KinematicPlant(max_speed=2.5),
        out_dir=out_dir,
    )

    assert summary["matches_played"] == 6
    assert all(len(m["solver_podium"]) == 4 for m in summary["matches"])
    lb = summary["leaderboard"]
    assert [row["solver"] for row in lb] == ["alpha", "beta", "gamma", "delta"]
    assert lb[0]["ordinal"] > lb[1]["ordinal"] > lb[2]["ordinal"] > lb[3]["ordinal"]
    assert summary["cross_play"]["alpha"]["delta"] == 1.0
    assert (out_dir / "tournament.json").is_file()
    assert (out_dir / "tournament.md").is_file()


def test_phase3_acceptance_3_all_8_existing_versus_matches_unchanged():
    """Phase 3 Acceptance #3: All 8 existing shipped versus matches load cleanly and preserve their 2-side contracts."""
    versus_files = sorted((REPO / "cases" / "versus").glob("*.yaml"))
    assert len(versus_files) == 8, f"expected 8 shipped versus cases, found {[p.name for p in versus_files]}"

    for path in versus_files:
        case = load_case(path)
        assert case.match is not None
        assert case.is_multi_robot is True
        assert case.solver_entities == ("a", "b")
        assert [v.side for v in case.sides()] == ["a", "b"]
        roster = case.to_roster()
        assert roster.entity_ids == ("a", "b")
        assert not roster.is_heterogeneous

    # Execute the fake-engine shipped versus race end to end (reference beats do-nothing)
    v01 = load_case(REPO / "tests" / "fixtures" / "v01.yaml")
    from rtb.core.agents import AGENTS
    rec = run_match(KinematicPlant(), v01, 0, AGENTS["reference"](), AGENTS["do-nothing"]())
    assert rec["outcome"] == "a"
    assert rec["sides"]["a"]["success"] is True
    assert rec["sides"]["b"]["success"] is False
