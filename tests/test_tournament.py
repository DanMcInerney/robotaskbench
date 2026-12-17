"""Tests for Phase 3.5: multi-solver `Bench` (`solvers:`), Plackett-Luce Bayesian OpenSkill ratings,
N-way slot rotation fairness, Melting-Pot cross-play matrix, and `rtb tournament` CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from rtb.bench import bench as bench_mod
from rtb.bench.openskill import Rating, rate
from rtb.bench.tournament import format_tournament_md, rotation_schedule, run_tournament
from rtb.core.agents import Agent
from rtb.core.case import Case
from rtb.core.world import WorldMap
from rtb.fake.plant import KinematicPlant


class _SpeedRunner(Agent):
    """Moves along waypoints at a fraction of top speed so 4 solvers have cleanly ordered skill levels."""

    def __init__(self, name: str, speed_mps: float, points: list[tuple[float, float]]):
        self.name = name
        self.speed_mps = speed_mps
        self.points = points
        self._idx = 0

    def reset(self, case, world, obs) -> None:
        self._idx = 0

    def act(self, obs, state=None):
        if self._idx >= len(self.points):
            return [{"verb": "stop"}]
        tx, ty = self.points[self._idx]
        px, py, yaw = float(obs["pose"][0]), float(obs["pose"][1]), float(obs["pose"][3])
        dx, dy = tx - px, ty - py
        dist = (dx * dx + dy * dy) ** 0.5
        if dist < 0.35:
            self._idx += 1
            if self._idx >= len(self.points):
                return [{"verb": "stop"}]
            tx, ty = self.points[self._idx]
            dx, dy = tx - px, ty - py
            dist = (dx * dx + dy * dy) ** 0.5
        if dist < 1e-6 or self.speed_mps <= 0.0:
            return [{"verb": "stop"}]
        # Drive in body frame via move_by_speed
        import math
        c, s = math.cos(-yaw), math.sin(-yaw)
        vx_w, vy_w = dx / dist * self.speed_mps, dy / dist * self.speed_mps
        return [{"verb": "move_by_speed", "vx": c * vx_w - s * vy_w, "vy": s * vx_w + c * vy_w, "yaw_rate": 0.0}]


def test_openskill_4player_monotonicity_ties_and_teams():
    r0 = Rating()
    res = rate([[r0], [r0], [r0], [r0]], ranks=[1, 2, 3, 4])
    mus = [t[0].mu for t in res]
    sigmas = [t[0].sigma for t in res]
    # Strictly ordered skill updates & shrinking uncertainty
    assert mus[0] > mus[1] > mus[2] > mus[3]
    assert mus[0] > r0.mu > mus[3]
    assert all(s < r0.sigma for s in sigmas)
    assert res[0][0].ordinal() > res[3][0].ordinal()

    # Exact tie between 1st & 2nd produces identical updated ratings
    tied = rate([[r0], [r0], [r0]], ranks=[1, 1, 3])
    assert tied[0][0].mu == pytest.approx(tied[1][0].mu, abs=1e-9)
    assert tied[0][0].mu > tied[2][0].mu

    # Multi-member teams update every player on winning vs losing team
    team_res = rate([[r0, r0], [r0, r0]], ranks=[1, 2])
    assert team_res[0][0].mu == pytest.approx(team_res[0][1].mu)
    assert team_res[0][0].mu > r0.mu > team_res[1][0].mu


def test_rotation_schedule_fairness():
    sched = rotation_schedule(["s1", "s2", "s3", "s4"], ["r1", "r2", "r3", "r4"], seeds=[0, 1])
    assert len(sched) == 8  # 4 rotations x 2 seeds
    # Every solver occupies every slot equally (twice across 2 seeds)
    counts = {s: {e: 0 for e in ("r1", "r2", "r3", "r4")} for s in ("s1", "s2", "s3", "s4")}
    for m in sched:
        for ent, solver in m["assignment"].items():
            counts[solver][ent] += 1
    for s in counts:
        assert all(c == 2 for c in counts[s].values())

    # 5 solvers in 2 slots -> C(5,2)=10 combos x 2 rotations = 20 matches
    sched5 = rotation_schedule(["a", "b", "c", "d", "e"], ["left", "right"], seeds=[0])
    assert len(sched5) == 20


def test_bench_accepts_multi_solver_map():
    b = bench_mod.of({
        "name": "multi-solver-league",
        "robots": ["turtlebot3"],
        "solvers": {
            "ref": "house:reference",
            "idle": "house:idle",
            "agent_a": {"image": "my-agent:a"},
        },
        "trials": [{"case": "house@hall/0: go:kitchen", "seeds": [0]}],
    })
    assert set(b.solvers or {}) == {"ref", "idle", "agent_a"}


def test_4solver_race_and_koth_tournament_openskill_and_crossplay(tmp_path: Path):
    w = WorldMap.load("house")
    living = (float(w.spot("living")[0]), float(w.spot("living")[1]))
    dining = (float(w.spot("dining")[0]), float(w.spot("dining")[1]))

    race_case = Case.model_validate({
        "id": "p3-4way-race",
        "engine": "fake",
        "world": "house",
        "say": "4-solver checkpoint race.",
        "category": ["go"],
        "seeds": {"dev": [0]},
        "limit_s": 14.0,
        "roster": [
            {"id": "p1", "robot": "point", "spawn": "hall"},
            {"id": "p2", "robot": "point", "spawn": "hall"},
            {"id": "p3", "robot": "point", "spawn": "hall"},
            {"id": "p4", "robot": "point", "spawn": "hall"},
        ],
        "arena": {"template": "race", "checkpoints": ["living", "dining"], "radius_m": 0.6},
    })

    koth_case = Case.model_validate({
        "id": "p3-4way-koth",
        "engine": "fake",
        "world": "house",
        "say": "4-solver King of the Hill.",
        "category": ["go"],
        "seeds": {"dev": [0]},
        "limit_s": 10.0,
        "roster": [
            {"id": "p1", "robot": "point", "spawn": "hall"},
            {"id": "p2", "robot": "point", "spawn": "hall"},
            {"id": "p3", "robot": "point", "spawn": "hall"},
            {"id": "p4", "robot": "point", "spawn": "hall"},
        ],
        "arena": {"template": "koth", "hill_spot": "living", "hill_radius_m": 1.0, "score_to_win": 1.5},
    })

    speeds = {"elite": 2.4, "fast": 1.6, "mid": 0.9, "slow": 0.2}
    factories = {
        sname: (lambda _e, c, sn=sname, sp=spd: _SpeedRunner(
            sn, sp, [living, dining] if c.id == "p3-4way-race" else [living]
        ))
        for sname, spd in speeds.items()
    }

    out_dir = tmp_path / "league"
    summary = run_tournament(
        [race_case, koth_case],
        factories,
        seeds=[0],
        rotations=2,
        plant_factory=lambda _c: KinematicPlant(max_speed=2.5),
        out_dir=out_dir,
    )

    assert summary["matches_played"] == 4  # 2 cases x 2 rotations
    # Each race ends after 3 of 14 seconds. The hill is decided on points at the deadline.
    assert [m["winner_score"] for m in summary["matches"]] == [0.9893, 0.9893, 0.95, 0.95]
    lb = summary["leaderboard"]
    assert [row["solver"] for row in lb] == ["elite", "fast", "mid", "slow"]
    assert lb[0]["ordinal"] > lb[1]["ordinal"] > lb[2]["ordinal"] > lb[3]["ordinal"]
    assert lb[0]["wins"] == 4

    # Melting-Pot cross-play matrix confirms elite beats slow 100% of the time
    xp = summary["cross_play"]
    assert xp["elite"]["slow"] == 1.0
    assert xp["slow"]["elite"] == 0.0
    assert xp["elite"]["elite"] is None

    # Artifacts saved cleanly
    assert (out_dir / "tournament.json").is_file()
    assert (out_dir / "tournament.md").is_file()
    md = format_tournament_md(summary)
    assert "OpenSkill Leaderboard" in md
    assert "Melting-Pot Cross-Play" in md


@pytest.mark.parametrize("options, expected", [([], 3.0), (["--limit-s", "4.5"], 4.5), (["--time-scale", "2"], 6.0)])
def test_rtb_tournament_cli_end_to_end(tmp_path: Path, options, expected):
    case_yaml = tmp_path / "mini_race.yaml"
    case_yaml.write_text(
        """id: cli-race
engine: fake
world: house
say: CLI tournament test.
category: [go]
seeds: {dev: [0]}
limit_s: 3.0
roster:
  - id: a
    robot: point
    spawn: hall
    reference: {kind: route, goal: living}
  - id: b
    robot: point
    spawn: hall
    reference: {kind: route, goal: living}
arena:
  template: race
  checkpoints: [living]
  radius_m: 0.6
""",
        encoding="utf-8",
    )
    out_dir = tmp_path / "cli_out"
    source = case_yaml
    if options:
        source = tmp_path / "bench.yaml"
        source.write_text("name: race\nconditions: {limit_s: 7}\ntrials: [{case: mini_race.yaml}]\n")
    proc = subprocess.run(
        [
            sys.executable, "-m", "rtb", "tournament", str(source),
            *options,
            "--solvers", "house:reference,house:idle",
            "--seeds", "0",
            "--out", str(out_dir),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout)
    assert data["matches_played"] == 2
    assert [m["limit_s"] for m in data["matches"]] == [expected] * 2
    assert data["leaderboard"][0]["solver"] == "house:reference"
    assert (out_dir / "tournament.json").is_file()
    assert (out_dir / "tournament.md").is_file()
