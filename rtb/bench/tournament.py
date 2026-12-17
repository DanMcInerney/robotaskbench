"""Multi-solver tournament runner with N-way slot rotation, OpenSkill standings & Melting-Pot cross-play matrix (Phase 3.5)."""

from __future__ import annotations

import itertools
import json
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from ..core.agents import Agent
from ..core.case import Case, load_case
from ..core.runner import run_roster
from .openskill import Rating, rate


def rotation_schedule(
    solvers: Sequence[str],
    entities: Sequence[str],
    *,
    seeds: Sequence[int] = (0,),
    rotations: int | None = None,
) -> list[dict[str, Any]]:
    """Build a fair N-way rotated slot assignment schedule across `seeds`.

    - When `len(solvers) == len(entities)`: generates cyclic rotations (`k = 0..n-1`) per seed so every solver occupies
      every spawn/role slot the same number of times.
    - When `len(solvers) > len(entities)`: enumerates combinations of size `len(entities)` and rotates each combination.
    - When `len(solvers) < len(entities)`: tiles solvers cyclically and rotates across slots.
    """
    solver_list = list(solvers)
    ent_list = list(entities)
    if not solver_list:
        raise ValueError("tournament requires at least one solver")
    if not ent_list:
        raise ValueError("tournament requires at least one active roster entity")

    n_slots = len(ent_list)
    n_rot = n_slots if rotations is None else max(1, int(rotations))

    groups: list[list[str]] = []
    if len(solver_list) == n_slots:
        groups.append(solver_list)
    elif len(solver_list) > n_slots:
        for combo in itertools.combinations(solver_list, n_slots):
            groups.append(list(combo))
    else:
        tiled = [solver_list[i % len(solver_list)] for i in range(n_slots)]
        groups.append(tiled)

    schedule: list[dict[str, Any]] = []
    match_idx = 0
    for seed in seeds:
        for grp in groups:
            for r in range(min(n_rot, n_slots)):
                rotated = grp[r:] + grp[:r]
                assignment = {ent: rotated[i] for i, ent in enumerate(ent_list)}
                schedule.append({
                    "match_id": match_idx,
                    "seed": int(seed),
                    "rotation": r,
                    "assignment": assignment,
                })
                match_idx += 1
    return schedule


def extract_podium_and_ranks(
    record: dict[str, Any],
    assignment: Mapping[str, str],
) -> tuple[list[str], list[int], dict[str, float]]:
    """Extract ordered entity podium, 1-based tie-aware ranks, and numeric scores from a roster/arena result."""
    entities = list(assignment.keys())
    arena = record.get("arena")
    if isinstance(arena, dict) and arena.get("podium"):
        raw_scores = {str(k): float(v) for k, v in (arena.get("scores") or {}).items()}
        podium = [str(x) for x in arena["podium"] if str(x) in assignment]
        if len(podium) == len(entities):
            scores = {e: raw_scores.get(e, 0.0) for e in podium}
            ranks = _scores_to_ranks(podium, scores)
            return podium, ranks, scores

    # The referee already accounts for elapsed time. A successful side always outranks partial credit.
    sides = record.get("sides") or {}
    scores = {}
    for e in entities:
        sr = sides.get(e) or {}
        sc = sr.get("score")
        if isinstance(sc, dict):
            sc = sc.get("value")
        scores[e] = float(sc if sc is not None else bool(sr.get("success")))
    podium = sorted(entities, key=lambda e: (-scores[e], e))
    ranks = _scores_to_ranks(podium, scores)
    return podium, ranks, scores


def _scores_to_ranks(podium: Sequence[str], scores: Mapping[str, float], tol: float = 1e-6) -> list[int]:
    ranks: list[int] = []
    for i, e in enumerate(podium):
        if i > 0 and abs(scores[e] - scores[podium[i - 1]]) <= tol:
            ranks.append(ranks[-1])
        else:
            ranks.append(i + 1)
    return ranks


def run_tournament(
    cases: Sequence[Case | str | Path],
    solver_factories: Mapping[str, Callable[[str, Case], Agent] | Callable[[], Agent]],
    *,
    seeds: Sequence[int] = (0,),
    rotations: int | None = None,
    plant_factory: Callable[[Case], Any] | None = None,
    match_runner: Callable[[Case, int, dict[str, str], Path | None], dict[str, Any]] | None = None,
    out_dir: Path | None = None,
    workers: int = 1,
    limit_s: float | None = None,
    time_scale: float | None = None,
) -> dict[str, Any]:
    """Run an N-solver multi-case tournament, returning OpenSkill standings + Melting-Pot cross-play matrix.

    When `workers > 1`, scheduled matches execute concurrently across worker threads while OpenSkill ratings and
    cross-play matrices are applied in exact deterministic schedule order.
    """
    from ..fake.plant import KinematicPlant

    loaded_cases = [(c if isinstance(c, Case) else load_case(c)).with_limit(limit_s, time_scale=time_scale)
                    for c in cases]
    solver_names = list(solver_factories.keys())
    if len(solver_names) < 2:
        raise ValueError(f"tournament requires at least 2 solvers, got {solver_names}")

    ratings: dict[str, Rating] = {s: Rating() for s in solver_names}
    stats: dict[str, dict[str, Any]] = {
        s: {"games": 0, "wins": 0, "podiums": 0, "rank_sum": 0.0, "score_sum": 0.0}
        for s in solver_names
    }
    # Pairwise cross-play tallies: wins[a][b] = credit (1.0 win, 0.5 tie, 0.0 loss), games[a][b] = meetings
    xp_wins: dict[str, dict[str, float]] = {a: {b: 0.0 for b in solver_names} for a in solver_names}
    xp_games: dict[str, dict[str, int]] = {a: {b: 0 for b in solver_names} for a in solver_names}
    match_records: list[dict[str, Any]] = []

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

    planned: list[tuple[Case, dict[str, Any], Path | None]] = []
    for case in loaded_cases:
        entities = list(case.solver_entities)
        sched = rotation_schedule(solver_names, entities, seeds=seeds, rotations=rotations)
        for item in sched:
            seed = int(item["seed"])
            match_out = (
                out_dir / "matches" / f"{case.id}-s{seed}-r{item['rotation']}-m{item['match_id']}"
                if out_dir is not None
                else None
            )
            planned.append((case, item, match_out))

    def _play_one(entry: tuple[Case, dict[str, Any], Path | None]) -> dict[str, Any]:
        case, item, match_out = entry
        assignment: dict[str, str] = item["assignment"]
        seed = int(item["seed"])
        if match_runner is not None:
            return match_runner(case, seed, assignment, match_out)
        plant = plant_factory(case) if plant_factory is not None else KinematicPlant()
        try:
            agents: dict[str, Agent] = {}
            for ent, sname in assignment.items():
                fac = solver_factories[sname]
                try:
                    agent = fac(ent, case)  # type: ignore[call-arg]
                except TypeError:
                    agent = fac()  # type: ignore[call-arg]
                agents[ent] = agent
            return run_roster(plant, case, seed, agents, out_dir=match_out)
        finally:
            plant.close()

    n_workers = max(1, min(int(workers), max(1, len(planned))))
    if n_workers == 1 or len(planned) <= 1:
        played_records = [_play_one(entry) for entry in planned]
    else:
        with ThreadPoolExecutor(max_workers=n_workers, thread_name_prefix="rtb-tourney") as pool:
            played_records = list(pool.map(_play_one, planned))

    for (case, item, _match_out), rec in zip(planned, played_records):
        assignment = item["assignment"]
        seed = int(item["seed"])

        entity_podium, ranks, entity_scores = extract_podium_and_ranks(rec, assignment)
        solver_podium = [assignment[e] for e in entity_podium]

        # Update OpenSkill when all slots map to distinct solvers (aggregate if duplicate solver appears)
        unique_order: list[str] = []
        unique_ranks: list[int] = []
        for sname, rnk in zip(solver_podium, ranks):
            if sname not in unique_order:
                unique_order.append(sname)
                unique_ranks.append(rnk)
        if len(unique_order) >= 2:
            new_ratings = rate([[ratings[s]] for s in unique_order], unique_ranks)
            for sname, nr in zip(unique_order, new_ratings):
                ratings[sname] = nr[0]

        # Update per-solver stats & pairwise Melting-Pot cross-play matrix
        for ent, sname, rnk in zip(entity_podium, solver_podium, ranks):
            st = stats[sname]
            st["games"] += 1
            st["rank_sum"] += float(rnk)
            st["score_sum"] += float(entity_scores.get(ent, 0.0))
            if rnk == 1:
                st["wins"] += 1
            if rnk <= min(3, len(entity_podium)):
                st["podiums"] += 1

        for i in range(len(unique_order)):
            for j in range(i + 1, len(unique_order)):
                sa, sb = unique_order[i], unique_order[j]
                ra, rb = unique_ranks[i], unique_ranks[j]
                xp_games[sa][sb] += 1
                xp_games[sb][sa] += 1
                if ra < rb:
                    xp_wins[sa][sb] += 1.0
                elif rb < ra:
                    xp_wins[sb][sa] += 1.0
                else:
                    xp_wins[sa][sb] += 0.5
                    xp_wins[sb][sa] += 0.5

        match_records.append({
            "case": case.id,
            "limit_s": case.limit_s,
            "seed": seed,
            "rotation": item["rotation"],
            "assignment": assignment,
            "entity_podium": entity_podium,
            "solver_podium": solver_podium,
            "ranks": ranks,
            "scores": {assignment[e]: round(float(entity_scores[e]), 4) for e in entity_podium},
            "winner_score": rec.get("winner_score"),
            "winner_entity": entity_podium[0] if ranks[0] == 1 and ranks.count(1) == 1 else "draw",
            "winner_solver": solver_podium[0] if ranks[0] == 1 and ranks.count(1) == 1 else "draw",
        })

    # Assemble leaderboard ordered by conservative OpenSkill ordinal
    ranked_solvers = sorted(
        solver_names,
        key=lambda s: (-ratings[s].ordinal(), -ratings[s].mu, s),
    )
    leaderboard = []
    for pos, sname in enumerate(ranked_solvers, 1):
        st = stats[sname]
        g = max(1, st["games"])
        r = ratings[sname]
        leaderboard.append({
            "rank": pos,
            "solver": sname,
            "ordinal": round(r.ordinal(), 4),
            "mu": round(r.mu, 4),
            "sigma": round(r.sigma, 4),
            "games": st["games"],
            "wins": st["wins"],
            "win_rate": round(st["wins"] / g, 4),
            "podiums": st["podiums"],
            "avg_rank": round(st["rank_sum"] / g, 4),
        })

    # Melting-Pot cross-play win-rate matrix (`matrix[a][b]` = win rate of a vs b, None if never paired)
    cross_play: dict[str, dict[str, float | None]] = {}
    for a in ranked_solvers:
        cross_play[a] = {}
        for b in ranked_solvers:
            if a == b or xp_games[a][b] == 0:
                cross_play[a][b] = None
            else:
                cross_play[a][b] = round(xp_wins[a][b] / xp_games[a][b], 4)

    summary = {
        "cases": [c.id for c in loaded_cases],
        "seeds": [int(s) for s in seeds],
        "matches_played": len(match_records),
        "leaderboard": leaderboard,
        "cross_play": cross_play,
        "matches": match_records,
    }

    if out_dir is not None:
        (out_dir / "tournament.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        (out_dir / "tournament.md").write_text(format_tournament_md(summary), encoding="utf-8")

    return summary


def format_tournament_md(summary: dict[str, Any]) -> str:
    """Render a tournament summary as a clean Markdown leaderboard + cross-play matrix."""
    lines = [
        "# Tournament Standings",
        "",
        f"- **Cases:** {', '.join(summary['cases'])}",
        f"- **Matches played:** {summary['matches_played']}",
        "",
        "## OpenSkill Leaderboard",
        "",
        "| Rank | Solver | Ordinal | Mu | Sigma | Games | Wins | Win Rate | Avg Rank |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary["leaderboard"]:
        lines.append(
            f"| {row['rank']} | `{row['solver']}` | {row['ordinal']:.2f} | {row['mu']:.2f} | "
            f"{row['sigma']:.2f} | {row['games']} | {row['wins']} | {row['win_rate'] * 100:.1f}% | "
            f"{row['avg_rank']:.2f} |"
        )
    solvers = [row["solver"] for row in summary["leaderboard"]]
    xp = summary["cross_play"]
    lines += [
        "",
        "## Melting-Pot Cross-Play Win-Rate Matrix (Row vs Column)",
        "",
        "| Solver | " + " | ".join(f"`{s}`" for s in solvers) + " |",
        "| --- | " + " | ".join("---:" for _ in solvers) + " |",
    ]
    for a in solvers:
        cells = []
        for b in solvers:
            val = xp[a][b]
            cells.append("—" if val is None else f"{val * 100:.1f}%")
        lines.append(f"| `{a}` | " + " | ".join(cells) + " |")
    lines.append("")
    return "\n".join(lines)


def _house_factory(level: str) -> Callable[[str, Case], Agent]:
    from ..core.agents import AGENTS
    from ..core.runner import HOUSE_LEVELS
    from ..exits import Refused

    if level not in HOUSE_LEVELS:
        raise Refused(f"unknown house level {level!r}; choose from {sorted(HOUSE_LEVELS)}")
    agent_key = HOUSE_LEVELS[level]

    def _make(entity: str, case: Case) -> Agent:
        return AGENTS[agent_key]()

    return _make


def main(args) -> int:
    """CLI handler for `rtb tournament`."""
    from ..core.case_arg import resolve_case
    from ..exits import Refused
    from . import bench as bench_mod

    target = Path(args.file)
    if not target.exists():
        raise Refused(f"no tournament file {target}")

    cases: list[Case] = []
    solver_names: list[str] = []
    seeds: list[int] = [int(s) for s in args.seeds.split(",") if s.strip()] if args.seeds else [0]

    # Accept either a Bench YAML (with `solvers:` + `trials:`) or a standalone Case YAML
    limit_s, time_scale = args.limit_s, args.time_scale
    try:
        b = bench_mod.load(target)
    except Refused:
        cases.append(load_case(target))
    else:
        if limit_s is None and time_scale is None:
            limit_s, time_scale = b.conditions.limit_s, b.conditions.time_scale
        for entry in b.trials:
            src = entry.case or entry.match
            if src:
                cases.append(resolve_case(src, base=target.resolve().parent))
        if b.solvers:
            solver_names = list(b.solvers.keys())

    if args.solvers:
        solver_names = [s.strip() for s in args.solvers.split(",") if s.strip()]
    if len(solver_names) < 2:
        solver_names = ["house:reference", "house:idle"]

    factories: dict[str, Callable[[str, Case], Agent]] = {}
    for s in solver_names:
        prefix, _, level = s.partition(":")
        if prefix == "house":
            factories[s] = _house_factory(level or "reference")
        else:
            raise Refused(f"in-process tournament CLI currently supports `house[:LEVEL]` solvers, got {s!r}")

    out_dir = Path(args.out) if args.out else None
    summary = run_tournament(
        cases,
        factories,
        seeds=seeds,
        rotations=args.rotations,
        limit_s=limit_s, time_scale=time_scale,
        out_dir=out_dir,
    )
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(format_tournament_md(summary))
    return 0
