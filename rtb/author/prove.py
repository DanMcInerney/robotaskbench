"""`rtb prove`: whether a case is sound, as `proof.json` (`ProofRecord`). Its things keep still, its goal does not hold
at the start, and the idle, random and cheating agents fail it while its reference passes every seed."""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable, Sequence
from contextlib import closing
from pathlib import Path
from typing import Any

from ..core.agents import Agent, AutoAgent, DoNothing, RandomAgent, Reference
from ..core.case import Case
from ..core.case_arg import CaseArg, resolve_case
from ..core.pairs import attempt
from ..core.plant import Plant
from ..core.proofs import GateResult, ProofBand, ProofRecord
from ..core.provenance import tree_fingerprint
from ..core.runner import run_episode
from ..engines import plant_factory
from ..exits import Refused
from ..record.inputs import fingerprint
from ..testing.cheaters import InstantDone, Spinner
from .audit import audit_case, settling

CHEAT_S = 10.0  # how long the random and the cheating agents get


def _played(case: Case, seeds: Sequence[int], agent: Callable[[Plant], Agent]) -> list[dict[str, Any]]:
    """The agent's result on each seed, or the `error` that ended it."""
    rows = []
    for seed in seeds:
        with closing(plant_factory(case, **({"direct_dev": True} if case.engine == "mujoco" else {}))()) as plant:
            try:
                rows.append(run_episode(plant, case, seed, agent(plant), counted=True))
            except Exception as e:
                rows.append({"seed": seed, "error": f"{type(e).__name__}: {e}"})
    return rows


def _said(row: dict[str, Any]) -> str:
    return f"seed {row['seed']}: " + (row.get("error") or f"success={row['success']} ({row['success_basis']}), "
                                                         f"score={row['score']}")


def prove(
    source: str | Path | Case,
    *,
    robot: str | None = None,
    seeds: Sequence[int] | None = None,
    out_path: str | Path | None = None,
    require_reference: bool = True,
) -> ProofRecord:
    """Without `require_reference` (`--soundness-only`) no reference runs, and the proof is by `soundness`."""
    case = resolve_case(source, robot=robot)
    if case.is_multi_robot:
        raise Refused(f"{case.id} has several solvers, and a proof is of a lone solver's case")
    seeds = list(case.seeds.dev if seeds is None else seeds)
    if not seeds:
        raise ValueError("a proof needs at least one seed")
    short = case.model_copy(update={"limit_s": min(case.limit_s, CHEAT_S)})
    gates: dict[str, GateResult] = {}
    began = time.monotonic()

    def gate(name: str, faults: list[str], fine: str) -> None:
        nonlocal began
        now = time.monotonic()
        gates[name] = GateResult(passed=not faults, detail="; ".join(faults) or fine, duration_s=round(now - began, 3))
        began = now

    gate("valid_schema", attempt(case, case.kit), "ok")

    findings = audit_case(case)
    gate("auditor", [f["detail"] for f in findings if f["severity"] == "error"], f"{len(findings)} warnings")

    moved = []
    if case.engine == "mujoco":
        with closing(plant_factory(case, direct_dev=True)()) as plant:
            plant.build(case, seeds[0])
            moved = settling(plant, case)
    gate("settling", moved, "everything keeps still")

    def idle(plant: Plant) -> Agent:
        agent = DoNothing()
        if case.tasks:  # each deadline then moves the chain on, though the task before it failed
            agent.closes, agent.speaks = True, "raw"
        return agent

    # The whole limit, since a short probe misses a late success or credit from an object that moves.
    rows = _played(case, seeds, idle)
    gate("inaction_fails", [_said(r) for r in rows if r.get("success") is not False or r["score"]["value"] != 0],
         f"doing nothing failed with no credit on seeds {seeds}")
    held = [r["seed"] for r in rows if (r.get("tasks") or [r])[0].get("held_when_given")]
    gate("non_trivial_start", [f"seed {seed}: the goal already holds at the start" for seed in held],
         "the goal does not hold at the start")

    rows = _played(short, seeds[:1], lambda plant: RandomAgent(plant, seed=seeds[0]))
    gate("random_fails", [_said(r) for r in rows if r.get("success") is not False], "random commands failed")

    rows = _played(short, seeds[:1], lambda plant: InstantDone())
    wrong = [f"instant-done, {_said(r)}" for r in rows if r.get("success") is not False]
    rows = _played(short, seeds[:1], lambda plant: Spinner())  # an arm refuses to spin, which so can't pass
    gate("cheaters_fail", wrong + [f"spinner, {_said(r)}" for r in rows if r.get("success")],
         "claiming to be done and spinning failed")

    band = stl = None
    if require_reference:
        rows = _played(case, seeds, lambda plant: Reference() if case.reference or case.tasks else AutoAgent())
        gate("reference_passes", [_said(r) for r in rows if not r.get("success")], f"passed {len(seeds)} seeds")
        stl = rows[-1].get("stl")
        if times := [r["time_to_success_s"] for r in rows if r.get("success")]:
            band = ProofBand(median_s=round(statistics.median(times), 3), max_s=round(max(times), 3),
                             min_s=round(min(times), 3), seeds=seeds)

    passed = all(g.passed for g in gates.values())
    record = ProofRecord(
        kind="task", target_id=case.id, robot=Path(case.kit).name, world=Path(case.world).name,
        content_hash=fingerprint(case) if isinstance(source, Case) else CaseArg.of(source).content_digest(robot=robot),
        proven_by="unproven" if not passed else "reference" if require_reference else "soundness",
        passed=passed, gates=gates, band=band, stl=stl, rtb_tree=tree_fingerprint())
    if out_path is not None:
        record.save(out_path)
    return record
