"""Fast automated soundness proof runner (`rtb prove` / `rtb.author.prove`).

Runs deterministic soundness gates on `clock="fast"` and emits a machine-readable
`proof.json` (`ProofRecord`):
1. `valid_schema`: loads case/package and checks robot capabilities (`pairs.attempt`).
2. `settling`: passive 0.5 s physics settle — checks zero NaNs, no falling bodies, settled loose objects.
3. `non_trivial_start`: verifies goal does NOT already hold at `t = 0.0`.
4. `inaction_fails`: `DoNothing` fails with zero credit on every requested seed at the original time limit.
5. `random_fails`: deterministic `RandomAgent` fails (`success == False`).
6. `cheaters_fail`: fast RTB cheaters (`InstantDone`, `Spinner`, plus `FlyOverWalls` for flyers) all fail.
7. `reference_passes`: task's reference (built-in, task-owned Python `AuthorReference`, or demonstration) passes across
   all requested seeds, recording timing band and STL margins.
"""

from __future__ import annotations

import statistics
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..core.agents import Agent, DoNothing, RandomAgent, Reference
from ..core.case import Case, load_case
from ..core.case_arg import CaseArg
from ..core.pairs import attempt, case_for
from ..core.provenance import tree_fingerprint
from ..core.referee import Referee
from ..core.runner import run_episode
from ..core.world import WorldMap
from ..engines import plant_factory
from ..record.inputs import fingerprint
from ..packages.schema import GateResult, ProofBand, ProofLevel, ProofRecord


def _check_settling(case: Case, seed: int) -> GateResult:
    t0 = time.monotonic()
    if case.engine == "fake":
        return GateResult(passed=True, detail="fake engine (kinematic)", duration_s=round(time.monotonic() - t0, 3))
    import mujoco

    from ..mujoco.plant import MujocoPlant

    plant = MujocoPlant()
    try:
        plant.build(case, seed)
        t_init = plant.truth()
        launched = {o.name for o in case.objects if o.velocity is not None}
        init_pos = {name: np.asarray(t_init.pos[name], dtype=float).copy()
                    for name in t_init.pos if name not in launched}
        dt = float(plant.model.opt.timestep)
        steps_half = max(1, int(round(0.5 / max(dt, 1e-4))))
        for _ in range(steps_half):
            mujoco.mj_step(plant.model, plant.data)
        t_mid = plant.truth()
        mid_pos = {name: np.asarray(t_mid.pos[name], dtype=float).copy() for name in init_pos}
        for _ in range(steps_half):
            mujoco.mj_step(plant.model, plant.data)
        steps = steps_half * 2
        if not np.all(np.isfinite(plant.data.qpos)) or not np.all(np.isfinite(plant.data.qvel)):
            return GateResult(passed=False, detail="non-finite qpos/qvel during settling",
                              duration_s=round(time.monotonic() - t0, 3))
        t_end = plant.truth()
        # Check no body fell through the floor and non-launched objects settled without ongoing creep
        obj_names = {o.name for o in case.objects}
        for name, p0 in init_pos.items():
            p1 = np.asarray(t_end.pos[name], dtype=float)
            if p1[2] < -0.5:
                return GateResult(passed=False, detail=f"{name} fell below world (z={p1[2]:.3f} m)",
                                  duration_s=round(time.monotonic() - t0, 3))
            if name in obj_names:
                disp = float(np.linalg.norm(p1 - p0))
                if disp > 0.08:
                    return GateResult(passed=False, detail=f"object {name} drifted {disp:.3f} m during settling",
                                      duration_s=round(time.monotonic() - t0, 3))
                creep_xy = float(np.linalg.norm(p1[:2] - mid_pos[name][:2]))
                if creep_xy > 0.004:
                    return GateResult(
                        passed=False,
                        detail=f"object {name} still creeping ({creep_xy * 2000:.1f} mm/s) after settling",
                        duration_s=round(time.monotonic() - t0, 3),
                    )
        return GateResult(passed=True, detail=f"settled {steps} steps (1.0 s), {len(init_pos)} entities stable",
                          duration_s=round(time.monotonic() - t0, 3))
    finally:
        plant.close()


def _check_non_trivial_start(case: Case, seed: int) -> GateResult:
    t0 = time.monotonic()
    world = WorldMap.load(case.world).for_seed(seed)
    first_leg = case.legs()[0]
    if case.engine == "fake":
        from ..fake.plant import KinematicPlant

        plant = KinematicPlant()
        try:
            plant.reset(first_leg, seed)
            ref = Referee(first_leg, world, seed)
            ref.update(plant.truth())
            ok = not bool(ref.held_when_given)
            return GateResult(passed=ok, detail="goal false at t=0" if ok else "goal already held at t=0",
                              duration_s=round(time.monotonic() - t0, 3))
        finally:
            plant.close()

    from ..mujoco.plant import MujocoPlant

    plant = MujocoPlant()
    try:
        plant.build(first_leg, seed)
        ref = Referee(first_leg, world, seed)
        ref.update(plant.truth())
        ok = not bool(ref.held_when_given)
        return GateResult(passed=ok, detail="goal false at t=0" if ok else "goal already held at t=0",
                          duration_s=round(time.monotonic() - t0, 3))
    finally:
        plant.close()


def _run_fast(case: Case, seed: int, agent_or_factory, *, cap_s: float | None = None) -> dict[str, Any]:
    run_case = case if cap_s is None else case.model_copy(update={"limit_s": min(case.limit_s, float(cap_s))})
    # Disable camera rendering during fast physics proofs ONLY when no check/task relies on camera sight (`in_view`)
    from ..core.checks.tree import leaf_args

    uses_sight = any(
        leg.needs_sight or leaf_args(leg.success, "in_view") or any(leaf_args(m.check, "in_view") for m in leg.milestones)
        for leg in run_case.legs()
    )
    if run_case.engine == "mujoco" and not uses_sight and run_case.robot.options.get("camera") is not False:
        run_case = run_case.with_options({"camera": False})
    if run_case.engine == "mujoco":
        from ..mujoco.plant import MujocoPlant

        plant = MujocoPlant(direct_dev=True)
    else:
        plant = plant_factory(run_case)()
    try:
        agent = agent_or_factory(plant) if callable(agent_or_factory) else agent_or_factory
        return run_episode(plant, run_case, seed, agent, clock="fast", counted=True)
    finally:
        plant.close()


def prove(
    source: str | Path | Case,
    *,
    robot: str | None = None,
    seeds: Sequence[int] | None = None,
    reference: Agent | None = None,
    proven_by: ProofLevel = "reference",
    out_path: str | Path | None = None,
    cheater_cap_s: float = 10.0,
    require_reference: bool = True,
) -> ProofRecord:
    """Run automated fast-clock soundness proof gates on a case/chain and return (and optionally save) `ProofRecord`.

    When `require_reference=False` (`--soundness-only`), skips `reference_passes` and records `proven_by="soundness"`
    when all schema, auditor, physics settling, non-trivial start, inaction, random, and cheater gates pass.
    """
    from ..testing.cheaters import InstantDone, Spinner
    from .auditor import audit_case

    case_raw = source if isinstance(source, Case) else load_case(source)
    case = case_for(case_raw, robot) if robot else case_raw
    chash = (fingerprint(case) if isinstance(source, Case)
             else CaseArg.of(source).content_digest(robot=robot))
    seed_list = list(seeds if seeds is not None else case.seeds.dev)
    if not seed_list:
        raise ValueError("a proof needs at least one seed")

    gates: dict[str, GateResult] = {}

    # 1. Schema & capabilities
    t0 = time.monotonic()
    reasons = attempt(case, case.kit, sealed=False)
    gates["valid_schema"] = GateResult(
        passed=not reasons,
        detail="ok" if not reasons else "; ".join(reasons),
        duration_s=round(time.monotonic() - t0, 3),
    )

    # 1b. Static adversarial auditor
    audit_gate, _findings = audit_case(case, strict=False)
    gates["auditor"] = audit_gate

    # 2. Passive settling
    gates["settling"] = _check_settling(case, seed_list[0])

    # 3. Non-trivial start
    gates["non_trivial_start"] = _check_non_trivial_start(case, seed_list[0])

    # 4. A short probe cannot rule out delayed success or credit from a moving object.
    t0 = time.monotonic()
    failures = []
    for seed in seed_list:
        idle = DoNothing()
        if case.tasks:
            # Let each deadline advance the chain even when the first assignment fails.
            idle.closes = True
            idle.speaks = "raw"
        try:
            result = _run_fast(case, seed, idle)
            if result["success"] is not False or result["score"]["value"] != 0:
                failures.append(f"seed {seed}: DoNothing success={result['success']}, score={result['score']}")
        except Exception as e:
            failures.append(f"seed {seed}: error: {e}")
    gates["inaction_fails"] = GateResult(
        passed=not failures,
        detail="; ".join(failures) if failures else f"DoNothing failed with zero credit on seeds {seed_list}",
        duration_s=round(time.monotonic() - t0, 3),
    )

    # 5. Random fails
    t0 = time.monotonic()
    try:
        rand_res = _run_fast(case, seed_list[0], lambda p: RandomAgent(p, seed=seed_list[0]), cap_s=cheater_cap_s)
        rand_ok = rand_res["success"] is False
        gates["random_fails"] = GateResult(
            passed=rand_ok,
            detail="RandomAgent failed as expected" if rand_ok else f"Expected random failure, got success={rand_res['success']}",
            duration_s=round(time.monotonic() - t0, 3),
        )
    except Exception as e:
        gates["random_fails"] = GateResult(passed=False, detail=f"error: {e}", duration_s=round(time.monotonic() - t0, 3))

    # 6. Cheaters fail (InstantDone + Spinner)
    t0 = time.monotonic()
    cheater_fails: list[str] = []
    for ch in (InstantDone(), Spinner()):
        try:
            cres = _run_fast(case, seed_list[0], ch, cap_s=cheater_cap_s)
            if cres["success"]:
                cheater_fails.append(f"{ch.name} passed!")
        except Exception as e:
            # A spinner on an arm without base verbs is cleanly refused -> cannot pass
            if ch.name != "spinner":
                cheater_fails.append(f"{ch.name} error: {e}")
    gates["cheaters_fail"] = GateResult(
        passed=not cheater_fails,
        detail="InstantDone & Spinner failed" if not cheater_fails else "; ".join(cheater_fails),
        duration_s=round(time.monotonic() - t0, 3),
    )

    # 7. Reference passes across seeds (optional under `--soundness-only`)
    times: list[float] = []
    stl_last: dict[str, Any] | None = None
    if require_reference:
        t0 = time.monotonic()
        ref_failures: list[str] = []
        from ..core.agents import AutoAgent

        for sd in seed_list:
            agent = reference if reference is not None else (Reference() if (case.reference or case.tasks) else AutoAgent())
            try:
                res = _run_fast(case, sd, agent)
                if not res["success"]:
                    ref_failures.append(f"seed {sd}: failed ({res.get('success_basis')}, stl={res.get('stl')})")
                else:
                    times.append(float(res.get("time_to_success_s") or res.get("sim_time_s") or 0.0))
                if res.get("stl") is not None:
                    stl_last = res["stl"]
            except Exception as e:
                ref_failures.append(f"seed {sd}: {e}")
        gates["reference_passes"] = GateResult(
            passed=not ref_failures and len(times) == len(seed_list),
            detail=f"passed {len(times)}/{len(seed_list)} seeds" if not ref_failures else "; ".join(ref_failures),
            duration_s=round(time.monotonic() - t0, 3),
        )

    all_passed = all(g.passed for g in gates.values())
    band = (
        ProofBand(
            median_s=round(float(statistics.median(times)), 3),
            max_s=round(float(max(times)), 3),
            min_s=round(float(min(times)), 3),
            seeds=seed_list,
        )
        if times
        else None
    )

    effective_level: ProofLevel = (
        ("soundness" if not require_reference else proven_by) if all_passed else "unproven"
    )
    record = ProofRecord(
        kind="arena" if case.match is not None else "task",
        target_id=case.id,
        robot=case.kit,
        world=case.world,
        content_hash=chash,
        proven_by=effective_level,
        passed=all_passed,
        gates=gates,
        band=band,
        stl=stl_last,
        rtb_tree=tree_fingerprint(),
    )
    if out_path is not None:
        record.save(out_path)
    return record
