"""Development sweeps in simulation time with optional synchronous camera exposures.

Workers run ordinary episodes. Parallelism is measured against the same jobs run serially when tuning.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import pickle
import time
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from dataclasses import dataclass
from typing import Any, Literal

from ..core.agents import Agent
from ..core.case import Case
from ..core.runner import run_episode
from ..exits import Refused
from ..fake.plant import KinematicPlant
from .step_locked import agent_for, fidelity


@dataclass(frozen=True)
class BatchJob:
    """One rollout specification inside a parallel fast-batch sweep."""

    id: str
    case: Case
    seed: int = 0
    tag: str = ""
    meta: dict[str, Any] | None = None


def make_agent_factory(solver: str | None = None) -> Callable[[], Agent]:
    """What makes each job's agent, for a solver's name (rtb/trial/step_locked.py's `agent_for`)."""
    return partial(agent_for, solver)


def _run_one(
    job: BatchJob,
    agent_factory: Callable[[BatchJob], Agent],
    control_dt: float,
    *,
    fail_fast: bool = False,
    camera: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    fake = job.case.engine == "fake" or job.case.robot.name == "point"
    if fake:
        plant = KinematicPlant()
    else:
        from ..mujoco.sweep import SweepPlant

        plant = SweepPlant(camera)
    try:
        if fake and camera:
            raise ValueError("camera sweeps require a MuJoCo robot")
        ag = agent_factory(job)
        res = run_episode(plant, job.case, job.seed, ag, clock="fast", control_dt=control_dt, counted=True)
        rep = {} if fake else plant.report()
        return {
            **({} if fake else plant.measurements(rep)),
            "id": job.id,
            "tag": job.tag,
            "seed": job.seed,
            "meta": dict(job.meta or {}),
            "success": bool(res.get("success")),
            "score": float((res.get("score") or {}).get("value", 0.0)),
            "progress": float((res.get("score") or {}).get("progress", 0.0)),
            "peak_progress": float((res.get("partial") or {}).get("peak_progress", 0.0)),
            "progress_auc": float((res.get("partial") or {}).get("progress_auc", 0.0)),
            "sim_time_s": float(res.get("sim_time_s", 0.0)),
            "limit_s": res.get("limit_s"),
            "wall_s": round(time.perf_counter() - t0, 4),
            "safety_factor": float((res.get("safety") or {}).get("factor", 1.0)),
            "sim_fidelity_mode": fidelity(plant),
            "realism_engine": rep.get("realism_engine"),
            "partial": res.get("partial"),
            "stl": res.get("stl"),
            "safety": res.get("safety"),
            "tasks": res.get("tasks"),
        }
    except Exception as exc:
        from ..mujoco.diverged import Diverged

        if fail_fast:
            raise
        return {
            "id": job.id,
            "tag": job.tag,
            "seed": job.seed,
            "meta": dict(job.meta or {}),
            "success": False,
            "score": 0.0,
            "progress": 0.0,
            "peak_progress": 0.0,
            "progress_auc": 0.0,
            "sim_time_s": 0.0,
            "wall_s": round(time.perf_counter() - t0, 4),
            "safety_factor": 0.0,
            "failed": True,
            **({"diverged": True} if isinstance(exc, Diverged) else {}),
            "error": f"{type(exc).__name__}: {exc}",
            "sim_fidelity_mode": "direct_dev_physics",
            "realism_engine": None,
            "partial": None,
            "stl": None,
        }
    finally:
        plant.close()


def _factory_call(factory, _job):
    return factory()


def run_fast_batch(
    jobs: Sequence[BatchJob],
    agent_factory: Callable,
    *,
    workers: int | None = None,
    control_dt: float = 0.05,
    fail_fast: bool = False,
    backend: Literal["thread", "process"] | None = None,
    camera: bool = False,
    tune: bool = False,
) -> dict[str, Any]:
    """Use tune only for repeatable, local agents. It reruns a bounded prefix at different worker counts."""
    import inspect

    if not jobs:
        return {"trials": [], "count": 0, "pass_rate": 0.0, "mean_score": 0.0, "aggregate_rtf": 0.0}
    from ..core.pairs import require_attempt

    for job in jobs:
        require_attempt(job.case)
    if workers is not None and workers < 1:
        raise Refused("workers must be positive")
    if backend is None:
        backend = "process" if camera else "thread"
    if camera and backend != "process":
        raise Refused("camera sweeps use isolated processes to reset renderer state between trials")
    if backend not in ("thread", "process"):
        raise Refused("choose a thread or process backend")
    factory = agent_factory if inspect.signature(agent_factory).parameters else partial(_factory_call, agent_factory)
    # Spawned processes have independent models and renderer contexts. Limit the default memory commitment.
    cpus = getattr(os, "process_cpu_count", os.cpu_count)() or 1
    limit = min(len(jobs), workers or min(cpus, 4 if camera else 16))
    if backend == "process" and (limit > 1 or camera):
        try:
            pickle.dumps(factory)
        except Exception as exc:
            if camera:
                raise Refused("camera sweeps require a serializable agent factory") from exc
            backend = "thread"  # preserve support for in-process closures
    run = partial(_run_one, agent_factory=factory, control_dt=control_dt, camera=camera, fail_fast=fail_fast)
    batch = partial(_batch, run=run, backend=backend, camera=camera)
    if not tune or limit == 1:
        return batch(jobs, workers=limit)

    start = time.perf_counter()
    sample = jobs[:2 * limit]
    best = serial = batch(sample, workers=1)
    if serial["errors"]:
        bad = next(row for row in serial["trials"] if row.get("failed"))
        raise Refused(f"serial tuning trial {bad['id']} failed: {bad['error']}")
    measurements = []
    n = 1
    while n < limit:
        n = min(2 * n, limit)
        candidate = batch(sample, workers=n)
        comparison = _compare_sample(serial, candidate)
        measurements.append(dict(workers=n, wall_s=candidate["wall_s"], overlap=candidate["peak_overlap"],
                                 errors=candidate["errors"], **comparison))
        if comparison["mismatched_trials"] or candidate["errors"]:
            break
        if candidate["wall_s"] < best["wall_s"]:
            best = candidate
    report = best if len(sample) == len(jobs) else batch(jobs, workers=best["workers"])
    report["tuning"] = dict(sample_size=len(sample), serial_s=serial["wall_s"], candidates=measurements,
                            elapsed_s=round(time.perf_counter() - start, 3), **_compare_sample(serial, report))
    return report


def render(found: dict[str, Any], case: Case) -> str:
    lines = []
    if tune := found.get("tuning"):
        lines.append(f"Compared {tune['sample_size']} seeds per setting. Total including tuning {tune['elapsed_s']}s.")
        for tried in tune["candidates"]:
            if tried["mismatched_trials"] or tried["errors"]:
                fields = ", ".join(f"{k} ({v})" for k, v in tried["changed_fields"].items())
                lines.append(f"Rejected {tried['workers']} workers. {tried['mismatched_trials']}/{tune['sample_size']} "
                             f"trials differed starting at {tried['first_mismatch']}. Changes by field were {fields}.")
    lines.append(f"sweep {case.id} ({case.robot.name}), development only, {found['passed']}/{found['count']} passed, "
                 f"{found['errors']} errors, mean_score={found['mean_score']}, "
                 f"mean_peak={found['mean_peak_progress']}, {found['trials_per_s']} trials/s, "
                 f"{found['aggregate_rtf']}x RTF ({found['workers']} workers, {found['backend']}, {found['wall_s']}s wall)")
    if found["errors"]:
        lines.append("the first error: " + next(row["error"] for row in found["trials"] if row.get("failed")))
    return "\n".join(lines)


def _compare_sample(serial, batch):
    """Compare the ordered prefix. Keep image variation distinguishable from a change in score or safety."""
    changes = Counter()
    first = None
    count = 0
    for i, reference in enumerate(serial["trials"]):
        actual = batch["trials"][i]
        fields = (reference.keys() | actual.keys()) - {"wall_s"}
        changed = sorted(k for k in fields if k not in reference or k not in actual or reference[k] != actual[k])
        if changed:
            if not count:
                first = reference["id"]
            count += 1
            changes.update(changed)
    return dict(first_mismatch=first, mismatched_trials=count, changed_fields=dict(changes))


def _worker_logs():
    # Native renderer libraries log to fd 1, including during process shutdown. Reserve stdout for the caller.
    os.dup2(2, 1)


def _batch(jobs, *, run, workers, backend, camera):
    start = time.perf_counter()
    if workers == 1 and not camera:
        ordered = list(map(run, jobs))
    elif backend == "process":
        # Filament's per-process frame history changes pixels even for identical scenes and seeds.
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"), initializer=_worker_logs,
                                 max_tasks_per_child=1 if camera else None) as pool:
            ordered = list(pool.map(run, jobs))
    else:
        # Threads can share the model warmed by the first rollout. Spawned processes cannot.
        ordered = [run(jobs[0])]
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="rtb-batch") as pool:
            ordered.extend(pool.map(run, jobs[1:]))
    wall_s = max(1e-6, time.perf_counter() - start)
    valid = [r for r in ordered if not r.get("failed")]
    events = []
    for row in valid:
        if interval := row.pop("_interval", None):
            events.extend(((interval[0], 1), (interval[1], -1)))
    peak = active = 0
    for _, change in sorted(events):
        active += change
        peak = max(peak, active)

    def mean(key):
        return round(sum(r[key] for r in valid) / len(valid), 4) if valid else None

    total = sum(r["sim_time_s"] for r in valid)
    return {
        "clock_mode": "fast_batch",
        "leaderboard_eligible": False,
        "workers": workers,
        "backend": "serial" if workers == 1 else backend,
        "peak_overlap": peak,
        "count": len(ordered),
        "passed": sum(r["success"] for r in valid),
        "errors": len(ordered) - len(valid),
        "pass_rate": mean("success"),
        "mean_score": mean("score"),
        "mean_progress": mean("progress"),
        "mean_peak_progress": mean("peak_progress"),
        "total_sim_time_s": round(total, 3),
        "wall_s": round(wall_s, 6),
        "aggregate_rtf": round(total / wall_s, 2),
        "trials_per_s": round(len(valid) / wall_s, 3),
        "trials": ordered,
    }
