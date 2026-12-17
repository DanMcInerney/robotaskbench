"""Counterfactual Physical Generalization & World-Model Stress Profiler (`rtb stress`, Phase 8.3).

Separates open-loop trajectory memorizers from genuine closed-loop physical controllers & world models by
automatically sweeping 4 orthogonal physical stress axes in parallel (powered by `run_fast_batch`):
1. `mass`: payload/body mass scaling (`1.0x -> 2.2x`)
2. `friction`: floor/surface traction drop (`1.0x -> 0.25x`)
3. `wind`: crosswind disturbance (`0 -> 8 m/s`)
4. `shock`: mid-episode counterfactual lateral shove + actuator lag/sensor noise (`ideal -> lab -> field + shove`)

Computes per-axis **Physical Generalization Curves**, **Area Under Generalization Curve (AUGC)**, exact
**Resilience Frontier (breaking point)**, and a composite **World-Model Resilience Index (0–100)**.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from ..core.agents import Agent
from ..core.case_arg import resolve_case
from ..core.case import Case, Realism, ShockSpec
from ..core.perturbations import Perturbations
from ..trial.fast_batch import BatchJob, make_agent_factory, run_fast_batch

DEFAULT_AXES: dict[str, list[tuple[str, float, dict[str, Any]]]] = {
    "mass": [
        ("1.0x", 1.0, {"perturbations": {"mass_scale": [1.0, 1.0]}}),
        ("1.4x", 1.4, {"perturbations": {"mass_scale": [1.4, 1.4]}}),
        ("1.8x", 1.8, {"perturbations": {"mass_scale": [1.8, 1.8]}}),
        ("2.2x", 2.2, {"perturbations": {"mass_scale": [2.2, 2.2]}}),
    ],
    "friction": [
        ("1.0x", 1.0, {"perturbations": {"friction_scale": [1.0, 1.0]}}),
        ("0.7x", 0.7, {"perturbations": {"friction_scale": [0.7, 0.7]}}),
        ("0.45x", 0.45, {"perturbations": {"friction_scale": [0.45, 0.45]}}),
        ("0.25x", 0.25, {"perturbations": {"friction_scale": [0.25, 0.25]}}),
    ],
    "wind": [
        ("0m/s", 0.0, {"perturbations": {"wind_mps": [0.0, 0.0, 0.0]}}),
        ("3m/s", 3.0, {"perturbations": {"wind_mps": [0.0, 3.0, 0.0]}}),
        ("6m/s", 6.0, {"perturbations": {"wind_mps": [0.0, 6.0, 0.0]}}),
        ("9m/s", 9.0, {"perturbations": {"wind_mps": [0.0, 9.0, 0.0]}}),
    ],
    "shock": [
        ("ideal", 0.0, {"realism": {}}),
        ("lab", 1.0, {"realism": {"profile": "lab"}}),
        (
            "lab+shove",
            2.0,
            {
                "realism": {
                    "profile": "lab",
                    "shocks": [
                        {"t_s": 0.8, "entity": "robot", "accel_g": [0.0, 0.35, 0.0], "duration_s": 0.25, "label": "lateral_shove"}
                    ],
                }
            },
        ),
        (
            "field+shove",
            3.0,
            {
                "realism": {
                    "profile": "field",
                    "shocks": [
                        {"t_s": 0.8, "entity": "robot", "accel_g": [0.0, 0.75, 0.0], "duration_s": 0.30, "label": "heavy_shove"}
                    ],
                }
            },
        ),
    ],
}


def _apply_stress(case: Case, patch: dict[str, Any], *, baseline: str = "ideal") -> Case:
    updates: dict[str, Any] = {}
    if baseline == "ideal" and "realism" not in patch:
        # Keep non-shock axes comparable to the shared ideal nominal point (preserving falls_fail if set)
        updates["realism"] = Realism(falls_fail=bool(case.realism.falls_fail))
    if "perturbations" in patch:
        updates["perturbations"] = Perturbations.model_validate(patch["perturbations"])
    if "realism" in patch:
        rdict = dict(patch["realism"])
        if case.realism.falls_fail and "falls_fail" not in rdict:
            rdict["falls_fail"] = True
        if "shocks" in rdict:
            rdict["shocks"] = [ShockSpec.model_validate(s) for s in rdict["shocks"]]
        updates["realism"] = Realism.model_validate(rdict)
    return case.model_copy(update=updates)


def _trapezoid_auc(ys: list[float]) -> float:
    if not ys:
        return 0.0
    if len(ys) == 1:
        return float(ys[0])
    step = 1.0 / (len(ys) - 1)
    return float(sum(0.5 * (ys[i] + ys[i + 1]) * step for i in range(len(ys) - 1)))


def stress_test(
    case_or_path: Case | str | Path,
    agent_factory: Callable[[BatchJob], Agent] | Callable[[], Agent] | None = None,
    *,
    robot: str | None = None,
    solver: str | None = None,
    axes: Sequence[str] = ("mass", "friction", "wind", "shock"),
    seeds: Sequence[int] = (0,),
    baseline: str = "ideal",
    workers: int | None = None,
    out_json: str | Path | None = None,
) -> dict[str, Any]:
    """Run a multi-axis physical stress & counterfactual shock profile, returning AUGC & World-Model Resilience Index."""
    base_case = resolve_case(case_or_path, robot=robot)
    factory = agent_factory if agent_factory is not None else make_agent_factory(solver or "auto")
    selected = [a for a in axes if a in DEFAULT_AXES]
    if not selected:
        raise ValueError(f"no valid stress axes in {axes!r}; choose from {list(DEFAULT_AXES)}")

    # Deduplicate the shared nominal (level 0) trial across axes when baseline == "ideal"
    jobs: list[BatchJob] = []
    shared_nominal_seeds: set[int] = set()
    if baseline == "ideal":
        for seed in seeds:
            s = int(seed)
            shared_nominal_seeds.add(s)
            nom_case = _apply_stress(base_case, {}, baseline="ideal")
            jobs.append(
                BatchJob(
                    id=f"nominal:s{s}",
                    case=nom_case,
                    seed=s,
                    tag="nominal",
                    meta={"axis": "nominal", "level_idx": 0, "label": "nominal", "magnitude": 0.0},
                )
            )

    for axis in selected:
        for level_idx, (label, mag, patch) in enumerate(DEFAULT_AXES[axis]):
            if baseline == "ideal" and level_idx == 0:
                continue  # reuses shared nominal trial cleanly!
            stressed = _apply_stress(base_case, patch, baseline=baseline)
            for seed in seeds:
                jobs.append(
                    BatchJob(
                        id=f"{axis}:{label}:s{seed}",
                        case=stressed,
                        seed=int(seed),
                        tag=axis,
                        meta={"axis": axis, "level_idx": level_idx, "label": label, "magnitude": mag},
                    )
                )

    batch = run_fast_batch(jobs, factory, workers=workers)

    # Aggregate per-axis generalization curves, AUGC & breaking points
    axis_reports: dict[str, dict[str, Any]] = {}
    all_augcs: list[float] = []
    nominal_scores: list[float] = []
    stressed_scores: list[float] = []
    nominal_rows = [r for r in batch["trials"] if r["meta"]["axis"] == "nominal"]

    for axis in selected:
        levels = DEFAULT_AXES[axis]
        curve: list[dict[str, Any]] = []
        breaking_point: str | None = None
        for idx, (label, mag, _) in enumerate(levels):
            if baseline == "ideal" and idx == 0:
                rows = nominal_rows
            else:
                rows = [r for r in batch["trials"] if r["meta"]["axis"] == axis and r["meta"]["level_idx"] == idx]
            pr = sum(1 for r in rows if r["success"]) / max(1, len(rows))
            ms = sum(r["score"] for r in rows) / max(1, len(rows))
            mp = sum(r["progress"] for r in rows) / max(1, len(rows))
            curve.append({
                "label": label,
                "magnitude": mag,
                "pass_rate": round(pr, 4),
                "mean_score": round(ms, 4),
                "mean_progress": round(mp, 4),
            })
            if idx == 0:
                nominal_scores.append(ms)
            else:
                stressed_scores.append(ms)
            if breaking_point is None and ms < 0.70:
                breaking_point = label

        augc = _trapezoid_auc([pt["mean_score"] for pt in curve])
        all_augcs.append(augc)
        axis_reports[axis] = {
            "augc": round(augc, 4),
            "breaking_point": breaking_point or "unbroken",
            "curve": curve,
        }

    overall_augc = sum(all_augcs) / max(1, len(all_augcs))
    nom = sum(nominal_scores) / max(1, len(nominal_scores))
    strs = sum(stressed_scores) / max(1, len(stressed_scores))
    retention = min(1.0, strs / max(nom, 1e-4)) if nom > 0.05 else 0.0
    wm_index = round(100.0 * (0.55 * overall_augc + 0.45 * retention), 1)

    diagnosis = (
        "world_model_resilient"
        if wm_index >= 75.0
        else "moderately_robust"
        if wm_index >= 45.0
        else "fragile_or_memorized"
    )

    report = {
        "case": base_case.id,
        "robot": base_case.kit,
        "seeds": list(seeds),
        "axes": axis_reports,
        "overall_augc": round(overall_augc, 4),
        "nominal_score": round(nom, 4),
        "stressed_score": round(strs, 4),
        "retention_ratio": round(retention, 4),
        "world_model_resilience_index": wm_index,
        "classification": diagnosis,
        "throughput": {
            "trials": batch["count"],
            "workers": batch["workers"],
            "wall_s": batch["wall_s"],
            "total_sim_time_s": batch["total_sim_time_s"],
            "aggregate_rtf": batch["aggregate_rtf"],
        },
    }
    if out_json is not None:
        out = Path(out_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def render_stress_report(rep: dict[str, Any]) -> str:
    lines = [
        f"Physical Stress Profile: {rep['case']} ({rep['robot']})",
        f"  World-Model Resilience Index: {rep['world_model_resilience_index']}/100 ({rep['classification']})",
        f"  Overall AUGC: {rep['overall_augc']:.3f} | Nominal: {rep['nominal_score']:.3f} -> Stressed: {rep['stressed_score']:.3f} (retention={rep['retention_ratio']:.2f})",
        f"  Throughput:   {rep['throughput']['trials']} trials on {rep['throughput']['workers']} threads in {rep['throughput']['wall_s']}s ({rep['throughput']['aggregate_rtf']}x RTF)",
    ]
    for axis, info in rep["axes"].items():
        pts = " -> ".join(f"{p['label']}:{p['mean_score']:.2f}" for p in info["curve"])
        lines.append(f"  [{axis:<8}] AUGC={info['augc']:.3f} | frontier={info['breaking_point']:<11} | {pts}")
    return "\n".join(lines)
