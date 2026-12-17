"""Side-by-side controller regression diff (`rtb diff <run_a> <run_b> [--json]`).

Compares two `rtb run` output directories (`report.json` + trial folders) with deterministic bootstrap 95% confidence
intervals on pass-rate and score deltas, secondary metric deltas, and direct `rtb autopsy` commands for every regression.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ..exits import Refused
from ..record.reader import TrialRecord


def _load_report(run_dir: str | Path) -> tuple[Path, dict[str, Any]]:
    p = Path(run_dir)
    if p.is_file() and p.name == "report.json":
        root, rep_file = p.parent, p
    elif p.is_dir() and (p / "report.json").is_file():
        root, rep_file = p, p / "report.json"
    else:
        raise Refused(f"no report.json found in {p}")
    try:
        data = json.loads(rep_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise Refused(f"cannot read {rep_file}: {e}") from None
    if not isinstance(data, dict) or not isinstance(data.get("trials"), list):
        raise Refused(f"malformed report.json at {rep_file}")
    return root, data


def _trial_key(t: dict[str, Any]) -> tuple[str, str, int, int]:
    return (
        str(t.get("case") or t.get("label") or t.get("id")),
        str(t.get("robot") or ""),
        int(t.get("seed", 0)),
        int(t.get("repeat", 0)),
    )


def _trial_metrics(run_root: Path, trial: dict[str, Any]) -> dict[str, float]:
    tid = trial.get("id")
    if not tid:
        return {}
    rec = TrialRecord.load(run_root / tid)
    return rec.metrics


def _bootstrap_ci(deltas: list[float], *, n_boot: int = 2000, seed: int = 0) -> list[float] | None:
    if not deltas:
        return None
    arr = np.asarray(deltas, dtype=float)
    if len(arr) == 1:
        v = round(float(arr[0]), 4)
        return [v, v]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return [round(float(lo), 4), round(float(hi), 4)]


def _load_trial_result(path: str | Path) -> tuple[Path, TrialRecord] | None:
    rec = TrialRecord.load(path)
    if not rec.world_result:
        return None
    return rec.root, rec


def _diff_single_trials(root_a: Path, rec_a: TrialRecord, root_b: Path, rec_b: TrialRecord) -> dict[str, Any]:
    """Compare two single trial folders (`result.json` vs `result.json`), boxed or step-locked."""
    res_a, res_b = rec_a.world_result, rec_b.world_result
    a, b = rec_a.judged, rec_b.judged
    if a is None or b is None:
        raise Refused(f"cannot compare an unjudged trial: {root_a if a is None else root_b}")

    def timing(rec: TrialRecord):
        run = rec.trial_meta.get("run") or {}
        return rec.world_result.get("limit_s"), run.get("limit_override_s"), run.get("time_scale")

    # A chain can end early. Compare the budgets on the assignments both sides reached.
    changed_clock = timing(rec_a) != timing(rec_b) or any(
        x.get("limit_s") != y.get("limit_s") for x, y in zip(res_a.get("tasks") or (), res_b.get("tasks") or ())
    )
    # Development forks of the same recording can deliberately vary the remaining time.
    siblings = res_a.get("forked_from") and res_a["forked_from"] == res_b.get("forked_from")
    if changed_clock and not siblings:
        raise Refused("cannot compare trials with different time limits")
    pa, pb = float(a[0]), float(b[0])
    sa, sb = a[1], b[1]
    score_delta = round(sb - sa, 4) if sa is not None and sb is not None else None
    part_a, part_b = rec_a.partial, rec_b.partial
    def peak(part: dict, result: dict) -> float:
        score = result.get("score")
        return float(part.get("peak_progress", score.get("progress", 0.0) if isinstance(score, dict) else 0.0))

    peak_a, peak_b = peak(part_a, res_a), peak(part_b, res_b)
    auc_a = float(part_a.get("progress_auc", 0.0))
    auc_b = float(part_b.get("progress_auc", 0.0))
    ta, tb = rec_a.sim_time_s, rec_b.sim_time_s
    ma, mb = rec_a.metrics, rec_b.metrics
    cost_a, cost_b = rec_a.cost_usd, rec_b.cost_usd
    metric_deltas = {k: round(mb[k] - ma[k], 4) for k in sorted(set(ma) & set(mb))}

    # each run's milestones, a chain's from every one of its tasks; none where either record lacks a task's breakdown
    ms_a, ms_b = rec_a.milestones, rec_b.milestones
    if ms_a is None or ms_b is None:
        ms_a = ms_b = {}
    milestone_deltas = []
    for mname in sorted(set(ms_a) | set(ms_b)):
        ca = float((ms_a.get(mname) or {}).get("credit", 0.0))
        cb = float((ms_b.get(mname) or {}).get("credit", 0.0))
        milestone_deltas.append({
            "name": mname,
            "credit_a": round(ca, 4),
            "credit_b": round(cb, 4),
            "delta": round(cb - ca, 4),
            "achieved_a": bool((ms_a.get(mname) or {}).get("achieved", False)),
            "achieved_b": bool((ms_b.get(mname) or {}).get("achieved", False)),
        })

    regressions = []
    fixes = []
    if pa == 1.0 and pb == 0.0:
        regressions.append({
            "case": rec_b.case_id,
            "robot": rec_b.robot_name,
            "seed": rec_b.seed,
            "id_a": root_a.name,
            "id_b": root_b.name,
            "why_b": res_b.get("success_basis"),
            "autopsy_cmd": f"rtb autopsy {root_b}",
        })
    elif pa == 0.0 and pb == 1.0:
        fixes.append({
            "case": rec_b.case_id,
            "robot": rec_b.robot_name,
            "seed": rec_b.seed,
            "id_a": root_a.name,
            "id_b": root_b.name,
            "why_a": res_a.get("success_basis"),
            "why_b": res_b.get("success_basis"),
        })

    solver_a = (rec_a.wrapper or {}).get("player") or res_a.get("agent") or root_a.name
    solver_b = (rec_b.wrapper or {}).get("player") or res_b.get("agent") or root_b.name
    return {
        "ok": True,
        "kind": "trial",
        **({"warning": "These forks use different time limits. Score changes may reflect the clock."}
           if changed_clock else {}),
        "run_a": {
            "folder": str(root_a),
            "bench": rec_a.case_id,
            "solver": solver_a,
            "judged": 1,
            "passed": int(pa),
            "pass_rate": pa,
            "mean_score": round(sa, 4) if sa is not None else None,
            "peak_partial": round(peak_a, 4),
            "progress_auc": round(auc_a, 4),
            "cost_usd": round(cost_a, 4),
        },
        "run_b": {
            "folder": str(root_b),
            "bench": rec_b.case_id,
            "solver": solver_b,
            "judged": 1,
            "passed": int(pb),
            "pass_rate": pb,
            "mean_score": round(sb, 4) if sb is not None else None,
            "peak_partial": round(peak_b, 4),
            "progress_auc": round(auc_b, 4),
            "cost_usd": round(cost_b, 4),
        },
        "paired_trials": 1,
        "pass_rate_delta": round(pb - pa, 4),
        "pass_rate_ci95": [round(pb - pa, 4), round(pb - pa, 4)],
        "score_delta": score_delta,
        "score_ci95": [score_delta, score_delta] if score_delta is not None else None,
        "peak_partial_delta": round(peak_b - peak_a, 4),
        "progress_auc_delta": round(auc_b - auc_a, 4),
        "milestone_deltas": milestone_deltas,
        "mean_time_delta_s": round(tb - ta, 3),
        "cost_delta_usd": round(cost_b - cost_a, 4),
        "metric_deltas": metric_deltas,
        "unchanged_pass": 1 if (pa == 1.0 and pb == 1.0) else 0,
        "unchanged_fail": 1 if (pa == 0.0 and pb == 0.0) else 0,
        "regressions": regressions,
        "fixes": fixes,
    }


def diff_runs(run_a: str | Path, run_b: str | Path, *, n_boot: int = 2000) -> dict[str, Any]:
    """Compare two `rtb run` folders (`report.json`) OR two single-trial folders (`result.json`)."""
    try:
        root_a, rep_a = _load_report(run_a)
        root_b, rep_b = _load_report(run_b)
    except Refused:
        tr_a = _load_trial_result(run_a)
        tr_b = _load_trial_result(run_b)
        if tr_a is not None and tr_b is not None:
            return _diff_single_trials(tr_a[0], tr_a[1], tr_b[0], tr_b[1])
        raise

    by_a = {_trial_key(t): t for t in rep_a["trials"] if t.get("outcome") in ("passed", "failed")}
    by_b = {_trial_key(t): t for t in rep_b["trials"] if t.get("outcome") in ("passed", "failed")}
    common = sorted(set(by_a) & set(by_b))
    changed = []

    pass_deltas: list[float] = []
    score_deltas: list[float] = []
    time_deltas: list[float] = []
    metric_pairs: dict[str, list[float]] = {}
    regressions: list[dict[str, Any]] = []
    fixes: list[dict[str, Any]] = []
    unchanged_pass = 0
    unchanged_fail = 0

    for key in common:
        ta, tb = by_a[key], by_b[key]
        if not ta.get("case_digest") or not tb.get("case_digest"):
            raise Refused(f"cannot compare {key[0]}: missing case digest")
        # Older reports predate the resolved clocks. They have only the original case digest.
        fields = ("case_digest", "cameras_disabled", "limit_override_s", "time_scale")
        if "task_limits_s" in ta and "task_limits_s" in tb:
            fields += ("limit_s", "task_limits_s")
        if any(ta.get(field) != tb.get(field) for field in fields):
            changed.append({"case": key[0], "robot": key[1], "seed": key[2], "repeat": key[3],
                            "id_a": ta.get("id"), "id_b": tb.get("id")})
            continue
        pa, pb = (1.0 if ta.get("success") else 0.0), (1.0 if tb.get("success") else 0.0)
        pass_deltas.append(pb - pa)
        sa, sb = ta.get("score"), tb.get("score")
        if isinstance(sa, (int, float)) and isinstance(sb, (int, float)):
            score_deltas.append(float(sb) - float(sa))
        t_a, t_b = ta.get("time_s"), tb.get("time_s")
        if isinstance(t_a, (int, float)) and isinstance(t_b, (int, float)):
            time_deltas.append(float(t_b) - float(t_a))

        ma, mb = _trial_metrics(root_a, ta), _trial_metrics(root_b, tb)
        for mk in set(ma) & set(mb):
            metric_pairs.setdefault(mk, []).append(mb[mk] - ma[mk])

        if pa == 1.0 and pb == 0.0:
            tb_dir = root_b / str(tb.get("id", ""))
            regressions.append({
                "case": key[0],
                "robot": key[1],
                "seed": key[2],
                "id_a": ta.get("id"),
                "id_b": tb.get("id"),
                "why_b": tb.get("why"),
                "autopsy_cmd": f"rtb autopsy {tb_dir}",
            })
        elif pa == 0.0 and pb == 1.0:
            fixes.append({
                "case": key[0],
                "robot": key[1],
                "seed": key[2],
                "id_a": ta.get("id"),
                "id_b": tb.get("id"),
                "why_a": ta.get("why"),
                "why_b": tb.get("why"),
            })
        elif pa == 1.0:
            unchanged_pass += 1
        else:
            unchanged_fail += 1

    def _summary(root: Path, rep: dict[str, Any], judged: dict) -> dict[str, Any]:
        vals = list(judged.values())
        n = len(vals)
        passed = sum(1 for t in vals if t.get("success"))
        scores = [float(t["score"]) for t in vals if isinstance(t.get("score"), (int, float))]
        cost = sum(float(t.get("cost_usd") or 0.0) for t in rep.get("trials") or [])
        return {
            "folder": str(root),
            "bench": (rep.get("bench") or {}).get("name"),
            "solver": rep.get("solver"),
            "judged": n,
            "passed": passed,
            "pass_rate": round(passed / n, 4) if n else None,
            "mean_score": round(float(np.mean(scores)), 4) if scores else None,
            "cost_usd": round(cost, 4),
        }

    sum_a = _summary(root_a, rep_a, by_a)
    sum_b = _summary(root_b, rep_b, by_b)

    return {
        "ok": True,
        "run_a": sum_a,
        "run_b": sum_b,
        "paired_trials": len(pass_deltas),
        "changed_trials": changed,
        "pass_rate_delta": round(float(np.mean(pass_deltas)), 4) if pass_deltas else None,
        "pass_rate_ci95": _bootstrap_ci(pass_deltas, n_boot=n_boot),
        "score_delta": round(float(np.mean(score_deltas)), 4) if score_deltas else None,
        "score_ci95": _bootstrap_ci(score_deltas, n_boot=n_boot),
        "mean_time_delta_s": round(float(np.mean(time_deltas)), 3) if time_deltas else None,
        "cost_delta_usd": round(sum_b["cost_usd"] - sum_a["cost_usd"], 4),
        "metric_deltas": {k: round(float(np.mean(v)), 4) for k, v in sorted(metric_pairs.items())},
        "unchanged_pass": unchanged_pass,
        "unchanged_fail": unchanged_fail,
        "regressions": regressions,
        "fixes": fixes,
    }


def render_diff(d: dict[str, Any]) -> str:
    """Format a run diff report for terminal output."""
    a, b = d["run_a"], d["run_b"]
    lines = [
        f"Diff: {a['solver']} ({a['folder']}) -> {b['solver']} ({b['folder']})",
        f"  paired trials: {d['paired_trials']} (regressions={len(d['regressions'])}, fixes={len(d['fixes'])}, "
        f"unchanged_pass={d['unchanged_pass']}, unchanged_fail={d['unchanged_fail']})",
        f"  pass rate:     {a['pass_rate']} -> {b['pass_rate']} "
        f"(delta={d['pass_rate_delta']}, 95% CI={d['pass_rate_ci95']})",
        f"  mean score:    {a['mean_score']} -> {b['mean_score']} "
        f"(delta={d['score_delta']}, 95% CI={d['score_ci95']})",
        f"  time / cost:   delta_time={d['mean_time_delta_s']}s, delta_cost=${d['cost_delta_usd']}",
    ]
    if d.get("warning"):
        lines.append(f"  {d['warning']}")
    if d.get("changed_trials"):
        lines.append("  Changed inputs excluded from paired comparisons:")
        for t in d["changed_trials"]:
            lines.append(f"    - {t['case']} [{t['robot']} seed {t['seed']} repeat {t['repeat']}]")
    if d.get("metric_deltas"):
        md = ", ".join(f"{k}={v:+.4f}" for k, v in d["metric_deltas"].items())
        lines.append(f"  metrics:       {md}")
    if d["regressions"]:
        lines.append("  Regressions (passed in A -> failed in B):")
        for r in d["regressions"]:
            lines.append(f"    - {r['case']} [{r['robot']} seed {r['seed']}]: {r.get('why_b')}  ->  {r['autopsy_cmd']}")
    if d["fixes"]:
        lines.append("  Fixes (failed in A -> passed in B):")
        for f in d["fixes"]:
            lines.append(f"    + {f['case']} [{f['robot']} seed {f['seed']}]: {f.get('why_b')}")
    return "\n".join(lines)
