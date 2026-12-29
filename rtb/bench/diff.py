"""`rtb diff A B [--json]`: two runs, or two trials, compared trial by trial, with bootstrap 95 % intervals of the
change in pass rate and score, and an `rtb autopsy` command for each regression."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..exits import Refused
from ..record.reader import TrialRecord, read_json, seconds

INPUTS = ("case_digest", "cameras_disabled", "limit_override_s", "time_scale", "limit_s", "task_limits_s")


def _run(path: str | Path) -> dict[str, Any] | None:
    """A run's folder, or its report.json, as what is compared: who played, and its report's rows."""
    file = Path(path) if Path(path).name == "report.json" else Path(path) / "report.json"
    if (report := read_json(file)) is None:
        return None
    return {"folder": file.parent, "bench": report["bench"]["name"], "solver": report["solver"],
            "rows": [{**row, "folder": file.parent / row["id"]} for row in report["trials"]]}


def _lone(path: str | Path) -> dict[str, Any] | None:
    """A trial's folder, as a run of that trial."""
    rec = TrialRecord.load(path)
    if not rec.world_result:
        return None
    if rec.judged is None:
        raise Refused(f"cannot compare an unjudged trial: {rec.root}")
    success, score = rec.judged
    row = {"case": rec.case_id, "robot": rec.robot_name, "seed": rec.seed, "repeat": 0, "id": rec.root.name,
           "outcome": "passed" if success else "failed", "success": success, "score": score, "time_s": rec.sim_time_s,
           "why": rec.world_result.get("success_basis"), "cost_usd": rec.cost_usd, "folder": rec.root}
    return {"folder": rec.root, "bench": rec.case_id, "rows": [row],
            "solver": (rec.wrapper or {}).get("player") or rec.world_result.get("agent") or rec.root.name}


def _mean(values: list[float], digits: int = 4) -> float | None:
    return round(float(np.mean(values)), digits) if values else None


def _interval(deltas: list[float]) -> list[float] | None:
    if len(deltas) < 2:
        return None  # one pair says nothing of how sure it is
    means = np.random.default_rng(0).choice(deltas, (2000, len(deltas))).mean(axis=1)
    return [round(float(q), 4) for q in np.quantile(means, [0.025, 0.975])]


def _judged(run: dict[str, Any]) -> dict[tuple, dict[str, Any]]:
    return {(row["case"], row["robot"], row["seed"], row["repeat"]): row
            for row in run["rows"] if row["outcome"] in ("passed", "failed")}


def _summary(run: dict[str, Any]) -> dict[str, Any]:
    rows = _judged(run).values()
    return {"folder": str(run["folder"]), "bench": run["bench"], "solver": run["solver"], "judged": len(rows),
            "passed": sum(row["success"] for row in rows), "pass_rate": _mean([row["success"] for row in rows]),
            "mean_score": _mean([row["score"] for row in rows if row["score"] is not None]),
            "cost_usd": round(sum(row["cost_usd"] or 0.0 for row in run["rows"]), 4)}


def _compare(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    by_a, by_b = _judged(a), _judged(b)
    pairs = [(by_a[key], by_b[key]) for key in sorted(by_a.keys() & by_b.keys())]
    same = [(x, y) for x, y in pairs if all(x.get(k) == y.get(k) for k in INPUTS)]

    def told(chosen: list[tuple[dict, dict]]) -> list[dict[str, Any]]:
        return [{**{k: y[k] for k in ("case", "robot", "seed", "repeat")}, "id_a": x["id"], "id_b": y["id"],
                 "why_a": x["why"], "why_b": y["why"], "autopsy_cmd": f"rtb autopsy {y['folder']}"} for x, y in chosen]

    def deltas(key: str) -> list[float]:
        return [float(y[key]) - float(x[key]) for x, y in same if None not in (x[key], y[key])]

    metrics: dict[str, list[float]] = {}
    for x, y in same:
        was, now = TrialRecord.load(x["folder"]).metrics, TrialRecord.load(y["folder"]).metrics
        for name in was.keys() & now.keys():
            metrics.setdefault(name, []).append(now[name] - was[name])
    sum_a, sum_b = _summary(a), _summary(b)
    return {
        "ok": True,
        "run_a": sum_a,
        "run_b": sum_b,
        "paired_trials": len(same),
        "changed_trials": told([pair for pair in pairs if pair not in same]),
        "pass_rate_delta": _mean(deltas("success")),
        "pass_rate_ci95": _interval(deltas("success")),
        "score_delta": _mean(deltas("score")),
        "score_ci95": _interval(deltas("score")),
        "mean_time_delta_s": _mean(deltas("time_s"), 3),
        "cost_delta_usd": round(sum_b["cost_usd"] - sum_a["cost_usd"], 4),
        "metric_deltas": {name: _mean(values) for name, values in sorted(metrics.items())},
        "unchanged_pass": sum(x["success"] and y["success"] for x, y in same),
        "unchanged_fail": sum(not x["success"] and not y["success"] for x, y in same),
        "regressions": told([(x, y) for x, y in same if x["success"] and not y["success"]]),
        "fixes": told([(x, y) for x, y in same if y["success"] and not x["success"]]),
    }


def _breakdown(a: TrialRecord, b: TrialRecord) -> dict[str, Any]:
    """What two trials alone also compare: their progress, milestone by milestone."""
    was, now = a.world_result, b.world_result

    def clocks(rec: TrialRecord) -> tuple:
        run = rec.trial_meta.get("run") or {}
        return rec.world_result.get("limit_s"), run.get("limit_override_s"), run.get("time_scale")

    # A chain can end early: compare the limits of the tasks both reached.
    other_clock = clocks(a) != clocks(b) or any(
        x.get("limit_s") != y.get("limit_s") for x, y in zip(was.get("tasks") or (), now.get("tasks") or ()))
    # Forks of one recording may differ in the time left on purpose.
    if other_clock and not (was.get("forked_from") and was["forked_from"] == now.get("forked_from")):
        raise Refused("cannot compare trials with different time limits")
    miles_a, miles_b, none = a.milestones, b.milestones, {"credit": 0.0, "achieved": False}
    rows = [(name, miles_a.get(name, none), miles_b.get(name, none)) for name in sorted(miles_a.keys() | miles_b.keys())]
    return {
        "kind": "trial",
        **({"warning": "These forks use different time limits. Score changes may reflect the clock."} if other_clock else {}),
        **{f"{key}_delta": round(b.partial.get(key, 0.0) - a.partial.get(key, 0.0), 4)
           for key in ("peak_progress", "progress_auc")},
        "milestone_deltas": [{"name": name, "credit_a": x["credit"], "credit_b": y["credit"],
                              "delta": round(y["credit"] - x["credit"], 4), "achieved_a": x["achieved"],
                              "achieved_b": y["achieved"]} for name, x, y in rows]}


def diff_runs(run_a: str | Path, run_b: str | Path) -> dict[str, Any]:
    a, b = _run(run_a), _run(run_b)
    if a and b:
        return _compare(a, b)
    a, b = _lone(run_a), _lone(run_b)
    if not (a and b):
        raise Refused(f"{run_b if a else run_a} holds neither a run's report.json nor a trial's result")
    # any two trials are compared, whatever they are of
    b["rows"][0].update({k: a["rows"][0][k] for k in ("case", "robot", "seed")})
    return {**_compare(a, b), **_breakdown(TrialRecord.load(run_a), TrialRecord.load(run_b))}


def render_diff(d: dict[str, Any]) -> str:
    a, b = d["run_a"], d["run_b"]
    lines = [
        f"Diff: {a['solver']} ({a['folder']}) -> {b['solver']} ({b['folder']})",
        f"  paired trials: {d['paired_trials']} (regressions={len(d['regressions'])}, fixes={len(d['fixes'])}, "
        f"unchanged_pass={d['unchanged_pass']}, unchanged_fail={d['unchanged_fail']})",
        f"  pass rate:     {a['pass_rate']} -> {b['pass_rate']} "
        f"(delta={d['pass_rate_delta']}, 95% CI={d['pass_rate_ci95']})",
        f"  mean score:    {a['mean_score']} -> {b['mean_score']} "
        f"(delta={d['score_delta']}, 95% CI={d['score_ci95']})",
        f"  time / cost:   delta_time={seconds(d['mean_time_delta_s'])}, delta_cost=${d['cost_delta_usd']}",
    ]
    if d.get("warning"):
        lines.append(f"  {d['warning']}")
    if d["metric_deltas"]:
        lines.append(f"  metrics:       {', '.join(f'{k}={v:+.4f}' for k, v in d['metric_deltas'].items())}")
    for key, title in (("changed_trials", "Changed inputs excluded from paired comparisons"),
                       ("regressions", "Regressions (passed in A -> failed in B)"),
                       ("fixes", "Fixes (failed in A -> passed in B)")):
        if d[key]:
            lines.append(f"  {title}:")
        for t in d[key]:
            what = f"    - {t['case']} [{t['robot']} seed {t['seed']} repeat {t['repeat']}]"
            lines.append(what if key == "changed_trials" else f"{what}: {t['why_b']}  ->  {t['autopsy_cmd']}")
    return "\n".join(lines)
