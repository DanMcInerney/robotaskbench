"""A run's report, report.json and report.md, from its trials' records.

A trial is `not judged` when its record does not count (void every time, stopped or skipped), and `n/a` when its robot
cannot attempt its case. A disqualification, or a fault of the solver's, scores 0. The verdict is passed or failed only
where the trials not judged could not turn it. What depends on the machine is apart (`machine`): another run of the same
file should give the rest again."""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from xml.etree import ElementTree

from ..core import cachefile
from ..core.referee import counted
from ..exits import Exit
from .bench import HOUSE


def plural(n: int, one: str, many: str | None = None) -> str:
    return f"{n} {one if n == 1 else many or one + 's'}"


def wilson(k: int, n: int) -> tuple[float, float] | None:
    """The Wilson score interval of k successes in n tries, at 95 %."""
    if n == 0:
        return None
    z = 1.96
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 3), round(c + h, 3))


def _usd(cost: dict, player) -> float | None:
    """0 for the house or one never started, else what the solver reported; None where nobody said."""
    if isinstance(player, str) and player.split(":")[0] == HOUSE:
        return 0.0
    usd = cost.get("usd")
    return float(usd) if cost.get("source", "none") != "none" and isinstance(usd, (int, float)) else None


def measured_usd(record: dict) -> float | None:
    """What one try cost, every side's together."""
    if record.get("match") or record.get("roster"):
        from ..trial.play import side_cost

        sides = record.get("sides") or {}
        usds = [_usd(side_cost(record, side), sides[side].get("player")) for side in sides]
        return sum(usds) if usds and None not in usds else None
    if "player" not in record:
        players = (record.get("players") or {}).values()
        return 0.0 if players and all(str(p).split(":")[0] == HOUSE for p in players) else None
    return _usd((record.get("result") or {}).get("cost") or record.get("cost") or {}, record.get("player"))


def spent_usd(record: dict) -> float | None:
    """What a trial cost in all its tries, None where any is unknown."""
    usds = [measured_usd(record), *(t.get("cost_usd") for t in record.get("void_tries") or ())]
    return None if None in usds else round(sum(usds), 6)


def refused(record: dict) -> dict | None:
    """What the model's provider refused a solver of the trial's: the `kind`, and how long it waited (`waited_s`)."""
    said = [played["upstream"] for played in (record, *(record.get("sides") or {}).values()) if played.get("upstream")]
    return max(({"kind": s["kind"], "waited_s": s.get("waited_s")} for s in said), key=lambda s: s["waited_s"] or 0,
               default=None)


def in_a_line(reasons) -> str:
    """The first line of each of `reasons` that says anything, on one line."""
    firsts = (next((" ".join(line.split()) for line in str(reason).splitlines() if line.strip()), "")
              for reason in reasons or ())
    return "; ".join(first for first in firsts if first)


def outcome(record: dict | None) -> tuple[str, str]:
    if record is None:
        return "not judged", "it never ran"
    result = record.get("result") or {}
    if result.get("status") == "n/a":
        return "n/a", in_a_line(result.get("reasons")) or "its robot cannot attempt the case"
    tries = len(record.get("void_tries") or ())
    again = f" (after {tries} void {'try' if tries == 1 else 'tries'})" if tries else ""
    if by := refused(record):
        again += (f" ({by['kind']} by its model's provider"
                  + (")" if by["waited_s"] is None else f": it waited {by['waited_s']:g} s)"))
    if not record.get("valid"):
        return "not judged", (in_a_line(record.get("problems")) or "its record does not count") + again
    if record.get("match"):
        won = result.get("outcome")
        said = "a draw" if won == "draw" else f"side {won} won" if won else "no outcome"
        return "judged", f"{said}, {result.get('decided_by')}{again}"
    success, score = counted(result)
    scored = "" if score is None else f", score {score:.4f}"
    if success:
        took = result.get("time_to_success_s")
        return "passed", f"succeeded{'' if took is None else f' in {took:.1f} s'}{scored}{again}"
    claim = result.get("claim")
    why = "it closed with the goal not met" if claim and claim.get("verified") is False else "it did not succeed"
    return "failed", why + scored + again


def trial_row(said: dict, state: str, record: dict | None, why: str | None = None) -> dict:
    result = (record or {}).get("result") or {}
    got, because = ("not judged", f"skipped: {in_a_line([why])}") if state == "skipped" else outcome(record)
    success, score = counted(result) if record and not said.get("na") \
        and record.get("valid") and not record.get("match") else (None, None)
    safety = result.get("safety") or {}
    winner_score = result.get("winner_score") if got == "judged" else None
    return {**said, "outcome": got, "why": because, "success": success, "score": score,
            **({"winner_score": winner_score} if winner_score is not None else {}),
            **({"upstream": by} if record and (by := refused(record)) else {}),
            "time_s": result.get("time_to_success_s") if success else None, "time_ratio": result.get("time_ratio"),
            "contacts": len(safety.get("contacts") or ()), "near_misses": len(safety.get("near_misses") or ()),
            "winner": result.get("outcome"), "decided_by": result.get("decided_by"),
            "cost_usd": spent_usd(record) if record else 0.0 if state == "skipped" else None,  # skipped: never tried
            "void_tries": len((record or {}).get("void_tries") or ())}


def _versus(row: dict) -> bool:
    """A cooperative roster has one shared goal."""
    return row.get("roster_match", False) or (not row.get("roster") and bool(row["players"].keys() - {"robot"}))


def _lone(rows: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        if not _versus(row):
            groups.setdefault((row["entry"], row["robot"]), []).append(row)
    out = []
    for (entry, robot), group in groups.items():
        judged = [r for r in group if r["outcome"] in ("passed", "failed")]
        won = [r for r in judged if r["outcome"] == "passed"]
        times = [r["time_s"] for r in won if r["time_s"] is not None]
        ratios = [r["time_ratio"] for r in won if r["time_ratio"] is not None]
        scores = [r["score"] for r in judged if r["score"] is not None]
        costs = [r["cost_usd"] for r in group if r["outcome"] != "n/a"]
        out.append({"entry": entry, "robot": robot, "cases": len({r["case"] for r in group}), "planned": len(group),
                    "n/a": sum(r["outcome"] == "n/a" for r in group), "judged": len(judged),
                    "succeeded": len(won), "success_ci95": wilson(len(won), len(judged)),
                    "median_time_s": round(statistics.median(times), 2) if times else None,
                    "mean_time_ratio": round(statistics.fmean(ratios), 3) if ratios else None,
                    "mean_score": round(statistics.fmean(scores), 4) if scores else None,
                    "contacts": sum(r["contacts"] for r in judged), "near_misses": sum(r["near_misses"] for r in judged),
                    "not_judged": sum(r["outcome"] == "not judged" for r in group),
                    "void_tries": sum(r["void_tries"] for r in group),
                    "cost_usd": round(sum(c for c in costs if c is not None), 4),
                    "cost_unknown": sum(c is None for c in costs)})
    return out


def _matches(rows: list[dict]) -> list[dict]:
    groups: dict[int, list[dict]] = {}
    for row in rows:
        if _versus(row):
            groups.setdefault(row["entry"], []).append(row)
    out = []
    for entry, group in groups.items():
        by_player: dict[str, dict[str, int]] = {}
        for r in group:
            if r["outcome"] != "judged":
                continue
            winner = r["winner"]
            for side, player in r["players"].items():
                tally = by_player.setdefault(player, {"won": 0, "lost": 0, "drew": 0})
                tally["drew" if winner == "draw" else "won" if side == winner else "lost"] += 1
        out.append({"entry": entry, "case": group[0]["label"], "robot": group[0]["robot"], "planned": len(group),
                    "judged": sum(r["outcome"] == "judged" for r in group),
                    "not_judged": sum(r["outcome"] == "not judged" for r in group), "by_player": by_player,
                    "trials": [{"id": r["id"], "seed": r["seed"], "players": r["players"], "winner": r["winner"],
                                **({"winner_score": r["winner_score"]} if "winner_score" in r else {}),
                                "decided_by": r["decided_by"], "outcome": r["outcome"]} for r in group]})
    return out


def verdict(rows: list[dict], pass_mark: float) -> tuple[bool | None, str]:
    """Whether the run passed (None: no verdict), and its tally in words."""
    lone = [r for r in rows if not _versus(r) and r["outcome"] != "n/a"]
    if not lone:
        played = [r for r in rows if _versus(r)]
        if not played:
            return None, f"nothing to judge: every one of the {len(rows)} trials is N/A"
        judged = sum(r["outcome"] == "judged" for r in played)
        return (True if judged == len(played) else None), f"{judged} of {len(played)} matches' trials judged"
    k = sum(r["outcome"] == "passed" for r in lone)
    open_ = sum(r["outcome"] == "not judged" for r in lone)
    need = pass_mark * len(lone) - 1e-9
    passed = True if k >= need else False if k + open_ < need else None
    aside = [f"{n} {what}" for what, n in (("not judged", open_), ("N/A", sum(r["outcome"] == "n/a" for r in rows
                                                                             if not _versus(r))))
             if n]
    label = "goal trials" if any(r.get("roster") for r in lone) else "lone trials"
    return passed, f"{k} of {len(lone)} {label} succeeded" + (f" ({', '.join(aside)})" if aside else "")


def build(head: dict, rows: list[dict], machine: dict, pass_mark: float) -> dict:
    """`head`: what ran. `rows`: each trial's `trial_row`. `machine`: what depends on it."""
    passed, tally = verdict(rows, pass_mark)
    return {**head, "pass_mark": pass_mark, "verdict": {True: "passed", False: "failed", None: "no verdict"}[passed],
            "tally": tally, "code": int({True: Exit.PASSED, False: Exit.FAILED, None: Exit.NO_VERDICT}[passed]),
            "lone": _lone(rows), "matches": _matches(rows),
            "trials": [{k: v for k, v in row.items() if k != "void_tries"} for row in rows],
            "spent_usd": round(sum(r["cost_usd"] or 0 for r in rows), 4), "machine": machine}


def _ci(ci) -> str:
    return "" if ci is None else f" ({ci[0]:.2f} to {ci[1]:.2f})"


def _g(value, unit: str = "") -> str:
    return "-" if value is None else f"{value:g}{unit}"


def markdown(report: dict) -> str:
    lines = [f"# {report['bench']['name']}", "",
             f"{report['verdict'].upper() if report['verdict'] != 'passed' else 'Passed'}: {report['tally']}; the pass "
             f"mark is {report['pass_mark']:g}. The benchmark hash {report['bench']['hash']}"
             f" (RTB tree {report['rtb']['tree']}), solver {report['solver']}.", ""]
    if scale := report.get("time_scale"):
        lines += [f"Assignment or shared match budgets scaled by {scale:g}×. Compare only with the same limits.", ""]
    if override := report.get("limit_override_s"):
        lines += [f"Custom timing of {override:g} s per assignment or shared match. Compare only with the same limits.", ""]
    if waits := [t["upstream"]["waited_s"] or 0 for t in report["trials"] if "upstream" in t and t["outcome"] != "not judged"]:
        lines += [f"The model's provider refused calls in {plural(len(waits), 'trial')}. The world went on while each solver "
                  f"waited, {max(waits):g} s at most, so their scores may be low.", ""]
    if report["lone"]:
        lines += ["| Entry | Robot | Planned | N/A | Judged | Succeeded | Median time | Time / reference | Mean score | "
                  "Contacts | Near misses | Not judged | Void tries | Cost |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for r in report["lone"]:
            lines.append(f"| {r['entry']} | {r['robot']} | {r['planned']} | {r['n/a']} | {r['judged']} | "
                         f"{r['succeeded']}/{r['judged']}{_ci(r['success_ci95'])} | {_g(r['median_time_s'], ' s')} | "
                         f"{_g(r['mean_time_ratio'])} | {_g(r['mean_score'])} | {r['contacts']} | {r['near_misses']} | "
                         f"{r['not_judged']} | {r['void_tries']} | ${r['cost_usd']:g}"
                         + (f" ({r['cost_unknown']} unknown)" if r['cost_unknown'] else "") + " |")
        lines.append("")
    for m in report["matches"]:
        players = "; ".join(f"{p}: won {t['won']}, lost {t['lost']}, drew {t['drew']}" for p, t in m["by_player"].items())
        lines += [f"**Match {m['case']}** (entry {m['entry']}, {m['robot']}): {m['judged']} of {m['planned']} judged"
                  + (f", {m['not_judged']} not judged" if m["not_judged"] else "") + f". {players or 'none judged'}.",
                  ""]
        for t in m["trials"]:
            sides = " vs ".join(f"{side} {player}" for side, player in t["players"].items())
            result = f"{t['winner']}, {t['decided_by']}" if t["outcome"] == "judged" else t["outcome"]
            if "winner_score" in t:
                result += f", winner score {t['winner_score']:.4f}"
            lines.append(f"- {t['id']}: {sides}: {result}")
        lines.append("")
    lines += ["## Trials", ""]
    for t in report["trials"]:
        lines.append(f"- `{t['id']}`: {t['outcome']}, {t['why']}")
    machine = report["machine"]
    lines += ["", f"{machine.get('wall_s', 0):.0f} s of wall time"
              + (f"; {machine['stopped']}" if machine.get("stopped") else "") + "."]
    if limit := machine.get("rate_limit"):
        lines.append(f"The model's provider refused calls, so by its end the run played at most "
                     f"{plural(limit['at_once'], 'trial')} at once.")
    return "\n".join(lines) + "\n"


def write(folder: Path, report: dict) -> None:
    cachefile.rewrite(folder / "report.json", json.dumps(report, indent=2).encode("utf-8"))
    cachefile.rewrite(folder / "report.md", markdown(report).encode("utf-8"))


def junit(report: dict) -> str:
    """JUnit XML: a failed trial a failure, one not judged an error, an N/A one skipped."""
    trials = report["trials"]
    counts = {"tests": len(trials), "failures": sum(t["outcome"] == "failed" for t in trials),
              "errors": sum(t["outcome"] == "not judged" for t in trials),
              "skipped": sum(t["outcome"] == "n/a" for t in trials)}
    suites = ElementTree.Element("testsuites", {"name": "rtb run", **{k: str(v) for k, v in counts.items()}})
    suite = ElementTree.SubElement(suites, "testsuite", {"name": report["bench"]["name"],
                                                         **{k: str(v) for k, v in counts.items()}})
    properties = ElementTree.SubElement(suite, "properties")
    for field in ("limit_override_s", "time_scale"):
        if field in report:
            ElementTree.SubElement(properties, "property", {"name": field, "value": str(report[field])})
    for name, value in (("hash", report["bench"]["hash"]), ("solver", report["solver"]),
                        ("pass_mark", f"{report['pass_mark']:g}"), ("verdict", report["verdict"]),
                        ("tally", report["tally"])):
        ElementTree.SubElement(properties, "property", {"name": name, "value": str(value)})
    for t in trials:
        case = ElementTree.SubElement(suite, "testcase", {"classname": f"{t['entry']}-{t['label']}", "name": t["id"]})
        tag = {"failed": "failure", "not judged": "error", "n/a": "skipped"}.get(t["outcome"])
        if tag is not None:
            ElementTree.SubElement(case, tag, {"message": t["why"]})
    return ElementTree.tostring(suites, encoding="unicode")
