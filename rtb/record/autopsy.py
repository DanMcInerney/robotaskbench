"""`rtb autopsy TRIAL`: why a trial ended as it did, from its record alone. What the record does not show is not said.

`steps` has each step (a chain's task, a side's goal, or the only goal). A missed one has the checks that kept it from
being met (`unmet`) and what happened inside it (`events`). `hints` says what to do, where that follows."""

from __future__ import annotations

import math
import re
import zlib
from pathlib import Path
from textwrap import shorten
from typing import Any

from ..exits import Refused
from .capture import read_keyframes, read_physics_dump
from .inputs import case_of, goals_of
from .pictures import camera_folders, pictures
from .reader import TrialRecord, read_json, read_jsonl
from .said import account

NEAR_M = 1.2  # middle to middle: a person this near stands about a metre from the robot's side
STOOD_S = 10.0
HAND_M = 0.15  # a thing this near the hand is in it, or by it
BESIDE_M = 0.6  # whoever is this near a thing as it falls may have hit it
PRESS_N = 2.0


def _s(t: float) -> str:
    return f"{round(t, 2):g} s"


def _plural(n: int, thing: str) -> str:
    return f"{n} {thing}" + ("" if n == 1 else "s")


def _read_stderr_tail(solver_dir: Path, max_lines: int = 15) -> list[str]:
    try:
        lines = (solver_dir / "agent_stderr.txt").read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    return [ln.rstrip() for ln in lines if ln.strip() and not ln.startswith("rtb-final-usage ")][-max_lines:]


def _solver_dirs(root: Path) -> list[tuple[str, Path]]:
    if (root / "solver").is_dir():
        return [("", root / "solver")]
    return [(p.parent.name, p) for p in sorted(root.glob("*/solver"))]


def _unmet(goal, rows: list[dict[str, Any]], partial: dict[str, Any], judged_t: float) -> list[dict[str, Any]]:
    """Without the record's case or its rows, those its breakdown names."""
    from ..core.checks.stl import unmet

    leaves = {leaf["name"]: leaf for leaf in partial.get("leaves") or []}
    if goal is None or not rows:
        return [{"check": name, "need": name, "state": "unmet", "of": [], "reached": f"margin {leaf.get('margin')}"}
                for name, leaf in leaves.items() if not leaf.get("satisfied")]
    # A close or a limit has SETTLE_S to come good: what was met by then was lost in the hold after it.
    found = unmet(goal, [r for r in rows if r["t"] <= judged_t]) or unmet(goal, rows)
    for one in found:  # its margin mixes its share, time and longest loss: its progress says it in one
        if one["check"].startswith("follows(") and one["check"] in leaves and one["state"] == "unmet":
            one["reached"] = f"its best stretch was {leaves[one['check']].get('peak_progress') or 0:.0%} of that"
    return found


def _ended(result: dict[str, Any]) -> tuple[str, str]:
    claim, limit, met = result.get("claim") or {}, result.get("limit_s"), result.get("time_to_success_s")
    basis = result.get("success_basis")
    its_limit = f"its {limit:g} s limit" if limit else "its limit"
    if result.get("success"):
        words = "met" + (f" at {_s(met)}" if met is not None else "")
        return "passed", words + (f", and never closed, so it ran on to {its_limit}" if basis == "limit" else "")
    still = "; the robot never moved" if "first_motion_t" in result and result["first_motion_t"] is None else ""
    once = f"; it was first met at {_s(met)}" if met is not None else ""
    if claim and basis != "limit":
        if claim.get("outcome") == "broken":
            lost = claim["stopped_holding_t"]
            return "claim_broken", f"met, closed by the solver at {_s(claim['t'])}, and lost at {_s(lost)}"
        return "claim_unmet", f"closed by the solver at {_s(claim['t'])} with the goal not met{once}{still}"
    if basis == "limit":
        late = (result.get("client_closed_late_t") or 0.0) - (limit or math.inf)
        return ("never_moved" if still else "limit_reached", f"reached {its_limit} with the goal not met"
                + (f"; the solver closed {_s(late)} too late" if late > 0 else "") + once + still)
    words = {"fall": "a fall ended the run", "owner": "stopped by whoever ran it with the goal not met",
             "decision": "the match was over before it met its goal",
             "parts_over": "every robot's part was over with the goal not met"}.get(basis, "the goal was not met")
    return "never_moved" if still else "goal_unmet", words + still


WALL = ("wall_", "sill_", "lintel_", "baseboard_", "frame_", "leaf_", "pane_", "post_")  # a wall's pieces


def _named(geom: str, robots: list[str]) -> str | None:
    """The thing of the world a geom is part of; None for a robot, or a geom without a name."""
    parts = geom.split("/")
    if re.fullmatch(r"geom_\d+", geom) or set(robots) & set(parts[:2]):
        return None
    name = parts[1] if len(parts) > 1 else geom
    return f"the wall of {name}" if len(parts) > 2 and parts[2].startswith(WALL) else name


def _touched(frames: list[dict[str, Any]], robots: list[str], t0: float, t1: float) -> dict[str, tuple[float, float]]:
    """By thing, from `t0` to `t1`: the hardest push (N), and its share of that time."""
    span = [f for f in frames if t0 <= f.get("t", 0.0) <= t1]
    found: dict[str, dict[float, float]] = {}
    for f in span:
        for c in f.get("contacts") or []:
            pair = (str(c.get("g1", "")), str(c.get("g2", "")))
            names = [n for n in (_named(g, robots) for g in pair) if n]
            if len(names) == 1 and not any(g == "floor" or g.startswith("object/") for g in pair):
                at = found.setdefault(names[0], {})
                at[f["t"]] = max(at.get(f["t"], 0.0), float(c.get("fn", 0.0)))
    hardest = sorted(found.items(), key=lambda kv: -max(kv[1].values()))
    return {name: (max(at.values()), len(at) / len(span)) for name, at in hardest}


def _speed(trace: list[dict[str, Any]], robot: str, t: float) -> float:
    """How fast a robot, or its hand if that was faster, went just before `t` (m/s)."""
    rows = [r for r in trace if r["t"] <= t][-2:]
    return max((math.dist(a["pos"][who], b["pos"][who]) / (b["t"] - a["t"]) for a, b in zip(rows, rows[1:])
                for who in (robot, "hand", f"{robot}/hand") if who in a["pos"] and who in b["pos"] and b["t"] > a["t"]),
               default=0.0)


def _collisions(trace: list[dict], frames: list[dict], robot: str, robots: list[str], safety: dict[str, Any],
                t0: float, t1: float) -> list[dict]:
    hits = [(c["t"], c["with"] + (f" ({c['kind']})" if c.get("kind") else "")) for c in safety.get("contacts") or []
            if isinstance(c, dict)]
    hits += [(t, next(iter(_touched(frames, robots, t - 0.2, t + 0.1)), "a wall or furniture"))
             for t in safety.get("static_bumps") or []]
    found = []
    for t, what in sorted(h for h in hits if t0 <= h[0] <= t1):
        speed = _speed(trace, robot, t)
        found.append({"t": t, "kind": "collision",
                      "what": f"{robot} hit {what}" + (f" at {speed:.1f} m/s" if speed >= 0.05 else "")})
    return found


def _lost(trace: list[dict], rows: list[dict], thing: str, robots: list[str], hands: list[str],
          movers: list[str]) -> list[dict]:
    """Each time `thing` went on by itself as the robot's touch of it ended, and each time it fell untouched."""
    places = [(r["t"], r["pos"]) for r in trace if thing in r["pos"]]
    touch = {f"{leaf}({who},{thing})" for leaf in ("contact", "held") for who in robots}
    touched = [r["t"] for r in rows
               if any(m >= 0 and name.split("#")[0] in touch for name, m in (r.get("leaves") or {}).items())]
    found, start = [], None
    for t, later in zip(touched, [*touched[1:], math.inf]):
        start = t if start is None else start
        if later - t < 0.5:
            continue
        held_s, start = t - start, None
        before = next((pos for at, pos in reversed(places) if at <= t), None)
        after = next((pos for at, pos in places if at >= t + 1.0), None)
        if before is None or after is None or (went := math.dist(before[thing], after[thing])) < 0.05:
            continue
        fell = before[thing][2] - after[thing][2]
        by_hand = any(math.dist(before[thing], before[h]) < HAND_M for h in hands if h in before)
        how = "left the hand" if by_hand and held_s >= 0.5 else "was knocked"
        found.append({"t": t, "kind": "lost", "what": f"{thing} {how} and "
                      + (f"fell {fell * 100:.0f} cm" if fell > went / 2 else f"went {went * 100:.0f} cm")})
    for (t, a), (_, b), (_, c) in zip(places, places[5:], places[15:]):  # over half a second, and a second later
        fell = a[thing][2] - b[thing][2]
        lowered = any(math.dist(b[thing], b[h]) < HAND_M for h in hands if h in b)  # the hand went down with it
        if (fell > 0.08 and not lowered and c[thing][2] < b[thing][2] + 0.03
                and all(abs(t - e["t"]) > 1.0 for e in found)):
            near = sorted((min(math.dist(a[thing], a[part]) for part in parts), who) for who in (*robots, *movers)
                          if (parts := [n for n in (who, f"{who}/hand", *(hands if who == "robot" else ())) if n in a]))
            by = " and ".join(f"{who} {d:.1f} m" for d, who in near if d < BESIDE_M)
            found.append({"t": t, "kind": "lost", "what": f"{thing} fell {fell * 100:.0f} cm"
                          + (f", with {by} from it" if by else "")})
    return sorted(found, key=lambda e: e["t"])


def _stood_by(trace: list[dict[str, Any]], robot: str, who: str) -> tuple[float, float, float]:
    """The whole time the robot stood still near `who`, the longest stand, and when that ended (s)."""
    total = run = longest = until = 0.0
    rows = [r for r in trace if robot in r["pos"] and who in r["pos"]][::5]  # each half second
    for a, b in zip(rows, rows[1:]):
        here, dt = b["pos"][robot], b["t"] - a["t"]
        if math.dist(a["pos"][robot], here) < 0.02 and math.dist(here[:2], b["pos"][who][:2]) < NEAR_M:
            total, run = total + dt, run + dt
            if run > longest:
                longest, until = run, b["t"]
        else:
            run = 0.0
    return total, longest, until


def _died(root: Path) -> list[dict]:
    found = []
    for path in (root / "robot" / "realtime.json", *sorted(root.glob("*/robot/realtime.json"))):
        ran = read_json(path) or {}
        start = (ran.get("gap") or {}).get("to_s") or 0.0  # these times count from the robot's power-on
        found += [{"t": round((ran.get("exit_s") or {}).get(name, start) - start, 1), "kind": "died",
                   "what": f"the robot's program {name} died (exit {code})"}
                  for name, code in (ran.get("exits") or {}).items() if code]
    return found


def _steps(rec: TrialRecord, frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
    from ..core.case import SETTLE_S  # only a record with steps needs it

    world, world_dir = rec.world_result, rec.world_dir()
    sides = world.get("sides") or {}
    trace = read_jsonl(world_dir / "trace.jsonl")
    movers = {m["name"]: m["kind"] for m in (rec.trial_meta.get("case") or {}).get("movers") or []}
    owners = sides or {"": world}
    if rec.team:  # one goal, which each member's referee kept alike
        name, first = next(iter(sides.items()))
        owners = {name: {**first, "claim": None, "success": rec.success, "success_basis": world.get("ended_by"),
                         "time_to_success_s": world.get("time_to_success_s"), "first_motion_t": rec.first_motion_t}}
        if not any("first_motion_t" in s for s in sides.values()):
            del owners[name]["first_motion_t"]
    predicates = rec.predicates()
    try:
        case = case_of(rec.root)
        goals_by = {side: goals_of(case, rec.seed, side) for side in owners}
    except (OSError, KeyError, ValueError, Refused):  # no case here, or its world is gone
        goals_by = {}
    out = []
    for side, result in owners.items():
        tasks = result.get("tasks") or [result]
        goals = goals_by.get(side)
        rows = predicates.get(side, [])
        robots = {name: sides[name] for name in (sides if rec.team else [side])} if sides else {"robot": world}
        for i, task in enumerate(tasks):
            kind, words = _ended(task)
            t0 = task.get("given_t") or 0.0
            after = tasks[i + 1]["given_t"] if tasks[i + 1:] else None
            t1 = task.get("ended_t") or (task.get("claim") or {}).get("t") or after or min(
                rec.sim_time_s, t0 + (task.get("limit_s") or math.inf))
            step = {"step": i + 1, "of": result["score"]["of"] if result.get("tasks") else 1,
                    "side": None if rec.team else side or None, "category": task.get("category"),
                    "passed": bool(task.get("success")), "ended": kind, "how": words, "given_t": t0, "ended_t": t1,
                    "limit_s": task.get("limit_s"), "unmet": [], "partial": task.get("partial")}
            if task.get("held_when_given") and step["passed"] and not all(t.get("success") for t in tasks[:i]):
                step["how"] += "; it earns nothing, since it was already met when given and a step before it was missed"
            span = [r for r in trace if t0 <= r["t"] <= t1 + SETTLE_S]
            events = [e for robot, res in robots.items()
                      for e in _collisions(span, frames, robot, list(robots), res.get("safety") or {}, t0, t1)]
            if not step["passed"]:
                own = [r for r in rows if r.get("task", 1) == i + 1]
                step["unmet"] = _unmet(goals[i] if goals and i < len(goals) else None, own, step["partial"] or {},
                                       t1 + SETTLE_S)
                events += _within(rec, step, task, span, own, frames, robots, movers)
            step["events"] = sorted(events, key=lambda e: math.inf if e["t"] is None else e["t"])
            out.append(step)
    return out


def _within(rec: TrialRecord, step: dict, task: dict, span: list[dict], rows: list[dict], frames: list[dict],
            robots: dict[str, dict], movers: dict[str, str]) -> list[dict]:
    names, events = list(robots), []
    everything = span[0]["pos"] if span else {}
    hands = [n for n in everything if n == "hand" or n.endswith("/hand")]
    wanted = {n for u in step["unmet"] for n in u["of"]} & set(everything) - set(names)
    for thing in sorted(wanted - set(movers)):
        lost = _lost(span, rows, thing, names, hands, movers)
        events += lost[-3:]
        if len(lost) > 3:
            events[-1]["what"] += f" (the last of {len(lost)} times)"
    for robot, res in robots.items():
        motion = (task if len(robots) == 1 else res).get("motion") or {}
        if motion.get("path_m") and motion.get("longest_stand_s", 0.0) >= STOOD_S:
            events.append({"t": None, "kind": "stood", "what": f"{robot} stood still for {motion['stood_s']:.0f} of "
                           f"{motion['span_s']:.0f} s, {motion['longest_stand_s']:.0f} s at the longest"})
        for who in (m for m, kind in movers.items() if kind in ("person", "pet")):
            total, longest, until = _stood_by(span, robot, who)
            if longest >= STOOD_S:
                events.append({"t": None, "kind": "person", "what": f"{who} stood within {NEAR_M:g} m of the still "
                               f"{robot} for {total:.0f} s, {longest:.0f} s at the longest (to {_s(until)})"})
    if step["ended_t"] >= rec.sim_time_s - 3.5:  # the run's last step: these frames are its end
        end = frames[-1]["t"] if frames else 0.0
        events += [{"t": None, "kind": "pressing", "what": f"at the end it was pressing on {name} ({push:.0f} N)"}
                   for name, (push, share) in _touched(frames, names, end - 1.0, end).items()
                   if push >= PRESS_N and share > 0.9]
    radio = rec.world_result.get("radio") or {}
    dropped = {k.removeprefix("dropped_").replace("_", " "): n for k, n in radio.items()
               if k.startswith("dropped_") and n}
    if dropped:
        events.append({"t": None, "kind": "radio", "what": f"{sum(dropped.values())} of {radio.get('sent')} radio "
                       f"messages were lost ({', '.join(f'{n} {why}' for why, n in dropped.items())})"})
    return events


def _disqualified(rec: TrialRecord, steps: list[dict], frames: list[dict]) -> str:
    by, side = rec.disqualification, rec.disqualified_side
    who, t = f"{by.get('with')}" + (f" (a {by['kind']})" if by.get("kind") else ""), by["t"]
    robot = side or "the robot"
    what = {"fall": {"tipped": f"{robot} tipped over", "dropped": f"{robot} fell from its standing height",
                      "crashed": f"{robot} crashed"}.get(
                by.get("kind"), f"{robot} fell ({by.get('kind')})"),
            "contact": f"{robot} ran into {who}", "fall_on": f"{robot} fell onto {who}"}.get(by["event"], by["event"])
    given = [s for s in steps if s["given_t"] <= t and s["of"] > 1]
    cause = ""
    if by["event"] == "fall":
        hits = [e for s in steps for e in s["events"] if e["kind"] == "collision" and t - 1.0 <= e["t"] <= t
                and e["what"].startswith(f"{side or 'robot'} ")]
        robots = [side or "robot", *(rec.world_result.get("sides") or {})]
        against = next(iter(_touched(frames, robots, t - 1.0, t)), None)
        cause = f", as it {hits[-1]['what'].split(' ', 1)[1]}" if hits else f", against {against}" if against else ""
    done = f"; {sum(s['passed'] for s in steps)} of {steps[-1]['of']} steps had passed" if given else ""
    return (f"disqualified: {what} at {_s(t)}" + (f" in step {given[-1]['step']} of {given[-1]['of']}" if given else "")
            + cause + done)


def _verdict(rec: TrialRecord, steps: list[dict], frames: list[dict],
             stderr: list[str]) -> tuple[str, str, str, list[str]]:
    """The run's verdict, how it ended in a word and in words, and what to do where that follows."""
    wrapper, void = rec.wrapper or {}, rec.void or {}
    if str(void.get("failure")).startswith("upstream_"):
        failure = void["failure"]
        return ("void", failure,
                f"the {void.get('provider') or 'upstream'} API failed ({failure}): {void.get('why') or failure}",
                ["Sign in again, or wait for the quota to reset, then `rtb run --resume <dir>`."])
    if rec.valid is False:
        why = "; ".join(p.removeprefix("void, ") for p in rec.problems)
        return "void", "void", why or "the record does not say why", []
    if rec.world_result.get("sides") and not rec.team:  # a match: one side's miss is the other's win
        by, t = str(rec.world_result.get("decided_by")).replace("_", " "), rec.world_result.get("decided_t")
        won = rec.world_result.get("outcome")
        return ("match", "draw", f"a draw, {by}", []) if won in ("draw", None) else (
            "match", "decided", f"{won} won" + (f" at {_s(t)}" if t is not None else "") + f", by {by}", [])
    met = [s for s in steps if s["passed"]]
    if rec.success:
        hits = sum(e["kind"] == "collision" for s in steps for e in s["events"])
        last = rec.world_result.get("time_to_success_s")
        how = f"goal {steps[0]['how']}" if len(steps) == 1 else (
            f"{len(steps)} of {len(steps)} steps passed" + (f", the last at {_s(last)}" if last else ""))
        return "passed", "passed", how + (f"; {_plural(hits, 'collision')} on the way" if hits else ""), []
    if rec.disqualified_by:
        return "failed", "safety_disqualified", _disqualified(rec, steps, frames), []
    missed = [s for s in steps if not s["passed"]]
    if missed and rec.first_motion_t is None and "never moved" in missed[0]["how"]:
        errors = (wrapper.get("agent_exit") not in (None, 0)
                  or any("Traceback (most recent call last)" in ln or "Error:" in ln for ln in stderr))
        if errors:
            return "failed", "solver_error", "the robot never moved, and the solver reported an error", [
                "Read the solver's exit code and its stderr, below."]
        if missed[0]["ended"] == "never_moved":
            return "failed", "never_moved", missed[0]["how"], [
                "Check that the solver started and reached the robot."]
    of = steps[0]["of"]
    if missed and of == 1:
        return "failed", missed[0]["ended"], missed[0]["how"], []
    names = [f"{s['step']}" + (f" ({s['category']})" if s["category"] else "") for s in missed]
    how = f"{len(met)} of {of} steps passed" + (f"; missed {', '.join(names)}" if missed else "")
    if len(missed) == 1:
        how += f": {missed[0]['how']}"
    if len(steps) < of:
        how += f"; the last {of - len(steps)} never given"
    idle = bool(missed) and missed[-1]["step"] > 1 and "never moved" in missed[-1]["how"]
    return "failed", "steps_missed", how, [
        "The robot did nothing for a step it was given: read each new one (`rtb-task status`) until the chain is over."
    ] if idle else []


def autopsy(trial_dir: str | Path, *, filmstrip_png: str | Path | None = None) -> dict[str, Any]:
    root = Path(trial_dir)
    if not root.is_dir():
        raise Refused(f"no trial folder at {root}")
    rec = TrialRecord.load(root)
    if not rec.world_result and rec.wrapper is None:
        raise Refused(f"trial folder {root} contains neither result.json nor world/result.json")
    world_dir, world, safety = rec.world_dir(), rec.world_result, rec.safety
    try:
        frames = read_physics_dump(world_dir / "physics.bin")
    except (OSError, EOFError, ValueError, zlib.error):  # none kept, or torn
        frames = []
    try:
        times = [round(t, 2) for t, _ in read_keyframes(world_dir / "keyframes.mjstate")]
    except (OSError, ValueError):
        times = []
    steps, stderr = _steps(rec, frames), _read_stderr_tail(root / "solver")
    verdict, diagnosis, how, hints = _verdict(rec, steps, frames, stderr)
    if rec.upstream and verdict != "void":
        waited = rec.upstream.get("waited_s")
        hints = [*hints, f"The {rec.upstream.get('provider') or 'upstream'} API refused calls ({rec.upstream['kind']})"
                 + ("" if waited is None else f", and the solver waited {waited:g} s") + ". The world went on, so the score "
                 "may be low: play it again if that matters."]
    sides = world.get("sides") or {}
    rep: dict[str, Any] = {
        "ok": True,
        "folder": str(root),
        "case": rec.case_id,
        "robot": rec.robot_name,
        "seed": rec.seed,
        "verdict": verdict,
        "diagnosis": diagnosis,
        "headline": f"{verdict.upper()}: {how}.",
        "steps": steps,
        "died": _died(root),
        "hints": hints,
        "success": rec.success,
        "score": rec.score.get("value"),
        "progress": rec.score.get("progress"),
        "realism_engine": (world.get("plant") or {}).get("realism_engine"),
        "sim_time_s": world.get("sim_time_s"),
        "time_to_success_s": world.get("time_to_success_s"),
        "first_motion_t": rec.first_motion_t,
        "safety": {"disqualified": rec.disqualified_by, "disqualified_side": rec.disqualified_side,
                   "contacts": safety.get("contacts"), "near_miss_s": None if rec.team else rec.near_miss_s,
                   "factor": safety.get("factor")},
        "keyframes": {"count": len(times), "times_s": times} if times else None,
        "metrics": rec.metrics or None,
        "perturbations": world.get("perturbations"),
        "solver_stderr_tail": stderr,
        "solvers": {side: {**told, "cost": (sides.get(side) or world).get("cost")}
                    for side, folder in _solver_dirs(root)
                    if (told := account(folder)) is not None},  # by side; one robot's under ""
    }
    if filmstrip_png is not None:
        rep["filmstrip"] = str(render_filmstrip(root, filmstrip_png, report=rep))
    return rep


def _facts(rep: dict[str, Any]) -> list[str]:
    lines = [rep["headline"]] + [f"  {e['what']} at {_s(e['t'])}" for e in rep["died"]]
    for s in rep["steps"] if rep["verdict"] != "void" else ():  # a run that does not count missed nothing
        if s["of"] > 1 or s["side"]:
            name = s["side"] or f"step {s['step']} of {s['of']}" + (f" ({s['category']})" if s["category"] else "")
            lines.append(f"  {name}: {'passed' if s['passed'] else 'MISSED'}: {s['how']}")
        later = [u["need"] for u in s["unmet"] if u["state"] == "not_reached"]
        for u in s["unmet"]:
            if u["state"] == "not_reached":
                continue
            got = {"brief": "only for "}.get(u["state"], "") + u["reached"]
            got = f"broken at {_s(u['t'])}, {got}" if u["state"] == "broken" else got
            if "best" in u:
                got += (f"; nearest as the step began, {u['best']}" if u["best_t"] <= s["given_t"] + 0.1
                        else f"; best {u['best']} at {_s(u['best_t'])}")
            got += f"; met until {_s(u['met_until'])}" if "met_until" in u else ""
            lines.append(f"    not met: {u['need']}: {got}")
        if later:
            lines.append(f"    not reached: {', '.join(later)}")
        lines += [f"    {'' if e['t'] is None else _s(e['t']) + ': '}{e['what']}" for e in s["events"]]
    return lines


def render_autopsy(rep: dict[str, Any]) -> str:
    lines = _facts(rep) + [f"  to do: {h}" for h in rep["hints"]]
    lines += [f"  trial:      {rep['folder']}",
              f"  case/robot: {rep.get('case') or '-'} / {rep.get('robot') or '-'} (seed={rep.get('seed')})",
              f"  score:      {rep.get('score')} (progress={rep.get('progress')}, sim_time={rep.get('sim_time_s')}s, "
              f"first_motion={rep.get('first_motion_t')})"]
    if rep.get("keyframes"):
        from .fork import cannot_fork

        fork = f" (forkable with `rtb fork {rep['folder']}@<t>`)" if cannot_fork(rep["folder"]) is None else ""
        lines.append(f"  keyframes:  {rep['keyframes']['count']} checkpoints{fork}")
    if (rep.get("metrics") or {}).get("path_length_m"):  # a fixed arm goes nowhere
        m = rep["metrics"]
        lines.append(f"  metrics:    path={m['path_length_m']}m, speed={m.get('mean_speed_mps')}m/s, "
                     f"jerk_rms={m.get('jerk_rms')}, energy={m.get('energy_proxy')}")
    for side, told in (rep.get("solvers") or {}).items():
        spent = [f"{told['cost'][k]:,} tokens {way}" for k, way in (("tokens_in", "in"), ("tokens_out", "out"))
                 if (told.get("cost") or {}).get(k) is not None]
        lines.append(f"  {side or 'solver'}:".ljust(14)
                     + f"ran {told['commands']} commands, {told['failed_commands']} failed; "
                     + (f"{', '.join(spent)}; " if spent else "") + "what it said, by its own clock:")
        for one in told["said"]:
            lines.append(f"    {'-' if one['t'] is None else format(one['t'], '.0f')} s: {shorten(one['text'], 300)}")
    if rep.get("solver_stderr_tail"):
        lines += ["  stderr_tail:"] + [f"    | {ln}" for ln in rep["solver_stderr_tail"][-5:]]
    return "\n".join(lines)


def render_filmstrip(trial_dir: str | Path, out_png: str | Path, *, report: dict[str, Any] | None = None,
                     max_frames: int = 4) -> Path:
    """A few of the robot's own pictures under the headline, or without any the first lines beside the goal's margin
    over time."""
    from PIL import Image, ImageDraw

    root, w, h, top = Path(trial_dir), 260, 195, 30
    rec, rep = TrialRecord.load(root), report if report is not None else autopsy(root)
    eyes = [folder / picture["file"] for folder in camera_folders(root) for picture in pictures(folder)]
    picks = [eyes[int(i * (len(eyes) - 1) / max(1, min(max_frames, len(eyes)) - 1))]
             for i in range(min(max_frames, len(eyes)))]
    canvas = Image.new("RGB", (w * max(3, len(picks)), h + top), (16, 18, 22))
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 8), shorten(rep["headline"], 40 * max(3, len(picks))), fill=(245, 248, 252))
    for i, path in enumerate(picks):
        with Image.open(path) as image:
            canvas.paste(image.convert("RGB").resize((w, h)), (i * w, top))
        draw.text((i * w + 6, top + 4), f"frame {eyes.index(path) + 1}/{len(eyes)}", fill=(240, 244, 248))
    if not picks:
        for i, line in enumerate(_facts(rep)[1:15]):
            draw.text((10, top + 4 + 13 * i), line[:85], fill=(225, 230, 235))
        margins = [max(-50.0, min(50.0, float(r["rho"]))) for r in next(iter(rec.predicates().values()), [])]
        if len(margins) > 1:
            low, span = min(margins), max(1e-3, max(margins) - min(margins))
            draw.text((2 * w + 10, top + 4), "the goal's margin over time", fill=(130, 215, 255))
            draw.line([(2 * w + 10 + (w - 20) * i / (len(margins) - 1), top + h - 10 - (h - 40) * (m - low) / span)
                       for i, m in enumerate(margins)], fill=(56, 189, 248), width=2)
    out = Path(out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)
    return out
