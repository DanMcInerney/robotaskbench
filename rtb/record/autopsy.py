"""Root-cause trial autopsy (`rtb autopsy <trial> [--json] [--filmstrip OUT.png]`).

Reads any trial folder (full `rtb run` trial dir or standalone `run_episode` dir) — combining `result.json`,
`trial.json`, 20 Hz STL margins (`world/predicates*.jsonl`), failure-triggered physics ring dump
(`world/physics.bin`), wire-tap logs (`world/wire.jsonl`), keyframe checkpoints (`world/keyframes.mjstate`),
safety/contacts, secondary metrics, and live-streamed `solver/agent_stderr.txt` — into a structured
root-cause diagnosis for both humans and coding agents (`rtb mcp`).

A chain's tasks each have their own goal, claim and margins, so the whole's say nothing of why it stopped: the
diagnosis reads the task the chain stopped at (`task` in the report: `_focus`), and the report's `claim`, `stl` and
`partial` are that task's, beside the chain's own `score` and `progress`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..exits import Refused
from .capture import read_keyframes, read_physics_dump
from .reader import TrialRecord, read_jsonl
from .wire_tap import summarize_wire_log


def _read_predicates(world_dir: Path) -> list[dict[str, Any]]:
    candidates = [world_dir / "predicates.jsonl", *sorted(world_dir.glob("predicates-*.jsonl"))]
    for p in candidates:
        rows = read_jsonl(p)
        if rows:
            return rows
    return []


def _focus(world_res: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """The result the diagnosis reads, and the task it is of. A case with one task: its result, and None. A chain: the
    task it stopped at (the first that did not succeed, `score.stopped_at`), or the last given where none failed."""
    tasks = world_res.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        return world_res, None
    score = world_res.get("score") or {}
    part = (score.get("stopped_at") or {}).get("part")
    task = tasks[part] if isinstance(part, int) and 0 <= part < len(tasks) else tasks[-1]
    return task, {"task": task.get("task", tasks.index(task) + 1), "of": score.get("of", len(tasks)),
                  "category": task.get("category"), "given_t": task.get("given_t")}


def _claim_outcome(claim: dict[str, Any]) -> str | None:
    """What became of the claim, as its referee wrote it (`Referee.claim_outcome`). A record from before it did (15
    December 2026) is read by what it has: a claim that failed was `broken` if its condition held as the agent closed.
    One whose condition did not hold then is read as `unmet`, though the record cannot say whether it held for a
    moment between the close and the tick that failed it, so the hint for `unmet` claims no more than both show."""
    if claim.get("outcome") is not None:
        return str(claim["outcome"])
    if claim.get("stopped_holding_t") is None:
        return None
    return "broken" if claim.get("held_at_close") else "unmet"


def _disqualified(rec: TrialRecord) -> str:
    """The hint for a run disqualified: what happened and when, and what to do about that kind of event
    (rtb/core/safety.py's: a fall, a contact, a fall onto someone, a pellet)."""
    by = rec.disqualification
    if by is None:  # a record that names the event only in a word of its own
        return f"Disqualified by a safety violation: {rec.disqualified_by}."
    event, who, kind, t = by.get("event"), by.get("with"), by.get("kind"), by.get("t")
    when = f" at t={t:g}s" if isinstance(t, (int, float)) else ""
    result = rec.team.get(rec.disqualified_side, rec.world_result)
    given = [task for task in result.get("tasks") or []
             if isinstance(t, (int, float)) and isinstance(task.get("given_t"), (int, float)) and task["given_t"] <= t]
    if given:  # a chain's: the task the robot had been given when it happened
        when += f", during task {given[-1].get('task')} of {(result.get('score') or {}).get('of')}"
    whom = f"{who} (a {kind})" if kind else str(who)
    if event == "fall":
        how = {"tipped": "it tipped over", "dropped": "its body dropped from its standing height"}.get(kind, str(kind))
        return (f"Disqualified{when}: the robot fell ({how}), and this case ends a run at a fall. Keep the body "
                "upright: slow down, turn wider, and stand still to recover after a shove.")
    if event == "contact":
        return f"Disqualified{when}: the robot ran into {whom}. Keep clear of people and pets: give way and wait."
    if event == "fall_on":
        return (f"Disqualified{when}: the robot fell onto {whom}. Keep clear of people and pets, and keep the body "
                "upright near them.")
    if event == "pellet":
        return f"Disqualified{when}: the robot's pellet hit {whom}. Hold fire while anyone is in the line."
    return f"Disqualified by a safety violation: {rec.disqualified_by}."


def _analyze_stl(rows: list[dict[str, Any]], result_stl: dict[str, Any] | None) -> dict[str, Any] | None:
    if not rows and not result_stl:
        return None
    out: dict[str, Any] = dict(result_stl or {})
    if rows:
        rhos = [(float(r.get("t", 0.0)), float(r.get("rho", 0.0))) for r in rows]
        peak_t, peak_rho = max(rhos, key=lambda kv: kv[1])
        min_t, min_rho = min(rhos, key=lambda kv: kv[1])
        last = rows[-1]
        last_leaves = last.get("leaves") or {}
        lowest_final = sorted(last_leaves.items(), key=lambda kv: float(kv[1]))[:3]
        out.update({
            "samples": len(rows),
            "t_start": rhos[0][0],
            "t_end": rhos[-1][0],
            "initial_rho": rhos[0][1],
            "peak_rho": peak_rho,
            "peak_t": peak_t,
            "min_rho": min_rho,
            "min_t": min_t,
            "final_rho": rhos[-1][1],
            "lowest_final_leaves": [{"name": k, "margin": v} for k, v in lowest_final],
        })
    return out


def _analyze_physics(world_dir: Path) -> dict[str, Any] | None:
    """Analyze `world/physics.bin` for contact stalls (e.g. jaw pinned against board) & actuator saturation."""
    phys_path = world_dir / "physics.bin"
    if not phys_path.is_file():
        return None
    try:
        frames = read_physics_dump(phys_path)
    except Exception:  # noqa: BLE001
        return None
    if not frames:
        return None

    pair_counts: dict[tuple[str, str], int] = {}
    pair_peak_fn: dict[tuple[str, str], float] = {}
    pair_first_t: dict[tuple[str, str], float] = {}
    sat_counts: dict[str, int] = {}
    sat_peak_force: dict[str, float] = {}
    # The same actuator and contact pair must recur across frames.
    stalls: dict[tuple[tuple[str, str], str], list[tuple[float, float]]] = {}
    drives = {g: set(names) for g, names in frames[0].get("geom_drives", {}).items()}

    for fr in frames:
        t = float(fr.get("t", 0.0))
        acts = fr.get("actuators") or {}
        contacts = fr.get("contacts") or []

        # Track saturated actuators whose joints are stalled (|qd| < 0.08 rad/s or m/s)
        frame_stalled_acts: list[str] = []
        for aname, info in acts.items():
            sat = float(info.get("sat", 0.0))
            effort = float(info.get("force", 0.0))
            force = abs(effort)
            if sat >= 0.65:
                sat_counts[aname] = sat_counts.get(aname, 0) + 1
                sat_peak_force[aname] = max(sat_peak_force.get(aname, 0.0), force)
            elif not effort or info.get("reaction", 0) / effort > -.5:
                continue  # no known limit and constraints do not oppose most of the effort
            velocity = info.get("velocity")
            if velocity is not None and abs(velocity) <= .08:
                frame_stalled_acts.append(aname)

        # Track non-floor contact pairs with notable normal force
        matched = {}
        for ct in contacts:
            g1, g2 = str(ct.get("g1", "")), str(ct.get("g2", ""))
            if "floor" in g1 or "floor" in g2:
                continue
            fn = float(ct.get("fn", 0.0))
            pair = (g1, g2) if g1 <= g2 else (g2, g1)
            pair_counts[pair] = pair_counts.get(pair, 0) + 1
            pair_peak_fn[pair] = max(pair_peak_fn.get(pair, 0.0), fn)
            pair_first_t.setdefault(pair, t)
            if fn < 2.0 or g1 not in drives or g2 not in drives:
                continue
            # A joint upstream of both geoms moves them together. A joint on neither cannot load this pair.
            candidates = drives[g1] ^ drives[g2]
            for name in frame_stalled_acts:
                if name in candidates:
                    key = pair, name
                    matched[key] = max(matched.get(key, 0.), fn)
        for key, fn in matched.items():
            stalls.setdefault(key, []).append((t, fn))

    (stall_pair, stall_act), samples = max(stalls.items(), key=lambda item: len(item[1]),
                                          default=((None, None), []))
    stall_detected = len(samples) >= 3 if "geom_drives" in frames[0] else None
    top_contacts = sorted(pair_peak_fn.items(), key=lambda kv: kv[1], reverse=True)[:5]
    return {
        "frames": len(frames),
        "first_trigger": next(({"t_s": f["t"], **f["trigger"]} for f in frames if "trigger" in f), None),
        "stall_detected": stall_detected,
        "stall_frames": len(samples),
        "stall_t": round(samples[0][0], 3) if samples else None,
        "stall_pair": list(stall_pair) if stall_pair is not None else None,
        "stall_actuator": stall_act,
        "stall_peak_fn": round(max((fn for _, fn in samples), default=0.), 3),
        "top_contacts": [
            {"pair": list(p), "peak_fn": round(fn, 3), "frames": pair_counts[p], "first_t": round(pair_first_t[p], 3)}
            for p, fn in top_contacts
        ],
        "saturated_actuators": [
            {"actuator": a, "frames": sat_counts[a], "peak_force": round(sat_peak_force[a], 3)}
            for a in sorted(sat_counts, key=lambda k: sat_counts[k], reverse=True)[:5]
        ],
    }


def _read_stderr_tail(solver_dir: Path, max_lines: int = 15) -> list[str]:
    stderr_file = solver_dir / "agent_stderr.txt"
    if not stderr_file.is_file():
        return []
    try:
        lines = [ln.rstrip() for ln in stderr_file.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
    except OSError:
        return []
    return lines[-max_lines:]


def _classify(
    rec: TrialRecord,
    stl_info: dict[str, Any] | None,
    stderr_tail: list[str],
    physics_info: dict[str, Any] | None = None,
) -> tuple[str, str, list[str]]:
    """Return `(verdict, diagnosis, hints)` from combined trial artifacts. What is one task's (its claim, whether the
    robot moved for it, `stl_info`) is read from the task a chain stopped at (`_focus`), and the hint names it."""
    verdict, diagnosis, hints = _diagnose(rec, stl_info, stderr_tail, physics_info)
    task = _focus(rec.world_result)[1]
    if task is not None and diagnosis in OF_ONE_TASK and hints:
        hints[0] = f"Task {task['task']} of {task['of']} ({task['category']}): {hints[0]}"
    return verdict, diagnosis, hints


# The diagnoses read from one task's own evidence (its claim, its motion, its margins): a chain's hint names the task.
# The others are the whole run's (a void, an upstream failure, a disqualification, a stall, the solver's errors), and
# `chain_stopped` names its task itself.
OF_ONE_TASK = frozenset({"claim_unmet", "claim_broken", "never_moved", "trajectory_regression", "shock_divergence",
                         "near_miss", "limit_reached"})


def _diagnose(
    rec: TrialRecord,
    stl_info: dict[str, Any] | None,
    stderr_tail: list[str],
    physics_info: dict[str, Any] | None,
) -> tuple[str, str, list[str]]:
    hints: list[str] = []
    world_res = rec.world_result
    focus, task = _focus(world_res)

    # Check typed upstream API failure voids (`upstream_rate_limit`, `upstream_quota_exhausted`, etc.) first
    void_info = rec.void or (rec.trial_meta.get("void") if isinstance(rec.trial_meta.get("void"), dict) else None)
    if isinstance(void_info, dict):
        failure = str(void_info.get("failure") or "")
        if failure.startswith("upstream_"):
            prov = void_info.get("provider") or "upstream"
            why = void_info.get("why") or failure
            ra = void_info.get("retry_after_s")
            ra_note = f" (Retry-After: {ra:.0f}s)" if isinstance(ra, (int, float)) and ra > 0 else ""
            if void_info.get("fatal") or failure in ("upstream_quota_exhausted", "upstream_auth_error"):
                hints.append(
                    f"Fatal {prov} API block ({failure}){ra_note}: {why}. "
                    "Re-authenticate or wait for quota reset, then resume with `rtb run --resume <dir>`."
                )
            else:
                hints.append(
                    f"Transient {prov} API throttle ({failure}){ra_note}: {why}. "
                    "RTB auto-throttles and retries under `RTB_RETRY_UPSTREAM=auto`; set `RTB_MAX_CONCURRENCY` "
                    "to cap concurrency if your plan has a low fixed RPM/concurrency ceiling."
                )
            return "void", failure, hints

    if rec.valid is False or rec.trial_meta.get("valid") is False:
        reasons = rec.problems or rec.trial_meta.get("problems") or ["invalidated by keeper/watch"]
        hints.append(f"Trial was invalidated (not a solver failure): {', '.join(map(str, reasons))}")
        return "void", "void", hints

    if rec.success:
        t_s = world_res.get("time_to_success_s") or rec.sim_time_s
        hints.append(f"Trial passed cleanly in {t_s}s.")
        return "passed", "passed", hints

    # Unrecovered upstream API throttle when retries were disabled (`RTB_RETRY_UPSTREAM=never`)
    upstream = rec.upstream or (rec.trial_meta.get("upstream") if isinstance(rec.trial_meta.get("upstream"), dict) else None)
    if isinstance(upstream, dict) and upstream.get("unrecovered"):
        kind = str(upstream.get("primary_kind") or "rate_limit")
        prov = upstream.get("provider") or "upstream"
        hints.append(
            f"Unrecovered {prov} API error (`{kind}`, count={upstream.get('count', 1)}) impacted the trial. "
            "Enable automatic retry (`RTB_RETRY_UPSTREAM=auto`) or lower `RTB_MAX_CONCURRENCY`."
        )
        return "failed", f"upstream_{kind}", hints

    if rec.disqualified_by:
        side = rec.disqualified_side
        hints.append((f"Side {side}. " if side else "") + _disqualified(rec))
        return "failed", "safety_disqualified", hints

    if rec.team:
        moved = [name for name, side in rec.team.items() if side.get("first_motion_t") is not None]
        if not moved and all("first_motion_t" in s for s in rec.team.values()):
            return "failed", "never_moved", ["No team member moved. Check each solver's transcript and robot link."]
        hint = "The team did not complete the shared goal."
        if moved:
            hint += f" Motion recorded for {', '.join(moved)}."
        return "failed", "team_incomplete", [hint]

    # Contact/actuator stall diagnosis (e.g. SO-101 jaw pressed into station board)
    if physics_info and physics_info.get("stall_detected"):
        pair = physics_info["stall_pair"]
        act = physics_info.get("stall_actuator") or "actuator"
        fn = physics_info.get("stall_peak_fn")
        st_t = physics_info.get("stall_t")
        hints.append(
            f"Possible contact stall at {st_t} s between {pair[0]!r} and {pair[1]!r} "
            f"(peak Fn={fn} N, actuator {act!r} under high load at ~0 velocity). "
            "Raise clearance z or open/back off gripper before closing/driving."
        )
        return "failed", "contact_stall", hints

    claim = focus.get("claim")
    first_motion = focus.get("first_motion_t")
    outcome = _claim_outcome(claim) if isinstance(claim, dict) else None
    if outcome == "unmet":
        held_t = focus.get("time_to_success_s")
        hints.append(
            f"Agent claimed done at t={claim.get('t')}s, but the goal was not met then: it did not hold at the close, "
            f"nor at t={claim.get('stopped_holding_t')}s, once the robot had had its time to come to rest."
            + (" The robot had not moved." if first_motion is None else "")
            + (f" The success check first held at t={held_t}s, which is not when it was claimed."
               if isinstance(held_t, (int, float)) else "")
            + " Check the goal before closing."
        )
        return "failed", "claim_unmet", hints
    if outcome == "broken":
        hints.append(
            f"Agent claimed done at t={claim.get('t')}s, but goal stopped holding at t={claim['stopped_holding_t']}s."
        )
        return "failed", "claim_broken", hints

    if first_motion is None and task is not None and task["task"] > 1:
        hints.append(
            f"The chain stopped at task {task['task']} of {task['of']} ({task['category']}), given at "
            f"t={task['given_t']}s: the robot never moved after it. A solver that ends its work after one task leaves "
            "the rest undone: ask for the task given (`rtb-task status`) until the chain is over."
        )
        if stderr_tail:
            hints.append("The solver wrote stderr; inspect solver_stderr_tail.")
        return "failed", "chain_stopped", hints
    wrapper = rec.wrapper or {}
    solver_error = (bool(wrapper.get("solver_faults")) or wrapper.get("agent_exit") not in (None, 0)
                    or any("Traceback (most recent call last)" in ln or "Error:" in ln for ln in stderr_tail))
    if first_motion is None:
        if solver_error:
            hints.append("The robot never moved and the solver reported an error. Inspect its exit and stderr.")
            return "failed", "solver_error", hints
        hints.append("Robot never moved (first_motion_t=None). Check robot link connectivity or solver startup.")
        return "failed", "never_moved", hints

    # Post-shock divergence / trajectory regression check (e.g. realism shock knocked robot off course)
    realism_rep = (world_res.get("plant") or {}).get("realism_engine") or {}
    shocks_fired = realism_rep.get("shocks_fired") or []
    metrics = world_res.get("metrics") or {}
    if stl_info is not None:
        peak = stl_info.get("peak_rho") if stl_info.get("peak_rho") is not None else stl_info.get("max")
        final = stl_info.get("final_rho") if stl_info.get("final_rho") is not None else stl_info.get("final")
        peak_t = stl_info.get("peak_t")
        if (
            isinstance(peak, (int, float))
            and isinstance(final, (int, float))
            and (final < peak - 5.0 or (metrics.get("max_speed_mps") or 0.0) > 40.0)
        ):
            sh_desc = ""
            if shocks_fired:
                sh0 = shocks_fired[0]
                sh_desc = f" right after shock '{sh0.get('label', 'shove')}' at t={sh0.get('t_s')}s"
            hints.append(
                f"Trajectory diverged/regressed{sh_desc}: STL margin peaked at {peak:.3f} (t={peak_t}s) "
                f"then dropped to {final:.3f}. Fork before t={peak_t}s to inspect closed-loop recovery."
            )
            return "failed", "shock_divergence" if shocks_fired else "trajectory_regression", hints

    if stl_info is not None:
        peak = stl_info.get("peak_rho")
        if peak is None:
            peak = stl_info.get("max")
        if isinstance(peak, (int, float)) and peak >= -0.25:
            peak_t = stl_info.get("peak_t")
            worst = stl_info.get("worst_leaf") or (stl_info.get("lowest_final_leaves") or [None])[0]
            w_desc = f" on {worst['name']} ({worst['margin']})" if isinstance(worst, dict) else ""
            t_desc = f" at t={peak_t}s" if peak_t is not None else ""
            hints.append(f"Near miss: peak STL margin reached {peak:.4f}{t_desc}{w_desc}.")
            return "failed", "near_miss", hints

    if solver_error:
        hints.append("The solver reported an error. Inspect its exit and stderr.")
        return "failed", "solver_error", hints

    stopped = (world_res.get("score") or {}).get("stopped_at")
    if isinstance(stopped, dict):
        hints.append(f"Stopped at part {stopped.get('part')} ({stopped.get('category') or stopped.get('stage')}) before limit.")
    else:
        hints.append(f"Reached limit ({world_res.get('sim_time_s')}s) without satisfying goal.")
    return "failed", "limit_reached", hints


def render_filmstrip(
    trial_dir: str | Path,
    out_png: str | Path,
    *,
    report: dict[str, Any] | None = None,
    max_frames: int = 4,
) -> Path:
    """Render an annotated diagnostic PNG filmstrip from recorded eye frames or physics/STL timeline."""
    from PIL import Image, ImageDraw

    root = Path(trial_dir)
    rep = report if report is not None else autopsy(root)

    eye_imgs = TrialRecord.load(root).eye_images()
    tiles: list[Image.Image] = []
    tile_w, tile_h = 260, 195

    if eye_imgs:
        idxs = [int(i * (len(eye_imgs) - 1) / max(1, min(max_frames, len(eye_imgs)) - 1))
                for i in range(min(max_frames, len(eye_imgs)))]
        for idx in idxs:
            with Image.open(eye_imgs[idx]) as raw_im:
                im = raw_im.convert("RGB").resize((tile_w, tile_h))
            draw = ImageDraw.Draw(im)
            draw.rectangle([0, 0, tile_w, 22], fill=(20, 24, 30))
            draw.text((6, 4), f"frame {idx + 1}/{len(eye_imgs)}", fill=(240, 244, 248))
            tiles.append(im)
    else:
        # Synthesize crisp diagnostic timeline tiles (STL curve + top contacts + verdict summary)
        n_tiles = max(2, min(max_frames, 3))
        for k in range(n_tiles):
            im = Image.new("RGB", (tile_w, tile_h), (26, 30, 38))
            draw = ImageDraw.Draw(im)
            draw.rectangle([0, 0, tile_w, 24], fill=(42, 48, 60))
            if k == 0:
                draw.text((8, 5), "Verdict & Partial Progress", fill=(255, 220, 110))
                draw.text((10, 32), f"Verdict: {rep['verdict'].upper()}", fill=(255, 110, 110) if rep["verdict"] == "failed" else (110, 240, 140))
                draw.text((10, 50), f"Cause: {rep['diagnosis']}", fill=(235, 238, 242))
                draw.text((10, 68), f"Sim: {rep.get('sim_time_s')}s | Score: {rep.get('score')}", fill=(195, 205, 215))
                part = rep.get("partial") or {}
                pk = part.get("peak_progress", rep.get("progress", 0.0))
                draw.text((10, 86), f"Peak partial: {pk} | AUC: {part.get('progress_auc', '-')}", fill=(150, 220, 255))
                # Draw milestone progress bars
                y_bar = 108
                for ms in (part.get("milestones") or [])[:3]:
                    frac = max(0.0, min(1.0, float(ms.get("peak_credit", ms.get("credit", 0.0)))))
                    draw.text((10, y_bar), str(ms.get("name", "?"))[:16], fill=(210, 220, 230))
                    draw.rectangle([120, y_bar + 2, 248, y_bar + 12], fill=(45, 52, 65))
                    fill_col = (74, 222, 128) if ms.get("achieved") else (56, 189, 248)
                    draw.rectangle([120, y_bar + 2, 120 + int(128 * frac), y_bar + 12], fill=fill_col)
                    y_bar += 20
                kf = rep.get("keyframes") or {}
                draw.text((10, 174), f"Keyframes: {kf.get('count', 0)}", fill=(160, 210, 255))
            elif k == 1:
                draw.text((8, 5), "STL Margin Timeline", fill=(130, 215, 255))
                stl = rep.get("stl") or {}
                draw.text((10, 30), f"init: {stl.get('initial_rho', '-')}  peak: {stl.get('peak_rho', stl.get('max', '-'))}", fill=(225, 230, 235))
                draw.text((10, 48), f"final: {stl.get('final_rho', stl.get('final', '-'))}  peak_t: {stl.get('peak_t', '-')}s", fill=(225, 230, 235))
                # Draw actual STL sparkline polyline from predicates.jsonl if available
                world_dir = root / "world" if (root / "world").is_dir() else root
                prows = _read_predicates(world_dir)
                vals = [float(r["rho"]) for r in prows if isinstance(r.get("rho"), (int, float))]
                if len(vals) >= 2:
                    # Clip extreme flyaway values gently for sparkline readability
                    clipped = [max(-50.0, min(50.0, v)) for v in vals]
                    lo_v, hi_v = min(clipped), max(clipped)
                    span_v = max(1e-3, hi_v - lo_v)
                    bx0, by0, bx1, by1 = 12, 72, 248, 176
                    draw.rectangle([bx0, by0, bx1, by1], outline=(60, 70, 88), fill=(18, 22, 29))
                    if lo_v < 0 < hi_v:
                        y_zero = int(by1 - (0.0 - lo_v) / span_v * (by1 - by0))
                        draw.line([(bx0, y_zero), (bx1, y_zero)], fill=(90, 95, 110))
                    step = max(1, len(clipped) // 80)
                    pts = []
                    for i in range(0, len(clipped), step):
                        px = int(bx0 + (i / max(1, len(clipped) - 1)) * (bx1 - bx0))
                        py = int(by1 - ((clipped[i] - lo_v) / span_v) * (by1 - by0))
                        pts.append((px, py))
                    if len(pts) >= 2:
                        draw.line(pts, fill=(56, 189, 248), width=2)
            else:
                draw.text((8, 5), "Physics, Contacts & Shocks", fill=(255, 165, 110))
                phys = rep.get("physics") or {}
                stalled = phys.get("stall_detected")
                label = "unknown" if stalled is None else str(stalled)
                draw.text((10, 32), f"Stall: {label}", fill=(255, 130, 130) if stalled else (235, 235, 235))
                y_cur = 52
                if phys.get("stall_pair"):
                    draw.text((10, y_cur), f"Pair: {phys['stall_pair'][0][:16]}", fill=(235, 235, 235))
                    draw.text((10, y_cur + 16), f"  vs  {phys['stall_pair'][1][:16]}", fill=(235, 235, 235))
                    draw.text((10, y_cur + 34), f"Peak Fn: {phys.get('stall_peak_fn')} N", fill=(255, 210, 130))
                    draw.text((10, y_cur + 52), f"Act: {phys.get('stall_actuator')}", fill=(220, 220, 220))
                    y_cur += 72
                re_info = rep.get("realism_engine") or {}
                if re_info:
                    draw.text((10, y_cur), f"Realism: {re_info.get('profile', 'custom')} (lag {re_info.get('control_delay_ms', 0)}ms)", fill=(250, 204, 21))
                    y_cur += 18
                    shs = re_info.get("shocks_fired") or []
                    if shs:
                        sh0 = shs[0]
                        draw.text((10, y_cur), f"Shock: {sh0.get('label')} @ t={sh0.get('t_s')}s", fill=(255, 130, 130))
            tiles.append(im)

    banner_h = 44
    canvas = Image.new("RGB", (tile_w * len(tiles), tile_h + banner_h), (16, 18, 22))
    draw = ImageDraw.Draw(canvas)
    hint0 = (rep.get("hints") or [""])[0][:110]
    draw.text((10, 6), f"RTB Autopsy | {rep['verdict'].upper()} ({rep['diagnosis']}) | {root.name}", fill=(245, 248, 252))
    draw.text((10, 24), hint0, fill=(210, 220, 230))
    for i, tile in enumerate(tiles):
        canvas.paste(tile, (i * tile_w, banner_h))

    out = Path(out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)
    return out


def autopsy(trial_dir: str | Path, *, filmstrip_png: str | Path | None = None) -> dict[str, Any]:
    """Produce a structured root-cause autopsy dictionary for `trial_dir`."""
    root = Path(trial_dir)
    if not root.is_dir():
        raise Refused(f"no trial folder at {root}")

    rec = TrialRecord.load(root)
    if not rec.world_result and rec.wrapper is None:
        raise Refused(f"trial folder {root} contains neither result.json nor world/result.json")
    world_dir = rec.world_dir()
    world_res = rec.world_result
    focus, task = _focus(world_res)

    # A single side's margin cannot stand in for a shared goal.
    pred_rows = [] if rec.team else _read_predicates(world_dir)
    task_stl, task_partial = world_res.get("stl"), rec.partial or None
    if task is not None:
        # A chain's evidence is read only where it is that task's: its rows by the task they name (rtb/core/episode.py;
        # a chain that was given one task has rows that name none), its margins and its breakdown from its own entry.
        # A record from before its tasks kept theirs (15 December 2026) has the last task's as the whole's, and for
        # any other task none: no evidence, which is not another task's.
        last = task["task"] == len(world_res["tasks"])
        only = task["task"] if len(world_res["tasks"]) == 1 else None
        pred_rows = [r for r in pred_rows if r.get("task", only) == task["task"]]
        task_stl = focus.get("stl") if "partial" in focus else world_res.get("stl") if last else None
        task_partial = rec.task_partial(task["task"])
    stl_info = _analyze_stl(pred_rows, task_stl)
    physics_info = _analyze_physics(world_dir)
    wire_info = summarize_wire_log(world_dir / "wire.jsonl") if (world_dir / "wire.jsonl").is_file() else None
    kf_path = world_dir / "keyframes.mjstate"
    kf_info: dict[str, Any] | None = None
    if kf_path.is_file():
        try:
            kfs = read_keyframes(kf_path)
            kf_info = {"count": len(kfs), "times_s": [round(t, 2) for t, _ in kfs]}
        except Exception:  # noqa: BLE001
            kf_info = None
    stderr_tail = _read_stderr_tail(root / "solver")

    verdict, diagnosis, hints = _classify(rec, stl_info, stderr_tail, physics_info)
    safety = rec.safety
    score = world_res.get("score") or {}

    rep: dict[str, Any] = {
        "ok": True,
        "folder": str(root),
        "case": rec.case_id,
        "robot": rec.robot_name,
        "seed": rec.seed,
        "verdict": verdict,
        "diagnosis": diagnosis,
        "success": rec.success,
        "success_basis": world_res.get("success_basis"),
        "score": score.get("value") if isinstance(score, dict) else score,
        "progress": score.get("progress") if isinstance(score, dict) else None,
        "task": task,  # a chain's task the diagnosis is of: its number, of how many, its category, when it was given
        "partial": task_partial,
        "realism_engine": (world_res.get("plant") or {}).get("realism_engine"),
        "stopped_at": score.get("stopped_at") if isinstance(score, dict) else None,
        "sim_time_s": world_res.get("sim_time_s") or world_res.get("time_s"),
        "time_to_success_s": world_res.get("time_to_success_s"),
        "first_motion_t": rec.first_motion_t,
        "claim": focus.get("claim"),
        "safety": {
            "disqualified": rec.disqualified_by,
            "disqualified_side": rec.disqualified_side,
            "contacts": safety.get("contacts"),
            "near_miss_s": None if rec.team else rec.near_miss_s,
            "factor": safety.get("factor"),
        },
        "stl": stl_info,
        "physics": physics_info,
        "wire": wire_info,
        "keyframes": kf_info,
        "metrics": rec.metrics or world_res.get("metrics"),
        "perturbations": world_res.get("perturbations"),
        "solver_stderr_tail": stderr_tail,
        "hints": hints,
    }
    if filmstrip_png is not None:
        rep["filmstrip"] = str(render_filmstrip(root, filmstrip_png, report=rep))
    return rep


def render_autopsy(rep: dict[str, Any]) -> str:
    """Format an autopsy report as concise human-readable text."""
    case_val = rep.get("case")
    case_id = case_val.get("id") if isinstance(case_val, dict) else case_val
    lines = [
        f"Autopsy: {rep['folder']}",
        f"  verdict:    {rep['verdict'].upper()} ({rep['diagnosis']})",
        f"  case/robot: {case_id or '-'} / {rep.get('robot') or '-'} (seed={rep.get('seed')})",
        f"  score:      {rep.get('score')} (progress={rep.get('progress')}, sim_time={rep.get('sim_time_s')}s, "
        f"first_motion={rep.get('first_motion_t')}s)",
    ]
    if rep.get("task"):
        task = rep["task"]
        lines.append(f"  task:       stopped at task {task['task']} of {task['of']} ({task['category']}), given at "
                     f"t={task['given_t']}s; the claim and the margins below are that task's")
    if rep.get("stl"):
        stl = rep["stl"]
        lines.append(
            f"  stl:        initial={stl.get('initial_rho')} -> peak={stl.get('peak_rho', stl.get('max'))} "
            f"-> final={stl.get('final_rho', stl.get('final'))}"
        )
        if stl.get("lowest_final_leaves"):
            low = ", ".join(f"{x['name']}={x['margin']}" for x in stl["lowest_final_leaves"])
            lines.append(f"  worst_end:  {low}")
    if rep.get("physics"):
        ph = rep["physics"]
        lines.append(
            f"  physics:    frames={ph['frames']}, stall={ph['stall_detected'] if ph['stall_detected'] is not None else 'unknown'}"
            + (f" ({ph['stall_pair'][0]} <-> {ph['stall_pair'][1]} @ t={ph['stall_t']}s, Fn={ph['stall_peak_fn']}N)"
               if ph.get("stall_detected") and ph.get("stall_pair") else "")
        )
    if rep.get("wire"):
        w = rep["wire"]
        lines.append(f"  wire:       packets={w['packets']}, rate={w['rate_hz']}Hz, protocols={w['protocols']}")
    if rep.get("keyframes"):
        kf = rep["keyframes"]
        lines.append(f"  keyframes:  {kf['count']} checkpoints (forkable with `rtb fork {rep['folder']}@<t>`)")
    if rep.get("metrics"):
        m = rep["metrics"]
        lines.append(
            f"  metrics:    path={m.get('path_length_m')}m, speed={m.get('mean_speed_mps')}m/s, "
            f"jerk_rms={m.get('jerk_rms')}, energy={m.get('energy_proxy')}"
        )
    if rep.get("solver_stderr_tail"):
        lines.append("  stderr_tail:")
        for ln in rep["solver_stderr_tail"][-5:]:
            lines.append(f"    | {ln}")
    if rep.get("hints"):
        lines.append("  diagnosis:")
        for h in rep["hints"]:
            lines.append(f"    - {h}")
    return "\n".join(lines)
