"""Classify a finished trial: invalid (not scored), the solver's own offences against the world (scored 0), and its
other failures (scored as they fell).

- **invalid** (`problems`, none of it the solver's doing, so a solver can't get out of a failure this way): the world
  never became ready or wrote no result; the solver left no transcript; the run is void, the machine's doing, which the
  run runs again (rtb/core/voids.py's `voids_of`: its trial's, the real-time host's gate's, the world's lag where
  there is no gate, and the robot's camera's); the world ran to another time limit than the one the solver was told;
  whoever ran the world stopped it, so its solver had neither its close nor its limit (`stopped_by_owner`), which is
  no void and isn't run again;
- **solver faults** (`solver_faults`): the bridge hung up on its client (`client_hung_up`, rtb/core/bridge.py). The
  run stays valid and the referee's result stays as it is; the report scores it a failure at 0 (report.py);
- **the solver's failures**: never reaching the robot, overrunning the wall-clock allowance, closing when the check
  did not hold (or stopped holding within the hold window), never closing at all, the robot's fall that ended a run
  whose case asks for `realism.falls_fail`. These are behaviour, so they count, and the report lists them beside the
  claim accuracy. A case that asks a question adds no answer, or a wrong one, with what was true when it was given. A
  robot's symptom the real-time gate scores as the solver's (a login's doing on a healthy host) is a note too, as is
  a container the trial stopped past its disk's cap (`disk_cap`, the trial's `scored`: the box's own writes, or a
  login's on its robot), and the kernel's kill of a process in the box, or the robot's container, at that container's
  own memory limit: the solver's own doing, never a void.

**What names RTB** (`names_rtb`, rtb/box/note.py): the lines the solver printed and the hosts it asked for that name
RoboTaskBench, listed as they were, with a note that says so. A solver has the internet and is told not to look RTB
up; nothing here scores it. Until 1 December 2026 a solver whose output or requests named the repository was scored 0.

A file of the run that could not be written (`unsaved`) is none of these: the verdict stands, with a note for each.

**The solver's compute** (`compute`, in the result: the trial's, rtb/trial/trial.py) is what its box used each second,
from the keeper's samples. The record keeps the most of each beside the share it was given (`share`,
`compute_peak`). It is evidence for a person reading a failure, and classifies nothing: a solver can make its own
cgroup wait at will.

**Cost** is the solver's final snapshot, its last task channel report, or unknown, in that order.
"""

from __future__ import annotations

import os

from ..box import note, signals as sigs
from ..core.usage import Usage
from ..core.voids import voids_of


def _claim_notes(result: dict) -> list[str]:
    """What the agent's own "done" says about it: a close the referee could not confirm, or no close at all."""
    claim = result.get("claim")
    if claim is not None and not claim["verified"]:
        if not claim["held_at_close"]:
            return [f"closed at {claim['t']:g} s, when the success check did not hold"]
        if claim["stopped_holding_t"] is None:  # held, but the run ended before the hold window did
            return [f"closed at {claim['t']:g} s; the {claim['hold_s']:g} s hold window did not run to its end"]
        return [f"closed at {claim['t']:g} s, and the success check stopped holding at "
                f"{claim['stopped_holding_t']:g} s, within the {claim['hold_s']:g} s hold window"]
    if claim is None and result.get("success_basis") == "limit" and result.get("client_connected", False):
        late = result.get("client_closed_late_t")  # a close the limit had come before (rtb/core/bridge.py)
        return [f"closed at {late:g} s, after the limit: judged at the limit" if late is not None
                else "the agent never closed: judged at the limit"]
    return []


def _fall_notes(result: dict) -> list[str]:
    """A fall that ended the run, under a case's `realism.falls_fail` (rtb/core/safety.py): when, and how."""
    fell = (result.get("safety") or {}).get("disqualified_by") or {}
    if fell.get("event") != "fall":
        return []
    return [f"the robot fell at {fell['t']:g} s ({fell['kind']}), and the case's falls_fail ended the run there"]


def _answer_notes(result: dict) -> list[str]:
    """For a case that asks a question: no answer, or a wrong one, with what was true when it was given."""
    if "answer" not in result:
        return []
    a = result["answer"]
    if a is None:
        return ["the solver never answered the question"] if result.get("client_connected", False) else []
    if not a["right"]:
        return [f"answered {a['given']!r} at {a['t']:g} s; true then: {', '.join(a['true']) or 'none of the answers'}"]
    return []


def unsaved_notes(result: dict) -> list[str]:
    """Each file of the run that could not be written (`Episode.save`): the verdict stands, and whoever reads the run
    is told what of it they haven't got. A match's are its own record's, not its sides'."""
    return [f"not saved, {what}: {error}" for what, error in (result.get("unsaved") or {}).items()]


def _compute_blocks(compute: dict | None) -> dict[str, dict]:
    """The result's `compute` (the module's text) as its blocks by name: `agent` and `harness`, a match's each under
    its side (`a.agent`)."""
    found = {}
    for name, block in (compute or {}).items():
        if isinstance(block, dict) and "seconds" not in block:  # a match's side
            found.update({f"{name}.{who}": b for who, b in block.items()})
        else:
            found[name] = block
    return found


def _compute_peak(compute: dict | None) -> dict:
    return {name: block["peak"] for name, block in _compute_blocks(compute).items() if block.get("peak")}


def _own_kills(result: dict, gate: dict | None) -> list[str]:
    """The kernel's kills of a container at its own memory limit, each a note: the agent's (the seal's `compute`) and
    the robot's (the gate's `killed`). Its own doing, so no void (the module's text)."""
    notes = [f"{kill['why']}, at {kill['t_s']:g} s: its own doing, not the machine's"
             for block in _compute_blocks(result.get("compute")).values() for kill in block.get("killed_at_its_limit", [])]
    return notes + [f"{kill['why']}, at {kill['t_s']:g} s: its own doing, not the machine's"
                    for kill in (gate or {}).get("killed", []) if kill.get("own_limit")]


def stopped_by_owner(result: dict) -> list[str]:
    """What is wrong with a run whose world was stopped by whoever ran it, a lone solver's or a match's: it is no
    trial of the solver's, and no fault of the machine's either, so it is neither scored nor run again."""
    t = result["ended_t"] if result.get("ended_by") == "owner" else result.get("stopped_t")
    return [] if t is None else [f"the world was stopped at {t:g} s by whoever ran it, not by a close or the limit"]


def _classify_upstream(record: dict, result: dict | None, transcript: str | None, *, house: bool) -> dict | None:
    """Fold upstream API/policy rate-limit, overload, quota, or auth telemetry into `record` and `result`.

    Prevents HTTP 429 / 529 / 503 / quota failures from silently scoring as `valid: true, failed (0.0)`.
    Respects `RTB_RETRY_UPSTREAM` (`auto` default | `pre_motion` | `never`).
    """
    if house:
        return result
    upstream = record.get("upstream")
    channel_sigs = []
    if isinstance(result, dict) and result.get("upstream_signals"):
        for raw in result["upstream_signals"]:
            try:
                channel_sigs.append(sigs.SolverSignal.from_dict(raw))
            except (ValueError, KeyError, TypeError):
                continue
    if upstream is None and (channel_sigs or transcript):
        upstream = sigs.summarize_upstream(
            channel_sigs,
            transcript=transcript,
            exit_code=record.get("agent_exit"),
            stopped=record.get("agent_stopped"),
        )
    elif upstream is not None and channel_sigs:
        # Merge channel-reported signals (which carry exact Retry-After/provider from e.g. `ctrl`)
        merged = sigs.summarize_upstream(
            channel_sigs,
            exit_code=record.get("agent_exit"),
            stopped=record.get("agent_stopped"),
        )
        if merged is not None:
            upstream = {
                **upstream,
                "count": int(upstream.get("count", 0)) + int(merged.get("count", 0)),
                "fatal": bool(upstream.get("fatal") or merged.get("fatal")),
                "unrecovered": bool(upstream.get("unrecovered") or merged.get("unrecovered")),
                "max_retry_after_s": max(
                    (x for x in (upstream.get("max_retry_after_s"), merged.get("max_retry_after_s")) if x is not None),
                    default=None,
                ),
                "provider": merged.get("provider") or upstream.get("provider"),
            }
    if upstream is None:
        return result
    record["upstream"] = upstream
    if isinstance(result, dict) and result.get("success"):
        record["notes"].append(f"solver recovered from {upstream['count']} upstream {upstream['kind']} event(s)")
        return result
    if not (upstream.get("unrecovered") or upstream.get("fatal")):
        record["notes"].append(f"upstream {upstream['kind']} observed ({upstream['count']}x): {upstream['detail'][:160]}")
        return result

    policy = os.environ.get("RTB_RETRY_UPSTREAM", "auto").strip().lower() or "auto"
    if policy == "never":
        record["notes"].append(f"upstream {upstream['kind']} (retries disabled): {upstream['detail'][:160]}")
        return result

    pre_motion = result is None or result.get("first_motion_t") is None
    # Anti-cheat: never void or grant free retries after `first_motion_t` based on untrusted solver stderr or
    # `rtb-task signal` (only host/proxy-verified upstream events may void a trial after motion begins).
    verified_by_proxy = bool(upstream.get("verified_by_proxy", False))
    if not pre_motion and not verified_by_proxy:
        record["notes"].append(
            f"unverified post-motion upstream {upstream['kind']} signal ignored for void/retry "
            f"(first_motion_t={result.get('first_motion_t')}): {upstream['detail'][:140]}"
        )
        return result

    failure = f"upstream_{upstream['kind']}"
    retryable = (not upstream.get("fatal")) and (verified_by_proxy or pre_motion)
    up_void = {
        "failure": failure,
        "t_s": 0.0 if pre_motion else float((result or {}).get("sim_time_s") or 0.0),
        "why": f"upstream {upstream['kind']}: {upstream['detail'][:180]}",
        "fatal": bool(upstream.get("fatal")) and verified_by_proxy,
        "retryable": retryable,
        "pre_motion": pre_motion,
        **({"retry_after_s": upstream["max_retry_after_s"]} if upstream.get("max_retry_after_s") is not None else {}),
        **({"provider": upstream["provider"]} if upstream.get("provider") else {}),
    }
    if result is None:
        result = {"void": up_void}
    elif "void" not in result:
        result["void"] = up_void
    record["problems"].append(f"void, {failure}: {up_void['why']}")
    return result


def classify(record: dict, result: dict | None, transcript: str | None, proxy_log: str = "", *,
             house: bool = False) -> None:
    """Fold the world's result, what the solver printed (`transcript`; None: it left none) and the proxy's log (its way
    out's; empty when it had none) into the trial's record. A trial the house played (`house`) has no solver: no
    transcript, no task channel and no way out, and nothing is said of them."""
    faults = record.setdefault("solver_faults", [])
    if transcript is None and not house:
        record["problems"].append("no transcript")
    if named := note.noted(transcript or "", proxy_log):
        record["names_rtb"] = named
        record["notes"].append("what the solver printed or asked the internet for names RoboTaskBench ("
                               + ", ".join(f"{len(lines)} {kind}" for kind, lines in named.items())
                               + "): listed in `names_rtb`, and it changes no score")
    if result is None:
        record["problems"].append("no result from serve")
        record.setdefault("cost", Usage().block())
    else:
        if "cost" in record:  # the final snapshot replaces any earlier channel report, once per solver
            result["cost"] = record.pop("cost")
        if hung_up := result.get("client_hung_up"):
            faults.append(f"the bridge hung up at {hung_up['t']:g} s: {hung_up['why']}")
        if not result.get("client_connected", False) and not house:
            record["notes"].append("the solver never spoke on its task channel")
        gate = (result.get("plant") or {}).get("gate")  # the real-time host's (rtb/hosts/realtime/gate.py)
        voids = voids_of(result)  # everything that voids a run (rtb/core/voids.py)
        if voids and voids[0]["failure"] == "world_lag":
            result["void"] = voids[0]  # as result.json has always said it; `voids_of` counts it once
        for void in voids:
            record["problems"].append(f"void, {void['failure']}: {void['why']}")
        record["problems"] += stopped_by_owner(result)
        record["notes"] += [f"{s['failure']} from {s['t_s']:g} s, in {s['seconds']} s of the run: {s['why']}"
                            for s in (gate or {}).get("scored", [])]
        record["notes"] += [f"{s['failure']}: {s['why']}" for s in result.get("scored", [])]  # the trial's (seal.py)
        record["notes"] += _own_kills(result, gate)
        if (peak := _compute_peak(result.get("compute"))):
            record["compute_peak"] = peak  # beside `share`: what the solver's own compute used at the most
        told, ran = record.get("limit_s"), result.get("limit_s")  # the limit the solver's task gave, the world's
        if told is not None and ran is not None and ran != told:
            record["problems"].append(f"the world ran to a {ran:g} s limit; the solver was told {told:g} s")
        record["notes"] += _fall_notes(result) + _claim_notes(result) + _answer_notes(result) + unsaved_notes(result)
    result = _classify_upstream(record, result, transcript, house=house)
    res_metrics = (result or {}).get("metrics") if isinstance(result, dict) else None
    record["metrics"] = dict(res_metrics) if isinstance(res_metrics, dict) else {}
    record["result"] = result
    record["valid"] = not record["problems"]
