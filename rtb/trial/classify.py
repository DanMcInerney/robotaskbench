"""Classify a finished trial.

- **Invalid** (`problems`): nothing the solver did, so it can't escape a failure this way. No world, result or
  transcript, a void, another time limit than the solver was told, or a stop by whoever ran it. Only voids run again.
- **The solver's failures** (`notes`): what it did wrong counts as it fell. A process killed, or a container stopped, at
  its own box's limit is the solver's doing, never a void.

What the solver printed or asked for that names RTB is listed (`names_rtb`) and scores nothing. Nor does its compute: a
solver can make its own cgroup wait at will. A file of the run that could not be written leaves the verdict as it is."""

from __future__ import annotations

from ..box import note, signals as sigs
from ..core.usage import Usage
from ..core.voids import no_verdict, voids_of


def _claim_notes(result: dict) -> list[str]:
    """A close that the referee could not confirm, or no close at all."""
    claim = result.get("claim")
    if claim is not None and not claim["verified"]:
        if not claim["held_at_close"]:
            return [f"closed at {claim['t']:g} s, when the success check did not hold"]
        if claim["stopped_holding_t"] is None:  # held, but the run ended before the hold window did
            return [f"closed at {claim['t']:g} s; the {claim['hold_s']:g} s hold window did not run to its end"]
        return [f"closed at {claim['t']:g} s, and the success check stopped holding at "
                f"{claim['stopped_holding_t']:g} s, within the {claim['hold_s']:g} s hold window"]
    if claim is None and result.get("success_basis") == "limit" and result.get("client_connected", False):
        late = result.get("client_closed_late_t")
        return [f"closed at {late:g} s, after the limit: judged at the limit" if late is not None
                else "the agent never closed: judged at the limit"]
    return []


def _fall_notes(result: dict) -> list[str]:
    fell = (result.get("safety") or {}).get("disqualified_by") or {}
    if fell.get("event") != "fall":
        return []
    return [f"the robot fell at {fell['t']:g} s ({fell['kind']}), and the case's falls_fail ended the run there"]


def _answer_notes(result: dict) -> list[str]:
    if "answer" not in result:
        return []
    a = result["answer"]
    if a is None:
        return ["the solver never answered the question"] if result.get("client_connected", False) else []
    if not a["right"]:
        return [f"answered {a['given']!r} at {a['t']:g} s; true then: {', '.join(a['true']) or 'none of the answers'}"]
    return []


def unsaved_notes(result: dict) -> list[str]:
    """Each file of the run that could not be written. A match's are its own record's, not its sides'."""
    return [f"not saved, {what}: {error}" for what, error in (result.get("unsaved") or {}).items()]


def _compute_blocks(compute: dict | None) -> dict[str, dict]:
    """The result's `compute`, block by name; a match's under its side (`a.agent`)."""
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
    """The kernel's kills in a container at its own memory limit: the solver's doing, so no void."""
    notes = [f"{kill['why']}, at {kill['t_s']:g} s: its own doing, not the machine's"
             for block in _compute_blocks(result.get("compute")).values() for kill in block.get("killed_at_its_limit", [])]
    return notes + [f"{kill['why']}, at {kill['t_s']:g} s: its own doing, not the machine's"
                    for kill in (gate or {}).get("killed", []) if kill.get("own_limit")]


def stopped_by_owner(result: dict) -> list[str]:
    """A world stopped by whoever ran it is neither scored nor run again."""
    t = result["ended_t"] if result.get("ended_by") == "owner" else result.get("stopped_t")
    return [] if t is None else [f"the world was stopped at {t:g} s by whoever ran it, not by a close or the limit"]


def _classify_upstream(record: dict, result: dict | None) -> dict | None:
    """A refused call only makes the model slower, as it would on the real robot: the trial counts, marked by `upstream`.
    One whose quota was spent, or login refused, before the robot moved is void, and a resume plays it. After that it
    stands: the only witness is the solver's own word, which would be a way out of any failure."""
    told = [sigs.SolverSignal.from_dict(s) for s in (result or {}).get("upstream_signals") or ()]
    upstream = record.get("upstream") or sigs.summarize_upstream(told)
    if upstream is None:
        return result
    record["upstream"] = upstream
    why = f"upstream {upstream['kind']} ({upstream['count']}x): {upstream['detail'][:180]}"
    if not upstream["fatal"] or (result or {}).get("success") or (result or {}).get("first_motion_t") is not None:
        record["notes"].append(why)
        return result
    void = {"failure": f"upstream_{upstream['kind']}", "t_s": 0.0, "why": why, "provider": upstream["provider"]}
    record["problems"].append(f"void, {void['failure']}: {why}")
    return {"void": void, **(result or {})}


def classify(record: dict, result: dict | None, transcript: str | None, proxy_log: str = "", *,
             house: bool = False) -> None:
    """Fold the world's result, the solver's transcript and its proxy's log into the trial's record. `house`: the house
    played, so there is no transcript, task channel or way out to speak of."""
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
        if "cost" in record:
            result["cost"] = record.pop("cost")
        if not result.get("client_connected", False) and not house:
            record["notes"].append("the solver never spoke on its task channel")
        gate = (result.get("plant") or {}).get("gate")
        voids = voids_of(result)
        if voids and voids[0]["failure"] == "world_lag":
            result["void"] = voids[0]
        for void in voids:
            record["problems"].append(f"void, {void['failure']}: {void['why']}")
        record["problems"] += stopped_by_owner(result)
        record["notes"] += [f"{s['failure']} from {s['t_s']:g} s, in {s['seconds']} s of the run: {s['why']}"
                            for s in (gate or {}).get("scored", [])]
        record["notes"] += [f"{s['failure']}: {s['why']}" for s in result.get("scored", [])]
        record["notes"] += _own_kills(result, gate)
        if (peak := _compute_peak(result.get("compute"))):
            record["compute_peak"] = peak
        told, ran = record.get("limit_s"), result.get("limit_s")  # what the solver was told, what the world ran to
        if told is not None and ran is not None and ran != told:
            record["problems"].append(f"the world ran to a {ran:g} s limit; the solver was told {told:g} s")
        record["notes"] += _fall_notes(result) + _claim_notes(result) + _answer_notes(result) + unsaved_notes(result)
    if not house:
        result = _classify_upstream(record, result)
    if result is None:
        result = no_verdict("the world left no result")
    res_metrics = result.get("metrics")
    record["metrics"] = dict(res_metrics) if isinstance(res_metrics, dict) else {}
    record["result"] = result
    record["valid"] = not record["problems"]
