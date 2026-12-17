"""What a stack's run came to, for its machine's keeper: the world's word, and how the host reads it.

**The world's word** (`opened`, `judged`: kit.py calls them) is `JUDGED` in each robot's own folder of the stack's
out: the stack's id, which the stack gives its world as STACK, and the case, written as the kit starts; and, once
the gate has judged the run, its void and whose doing it was (gate.py's `Cause`), when the judged seconds were, the
worst lag and wait in them, and how long its cameras drew in each second.

**The host's reading** (`what` for the gate, `completion` for the trial) is what the keeper's target moves by
(rtb/keeper/target.py's `What`): the run counted, the machine voided it, or neither can be said. A word of another
stack's, as one left in a folder used again, is none of this stack's: it says another id.

Until 1 December 2026 the host's half was a row of the machine's profile (rtb/hosts/profile.py), with the counts of
stacks that were up beside the run, from which levels were proven. The keeper measures what a trial uses instead,
and needs only this of its end.

A camera deadline miss and a stopped camera are separate signals. Neither proves CPU starvation.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

from ...core.voids import voids_of
from ...keeper.target import What
from . import JUDGED, STACK
from .gate import CAUSES, WEIGHT, Cause

# ---------------------------------------------------------------- the world's


def opened(path: Path, case) -> None:
    """A robot's world is here, with `case`: the first of its word, in place of any other's there."""
    _write(path, {"stack": os.environ.get(STACK), "case": getattr(case, "id", None)})


def judged(path: Path, gate: dict, report: dict, ready_ns: int, *, faulted: bool, voids: list[dict] = (),
           camera: dict | None = None) -> None:
    """The gate's verdict on a robot's run, whose ready line came `ready_ns` after its host `report`'s power-on, added
    to its word. `voids` are the run's others, found apart from the gate's. `faulted` says that a fault of RTB's own
    was set in it (a stall's): its voids are made on purpose, and it says nothing of the machine. Its `draw_s` is its
    camera's, by `camera`, the camera's own report (`drawing_s`)."""
    found = ([gate["void"]] if gate.get("void") else []) + list(voids)
    void, cause = min(((v["failure"], Cause(v.get("cause") or CAUSES.get(v["failure"], Cause.UNSEEN))) for v in found),
                      key=lambda one: WEIGHT[one[1]], default=(None, None))
    seconds = [r[0] for r in report["seconds"] if r[0] > ready_ns // 1_000_000_000]
    t0, worst = report["t0_wall_ns"] / 1e9, gate.get("worst") or {}
    _write(path, {**(_read(path) or {}), "judged": {
        "void": void, "cause": cause, "faulted": faulted, "lag_ms": worst.get("lag_ms"), "wait_ms": worst.get("stall_ms"),
        "draw_s": drawing_s(camera),
        "from": round(t0 + min(seconds), 3) if seconds else None,
        "to": round(t0 + max(seconds) + 1, 3) if seconds else None}})


def drawing_s(camera: dict | None) -> float | None:
    """How long a camera's device drew its pictures in each second, by its own report (rtb/mujoco/eye.py's): their
    rate times the renderer's own drawing of a picture at the median (rtb/render/camera.py's `draw_ms`), not its
    pixels' way back or their encoding, which are the world's; None where it says neither. A picture's slowest times
    are other trials' doing as much as its own (a drawing context made beside it held one for 190 ms on a DGX Spark,
    1 December 2026, and at the 95th percentile that one trial's figure was 0.95 s of each second, against 0.03), and
    say nothing of what the camera costs."""
    took, hz = (camera or {}).get("draw_ms_median"), (camera or {}).get("hz")
    if not all(type(x) in (float, int) and math.isfinite(x) and x > 0 for x in (took, hz)):
        return None
    seconds = took * hz / 1000.0
    return round(seconds, 4) if math.isfinite(seconds) else None


def _write(path: Path, word: dict) -> None:
    try:
        path.write_text(json.dumps(word), encoding="utf-8")
    except OSError:  # a folder that can't be written loses only the word
        pass


def _read(path: Path) -> dict | None:
    try:
        word = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return word if isinstance(word, dict) else None


# ---------------------------------------------------------------- the host's


def what(stack: str, folders: list[Path]) -> tuple[What, float | None]:
    """What the stack's run came to, by its world's word in each of its robots' `folders`, and the seconds its
    cameras drew in each second (None where no word says): `COUNTED` where every robot's run was judged and none is
    void; `MACHINE` where a void's cause was measured to be the machine's; `OTHER` for anything else: no word on some
    robot (its boot failed, its world died, it was stopped), a void nothing measured explains, RTB's own failure, or
    a fault set on purpose, whose voids say nothing of the machine."""
    words = [word if (word := _read(folder / JUDGED)) is not None and word.get("stack") == stack else {}
             for folder in folders]
    said = [one for word in words if isinstance(one := word.get("judged"), dict)
            and type(one.get("faulted")) is bool and "void" in one and "cause" in one and one["cause"] in (*Cause, None)
            and (one["void"] is None) == (one["cause"] is None)]
    drawn = [cost for one in said if type(cost := one.get("draw_s")) in (int, float) and math.isfinite(cost) and cost > 0]
    draw_s = sum(drawn) if drawn else None
    if not said or any(one.get("faulted") for one in said):
        return What.OTHER, draw_s
    worst = min(said, key=lambda one: WEIGHT[one["cause"]])
    if worst["void"] is None:
        return (What.COUNTED if len(said) == len(folders) else What.OTHER), draw_s
    return _failure(worst["void"], worst["cause"]), draw_s


def _failure(failure: str, cause: str | None) -> What:
    if failure in ("camera_late", "camera_failed"):
        return What(failure)
    if failure == "host_disk_short" or (cause or CAUSES.get(failure)) == Cause.HOST:
        return What.MACHINE
    return What.OTHER


def completion(result: dict | None, gate: tuple[What, float | None] | None = None) -> tuple[What, float | None]:
    """Keeper feedback from the current world's judged result. Only robots with a gate pass its reading.

    The final report supersedes the gate's earlier camera sample. Either can provide cost even on a void.
    A clean gate alone never proves completion and a missing required gate cannot be filled in by a result.
    This moves admission only. Trial classification and retry still use the original result.
    """
    verdict, cost = gate if gate is not None else (What.COUNTED, None)
    if result is None:
        return (What.OTHER if verdict is What.COUNTED else verdict), cost
    parts = (result.get("sides") or {"robot": result}).values()
    plants = [one.get("plant") or {} for one in (*parts, *(result.get("scripted") or {}).values())]
    if any(plant.get("stall") for plant in plants):  # deliberately injected test faults
        return What.OTHER, None
    drawn = [took for plant in plants if (took := drawing_s(plant.get("camera"))) is not None]
    if drawn:
        # A partial final report must not erase another camera's measured gate cost.
        cost = sum(drawn) if len(drawn) == len(plants) else max(cost or 0, sum(drawn))
    failures = [_failure(v["failure"], v.get("cause")) for v in voids_of(result)]
    if What.MACHINE in failures or verdict is What.MACHINE:
        return What.MACHINE, cost
    if verdict is What.OTHER:
        return verdict, cost
    if failures:
        return failures[0], cost
    clock = result.get("clock")
    if result.get("status") != "ok" or not isinstance(clock, dict) or clock.get("mode") != "realtime":
        return What.OTHER, cost
    if result.get("ended_by") == "owner" or result.get("stopped_t") is not None:
        return What.OTHER, cost
    return verdict, cost
