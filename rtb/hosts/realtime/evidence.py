"""What a stack's run came to, for its machine's keeper: the world's word (`JUDGED` in each robot's folder, by
`judged`) and how the host reads it (`what`, `completion`), which moves the keeper's target. The word holds its
stack's id, so one left in a folder used again is none of this stack's.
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


def judged(path: Path, gate: dict, voids: list[dict] = (), camera: dict | None = None) -> None:
    """Writes the word: what voids the run, by the gate or by `voids`, the run's others, and what its camera drew."""
    found = ([gate["void"]] if gate["void"] else []) + list(voids)
    void, cause = min(((v["failure"], Cause(v.get("cause") or CAUSES.get(v["failure"], Cause.UNSEEN))) for v in found),
                      key=lambda one: WEIGHT[one[1]], default=(None, None))
    word = {"stack": os.environ.get(STACK), "void": void, "cause": cause, "draw_s": drawing_s(camera)}
    try:
        path.write_text(json.dumps(word), encoding="utf-8")
    except OSError:  # a folder that can't be written loses only the word
        pass


def drawing_s(camera: dict | None) -> float | None:
    """How long a camera's device drew in each second: its rate times its median picture's drawing. Not the slowest
    pictures', which other trials delay."""
    took, hz = (camera or {}).get("draw_ms_median"), (camera or {}).get("hz")
    if not all(type(x) in (float, int) and math.isfinite(x) and x > 0 for x in (took, hz)):
        return None
    seconds = took * hz / 1000.0
    return round(seconds, 4) if math.isfinite(seconds) else None


def what(stack: str, folders: list[Path]) -> tuple[What, float | None]:
    """What the stack's run came to, by the word in each of its robots' `folders`, and the seconds its cameras drew in
    each second. `COUNTED`: every robot's run was judged and none is void. `MACHINE`: a void measured to be the
    machine's. `OTHER`: anything else, a missing word among it."""
    said = []
    for folder in folders:
        try:
            word = json.loads((folder / JUDGED).read_text(encoding="utf-8"))
        except (OSError, ValueError):  # none, or one cut short
            continue
        if word["stack"] == stack:
            said.append(word)
    drawn = [word["draw_s"] for word in said if word["draw_s"] is not None]
    draw_s = sum(drawn) if drawn else None
    worst = min(said, key=lambda word: WEIGHT[word["cause"]], default=None)
    if worst is not None and worst["void"] is not None:
        return _failure(worst["void"], worst["cause"]), draw_s
    return (What.COUNTED if said and len(said) == len(folders) else What.OTHER), draw_s


def _failure(failure: str, cause: str | None) -> What:
    if failure in ("camera_late", "camera_failed"):
        return What(failure)
    if failure == "host_disk_short" or (cause or CAUSES.get(failure)) == Cause.HOST:
        return What.MACHINE
    return What.OTHER


def completion(result: dict | None, gate: tuple[What, float | None] | None = None) -> tuple[What, float | None]:
    """What the trial came to, by its final `result`, which supersedes the gate's earlier reading (`gate`). A clean gate
    alone never proves completion. This moves only the keeper's admission, never classification or retry."""
    verdict, cost = gate if gate is not None else (What.COUNTED, None)
    if result is None:
        return (What.OTHER if verdict is What.COUNTED else verdict), cost
    parts = (result.get("sides") or {"robot": result}).values()
    plants = [one.get("plant") or {} for one in (*parts, *(result.get("scripted") or {}).values())]
    drawn = [took for plant in plants if (took := drawing_s(plant.get("camera"))) is not None]
    if drawn:
        # a partial report must not erase another camera's measured cost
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
