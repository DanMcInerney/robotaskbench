"""The scripted reference's time on a case, robot and seed: read from the committed baselines.

`tests/baselines/<case>__<robot>.json` keeps, per seed, the time the reference took to succeed, and over each task of
a case of several (rtb/testing/baselines.py records and compares them). A case may set its time limit as a multiple of
that time (`limit_from_reference` in the case file, `Case.limits`), so a slow body is not given the limit a fast one
needs; the result reports the agent's time as a ratio of it (`time_ratio`). Where no time is recorded, the limit is
that multiple of the time the map says the reference would take (rtb/core/estimate.py), which is never reported as a
reference time. The seal's world image holds the baselines and the cases too (docker/tree.Dockerfile), so a sealed
world runs to the limit the host's prompt gives.

**A time is the shipped case's, and no edited copy's** (`_same_course`). A baseline is found by its case's id, and a
copy of a case file keeps the id. So its times are read only for a case that is the shipped file of that id, with this
robot in it, but for what the reference's time does not hang on and a run sets: its limits and its seeds, and the
solver's camera and relay options. A copy with another start, scene, task or sentence has no recorded time: its limits
are from the map, as a chain's are. A shipped file edited in place is not seen so: it is the shipped case until its
baseline is recorded again, as the suite's comparison with it says.

A versus case's baselines are its own, apart from the shipped pairs': `tests/baselines/versus/<case>__<kit>__<side>.json`,
one per side of a match, each in the same form (`versus_baseline_path`), of the case's reference on that side against
the house's reference on the other (rtb/testing/baselines.py's `record_match`). A side's time is there only where it
won or drew, since a match ends at its decision; nothing sets a limit from one (a match runs to its `limit_s`), and a
side's result names it as its `reference_time_s`. Each seed also has the match's outcome, what decided it and when
(`MATCH_KEYS`), which a match's gates read (`recorded_mirror`).
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

from .world import REPO, world_key

if TYPE_CHECKING:
    from .case import Case

CASES = REPO / "cases"
BASELINES = REPO / "tests" / "baselines"
VERSUS_BASELINES = BASELINES / "versus"
MATCH_KEYS = ("outcome", "decided_by", "decided_t")  # a versus baseline's per seed, from the match's record


def baseline_path(case_id: str, robot: str) -> Path:
    return BASELINES / f"{case_id}__{robot}.json"


def versus_baseline_path(case_id: str, kit: str, side: str) -> Path:
    """One side's baseline of a versus case, which is never mixed with the shipped pairs' (cases/versus.yaml)."""
    return VERSUS_BASELINES / f"{case_id}__{kit}__{side}.json"


def reference_time(case: Case, seed: int) -> float | None:
    """The recorded reference time (s) of the case with its robot (one side's, of a side's view of a match) on this
    seed; None when no baseline of the case records one. A side's records none where the side lost."""
    row = _recorded(case).get(int(seed))
    return None if row is None else float(row["time_to_success_s"])


def task_times(case: Case) -> dict[int, list[float]]:
    """Seed -> how long the reference took over each of the case's tasks, from when the task was given to when its
    check first held (`parts_s`), for each seed a baseline of the case records; a case of one task has one."""
    if not case.tasks:
        return {seed: [float(row["time_to_success_s"])] for seed, row in _recorded(case).items()}
    return {seed: [float(t) for t in row["parts_s"]] for seed, row in _recorded(case).items()
            if len(row.get("parts_s") or []) == len(case.tasks)}


def _recorded(case: Case) -> dict[int, dict]:
    """Seed -> what the case's baseline records, for the seeds where the reference succeeded; empty for a case with no
    baseline, and for one that is not the shipped file its id names."""
    path = (baseline_path(case.id, case.kit) if case.side is None
            else versus_baseline_path(case.id, case.kit, case.side))
    try:
        rows = _rows(str(path), path.stat().st_mtime_ns)
        return rows if _same_course(case) else {}
    except OSError:  # no baseline, or no shipped file of that id
        return {}


def recorded_mirror(case: Case) -> list[dict]:
    """The reference against itself on each test seed, as its two sides' baselines record it, a row of the mirror
    gate's (`rtb/core/runner.py`'s `gate_row`, marked `recorded`). Each seed's outcome is read from `MATCH_KEYS`,
    which both sides' baseline files must record and agree on. Empty before the pair has baselines."""
    from .case import SIDES

    paths = {side: versus_baseline_path(case.id, case.kit, side) for side in SIDES}
    if not any(p.exists() for p in paths.values()):
        return []
    held = {side: json.loads(p.read_text(encoding="utf-8"))["seeds"] for side, p in paths.items()}
    rows = []
    for seed in case.seeds.test:
        a, b = (held[side][str(seed)] for side in SIDES)
        where = paths["a"].parent.relative_to(REPO).as_posix()
        if "outcome" not in a or "outcome" not in b:
            raise ValueError(f"{case.id} {case.kit} seed {seed}: baseline is missing match outcome keys ({MATCH_KEYS})")
        kept = [{k: r.get(k) for k in MATCH_KEYS} for r in (a, b)]
        if kept[0] != kept[1]:
            raise ValueError(f"{case.id} {case.kit} seed {seed}: the sides' baselines record two matches, "
                             f"{kept[0]} and {kept[1]}")
        rows.append({"a": "reference", "b": "reference", "seed": seed, **kept[0], "recorded": where})
    return rows


@lru_cache(maxsize=None)
def _rows(path: str, mtime_ns: int) -> dict[int, dict]:
    """`mtime_ns` is only the cache key: a baseline recorded again in the same process is read again."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {int(seed): row for seed, row in data.get("seeds", {}).items()
            if row.get("success") and row.get("time_to_success_s") is not None}


def _same_course(case: Case) -> bool:
    """Whether the case is the shipped file its id names, with its robot in it, in all its reference's time hangs on
    (the module's text)."""
    shipped = (CASES / "versus" if case.side is not None else CASES) / f"{case.id}.yaml"
    return _course(case) == _shipped_course(str(shipped), shipped.stat().st_mtime_ns, case.kit, case.side)


@lru_cache(maxsize=None)
def _shipped_course(path: str, mtime_ns: int, kit: str, side: str | None) -> dict:
    from .pairs import case_for  # inside: it imports the case, which imports this module

    return _course(next(view for view in case_for(path, kit).sides() if view.side == side))


def _course(case: Case) -> dict:
    """The case, but for what a run sets and its reference's time does not hang on: its limits and seeds, and the
    solvers' camera and relay (RTB's own client on the robot, `kits.wire.relayed`). Its world by its one name."""
    data = {**case.model_dump(mode="json"), "world": world_key(case.world), "seeds": None}
    for task in [data, *(data["tasks"] or [])]:
        task["limit_s"] = task["limit_from_reference"] = None
    if data["match"]:
        data["match"]["mirror_seeds"] = None  # how many seeds the mirror gate plays
    for robot in data["robots"]:
        if robot["role"] == "solver":
            robot["options"] = {k: v for k, v in robot["options"].items() if k not in ("camera", "relay")}
    return data
