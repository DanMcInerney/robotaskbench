"""How long the scripted reference took on a case, robot and seed, from `tests/baselines/<case>__<robot>.json`. A case
can set its limit as a multiple of it, so a slow body gets longer than a fast one.

A baseline is found by the case's id, which an edited copy keeps. So its times are used only for the shipped case, but
for what doesn't change the reference's time (`_course`). A versus case has one for each side,
`versus/<case>__<kit>__<side>.json`, with a time only where the side won or drew, and no limit comes from it.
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
MATCH_KEYS = ("outcome", "decided_by", "decided_t")  # what each seed of a versus baseline has of its match


def baseline_path(case_id: str, robot: str) -> Path:
    return BASELINES / f"{case_id}__{robot}.json"


def versus_baseline_path(case_id: str, kit: str, side: str) -> Path:
    return VERSUS_BASELINES / f"{case_id}__{kit}__{side}.json"


def reference_time(case: Case, seed: int) -> float | None:
    """The recorded time (s) on this seed; None with no baseline, or where the reference or this side failed."""
    row = _recorded(case).get(int(seed))
    return None if row is None else float(row["time_to_success_s"])


def task_times(case: Case) -> dict[int, list[float]]:
    """For each recorded seed, how long the reference took over each task, from when it was given till its check
    held."""
    if not case.tasks:
        return {seed: [float(row["time_to_success_s"])] for seed, row in _recorded(case).items()}
    return {seed: [float(t) for t in row["parts_s"]] for seed, row in _recorded(case).items()
            if len(row.get("parts_s") or []) == len(case.tasks)}


def _recorded(case: Case) -> dict[int, dict]:
    """The baseline's row for each seed on which the reference succeeded; none for a case that isn't the shipped one."""
    path = (baseline_path(case.id, case.kit) if case.side is None
            else versus_baseline_path(case.id, case.kit, case.side))
    try:
        rows = _rows(str(path), path.stat().st_mtime_ns)
        return rows if _same_course(case) else {}
    except OSError:  # no baseline, or no shipped file of that id
        return {}


def recorded_mirror(case: Case) -> list[dict]:
    """The reference against itself on each test seed, as rows of the mirror gate. Both sides' baselines must agree."""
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
    """`mtime_ns` is only for the cache, so that a baseline recorded again is read again."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {int(seed): row for seed, row in data.get("seeds", {}).items()
            if row.get("success") and row.get("time_to_success_s") is not None}


def _same_course(case: Case) -> bool:
    shipped = (CASES / "versus" if case.side is not None else CASES) / f"{case.id}.yaml"
    return _course(case) == _shipped_course(str(shipped), shipped.stat().st_mtime_ns, case.kit, case.side)


@lru_cache(maxsize=None)
def _shipped_course(path: str, mtime_ns: int, kit: str, side: str | None) -> dict:
    from .pairs import case_for  # it imports this module

    return _course(next(view for view in case_for(path, kit).sides() if view.side == side))


def _course(case: Case) -> dict:
    """The case without what a run sets and its reference's time doesn't depend on."""
    data = {**case.model_dump(mode="json"), "world": world_key(case.world), "seeds": None}
    for task in [data, *(data["tasks"] or [])]:
        task["limit_s"] = task["limit_from_reference"] = None
    for robot in data["robots"]:
        if robot["role"] == "solver":
            robot["options"] = {k: v for k, v in robot["options"].items() if k not in ("camera", "relay")}
    return data
