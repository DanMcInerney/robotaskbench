"""Which (case, robot) pairs there are, whether a robot can attempt its case, and the case with that robot in it.

A robot that cannot attempt a part of a case is N/A for the pair: never a zero, and in no mean. The shipped benchmark is
`cases/shipped.yaml`. The versus track, two solvers against each other, is never mixed with it: `cases/versus.yaml`.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable

from . import yamlfile
from .case import Case, load_case
from .case_id import CaseId
from .usage import Usage
from .world import REPO, world_key

CASES = REPO / "cases"
MANIFEST = CASES / "shipped.yaml"
VERSUS_CASES = CASES / "versus"
VERSUS_MANIFEST = CASES / "versus.yaml"
CUSTOM_CASES = CASES / "custom"
SUITES = REPO / "suites"


def custom_listed() -> list[tuple[Path, str]]:
    """Each case of somebody's own under `cases/custom/`, with its id."""
    if not CUSTOM_CASES.is_dir():
        return []
    found: list[tuple[Path, str]] = []
    for entry in sorted(CUSTOM_CASES.iterdir()):
        if entry.is_dir() and (entry / "case.yaml").is_file():
            found.append(((entry / "case.yaml").resolve(), entry.name))
        elif entry.is_file() and entry.suffix in (".yaml", ".yml"):
            found.append((entry, entry.stem))
    return found


def _manifest() -> dict[str, list[str]]:
    return yamlfile.load(MANIFEST)


def shipped() -> list[tuple[Path, str]]:
    """The (case file, robot) pairs that the benchmark is scored on, in order."""
    return [(CASES / f"{case_id}.yaml", robot) for case_id, robots in _manifest().items() for robot in robots]


def versus() -> list[tuple[Path, str]]:
    return [(VERSUS_CASES / f"{case_id}.yaml", kit) for case_id, kits in (yamlfile.load(VERSUS_MANIFEST) or {}).items()
            for kit in kits]


def listed() -> list[tuple[Path, list[str]]]:
    """Every listed case's file with its robots (none, for a case that waits for one)."""
    return [(folder / f"{case_id}.yaml", robots)
            for folder, manifest in ((CASES, MANIFEST), (VERSUS_CASES, VERSUS_MANIFEST))
            for case_id, robots in (yamlfile.load(manifest) or {}).items()]


def missions() -> list[tuple[Path, list[str]]]:
    return [(manifest.parent / task["file"], task["robots"]) for manifest in sorted(SUITES.glob("*/manifest.json"))
            for task in json.loads(manifest.read_text(encoding="utf-8"))["tasks"]]


def first_for(robot: str) -> Path | None:
    """A case that `robot` is scored on: its first shipped one, or else a suite's first mission for it alone."""
    return next((path for path, kit in shipped() if kit == robot),
                next((path for path, robots in missions() if robots == [robot]), None))


def file_of(case_id: str) -> Path | None:
    """The file of a listed case, a mission or a case of somebody's own, by its id."""
    hit = next((path for path, _ in (*listed(), *missions()) if path.stem == case_id), None)
    if hit is not None:
        return hit
    return next((path for path, cid in custom_listed() if cid == case_id), None)


def versus_kit(case: Case, robot: str | None) -> str:
    """The kit both sides of a versus case are: its file's, or `robot`, if the versus manifest lists it."""
    kits = [kit for path, kit in versus() if path.stem == case.id]
    if robot is not None and robot not in kits:
        raise ValueError(f"{case.id} is played with {', '.join(kits) or 'no kit'} (cases/versus.yaml), not {robot}")
    return robot or case.kit


def tasks_in(case: Case) -> int:
    """How many tasks the case gives, one after another. A case of one sentence is one, however many parts it has."""
    return len(case.tasks or [case])


def tasks_range(tasks: int | str | Iterable[int]) -> tuple[int, int]:
    if isinstance(tasks, str) and (read := re.fullmatch(r"(\d+)(?:-(\d+))?", tasks)):
        fewest, most = int(read[1]), int(read[2] or read[1])
    elif isinstance(tasks, int):
        fewest = most = tasks
    elif isinstance(tasks, (list, tuple)) and len(tasks) == 2 and all(isinstance(n, int) for n in tasks):
        fewest, most = tasks
    else:
        fewest = most = 0
    if not 1 <= fewest <= most:
        raise ValueError("how many tasks is one number or MIN-MAX (2, or 1-4), of 1 or more, the fewest no more than "
                         f"the most: not {tasks!r}")
    return fewest, most


def robots_of(case: Case) -> list[str]:
    """The robots the case is scored on: the manifest's, or its own for a case that isn't listed."""
    return list(_manifest().get(case.id, [case.robot.name]))


def tier_one(world: str, block: str) -> list[str]:
    """The tier-1 cases of `block` in this world: in each setting the block's own case, h1-find on the house's floor and
    h1-find-b at its station. A later variant asks the block in its own way, and says nothing of what a chain asks."""
    from .abilities import setting_of

    key, manifest = world_key(world), _manifest()
    cases = sorted((named.variant, c) for c in manifest
                   if (named := CaseId.of(c)) and named.world == key and named.blocks == (block,))
    first: dict[str, str] = {}
    for _, case_id in cases:
        for robot in manifest[case_id]:
            first.setdefault(setting_of(robot), case_id)
    return list(first.values())


def proven(world: str, block: str) -> list[str]:
    """The robots whose reference has done `block` in `world` on every seed: those that its tier-1 cases list."""
    manifest = _manifest()
    return list(dict.fromkeys(r for c in tier_one(world, block) for r in manifest[c]))


def proving(world: str, block: str, robot: str) -> list[str]:
    manifest = _manifest()
    return [c for c in tier_one(world, block) if robot in manifest[c]]


def case_for(case_or_path: Case | str | Path, robot: str | None = None) -> Case:
    """The case with `robot` swapped in, on both sides of a match. Its own robot keeps its options."""
    case = case_or_path if isinstance(case_or_path, Case) else load_case(case_or_path)
    return case if robot in (None, case.kit) else case.with_robot(robot)


def attempt(case: Case, robot: str, *, sealed: bool = False) -> list[str]:
    """Why `robot` cannot attempt the case, or nothing. `sealed`: on the product's own link."""
    from .abilities import refusal
    from .categories import RULES, can_attempt, capabilities, has_body, has_camera
    from ..kits.wire import has_wire

    views, reasons = case_for(case, robot).sides(), []
    who, caps = robot if len(views) == 1 else "the team", frozenset().union(*map(capabilities, views))
    for view in views:
        kit = view.robot.name
        if not has_body(kit, case.engine):
            reasons.append(f"{kit} has no {case.engine} body, so the case's engine cannot build it "
                           f"(rtb/core/categories.py)")
        reasons += refusal(view, kit)
        if sealed and not has_wire(kit):
            reasons.append(f"{kit} has no wire, so it cannot run sealed (rtb/kits/wire.py)")
    reasons += [f"part {i} ({c}) needs {' or '.join(' + '.join(sorted(s)) for s in RULES[c])}; {who} has "
                f"{', '.join(sorted(caps))}" for i, c in enumerate(case.category, 1) if not can_attempt(c, caps)]
    if sealed and case.needs_sight and not any(map(has_camera, views)):
        reasons.append(f"its goal can be found only by sight (needs_sight), and {who} has no camera")
    return list(dict.fromkeys(reasons))  # a match's two are alike


def require_attempt(case: Case, *, sealed: bool = False) -> None:
    from ..exits import Refused

    if reasons := attempt(case, case.kit, sealed=sealed):
        raise Refused(f"{case.id} with {case.kit}: " + " | ".join(reasons))


def unattemptable(pairs: Iterable[tuple[Path | str, str]], *, sealed: bool = False) -> list[str]:
    out = []
    for case_path, robot in pairs:
        path = Path(case_path) if isinstance(case_path, Path) else CASES / f"{case_path}.yaml"
        case = load_case(path)
        out += [f"{case.id}, {robot}{' sealed' if sealed else ''}: {why}" for why in attempt(case, robot, sealed=sealed)]
    return out


def na_result(case: Case, robot: str, seed: int, *, sealed: bool = False) -> dict | None:
    """The result of a pair that cannot attempt the case; None when it can. Its cost is known to be zero."""
    reasons = attempt(case, robot, sealed=sealed)
    if not reasons:
        return None
    return {"status": "n/a", "reasons": reasons, "case": case.id, "engine": case.engine, "robot": robot, "seed": seed,
            "success": None, "score": None, "collateral": None, "cost": Usage.scripted().block()}
