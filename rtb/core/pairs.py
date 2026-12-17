"""Which (case, robot) pairs there are: the shipped benchmark, whether a pair can attempt its case, and the case as a
given robot has it.

The one owner of all three: nothing else lists a case's robots, swaps one in or decides a pair is N/A. Any robot can be
put in any case; one that cannot attempt a part of it is N/A for that pair (`na_result`, "not applicable"), which is
never a zero and never a mean's input. The shipped benchmark is `cases/shipped.yaml`: each case and the robots it is
scored on. A bench file selects which cases a run plays (rtb/bench/bench.py).

Versus, the cases of two solvers against each other (a `match`), is a track of its own and never mixed with the shipped
pairs: its case files are in `cases/versus/`, its manifest is `cases/versus.yaml` (each case and the kit both sides
are), and its baselines are in `tests/baselines/versus/` (rtb/core/reference_time.py).
"""

from __future__ import annotations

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


def custom_listed() -> list[tuple[Path, str]]:
    """Every registered custom task under `cases/custom/` as `(case_yaml_path, task_id)`."""
    if not CUSTOM_CASES.is_dir():
        return []
    found: list[tuple[Path, str]] = []
    for entry in sorted(CUSTOM_CASES.iterdir()):
        if entry.is_dir() and (entry / "case.yaml").is_file():
            found.append((entry / "case.yaml", entry.name))
        elif entry.is_file() and entry.suffix in (".yaml", ".yml"):
            found.append((entry, entry.stem))
    return found


def _manifest() -> dict[str, list[str]]:
    return yamlfile.load(MANIFEST)


def shipped() -> list[tuple[Path, str]]:
    """The (case file, robot) pairs the benchmark is scored on, in the manifest's order."""
    return [(CASES / f"{case_id}.yaml", robot) for case_id, robots in _manifest().items() for robot in robots]


def versus() -> list[tuple[Path, str]]:
    """The (versus case file, kit) pairs of the versus track, in its manifest's order."""
    return [(VERSUS_CASES / f"{case_id}.yaml", kit) for case_id, kits in (yamlfile.load(VERSUS_MANIFEST) or {}).items()
            for kit in kits]


def listed() -> list[tuple[Path, list[str]]]:
    """Every listed case's file and its robots (none, for a case that waits for one): the shipped cases, then the
    versus track's with their kits, each in its manifest's order."""
    return [(folder / f"{case_id}.yaml", robots)
            for folder, manifest in ((CASES, MANIFEST), (VERSUS_CASES, VERSUS_MANIFEST))
            for case_id, robots in (yamlfile.load(manifest) or {}).items()]


def file_of(case_id: str) -> Path | None:
    """The listed or custom-registered case's file, by its id; None of any other text."""
    hit = next((path for path, _ in listed() if path.stem == case_id), None)
    if hit is not None:
        return hit
    return next((path for path, cid in custom_listed() if cid == case_id), None)


def versus_kit(case: Case, robot: str | None) -> str:
    """The kit a versus case is played with: its file's, or `robot`, one the versus manifest lists for it. A ValueError
    for any other."""
    kits = [kit for path, kit in versus() if path.stem == case.id]
    if robot is not None and robot not in kits:
        raise ValueError(f"{case.id} is played with {', '.join(kits) or 'no kit'} (cases/versus.yaml), not {robot}")
    return robot or case.kit


def tasks_in(case: Case) -> int:
    """How many tasks the case gives, one after another: 1 for a case of one sentence, however many parts it has
    (h3-go-go-go-b is one task)."""
    return len(case.tasks or [case])


def tasks_range(tasks: int | str | Iterable[int]) -> tuple[int, int]:
    """How many tasks, the fewest and the most, however the command line, a bench file and Python give it: one number
    (`2`, `"2"`) is exactly that many, and `"2-3"` or a pair is that range. A ValueError says the form."""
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
    """The robots the case is scored on: those the manifest lists for it, or only its own for a case it does not list."""
    return list(_manifest().get(case.id, [case.robot.name]))


def tier_one(world: str, block: str) -> list[str]:
    """The tier-1 cases of `block` in the shipped manifest in this very world (`world_key`): the block's own case in
    each setting (rtb/core/abilities.py), the first by its letter among those whose robots work there: the house's Find
    on the floor, h1-find, and at the dining table's station, h1-find-b. No later variant in a setting, which asks the
    block in a way of its own: a pass at h1-follow-d, whose dog walks at 0.2 m/s, says nothing of the person at 0.45
    a chain's Follow names. None for any other map, a copy of a shipped one too: no reference has run there."""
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
    """The robots whose reference has done `block` alone in `world` on every seed: those the shipped manifest lists for
    any of the world's tier-1 cases of the block (`tier_one`), each once. None for a world or a block with no such
    case."""
    manifest = _manifest()
    return list(dict.fromkeys(r for c in tier_one(world, block) for r in manifest[c]))


def proving(world: str, block: str, robot: str) -> list[str]:
    """The world's tier-1 cases of `block` that list `robot`: what makes it proven there (rtb/core/abilities.py)."""
    manifest = _manifest()
    return [c for c in tier_one(world, block) if robot in manifest[c]]


def case_for(case_or_path: Case | str | Path, robot: str | None = None) -> Case:
    """The case with `robot` swapped in (a match's: on both sides); its own robot keeps its options."""
    case = case_or_path if isinstance(case_or_path, Case) else load_case(case_or_path)
    return case if robot in (None, case.kit) else case.with_robot(robot)


def attempt(case: Case, robot: str, *, sealed: bool = False) -> list[str]:
    """Why `robot` cannot attempt the case, as the episode would run it (where it works, on the floor or bolted to the
    case's station: rtb/core/abilities.py; on the case's engine, which must have a body for it; `sealed`: on the
    product's own link, with a wire, and a camera only where the link carries it); empty when it can attempt every
    part. Raises for a robot that does not exist."""
    from .abilities import refusal
    from .categories import RULES, can_attempt, cannot_attempt, capabilities, has_body, has_camera
    from ..kits.wire import has_wire

    body = case_for(case, robot)
    if len(body.solver_entities) > 1 and body.side is None:
        reasons: list[str] = []
        team_caps: set[str] = set()
        any_cam = False
        for sc in body.sides():
            sr = sc.robot.name
            if not has_body(sr, body.engine):
                reasons.append(f"{sr} has no {body.engine} body, so the case's engine cannot build it "
                               f"(rtb/core/categories.py)")
            reasons.extend(refusal(sc, sr))
            if sealed and not has_wire(sr):
                reasons.append(f"{sr} has no wire, so it cannot run sealed (rtb/kits/wire.py)")
            team_caps.update(capabilities(sc, sealed))
            if has_camera(sc, sealed=sealed):
                any_cam = True
        frozen_caps = frozenset(team_caps)
        for i, c in enumerate(body.category):
            if not can_attempt(c, frozen_caps):
                reasons.append(
                    f"part {i + 1} ({c}) needs {' or '.join(' + '.join(sorted(s)) for s in RULES[c])}; "
                    f"team has {', '.join(sorted(frozen_caps))}"
                )
        if sealed and body.needs_sight and not any_cam:
            reasons.append("its goal can be found only by sight (needs_sight), and sealed, no team link carries a camera "
                           "(kits.wire.carries_camera)")
        return reasons

    reasons = refusal(body, robot) + cannot_attempt(body, sealed)
    if not has_body(robot, case.engine):
        reasons.insert(0, f"{robot} has no {case.engine} body, so the case's engine cannot build it "
                          f"(rtb/core/categories.py)")
    if sealed and not has_wire(robot):
        reasons.append(f"{robot} has no wire, so it cannot run sealed (rtb/kits/wire.py)")
    if sealed and case.needs_sight and not has_camera(body, sealed=True):
        reasons.append("its goal can be found only by sight (needs_sight), and sealed, the link carries no camera "
                       "(kits.wire.carries_camera)")
    return reasons


def require_attempt(case: Case, *, sealed: bool = False) -> None:
    """Fail a direct request before opening a plant or a solver. Benches keep individual N/A rows."""
    from ..exits import Refused

    if reasons := attempt(case, case.kit, sealed=sealed):
        raise Refused(f"{case.id} with {case.kit}: " + " | ".join(reasons))


def unattemptable(pairs: Iterable[tuple[Path | str, str]], *, sealed: bool = False) -> list[str]:
    """The problems with these (case file or case id, robot) pairs: each names the pair and what the robot lacks.
    Reads and writes nothing else."""
    out = []
    for case_path, robot in pairs:
        path = Path(case_path) if isinstance(case_path, Path) else CASES / f"{case_path}.yaml"
        case = load_case(path)
        out += [f"{case.id}, {robot}{' sealed' if sealed else ''}: {why}" for why in attempt(case, robot, sealed=sealed)]
    return out


def na_result(case: Case, robot: str, seed: int, *, sealed: bool = False) -> dict | None:
    """The result of a pair that cannot attempt the case: N/A, with why. It has no success, score or composite, and a
    cost of known zeros, because nothing ran. None when the pair can attempt it. Callers ask before a plant is built."""
    reasons = attempt(case, robot, sealed=sealed)
    if not reasons:
        return None
    return {"status": "n/a", "reasons": reasons, "case": case.id, "engine": case.engine, "robot": robot, "seed": seed,
            "success": None, "score": None, "composite": None, "collateral": None, "cost": Usage.scripted().block()}
