"""Unified package & proof catalog view over RTB's built-in cases, matches, robots, and worlds.

Projects all 85 shipped cases, 8 versus matches, 7 robots, and 5 worlds into `PackageManifest` + `ProofRecord` objects
without mutating or breaking any existing baseline, case file, or manifest path.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from ..core import compose, pairs, yamlfile
from ..core.case import Case, load_case
from ..core.case_arg import CaseArg
from ..core.world import REPO, WORLDS_DIR
from .loader import hash_package
from .schema import GateResult, PackageManifest, ProofBand, ProofLevel, ProofRecord

BASELINES_DIR = REPO / "tests" / "baselines"
VERSUS_BASELINES_DIR = BASELINES_DIR / "versus"


def _baseline_band(case_id: str, robot: str, *, versus: bool = False) -> ProofBand | None:
    folder = VERSUS_BASELINES_DIR if versus else BASELINES_DIR
    path = folder / f"{case_id}__{robot}.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    times: list[float] = []
    seeds: list[int] = []
    entries = data.get("seeds") if isinstance(data, dict) else None
    if isinstance(entries, dict):
        for seed_key, entry in sorted(entries.items(), key=lambda kv: str(kv[0])):
            if isinstance(entry, dict) and isinstance(entry.get("time_s"), (int, float)):
                times.append(float(entry["time_s"]))
                try:
                    seeds.append(int(seed_key))
                except ValueError:
                    pass
    elif isinstance(entries, list):
        for entry in entries:
            if isinstance(entry, dict) and isinstance(entry.get("time_s"), (int, float)):
                times.append(float(entry["time_s"]))
                if isinstance(entry.get("seed"), int):
                    seeds.append(entry["seed"])
    if not times:
        return None
    return ProofBand(
        median_s=round(float(statistics.median(times)), 3),
        max_s=round(float(max(times)), 3),
        min_s=round(float(min(times)), 3),
        seeds=seeds,
    )


def builtin_packages() -> list[PackageManifest]:
    """Return `PackageManifest` projections for every built-in robot, place, task, and arena."""
    out: list[PackageManifest] = []

    # Robots (`rtb/robots/*/robot.yaml`)
    robots_dir = REPO / "rtb" / "robots"
    for robot_yaml in sorted(robots_dir.glob("*/robot.yaml")):
        raw = yamlfile.load(robot_yaml) or {}
        name = raw.get("name") or robot_yaml.parent.name
        out.append(PackageManifest(
            kind="robot",
            id=str(name),
            entry=str(robot_yaml.relative_to(REPO)),
            spec=raw,
            proven_by="reference",
            content_hash=hash_package(robot_yaml),
        ))

    # Places (`worlds/*.yaml`)
    for world_yaml in sorted(WORLDS_DIR.glob("*.yaml")):
        raw = yamlfile.load(world_yaml) or {}
        if "spots" not in raw:
            continue
        out.append(PackageManifest(
            kind="place",
            id=world_yaml.stem,
            entry=str(world_yaml.relative_to(REPO)),
            proven_by="reference",
            content_hash=hash_package(world_yaml),
        ))

    # Tasks (`cases/shipped.yaml`) & Arenas (`cases/versus.yaml`)
    for path, robots in pairs.listed():
        is_versus = path.parent == pairs.VERSUS_CASES
        out.append(PackageManifest(
            kind="arena" if is_versus else "task",
            id=path.stem,
            entry=str(path.relative_to(REPO)),
            tags=["versus"] if is_versus else ["shipped"],
            spec={"robots": list(robots)},
            proven_by="reference" if robots else "unproven",
            content_hash=hash_package(path),
        ))
    return out


def builtin_proofs() -> list[ProofRecord]:
    """Project all shipped `(case, robot)` and versus `(match, kit)` baselines into `ProofRecord` entries."""
    records: list[ProofRecord] = []
    for path, robot in pairs.shipped():
        h = hash_package(path)
        band = _baseline_band(path.stem, robot, versus=False)
        records.append(ProofRecord(
            kind="task",
            target_id=path.stem,
            robot=robot,
            content_hash=h,
            proven_by="reference",
            passed=True,
            gates={"baseline": GateResult(passed=band is not None, detail="shipped baseline")},
            band=band,
        ))
    for path, kit in pairs.versus():
        h = hash_package(path)
        band = _baseline_band(path.stem, kit, versus=True)
        records.append(ProofRecord(
            kind="arena",
            target_id=path.stem,
            robot=kit,
            content_hash=h,
            proven_by="reference",
            passed=True,
            gates={"versus_baseline": GateResult(passed=band is not None, detail="versus baseline")},
            band=band,
        ))
    return records


def proof_level_of(source: str | Path | Case, robot: str | None = None) -> ProofLevel:
    """Determine the verified `ProofLevel` of a case file, chain text, or `Case` for `robot`.

    Resolution order:
    1. External file with sibling `<stem>.proof.json` or `proof.json` matching its content hash.
    2. Built-in shipped/versus manifest (`cases/shipped.yaml` / `cases/versus.yaml`).
    3. Composed chain whose every block is proven for `(world, robot)` in `rtb/core/abilities.py`.
    4. Otherwise `"unproven"`.
    """
    case = source if isinstance(source, Case) else load_case(source)
    team = case.is_multi_robot and case.match is None
    target_robot = robot or ("+".join(v.robot.name for v in case.sides()) if team else case.kit)
    if not isinstance(source, Case) and not compose.is_chain(source):
        arg = CaseArg.of(source)
        p = arg.source
        for cand in (p.with_suffix(".proof.json"), p.parent / "proof.json"):
            if not cand.is_file():
                continue
            try:
                rec = ProofRecord.load(cand)
            except (OSError, ValueError):
                continue
            if (not rec.passed or rec.target_id != case.id or rec.robot != target_robot
                    or rec.kind != ("arena" if case.match is not None else "task")
                    or rec.world not in (None, case.world) or any(not gate.passed for gate in rec.gates.values())):
                continue
            if rec.content_hash == arg.content_digest(robot=target_robot):
                return rec.proven_by

    # An author can reuse a shipped id while changing the task.
    for path, kit in pairs.versus() if case.match is not None else pairs.shipped():
        if (path.stem, kit) == (case.id, target_robot) and case == load_case(path):
            return "reference"

    # Composed chain: proven when every block in the chain is proven for (world, robot)
    if compose.is_chain(source):
        from ..core.abilities import ability
        from ..core.world import WorldMap

        world = WorldMap.load(case.world)
        if all(ability(case.world, world, target_robot, cat, sealed=True).verdict == "proven" for cat in case.category):
            return "reference"

    return "unproven"
