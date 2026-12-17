"""Match a recording with its original case after project or bundle relocation."""

from __future__ import annotations

import hashlib
import json
import warnings
from pathlib import Path

from ..core import yamlfile
from ..core.case import Case
from ..core.case_arg import path_digest
from ..core.world import _map_file
from ..exits import Refused


def _identify(body, base, field, *, legacy=False):
    """Bundle export rewrites local paths. Catalog names are already portable."""
    value = body.get(field)
    if not isinstance(value, str) or not value:
        return
    path = Path(value)
    if "/" not in value and not path.suffix:
        return
    body[field] = path.name if legacy else path_digest(base / path)


def fingerprint(case: Case, *, legacy: bool = False) -> str:
    """Hash the resolved trial including local inputs, independent of mount and export paths."""
    data = case.model_dump(mode="json")
    world = _map_file(case.world)
    if legacy:
        # Old archives have the expanded case but no copy or digest of the external map.
        data["world"] = world.name
    else:
        data["world"] = yamlfile.load(world)
        place = data["world"].get("place") or {}
        _identify(place, world.parent, "hdri")
        for prop in place.get("props") or []:
            for field in ("texture_file", "mesh_package", "asset"):
                _identify(prop, world.parent, field)
    for robot in data.get("robots", []):
        _identify(robot, Path(), "name", legacy=legacy)
    for obj in data.get("objects", []):
        for field in ("mesh_package", "asset"):
            _identify(obj, Path(), field, legacy=legacy)
    for part in (data, *(data.get("tasks") or [])):
        _identify(part.get("reference") or {}, Path(), "module", legacy=legacy)
    _identify(data.get("arena") or {}, Path(), "module", legacy=legacy)
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def for_video(meta: dict, bundle: Path | None) -> Case:
    """Never guess from a matching filename, case id or seed alone."""
    from ..bench import bench
    from ..core.case_arg import CaseArg, resolve_case

    original = Case.model_validate(meta["case"])
    expected = meta.get("replay_sha256")
    if bundle is None:
        if not _map_file(original.world).is_file():
            raise FileNotFoundError(f"Missing recorded world {original.world}. Supply --bundle ORIGINAL.rtb")
        if expected and fingerprint(original) != expected:
            raise Refused("The recorded case, world or assets changed. Supply --bundle ORIGINAL.rtb")
        return original

    seen = set()
    legacy = expected is None
    signature = fingerprint(original, legacy=True)
    for row in bench.plan(bench.load(bundle)):
        if row.seed != meta["seed"] or (row.case, row.robot) in seen:
            continue
        seen.add((row.case, row.robot))
        candidate = resolve_case(CaseArg.from_root(row.case), robot=None if row.is_multi_robot else row.robot)
        run = meta.get("run") or {}
        candidate = candidate.with_limit(run.get("limit_override_s"), time_scale=run.get("time_scale"))
        if candidate.id != original.id or fingerprint(candidate, legacy=True) != signature:
            continue
        if not legacy and fingerprint(candidate) != expected:
            continue
        if legacy:
            warnings.warn("Legacy recording matched by expanded case only. Original asset hashes unavailable.",
                          stacklevel=2)
        return candidate
    raise Refused(f"{bundle} does not match the recorded case, world and assets for {original.id} seed {meta['seed']}")
