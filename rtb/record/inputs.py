"""`trial.json`: what a trial was given, by which a recording is matched with its case later."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .. import robots as packages
from ..core import yamlfile
from ..core.case import Case
from ..core.case_arg import files_of_case, files_of_world
from ..core.cachefile import path_digest
from ..core.provenance import stamp
from ..core.world import _map_file
from . import TRIAL


def fingerprint(case: Case) -> str:
    """A hash of the trial with its local files' contents, wherever they lie."""
    def identify(part: dict, base: Path, field: str) -> None:
        name = str(part.get(field) or "")
        if "/" in name or Path(name).suffix:  # one of RTB's own is a bare name
            part[field] = path_digest(base / name)

    data = case.model_dump(mode="json")
    world = _map_file(case.world)
    data["world"] = yamlfile.load(world)
    for part, field in files_of_world(data["world"]):
        identify(part, world.parent, field)
    for robot in data.get("robots", []):
        identify(robot, Path(), "name")
    for part, field in files_of_case(data):
        identify(part, Path(), field)
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def write_trial(folder: Path, case, seed: int, robots: dict[str, str], players: dict[str, str],
                solvers: dict[str, dict] | None = None, camera: bool | None = None, run: dict | None = None) -> None:
    """Written as the trial starts. Its digests (bench file, RTB's tree, robot packages, solver images) make it
    again."""
    def robot(name: str) -> dict:  # the fake engine's point has no package, level or digest
        known = name in packages.names()
        return {"name": name, "level": packages.robot(name).link.level if known else None,
                "digest": packages.digest(name) if known else None}

    # Every physical robot, the peers that the world drives too.
    robots = {**robots, **{r.entity: r.name for r in case.scripted}}
    made = stamp()
    body = {"case": case.model_dump(mode="json"), "seed": seed, "camera": camera,
            "robots": {side: robot(name) for side, name in robots.items()},
            "players": dict(players), "solvers": dict(solvers or {}),
            "rtb": {"tree": made["tree_fingerprint"]}, "run": run}
    body["replay_sha256"] = fingerprint(case)
    Path(folder).mkdir(parents=True, exist_ok=True)
    (Path(folder) / TRIAL).write_text(json.dumps(body, indent=2), encoding="utf-8")


def case_of(folder: Path):
    """The case as the trial in `folder` ran it, from its `trial.json`."""
    return Case.model_validate(json.loads((Path(folder) / TRIAL).read_text(encoding="utf-8"))["case"])


def goals_of(case: Case, seed: int, side: str) -> list:
    """The goal of each step of `side`'s, compiled as its referee had it. A lone robot's side has no name."""
    from ..core.checks import compile_check
    from ..core.placement import objects_present
    from ..core.world import WorldMap

    world = WorldMap.load(case.world)
    objects = {o.name: set(o.tags) for o in objects_present(case, seed)}
    view = next(v for v in case.sides() if v.side in (None, side))
    return [compile_check(leg.success, world, {"objects": objects}) for leg in view.legs()]
