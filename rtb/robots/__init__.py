"""Robot packages. A robot is a folder with its manifest `robot.yaml`, `kit.py` (its `SHEET`, `Kit` and `Pilot`:
rtb/kits/__init__.py) and, for a solver to reach it, `wire.py` (its `KIT_LINK`: rtb/kits/wire.py). RTB's are in
rtb/robots/, and `RTB_ROBOTS` names more folders of them, `os.pathsep` between them. All import as `rtb.robots.<name>`.
A package's code runs in the world, so installing one is trusting it.

manifest.py says what the manifest holds. A firmware's image imports this file with nothing else installed, so it has the
standard library only until a manifest is read."""

from __future__ import annotations

import os
from functools import lru_cache
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .manifest import Robot

MANIFEST = "robot.yaml"
SETTING = "RTB_ROBOTS"
HERE = Path(__file__).resolve().parent


def folders() -> tuple[Path, ...]:
    named = (Path(p).expanduser().resolve() for p in os.environ.get(SETTING, "").split(os.pathsep) if p.strip())
    return tuple(dict.fromkeys((HERE, *named)))


__path__ = [str(f) for f in folders()]  # noqa: F811 (a package's own: where `rtb.robots.<name>` is looked for)


class Refused(ValueError):
    """A manifest RTB can't take, or two robots of one name."""


@lru_cache(maxsize=None)
def found() -> dict[str, Path]:
    """Every robot's folder, by name, in name order."""
    out: dict[str, Path] = {}
    for holder in folders():
        for folder in sorted(p for p in holder.iterdir() if (p / MANIFEST).is_file()) if holder.is_dir() else ():
            if folder.name in out:
                raise Refused(f"two robots named {folder.name!r}: {out[folder.name]} and {folder}")
            out[folder.name] = folder
    return dict(sorted(out.items()))


def names() -> tuple[str, ...]:
    return tuple(found())


def every() -> tuple[Robot, ...]:
    return tuple(robot(n) for n in found())


@lru_cache(maxsize=None)
def digest(name: str) -> str:
    """A hash of the robot's folder, by which a trial's record names the package."""
    import hashlib

    folder, h = robot(name).folder, hashlib.sha256()
    for path in sorted(p for p in folder.rglob("*") if p.is_file() and "__pycache__" not in p.parts):
        h.update(path.relative_to(folder).as_posix().encode("utf-8") + b"\0")
        h.update(hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()[:16]


@lru_cache(maxsize=None)
def robot(name: str) -> Robot:
    folder = found().get(name)
    if folder is None:
        raise Refused(f"no robot {name!r}: RTB has {', '.join(found()) or 'none'} (rtb/robots/, and {SETTING})")
    from .manifest import read

    return read(folder)


KITS = names()
DARK: tuple[str, ...] = ()  # the stand-ins a test registers by name for itself


def is_kit(name: str) -> bool:
    return name in KITS or name in DARK


def kit_module(name: str):
    if not is_kit(name):
        raise ValueError(f"no kit {name!r}; kits: {', '.join(KITS + DARK)}")
    return import_module(f"rtb.robots.{name}.kit")


def sheet_for(name: str):
    """None for a robot that is not a kit."""
    return kit_module(name).SHEET if is_kit(name) else None


def imported_robot_dir(robot: str):
    """An imported robot's folder (it holds `traits.yaml`), by a path or by a name in a folder of robots or in a suite."""
    from ..core.root import REPO

    for p in (Path(robot), REPO / robot):
        if p.is_dir() and (p / "traits.yaml").is_file():
            return p.resolve()
        if p.is_file() and p.name == "traits.yaml":
            return p.parent.resolve()
    for root in folders():
        cand = root / robot
        if cand.is_dir() and (cand / "traits.yaml").is_file():
            return cand.resolve()
    suites_root = REPO / "suites"
    if suites_root.is_dir():
        for suite_dir in sorted(suites_root.iterdir()):
            cand = suite_dir / "robots" / robot
            if cand.is_dir() and (cand / "traits.yaml").is_file():
                return cand.resolve()
    return None


def imported_traits(robot: str):
    pkg = imported_robot_dir(robot)
    if pkg is None:
        return None
    from .traits import traits_for

    return traits_for(pkg)


def is_imported_robot(robot: str) -> bool:
    return imported_robot_dir(robot) is not None
