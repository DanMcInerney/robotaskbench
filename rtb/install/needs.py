"""What each robot's runs read on this machine besides RTB's code. `rtb setup` fetches it, `rtb doctor` judges by it,
and the world's base image is built from it.

A robot's part comes from its manifest (rtb/robots/<robot>/robot.yaml). Models are fetched from where their makers
publish them, so RTB never passes them on (the Microduck's meshes are CC BY-NC-SA: NOTICE). A dark robot
(`manifests.DARK`, a test's stand-in) counts only when it is named.

This names modules and not kits, so that reading it imports no MuJoCo."""

from __future__ import annotations

import hashlib
import os
from importlib import import_module
from pathlib import Path

from .. import robots as manifests  # `robots` is a function here
from ..core.root import REPO
from .images import ROBOTS, SEAL

MENAGERIE = {r.name: r.model.menagerie for r in manifests.every() if r.model.menagerie}
MENAGERIE_MODELS = tuple(dict.fromkeys(m for r in manifests.every() if not r.model.mounted for m in r.model.menagerie))
MODELS = {r.name: f"rtb.robots.{r.name}.{r.model.pinned}" for r in manifests.every() if r.model.pinned}
SDKS = {r.name: r.sdks for r in manifests.every() if r.sdks}
FIRMWARE = {r.name: f"rtb.robots.{r.name}.{r.firmware}" for r in manifests.every() if r.firmware}


def robots(asked: list[str] | tuple[str, ...] | None = None) -> tuple[str, ...]:
    from ..robots import is_imported_robot

    for robot in asked or ():
        if not manifests.is_kit(robot) and not is_imported_robot(robot):
            raise ValueError(f"no robot {robot!r}: RTB's are {', '.join(manifests.KITS + manifests.DARK)}")
    theirs = sorted(traits.parent.name for traits in (REPO / "suites").glob("*/robots/*/traits.yaml"))
    return tuple(dict.fromkeys(asked or (*manifests.KITS, *theirs)))


def images(asked=None) -> tuple[str, ...]:
    from ..kits.wire import realtime

    own = [d.image for d in map(realtime, robots(asked)) if d is not None]
    return (*SEAL, *(name for name in ROBOTS if name in own))


def in_world() -> tuple[str, ...]:
    """The robots the world's image runs, and so holds the models of: each with a wire. One without runs on the host."""
    from ..kits.wire import has_wire

    return tuple(r for r in (*manifests.KITS, *manifests.DARK) if has_wire(r))


def model_modules(asked=None) -> list:
    return [import_module(MODELS[r]) for r in robots(asked) if r in MODELS]


def firmware_builds(asked=None) -> list:
    return [import_module(FIRMWARE[r]).BUILD for r in robots(asked) if r in FIRMWARE]


def sdks(asked=None) -> list[str]:
    from ..robots import imported_traits

    clients: dict[str, None] = {}
    for robot in robots(asked):
        px4 = not manifests.is_kit(robot) and imported_traits(robot).bridge == "px4_sitl"
        clients |= dict.fromkeys(("mavsdk",) if px4 else SDKS.get(robot, ()))
    return list(clients)


def cameras(asked=None) -> bool:
    from ..robots import imported_traits
    from ..robots import sheet_for

    for r in robots(asked):
        sheet = sheet_for(r)
        if sheet is not None:
            if sheet.cameras:
                return True
        else:
            traits = imported_traits(r)
            if traits is not None and any(s.kind in ("camera", "rgbd") for s in traits.sensors):
                return True
    return False


def _menagerie(asked=None) -> list[str]:
    return [m for r in robots(asked) for m in MENAGERIE.get(r, ())]


def _menagerie_folders(names: list[str]) -> dict[str, Path | None]:
    from ..mujoco import assets as _sets_menagerie_cache  # noqa: F401

    published = Path(os.environ["MENAGERIE_CACHE_DIR"]) / "models"
    return {m: next((f.parent for f in sorted(published.glob(f"{m}-*/.complete"))), None) for m in names}


def missing_models(asked=None) -> list[str]:
    def valid(file, expected):
        if not file.is_file():
            return False
        with file.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest() == expected

    gone = [m.__name__.rsplit(".", 1)[-1] for m in model_modules(asked)
            if not all(valid(m.MODEL_CACHE / name, sha) for name, sha in m.MODEL_FILES.items())]
    return [*gone, *(m for m, folder in _menagerie_folders(_menagerie(asked)).items() if folder is None)]


def fetch_models(asked=None) -> list[Path]:
    folders = [m.model_dir() for m in model_modules(asked)]
    names = _menagerie(asked)
    if names:
        if any(folder is None for folder in _menagerie_folders(names).values()):
            import mujoco_menagerie

            mujoco_menagerie.prefetch(names)
        folders += [folder for folder in _menagerie_folders(names).values() if folder is not None]
    return folders
