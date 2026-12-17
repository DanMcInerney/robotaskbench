"""What a run of each robot reads on this machine besides RTB's code: one table, which `rtb setup` fills from, `rtb
doctor` judges by, and the world's base image is named and built from (rtb/install/images.py).

Each robot's part of the table is its manifest's (rtb/robots/<robot>/robot.yaml, rtb/robots/__init__.py):
- **Images:** the seal's three, and the robot's own computer where it has one (`computer`).
- **Its model** (`model`): the Crazyflie's and LeKiwi's arm's come through `mujoco-menagerie` at the versions uv.lock
  pins; the others from their makers' repositories, each file pinned by its sha256 in a module of its package
  (`cachefile.fetch_pinned`). All into assets/cache. They are fetched from where their makers publish them, so RTB
  never passes them on (the Microduck's meshes are CC BY-NC-SA: NOTICE). The world's image holds the models of the
  robots that run in it (`in_world`): a robot with no wire runs only on the host, and adds nothing to it.
- **Its firmware,** for the two robots whose microcontroller's program runs in the loop, and on a machine that isn't
  x86-64 the emulator it runs under: rtb/install/artifacts.py's.
- **Its camera's models,** for a robot with a camera: artifacts.py's too.
- **Its maker's client library** (`SDKS`, uv's group `sdks`), for a program on this machine that flies it as its owner's
  does. No sealed run reads it here: the agent's image has its own.

**A dark robot** (`kits.DARK`, a test's stand-in) is one here when it is named (`rtb setup --robot <it>`). A setup or
a doctor of every robot leaves it out.

The tables name modules, not kits, so reading them imports no MuJoCo; tests/test_images.py holds them to the kits.
"""

from __future__ import annotations

import hashlib
import os
from importlib import import_module
from pathlib import Path

from .. import kits
from .. import robots as manifests  # `robots` is this module's own, below
from .images import ROBOTS, SEAL

# Each robot's, from its manifest (rtb/robots/<robot>/robot.yaml): the Menagerie's models it takes, the module that pins
# its own model's files, its maker's client libraries (pyproject.toml's group `sdks`), its firmware's build module
MENAGERIE = {r.name: r.menagerie for r in manifests.every() if r.menagerie}
# each model once: LeKiwi's arm and the SO-101 take one
MENAGERIE_MODELS = tuple(dict.fromkeys(m for models in MENAGERIE.values() for m in models))
MODELS = {r.name: r.pinned for r in manifests.every() if r.pinned}
SDKS = {r.name: r.sdks for r in manifests.every() if r.sdks}
FIRMWARE = {r.name: r.firmware for r in manifests.every() if r.firmware}


def robots(asked: list[str] | tuple[str, ...] | None = None) -> tuple[str, ...]:
    """The robots a setup or a doctor is for: those asked (built-in kits, dark kits, or imported robot packages), or every kit."""
    from ..core.categories import is_imported_robot

    for robot in asked or ():
        if not kits.is_kit(robot) and not is_imported_robot(robot):
            raise ValueError(f"no robot {robot!r}: RTB's are {', '.join(kits.KITS + kits.DARK)}")
    return tuple(dict.fromkeys(asked)) if asked else kits.KITS


def images(asked=None) -> tuple[str, ...]:
    """The images their sealed runs start: the seal's three, then each robot's own computer's."""
    from ..kits.wire import realtime

    own = [d.image for d in map(realtime, robots(asked)) if d is not None]
    return (*SEAL, *(name for name in ROBOTS if name in own))


def in_world() -> tuple[str, ...]:
    """The robots the world's image runs, the dark ones among them (the module's text): each with a wire
    (`kits.wire.has_wire`), sealed, or on the real-time host, whose wire declares it. A robot with none, served by RTB's
    robot tools alone, would run on the host alone, so the world's base would hold no model of it, nor its pins. Every
    robot has one since the reBot B601-DM's (rtb/robots/b601/wire.py), whose model the world's base has held since."""
    from ..kits.wire import has_wire

    return tuple(r for r in (*kits.KITS, *kits.DARK) if has_wire(r))


def model_modules(asked=None) -> list:
    return [import_module(MODELS[r]) for r in robots(asked) if r in MODELS]


def firmware_builds(asked=None) -> list:
    """Each robot's firmware in the loop's build (rtb/kits/firmware_build.py's `FirmwareBuild`)."""
    return [import_module(FIRMWARE[r]).BUILD for r in robots(asked) if r in FIRMWARE]


def sdks(asked=None) -> list[str]:
    """Their makers' client libraries, as Python imports them."""
    from ..core.categories import imported_traits

    names = robots(asked)
    clients = [name for r in names for name in SDKS.get(r, ())]
    if not asked or any(getattr(imported_traits(r), "bridge", None) == "px4_sitl" for r in names if not kits.is_kit(r)):
        clients.append("mavsdk")
    return clients


def cameras(asked=None) -> bool:
    """Whether any of them has a camera, which the world draws from the cameras' models."""
    from ..core.categories import imported_traits
    from ..kits import sheet_for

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
    """The robots' models not in assets/cache."""
    def valid(file, expected):
        if not file.is_file():
            return False
        with file.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest() == expected

    gone = [m.__name__.rsplit(".", 1)[-1] for m in model_modules(asked)
            if not all(valid(m.MODEL_CACHE / name, sha) for name, sha in m.MODEL_FILES.items())]
    return [*gone, *(m for m, folder in _menagerie_folders(_menagerie(asked)).items() if folder is None)]


def fetch_models(asked=None) -> list[Path]:
    """Their models in assets/cache, fetched where they are missing: each one's folder."""
    folders = [m.model_dir() for m in model_modules(asked)]
    names = _menagerie(asked)
    if names:
        if any(folder is None for folder in _menagerie_folders(names).values()):
            import mujoco_menagerie

            mujoco_menagerie.prefetch(names)
        folders += [folder for folder in _menagerie_folders(names).values() if folder is not None]
    return folders
