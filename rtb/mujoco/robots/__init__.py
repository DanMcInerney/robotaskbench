"""A robot's body in the MuJoCo plant, by its name: a built-in one's own class, or any other's from its folder."""

from __future__ import annotations

from importlib import import_module

from ...robots import KITS, imported_robot_dir, is_kit, kit_module
from ...robots.traits import traits_for
from .base import Robot


def quick(name: str, options: dict | None = None) -> Robot:
    """The built-in robot `name` with no computer (rtb/kits/quick.py)."""
    return import_module(f"rtb.robots.{name}.quick").Quick(options)


def adapter_for(name: str, options: dict | None = None, *, direct_dev: bool = False) -> Robot:
    if is_kit(name):
        mod = kit_module(name)
        if direct_dev and mod.Kit.unavailable() is not None:
            return quick(name, options)
        return mod.Kit(options)
    pkg = imported_robot_dir(name)
    if pkg is not None:
        if traits_for(pkg).bridge == "px4_sitl":
            from .px4 import Px4Quad

            return Px4Quad(pkg, options)

        from .imported import ImportedRobot

        return ImportedRobot(pkg, options)
    raise ValueError(f"no MuJoCo adapter for robot {name!r}; the kits: {', '.join(KITS)}")
