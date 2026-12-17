"""Robot adapters for the MuJoCo plant: built-in kits (`rtb/kits/`) plus any imported L0/L1/L2 robot package."""

from __future__ import annotations

from pathlib import Path

from .base import Robot


def resolve_imported_package(name: str) -> Path | None:
    """Locate an imported robot package folder (`traits.yaml`) by direct path, repo path, suite robots, or `RTB_ROBOTS`."""
    from ...core.root import REPO
    from ...robots import folders

    p = Path(name)
    for cand_path in (p, REPO / p):
        if cand_path.is_dir() and (cand_path / "traits.yaml").is_file():
            return cand_path.resolve()
        if cand_path.is_file() and cand_path.name == "traits.yaml":
            return cand_path.parent.resolve()
    search_roots = [*folders(), REPO / "suites" / "standard" / "robots"]
    for root in search_roots:
        cand = root / name
        if cand.is_dir() and (cand / "traits.yaml").is_file():
            return cand.resolve()
    return None


def adapter_for(name: str, options: dict | None = None, *, direct_dev: bool = False) -> Robot:
    from ...kits import KITS, is_kit, kit_module

    if is_kit(name):
        mod = kit_module(name)
        if direct_dev and hasattr(mod.Kit, "unavailable") and mod.Kit.unavailable() is not None:
            from .direct_dev import make_direct_dev_adapter

            return make_direct_dev_adapter(name, options)
        return mod.Kit(options)
    pkg = resolve_imported_package(name)
    if pkg is not None:
        from ...robots.traits import traits_for

        if traits_for(pkg).bridge == "px4_sitl":
            from .px4 import Px4Quad

            return Px4Quad(pkg, options)

        from .imported import ImportedRobot

        return ImportedRobot(pkg, options)
    raise ValueError(f"no MuJoCo adapter for robot {name!r}; the kits: {', '.join(KITS)}")
