"""Multi-robot arena engine: mount-point attachments, privileged World Tick API, and 12 built-in game templates."""

from __future__ import annotations

from .mounts import EQUIPMENT, ROBOT_MOUNTS, EquipmentSpec, MountSite, resolve_mount
from .templates import TEMPLATES, make_template
from .tick_api import ArenaRule, WorldContext, load_arena_rule

__all__ = [
    "EQUIPMENT",
    "ROBOT_MOUNTS",
    "TEMPLATES",
    "ArenaRule",
    "EquipmentSpec",
    "MountSite",
    "WorldContext",
    "load_arena_rule",
    "make_template",
    "resolve_mount",
]
