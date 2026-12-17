"""Declarative mount-point attachment system for robot kits & arena equipment (Phase 3.4).

Every robot kit exposes named standard mount sites (`top_deck`, `front_bumper`, `mast`, `wrist`, `payload_bay`) in its
root/link frame so game equipment (`flag`, `beacon`, `bumper`, `balloon`, `needle`, `cargo_hook`, `sensor_pod`) attaches
declaratively without per-robot geometry boilerplate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

MountKind = Literal["top_deck", "front_bumper", "mast", "wrist", "payload_bay"]


@dataclass(frozen=True)
class MountSite:
    """One named mount site on a robot body."""

    name: MountKind
    body: str
    pos: tuple[float, float, float]
    max_mass_g: float = 200.0


@dataclass(frozen=True)
class EquipmentSpec:
    """Declarative arena equipment attachable to any compatible mount site."""

    name: str
    mount: MountKind
    mass_g: float
    radius_m: float
    height_m: float = 0.05
    rgba: tuple[float, float, float, float] = (0.9, 0.2, 0.2, 1.0)
    description: str = ""


ROBOT_MOUNTS: dict[str, dict[MountKind, MountSite]] = {
    "turtlebot3": {
        "top_deck": MountSite("top_deck", "base_link", (0.0, 0.0, 0.19), max_mass_g=500.0),
        "front_bumper": MountSite("front_bumper", "base_link", (0.09, 0.0, 0.06), max_mass_g=200.0),
        "mast": MountSite("mast", "base_link", (0.0, 0.0, 0.28), max_mass_g=100.0),
    },
    "lekiwi": {
        "top_deck": MountSite("top_deck", "base_plate", (0.0, 0.0, 0.18), max_mass_g=800.0),
        "front_bumper": MountSite("front_bumper", "base_plate", (0.14, 0.0, 0.07), max_mass_g=300.0),
        "mast": MountSite("mast", "base_plate", (-0.06, 0.0, 0.30), max_mass_g=150.0),
        "wrist": MountSite("wrist", "gripper_frame", (0.0, 0.0, 0.02), max_mass_g=100.0),
    },
    "crazyflie": {
        "top_deck": MountSite("top_deck", "cf2", (0.0, 0.0, 0.02), max_mass_g=15.0),
        "payload_bay": MountSite("payload_bay", "cf2", (0.0, 0.0, -0.02), max_mass_g=15.0),
        "mast": MountSite("mast", "cf2", (0.0, 0.0, 0.05), max_mass_g=10.0),
    },
    "microduck": {
        "top_deck": MountSite("top_deck", "trunk_assembly", (0.0, 0.0, 0.12), max_mass_g=100.0),
        "mast": MountSite("mast", "trunk_assembly", (0.0, 0.0, 0.22), max_mass_g=50.0),
        "front_bumper": MountSite("front_bumper", "trunk_assembly", (0.08, 0.0, 0.05), max_mass_g=50.0),
    },
    "pupper": {
        "top_deck": MountSite("top_deck", "base_link", (0.0, 0.0, 0.08), max_mass_g=400.0),
        "front_bumper": MountSite("front_bumper", "base_link", (0.14, 0.0, 0.02), max_mass_g=150.0),
        "mast": MountSite("mast", "base_link", (0.0, 0.0, 0.18), max_mass_g=100.0),
    },
    "so101": {
        "wrist": MountSite("wrist", "gripper_frame", (0.0, 0.0, 0.02), max_mass_g=100.0),
    },
    "b601": {
        "wrist": MountSite("wrist", "link6", (0.0, 0.0, 0.03), max_mass_g=250.0),
    },
    "point": {
        "top_deck": MountSite("top_deck", "root", (0.0, 0.0, 0.1), max_mass_g=500.0),
        "front_bumper": MountSite("front_bumper", "root", (0.15, 0.0, 0.05), max_mass_g=200.0),
        "mast": MountSite("mast", "root", (0.0, 0.0, 0.25), max_mass_g=100.0),
        "payload_bay": MountSite("payload_bay", "root", (0.0, 0.0, 0.0), max_mass_g=500.0),
    },
}

EQUIPMENT: dict[str, EquipmentSpec] = {
    "flag": EquipmentSpec(
        name="flag",
        mount="mast",
        mass_g=8.0,
        radius_m=0.04,
        height_m=0.18,
        rgba=(0.95, 0.2, 0.15, 1.0),
        description="Team capture-the-flag mast marker",
    ),
    "beacon": EquipmentSpec(
        name="beacon",
        mount="top_deck",
        mass_g=12.0,
        radius_m=0.035,
        height_m=0.05,
        rgba=(0.15, 0.85, 0.95, 1.0),
        description="High-visibility team/VIP transponder beacon",
    ),
    "bumper": EquipmentSpec(
        name="bumper",
        mount="front_bumper",
        mass_g=45.0,
        radius_m=0.06,
        height_m=0.05,
        rgba=(0.25, 0.25, 0.28, 1.0),
        description="Sumo / contact-arena front push bumper",
    ),
    "balloon": EquipmentSpec(
        name="balloon",
        mount="mast",
        mass_g=5.0,
        radius_m=0.09,
        height_m=0.18,
        rgba=(0.9, 0.1, 0.1, 1.0),
        description="Poppable duel target balloon",
    ),
    "needle": EquipmentSpec(
        name="needle",
        mount="front_bumper",
        mass_g=3.0,
        radius_m=0.005,
        height_m=0.05,
        rgba=(0.75, 0.75, 0.8, 1.0),
        description="Forward duel popper needle",
    ),
    "cargo_hook": EquipmentSpec(
        name="cargo_hook",
        mount="payload_bay",
        mass_g=10.0,
        radius_m=0.025,
        height_m=0.04,
        rgba=(0.8, 0.65, 0.15, 1.0),
        description="Under-slung payload hook for aerial/shared carry",
    ),
    "sensor_pod": EquipmentSpec(
        name="sensor_pod",
        mount="top_deck",
        mass_g=14.0,
        radius_m=0.03,
        height_m=0.04,
        rgba=(0.2, 0.75, 0.35, 1.0),
        description="Auxiliary multi-robot scout sensor payload",
    ),
}


def resolve_mount(robot: str, equipment_name: str) -> tuple[MountSite, EquipmentSpec]:
    """Resolve `(MountSite, EquipmentSpec)` for attaching `equipment_name` to `robot`, validating compatibility & mass."""
    if equipment_name not in EQUIPMENT:
        raise ValueError(f"unknown equipment {equipment_name!r}; available: {sorted(EQUIPMENT)}")
    spec = EQUIPMENT[equipment_name]
    mounts = ROBOT_MOUNTS.get(robot)
    if mounts is None:
        raise ValueError(f"robot {robot!r} has no mount-point definitions; known: {sorted(ROBOT_MOUNTS)}")
    if spec.mount not in mounts:
        raise ValueError(
            f"robot {robot!r} has no {spec.mount!r} mount for {equipment_name!r} "
            f"(available mounts on {robot!r}: {sorted(mounts)})"
        )
    site = mounts[spec.mount]
    if spec.mass_g > site.max_mass_g:
        raise ValueError(
            f"equipment {equipment_name!r} ({spec.mass_g} g) exceeds {robot!r}.{site.name} limit ({site.max_mass_g} g)"
        )
    return site, spec
