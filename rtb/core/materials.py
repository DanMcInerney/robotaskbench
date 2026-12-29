"""Every material RTB knows, from materials.yaml: what it is to whatever touches it, and how it looks. Friction belongs
to two materials, not one: smooth steel slips between 3D-printed jaws and holds between rubber ones."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from . import yamlfile

_DATA = yamlfile.load(Path(__file__).with_name("materials.yaml"))
TEXTURES: dict[str, list[float]] = _DATA["textures"]


@dataclass(frozen=True)
class Contact:
    """What touches: its friction against a plain surface, how long a contact takes to give, and a plain look."""

    mu: float
    torsion: float
    roll: float
    soft_s: float
    roughness: float
    metallic: float


@dataclass(frozen=True)
class Material:
    touch: str  # a name of `CONTACTS`
    colour: tuple[float, ...] = (1.0, 1.0, 1.0)  # a texture's tint
    tinted: bool = False  # what it is put on gives its colour
    texture: str | None = None  # Poly Haven's id
    tile_m: float = 1.6
    roughness: float = 0.55
    metallic: float = 0.0
    emission: float = 0.0
    laser: tuple[float, float] | None = None  # shine and albedo


CONTACTS = {name: Contact(**row) for name, row in _DATA["contacts"].items()}
MATERIALS = {name: Material(**{k: tuple(v) if isinstance(v, list) else v for k, v in row.items()}) for name, row in _DATA["materials"].items()}
_PAIRS = {frozenset((a, b)): friction for a, row in _DATA["pairs"].items() for b, friction in row.items()}


def material(name: str) -> Material:
    """By its name in materials.yaml, a plain contact's name, or a paint's colour, "rgb:0.6,0.1,0.05"."""
    if name.startswith("rgb:"):
        return Material("concrete_asphalt", tuple(float(v) for v in name[4:].split(",")), roughness=0.45)
    if name in MATERIALS:
        return MATERIALS[name]
    if name in CONTACTS:
        return Material(name, tinted=True, roughness=CONTACTS[name].roughness, metallic=CONTACTS[name].metallic)
    raise ValueError(f"no material {name!r}: one of {', '.join(sorted({*MATERIALS, *CONTACTS}))}, or rgb:r,g,b")


def touch(name: str | None, default: str) -> str:
    return material(name).touch if name else default


@dataclass(frozen=True)
class ContactParams:
    """MuJoCo's settings for two materials that touch: sliding, spinning and rolling friction, and how they give."""

    mu_slide: float
    mu_torsion: float
    mu_roll: float
    solref: tuple[float, float]
    solimp: tuple[float, float, float, float, float]

    @property
    def friction(self) -> list[float]:
        return [self.mu_slide, self.mu_slide, self.mu_torsion, self.mu_roll, self.mu_roll]


@lru_cache(maxsize=None)
def contact_pair(a: str, b: str) -> ContactParams:
    a, b = material(a).touch, material(b).touch
    one, two = CONTACTS[a], CONTACTS[b]
    slide, spin, roll = _PAIRS.get(frozenset((a, b))) or (math.sqrt(getattr(one, k) * getattr(two, k)) for k in ("mu", "torsion", "roll"))
    soft = max(one.soft_s, two.soft_s)  # the softer of the two gives
    return ContactParams(round(slide, 4), round(spin, 5), round(roll, 5), (round(soft, 4), 1.0),
                         (0.88, 0.95, 0.002, 0.5, 2.0) if soft >= 0.015 else (0.90, 0.95, 0.001, 0.5, 2.0))


def rolling_resistance(wheel: str, ground: str) -> float:
    """A wheel's drag, as a share of the weight on it."""
    row = _DATA["rolling"].get(material(wheel).touch, {})
    return row.get(material(ground).touch, 0.02)



GIVEN = 2  # the `priority` of a shape whose friction the case gives as a number, which then holds against anything
_NAMES = [None, *CONTACTS]


def made_of(geom, name: str) -> None:
    """Say what a shape (an `MjsGeom`) is made of. The model keeps it, for rtb/mujoco/friction.py."""
    of = material(name).touch
    geom.userdata = [_NAMES.index(of)]
    if geom.priority < GIVEN:
        geom.friction = [CONTACTS[of].mu, CONTACTS[of].torsion, CONTACTS[of].roll]


def of_what(userdata) -> str | None:
    """What `made_of` said of the shape with this `userdata`."""
    return _NAMES[int(userdata[0])] if len(userdata) else None
