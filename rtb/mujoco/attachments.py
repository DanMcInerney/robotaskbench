"""Attachments: rigid things a kit carries, each an entity of its own.

A case turns them on with the robot option `attach`, a list of the names its kit offers (`KitAdapter.ATTACHMENTS`):
`options: {attach: [balloon, needle]}`. At build each becomes a rigid child body of the part of the kit it is fixed to
(`Attachment.on`), with no joint, its mass and its look, under the robot's prefix: on side `a`, the body and the entity
`a/balloon` (a lone solver's `robot/balloon`). What holds it on (a balloon's stalk, a needle's mast) is the robot's own:
those geoms (`mount`) go in a rigid child body `<name>_mount` of the same part, under the robot's prefix and so among its
bodies, and only the thing itself is the attachment's entity: a needle that meets the other's stalk has not met its
balloon.

The body's origin is the attachment's point (`at`: a balloon's centre, a needle's tip), which the truth reports as the
entity's position. Every geom collides with everything, walls and furniture too (a robot minds its tail: the plan's
E7). No shipped case gives `attach`, so no shipped pair carries one.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np


@dataclass(frozen=True)
class Part:
    """One geom: a sphere at `a` of radius `r`, or a capsule from `a` to `b` of radius `r`; `a` and `b` in the frame of
    the body it goes on (a mount's: the part the attachment is fixed to; the attachment's own: its point)."""

    a: tuple[float, float, float]
    r: float
    mass_g: float
    rgba: tuple[float, float, float, float]
    b: tuple[float, float, float] | None = None

    def add(self, body: mujoco.MjsBody, name: str, offset=(0.0, 0.0, 0.0)) -> None:
        o = np.asarray(offset, float)
        common = {"name": name, "mass": self.mass_g / 1e3, "rgba": list(self.rgba)}
        if self.b is None:
            body.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, pos=list(np.asarray(self.a) + o), size=[self.r, 0, 0],
                          **common)
        else:
            body.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[self.r, 0, 0],
                          fromto=[*(np.asarray(self.a) + o), *(np.asarray(self.b) + o)], **common)


@dataclass(frozen=True)
class Attachment:
    """A thing fixed to the kit's body `on` (its unprefixed name) with its point at `at` in that body's frame: its own
    `parts` (in its point's frame), and the `mount` that holds it on (in `on`'s frame, the robot's own). `radius` is its
    footprint for the referee's gaps."""

    on: str
    at: tuple[float, float, float]
    parts: tuple[Part, ...]
    mount: tuple[Part, ...] = ()
    radius: float = 0.0

    @property
    def mass_g(self) -> float:
        return sum(p.mass_g for p in (*self.parts, *self.mount))


BALLOON_D, BALLOON_G = 0.18, 3.0  # the duel's balloon: about 18 cm and 3 g
STALK_R, STALK_G = 0.003, 2.0  # its stalk, a rod, the robot's own (the Microduck's probe's: duck_balloon.py)
NEEDLE_M, NEEDLE_R, NEEDLE_G = 0.05, 0.0006, 1.0  # a sewing needle, a thin 5 cm capsule
MAST_R, MAST_G = 0.002, 2.0  # the mast and boom holding the needle at the balloon's height, the robot's own
RED, WHITE, STEEL = (0.9, 0.1, 0.1, 1.0), (0.9, 0.9, 0.9, 1.0), (0.7, 0.7, 0.75, 1.0)


def duel_kit(on: str, stalk_from, balloon_at, mast_from, needle_tip) -> dict[str, Attachment]:
    """The balloon duel's two attachments on a kit's body `on` (its frame, in metres): a balloon on a stalk from
    `stalk_from` to just under its centre `balloon_at`, and a needle pointing forward (+x) with its tip at `needle_tip`,
    held by a mast up from `mast_from` to the needle's height and a boom forward to the needle's back. 8 g in all, the
    mass the Microduck was probed with."""
    r = BALLOON_D / 2
    centre, tip = np.asarray(balloon_at, float), np.asarray(needle_tip, float)
    head = np.array([mast_from[0], mast_from[1], tip[2]])
    back = tip - [NEEDLE_M, 0.0, 0.0]
    balloon = Attachment(on, tuple(centre), (Part((0.0, 0.0, 0.0), r, BALLOON_G, RED),),
                         mount=(Part(tuple(stalk_from), STALK_R, STALK_G, WHITE, tuple(centre - [0.0, 0.0, r])),),
                         radius=r)
    needle = Attachment(on, tuple(tip), (Part((-NEEDLE_M, 0.0, 0.0), NEEDLE_R, NEEDLE_G, STEEL, (0.0, 0.0, 0.0)),),
                        mount=(Part(tuple(mast_from), MAST_R, MAST_G * 0.8, WHITE, tuple(head)),
                               Part(tuple(head), MAST_R, MAST_G * 0.2, WHITE, tuple(back))))
    return {"balloon": balloon, "needle": needle}


def chosen(offered: dict[str, Attachment], option, kit: str) -> list[str]:
    """The attachments a robot option `attach` asks for, checked against what the kit offers: a list of its names, each
    once. None or absent: none."""
    if option is None:
        return []
    if not isinstance(option, list) or not all(isinstance(n, str) for n in option):
        raise ValueError(f"{kit}: option attach is a list of attachment names, got {option!r}")
    if len(set(option)) != len(option):
        raise ValueError(f"{kit}: option attach names an attachment twice: {option}")
    unknown = [n for n in option if n not in offered]
    if unknown:
        raise ValueError(f"{kit}: no attachment {unknown}; it offers {sorted(offered) or 'none'}")
    return list(option)


def fit(child: mujoco.MjSpec, offered: dict[str, Attachment], names: list[str]) -> mujoco.MjSpec:
    """Add each named attachment to the kit's spec `child`, before it is attached into the scene: its body (named as
    the attachment, so `<prefix><name>` once attached) and its mount's geoms on the part it is fixed to."""
    for name in names:
        att = offered[name]
        parent = child.body(att.on)
        if parent is None:
            raise ValueError(f"attachment {name}: the kit has no body {att.on!r}")
        if att.mount:  # a body of its own, so its mass counts where the part it is fixed to gives its inertia outright
            mount = parent.add_body(name=f"{name}_mount", pos=[0.0, 0.0, 0.0])
            for i, part in enumerate(att.mount):
                part.add(mount, f"{name}_mount{i}")
        body = parent.add_body(name=name, pos=list(att.at))
        for i, part in enumerate(att.parts):
            part.add(body, f"{name}{i}")
    return child
