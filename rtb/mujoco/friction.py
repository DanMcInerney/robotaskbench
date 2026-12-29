"""Friction between the things that touch. MuJoCo takes the greater of two shapes' frictions, but friction belongs to
both materials together (rtb/core/materials.yaml): a steel spoon slips in 3D-printed jaws and holds in rubber ones. So a
shape says what it is of (`made_of`), and `pair_up` gives MuJoCo a pair for each two that a task turns on. `Underfoot`
keeps the pairs with the floor right as things cross from tile to rug."""

from __future__ import annotations

import re

import mujoco
import numpy as np

from ..core.ground import Ground
from ..core.materials import GIVEN, contact_pair, made_of, of_what, touch
from .robots.base import Robot

GROUND = re.compile(r"floor|place/(ramp|stairs|hfield)/.*|place/[^/]+/(raised_floor|top)")  # what can be stood on (rtb/places/compiler.py)
NEAR_M = 0.5  # as far from where a loose thing may start as it is paired with the furniture around it

# How much of a slip a holding contact takes back in one step. With the contact's own softness (`solref`) a held thing
# creeps whatever its friction. Near 2 nothing creeps, and past it nothing is stable. Only for what grips or carries: it
# lifts a thing that does slide.
HOLD = 1.4


def pair_up(spec: mujoco.MjSpec, robots: dict[str, Robot], starts: dict[str, list[tuple[float, float]]]) -> None:
    """The pairs of a whole scene. `robots`: by entity, each attached under its own name. `starts`: where each of the
    case's objects may start. All seeds share one compiled model, so the pairs can't follow from one seed's start."""
    hands, feet, loose, carriers, ground, furniture = ([] for _ in range(6))
    for geom in spec.geoms:
        if not (geom.contype or geom.conaffinity):
            continue
        owner, part = (parts := geom.parent.name.split("/"))[0], parts[-1]
        if robot := robots.get(owner):
            if part in robot.hands or part in robot.feet and geom.condim > 1:  # MuJoCo's own skids and casters have no friction
                made_of(geom, robot.hand_material if part in robot.hands else robot.foot_material)
                geom.name = geom.name or f"{geom.parent.name}/touch_{len(hands) + len(feet)}"
                (hands if part in robot.hands else feet).append(geom)
        elif of_what(geom.userdata):
            still = ground if GROUND.fullmatch(geom.name) else furniture
            {"object": loose, "prop": loose, "articulated": carriers}.get(owner, still).append(geom)

    def pair(a, b, *, condim: int = 6, hold: bool = False) -> None:
        if a.parent.name == b.parent.name or not (a.contype & b.conaffinity or b.contype & a.conaffinity):
            return
        of = contact_pair(of_what(a.userdata), of_what(b.userdata))
        slide = next((g.friction[0] for g in (a, b) if g.priority >= GIVEN), of.mu_slide)
        made = spec.add_pair(geomname1=a.name, geomname2=b.name, condim=condim, solref=of.solref, solimp=of.solimp,
                             friction=[slide, slide, *of.friction[2:]])
        if hold:
            made.solreffriction = [-1.0, -HOLD / spec.option.timestep]

    for hand in hands:
        for held in (*loose, *carriers):
            pair(hand, held, hold=True)
    for i, thing in enumerate(loose):
        for other in (*ground, *loose[i + 1:], *(f for f in furniture if _near(starts, thing, f))):
            pair(thing, other)
        for carrier in carriers:
            pair(thing, carrier, hold=True)
    for foot in feet:  # with its own `condim`: friction against spinning and rolling makes a wheel's into slip and hops
        for floor in ground:
            pair(foot, floor, condim=foot.condim)


def _near(starts: dict[str, list[tuple[float, float]]], thing, piece) -> bool:
    turned = np.zeros(3)
    mujoco.mju_rotVecQuat(turned, piece.pos, piece.parent.quat)
    kind, name = thing.parent.name.split("/")[:2]
    from_ = starts[name] if kind == "object" else [thing.parent.pos[:2]]  # a world's own thing starts in one place
    away = np.abs(np.asarray(from_) - (piece.parent.pos + turned)[:2])
    return bool((away < NEAR_M + np.max(np.nan_to_num(piece.size))).all(axis=1).any())


class Underfoot:
    """What the floor is of, place by place. MuJoCo has one plane, `floor`, so `sync` changes the pairs of whatever has
    moved onto another covering. `scale`: the whole world's grip."""

    MOVED_M = 0.005

    def __init__(self, model: mujoco.MjModel, place: dict | None, scale: float = 1.0):
        self.ground, self.scale = Ground(place), scale
        bare, *laid = self.ground.coverings
        bare = touch(bare.material, "concrete_asphalt")
        self.coverings = [bare, *(touch(c.material, bare) for c in laid)]
        self._pairs: dict[int, list] = {}  # by body: each of its pairs with the floor, and that pair's settings on every covering
        floor = model.geom("floor").id
        for i, two in enumerate(zip(model.pair_geom1.tolist(), model.pair_geom2.tolist()) if len(set(self.coverings)) > 1 else ()):
            if floor in two:
                other = sum(two) - floor
                on = [contact_pair(of_what(model.geom_user[other]), c) for c in self.coverings]
                self._pairs.setdefault(int(model.geom_bodyid[other]), []).append(
                    (i, other, [([p.mu_slide * scale] * 2 + list(p.friction[2:]), p.solref) for p in on]))
        self._bodies = np.array([*self._pairs], int)
        self._at, self._on = np.full((len(self._bodies), 2), np.inf), np.full(len(self._bodies), -1)

    def made_of(self, x: float, y: float) -> str:
        return self.coverings[self.ground.at(x, y)]

    def sync(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        at = data.xpos[self._bodies, :2]
        if not len(at) or np.abs(at - self._at).max() < self.MOVED_M:
            return
        self._at, on = at, self.ground.at(*at.T)
        for k in np.nonzero(on != self._on)[0]:
            for i, other, settings in self._pairs[int(self._bodies[k])]:
                if model.geom_priority[other] < GIVEN:
                    model.pair_friction[i], model.pair_solref[i] = settings[on[k]]
        self._on = on
