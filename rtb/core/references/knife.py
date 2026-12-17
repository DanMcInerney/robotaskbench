"""The knife hunt reference (`kind: knife`): a side of a match that picks up a knife and stabs the other side's
balloon with it.

`KnifeReference` is the fetch reference's pick and drive (arm.py) on one side's robot, then a hunt (unlike the needle
duel's, hunt.py, it carries its weapon in its jaws): it reads from the truth where the other side's balloon is and
which way that robot faces, comes at it from behind (the balloon rides on its back), turns the blade forward and stabs
along a straight line. It reads the case's `reference` block and the
referee's truth, which a real agent never sees.
"""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, ValidationError

from ..checks import holds
from .arm import FetchReference


class KnifeBlock(BaseModel):
    """A knife hunt `reference` block. `knives` gives, for each knife it may take, the `via` and `face` of its pick as a
    fetch step gives them (a spot and a heading in degrees, or one of each per spot of a knife whose spot the seed
    picks). The rest is the robot's geometry: `stand_m` (its centre behind the knife's handle, facing it), `carry_fwd`
    and `carry_z` (the hand, fingers down, while it drives with the knife hanging from the jaws), and for the stab the
    hand's height over the balloon's centre (`stab_dz`), how far behind the balloon's centre it stands (`behind_m`),
    and the hand point's ready and strike distances ahead of its centre (`ready_m`, `strike_m`), with the fingers, and
    the blade, turned forward."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["knife"]
    knives: dict[str, dict[str, Any]]
    grasp_z_m: float = 0.0245  # the hand point above the handle's bottom at the grasp (the fetch reference's)
    jaw_offset_m: float = 0.0325
    lift_m: float = 0.1
    stand_m: float = 0.3
    carry_fwd: float = 0.26
    carry_z: float = 0.25
    stab_dz: float = 0.02
    behind_m: float = 0.64
    ready_m: float = 0.35
    strike_m: float = 0.5
    timeout_s: float = 6.0


def unknown_knife_names(case, world) -> list[str]:
    """What a knife hunt block names that the case or the world lacks: a key it does not take, a knife that is no knife of
    the case, a via spot the world lacks, and a via or face by spot that misses one of its knife's spots."""
    try:
        ref = KnifeBlock.model_validate(case.reference)
    except ValidationError as e:
        return [f"knife reference {'.'.join(map(str, err['loc'])) or 'block'}: {err['msg']}" for err in e.errors()]
    missing = []
    knives = {o.name: o for o in case.objects if o.shape == "knife"}
    for name, step in ref.knives.items():
        if name not in knives:
            missing.append(f"reference knife {name}")
            continue
        for k in ("via", "face"):
            if k not in step:
                missing.append(f"reference {k} for {name}")
            elif isinstance(step[k], dict):
                spots = knives[name].spots()
                missing += [f"reference {k} key {s}, not a spot of {name}" for s in step[k] if s not in spots]
                missing += [f"reference {k} for {name} at {s}" for s in spots if s not in step[k]]
        via = step.get("via")
        missing += [f"reference spot {s}" for s in (via.values() if isinstance(via, dict) else [via])
                    if s is not None and s not in world.spots]
    return missing


class KnifeReference(FetchReference):
    """Drives one side (`entity`): to the knife it can reach before the other side can (the least of its own way there
    less the other's, so two references go for different knives), picks it up, carries it hanging from the jaws, and
    hunts. A hunt: along the map to the spot nearest a point `behind_m` behind the other's balloon along the way that
    robot faces, to there with the blade turned forward and level with the balloon, and a straight-line stab from
    `ready_m` to `strike_m` ahead. A stab the match outlives (a miss, or the other side moved) draws the hand back and
    hunts again, until the match ends."""

    WAIT_S = 1.0  # while the other side holds every knife, it looks again this often
    CLEAR_OF_M = 0.6  # a spot this near the other robot's centre is its, not a way to its back (`_spot_near`)

    def __init__(self, entity: str = "robot"):
        self.me = entity

    def reset(self, case, world, obs):
        if case.reference.get("kind") != "knife":
            raise ValueError(f"KnifeReference cannot run reference kind {case.reference.get('kind')!r}")
        ref = KnifeBlock.model_validate(case.reference)
        self.ref = ref
        self.lift_m, self.jaw, self.grasp_z = ref.lift_m, ref.jaw_offset_m, ref.grasp_z_m
        self.timeout_s, self.set_down = ref.timeout_s, False
        self.world, self.objects = world, {o.name: o for o in case.objects}
        self.obs, self.truth = obs, None
        self.wait = None
        self.STAND_M, self.CARRY_FWD, self.CARRY_Z, self.RAISE_M = ref.stand_m, ref.carry_fwd, ref.carry_z, 0.0
        self.other = next(r.entity for r in case.robots if r.role == "solver" and r.entity != self.me)
        self.at = None
        self.script = self._hunt()

    def _pose(self) -> tuple[np.ndarray, float]:
        return self.truth.pos[self.me][:2].copy(), float(self.obs["pose"][3])

    def _ended(self) -> bool:
        return False  # the hunt is its one script, and never runs out: no fetch's states

    def _free(self, knife: str) -> bool:
        """Whether the knife is still to be had: the other side is not holding it (`checks.holds`)."""
        return not holds(self.truth, self.other, knife)

    def _knife(self) -> str | None:
        """Of the knives still to be had, the one it gets to soonest against the other side: its own way there less the
        other's. None while the other holds every one."""
        mine, theirs = self.truth.pos[self.me], self.truth.pos[self.other]
        free = [k for k in self.ref.knives if self._free(k)]
        return min(free, key=lambda k: (self.world.travel_m(mine, self.truth.pos[k])
                                        - self.world.travel_m(theirs, self.truth.pos[k]), k), default=None)

    def _hunt(self):
        while True:  # to a knife; one the other side takes first is given up for another, on arriving
            knife = self._knife()
            if knife is None:
                yield ("sleep", self.WAIT_S)
                continue
            step = self._at_spot({"pick": knife, **self.ref.knives[knife]}, knife)
            yield from self._approach(self.truth.pos[knife][:2], step)
            if self._free(knife):
                break
            yield from self._back_out()
        yield from self._grasp_knife(knife)
        yield from self._stow(self.CARRY_Z)
        yield from self._back_out()
        while True:
            yield from self._strike()

    def _grasp_knife(self, name: str):
        """Open over the handle, come straight down beside it with the fixed jaw 4 mm off it, close and lift: the fetch
        reference's grasp of a round thing, at the handle's bottom (the knife's position) plus `grasp_z`."""
        handle_d, handle_l, _ = self.objects[name].size
        p = self.truth.pos[name].copy()
        yield ("cmd", {"verb": "grip", "close": False})
        yield self._move(p + [0, 0, handle_l + 0.035])
        yield ("arrive", None)
        hy = self._hand()[3]
        off = self.jaw - self.CLEAR_M - handle_d / 2
        g = p + [off * math.cos(hy), off * math.sin(hy), self.grasp_z]
        yield self._move(g + [0, 0, handle_l - self.grasp_z + 0.035], hy)
        yield ("arrive", None)
        yield self._move(g, hy)
        yield ("arrive", None)
        yield ("cmd", {"verb": "grip", "close": True})
        yield ("sleep", self.GRIP_S)
        yield self._move(g + [0, 0, self.lift_m], hy)
        yield ("arrive", None)

    def _strike(self):
        """One go at the other's balloon: behind it, the blade forward, the stab, and the hand drawn back."""
        balloon = self.truth.pos[f"{self.other}/balloon"]
        yaw = float(self.truth.robot(self.other, "yaw", 0.0))
        h = np.array([math.cos(yaw), math.sin(yaw)])
        stand = balloon[:2] - self.ref.behind_m * h
        z = float(balloon[2]) + self.ref.stab_dz
        before = stand - self.APPROACH_M * h
        yield from self._along(self._spot_near(before))
        yield ("cmd", {"verb": "move_to_point", "x": float(before[0]), "y": float(before[1]), "yaw": yaw})
        yield ("arrive", self.DRIVE_S)
        yield self._forward(self.ref.ready_m, z)
        yield ("arrive", None)
        yield ("cmd", {"verb": "move_to_point", "x": float(stand[0]), "y": float(stand[1]), "yaw": yaw})
        yield ("arrive", self.DRIVE_S)
        yield self._forward(self.ref.strike_m, z, line=True)
        yield ("arrive", None)
        yield self._forward(self.ref.ready_m, z, line=True)
        yield ("arrive", None)
        yield from self._back_out()
        yield from self._stow(self.CARRY_Z)

    def _spot_near(self, p: np.ndarray) -> str:
        """The floor spot nearest p (`WorldMap.nearest_spot`'s) that the other robot is not on (`CLEAR_OF_M` from its
        centre): the spot nearest a point behind it is often the one it stands at, and driving there drives into it."""
        them = self.truth.pos[self.other][:2]
        free = [n for n, v in self.world.spots.items() if v[2] == 0.0 and n not in self.world.walkway_spots
                and math.dist(v[:2], them) > self.CLEAR_OF_M]
        return min(free, key=lambda n: (math.dist(self.world.spots[n][:2], p), n))

    def _forward(self, ahead_m: float, z: float, line: bool = False) -> tuple:
        """The hand point `ahead_m` ahead of the robot's centre at height z, the fingers turned forward."""
        here, yaw = self._pose()
        p = here + ahead_m * np.array([math.cos(yaw), math.sin(yaw)])
        cmd = {"verb": "move_hand_to", "x": float(p[0]), "y": float(p[1]), "z": float(z), "tilt": 90.0}
        return ("cmd", {**cmd, "line": True} if line else cmd)
