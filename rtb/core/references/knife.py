"""The knife hunt reference: a side of a match that picks up a knife as the fetch reference does, comes from behind, and
stabs the other side's balloon along a straight line. It reads the referee's truth, which an agent never sees."""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, ValidationError

from ..checks import holds
from .arm import FetchReference
from .script import ScriptReference


class KnifeBlock(BaseModel):
    """`knives`: each knife's `via` and `face`, as in a fetch step. `stand_m`: the robot's centre behind the handle.
    `carry_fwd`, `carry_z`: the hand while it drives, the knife hanging. For the stab: the hand `stab_dz` over the
    balloon's centre, the robot `behind_m` behind it, and the hand `ready_m`, then `strike_m`, ahead of the robot."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["knife"]
    knives: dict[str, dict[str, Any]]
    grasp_z_m: float = 0.05  # the hand point above the handle's bottom: lower, the open jaw's root meets a 7 cm handle's top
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
    """Drives one side: picks up the knife it reaches soonest against the other side, and stabs until the match ends."""

    WAIT_S = 1.0  # between looks while the other side holds every knife
    CLEAR_OF_M = 0.6  # a spot this near the other robot's centre is the other's

    def __init__(self, entity: str = "robot"):
        self.me = entity

    def reset(self, case, world, obs):
        if case.reference.get("kind") != "knife":
            raise ValueError(f"KnifeReference cannot run reference kind {case.reference.get('kind')!r}")
        ref = KnifeBlock.model_validate(case.reference)
        self.ref = ref
        self.lift_m, self.jaw, self.grasp_z = ref.lift_m, ref.jaw_offset_m, ref.grasp_z_m
        self.timeout_s = ref.timeout_s
        self.world, self.objects = world, {o.name: o for o in case.objects}
        self.STAND_M, self.CARRY_FWD, self.CARRY_Z, self.RAISE_M = ref.stand_m, ref.carry_fwd, ref.carry_z, 0.0
        self.other = next(r.entity for r in case.robots if r.role == "solver" and r.entity != self.me)
        self.at = None
        ScriptReference.reset(self, case, world, obs)

    def _pose(self) -> tuple[np.ndarray, float]:
        return self.truth.pos[self.me][:2].copy(), float(self.obs["pose"][3])

    def _free(self, knife: str) -> bool:
        return not holds(self.truth, self.other, knife)

    def _knife(self) -> str | None:
        """The free knife with the least of its own way less the other's, so that two references go for different
        ones."""
        mine, theirs = self.truth.pos[self.me], self.truth.pos[self.other]
        free = [k for k in self.ref.knives if self._free(k)]
        return min(free, key=lambda k: (self.world.travel_m(mine, self.truth.pos[k])
                                        - self.world.travel_m(theirs, self.truth.pos[k]), k), default=None)

    def _script(self):
        while True:  # a knife the other side takes first is given up on arriving
            knife = self._knife()
            if knife is None:
                yield from self._wait(self.WAIT_S)
                continue
            step = self._at_spot({"pick": knife, **self.ref.knives[knife]}, knife)
            at = self.truth.pos[knife][:2]
            yield from self._along(step["via"])
            self.at = step["via"]
            yield from self._in(at, step)
            if self._free(knife):
                break
            yield from self._back_out()
        yield from self._grasp_knife(knife)
        yield from self._stow(self.CARRY_Z)
        yield from self._back_out()
        while True:
            yield from self._strike()

    def _grasp_knife(self, name: str):
        """A grasp on the handle: the knife's position is the handle's bottom."""
        handle_d, handle_l, _ = self.objects[name].size
        p = self.truth.pos[name].copy()
        yield from self._grip(False)
        yield from self._move(p + [0, 0, handle_l + 0.035])
        hy = self._hand()[3]
        off = self.jaw - self.CLEAR_M - handle_d / 2
        g = p + [off * math.cos(hy), off * math.sin(hy), self.grasp_z]
        yield from self._move(g + [0, 0, handle_l - self.grasp_z + 0.035], hy)
        yield from self._move(g, hy)
        yield from self._grip(True, self.GRIP_S)
        yield from self._move(g + [0, 0, self.lift_m], hy)

    def _strike(self):
        balloon = self.truth.pos[f"{self.other}/balloon"]
        yaw = float(self.truth.robot(self.other, "yaw", 0.0))
        h = np.array([math.cos(yaw), math.sin(yaw)])
        stand = balloon[:2] - self.ref.behind_m * h
        z = float(balloon[2]) + self.ref.stab_dz
        before = stand - self.APPROACH_M * h
        yield from self._along(self._spot_near(before))
        yield from self._go({"verb": "move_to_point", "x": float(before[0]), "y": float(before[1]), "yaw": yaw}, self.DRIVE_S)
        yield from self._forward(self.ref.ready_m, z)
        yield from self._go({"verb": "move_to_point", "x": float(stand[0]), "y": float(stand[1]), "yaw": yaw}, self.DRIVE_S)
        yield from self._forward(self.ref.strike_m, z, line=True)
        yield from self._forward(self.ref.ready_m, z, line=True)
        yield from self._back_out()
        yield from self._stow(self.CARRY_Z)

    def _spot_near(self, p: np.ndarray) -> str:
        """The floor spot nearest p that the other robot does not stand at."""
        them = self.truth.pos[self.other][:2]
        free = [n for n, v in self.world.spots.items() if v[2] == 0.0 and n not in self.world.walkway_spots
                and math.dist(v[:2], them) > self.CLEAR_OF_M]
        return min(free, key=lambda n: (math.dist(self.world.spots[n][:2], p), n))

    def _forward(self, ahead_m: float, z: float, line: bool = False):
        here, yaw = self._pose()
        p = here + ahead_m * np.array([math.cos(yaw), math.sin(yaw)])
        cmd = {"verb": "move_hand_to", "x": float(p[0]), "y": float(p[1]), "z": float(z), "tilt": 90.0}
        yield from self._go({**cmd, "line": True} if line else cmd)
