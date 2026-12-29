"""The station's reference, for an arm bolted to a station. It reads where each thing is and how it sits in the jaws
from the referee's truth, which an agent never sees. Each task ends holding the arm still:
- `{kind: station, find: <thing>}`: points the wrist camera at it.
- `{kind: station, pickup: <thing>}`: down over it, close, up.
- `{kind: station, place: <thing>, tray: <region>}`: a pickup first unless it is in the hand, then over a free corner of
  the tray, down, open, and up toward the base, nearer which the hand reaches higher."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

from ..stations import TRAY_PLATE_M, TRAY_RIM_M
from .script import ScriptReference


@dataclass(frozen=True)
class Jaws:
    """An arm's hand about its hand point, pointing down: the fingertips `tips_m` below it, the palm `palm_m` above it,
    and it at least `grasp_z_m` over a thing's bottom in a grip. A thing is carried at most `carry_m` over the surface,
    where the arm reaches all of the tray. A jaw that does not move (the SO-101's) is `fixed_m` from the hand point, and
    a held thing may lean `lean_deg`. `reach_m`: how far from its base the hand points down well enough to let a thing
    stand."""

    tips_m: float
    palm_m: float
    grasp_z_m: float
    open_max_m: float
    carry_m: float
    fixed_m: float | None = None
    lean_deg: float = 0.0
    reach_m: float | None = None


class StationBlock(BaseModel):
    """One of find, pickup and place; a place names the tray too."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: str
    find: str | None = None
    pickup: str | None = None
    place: str | None = None
    tray: str | None = None

    @model_validator(mode="after")
    def _one_task(self):
        named = [k for k in ("find", "pickup", "place") if getattr(self, k) is not None]
        if self.kind != "station" or len(named) != 1:
            raise ValueError("a station reference is {kind: station} with one of find, pickup and place")
        if (self.place is None) != (self.tray is None):
            raise ValueError("a station's place names its tray, and only a place does")
        return self

    @property
    def thing(self) -> str:
        return self.find or self.pickup or self.place


def unknown_station_names(case, world) -> list[str]:
    try:
        block = StationBlock.model_validate(case.reference)
    except ValidationError as e:
        return [f"station reference {'.'.join(map(str, err['loc'])) or 'block'}: {err['msg']}" for err in e.errors()]
    missing = [] if block.thing in {o.name for o in case.objects} else [f"reference object {block.thing}"]
    if block.tray is not None and block.tray not in world.regions:
        missing.append(f"reference region {block.tray}")
    return missing


class StationReference(ScriptReference):
    LOOK_S = 3.0  # holding the camera on a found thing: the check's hold and some
    CLEAR_M = 0.015  # between the fingertips, the palm or a carried thing and a thing's top or the rims
    LIFT_M = 0.1
    BACK_M = 0.04  # the hand drawn this far toward the base as it lifts away from a put
    WIDER_M = 0.03  # the jaws open this much wider than the thing for a pick
    LET_GO_M = 0.02
    GAP_M = 0.006  # a thing put in the tray lies this far inside its rims
    IN_HAND_M = 0.015  # a thing whose bottom is this far over the surface is in the hand
    DROP_M = 0.008  # the thing's bottom over the plate when it is let go
    GRIP_S, RELEASE_S = 0.8, 0.6

    def reset(self, case, world, obs):
        from ...robots import kit_module

        block = StationBlock.model_validate(case.reference)
        self.world, self.block = world, block
        self.entity = case.robot.entity
        self.jaws: Jaws = kit_module(case.robot.name).Kit.JAWS
        self.objects = {o.name: o for o in case.objects}
        self.surface = float(case.robot.start(world)[2])
        super().reset(case, world, obs)

    def _script(self):
        b = self.block
        if b.find is not None:
            p = self.truth.pos[b.find]
            yield from self._go({"verb": "look_at", "x": float(p[0]), "y": float(p[1]), "z": float(p[2])})
            yield from self._wait(self.LOOK_S)
        elif b.pickup is not None:
            yield from self._pick(b.pickup)
        else:
            if not self._in_hand(b.place):
                yield from self._pick(b.place)
            yield from self._put(b.place, b.tray)
        yield [{"verb": "hold"}]

    def _hand(self) -> np.ndarray:
        h = self.obs["sensors"]["hand"]
        return np.array([h["x"], h["y"], h["z"], h["yaw"]])

    def _move(self, p, yaw: float, line: bool = False):
        cmd = {"verb": "move_hand_to", "x": float(p[0]), "y": float(p[1]), "z": float(p[2]), "yaw": float(yaw)}
        yield from self._go({**cmd, "line": True} if line else cmd)

    def _in_hand(self, name: str) -> bool:
        sz = self.objects[name].extent()[2]
        return float(self.truth.pos[name][2]) - sz / 2 > self.surface + self.IN_HAND_M

    def _jaws(self, name: str, p) -> tuple[float, float]:
        """The jaws' heading for a pick, across the faces nearest to square to the arm's reach, and the width there."""
        o = self.objects[name]
        sx, sy, _ = o.extent()
        base = self.truth.pos[self.entity]
        across = math.atan2(p[1] - base[1], p[0] - base[0]) + math.pi / 2
        if o.shape != "box":
            return across, sx
        rot = self.truth.extra["object_frames"][name]
        face = math.atan2(rot[1, 0], rot[0, 0])
        k = min(range(4), key=lambda k: abs(math.remainder(face + k * math.pi / 2 - across, math.tau)))
        return face + k * math.pi / 2, (sx if k % 2 == 0 else sy)

    def _pick(self, name: str):
        o, jaws = self.objects[name], self.jaws
        sz = o.extent()[2]
        p = np.asarray(self.truth.pos[name], dtype=float)
        yaw, width = self._jaws(name, p)
        opening = min(jaws.open_max_m, width + self.WIDER_M)
        yield [{"verb": "grip", "close": False, "width": opening}]
        bottom = p[2] - sz / 2
        # one jaw fixed: the opening's middle goes over the thing's
        off = 0.0 if jaws.fixed_m is None else opening / 2 - jaws.fixed_m
        g = np.array([p[0] - off * math.cos(yaw), p[1] - off * math.sin(yaw),
                      bottom + max(jaws.grasp_z_m, sz + self.CLEAR_M / 3 - jaws.palm_m)])
        yield from self._move([g[0], g[1], bottom + sz + jaws.tips_m + self.CLEAR_M], yaw)
        yield from self._move(g, yaw, line=True)
        yield [{"verb": "grip", "close": True}]
        yield from self._wait(self.GRIP_S)
        yield from self._move(g + [0, 0, self.LIFT_M], yaw, line=True)

    def _footprint(self, name: str) -> float:
        """How far the thing reaches from its middle across the tray, however it is turned, and leaning in the jaws."""
        sx, sy, sz = self.objects[name].extent()
        flat = math.hypot(sx, sy) / 2 if self.objects[name].shape == "box" else max(sx, sy) / 2
        return flat + sz / 2 * math.sin(math.radians(self.jaws.lean_deg))

    def _in_tray(self, region, name: str) -> list[str]:
        return [o for o in self.objects if o != name and o in self.truth.pos and region.contains(self.truth.pos[o])]

    def _height(self, name: str, sign: int) -> float:
        """The height of the thing's highest point (`sign` 1) or its lowest (-1), as it is turned."""
        half = np.asarray(self.objects[name].extent(), float) / 2
        return float(self.truth.pos[name][2]) + sign * float(np.abs(self.truth.extra["object_frames"][name][2]) @ half)

    def _free_spot(self, region, name: str) -> np.ndarray:
        """The tray's corner farthest from what lies there, or in an empty tray from the base: the hand drawn back then
        passes over the rest of it."""
        inset = self._footprint(name) + TRAY_RIM_M[0] + self.GAP_M
        lo, hi = np.asarray(region.min[:2], float) + inset, np.asarray(region.max[:2], float) - inset
        corners = [np.array([x, y]) for x in (lo[0], hi[0]) for y in (lo[1], hi[1])]
        base = np.asarray(self.truth.pos[self.entity][:2], float)
        if self.jaws.reach_m is not None:
            reached = [c for c in corners if float(np.linalg.norm(c - base)) <= self.jaws.reach_m]
            corners = reached or [min(corners, key=lambda c: float(np.linalg.norm(c - base)))]
        others = [np.asarray(self.truth.pos[o][:2], float) for o in self._in_tray(region, name)]
        if not others:
            return max(corners, key=lambda c: float(np.linalg.norm(c - base)))
        return max(corners, key=lambda c: (round(min(float(np.linalg.norm(c - o)) for o in others), 3),
                                           -float(np.linalg.norm(c - base))))

    def _put(self, name: str, tray: str):
        sx, sy, sz = self.objects[name].extent()
        region = self.world.region(tray)
        c = self._free_spot(region, name)
        hand = self._hand()
        below = hand[2] - float(self.truth.pos[name][2]) + sz / 2  # the hand point over the thing's bottom
        low = hand[2] - self._height(name, -1)  # and over its lowest point
        # the jaws turned across the arm's reach over the tray: the wrist may not turn as far as the pick's heading
        base = self.truth.pos[self.entity]
        yaw = math.atan2(c[1] - base[1], c[0] - base[0]) + math.pi / 2
        turn = yaw - hand[3]
        off = hand[:2] - np.asarray(self.truth.pos[name][:2], float)  # the hand point from the thing's middle
        held = np.array([math.cos(turn) * off[0] - math.sin(turn) * off[1],
                         math.sin(turn) * off[0] + math.cos(turn) * off[1]])
        z = self.surface + TRAY_PLATE_M + self.DROP_M + below
        # its lowest point clear of the rims and of what lies in the tray
        top = max([self.surface + TRAY_RIM_M[1]] + [self._height(o, 1) for o in self._in_tray(region, name)])
        top += self.CLEAR_M + low
        over = max(top, min(hand[2], self.surface + self.jaws.carry_m))
        yield from self._move([c[0] + held[0], c[1] + held[1], over], yaw)
        yield from self._move([c[0] + held[0], c[1] + held[1], z], yaw, line=True)
        yield [{"verb": "grip", "close": False, "width": min(self.jaws.open_max_m, max(sx, sy) + self.LET_GO_M)}]
        yield from self._wait(self.RELEASE_S)
        hand = self._hand()
        back = np.asarray(base[:2], float) - hand[:2]
        back *= self.BACK_M / max(float(np.linalg.norm(back)), 1e-6)
        clear = self.surface + TRAY_PLATE_M + sz + self.jaws.tips_m + self.CLEAR_M
        yield from self._move([hand[0] + back[0], hand[1] + back[1], max(clear, hand[2])], hand[3], line=True)
