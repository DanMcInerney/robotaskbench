"""The station's reference: a scripted, privileged reference for an arm bolted to a station (rtb/core/stations.py),
one task at a time (rtb/core/station_blocks.py's blocks), by RTB's arm verbs, which the kit's pilot carries through
the robot's own commands: `look_at`, `move_hand_to`, `grip`. It reads the case's `reference` block and the referee's
truth (where each thing is and how it is turned, where it sits in the jaws), which a real agent never sees.

- `{kind: station, find: <thing>}`: the wrist camera pointed at the thing from where the truth has it, and held there;
- `{kind: station, pickup: <thing>}`: open the jaws a little wider than the thing; the hand above it, fingers down,
  the fingertips `CLEAR_M` over its top, the jaws across a pair of a box's faces (the pair needing the least turn of
  the wrist) or across a round thing, their opening's middle over the thing's (one jaw fixed: `Jaws.fixed_m`); straight
  down until the hand point is the arm's `grasp_z_m` over the thing's bottom (the fingertips, `tips_m` below it, just
  over the surface), or higher for a tall thing, so the palm keeps clear of its top; close; straight up `LIFT_M`;
- `{kind: station, place: <thing>, tray: <region>}`: a pickup first unless the thing is in the hand (its bottom more
  than `IN_HAND_M` over the surface); the hand over a free corner of the tray that the arm reaches (`_free_spot`), as
  high as it was but at most the arm's `carry_m` over the surface, and with the thing's lowest point, as it leans in the
  jaws, at least `CLEAR_M` over the rims and over what lies in the tray already; the jaws turned across the arm's reach
  there (a wrist turned for a pick on one side of the arm may not reach the other side so turned); straight down until
  the thing's bottom is `DROP_M` over the tray's plate, allowing for where it sits in the jaws; open `LET_GO_M` wider
  than the thing; up until the fingertips are `CLEAR_M` over the thing's top, drawn `BACK_M` toward the base on the way
  (the hand reaches higher nearer the base, pointing down).
Each ends holding the arm still. A wait for the pilot's `arrived` gives up after `TIMEOUT_S` and goes on, as the
fetch reference's does (rtb/core/references/arm.py, whose waits these are). Each arm's hand is its kit's (`Jaws`, the
kit's `JAWS`): the reBot B601-DM's two fingers and the SO-101's moving jaw on a fixed one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

from ..agents import Agent
from ..stations import TRAY_PLATE_M, TRAY_RIM_M
from .arm import _WAITS, Arrive, Sleep


@dataclass(frozen=True)
class Jaws:
    """An arm's hand about its hand point, pointing down, as the reference works it (its kit's `JAWS`): the fingertips
    `tips_m` below the hand point and the palm `palm_m` above it; the hand point at least `grasp_z_m` over a thing's
    bottom in a grip, the fingertips just over the surface; the jaws `open_max_m` apart all the way open; a carried
    thing at most `carry_m` over the surface, where the arm reaches over all of the tray; for jaws of which one does
    not move, that one `fixed_m` from the hand point along their axis, the moving one on the side the hand's heading
    points to (the SO-101's; None for two that close together, as the B601's do); how far a thing they hold may lean
    in them from the hand's axis, `lean_deg` (the SO-101's moving jaw turns on a pivot; nothing for the B601's); and,
    for an arm that can't put a thing down in all of the tray, `reach_m`, how far from its base, across the surface, it
    puts one down with the hand near enough straight down that the thing stands when let go (the SO-101's; None for one
    that reaches all of the tray so, as the B601 does)."""

    tips_m: float
    palm_m: float
    grasp_z_m: float
    open_max_m: float
    carry_m: float
    fixed_m: float | None = None
    lean_deg: float = 0.0
    reach_m: float | None = None


class StationBlock(BaseModel):
    """A station `reference` block: one of find, pickup, place and setting, naming a thing; a place names the tray too."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: str
    find: str | None = None
    pickup: str | None = None
    place: str | None = None
    tray: str | None = None
    setting: dict[str, str] | None = None

    @model_validator(mode="after")
    def _one_task(self):
        named = [k for k in ("find", "pickup", "place", "setting") if getattr(self, k) is not None]
        if self.kind != "station" or len(named) != 1 or self.setting == {}:
            raise ValueError("a station reference is {kind: station} with one of find, pickup, place and setting")
        if (self.place is None) != (self.tray is None):
            raise ValueError("a station's place names its tray, and only a place does")
        return self

    @property
    def thing(self) -> str:
        return self.find or self.pickup or self.place


def unknown_station_names(case, world) -> list[str]:
    """What a station `reference` block names that the case or the world lacks: a key it does not take (or a block
    it refuses), its thing, and a place's tray region."""
    try:
        block = StationBlock.model_validate(case.reference)
    except ValidationError as e:
        return [f"station reference {'.'.join(map(str, err['loc'])) or 'block'}: {err['msg']}" for err in e.errors()]
    if block.setting:
        return ([f"reference object {key}" for key in block.setting if key not in {o.name for o in case.objects}]
                + [f"reference region {r}" for r in block.setting.values() if r not in world.regions])
    missing = [] if block.thing in {o.name for o in case.objects} else [f"reference object {block.thing}"]
    if block.tray is not None and block.tray not in world.regions:
        missing.append(f"reference region {block.tray}")
    return missing


class StationReference(Agent):
    """An arm bolted to a station's reference (kind station): the module's text."""

    name = "reference"
    privileged = True
    TIMEOUT_S = 8.0
    LOOK_S = 3.0  # how long it holds the camera on a found thing: the check's hold and some
    CLEAR_M = 0.015  # what the fingertips, the palm and a carried thing keep clear of a thing's top or the rims
    LIFT_M = 0.1  # a picked thing lifted this far
    BACK_M = 0.04  # the hand drawn this far toward the base as it lifts away from a put
    WIDER_M = 0.03  # the jaws opened this much wider than the thing for a pick
    LET_GO_M = 0.02  # and this much wider to let go of it
    GAP_M = 0.006  # a thing put in the tray lies this far inside its rims, however it is turned
    IN_HAND_M = 0.015  # a thing whose bottom is this far over the surface is in the hand
    DROP_M = 0.008  # the thing's bottom over the plate when it is let go
    GRIP_S, RELEASE_S = 0.8, 0.6

    def reset(self, case, world, obs):
        from ...kits import kit_module

        block = StationBlock.model_validate(case.reference)
        self.world, self.block = world, block
        self.entity = case.robot.entity
        self.jaws: Jaws = kit_module(case.robot.name).Kit.JAWS
        self.objects = {o.name: o for o in case.objects}
        self.surface = float(case.robot.start(world)[2])
        self.obs, self.truth = obs, None
        self.wait: Arrive | Sleep | None = None  # the script's wait, None between its steps
        self.script = self._script()

    def act(self, obs, truth=None):
        self.obs, self.truth = obs, truth
        while True:
            if self.wait is not None:
                until = self.wait.until
                ready = bool(obs.get("arrived")) if isinstance(self.wait, Arrive) else obs["t"] >= until - 1e-9
                if not ready and obs["t"] < until:
                    return []
                self.wait = None
            step = next(self.script, None)
            if step is None:
                return []
            kind, arg = step
            if kind == "cmd":
                return [arg]  # wait for the next observation, which shows the command taken
            self.wait = _WAITS[kind](obs["t"] + (self.TIMEOUT_S if arg is None else arg))

    # ---------------------------------------------------------------- the script
    def _script(self):
        b = self.block
        if b.setting:
            for key, destination in b.setting.items():
                yield from self._align(key, self.world.region(destination))
        elif b.find is not None:
            p = self.truth.pos[b.find]
            yield ("cmd", {"verb": "look_at", "x": float(p[0]), "y": float(p[1]), "z": float(p[2])})
            yield ("arrive", None)
            yield ("sleep", self.LOOK_S)
        elif b.pickup is not None:
            yield from self._pick(b.pickup)
        else:
            if not self._in_hand(b.place):
                yield from self._pick(b.place)
            yield from self._put(b.place, b.tray)
        yield ("cmd", {"verb": "hold"})

    def _align(self, key, region):
        """Pick across a utensil handle, transport it clear of its neighbours and lower it along +X."""
        def travel(point, angle, line=True):
            yield self._move(point, angle, line=line)
            yield ("arrive", None)
            yield ("sleep", .22)

        yield ("cmd", {"verb": "grip", "close": False, "width": .046})
        yield ("sleep", .55)
        frame = self.truth.extra["object_frames"][key]
        yaw = math.atan2(frame[1, 0], frame[0, 0])
        x, y, z = self.truth.pos[key]
        # Stay on the handle side of the centre of the rigid body.
        offset = -.030
        x, y = x + offset * math.cos(yaw), y + offset * math.sin(yaw)
        tx, ty = region.center()[:2]
        tx += offset
        approach, release = yaw - math.pi/2, -math.pi/2
        clear = self.surface + .125
        yield from travel((x, y, clear), approach, False)
        yield from travel((x, y, z+.034), approach)
        yield from travel((x, y, z+.024), approach)
        yield ("cmd", {"verb": "grip", "close": True})
        yield ("sleep", .55)
        yield from travel((x, y, clear), approach)
        yield from travel((tx, ty, clear), release, False)
        yield from travel((tx, ty, self.surface+.034), release)
        yield ("cmd", {"verb": "grip", "close": False, "width": .046})
        yield ("sleep", .55)
        yield from travel((tx, ty, clear), release)

    def _hand(self) -> np.ndarray:
        h = self.obs["sensors"]["hand"]
        return np.array([h["x"], h["y"], h["z"], h["yaw"]])

    @staticmethod
    def _move(p, yaw: float | None = None, line: bool = False) -> tuple:
        cmd = {"verb": "move_hand_to", "x": float(p[0]), "y": float(p[1]), "z": float(p[2])}
        if yaw is not None:
            cmd["yaw"] = float(yaw)
        if line:
            cmd["line"] = True
        return ("cmd", cmd)

    def _in_hand(self, name: str) -> bool:
        sz = self.objects[name].extent()[2]
        return float(self.truth.pos[name][2]) - sz / 2 > self.surface + self.IN_HAND_M

    def _jaws(self, name: str, p) -> tuple[float, float]:
        """The jaws' heading for a pick (across a box's faces, the pair nearest the way across the arm's reach; across
        a round thing that way), and the width between them there."""
        o = self.objects[name]
        sx, sy, _ = o.extent()
        base = self.truth.pos[self.entity]
        across = math.atan2(p[1] - base[1], p[0] - base[0]) + math.pi / 2
        if o.shape == "cutlery":
            rot = self.truth.extra["object_frames"][name]
            # Grip perpendicular to the cutlery's long axis (x) across the cylindrical handle diameter.
            face = math.atan2(rot[1, 0], rot[0, 0]) + math.pi / 2
            k = min((0, 2), key=lambda k: abs(math.remainder(face + k * math.pi / 2 - across, math.tau)))
            return face + k * math.pi / 2, o.size[0]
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
        yield ("cmd", {"verb": "grip", "close": False, "width": opening})
        bottom = p[2] - sz / 2
        # one jaw fixed: the hand point set off toward it, so the opening's middle is over the thing's
        off = 0.0 if jaws.fixed_m is None else opening / 2 - jaws.fixed_m
        g = np.array([p[0] - off * math.cos(yaw), p[1] - off * math.sin(yaw),
                      bottom + max(jaws.grasp_z_m, sz + self.CLEAR_M / 3 - jaws.palm_m)])
        yield self._move([g[0], g[1], bottom + sz + jaws.tips_m + self.CLEAR_M], yaw)
        yield ("arrive", None)
        yield self._move(g, yaw, line=True)
        yield ("arrive", None)
        yield ("cmd", {"verb": "grip", "close": True})
        yield ("sleep", self.GRIP_S)
        yield self._move(g + [0, 0, self.LIFT_M], yaw, line=True)
        yield ("arrive", None)

    def _footprint(self, name: str) -> float:
        """How far the thing reaches from its middle across the tray, however it is turned in the jaws: a box's half
        diagonal, a round thing's half width; and further by how far its bottom lies off its middle as it leans in the
        jaws (`Jaws.lean_deg`), where it stands once let go."""
        sx, sy, sz = self.objects[name].extent()
        flat = math.hypot(sx, sy) / 2 if self.objects[name].shape in ("box", "cutlery") else max(sx, sy) / 2
        return flat + sz / 2 * math.sin(math.radians(self.jaws.lean_deg))

    def _in_tray(self, region, name: str) -> list[str]:
        """The other things lying in the tray."""
        return [o for o in self.objects if o != name and o in self.truth.pos and region.contains(self.truth.pos[o])]

    def _height(self, name: str, sign: int) -> float:
        """The height of the thing's highest point (`sign` 1) or its lowest (-1): its extents' box, turned as the truth
        has it."""
        half = np.asarray(self.objects[name].extent(), float) / 2
        return float(self.truth.pos[name][2]) + sign * float(np.abs(self.truth.extra["object_frames"][name][2]) @ half)

    def _free_spot(self, region, name: str) -> np.ndarray:
        """Where in the tray to put a thing: a corner of its inside, the thing's footprint `GAP_M` inside the rims, of
        the corners the arm puts a thing down at (within `Jaws.reach_m` of the base; the nearest if none is). Into an
        empty tray, the corner farthest from the base, so the hand drawn back from it passes over the rest of the tray;
        else the corner farthest from what lies there already, the nearest the base among equals. For an arm that
        reaches all of the tray, two things lie at the ends of its diagonal along the reach, and the jaws, which open
        across the reach, open toward neither the other thing nor its corner's rims; the SO-101, which reaches all but
        the far corner, puts them at the ends of the other diagonal, across the reach."""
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
        low = hand[2] - self._height(name, -1)  # and over its lowest point, as it is turned in the jaws
        # the jaws turned across the arm's reach over the tray, as a pick takes a round thing (the wrist may not turn
        # as far as the pick's heading, from the other side of the arm), and the thing's place in them turned too
        base = self.truth.pos[self.entity]
        yaw = math.atan2(c[1] - base[1], c[0] - base[0]) + math.pi / 2
        turn = yaw - hand[3]
        off = hand[:2] - np.asarray(self.truth.pos[name][:2], float)  # the hand point from the thing's middle
        held = np.array([math.cos(turn) * off[0] - math.sin(turn) * off[1],
                         math.sin(turn) * off[0] + math.cos(turn) * off[1]])
        z = self.surface + TRAY_PLATE_M + self.DROP_M + below
        # the way there passes over the rims and what lies in the tray already: the thing's lowest point clear of them
        top = max([self.surface + TRAY_RIM_M[1]] + [self._height(o, 1) for o in self._in_tray(region, name)])
        top += self.CLEAR_M + low
        over = max(top, min(hand[2], self.surface + self.jaws.carry_m))
        yield self._move([c[0] + held[0], c[1] + held[1], over], yaw)
        yield ("arrive", None)
        yield self._move([c[0] + held[0], c[1] + held[1], z], yaw, line=True)
        yield ("arrive", None)
        yield ("cmd", {"verb": "grip", "close": False, "width": min(self.jaws.open_max_m, max(sx, sy) + self.LET_GO_M)})
        yield ("sleep", self.RELEASE_S)
        hand = self._hand()
        back = np.asarray(base[:2], float) - hand[:2]
        back *= self.BACK_M / max(float(np.linalg.norm(back)), 1e-6)
        clear = self.surface + TRAY_PLATE_M + sz + self.jaws.tips_m + self.CLEAR_M
        yield self._move([hand[0] + back[0], hand[1] + back[1], max(clear, hand[2])], hand[3], line=True)
        yield ("arrive", None)
