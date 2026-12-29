"""The arm reference: a scripted mobile manipulator that picks and puts objects. It reads the referee's truth, which an
agent never sees."""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from ...places.solids import obstacle_polygons
from ..checks.reach import holds
from ..footprints import Footprints
from .script import ScriptReference

STEP_KEYS = ("pick", "place", "via", "face", "set_down", "object")


class FetchBlock(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["fetch"]
    steps: list[dict[str, Any]]  # each {pick: <object>, ...} or {place: <region>, ...} (STEP_KEYS)
    timeout_s: float = 6.0  # each wait for `arrived` gives up after this long, and the script goes on
    lift_m: float = 0.06  # how far a grasped object is lifted
    jaw_offset_m: float = 0.0325  # the hand point's distance from the fixed jaw
    grasp_z_m: float = 0.0245  # the hand point above the object's bottom at the grasp: the jaw clears the surface
    stand_m: float = 0.42  # the robot's centre this far behind its target, facing it
    carry_fwd: float = 0.33  # the hand drawn back to this far ahead of the robot's centre, to drive
    carry_z: float = 0.62  # and this high
    raise_m: float = 0.07  # the hand this far above a place's top before the approach

    @field_validator("steps")
    @classmethod
    def _steps_take_only_their_keys(cls, steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
        for step in steps:
            extra = sorted(set(step) - set(STEP_KEYS))
            if extra:
                raise ValueError(f"step {step!r}: unknown key(s) {extra}; a step takes {', '.join(STEP_KEYS)}")
            if ("pick" in step) == ("place" in step) or "via" not in step or "face" not in step:
                raise ValueError(f"step {step!r}: a step names one of pick and place, and both via and face")
        return steps


def unknown_fetch_names(case, world) -> list[str]:
    try:
        FetchBlock.model_validate(case.reference)
    except ValidationError as e:
        return [f"fetch reference key {'.'.join(map(str, err['loc']))}" if err["type"] == "extra_forbidden" else
                f"fetch reference {'.'.join(map(str, err['loc'])) or 'block'}: {err['msg']}" for err in e.errors()]
    missing = []
    objects = {o.name: o for o in case.objects}
    for step in case.reference.get("steps", []):
        if "pick" in step and step["pick"] not in objects:
            missing.append(f"reference object {step['pick']}")
        if "object" in step and step["object"] not in objects:
            missing.append(f"reference object {step['object']}")
        if "place" in step and step["place"] not in world.regions:
            missing.append(f"reference region {step['place']}")
        via = step.get("via")
        names = list(via.values()) if isinstance(via, dict) else [] if via is None else [via]
        missing += [f"reference spot {s}" for s in names if s not in world.spots]
        for k in ("via", "face"):
            if not isinstance(step.get(k), dict):
                continue
            if "pick" not in step:
                missing.append(f"reference {k} by spot on a step that picks nothing")
            elif step["pick"] in objects:
                spots = objects[step["pick"]].spots()
                missing += [f"reference {k} key {s}, not a spot of {step['pick']}" for s in step[k] if s not in spots]
                missing += [f"reference {k} for {step['pick']} at {s}" for s in spots if s not in step[k]]
    return missing


class FetchReference(ScriptReference):
    """A mobile manipulator's reference (kind fetch). Its block is a `FetchBlock`, whose steps it does in order:
    - {pick: <object>, via: <spot>, face: <degrees>}: along the graph to `via`, turned to `face` short of the object,
      then straight in, since a base that turned beside a table would sweep its corners into it. `via` and `face` may
      map the spots that a seed picks from: {via: {living: living_e}, face: {living: 180}}.
    - {place: <region>, via, face, set_down: true}: the same approach, and the object let go 1 cm above the region's
      floor, or without `set_down` 1 cm above its top (a rim).

    The referee's own `holds` says whether a grasp held. An object dropped on the way is not looked for."""

    CLEAR_M = 0.004  # between the fixed jaw and the object's face on the way down
    PALM_M = 0.025  # the open jaw's root over the hand point: a taller thing is taken higher up, or the jaw sits on it
    ABOVE_M = 0.05  # how far above the grasp the hand comes in
    GRIP_S, RELEASE_S = 0.6, 0.5
    DROP_M = 0.01  # the object's bottom above the region's top when it is let go
    APPROACH_M = 0.3  # it turns to its target this far short of the standing point, and backs out as far
    DRIVE_S = 150.0  # a drive gives up after this long
    GRASPS = 3  # a pick's tries, before it holds
    DETOUR_CLEAR_M = 0.15  # beyond the robot's radius and the thing's half diagonal
    FLOOR_M = 0.05  # a thing whose bottom is lower than this lies on the floor
    PAST_M = 1.2  # the two corners round a thing lie this many clearances before and after it

    @classmethod
    def prepare(cls, case, world):
        obstacle_polygons(world)

    def reset(self, case, world, obs):
        if case.reference.get("kind") != "fetch":
            raise ValueError(f"FetchReference cannot run reference kind {case.reference.get('kind')!r}")
        ref = FetchBlock.model_validate(case.reference)
        self.lift_m, self.jaw, self.grasp_z = ref.lift_m, ref.jaw_offset_m, ref.grasp_z_m
        self.timeout_s = ref.timeout_s
        self.world, self.objects = world, {o.name: o for o in case.objects}
        self.STAND_M, self.CARRY_FWD, self.CARRY_Z, self.RAISE_M = ref.stand_m, ref.carry_fwd, ref.carry_z, ref.raise_m
        self.steps = list(ref.steps)
        self.at = None  # the spot the last approach left from, where the next drive starts
        self.solids = Footprints(obstacle_polygons(world))
        super().reset(case, world, obs)

    def _script(self):
        picked = None
        for step in self.steps:
            if "pick" in step:
                picked = step["pick"]
                step = self._at_spot(step, picked)
                yield from self._drive(step["via"])
                held = yield from self._pick(picked, step)
            else:
                yield from self._drive(step["via"])
                name, picked = step.get("object") or picked or self._in_hand(), None
                held = name is not None and holds(self.truth, "robot", name)
                if held:
                    yield from self._place(name, step)
            if not held:
                break
        self.finished = True
        yield [{"verb": "hold"}]

    def _in_hand(self) -> str | None:
        """What an earlier task left in the hand."""
        return next((name for name in self.objects if holds(self.truth, "robot", name)), None)

    def _drive(self, via: str):
        yield from self._along(via, clear=True)
        self.at = via

    def _pick(self, name: str, step: dict):
        """In behind the object, where it lies after the drive, and out with it, in GRASPS tries. Whether it holds it."""
        for n in range(self.GRASPS):
            if n:  # the jaws open on what they did not hold, and go up clear of it
                yield from self._grip(False, self.RELEASE_S)
                hand = self._hand()
                top = float(self.truth.pos[name][2]) + self.objects[name].extent()[2] / 2 + 0.06
                yield from self._move([hand[0], hand[1], max(hand[2] + 0.06, top)], hand[3])
            yield from self._in(self.truth.pos[name][:2], step)
            grasp = yield from self._grasp(name)
            if holds(self.truth, "robot", name):
                yield from self._stow(max(self.CARRY_Z, grasp[2] + 0.12))
                if holds(self.truth, "robot", name):
                    yield from self._back_out()
                    return True
        return False

    def _place(self, name: str, step: dict):
        region = self.world.region(step["place"])
        top = region.max[2] + self.RAISE_M if len(region.max) > 2 else None  # none: the floor, below the carried hand
        yield from self._in((np.asarray(region.min[:2]) + np.asarray(region.max[:2])) / 2, step, raise_to=top)
        yield from self._put(name, region, bool(step.get("set_down")))
        yield from self._stow(self._hand()[2])
        yield from self._back_out()
        yield from self._stow(self.CARRY_Z)

    def _at_spot(self, step: dict, name: str) -> dict:
        if not any(isinstance(step.get(k), dict) for k in ("via", "face")):
            return step
        p = self.truth.pos[name][:2]
        spot = min(self.objects[name].spots(), key=lambda s: float(np.linalg.norm(self.world.spot(s)[:2] - p)))
        return {**step, **{k: step[k][spot] for k in ("via", "face") if isinstance(step.get(k), dict)}}

    def _pose(self) -> tuple[np.ndarray, float]:
        return self.truth.pos["robot"][:2].copy(), float(self.obs["pose"][3])

    def _along(self, spot: str, clear: bool = False):
        """Along the graph to a spot; `clear`: round the loose things on the floor."""
        if self.at is not None:
            pts = [self.world.spot(n) for n in self.world.route(self.at, spot)]
        else:
            pts = self.world.path_points(self._pose()[0], spot)
        if clear:
            pts = self._round([np.asarray(p, float)[:2] for p in pts])
        self.at = None
        yield from self._go({"verb": "follow_path", "points": [[float(p[0]), float(p[1])] for p in pts]}, self.DRIVE_S)

    def _round(self, pts: list[np.ndarray]) -> list[np.ndarray]:
        """`pts` with two corners round each loose thing it passes too near, on a side where the robot fits."""
        radius = float(self.truth.radius.get("robot", 0.0))
        for name, o in self.objects.items():
            p = np.asarray(self.truth.pos[name], float)
            sx, sy, sz = o.extent()
            if p[2] - sz / 2 > self.FLOOR_M or holds(self.truth, "robot", name):
                continue
            keep = radius + 0.5 * math.hypot(sx, sy) + self.DETOUR_CLEAR_M
            for i in range(len(pts) - 1):
                a, b = pts[i], pts[i + 1]
                if min(float(np.linalg.norm(a - p[:2])), float(np.linalg.norm(b - p[:2]))) <= keep \
                        or _point_segment(p[:2], a, b) >= keep:
                    continue
                d = (b - a) / float(np.linalg.norm(b - a))
                n = np.array([-d[1], d[0]])
                away = -1.0 if float((p[:2] - a) @ n) > 0 else 1.0
                for side in (away, -away):
                    corners = [p[:2] + side * keep * n - self.PAST_M * keep * d,
                               p[:2] + side * keep * n + self.PAST_M * keep * d]
                    way = [a, *corners, b]
                    if all(self.solids.clear(u, v, radius) for u, v in zip(way, way[1:])) \
                            and all(_point_segment(p[:2], u, v) >= 0.9 * keep for u, v in zip(way, way[1:])):
                        pts = [*pts[:i + 1], *corners, *pts[i + 1:]]
                        break
                break
        return pts

    def _in(self, target, step, raise_to: float | None = None):
        """Turned to `face` short of the target, the hand raised to `raise_to`, then straight in."""
        heading = math.radians(float(step["face"]))
        h = np.array([math.cos(heading), math.sin(heading)])
        stand = np.asarray(target, float) - self.STAND_M * h
        for k, p in enumerate((stand - self.APPROACH_M * h, stand)):
            yield from self._go({"verb": "move_to_point", "x": float(p[0]), "y": float(p[1]), "yaw": heading}, self.DRIVE_S)
            if k == 0 and raise_to is not None:
                yield from self._stow(raise_to)

    def _back_out(self):
        yield [{"verb": "move_by_speed", "vx": -0.2, "ttl_s": self.APPROACH_M / 0.2}]
        yield from self._wait(self.APPROACH_M / 0.2 + 0.5)

    def _stow(self, z: float):
        """The hand drawn straight back over the base. Taking out its offset across the arm would make the base creep
        sideways, with the jaws still round what was just set down."""
        here, yaw = self._pose()
        arm = np.array([math.cos(yaw), math.sin(yaw)])
        across = np.array([-arm[1], arm[0]])
        p = here + self.CARRY_FWD * arm + float((self._hand()[:2] - here) @ across) * across
        yield from self._move([p[0], p[1], z], self._hand()[3])

    def _hand(self) -> np.ndarray:
        h = self.obs["sensors"]["hand"]
        return np.array([h["x"], h["y"], h["z"], h["yaw"]])

    def _free_spot(self, region, name: str, half: float) -> np.ndarray:
        """The region's centre if it is empty, else the point of a 3 x 3 grid farthest from the objects there."""
        lo, hi = np.asarray(region.min[:2], float), np.asarray(region.max[:2], float)
        others = [self.truth.pos[o][:2] for o in self.objects
                  if o != name and o in self.truth.pos and region.contains(self.truth.pos[o])]
        c = (lo + hi) / 2
        if not others:
            return c
        a, b = lo + half + 0.005, hi - half - 0.005
        grid = [np.array([x, y]) for x in np.linspace(a[0], b[0], 3) for y in np.linspace(a[1], b[1], 3)]
        return max(grid, key=lambda g: (round(min(float(np.linalg.norm(g - o)) for o in others), 3),
                                        -float(np.linalg.norm(g - c))))

    def _move(self, p, yaw=None):
        turned = {} if yaw is None else {"yaw": float(yaw)}
        yield from self._go({"verb": "move_hand_to", "x": float(p[0]), "y": float(p[1]), "z": float(p[2]), **turned})

    def _grip(self, close: bool, wait_s: float = 0.0):
        yield [{"verb": "grip", "close": close}]
        yield from self._wait(wait_s)

    def _grasp(self, name: str):
        """Opens, comes down beside the object, closes and lifts it: the grasp point."""
        o = self.objects[name]
        sx, sy, sz = o.extent()
        p = self.truth.pos[name].copy()
        yaw, width = None, sx
        if o.shape == "box":  # jaws across the pair of faces that needs the least wrist turn
            rot = self.truth.extra["object_frames"][name]
            face = math.atan2(rot[1, 0], rot[0, 0])
            hand_yaw = self._hand()[3]
            k = min(range(4), key=lambda k: abs(_wrap_half(face + k * math.pi / 2 - hand_yaw)))
            yaw, width = face + k * math.pi / 2, (sx if k % 2 == 0 else sy)
        yield from self._grip(False)
        yield from self._move(p + [0, 0, sz / 2 + 0.06], yaw)
        hy = self._hand()[3]  # the jaw axis the wrist took (yaw or yaw + pi)
        off = self.jaw - self.CLEAR_M - width / 2
        g = p + [off * math.cos(hy), off * math.sin(hy), max(self.grasp_z, sz + self.CLEAR_M - self.PALM_M) - sz / 2]
        yield from self._move(g + [0, 0, self.ABOVE_M], hy)
        yield from self._move(g, hy)
        yield from self._grip(True, self.GRIP_S)
        yield from self._move(g + [0, 0, self.lift_m], hy)
        return g

    def _put(self, name: str, region, down: bool):
        """Carries the held object over its target, lowers it, lets go and lifts away."""
        sx, sy, sz = self.objects[name].extent()
        hand = self._hand()
        below = hand[2] - self.truth.pos[name][2] + sz / 2  # the hand point above the object's bottom
        c = self._free_spot(region, name, max(sx, sy) / 2)
        floor = region.min[2] if len(region.min) > 2 else 0.0
        z = (floor if down else region.max[2]) + self.DROP_M + below
        yield from self._move([c[0], c[1], max(z + 0.01, hand[2])])
        hand = self._hand()
        held = hand[:2] - self.truth.pos[name][:2]  # from its centre to the hand point
        yield from self._move([c[0] + held[0], c[1] + held[1], z], hand[3])
        yield from self._let_go()
        yield from self._move([c[0] + held[0], c[1] + held[1], z + 0.06], hand[3])

    def _let_go(self):
        yield from self._grip(False, self.RELEASE_S)


def _point_segment(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    t = 0.0 if float(ab @ ab) < 1e-18 else min(1.0, max(0.0, float((p - a) @ ab) / float(ab @ ab)))
    return float(np.linalg.norm(p - (a + t * ab)))


def _wrap_half(a: float) -> float:
    """Jaw axes at yaw and yaw + pi are the same grasp: folded to [-pi/2, pi/2)."""
    return (a + math.pi / 2) % math.pi - math.pi / 2
