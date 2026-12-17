"""The arm reference: a scripted, privileged reference that moves objects with a mobile manipulator's arm.

`FetchReference` drives the graph to each object and place, then picks and puts with move_hand_to and grip. It reads
the case's `reference` block and the referee's truth (where the objects are, how they sit in the jaws), which a real
agent never sees.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from ...moves import no_move
from ..agents import Agent
from ..checks.reach import holds
from ..footprints import Footprints, obstacle_polygons

STEP_KEYS = ("pick", "place", "via", "face", "set_down", "object")


@dataclass(frozen=True)
class Arrive:
    """Waiting for the robot's arrival (its `arrived`), giving up at `until`."""

    until: float


@dataclass(frozen=True)
class Sleep:
    """Waiting until `until`."""

    until: float


_WAITS = {"arrive": Arrive, "sleep": Sleep}  # a script step's tag, and the wait it begins


@dataclass(frozen=True)
class Going:
    """Along the graph to step `k`'s `via`, round the loose things on the floor the way would run over
    (`FetchReference`)."""

    k: int


@dataclass(frozen=True)
class Aiming:
    """Turned to step `k`'s `face` short of the standing point behind its object where it lies now, and in: for its
    grasp `n`, 1 the first (`FetchReference`)."""

    k: int
    n: int


@dataclass(frozen=True)
class Grasping:
    """Down beside step `k`'s object, the jaws closed on it and the hand lifted: its grasp `n` (`FetchReference`)."""

    k: int
    n: int


@dataclass(frozen=True)
class Stowing:
    """The hand drawn back over the base with step `k`'s object, of its grasp `n` (`FetchReference`)."""

    k: int
    n: int


@dataclass(frozen=True)
class Letting:
    """The jaws opened on step `k`'s object, which its grasp `n` did not hold, and the hand raised clear of it
    (`FetchReference`)."""

    k: int
    n: int


@dataclass(frozen=True)
class Leaving:
    """Backing out from step `k`'s object, held (`FetchReference`)."""

    k: int


@dataclass(frozen=True)
class Putting:
    """In to step `k`'s place, the put there, and back out (`FetchReference`)."""

    k: int


@dataclass(frozen=True)
class Holding:
    """Done: every step done; or an object no grasp held, GRASPS of them; or one dropped before its place; or a put
    this reference never lets go of (`FetchReference`)."""


_NEXT: dict[type, frozenset[type]] = {
    Going: frozenset({Aiming, Putting, Holding}),
    Aiming: frozenset({Grasping}),
    Grasping: frozenset({Stowing, Letting, Holding}),
    Stowing: frozenset({Leaving, Letting, Holding}),
    Letting: frozenset({Aiming}),
    Leaving: frozenset({Going, Holding}),
    Putting: frozenset({Going, Holding}),
    Holding: frozenset(),
}


class FetchBlock(BaseModel):
    """A fetch `reference` block: the keys it takes and their defaults, and no other key (one it does not take, a
    retired option among them, is an error). FetchReference reads its parameters from here, and `unknown_fetch_names`
    checks a case's block against it when the case loads."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["fetch"]
    steps: list[dict[str, Any]]  # each {pick: <object>, ...} or {place: <region>, ...}, with via and face (STEP_KEYS)
    set_down: bool | list[str] = False  # true, or the regions it applies to
    timeout_s: float = 6.0  # each wait for `arrived` gives up after this long
    lift_m: float = 0.06  # how far a grasped object is lifted
    jaw_offset_m: float = 0.0325  # the hand point's distance from the fixed jaw
    grasp_z_m: float = 0.0245  # the hand point's height above the object's bottom at the grasp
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
    """What a fetch `reference` block names that the case or the world lacks: a key that FetchBlock does not take (or
    a value it refuses), and the steps' objects, regions and spots, for a pick keyed by the object's spot, a key that
    is not one of its spots or one of its spots with no key."""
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


class FetchReference(Agent):
    """A mobile manipulator's reference (kind fetch): it drives along the map to each object and each place, and picks
    and puts there, all from the truth. A pick opens the jaws over the object, turned to its faces (boxes; round
    things keep the wrist's roll), comes down beside it with the fixed jaw 4 mm off its near face (the hand point sits
    `jaw_offset_m` from the fixed jaw) and the hand point `grasp_z_m` above the object's bottom (the closing jaw then
    clears the surface), closes, waits, and lifts `lift_m`. A put carries it above the region's centre, correcting for
    where it sits in the jaws (from the truth), lowers it until its bottom is 1 cm above the region's top (a rim),
    opens, and lifts away; with `set_down: true` (or a list of the regions it applies to) it is lowered until its
    bottom is 1 cm above the region's floor (its lowest height) instead: for a tall object, or a flat place (a plate),
    not a deep bowl. Each wait for `arrived` gives up after `timeout_s` and goes on. Steps, in order:
    - {pick: <object>, via: <spot>, face: <degrees>}: along the graph to `via`; turned to `face` APPROACH_M short of
      a standing point STAND_M behind the object, then straight in (a base that turned beside the table would sweep
      its corners into it); the grasp; the hand drawn back over the base; and straight back out APPROACH_M. For an
      object whose spot the seed picks (`at` a list), `via` and `face` may each map every one of its spots to its own:
      {via: {living: living_e, dining_n: dining}, face: {living: 180, dining_n: 90}}; the step takes the entry of the
      spot it lies nearest when the step begins (read from the truth; a seed's jitter is far smaller than the gaps
      between spots);
    - {place: <region>, via, face, set_down: true}: the hand raised above the region's top first (a region with no
      heights is the floor: no raise), the same approach to the region's centre, the put, the hand drawn back, back
      out, and the hand lowered. With `set_down: true` the object is lowered until its bottom is 1 cm above the
      region's floor (the room's floor for a region with no heights) and let go there; without, the reference's
      `set_down` decides;
    The case's block is a `FetchBlock`, with its keys and defaults (stand_m, carry_fwd, carry_z and raise_m are the
    robot's geometry; its arm reaches ahead, so `face` is the way the robot heads to the target).

    A chain's start is not a tier-1 case's, and its way to `via` can run over a thing on the floor (the case's
    objects, the one it is to pick among them). So a drive goes round each loose thing on the floor that its route
    passes nearer than the robot's radius, the thing's half diagonal and DETOUR_CLEAR_M: by two corners on the side away
    from it, where the robot fits clear of every wall and piece of furniture (else on the other side, else straight
    on); a tier-1 case's routes pass none. A pick aims at its object where it lies once the drive is done. And it reads
    from the truth whether its grasp held (`checks.holds`, the referee's own: robot and object touch, and nothing static
    bears the object), as the lift ends and again once the hand is stowed: one that did not opens the jaws, raises the
    hand clear and aims again, GRASPS grasps in all; then it holds. An object dropped on the way to its place is not
    looked for: it holds.

    Its `state` follows this: `Going` to a step's `via`; for a pick `Aiming`, `Grasping`, `Stowing` and `Leaving`, or
    from `Grasping` or `Stowing` `Letting` go and `Aiming` again (each with the grasp's number); for a place `Putting`;
    then `Going` to the next step, or `Holding`.
    """

    name = "reference"
    privileged = True
    CLEAR_M = 0.004  # the fixed jaw's gap to the object's face on the way down
    ABOVE_M = 0.05  # how far above the grasp the hand comes in
    GRIP_S, RELEASE_S = 0.6, 0.5
    DROP_M = 0.01  # the object's bottom above the region's top when it is let go
    RELEASE = True  # False (a cheater, rtb/testing/cheaters.py): set the object on the region's floor and keep hold

    APPROACH_M = 0.3  # it turns to face its target this far short of the standing point, and backs out as far
    DRIVE_S = 150.0  # a drive gives up after this long
    GRASPS = 3  # a pick's grasps in all, before it holds
    DETOUR_CLEAR_M = 0.15  # a drive passes a loose thing on the floor by the robot's radius, its half diagonal and this
    FLOOR_M = 0.05  # a thing whose bottom is this near the floor, or nearer, lies on it
    PAST_M = 1.2  # a drive's two corners round a thing lie this many of its clearances along the way from it

    @classmethod
    def prepare(cls, case, world):
        """The layout's footprints (footprints.py's, once a process), before the episode's first step."""
        obstacle_polygons(case, world)

    def reset(self, case, world, obs):
        if case.reference.get("kind") != "fetch":
            raise ValueError(f"FetchReference cannot run reference kind {case.reference.get('kind')!r}")
        ref = FetchBlock.model_validate(case.reference)
        self.lift_m, self.jaw, self.grasp_z = ref.lift_m, ref.jaw_offset_m, ref.grasp_z_m
        self.timeout_s, self.set_down = ref.timeout_s, ref.set_down
        self.world, self.objects = world, {o.name: o for o in case.objects}
        self.obs, self.truth = obs, None
        self.wait: Arrive | Sleep | None = None  # the script's wait, None between its steps
        self.STAND_M, self.CARRY_FWD, self.CARRY_Z, self.RAISE_M = ref.stand_m, ref.carry_fwd, ref.carry_z, ref.raise_m
        self.steps = list(ref.steps)
        for step in self.steps:
            if "pick" not in step and "place" not in step:
                raise ValueError(f"unknown fetch step {step!r}")
        self.at = None  # the spot the last approach left from, which the next drive starts at
        self.solids = Footprints(obstacle_polygons(case, world))  # what a drive's way round a thing keeps clear of
        self.aimed: dict[int, dict] = {}  # each pick step as it began, its `via` and `face` those of the spot it lay at
        self.grip = None  # the last grasp's hand point
        self.let_go = True  # False once a put that never lets go has said hold
        self.state: Going | Aiming | Grasping | Stowing | Letting | Leaving | Putting | Holding = \
            Going(0) if self.steps else Holding()
        self.script = self._script_of(self.state)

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
                if self._ended():
                    continue
                return []
            kind, arg = step
            if kind == "cmd":
                return [arg]  # wait for the next observation, which shows the command taken
            # a sleep's length, or an arrive's give-up time (timeout_s unless the step gives its own)
            self.wait = _WAITS[kind](obs["t"] + (self.timeout_s if arg is None else arg))

    def _ended(self) -> bool:
        """The state's script has run out: on to the next state, from what the truth shows, and its script (True); or
        False, holding."""
        state = self.state
        if isinstance(state, Holding):
            return False
        if isinstance(state, Going):
            if "pick" in self.steps[state.k]:
                new = Aiming(state.k, 1)
            else:
                held = self._held_at(state.k)
                new = Putting(state.k) if held is None or holds(self.truth, "robot", held) else Holding()
        elif isinstance(state, Aiming):
            new = Grasping(state.k, state.n)
        elif isinstance(state, (Grasping, Stowing)):
            if holds(self.truth, "robot", self.steps[state.k]["pick"]):
                new = Stowing(state.k, state.n) if isinstance(state, Grasping) else Leaving(state.k)
            else:
                new = Letting(state.k, state.n) if state.n < self.GRASPS else Holding()
        elif isinstance(state, Letting):
            new = Aiming(state.k, state.n + 1)
        else:  # Leaving, Putting
            new = Going(state.k + 1) if state.k + 1 < len(self.steps) and self.let_go else Holding()
        self._to(new)
        self.script = self._script_of(new)
        return True

    def _to(self, state) -> None:
        if type(state) not in _NEXT[type(self.state)]:
            raise no_move(type(self).__name__, self.state, state)
        self.state = state

    def _script_of(self, state):
        """The commands and waits of a state, in order."""
        if isinstance(state, Going):
            return self._going(state.k)
        if isinstance(state, Aiming):
            step = self.aimed[state.k]
            return self._in(self.truth.pos[step["pick"]][:2], step)  # where it lies now, after the drive
        if isinstance(state, Grasping):
            return self._grasping(self.steps[state.k]["pick"])
        if isinstance(state, Stowing):
            return self._stow(max(self.CARRY_Z, self.grip[2] + 0.12))
        if isinstance(state, Letting):
            return self._letting(self.steps[state.k]["pick"])
        if isinstance(state, Leaving):
            return self._back_out()
        if isinstance(state, Putting):
            return self._putting(state.k)
        return iter([("cmd", {"verb": "hold"})] if self.let_go else [])

    def _held_at(self, k: int) -> str | None:
        """What step k carries: explicit `object` on a place step, else the object of the last pick before it, else any
        object the robot already holds from an earlier task."""
        if 0 <= k < len(self.steps) and "object" in self.steps[k]:
            return self.steps[k]["object"]
        for step in reversed(self.steps[:k]):
            if "pick" in step or "place" in step:
                return step.get("pick")
        if self.truth is not None:
            for name in self.objects:
                if holds(self.truth, "robot", name):
                    return name
        return None

    def _going(self, k: int):
        step = self.steps[k]
        if "pick" in step:
            step = self.aimed[k] = self._at_spot(step, step["pick"])
        yield from self._along(step["via"], clear=True)
        self.at = step["via"]

    def _grasping(self, name: str):
        self.grip = yield from self._grasp(name)

    def _letting(self, name: str):
        """Open the jaws on an object the grasp did not hold, and raise the hand clear of its top."""
        yield ("cmd", {"verb": "grip", "close": False})
        yield ("sleep", self.RELEASE_S)
        hand = self._hand()
        top = float(self.truth.pos[name][2]) + self.objects[name].extent()[2] / 2 + 0.06
        yield self._move([hand[0], hand[1], max(hand[2] + 0.06, top)], hand[3])
        yield ("arrive", None)

    def _putting(self, k: int):
        step = self.steps[k]
        r = self.world.region(step["place"])
        top = r.max[2] + self.RAISE_M if len(r.max) > 2 else None  # none: the floor, below the carried hand
        yield from self._in((np.asarray(r.min[:2]) + np.asarray(r.max[:2])) / 2, step, raise_to=top)
        down = True if step.get("set_down") else None
        if not (yield from self._put(self._held_at(k), step["place"], self._hand()[2], down)):
            self.let_go = False
            return
        yield from self._stow(self._hand()[2])
        yield from self._back_out()
        yield from self._stow(self.CARRY_Z)

    def _at_spot(self, step: dict, name: str) -> dict:
        """The step with a `via` or `face` keyed by the object's spot replaced by the entry for the spot it lies
        nearest now."""
        if not any(isinstance(step.get(k), dict) for k in ("via", "face")):
            return step
        p = self.truth.pos[name][:2]
        spot = min(self.objects[name].spots(), key=lambda s: float(np.linalg.norm(self.world.spot(s)[:2] - p)))
        return {**step, **{k: step[k][spot] for k in ("via", "face") if isinstance(step.get(k), dict)}}

    def _pose(self) -> tuple[np.ndarray, float]:
        return self.truth.pos["robot"][:2].copy(), float(self.obs["pose"][3])

    def _along(self, spot: str, clear: bool = False):
        """Along the graph to a spot: from the last approach's `via` (it backed out to beside it), else from the
        nearest spot; `clear`, round the loose things on the floor it would pass too near (`_round`)."""
        if self.at is not None:
            pts = [self.world.spot(n) for n in self.world.route(self.at, spot)]
        else:
            pts = self.world.path_points(self._pose()[0], spot)
        if clear:
            pts = self._round([np.asarray(p, float)[:2] for p in pts])
        self.at = None
        yield ("cmd", {"verb": "follow_path", "points": [[float(p[0]), float(p[1])] for p in pts]})
        yield ("arrive", self.DRIVE_S)

    def _round(self, pts: list[np.ndarray]) -> list[np.ndarray]:
        """The way `pts` with a pair of corners round each loose thing on the floor, not held, that one of its legs
        passes nearer than its clearance (the robot's radius, the thing's half diagonal and DETOUR_CLEAR_M) between
        its ends, and that neither end lies that near: the corners PAST_M clearances before and after the thing along
        the leg, a clearance to the side away from it, where the robot fits along the new legs clear of every wall and
        piece of furniture; else to the other side; else the leg as it was."""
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

    def _approach(self, target, step, raise_to: float | None = None):
        """To `via`, then to face the target from short of its standing point (raising the hand there first, when
        it carries something to a place higher up), then straight in."""
        yield from self._along(step["via"])
        self.at = step["via"]
        yield from self._in(target, step, raise_to)

    def _in(self, target, step, raise_to: float | None = None):
        """Turned to `face` short of the target's standing point (raising the hand there first, when it carries
        something to a place higher up), then straight in."""
        heading = math.radians(float(step["face"]))  # the way the robot, and its arm, reach to the target
        h = np.array([math.cos(heading), math.sin(heading)])
        stand = np.asarray(target, float) - self.STAND_M * h
        for k, p in enumerate((stand - self.APPROACH_M * h, stand)):
            yield ("cmd", {"verb": "move_to_point", "x": float(p[0]), "y": float(p[1]), "yaw": heading})
            yield ("arrive", self.DRIVE_S)
            if k == 0 and raise_to is not None:
                yield from self._stow(raise_to)

    def _back_out(self):
        yield ("cmd", {"verb": "move_by_speed", "vx": -0.2, "ttl_s": self.APPROACH_M / 0.2})
        yield ("sleep", self.APPROACH_M / 0.2 + 0.5)

    def _stow(self, z: float):
        """The hand drawn straight back over the base (CARRY_FWD ahead), at height z, the jaws kept as they are, and the
        hand's offset across the arm's axis kept too: a base asked to bring a hand that sits off the axis onto it would
        creep that far, with the jaws still around what was just set down."""
        here, yaw = self._pose()
        arm = np.array([math.cos(yaw), math.sin(yaw)])
        across = np.array([-arm[1], arm[0]])
        p = here + self.CARRY_FWD * arm + float((self._hand()[:2] - here) @ across) * across
        yield self._move([p[0], p[1], z], self._hand()[3])
        yield ("arrive", None)

    def _hand(self) -> np.ndarray:
        h = self.obs["sensors"]["hand"]
        return np.array([h["x"], h["y"], h["z"], h["yaw"]])

    def _free_spot(self, region, name: str, half: float) -> np.ndarray:
        """Where in the region to put an object: its centre if nothing is there, else the point of a 3 x 3 grid
        (inset by the object's half size) farthest from the other objects already inside."""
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

    @staticmethod
    def _move(p, yaw=None) -> tuple:
        cmd = {"verb": "move_hand_to", "x": float(p[0]), "y": float(p[1]), "z": float(p[2])}
        if yaw is not None:
            cmd["yaw"] = float(yaw)
        return ("cmd", cmd)

    def _grasp(self, name: str):
        """Open, come down beside the object, close and lift it `lift_m`. Returns the grasp point."""
        o = self.objects[name]
        sx, sy, sz = o.extent()
        p = self.truth.pos[name].copy()
        yaw, width = None, sx
        if o.shape == "cutlery":  # jaws across the round handle (perpendicular to local +x)
            rot = self.truth.extra["object_frames"][name]
            face = math.atan2(rot[1, 0], rot[0, 0]) + math.pi / 2
            hand_yaw = self._hand()[3]
            k = min((0, 2), key=lambda k: abs(_wrap_half(face + k * math.pi / 2 - hand_yaw)))
            yaw, width = face + k * math.pi / 2, o.size[0]
        elif o.shape == "box":  # jaws across a pair of faces, the pair needing the least wrist turn
            rot = self.truth.extra["object_frames"][name]
            face = math.atan2(rot[1, 0], rot[0, 0])
            hand_yaw = self._hand()[3]
            k = min(range(4), key=lambda k: abs(_wrap_half(face + k * math.pi / 2 - hand_yaw)))
            yaw, width = face + k * math.pi / 2, (sx if k % 2 == 0 else sy)
        yield ("cmd", {"verb": "grip", "close": False})
        yield self._move(p + [0, 0, sz / 2 + 0.06], yaw)
        yield ("arrive", None)
        hy = self._hand()[3]  # the jaw axis the wrist took (yaw or yaw + pi)
        off = self.jaw - self.CLEAR_M - width / 2
        g = p + [off * math.cos(hy), off * math.sin(hy), self.grasp_z - sz / 2]
        yield self._move(g + [0, 0, self.ABOVE_M], hy)
        yield ("arrive", None)
        yield self._move(g, hy)
        yield ("arrive", None)
        yield ("cmd", {"verb": "grip", "close": True})
        yield ("sleep", self.GRIP_S)
        yield self._move(g + [0, 0, self.lift_m], hy)
        yield ("arrive", None)
        return g

    def _held(self, name: str, hand: np.ndarray) -> np.ndarray:
        """The hand point's (x, y) from the held object's centre: the hand goes to its target plus this, to set the
        object's centre on the target. Read from the truth here; an agent works it out from what its product documents
        (LeKiwi's SO-101 closes its jaws on an object against the fixed one)."""
        return hand[:2] - self.truth.pos[name][:2]

    def _put(self, name: str, region, carry_z: float, down: bool | None = None):
        """Carry the held object over its target at carry_z (or higher), lower it, let go and lift away. Returns False
        when this reference never lets go (the Clinger cheater), after holding it in place. `down` sets it down on
        the region's floor (else `set_down` decides); a region with no heights is on the floor of the room."""
        sx, sy, sz = self.objects[name].extent()
        hand = self._hand()
        below = hand[2] - self.truth.pos[name][2] + sz / 2  # the hand point's height above the object's bottom
        r = self.world.region(region)
        c = self._free_spot(r, name, max(sx, sy) / 2)
        floor = r.min[2] if len(r.min) > 2 else 0.0
        if not self.RELEASE:
            z = floor + 0.006 + below
        else:
            if down is None:
                down = self.set_down is True or (isinstance(self.set_down, list) and region in self.set_down)
            z = (floor if down else r.max[2]) + self.DROP_M + below
        yield self._move([c[0], c[1], max(z + 0.01, carry_z)])
        yield ("arrive", None)
        hand = self._hand()
        held = self._held(name, hand)
        yield self._move([c[0] + held[0], c[1] + held[1], z], hand[3])
        yield ("arrive", None)
        if not self.RELEASE:
            yield ("cmd", {"verb": "hold"})
            return False
        yield ("cmd", {"verb": "grip", "close": False})
        yield ("sleep", self.RELEASE_S)
        yield self._move([c[0] + held[0], c[1] + held[1], z + 0.06], hand[3])
        yield ("arrive", None)
        return True


def _point_segment(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """The distance from point p to the segment a-b."""
    ab = b - a
    t = 0.0 if float(ab @ ab) < 1e-18 else min(1.0, max(0.0, float((p - a) @ ab) / float(ab @ ab)))
    return float(np.linalg.norm(p - (a + t * ab)))


def _wrap_half(a: float) -> float:
    """An angle difference folded to [-pi/2, pi/2): jaw axes yaw and yaw + pi are the same grasp."""
    return (a + math.pi / 2) % math.pi - math.pi / 2
