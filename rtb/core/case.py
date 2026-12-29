"""The case file: one YAML per case, naming the world, robots, movers, objects, sentence, category, check and limits.

A case id names a world, a tier and the blocks (`h1-go`), and never the sentence: agents read file and folder names.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, model_serializer, model_validator
from pydantic_core import to_jsonable_python as plain

from ..exits import labelled
from . import yamlfile
from .checks import (
    claim_hold_s, compile_check, entities_in, first_then, leaf_args, normal_answer, regions_in, uses_answer,
)
from .materials import material
from .partial import MilestoneSpec
from .perturbations import Perturbations
from .radio import RadioSpec
from .reference_time import task_times
from .world import WorldMap

Engine = Literal["mujoco", "fake"]
# What a part of a task tests. find: a thing whose place the agent can't be told. follow: keep within a band of
# distances of a mover. cover: pass over a whole region. dock: rest on the world's mat. inspect: report what is where.
# carry: set a thing down at a place. push: move one without a gripper.
Category = Literal["go", "find", "follow", "cover", "dock", "inspect", "carry", "pickup", "push", "place"]
# What a swapped-in robot keeps of a case's robot options; `attach` is a duel's balloon and needle.
CARRIED_OPTIONS = {"camera", "attach"}
NAME = r"^[A-Za-z][A-Za-z0-9_-]*$"  # of a robot in a world
DEFAULT_HOLD_S = 3.0
SETTLE_S = 1.0  # assumed: how long after a close a robot may still take to come to rest, before its claim must hold
SIDES = ("a", "b")  # a match's two solvers, in the episode's order


class RobotSpec(BaseModel):
    """A robot in the world. A solver is driven by an agent: its entity is `robot`, or `a` and `b` in a match. A
    scripted one is part of the world, like a mover, and has an `entity` of its own."""

    model_config = ConfigDict(extra="forbid")
    name: str
    spawn: str
    offset: tuple[float, float] = (0.0, 0.0)  # metres from the spawn spot; a route is set off as much
    yaw: float = 0.0
    options: dict[str, Any] = {}  # the kit's own (a camera, a cruise height)
    entity: str = Field("robot", pattern=NAME)  # what checks, safety and the truth call it
    role: Literal["solver", "scripted"] = "solver"
    script: dict[str, Any] | None = None  # {kind: route, goal: <spot>, ...}

    def attachments(self) -> list[str]:
        """The entities its option `attach` fits it with: a match's `a/balloon`, `b/needle`."""
        return [f"{self.entity}/{name}" for name in self.options.get("attach") or []]

    def start(self, world: WorldMap):
        at = world.spot(self.spawn)
        at[:2] += self.offset
        return at

    @model_validator(mode="after")
    def _script_goes_with_the_role(self):
        if (self.role == "scripted") != (self.script is not None):
            raise ValueError(f"robot {self.name}: a scripted robot has a `script`, and the solver has none")
        if self.script is not None and (self.script.get("kind", "route") != "route" or "goal" not in self.script):
            raise ValueError(f"robot {self.name}: a script is a route, {{kind: route, goal: <spot>}} and its options")
        return self


class RosterEntry(BaseModel):
    """One robot of a case's `roster`: a team with one goal, or rivals with a goal each. Each has its own solver."""

    model_config = ConfigDict(extra="forbid")
    id: str = Field(pattern=NAME)
    robot: str
    team: str | None = None
    role: Literal["solver", "scripted"] = "solver"
    spawn: str
    offset: tuple[float, float] = (0.0, 0.0)
    yaw: float = 0.0
    options: dict[str, Any] = {}
    script: dict[str, Any] | None = None
    success: dict[str, Any] | None = None  # these three are its own, in place of the case's
    reference: dict[str, Any] = {}
    directions: str = ""

    def spec(self) -> RobotSpec:
        return RobotSpec(name=self.robot, entity=self.id, spawn=self.spawn, offset=self.offset, yaw=self.yaw,
                         options=self.options, role=self.role, script=self.script)


class MoverSpec(BaseModel):
    """A person, pet, car or small ball (`object`) that moves along the world's graph, on a schedule or by wandering.
    The seed picks where a list is given: `start`'s spots, a schedule entry's `[18, [study, kitchen]]`, and `wander`'s
    groups, one for each start spot."""

    model_config = ConfigDict(extra="forbid")
    name: str
    kind: Literal["person", "pet", "car", "object"] = "person"
    speed: float = 1.0
    start: str | list[str] | None = None
    colour: tuple[float, float, float] | None = None  # an object's; people and pets have their own
    character: str | None = None  # who a person is drawn as (rtb/places/people.py); default: by name
    schedule: list[tuple[float, str | list[str]]] = []  # (seconds from start, spot to head for)
    wander: list[str] | list[list[str]] = []
    dwell_s: tuple[float, float] = (1.0, 4.0)
    yield_m: float = 1.2  # stops when the robot's surface comes this close; 0 disables
    waits_for_robot_m: float = 0.0  # its schedule begins once the robot's surface is this close; 0: no wait
    evade_m: float = 0.0  # with the robot this close it flees, at `evade_speed` (default 1.6 * speed)
    evade_speed: float | None = None
    radius: float | None = None

    @model_validator(mode="after")
    def _has_a_place(self):
        if not (self.start or self.schedule or self.wander):
            raise ValueError(f"mover {self.name}: give start, schedule or wander")
        if any(not s for _, s in self.schedule) or any(not g for g in self.wander):
            raise ValueError(f"mover {self.name}: an empty spot or list of spots in schedule or wander")
        if self._grouped() and not (isinstance(self.start, list) and len(self.start) == len(self.wander)):
            raise ValueError(f"mover {self.name}: wander groups go one per start spot, so start must list as many")
        return self

    def _grouped(self) -> bool:
        return bool(self.wander) and isinstance(self.wander[0], list)

    def picked(self, rng) -> "MoverSpec":
        """This mover on one seed. The order of the draws is part of the seed: the start, then the schedule's spots."""
        start, wander = self.start, self.wander
        if isinstance(start, list):
            k = int(rng.integers(len(start)))
            start, wander = start[k], (wander[k] if self._grouped() else wander)
        schedule = [(t, s[int(rng.integers(len(s)))] if isinstance(s, list) else s) for t, s in self.schedule]
        return self.model_copy(update={"start": start, "schedule": schedule, "wander": wander})

    def spots(self) -> list[str]:
        """Every spot it may start at or head for, the first it may start at first."""
        named = [self.start or [], *(s for _, s in self.schedule), *self.wander]
        return [spot for s in named for spot in ([s] if isinstance(s, str) else s)]


# A knife stands handle-up in a block: only its bolster, a disc between handle and blade, rests on it. In metres:
KNIFE_BOLSTER = (0.032, 0.003)  # radius, thickness
KNIFE_BLADE = (0.03, 0.002)  # width, thickness; its length is the knife's third size
KNIFE_STAND = (0.06, 0.005)  # the block's side, and how far its top stands above the blade's tip
SHAPES_DIR = Path(__file__).resolve().parents[1] / "objects/shapes"
SHAPES: dict[str, dict] = yamlfile.load(SHAPES_DIR / "shapes.yaml")  # RTB's own shapes, each with its model
Shape = Literal[("box", "sphere", "cylinder", "knife", "asset", *SHAPES)]


class ObjectMotion(BaseModel):
    """A loose object that drives itself along the ground, while it is upright on something."""

    model_config = ConfigDict(extra="forbid")
    kind: Literal["wander_bay"] = "wander_bay"
    speed_mps: float = Field(default=0.08, gt=0.0, le=1.0)
    turn_rate_rad_s: float = Field(default=1.8, gt=0.0, le=10.0)
    bounds: tuple[float, float, float, float] | None = None  # xmin, ymin, xmax, ymax: it steers to stay inside
    avoid_points: list[tuple[float, float, PositiveFloat]] = []  # x, y, radius_m
    speed_jitter_frac: float = Field(default=0.15, ge=0.0, le=0.5)
    ramp_s: float = Field(default=0.6, ge=0.0, le=10.0)

    @model_validator(mode="after")
    def _valid_bounds(self):
        if self.bounds is not None and not (self.bounds[0] < self.bounds[2] and self.bounds[1] < self.bounds[3]):
            raise ValueError(f"object motion bounds must satisfy xmin < xmax and ymin < ymax, got {self.bounds!r}")
        return self


class ObjectSpec(BaseModel):
    """A loose object: a free body.

    `size` (m) is its full bounding size: box [sx, sy, sz] or [s]; sphere [diameter]; cylinder and cup [diameter,
    height]; knife [handle diameter, handle length, blade length]. It rests on spot `at` (of several, one that no other
    object has), moved by `offset`, turned by `yaw` (degrees), and shifted by the seed up to `jitter` (m, m, degrees).
    `velocity` sets it going once: at the start, or when the solver's robot is first within `waits_for_robot_m`, surface
    to surface."""

    model_config = ConfigDict(extra="forbid")
    name: str
    at: str | list[str]
    tags: list[str] = []  # what checks (`every`, `some`) and references group objects by
    chance: float = Field(1.0, gt=0, le=1)  # the probability that it is there at all
    shape: Shape = "box"
    size: tuple[float, ...] = (0.2, 0.2, 0.2)
    asset: str | None = None  # in place of `shape`: a Poly Haven model's name, or a file beside the case
    colour: tuple[float, float, float] = (0.2, 0.5, 0.8)  # linear RGB, 0-1
    mass: float = Field(1.0, gt=0)  # kg
    friction: float | None = None  # sliding, in place of the surface's (it may be lower)
    material: str | None = None  # of materials.yaml; None: its shape's own, or plain plastic
    offset: tuple[float, float] | dict[str, tuple[float, float]] = (0.0, 0.0)  # metres, or one for each spot
    z_offset: float = 0.0  # metres above resting height
    on_top_of: str | None = None  # an earlier object it starts on
    yaw: float = 0.0
    jitter: tuple[float, float, float] = (0.0, 0.0, 0.0)
    with_spot_of: str | None = None  # it takes the spot at the same place in its `at` as that object in its own
    velocity: tuple[float, float] | list[tuple[float, float]] | None = None  # (vx, vy) m/s; the seed picks one
    waits_for_robot_m: float = Field(0.0, ge=0)  # 0: released at the start
    motion: ObjectMotion | None = None

    @model_validator(mode="before")
    @classmethod
    def _default_shape_size(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        data = {"shape": "asset" if data.get("asset") else "box", **data}
        if "size" not in data and data["shape"] == "asset" and data.get("asset"):
            from ..places.assets import resolve_asset

            data["size"] = tuple(round(float(x), 4) for x in resolve_asset(data["asset"]).size)
        elif "size" not in data and data["shape"] in SHAPES:
            data["size"] = tuple(SHAPES[data["shape"]]["size"])
        return data

    @model_serializer(mode="wrap")
    def _omit_unset(self, handler):
        return {k: v for k, v in handler(self).items() if v is not None or k not in ("material", "motion")}

    @model_validator(mode="after")
    def _size_fits_shape(self):
        if self.material is not None:
            material(self.material)
        if self.waits_for_robot_m and self.velocity is None:
            raise ValueError(f"object {self.name}: waits_for_robot_m is when its `velocity` is given, and it has none")
        if self.velocity is not None and (self.shape == "knife" or not self.velocities()):
            raise ValueError(f"object {self.name}: a velocity is (vx, vy) or a list of them, and a knife stands in its "
                             "stand")
        if (self.shape == "asset") != (self.asset is not None):
            raise ValueError(f"object {self.name}: a 3D model is named by `asset` alone, with no other `shape`")
        if self.on_top_of == self.name:
            raise ValueError(f"object {self.name}: `on_top_of` cannot reference itself")
        n = {"box": (1, 3), "asset": (1, 3), "sphere": (1,), "cylinder": (2,), "knife": (3,)}.get(self.shape)
        n = n or (len(SHAPES[self.shape]["size"]),)
        if len(self.size) not in n or min(self.size) <= 0:
            raise ValueError(f"object {self.name}: a {self.shape} takes {' or '.join(map(str, n))} positive sizes")
        if isinstance(self.offset, dict) and sorted(self.offset) != sorted(self.spots()):
            raise ValueError(f"object {self.name}: an offset per spot names each of its spots once "
                             f"({sorted(self.spots())}), not {sorted(self.offset)}")
        return self

    def offset_at(self, spot: str) -> tuple[float, float]:
        return self.offset[spot] if isinstance(self.offset, dict) else self.offset

    def spots(self) -> list[str]:
        return [self.at] if isinstance(self.at, str) else list(self.at)

    def velocities(self) -> list[tuple[float, float]]:
        if self.velocity is None:
            return []
        return list(self.velocity) if isinstance(self.velocity, list) else [self.velocity]

    def extent(self) -> tuple[float, float, float]:
        """Full bounding size (x, y, z), before yaw."""
        s = self.size
        if self.shape == "sphere":
            return (s[0], s[0], s[0])
        if len(s) == 2:
            return (s[0], s[0], s[1])
        if self.shape == "knife":  # standing in its stand, which bounds it across
            side = max(s[0], KNIFE_STAND[0])
            return (side, side, s[1] + KNIFE_BOLSTER[1] + s[2])
        return (s[0], s[0], s[0]) if len(s) == 1 else (s[0], s[1], s[2])

    def rest_z(self) -> float:
        """How far above its spot its position rests: its centre, or a knife's handle's bottom."""
        if self.shape == "knife":
            return self.size[2] + KNIFE_STAND[1] + KNIFE_BOLSTER[1]
        return self.extent()[2] / 2

    def zspan(self, z: float) -> tuple[float, float]:
        """Its vertical extent, upright with its position at height z."""
        below = KNIFE_BOLSTER[1] + self.size[2] if self.shape == "knife" else self.extent()[2] / 2
        return (z - below, z - below + self.extent()[2])


class SafetySpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    near_miss_m: float = 0.5  # surface gap between robot and mover
    watch: list[str] | None = None  # None: every mover


class ShockSpec(BaseModel):
    """A shove: `force_n`, or `accel_g` (multiples of g, so that a light and a heavy body feel it alike), or both. With
    a `region`, `t_s` counts from when the entity is first there."""

    model_config = ConfigDict(extra="forbid")
    t_s: float = Field(default=0.0, ge=0.0)
    region: str | None = None
    entity: str = "robot"
    force_n: tuple[float, float, float] = (0.0, 0.0, 0.0)
    accel_g: tuple[float, float, float] | None = None
    duration_s: float = Field(default=0.25, gt=0.0)
    label: str = "shove"


REALISM_PROFILES: dict[str, dict[str, float]] = {
    "ideal": {},
    "lab": {
        "control_delay_ms": 25.0,
        "pose_noise_m": 0.008,
        "yaw_noise_deg": 0.8,
        "backlash_rad": 0.015,
    },
    "field": {
        "control_delay_ms": 55.0,
        "pose_noise_m": 0.025,
        "yaw_noise_deg": 2.0,
        "backlash_rad": 0.03,
        "imu_bias_drift": 0.004,
    },
    "harsh": {
        "control_delay_ms": 90.0,
        "pose_noise_m": 0.05,
        "yaw_noise_deg": 4.0,
        "backlash_rad": 0.05,
        "imu_bias_drift": 0.01,
    },
}


class Realism(BaseModel):
    """What a real robot shows that RTB leaves out unless a case asks. A part that cannot act is refused. `falls_fail`:
    tipping over, or dropping more than `safety.DROP_M`, ends the run, disqualified; without it a fall costs only the
    safety factor. `profile` sets defaults for the numbers below it."""

    model_config = ConfigDict(extra="forbid")
    falls_fail: bool = False
    profile: Literal["ideal", "lab", "field", "harsh"] | None = None
    control_delay_ms: float = Field(default=0.0, ge=0.0, le=1000.0)
    battery_sag_pct: float = Field(default=0.0, ge=0.0, le=80.0)
    backlash_rad: float = Field(default=0.0, ge=0.0, le=0.5)
    pose_noise_m: float = Field(default=0.0, ge=0.0, le=1.0)
    yaw_noise_deg: float = Field(default=0.0, ge=0.0, le=45.0)
    imu_bias_drift: float = Field(default=0.0, ge=0.0, le=0.5)
    shocks: list[ShockSpec] = []

    @model_serializer(mode="wrap")
    def _omit_defaults(self, handler):
        """An explicit zero is kept where it overrides the profile's number."""
        over = self.model_fields_set & set(REALISM_PROFILES.get(self.profile, {}))
        return {k: v for k, v in handler(self).items() if v or k in over}

    @property
    def asked(self) -> bool:
        return self != Realism()

    @property
    def physics_active(self) -> bool:
        return any(self.numbers().values()) or bool(self.shocks)

    def numbers(self) -> dict[str, float]:
        """Each number as it applies: the case's own, or the profile's, or 0."""
        own = {k: getattr(self, k) for k, field in type(self).model_fields.items() if field.annotation is float}
        said = {k: v for k, v in own.items() if k in self.model_fields_set}
        return {**dict.fromkeys(own, 0.0), **REALISM_PROFILES.get(self.profile, {}), **said}


class LimitFromReference(BaseModel):
    """A time limit of `times` the longest reference time on the case, rounded up to `round_s`, at least `floor_s`: a
    live agent needs minutes to think, whatever the body's speed."""

    model_config = ConfigDict(extra="forbid")
    times: float = Field(gt=1)
    floor_s: float = Field(60.0, gt=0)
    round_s: float = Field(10.0, gt=0)

    def limit(self, flat_s: float, t) -> float:
        """From what is known of the reference's time (`estimate.Estimate`): all of it; or from the farthest start
        alone, or only of the way there, which can but lengthen the flat limit."""
        if t.whole is not None:
            return self.of(t.whole)
        if t.farthest is not None:
            return max(flat_s, self.of(t.farthest))
        return flat_s if t.there is None else self._rounded(flat_s + t.there)

    def of(self, reference_s: float) -> float:
        return max(self.floor_s, self._rounded(self.times * reference_s))

    def _rounded(self, seconds: float) -> float:
        return math.ceil(seconds / self.round_s - 1e-9) * self.round_s


class Seeds(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dev: list[int] = Field(min_length=1)
    test: list[int] = []


class Brief(BaseModel):
    """What a live agent is told besides the sentence. Never the success check or the reference."""

    model_config = ConfigDict(extra="forbid")
    map: Literal["none", "regions", "spots"] = "none"  # regions: room boxes; spots: named places too, no routes
    text: str = ""  # standing facts, as an operator would give them
    directions: str = ""  # the way to the goal in words, with no coordinates


class MatchSide(BaseModel):
    """One side of a match: its own goal, and the reference the house runs when it plays the side."""

    model_config = ConfigDict(extra="forbid")
    success: dict[str, Any]
    reference: dict[str, Any] = {}


class Match(BaseModel):
    """Two solvers in one world, `a` and `b`. In a race each has the same kind of goal, and a contact with the other
    costs; in a duel each side's goal is the other, and meeting is free. The first side whose success holds wins; both
    at one tick, or neither, is a draw."""

    model_config = ConfigDict(extra="forbid")
    kind: Literal["race", "duel"]
    decides: Literal["first_success"]
    sides: dict[Literal["a", "b"], MatchSide] = Field(min_length=2)


class Task(BaseModel):
    """One of the tasks that a case gives one after another, in a world that runs on through all of them."""

    model_config = ConfigDict(extra="forbid")
    say: str  # given once the task before it is over, and not before
    category: Category
    success: dict[str, Any]
    brief: Brief = Brief()  # a later task's directions start where the task before it ends
    needs_sight: bool = False
    milestones: list[MilestoneSpec] = []
    limit_s: float = Field(gt=0, allow_inf_nan=False)  # from when this task is given
    hold_s: float | None = None  # None: the case's
    reference: dict[str, Any] = {}  # starts from where the robot stands
    limit_from_reference: LimitFromReference | None = None  # in place of the case's


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    engine: Engine = "mujoco"
    world: str
    robots: list[RobotSpec] = Field(min_length=1)  # `robot:` in a file is short for the solver alone
    movers: list[MoverSpec] = []
    objects: list[ObjectSpec] = []
    say: str
    category: list[Category] = Field(min_length=1)  # one for each part of the success check's first `then`
    brief: Brief = Brief()
    needs_sight: bool = False  # only looking finds the goal
    # Each answer, with the check that makes it right. The agent is told the answers and never the checks.
    answer: dict[str, dict[str, Any]] = {}
    success: dict[str, Any]
    safety: SafetySpec = SafetySpec()
    realism: Realism = Realism()
    perturbations: Perturbations | None = None  # changes of the physics that the seed draws
    milestones: list[MilestoneSpec] = []  # partial credit
    limit_s: float = Field(gt=0, allow_inf_nan=False)  # or the fallback where the reference has no time
    limit_from_reference: LimitFromReference | None = None
    hold_s: float = Field(DEFAULT_HOLD_S, ge=0)  # after an agent's close the success check must hold this long more
    seeds: Seeds
    reference: dict[str, Any] = {}  # hidden from agents
    # Tiers 2 and up: tasks given one at a time, the next when the one before is closed or over its limit.
    tasks: list[Task] | None = Field(None, min_length=2)
    part: int | None = None  # on a view of one task (`leg`): which, from 0
    match: Match | None = None  # the case's `success` is then the `any` of its sides'
    roster: list[RosterEntry] | None = None  # in place of `robots`
    topology: Literal["per_robot"] = Field("per_robot", exclude=True)  # a solver for each robot of the roster
    radio: RadioSpec | None = None
    side: str | None = None  # on one side's view (`sides`): its entity

    @model_serializer(mode="wrap")
    def _unused_unsaid(self, handler):
        unused = ("realism", "perturbations", "milestones", "roster", "radio")
        return {k: v for k, v in handler(self).items() if v or k not in unused}

    @model_validator(mode="before")
    @classmethod
    def _whole(cls, data):
        """`robot`, `roster`, `match` and `tasks` give other fields, which are derived here. A saved case has both, and
        they must agree."""
        given, derived = dict(data), {}
        if given.get("roster") is not None:
            roster = [RosterEntry.model_validate(e) for e in given["roster"]]
            goals = [e.success for e in roster if e.success is not None]
            derived["robots"] = [e.spec().model_dump() for e in roster]
            if goals and "success" not in given:
                given["success"] = goals[0] if len(goals) == 1 else {"any": goals}
        if "robot" in given:
            if "robots" in given or derived:
                raise ValueError("give `robot` (the solver alone) or `robots` or `roster`, not both")
            given["robots"] = [given.pop("robot")]
        if given.get("match"):
            if given.get("roster") or given.get("tasks"):
                raise ValueError("a match has its own two sides, with one task each: no `roster` and no `tasks`")
            sides = Match.model_validate(given["match"]).sides
            derived |= {"success": {"any": [sides[e].success for e in SIDES]}, "reference": {}}
        if given.get("tasks"):
            tasks = [Task.model_validate(t) for t in given["tasks"]]
            derived |= {"say": tasks[0].say, "category": [t.category for t in tasks],
                        "success": {"then": [t.success for t in tasks]}, "brief": tasks[0].brief.model_dump(),
                        "needs_sight": any(t.needs_sight for t in tasks), "limit_s": sum(t.limit_s for t in tasks),
                        "reference": {}}
        for key, value in derived.items():
            if key in given and plain(given[key]) != plain(value):
                raise ValueError(f"a case with a `match`, `tasks` or a `roster` gives no `{key}` of its own: each "
                                 f"side, task or robot gives it")
        return {**given, **derived}

    @model_validator(mode="after")
    def _holds_together(self):
        def refuse(why: str):
            raise ValueError(f"case {self.id}: {why}")

        solvers = [r for r in self.robots if r.role == "solver"]
        entities = [r.entity for r in self.robots]
        if len(set(entities)) != len(entities):
            refuse(f"each robot needs an entity of its own, got {entities}")
        if self.realism.falls_fail and self.engine != "mujoco":
            refuse(f"realism's falls_fail fails a run at its robot's fall, and the {self.engine} engine's robots never "
                   f"fall: it runs on mujoco")
        normal = [normal_answer(k) for k in self.answer]
        if self.answer and (len(normal) < 2 or len(set(normal)) != len(normal) or "" in normal):
            refuse(f"give at least two answers, each different from the others once case, spaces and a leading 'the' "
                   f"are set aside; got {list(self.answer)}")
        if self.match is None:
            if self.roster is None and [r.entity for r in solvers] != ["robot"]:
                refuse(f"it has one solver, whose entity is `robot`, but for a `roster` or a `match`; got "
                       f"{[r.entity for r in solvers]}")
            if not solvers:
                refuse("a roster has at least one robot that a solver drives")
            return self
        if sorted(r.entity for r in solvers) != sorted(SIDES) or len({r.name for r in solvers}) != 1:
            refuse(f"a match has two solvers, `a` and `b`, of one kit (two kits want two timesteps in one world); got "
                   f"{ {r.entity: r.name for r in solvers} }")
        if self.limit_from_reference is not None:
            refuse("a match runs to its `limit_s`, one for both sides: its sides' baselines give no limit")
        if waits := [x.name for x in (*self.movers, *self.objects) if x.waits_for_robot_m]:
            # the engine measures that distance from the first robot, side a, alone
            refuse(f"{', '.join(waits)}: `waits_for_robot_m` waits for the one solver's robot, and a match has two")
        return self

    @property
    def solver_entities(self) -> tuple[str, ...]:
        return tuple(r.entity for r in self.robots if r.role == "solver")

    @property
    def is_multi_robot(self) -> bool:
        """Whether its solvers are named sides, which a roster's are even when it has one."""
        return self.match is not None or self.roster is not None

    @property
    def cooperative(self) -> bool:
        """Whether the solvers share one goal."""
        if self.roster is None:
            return False
        solvers = [e for e in self.roster if e.role == "solver"]
        return all(e.success is None for e in solvers) and len({e.team for e in solvers} - {None}) <= 1

    @property
    def robot(self) -> RobotSpec:
        """The solver's spec; on a side's view, that side's."""
        if self.side is None and len(self.solver_entities) > 1:
            raise ValueError(f"case {self.id} has several solvers ({', '.join(self.solver_entities)}): each side's "
                             f"view (`Case.sides`) has its own robot")
        return next(r for r in self.robots if r.entity == (self.side or self.solver_entities[0]))

    @property
    def kit(self) -> str:
        """The solver's robot; of several, the first's."""
        return next(r.name for r in self.robots if r.entity == (self.side or self.solver_entities[0]))

    def sides(self) -> list["Case"]:
        """The case as each solver has it: one view per solver of a match or roster, else the case itself."""
        if self.side is not None or not self.is_multi_robot:
            return [self]
        if self.match is not None:
            own = {e: self.match.sides[e] for e in SIDES}
            return [self.model_copy(update={"side": e, "success": s.success, "reference": s.reference})
                    for e, s in own.items()]
        return [self.model_copy(update={
            "side": e.id, "success": self.success if e.success is None else e.success,
            "reference": e.reference or self.reference,
            "brief": self.brief.model_copy(update={"directions": e.directions or self.brief.directions})})
            for e in self.roster if e.role == "solver"]

    @property
    def scripted(self) -> list[RobotSpec]:
        return [r for r in self.robots if r.role == "scripted"]

    def scripted_views(self) -> list["Case"]:
        """A view for each scripted robot, to validate and drive its route."""
        return [self.model_copy(update={"side": r.entity, "reference": r.script}) for r in self.scripted]

    def with_robot(self, name: str) -> "Case":
        """Robot `name` in place of every solver's. Options belong to a body, so only `CARRIED_OPTIONS` stay."""
        return self._solvers_with(lambda r: {
            "name": name, "options": {k: v for k, v in r.options.items() if k in CARRIED_OPTIONS}})

    def with_options(self, options: dict) -> "Case":
        return self._solvers_with(lambda r: {"options": {**r.options, **options}})

    def _solvers_with(self, changes) -> "Case":
        return self.model_copy(update={"robots": [r.model_copy(update=changes(r)) if r.role == "solver" else r
                                                  for r in self.robots]})

    def model_copy(self, *, update: dict[str, Any] | None = None, deep: bool = False) -> "Case":
        """A copy whose fields still agree: `limit_s` is every task's too, and drops a limit from the reference time;
        `robot`, no field of pydantic's, is the lone solver among `robots`; and a roster has what its robots have."""
        update = dict(update or {})
        if "limit_s" in update:
            update.setdefault("limit_from_reference", None)
        shared = {k: update[k] for k in ("limit_s", "limit_from_reference") if k in update}
        if self.tasks and "tasks" not in update and shared:
            update["tasks"] = tasks = [t.model_copy(update=shared) for t in self.tasks]
            update["limit_s"] = sum(t.limit_s for t in tasks)
        if "robot" in update:
            (solver,) = self.solver_entities
            update["robots"] = [update["robot"] if r.entity == solver else r for r in self.robots]
            del update["robot"]
        if "robots" in update and self.roster is not None:
            of = {r.entity: r for r in update["robots"]}
            update.setdefault("roster", [e.model_copy(update={"robot": of[e.id].name, "options": of[e.id].options})
                                         for e in self.roster if e.id in of])
        return super().model_copy(update=update, deep=deep)

    @property
    def claim_window_s(self) -> float:
        """How long the world runs on after a close or a limit to judge the claim: SETTLE_S, then the longest hold."""
        return SETTLE_S + max(self.hold_s, claim_hold_s(self.success))

    def leg(self, i: int) -> "Case":
        """Task `i` as a case of that task alone, in the same world."""
        t = self.tasks[i]
        return super().model_copy(update={
            "tasks": None, "part": i, "say": t.say, "category": [t.category], "success": t.success, "brief": t.brief,
            "needs_sight": t.needs_sight, "limit_s": t.limit_s, "reference": t.reference,
            "milestones": t.milestones or (self.milestones if i == 0 else []),  # the case's are its first task's
            "hold_s": self.hold_s if t.hold_s is None else t.hold_s})

    def legs(self) -> list["Case"]:
        return [self] if not self.tasks else [self.leg(i) for i in range(len(self.tasks))]

    def limits(self) -> list[float]:
        """Each task's time limit (s) with this robot, from when the task is given.

        With `limit_from_reference` it is that many times the reference's recorded time, or else the map's
        (rtb/core/estimate.py); where only the way there is known, `limit_s` with that time on top. **It is the longest
        of any seed**, since the prompt states it: a seed's own would tell the agent how far away the thing is."""
        if self.part is not None:
            raise ValueError(f"case {self.id}: task {self.part}'s limit is its case's to give (`limits`)")
        legs = self.legs()
        forms = [t.limit_from_reference or self.limit_from_reference for t in self.tasks or [self]]
        if self.is_multi_robot or not any(forms):
            return [leg.limit_s for leg in legs]
        from .estimate import Estimate, estimates  # it imports this module

        recorded = task_times(self)

        def on(seed: int) -> list[float]:
            times = [Estimate(t) for t in recorded[seed]] if seed in recorded else estimates(self, seed)
            return [leg.limit_s if form is None else form.limit(leg.limit_s, t)
                    for leg, form, t in zip(legs, forms, times)]

        # a list, not `map`: a StopIteration inside one would end the zip early and make the limit 0
        by_seed = [on(seed) for seed in sorted({*self.seeds.dev, *self.seeds.test, *recorded})]
        return [max(each) for each in zip(*by_seed, strict=True)]

    def limit(self) -> float:
        """The longest (s) an episode with this robot can take: each task's limit, and the claim judged between two."""
        return sum(self.limits()) + sum(leg.claim_window_s for leg in self.legs()[:-1])

    def with_limit(self, seconds: float | None = None, *, time_scale: float | None = None) -> "Case":
        """Sets or scales the limits. The claim windows stay as they are."""
        if seconds is None and time_scale is None:
            return self
        if seconds is not None and time_scale is not None:
            raise ValueError("choose either limit_s or time_scale")
        case = self.timed(time_scale) if seconds is None else self.model_copy(update={"limit_s": float(seconds)})
        limits = [leg.limit_s for leg in case.legs()]
        if not math.isfinite(sum(limits)) or min(limits) <= 0:
            given = "limit_s" if time_scale is None else "time_scale"
            raise ValueError(f"{given} makes the time limits {limits}: each is a positive number of seconds")
        return case

    def timed(self, scale: float = 1.0) -> "Case":
        """The case with its limits for this robot, times `scale`, as its own `limit_s`: what a prompt names."""
        limits = [limit * scale for limit in self.limits()]
        tasks = self.tasks and [t.model_copy(update={"limit_s": limit, "limit_from_reference": None})
                                for t, limit in zip(self.tasks, limits)]
        return self.model_copy(update={"tasks": tasks, "limit_s": sum(limits)})

    def hands(self) -> list[str]:
        """The solver arms' hand points: `hand` for a lone solver, `<entity>/hand` in a roster, none in a match."""
        if self.match is not None:
            return []
        return ["hand" if e == "robot" else f"{e}/hand" for e in self.solver_entities]

    def entities(self) -> set[str]:
        """Every name a check may use."""
        robots = {r.entity for r in self.robots} | set(self.attachments())
        return set(self.hands()) | robots | {m.name for m in self.movers} | {o.name for o in self.objects}

    def attachments(self) -> dict[str, str]:
        return {e: r.entity for r in self.robots for e in r.attachments()}

    def check_names(self, world: WorldMap) -> list[str]:
        """What the case names that its world or its own entities lack, or that is of the wrong kind."""
        robots, objects = {r.entity for r in self.robots}, {o.name for o in self.objects}
        props = {str(p["name"]) for p in (world.extra.get("place") or {}).get("props") or [] if p.get("name")}
        known = self.entities() | props | {f"{n}/handle" for n in props}
        trees = [self.success, *self.answer.values(), *(m.check for m in self.milestones),
                 *(m.check for t in self.tasks or [] for m in t.milestones)]
        spots = [r.spawn for r in self.robots] + [s for thing in (*self.objects, *self.movers) for s in thing.spots()]
        regions = [r for t in trees for r in regions_in(t)] + [s.region for s in self.realism.shocks if s.region]
        names = [*self.hands(), *(r.entity for r in self.robots), *(m.name for m in self.movers),
                 *(o.name for o in self.objects)]
        missing = {f"spot {s}" for s in spots if s not in world.spots}
        missing |= {f"region {r}" for r in regions if r not in world.regions}
        missing |= {f"unique name ({n} is used twice)" for n in names if names.count(n) > 1}
        missing |= {f"entity {e}" for t in trees for e in entities_in(t) if e not in known}
        missing |= {f"watched entity {e}" for e in self.safety.watch or [] if e not in known}
        missing |= {f"shoved robot or object {s.entity}" for s in self.realism.shocks if s.entity not in robots | objects}
        for leaf, key, kind, what in (
                ("motors_stopped", "entity", robots, "robot entity ({} is no robot, and motors_stopped names a robot)"),
                ("parked", "entity", robots, "robot entity ({} is no robot, and parked names a robot)"),
                ("in_view", "by", robots, "in_view observer ({} is no robot, and in_view's `by` names one)"),
                ("held", "by", robots, "holder ({} is no robot, and held's `by` names one)"),
                ("held", "entity", objects, "held object ({} is no loose object, and held's `entity` names one)")):
            missing |= {what.format(e) for t in trees for e in entities_in(t, leaf, key) if e in known - kind}
        missing |= {f"robot entity ({a['entity']} is no robot, and an inside with_offset moves with a robot's start)"
                    for t in trees for a in leaf_args(t, "inside")
                    if a.get("with_offset") and a["entity"] in known - robots}
        missing |= {f"in_view target ({a['entity']} is a robot, and in_view looks for another entity)"
                    for t in trees for a in leaf_args(t, "in_view")
                    if a.get("entity") in robots and a.get("by") in (None, a["entity"])}
        from .references import KINDS, kind  # they import this module, by way of `agents`

        for view in self.sides():
            if self.roster is None or view.reference:
                missing |= set(kind(view).unknown_names(view, world))
        for view in self.scripted_views():
            missing |= set(KINDS["route"].unknown_names(view, world))
        return sorted(missing)


def says_name(text: str, name: str) -> bool:
    """Whether a text has `name` as a word of its own, in any case: no sentence an agent reads may name a mover."""
    return re.search(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", text, re.IGNORECASE) is not None


def load_case(named: str | Path, world: WorldMap | None = None) -> Case:
    """A case, by what `CaseArg` takes, validated against its world. The short form is expanded here, so nothing after
    this knows which it was."""
    from . import compose  # these import this module
    from .case_arg import CaseArg, names_in_case

    arg = CaseArg.of(named)
    if arg.chain is not None:
        data = compose.parse(arg.chain, world)
    else:
        data = yamlfile.load(arg.source)
        if not isinstance(data, dict):
            raise ValueError(f"{arg.source}: a case is a mapping of its fields")
        for part, key, inside in names_in_case(data):  # from the file that names it, so that a task's folder can move
            if (path := (arg.source.parent / part[key]).resolve()).joinpath(inside).is_file():
                part[key] = str(path)
        if "~" in str(data.get("id", "")):
            raise ValueError(f"case {data.get('id')}: a case file's `id` has no `~`: that marks the id made for a "
                             f"chain's text, so that a chain never reads a file's baseline")
    composed = compose.is_short(data)
    if composed:
        if not isinstance(data.get("world"), str):
            raise ValueError(f"case {data.get('id')}: a case names its `world`")
        try:
            world = world or compose.world_named(data["world"])
            data = compose.expand(data, world)
        except ValueError as e:
            raise ValueError(f"chain {arg.chain!r}: {e}" if arg.chain else str(e)) from None
    case = Case.model_validate(data)
    with labelled(f"case {case.id}"):
        _agrees(case, world or WorldMap.load(case.world), composed)
    return case


def _agrees(case: Case, world: WorldMap, composed: bool) -> None:
    """What takes the case's world, or its checks compiled."""
    if case.part is not None:
        raise ValueError("a case file gives no `part`: it marks one task of a case in the making")
    if case.side is not None:
        raise ValueError("a case file gives no `side`: it marks one side's view of a match")
    if missing := sorted({m for leg in (case, *case.legs()) for m in leg.check_names(world)}):
        raise ValueError(f"unknown {', '.join(missing)}")
    if len(case.objects) > 1:
        from .placement import object_starts  # it imports this module

        for seed in dict.fromkeys(case.seeds.dev + case.seeds.test):
            object_starts(case, world.for_seed(seed), seed)
    for i, told in enumerate(case.tasks or [case], 1):
        named = sorted(m.name for m in case.movers
                       if any(says_name(text, m.name) for text in (told.say, told.brief.text, told.brief.directions)))
        if named and composed:  # a test holds the files under cases/ to it
            raise ValueError(f"{f'task {i}' if case.tasks else 'its task'} names {', '.join(named)} in what it tells "
                             f"the agent ({told.say!r}, or its brief), and no sentence an agent reads names a mover: "
                             f"give the mover another name, or say it another way")

    def compiled(label: str, tree: dict):
        try:
            return compile_check(tree, world)
        except (TypeError, KeyError, ValueError) as e:
            raise ValueError(f"{label} check is malformed: {e}") from None

    for i, task in enumerate(case.tasks or [], 1):
        if uses_answer(task.success):
            raise ValueError(f"task {i} asks a question (`answered`), which a case with `tasks` does not take yet: an "
                             f"Inspect is a case of its own")
        if first_then(compiled(f"task {i}'s success", task.success)) is not None:
            raise ValueError(f"task {i} has parts of its own (`then`): give each as a task")
    for name, tree in case.answer.items():
        compiled(f"answer {name!r}", tree)
    if uses_answer(case.success) != bool(case.answer) or any(uses_answer(t) for t in case.answer.values()):
        raise ValueError("a case that asks a question gives its `answer` and checks it with `answered` in its success "
                         "check, and one that asks none does neither")
    for view in case.sides():
        then = first_then(compiled("success", view.success))
        parts = len(then.parts) if then is not None else 1
        if case.roster is None and len(case.category) != parts:
            of = "" if view.side is None else f" of side {view.side}"
            raise ValueError(f"category names {len(case.category)} parts and the success check{of} has {parts}: give "
                             f"one category per part of its first `then`, or one for a check without")
        if case.match is not None:
            from .references import SIDE_KINDS, kind

            if not kind(view).drives_sides:
                raise ValueError(f"side {view.side}'s reference is of kind {view.reference.get('kind')!r}, which "
                                 f"drives a lone solver only; a side's is one of {SIDE_KINDS}")
