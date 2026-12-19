"""The case file: one YAML per case, naming the world, robot, movers, objects, sentence, category, check and limits.

Case ids name a world, a tier and the blocks (`h1-go`, `o1-find`); the sentence never appears in file or folder names,
because agents read names. A versus case (`match`) names a world and itself (`sv-race-air`).
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_serializer,
    model_validator,
)

from . import yamlfile
from .checks import (
    compile_check,
    entities_in,
    first_then,
    leaf_args,
    normal_answer,
    regions_in,
    uses_answer,
)
from .metrics import validate_metric_names
from .partial import MilestoneSpec
from .perturbations import Perturbations
from .radio import RadioSpec
from .reference_time import task_times
from .roster import Roster, RosterEntry, Topology
from .world import WorldMap

Engine = Literal["mujoco", "fake"]
# Body dynamics and camera calibration are independent choices. A case can
# use measured actuator and sensor models while setting its own camera rate.
Physics = Literal["basic", "calibrated"]
Look = Literal["basic", "calibrated"]
# What a part of a case's task tests; what a robot needs to attempt each is in
# rtb/core/categories.py:
# - go: reach a named place (a room, a door, a landmark that stays put) and stop there;
# - find: find a thing whose place cannot be told (put there by the seed, or moving) and stay by it, seeing it;
# - follow: keep with a moving person or pet, within a distance band, and wait where they stop;
# - cover: pass the robot's tool or view over a whole region (a cleaning pass over a floor, a survey from the air);
# - dock: end at rest on the world's mat; a flyer lands on it;
# - inspect: visit places and report what is there;
# - carry: pick a small object up and set it down at a place;
# - pickup: pick a small object up and hold it;
# - push: move an object by pushing it, with no gripper.
Category = Literal["go", "find", "follow", "cover", "dock", "inspect", "carry", "pickup", "push", "place"]
# robot options a swapped-in robot keeps: the camera, and what the case fits it with (`attach`: a duel's balloon and
# needle, which each kit mounts where its own body allows)
CARRIED_OPTIONS = {"camera", "attach"}
DEFAULT_HOLD_S = 3.0  # how long the world runs on after an agent's close, with no commands, while its claim is checked
# How long after an agent's close the robot may still take to come to rest where it is: a K1 still coasting at
# 0.14 m/s, a drone since retired 5 cm off the floor when the close came (house runs, 25-26 October), each failed by
# 0.1-0.2 s and then held for the whole window. The claim's condition must hold from then on.
SETTLE_S = 1.0
SIDES = ("a", "b")  # the entities of a match's two solvers, in the order the episode keeps them


class RobotSpec(BaseModel):
    """A robot in the world. The solver is the one an agent controls, and its entity is `robot` (and `hand`, an arm's),
    or in a match, where each of two agents controls one, `a` and `b`; a scripted robot is part of the world, like a
    mover, and goes by an `entity` of its own."""

    model_config = ConfigDict(extra="forbid")
    name: str
    spawn: str
    # Where it starts from its spawn spot, in metres along the world's x and y: a match's two robots side by side at one
    # spot. A route reference flies the spot's route set off by as much (rtb/core/references/route.py), so each keeps
    # its offset all the way: the two lanes of a race are one route, the same length.
    offset: tuple[float, float] = (0.0, 0.0)
    yaw: float = 0.0
    options: dict[str, Any] = {}  # adapter options (a camera, a cruise height, the physics device)
    entity: str = "robot"  # what checks, safety and the truth call it
    role: Literal["solver", "scripted"] = "solver"
    script: dict[str, Any] | None = None  # a scripted robot's route: {kind: route, goal: <spot>, ...} (RouteReference)

    def attachments(self) -> list[str]:
        """The entities of what its option `attach` fits it with, each `<entity>/<name>` (rtb/mujoco/attachments.py):
        a match's `a/balloon`, `b/needle`. Which names its kit offers, the kit says when it is built."""
        names = self.options.get("attach") or []
        return [f"{self.entity}/{n}" for n in names] if isinstance(names, list) else []

    def start(self, world: WorldMap):
        """Where it starts: its spawn spot, with the spot's height, set off by `offset`."""
        at = world.spot(self.spawn)
        at[:2] += self.offset
        return at

    @model_validator(mode="after")
    def _script_goes_with_the_role(self):
        if (self.role == "scripted") != (self.script is not None):
            raise ValueError(f"robot {self.name}: a scripted robot has a `script`, and the solver has none")
        if self.role == "scripted":
            if self.entity in ("robot", "hand"):
                raise ValueError(f"robot {self.name}: a scripted robot needs an `entity` of its own, not "
                                 f"{self.entity!r}")
            if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", self.entity):
                raise ValueError(f"robot {self.name}: invalid scripted entity ID {self.entity!r}")
            if self.script.get("kind", "route") != "route" or "goal" not in self.script:
                raise ValueError(f"robot {self.name}: a script is a route, {{kind: route, goal: <spot>}} and its "
                                 f"options")
        return self


class MoverSpec(BaseModel):
    """A person, pet, car or object that moves along the world's graph on a schedule or by wandering.

    An object is a small thing lying on the ground (a ball), drawn and collided as a ball of its radius; it may stay
    put (no schedule or wander; set yield_m: 0).

    Per seed, three places may take a list, and the seed picks (from the mover's own generator, which draws only for
    the lists a spec has, so one with none keeps its stream): `start`, a list of spots; a `schedule` entry's spot,
    `[18, [study, kitchen]]`; and `wander`, a list of groups, one per start spot in the same order, so the mover
    wanders the group of the start its seed picked: start [bedroom, study], wander [[bedroom, hall], [study, hall]]."""

    model_config = ConfigDict(extra="forbid")
    name: str
    kind: Literal["person", "pet", "car", "object"] = "person"
    speed: float = 1.0
    start: str | list[str] | None = None
    colour: tuple[float, float, float] | None = None  # how it is drawn (an object; people and pets have their own)
    character: str | None = None  # the camera's character for a person (rtb/blender/people.py); default: by name
    schedule: list[tuple[float, str | list[str]]] = []  # (seconds from start, spot): head there at that time
    wander: list[str] | list[list[str]] = []  # spots to wander between, with seeded dwell times; or one group per start
    dwell_s: tuple[float, float] = (1.0, 4.0)
    yield_m: float = 1.2  # step aside when the robot comes this close (surface gap); 0 disables
    # Stay at the start until the robot first comes this close (surface gap); the schedule's times and the dwells then
    # count from that moment, as a person asked to lead waits for the robot to come up. 0: set off at once.
    waits_for_robot_m: float = 0.0
    # Active evasion: when >0 and the solver robot comes within `evade_m` (horizontal m), the mover cancels dwell,
    # accelerates to `evade_speed` (default 1.6 * speed), and dynamically re-routes away from the pursuer.
    evade_m: float = 0.0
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
        """This mover on one seed: a copy with every per-seed choice made, by `rng` (the mover's seeded generator).
        The start comes first, then the schedule's spots in order; a wander group follows the start. A spec with no
        list draws nothing."""
        start, wander = self.start, self.wander
        if isinstance(start, list):
            k = int(rng.integers(len(start)))
            start, wander = start[k], (wander[k] if self._grouped() else wander)
        schedule = [(t, s[int(rng.integers(len(s)))] if isinstance(s, list) else s) for t, s in self.schedule]
        return self.model_copy(update={"start": start, "schedule": schedule, "wander": wander})

    def first_spot(self) -> str:
        """Where it starts: with a list of start spots, the first (`picked` makes the seed's choice)."""
        if isinstance(self.start, list):
            return self.start[0]
        if self.start:
            return self.start
        if self.schedule:
            s = self.schedule[0][1]
            return s if isinstance(s, str) else s[0]
        return self.wander[0]

    def spots(self) -> list[str]:
        """Every spot it names."""
        starts = self.start if isinstance(self.start, list) else ([self.start] if self.start else [])
        named = [s for _, s in self.schedule] + list(self.wander)
        return starts + [x for s in named for x in ([s] if isinstance(s, str) else s)]


# A knife (`shape: knife`) stands handle-up in a stand of its own, a block on the floor its blade passes into: only the
# bolster, a thin disc between the handle and the blade, rests on the block's top. The parts its `size` does not give:
KNIFE_BOLSTER = (0.032, 0.003)  # the bolster's radius and thickness (m)
KNIFE_BLADE = (0.03, 0.002)  # the blade's width and thickness (m), its length the knife's third size
KNIFE_STAND = (0.06, 0.005)  # the block's side (m, square), and how far its top stands above the blade's tip


class ObjectMotion(BaseModel):
    """Self-propelled ground-contact motion for a loose free-body object (e.g. autonomous tabletop micro-AGV).

    Propulsion and steering forces are applied ONLY while the body is upright and resting on a supporting surface
    (`touching_static`); lifting the object cleanly cuts drive force to zero.
    """

    model_config = ConfigDict(extra="forbid")
    kind: Literal["wander_bay"] = "wander_bay"
    speed_mps: float = Field(default=0.08, gt=0.0, le=1.0)
    turn_rate_rad_s: float = Field(default=1.8, gt=0.0, le=10.0)
    bounds: tuple[float, float, float, float] | None = None  # [xmin, ymin, xmax, ymax] soft steering bay
    avoid_points: list[tuple[float, float, float]] = Field(default_factory=list)  # [(x, y, radius_m), ...]
    speed_jitter_frac: float = Field(default=0.15, ge=0.0, le=0.5)
    ramp_s: float = Field(default=0.6, ge=0.0, le=10.0)

    @model_validator(mode="after")
    def _valid_bounds(self):
        if self.bounds is not None:
            x0, y0, x1, y1 = self.bounds
            if not (x0 < x1 and y0 < y1):
                raise ValueError(f"object motion bounds must satisfy xmin < xmax and ymin < ymax, got {self.bounds!r}")
        for pt in self.avoid_points:
            if pt[2] <= 0.0:
                raise ValueError(f"object motion avoid_points radius must be > 0, got {pt!r}")
        return self


class ObjectSpec(BaseModel):
    """A loose object: a free body the engine moves when something pushes or grips it, and the camera draws.

    `size` is the full bounding size: box [sx, sy, sz] (or [s]); sphere [diameter]; cylinder [diameter, height],
    upright; cup [diameter, height], a cylinder the camera draws with a dark inside (it is solid to the engine); knife
    [handle diameter, handle length, blade length], standing handle-up in its stand (`KNIFE_STAND`), its handle a
    cylinder, its blade a flat steel bar below the bolster (`KNIFE_BOLSTER`, `KNIFE_BLADE`); its position is the
    handle's bottom, where it meets the bolster, and its mass is the whole knife's. It
    rests at spot `at` (on the spot's height, so a spot on a counter puts it on the counter), moved by `offset` (dx, dy metres:
    a place beside a spot, where a new spot would be a node every route near it starts from; or a map giving each of
    its spots its own, hv-knife's stray knife standing beside whichever spot the seed draws), turned by `yaw`
    (degrees), and each seed shifts it by up to `jitter` (dx, dy metres, dyaw degrees) from there, so a memorised
    motion cannot win. `kind` is a label only. `friction`, when given, is the contact's sliding friction in place of
    the surface's (MuJoCo priority 1), so an object can be slicker than the floor's 1.0.

    Per seed, too: `at` may list spots, and the seed picks one no other object has taken; `chance` (below 1) is the
    probability the object is there at all. `tags` group objects for checks (`every`, `some`) and references.

    `velocity` sets it going: (vx, vy), metres a second along the world's axes, given to it once, when it is released
    (a ball set rolling: a sphere is given the spin of a ball that rolls and does not slide), or a list of such, of
    which the seed picks one (`placement.object_velocities`), so which way it goes cannot be memorised. It is released
    at the start, or with `waits_for_robot_m` when the solver's robot first comes that close to it, surface to
    surface, as a mover waits (`MoverSpec.waits_for_robot_m`): a live agent's cold start is over before anything a
    case turns on moves. Until then it lies where the seed put it. The engine does it (rtb/mujoco/objects.py's
    `Releases`) and the truth says when (`State.object(name, "released_t")`)."""

    model_config = ConfigDict(extra="forbid")
    name: str
    at: str | list[str]
    kind: str = "box"
    tags: list[str] = []
    chance: float = Field(1.0, gt=0, le=1)
    shape: Literal[
        "box", "sphere", "cylinder", "cup", "knife", "cutlery",
        "fork", "spoon", "dinner_knife", "plate", "bowl", "christmas_tree", "agv_shuttle", "mesh", "asset",
    ] = "box"
    size: tuple[float, ...] = (0.2, 0.2, 0.2)
    mesh_package: str | None = None  # for shape="mesh": imported object package dir or .obj/.stl/.glb path
    asset: str | None = None  # for shape="asset": Poly Haven model ID (e.g. `food_apple_01`) or `.glb`/`.gltf` path
    colour: tuple[float, float, float] = (0.2, 0.5, 0.8)  # linear RGB, 0-1
    mass: float = Field(1.0, gt=0)  # kg
    friction: float | None = None  # sliding friction, replacing the surface's (it may be lower); None: the default
    # Physical material class (e.g. `steel_smooth`, `ceramic_glossy`, `wood`, `cardboard`, `pla_plastic`,
    # `rubber_grip`) or PBR preset name. Drives pairwise contact tribology (`rtb/core/materials.py`) and PBR look.
    material: str | None = None
    # from the spot, before the jitter; or each of its spots' own (a map with every spot `at` lists)
    offset: tuple[float, float] | dict[str, tuple[float, float]] = (0.0, 0.0)
    z_offset: float = 0.0  # optional vertical lift (m) above resting height (e.g. stacked objects)
    on_top_of: str | None = None  # optional earlier object name to rest cleanly on top of at t=0
    yaw: float = 0.0
    jitter: tuple[float, float, float] = (0.0, 0.0, 0.0)
    # With `at` a list: take the spot at the same place in this list as the named object took in its own, so a pair is
    # drawn together (the hunt's two pads, each as far from one start as the other from the other: rtb/core/placement.py)
    with_spot_of: str | None = None
    # set going when released: (vx, vy) m/s along the world's axes, or several, of which the seed picks one
    velocity: tuple[float, float] | list[tuple[float, float]] | None = None
    waits_for_robot_m: float = Field(0.0, ge=0)  # released when the robot first comes this close; 0: at the start
    motion: ObjectMotion | None = None  # optional continuous ground-contact propulsion (e.g. autonomous micro-AGV)

    @model_validator(mode="before")
    @classmethod
    def _default_shape_size(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        if out.get("asset") and "shape" not in out:
            out["shape"] = "asset"
        if "size" in out:
            return out
        shape = out.get("shape", "box")
        defaults: dict[str, tuple[float, ...]] = {
            "fork": (0.19, 0.024, 0.012),
            "spoon": (0.19, 0.032, 0.014),
            "dinner_knife": (0.21, 0.020, 0.012),
            "plate": (0.24, 0.018),
            "bowl": (0.15, 0.065),
            "christmas_tree": (1.15, 2.30),
            "agv_shuttle": (0.090, 0.056, 0.030),
            "mesh": (0.08, 0.08, 0.08),
            "asset": (0.10, 0.10, 0.10),
        }
        if shape == "asset" and isinstance(out.get("asset"), str):
            try:
                from ..places.assets import asset_bbox

                bb = asset_bbox(out["asset"])
                if bb is not None and min(bb) > 0:
                    return {**out, "size": tuple(round(float(x), 4) for x in bb)}
            except Exception:
                pass
        if shape == "mesh" and isinstance(out.get("mesh_package"), str):
            pkg = Path(out["mesh_package"])
            obj_yaml = (pkg / "object.yaml") if pkg.is_dir() else (pkg.parent / "object.yaml")
            if obj_yaml.is_file():
                try:
                    meta = yamlfile.load(obj_yaml)
                    if isinstance(meta, dict) and isinstance(meta.get("size_xyz"), (list, tuple)) and len(meta["size_xyz"]) == 3:
                        return {**out, "size": tuple(float(x) for x in meta["size_xyz"])}
                except Exception:
                    pass
        if shape in defaults:
            return {**out, "size": defaults[shape]}
        return out

    @model_serializer(mode="wrap")
    def _omit_unset_material(self, handler):
        data = handler(self)
        if isinstance(data, dict):
            if self.material is None:
                data.pop("material", None)
            if self.motion is None:
                data.pop("motion", None)
        return data

    @model_validator(mode="after")
    def _size_fits_shape(self):
        if self.material is not None:
            from .materials import is_valid_material, valid_material_choices

            if not is_valid_material(self.material):
                raise ValueError(
                    f"object {self.name}: unknown material {self.material!r}; "
                    f"choose from {valid_material_choices()}"
                )
        if self.waits_for_robot_m and self.velocity is None:
            raise ValueError(f"object {self.name}: waits_for_robot_m is when its `velocity` is given, and it has none")
        if self.velocity is not None and (self.shape == "knife" or not self.velocities()):
            raise ValueError(f"object {self.name}: a velocity is (vx, vy) or a list of them, and a knife stands in its "
                             "stand")
        if self.shape == "mesh" and not self.mesh_package:
            raise ValueError(f"object {self.name}: shape='mesh' requires `mesh_package` (package dir or .obj/.stl/.glb)")
        if self.shape != "mesh" and self.mesh_package is not None:
            raise ValueError(f"object {self.name}: `mesh_package` is only valid when shape='mesh'")
        if self.shape == "asset" and not self.asset:
            raise ValueError(f"object {self.name}: shape='asset' requires `asset` (Poly Haven model ID or .glb/.gltf)")
        if self.shape != "asset" and self.asset is not None:
            raise ValueError(f"object {self.name}: `asset` is only valid when shape='asset'")
        if self.on_top_of == self.name:
            raise ValueError(f"object {self.name}: `on_top_of` cannot reference itself")
        n = {
            "box": (1, 3),
            "sphere": (1,),
            "cylinder": (2,),
            "cup": (2,),
            "knife": (3,),
            "cutlery": (3,),
            "fork": (3,),
            "spoon": (3,),
            "dinner_knife": (3,),
            "plate": (2,),
            "bowl": (2,),
            "christmas_tree": (2,),
            "agv_shuttle": (3,),
            "mesh": (1, 3),
            "asset": (1, 3),
        }[self.shape]
        if len(self.size) not in n or min(self.size) <= 0:
            raise ValueError(f"object {self.name}: a {self.shape} takes {' or '.join(map(str, n))} positive sizes")
        if isinstance(self.offset, dict) and sorted(self.offset) != sorted(self.spots()):
            raise ValueError(f"object {self.name}: an offset per spot names each of its spots once "
                             f"({sorted(self.spots())}), not {sorted(self.offset)}")
        return self

    def offset_at(self, spot: str) -> tuple[float, float]:
        """Its offset from `spot`, one of its spots."""
        return self.offset[spot] if isinstance(self.offset, dict) else self.offset

    def spots(self) -> list[str]:
        return [self.at] if isinstance(self.at, str) else list(self.at)

    def velocities(self) -> list[tuple[float, float]]:
        """Each velocity it may be released with (`velocity`); none for an object that is never set going."""
        if self.velocity is None:
            return []
        return list(self.velocity) if isinstance(self.velocity, list) else [self.velocity]

    def extent(self) -> tuple[float, float, float]:
        """Full bounding size (x, y, z) before yaw."""
        s = self.size
        if self.shape == "sphere":
            return (s[0], s[0], s[0])
        if self.shape in ("cylinder", "cup", "plate", "bowl", "christmas_tree"):
            return (s[0], s[0], s[1])
        if self.shape == "knife":  # standing in its stand, which bounds it across
            side = max(s[0], KNIFE_STAND[0])
            return (side, side, s[1] + KNIFE_BOLSTER[1] + s[2])
        if self.shape == "cutlery":  # round handle (d, l_handle) + flat head (l_head) lying along local +x
            handle_d, handle_l, head_l = s
            head_w = min(0.032, max(handle_d * 2.0, head_l * 0.42))
            return (handle_l + head_l, max(handle_d, head_w), handle_d)
        return (s[0], s[0], s[0]) if len(s) == 1 else (s[0], s[1], s[2])

    def rest_z(self) -> float:
        """How far above its spot its position rests at the start: its centre, or a knife's handle's bottom, on its
        stand."""
        if self.shape == "knife":
            return self.size[2] + KNIFE_STAND[1] + KNIFE_BOLSTER[1]
        return self.extent()[2] / 2

    def zspan(self, z: float) -> tuple[float, float]:
        """Its vertical extent standing upright with its position at height z (what a camera looks for: `in_view`)."""
        below = KNIFE_BOLSTER[1] + self.size[2] if self.shape == "knife" else self.extent()[2] / 2
        if self.shape == "christmas_tree":
            h = self.extent()[2]
            return (z - below + min(0.18, h * 0.09), z - below + max(0.15, h - min(0.04, h * 0.03)))
        return (z - below, z - below + self.extent()[2])


class SafetySpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    near_miss_m: float = 0.5  # surface gap between robot and a mover that counts as a near miss
    watch: list[str] | None = None  # entities to watch; None: every mover


class ShockSpec(BaseModel):
    """Deterministic mid-episode external physical disturbance (counterfactual shock / shove / gust).

    Accepts either absolute `force_n` (Newtons) or mass-normalized `accel_g` (multiples of 9.81 m/s^2
    scaled automatically by the entity's physical mass so shocks stay physically fair from 27 g drones
    to 500 kg vehicles), or both.
    """

    model_config = ConfigDict(extra="forbid")
    t_s: float = Field(ge=0.0)
    entity: str = "robot"
    force_n: tuple[float, float, float] = (0.0, 0.0, 0.0)
    accel_g: tuple[float, float, float] | None = None
    torque_nm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    duration_s: float = Field(default=0.25, gt=0.0)
    label: str = "shove"


REALISM_PROFILES: dict[str, dict[str, float]] = {
    "ideal": {},
    "lab": {
        "control_delay_ms": 25.0,
        "pose_noise_m": 0.008,
        "yaw_noise_deg": 0.8,
        "obs_dropout_prob": 0.02,
        "backlash_rad": 0.015,
    },
    "field": {
        "control_delay_ms": 55.0,
        "pose_noise_m": 0.025,
        "yaw_noise_deg": 2.0,
        "obs_dropout_prob": 0.06,
        "backlash_rad": 0.03,
        "imu_bias_drift": 0.004,
    },
    "harsh": {
        "control_delay_ms": 90.0,
        "pose_noise_m": 0.05,
        "yaw_noise_deg": 4.0,
        "obs_dropout_prob": 0.12,
        "backlash_rad": 0.05,
        "imu_bias_drift": 0.01,
    },
}


class Realism(BaseModel):
    """What a real robot showed that RTB leaves out unless a case asks, each part off by default, so a case that asks for none
    is the case it always was, to the byte (`Case`'s serializer leaves the block out). It is the case's, not the
    body's: a swapped-in robot keeps it.
    - `falls_fail`: a fall ends the run where it happens, disqualified (rtb/core/safety.py, "falls_fail"): the body
      tipped over (its kit's `fallen`) or, on the ground, dropped a level (its origin more than `safety.DROP_M` below
      where the plant set it down). Without it a fall costs the safety factor and the run goes on, as it always did.
      MuJoCo's alone: the fake plant's point never falls, so a case on it that asks is refused.
    - `profile` (`ideal|lab|field|harsh`) + granular actuator lag (`control_delay_ms`), `battery_sag_pct`,
      `backlash_rad`, sensor noise/dropout (`pose_noise_m`, `yaw_noise_deg`, `imu_bias_drift`, `obs_dropout_prob`),
      and mid-episode physical counterfactual disturbances (`shocks`).
    A part that cannot act is refused by name, never skipped (`Case._realism_that_acts`). A result names the parts a
    case asked for (`realism`), and says nothing for a case that asked for none."""

    model_config = ConfigDict(extra="forbid")
    falls_fail: bool = False
    profile: Literal["ideal", "lab", "field", "harsh"] | None = None
    control_delay_ms: float = Field(default=0.0, ge=0.0, le=1000.0)
    battery_sag_pct: float = Field(default=0.0, ge=0.0, le=80.0)
    backlash_rad: float = Field(default=0.0, ge=0.0, le=0.5)
    pose_noise_m: float = Field(default=0.0, ge=0.0, le=1.0)
    yaw_noise_deg: float = Field(default=0.0, ge=0.0, le=45.0)
    imu_bias_drift: float = Field(default=0.0, ge=0.0, le=0.5)
    obs_dropout_prob: float = Field(default=0.0, ge=0.0, le=0.8)
    shocks: list[ShockSpec] = Field(default_factory=list)

    @model_serializer(mode="wrap")
    def _omit_defaults(self, handler):
        data = handler(self)
        if isinstance(data, dict):
            defaults = {
                "falls_fail": False,
                "profile": None,
                "control_delay_ms": 0.0,
                "battery_sag_pct": 0.0,
                "backlash_rad": 0.0,
                "pose_noise_m": 0.0,
                "yaw_noise_deg": 0.0,
                "imu_bias_drift": 0.0,
                "obs_dropout_prob": 0.0,
                "shocks": [],
            }
            for k, dv in defaults.items():
                if k in self.model_fields_set and k in REALISM_PROFILES.get(self.profile, {}):
                    continue
                if data.get(k) == dv:
                    data.pop(k, None)
        return data

    @property
    def asked(self) -> bool:
        """Some part is asked for: a case that asks for none is the case it always was."""
        return self != Realism()

    @property
    def physics_active(self) -> bool:
        """Whether any actuator lag, battery sag, backlash, sensor imperfection, or shock is active."""
        cfg = self.resolved()
        return bool(
            cfg["control_delay_ms"] > 0.0
            or cfg["battery_sag_pct"] > 0.0
            or cfg["backlash_rad"] > 0.0
            or cfg["pose_noise_m"] > 0.0
            or cfg["yaw_noise_deg"] > 0.0
            or cfg["imu_bias_drift"] > 0.0
            or cfg["obs_dropout_prob"] > 0.0
            or self.shocks
        )

    def resolved(self) -> dict[str, Any]:
        """Expand optional `profile` tier merged with any explicit field overrides."""
        base = {
            "control_delay_ms": 0.0,
            "battery_sag_pct": 0.0,
            "backlash_rad": 0.0,
            "pose_noise_m": 0.0,
            "yaw_noise_deg": 0.0,
            "imu_bias_drift": 0.0,
            "obs_dropout_prob": 0.0,
        }
        if self.profile and self.profile in REALISM_PROFILES:
            base.update(REALISM_PROFILES[self.profile])
        # A profile supplies defaults. Explicit zero is an override too.
        for k in base:
            if k in self.model_fields_set:
                base[k] = float(getattr(self, k))
        base["profile"] = self.profile or "custom"
        base["falls_fail"] = self.falls_fail
        base["shocks"] = [s.model_dump(mode="json") for s in self.shocks]
        return base


class LimitFromReference(BaseModel):
    """A time limit set from the robot's own reference times on the case (rtb/core/reference_time.py): `times` the
    longest (`Case.limits`), rounded up to a multiple of `round_s`, and never under `floor_s` (a live agent needs
    minutes to think, whatever the body's speed)."""

    model_config = ConfigDict(extra="forbid")
    times: float = Field(gt=1)
    floor_s: float = Field(60.0, gt=0)
    round_s: float = Field(10.0, gt=0)

    def of(self, reference_s: float) -> float:
        return max(self.floor_s, math.ceil(self.times * reference_s / self.round_s - 1e-9) * self.round_s)

    def with_way(self, flat_s: float, way_s: float) -> float:
        """A task's flat limit with the map's time for its way there on top (rtb/core/estimate.py), rounded up to a
        multiple of `round_s` as a limit from a time is."""
        return math.ceil((flat_s + way_s) / self.round_s - 1e-9) * self.round_s


class Seeds(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dev: list[int] = Field(min_length=1)  # gates need at least one dev seed
    test: list[int] = []


class Brief(BaseModel):
    """What a live agent is told besides the sentence. Never the success check or reference."""

    model_config = ConfigDict(extra="forbid")
    map: Literal["none", "regions", "spots"] = "none"  # regions: room boxes; spots: also named places (no routes)
    text: str = ""  # extra standing facts, as an operator would give them
    # the owner's directions to the goal, in words with no coordinates: shown only to a body with no camera, which
    # cannot tell one room from another by sight (rtb/box/task.py)
    directions: str = ""


class Stage(BaseModel):
    """One stage of a side's way to its goal (`MatchSide.stages`): its name, and the check that says it is reached. The
    last stage gives no check: it is the side's success."""

    model_config = ConfigDict(extra="forbid")
    name: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    check: dict[str, Any] | None = None


class MatchSide(BaseModel):
    """One side of a match: its own goal, which its referee judges, and the reference the house runs when it plays
    the side (rtb/core/runner.py's `HOUSE_LEVELS`).

    `stages` (optional): the ordered stages of a goal reached in several steps, the hunt's. The side's graded score is then the stage it reached and not its success check's progress
    (rtb/core/referee.py, "the stages"): each stage is reached at the first tick its check holds, at or after the tick
    the stage before it was, and the last, which gives no check, when the side's success first holds. A stage reached
    out of order never counts: a drone that fires before it is loaded has not fired, as far as the score goes."""

    model_config = ConfigDict(extra="forbid")
    success: dict[str, Any]
    reference: dict[str, Any] = {}
    stages: list[Stage] = []

    @field_validator("stages")
    @classmethod
    def _stages_end_at_the_success(cls, v):
        if not v:
            return v
        names = [s.name for s in v]
        if len(v) < 2 or len(set(names)) != len(names):
            raise ValueError(f"stages: give at least two, each with a name of its own; got {names}")
        if v[-1].check is not None or any(s.check is None for s in v[:-1]):
            raise ValueError("stages: each gives its check but the last, which is the side's success and gives none")
        return v


class Supply(BaseModel):
    """A match's supply pads: `pads`, the case's loose objects that
    are pads (flat squares on the ground); a robot that fires and stays `park_s` on one with its motors stopped is
    loaded, its tank filled and its battery swapped, once a stay; with `start_empty` its magazine is empty at
    switch-on."""

    model_config = ConfigDict(extra="forbid")
    pads: list[str] = Field(min_length=1)
    park_s: float = Field(3.0, gt=0)
    start_empty: bool = True


class Match(BaseModel):
    """Two solvers in one world, `a` and `b`, each driven by an agent of its own, against each other. `kind` is a race (both have the same kind of goal, each its own) or a duel (each side's goal is the other:
    its weapon on the other's target, as its `success` names them, `ever: {contact: {a: a/needle, b: b/balloon}}`).
    `decides` is what decides it: `first_success`, the first side whose own success holds, while it can still win,
    wins and the other loses, and both at one tick, or neither, is a draw (rtb/core/episode.py's `Episode._decide`).
    Each side's graded score is still its own goal's. What the kind changes is the cost of the two robots meeting: in a
    race a contact a side caused costs it `PENALTY["robot"]`, and in a duel, where meeting is the game, it is recorded
    and costs nothing (rtb/core/safety.py)."""

    model_config = ConfigDict(extra="forbid")
    kind: Literal["race", "duel"]
    decides: Literal["first_success"]
    sides: dict[str, MatchSide]
    supply: Supply | None = None
    # How many seeds the reference plays against itself in the mirror gate where its matches run in this process: the
    # dev seeds, then seeds past every dev and test seed, which are the gate's alone and never an agent's
    # (rtb/core/runner.py's `mirror_seeds`); never fewer than the dev seeds (`Case`)
    mirror_seeds: int = 12

    @field_validator("sides")
    @classmethod
    def _two_sides(cls, v):
        if sorted(v) != sorted(SIDES):
            raise ValueError(f"match: give sides {list(SIDES)}, got {sorted(v)}")
        return {e: v[e] for e in SIDES}


class Task(BaseModel):
    """One task of a case that gives several, one after another (`Case.tasks`): what a tier-1 case gives of its own
    task, and nothing of the world, which is the case's and runs on through all of them."""

    model_config = ConfigDict(extra="forbid")
    say: str  # given when the task before it is over, and not before
    category: Category
    success: dict[str, Any]
    brief: Brief = Brief()  # a later task's directions are from where the task before it ends
    needs_sight: bool = False
    milestones: list[MilestoneSpec] = []
    limit_s: float = Field(gt=0, allow_inf_nan=False)  # counted from when this task is given
    hold_s: float | None = None  # the case's, unless the task gives its own
    reference: dict[str, Any] = {}  # this task's scripted reference, which starts from where the robot stands
    # This task's limit from its reference's time, where its block's form is not the case's (`Case.limits`): a
    # composed case mixes blocks, and an arm's pick is not given the multiple a drive across the house is
    limit_from_reference: LimitFromReference | None = None


# What a case with `tasks` does not give at the top, since each task gives its own: the model derives them, so that
# whatever reads a case as one task (its names, its parts, what a body needs to attempt it) reads the whole of it.
DERIVED_FROM_TASKS = ("say", "category", "success", "brief", "needs_sight", "limit_s", "reference")


def _swapped(spec: RobotSpec, name: str) -> RobotSpec:
    """A solver's spec with robot `name` in it. Options belong to a body: a swapped-in robot starts with its adapter's
    defaults, except the case's camera (rate and image size), which every body carries at its own mount, and at its own
    rate where its kit sets one (the Microduck's 30 a second: `categories.own_camera_hz`)."""
    from .categories import own_camera_hz

    kept = {k: v for k, v in spec.options.items() if k in CARRIED_OPTIONS}
    camera = kept.get("camera")
    if camera is not False and (hz := own_camera_hz(name)) is not None:
        kept["camera"] = {**(camera if isinstance(camera, dict) else {}), "hz": hz}
    return spec.model_copy(update={"name": name, "options": kept})


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    engine: Engine
    world: str
    robots: list[RobotSpec] = Field(min_length=1)  # `robot:` in a file is the shorthand for the solver alone
    movers: list[MoverSpec] = []
    objects: list[ObjectSpec] = []
    options: dict[str, Any] = {}  # world parts the case switches on or off
    physics: Physics = "basic"
    look: Look = "basic"
    say: str
    # one category per part of the task, in order: one for a success check with no `then`, else one for each part of
    # its first `then`, as the referee counts the parts (`load_case` checks the count)
    category: list[Category] = Field(min_length=1)
    brief: Brief = Brief()
    # The goal can be found only by looking (h1-find's ball, which the seed puts in one of four rooms), so no map or
    # directions can stand in for a camera. A sealed run of a kit whose link carries none is N/A (rtb/core/pairs.py).
    needs_sight: bool = False
    # The answers an agent may give to the question the sentence asks (an Inspect case: "Which room is the dog in?"),
    # each with the check over the truth that makes it right at the moment it is given: the agent answers with
    # `report`, once, and the success check's `answered` holds once its answer was right (rtb/core/checks/). The
    # sentence names the answers, so they are the agent's to know; the checks are not.
    answer: dict[str, dict[str, Any]] = {}
    mission: dict[str, Any] | None = None  # optional composable MissionGraph (rtb/core/mission.py); compiles into success
    success: dict[str, Any]
    safety: SafetySpec = SafetySpec()
    realism: Realism = Realism()  # what a real robot showed, each part off unless the case asks (`Realism`)
    perturbations: Perturbations | None = None  # orthogonal physics/sensor domain randomization (rtb/core/perturbations.py)
    metrics: list[str] = []  # optional secondary controller metrics to record (rtb/core/metrics.py)
    milestones: list[MilestoneSpec] = []  # optional declarative weighted milestones for rich partial credit (rtb/core/partial.py)
    # The time limit: `limit_s`, or, with `limit_from_reference`, a multiple of the robot's own reference time on the
    # case, the longest of its seeds': the recorded time, or with none the time the map gives, and `limit_s` with
    # neither (`limits`).
    limit_s: float = Field(gt=0, allow_inf_nan=False)
    limit_from_reference: LimitFromReference | None = None
    hold_s: float = Field(DEFAULT_HOLD_S, ge=0)  # after an agent's close: the success check must hold this long more
    seeds: Seeds
    reference: dict[str, Any] = {}  # parameters for the scripted reference; hidden from agents
    # Tiers 2 and up: the linked tasks, given one at a time in one world that never stops or starts again. The agent is given the first; each later one when the one before it is over,
    # by the agent's close or by that task's limit, whatever the referee made of it. A case gives `tasks` or a task of
    # its own at the top (`say`, `category`, `success`, `limit_s`, `reference`), never both.
    tasks: list[Task] | None = Field(None, min_length=2)
    # Set only on a view of one task of a case with `tasks` (`Case.leg`), which is a case of that task alone: which
    # task it is, from 0. A case file never gives it.
    part: int | None = None
    # Versus: two solvers, `a` and `b`, against each other. The case then gives no `success` or `reference` of its own:
    # each side gives its own (`Match.sides`), and the whole's success check is the two in an `any`, which holds once
    # either side's has, as the match is decided.
    match: Match | None = None
    # Unified N-robot roster (N >= 1, supports heterogeneous kits, teams, and per_robot/per_team/fleet topologies).
    roster: list[RosterEntry] | None = None
    topology: Topology = "per_robot"
    arena: dict[str, Any] | None = None
    radio: RadioSpec | None = None
    # Set only on one side's view of a match or N-robot roster (`Case.sides`): which entity it is for.
    side: str | None = None
    # Set only on one side's view of a match whose side gives stages (`MatchSide.stages`): the side's. A case file never
    # gives it.
    stages: list[Stage] = []

    @model_serializer(mode="wrap")
    def _defaults_unsaid(self, handler):
        """Keep the active physics and camera settings explicit. Omit unused optional trial features."""
        data = handler(self)
        if isinstance(data, dict):
            if not self.realism.asked:
                data.pop("realism", None)
            if self.mission is None:
                data.pop("mission", None)
            if self.perturbations is None or not self.perturbations.active:
                data.pop("perturbations", None)
            if not self.metrics:
                data.pop("metrics", None)
            if not self.milestones:
                data.pop("milestones", None)
            if self.roster is None:
                data.pop("roster", None)
            if self.topology == "per_robot":
                data.pop("topology", None)
            if self.arena is None:
                data.pop("arena", None)
            if self.radio is None:
                data.pop("radio", None)
        return data

    @field_validator("metrics")
    @classmethod
    def _valid_metrics(cls, v):
        return validate_metric_names(v) if v else []

    @model_validator(mode="before")
    @classmethod
    def _mission_compiles_success(cls, data):
        """When a case supplies a `mission` graph without an explicit `success` check, compile the mission into
        `success` (rtb/core/mission.py)."""
        if not (isinstance(data, dict) and data.get("mission") is not None):
            return data
        from .mission import MissionGraph

        compiled = MissionGraph.from_dict(data["mission"]).compile_check_tree()
        if "success" in data and data["success"] is not None and data["success"] != compiled:
            raise ValueError("a case with `mission` derives `success` from it: omit `success` or match the compiled tree")
        return {**data, "success": compiled}

    @model_validator(mode="before")
    @classmethod
    def _tasks_give_the_top(cls, data):
        """A case with `tasks`: what the top would give of one task is derived from them (DERIVED_FROM_TASKS). The
        whole is their checks in order (a `then`), their categories, the first one's sentence and brief, and their
        limits summed. A file that gives one of these too is refused, unless it gives what is derived (a case saved
        beside its run, read again)."""
        if not (isinstance(data, dict) and data.get("tasks")):
            return data
        tasks = [t.model_dump() if isinstance(t, Task) else t for t in data["tasks"]]
        if not all(isinstance(t, dict) for t in tasks):
            return data  # the field's own validation says what is wrong
        need = [k for t in tasks for k in ("say", "category", "success", "limit_s") if k not in t]
        if need:
            raise ValueError(f"tasks: each gives say, category, success and limit_s; missing {sorted(set(need))}")
        derived = {"say": tasks[0]["say"], "category": [t["category"] for t in tasks],
                   "success": {"then": [t["success"] for t in tasks]}, "brief": tasks[0].get("brief", {}),
                   "needs_sight": any(t.get("needs_sight", False) for t in tasks),
                   "limit_s": float(sum(t["limit_s"] for t in tasks)), "reference": {}}
        for key, value in derived.items():
            if key in data and data[key] is not None and data[key] != value and not (
                    isinstance(data[key], BaseModel) and data[key].model_dump() == Brief.model_validate(value).model_dump()):
                raise ValueError(f"a case with `tasks` gives no `{key}` of its own: each task gives it")
        return {**data, **derived}

    @model_validator(mode="before")
    @classmethod
    def _robot_is_robots_of_one(cls, data):
        if isinstance(data, dict) and data.get("roster") is not None:
            if "robot" in data:
                raise ValueError("give `roster` OR `robot`/`robots`, not both")
            entries = [RosterEntry.model_validate(e) if not isinstance(e, RosterEntry) else e for e in data["roster"]]
            robots = [RobotSpec.model_validate(e.to_robot_spec_dict()) for e in entries]
            # Saved trials include the expanded specs. Only accept them when they agree with the roster.
            if "robots" in data and (not isinstance(data["robots"], list)
                                     or [RobotSpec.model_validate(r) for r in data["robots"]] != robots):
                raise ValueError("give `roster` OR `robot`/`robots`, not both")
            data = {**data, "roster": entries, "robots": robots}
            if "success" not in data and "mission" not in data:
                side_checks = [e.success for e in entries if e.role != "scripted" and e.success is not None]
                if side_checks:
                    data["success"] = side_checks[0] if len(side_checks) == 1 else {"any": side_checks}
                elif data.get("arena"):
                    # Arena rule decides via World Tick API; provide an inert placeholder check
                    data["success"] = {"after": {"seconds": float(data.get("limit_s", 1e6)) + 1.0}}
            return data
        if isinstance(data, dict) and "robot" in data:
            if "robots" in data:
                raise ValueError("give `robot` (the solver alone) or `robots`, not both")
            data = {**{k: v for k, v in data.items() if k != "robot"}, "robots": [data["robot"]]}
        return data

    @model_validator(mode="before")
    @classmethod
    def _match_gives_the_sides(cls, data):
        """A match: its `success` is derived from its sides' (`any` of the two; one side's alone on a side's view), and
        it has no `reference` of its own. A file that gives one of them too is refused, unless it gives what is
        derived (a case saved beside its run, read again). Last in the file, so pydantic runs it first, before
        `_tasks_give_the_top`: a match with `tasks` is refused for what it is."""
        if not (isinstance(data, dict) and data.get("match")):
            return data
        if data.get("tasks"):
            raise ValueError("a match's sides each have one task: `tasks` is not built for a match")
        match = data["match"].model_dump() if isinstance(data["match"], BaseModel) else data["match"]
        sides = match.get("sides") if isinstance(match, dict) else None
        if not (isinstance(sides, dict) and sorted(sides) == sorted(SIDES)
                and all(isinstance(s, dict) and "success" in s for s in sides.values())):
            return data  # the field's own validation says what is wrong
        side = data.get("side")
        derived = {"success": sides[side]["success"] if side in SIDES else {"any": [sides[e]["success"] for e in SIDES]},
                   "reference": sides[side].get("reference", {}) if side in SIDES else {}}
        for key, value in derived.items():
            if key in data and data[key] != value:
                raise ValueError(f"a match gives no `{key}` of its own: each side gives its own, in `match.sides`")
        return {**data, **derived}

    @field_validator("answer", mode="before")
    @classmethod
    def _answers_are_words(cls, v):
        if isinstance(v, dict) and any(not isinstance(k, str) for k in v):
            raise ValueError("each answer is text: YAML reads yes, no, on and off unquoted as true and false, so write "
                             '"yes" and "no"')
        return v

    @model_validator(mode="after")
    def _physics_of_bodies(self):
        """Calibrated physics needs a simulated body."""
        if self.physics != "basic" and self.engine != "mujoco":
            raise ValueError(f"case {self.id}: physics {self.physics} is the robots' bodies' model, and the "
                             f"{self.engine} engine has no bodies: it runs on mujoco")
        return self

    @model_validator(mode="after")
    def _look_of_cameras(self):
        """Calibrated optics need a simulated camera."""
        if self.look != "basic" and self.engine != "mujoco":
            raise ValueError(f"case {self.id}: look {self.look} is the robots' cameras' model, and the "
                             f"{self.engine} engine draws no camera: it runs on mujoco")
        return self

    @model_validator(mode="after")
    def _realism_that_acts(self):
        """A part of `realism` that cannot act is refused by name, not skipped: a fall is a body's, which the fake
        plant's point, always upright on its floor, has none of."""
        if self.realism.falls_fail and self.engine != "mujoco":
            raise ValueError(f"case {self.id}: realism's falls_fail fails a run at its robot's fall, and the "
                             f"{self.engine} engine's robots never fall: it runs on mujoco")
        return self

    @model_validator(mode="after")
    def _the_solvers_and_unique_entities(self):
        solvers = [r for r in self.robots if r.role == "solver"]
        if self.roster is not None:
            if not solvers:
                raise ValueError("roster: give at least one non-scripted participant")
            if self.match is not None:
                raise ValueError("a match defines its own sides: give `roster` or `match`, not both")
        elif self.match is None:
            if len(solvers) != 1:
                raise ValueError(f"robots: give exactly one with role solver, got {len(solvers)} (two, `a` and `b`, "
                                 f"only in a case with a `match`)")
            if solvers[0].entity != "robot":
                raise ValueError(f"robot {solvers[0].name}: the solver's entity is `robot`, got {solvers[0].entity!r}")
        else:
            if sorted(r.entity for r in solvers) != sorted(SIDES):
                raise ValueError(f"robots: a match gives two with role solver, entities `a` and `b`, got "
                                 f"{[r.entity for r in solvers]}")
            if len({r.name for r in solvers}) != 1:
                raise ValueError(f"robots: a match is two of one kit, got {sorted({r.name for r in solvers})}: two kits "
                                 "want two timesteps in one world, and mixed matches are not built")
            if self.limit_from_reference is not None:
                raise ValueError("a match runs to its `limit_s`, one for both sides: a limit from its sides' "
                                 "baselines is not designed")
            if waits := [x.name for x in (*self.movers, *self.objects) if x.waits_for_robot_m]:
                # the engine measures that distance from the first robot, side a (rtb/mujoco/plant.py,
                # rtb/actors/movers.py): it would set off, or be let go, for one side and not the other
                raise ValueError(f"{', '.join(waits)}: `waits_for_robot_m` waits for the one solver's robot, and a "
                                 "match has two: what waits would set off for side a alone")
            if self.match.mirror_seeds < len(self.seeds.dev):
                raise ValueError(f"match: mirror_seeds {self.match.mirror_seeds} is fewer than the "
                                 f"{len(self.seeds.dev)} dev seeds, which the mirror gate always plays")
        entities = [r.entity for r in self.robots]
        if len(set(entities)) != len(entities):
            raise ValueError(f"robots: each needs an entity of its own, got {entities}")
        return self

    @model_validator(mode="after")
    def _answers_differ(self):
        if self.answer:
            normal = [normal_answer(k) for k in self.answer]
            if len(normal) < 2 or len(set(normal)) != len(normal) or "" in normal:
                raise ValueError(f"answer: give at least two answers, each different from the others once case, "
                                 f"spaces and a leading 'the' are set aside; got {list(self.answer)}")
        return self

    @property
    def solver_entities(self) -> tuple[str, ...]:
        """Ordered entity IDs of all non-scripted participants (`('robot',)` for lone, `('a', 'b')` for match, or
        arbitrary N-entity roster IDs)."""
        return tuple(r.entity for r in self.robots if r.role == "solver")

    @property
    def is_multi_robot(self) -> bool:
        """A match, arena or roster uses named solver sides even when only one robot needs a solver."""
        return self.match is not None or self.roster is not None or self.arena is not None

    @property
    def cooperative(self) -> bool:
        """Whether the active participants share one goal. Scripted robots belong to the world."""
        if self.roster is None or self.arena is not None:
            return False
        active = self.to_roster().active_entries
        return not any(e.success is not None for e in active) and len({e.team for e in active if e.team}) <= 1

    def to_roster(self) -> Roster:
        """Unified N-robot `Roster` projection of this case."""
        return Roster.from_case(self)

    @property
    def robot(self) -> RobotSpec:
        """The solver's spec: the robot an agent controls, whose entity is `robot`; on one side's view of a match or
        N-robot roster (`sides`), that side's."""
        if self.match is not None and self.side is None:
            raise ValueError(f"case {self.id} is a match of two solvers (`a` and `b`): each side's view "
                             "(`Case.sides`) has its own robot")
        if len(self.solver_entities) > 1 and self.side is None:
            raise ValueError(f"case {self.id} has multiple solvers ({list(self.solver_entities)}): each side's view "
                             "(`Case.sides`) has its own robot")
        entity = self.side or self.solver_entities[0]
        return next(r for r in self.robots if r.entity == entity)

    @property
    def kit(self) -> str:
        """The selected robot on a side's view, or the first solver's kit for the whole case."""
        return self.robot.name if self.side is not None else next(r.name for r in self.robots if r.role == "solver")

    def sides(self) -> list["Case"]:
        """The case as each solver has it: a lone solver's is the case itself; a match's or N-robot roster's is one
        view per solver entity in order."""
        if self.side is not None:
            return [self]
        if self.match is not None:
            return [super(Case, self).model_copy(update={"side": e, "success": s.success, "reference": s.reference,
                                                         "stages": s.stages})
                    for e, s in self.match.sides.items()]
        if self.is_multi_robot:
            by_id = {e.id: e for e in self.roster} if self.roster is not None else {}
            return [
                super(Case, self).model_copy(update={
                    "side": ent,
                    "success": by_id[ent].success if (ent in by_id and by_id[ent].success is not None) else self.success,
                    "reference": (by_id[ent].reference if ent in by_id and by_id[ent].reference else self.reference),
                })
                for ent in self.solver_entities
            ]
        return [self]

    @property
    def scripted(self) -> list[RobotSpec]:
        """The robots the world runs, each along its own script."""
        return [r for r in self.robots if r.role == "scripted"]

    def scripted_views(self) -> list["Case"]:
        """Internal views for route validation and pilots, separate from the solver sides."""
        return [self.model_copy(update={"side": r.entity, "reference": r.script}) for r in self.scripted]

    def with_robot(self, name: str) -> "Case":
        """The case with robot `name` as its solver; a multi-robot case's with it on every solver side."""
        if self.is_multi_robot:
            robots = [_swapped(r, name) if r.role == "solver" else r for r in self.robots]
            return self.model_copy(update={"robots": robots})
        return self.model_copy(update={"robot": _swapped(self.robot, name)})

    def with_options(self, options: dict) -> "Case":
        """The case with each of `options` set on every solver's robot: a match's on both, two of one kit."""
        return self.model_copy(update={"robots": [
            r.model_copy(update={"options": {**r.options, **options}}) if r.role == "solver" else r
            for r in self.robots]})

    def model_copy(self, *, update: dict[str, Any] | None = None, deep: bool = False) -> "Case":
        """A copy. Setting `limit_s` on it sets the limit (a short run of a test, a replay that stops at a close): a
        limit that came from the reference time is dropped with it, unless the update names `limit_from_reference`.
        Setting `robot` puts that spec in the solver's place among `robots`: `robot` is a property, which pydantic's
        copy would leave unread. On a case with `tasks`, a `limit_s` set so is each task's."""
        if update and "limit_s" in update and "limit_from_reference" not in update:
            update = {**update, "limit_from_reference": None}
        if update and "limit_s" in update and self.tasks and "tasks" not in update:
            # each task's own limit, and the whole's their sum: `python -m rtb.trial --limit-s` on a case with tasks
            tasks = [t.model_copy(update={"limit_s": float(update["limit_s"])}) for t in self.tasks]
            update = {**update, "tasks": tasks, "limit_s": float(sum(t.limit_s for t in tasks))}
        if update and "limit_from_reference" in update and update["limit_from_reference"] is None:
            tasks = update.get("tasks", self.tasks)  # a limit set by hand is each task's too: none keeps a form
            if tasks:
                update = {**update, "tasks": [t.model_copy(update={"limit_from_reference": None}) for t in tasks]}
        if update and "robot" in update:
            if self.match is not None or len(self.solver_entities) > 1:
                raise ValueError(f"model_copy: case {self.id} has multiple solvers: update its `robots`")
            if "robots" in update:
                raise ValueError("model_copy: update `robot` or `robots`, not both")
            robots = [update["robot"] if r.role == "solver" else r for r in self.robots]
            update = {**{k: v for k, v in update.items() if k != "robot"}, "robots": robots}
        if update and "robots" in update and self.roster is not None and "roster" not in update:
            # Keep replayable trial records when the runtime sets camera, relay or kit options.
            entries = {e.id: e for e in self.roster}
            update = {**update, "roster": [
                entries[r.entity].model_copy(update={"robot": r.name, "options": r.options})
                for r in update["robots"]]}
        return super().model_copy(update=update, deep=deep)

    @property
    def claim_window_s(self) -> float:
        """How long the world runs on after the agent's part ends (its close, or the limit), with no commands, for the
        referee to judge the claim: SETTLE_S for the robot to come to rest, then at least `hold_s`, and long enough for
        the hold of the task's last step (`checks.claim_hold_s`) to be met by a robot that was there when it closed."""
        from .checks import claim_hold_s

        return SETTLE_S + max(self.hold_s, claim_hold_s(self.success))

    def leg(self, i: int) -> "Case":
        """Task `i` of a case with `tasks`, as a case of that task alone in the same world: what the referee judges, a
        reference drives and a prompt says while it is the one given."""
        t = self.tasks[i]
        # Never clone Leg-1 top-level milestones into subsequent legs: each leg uses its own `Task.milestones`
        leg_milestones = list(t.milestones) if t.milestones else (list(self.milestones) if i == 0 else [])
        return super().model_copy(update={
            "tasks": None, "part": i, "say": t.say, "category": [t.category], "success": t.success, "brief": t.brief,
            "needs_sight": t.needs_sight, "limit_s": t.limit_s, "reference": t.reference,
            "milestones": leg_milestones,
            "hold_s": self.hold_s if t.hold_s is None else t.hold_s})

    def legs(self) -> list["Case"]:
        """The case's tasks in order, each as a case of its own (`leg`); a case with one task is its own one leg."""
        return [self] if not self.tasks else [self.leg(i) for i in range(len(self.tasks))]

    def limits(self) -> list[float]:
        """The time limit (s) of each task of this case, with this robot, counted from when the task is given; a case
        with one task has one. Every task sets `limit_s`; a case that also sets `limit_from_reference` gives a task
        that many times the reference's time on it instead: the time a baseline records for the robot, and where none
        does, the time the map gives (rtb/core/estimate.py), for a block and a robot that have one. A task that sets
        `limit_from_reference` itself is given by its own form and not the case's. A task with a form and no time
        keeps its `limit_s` with the map's time for its way there on top, where the map gives one (a Push's to its
        thing, from where the task before it ended), rounded up as its form rounds; a task with no form keeps its
        `limit_s`. Where the task before may have ended at any of several places, the longest way from them counts,
        and a Go's, a Dock's or a Find's limit from it is never less than its `limit_s`.

        **A task's limit is one on every seed:** the longest that any of the case's seeds gives, dev, test or
        recorded. The prompt states the limit, and the reference's time is short where the seed put the thing near
        it, so a limit of each seed's own told an agent how far off the thing it was asked to find lay. Only that
        there is no seed here makes it so: none of this can hang on one.

        This is the one place a limit is worked out: a task as a case of its own (`leg`) is refused, since what the
        map gives for a task starts where the one before it ended."""
        if self.part is not None:
            raise ValueError(f"case {self.id}: task {self.part}'s limit is its case's to give (`limits`)")
        legs = self.legs()
        forms = [t.limit_from_reference or self.limit_from_reference for t in self.tasks or [self]]
        if not any(forms):
            return [leg.limit_s for leg in legs]
        from .estimate import Estimate, estimates  # inside: it imports this module

        recorded = task_times(self)

        def given(flat_s: float, form: LimitFromReference | None, t: Estimate) -> float:
            if form is None:
                return flat_s
            if t.whole is not None:
                return form.of(t.whole)
            if t.farthest is not None:
                return max(flat_s, form.of(t.farthest))
            return flat_s if t.there is None else form.with_way(flat_s, t.there)

        def on(seed: int) -> list[float]:
            times = [Estimate(t) for t in recorded[seed]] if seed in recorded else estimates(self, seed)
            return [given(leg.limit_s, form, t) for leg, form, t in zip(legs, forms, times)]

        # a list, not `map`: a StopIteration inside one would end the zip early, and the limit would be 0
        by_seed = [on(seed) for seed in sorted({*self.seeds.dev, *self.seeds.test, *recorded})]
        return [max(each) for each in zip(*by_seed, strict=True)]

    def limit(self) -> float:
        """The time limit (s) of an episode of this case, with this robot. A case with `tasks` runs each to its own
        limit (`limits`), and between two the claim is judged (`claim_window_s`): the whole's limit is the longest all
        of that can take."""
        return sum(self.limits()) + sum(leg.claim_window_s for leg in self.legs()[:-1])

    def with_limit(self, seconds: float | None = None, *, time_scale: float | None = None) -> "Case":
        """Set or scale the selected robot's assignment clocks. Judging windows stay fixed."""
        if seconds is None and time_scale is None:
            return self
        if seconds is not None and time_scale is not None:
            raise ValueError("choose either limit_s or time_scale")
        name, value = ("time_scale", time_scale) if seconds is None else ("limit_s", seconds)
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be a finite, positive number")
        if seconds is not None:
            case = self.model_copy(update={"limit_s": float(seconds)})
        elif self.is_multi_robot:
            case = self.model_copy(update={"limit_s": self.limit_s * value})
        else:
            case = self.timed(value)
        if not math.isfinite(case.limit_s) or case.limit_s <= 0 or any(t.limit_s <= 0 for t in case.tasks or ()):
            raise ValueError(f"{name} would give an invalid time limit")
        return case

    def timed(self, scale: float = 1.0) -> "Case":
        """The case with its limit for this robot set as its own (`limit_s`; each task's, for a case with several),
        times `scale`: what a prompt names."""
        limits = [limit * scale for limit in self.limits()]
        if not self.tasks:
            return self.model_copy(update={"limit_s": limits[0]})
        tasks = [t.model_copy(update={"limit_s": limit, "limit_from_reference": None})
                 for t, limit in zip(self.tasks, limits)]
        return super().model_copy(update={"tasks": tasks, "limit_s": float(sum(limits)),
                                          "limit_from_reference": None})

    def hands(self) -> list[str]:
        """The names of the solver arms' hand points: `hand` for a lone solver, per-entity `<entity>/hand` for an
        N-robot roster, and none for a two-sided match."""
        if self.match is not None:
            return []
        return ["hand" if e == "robot" else f"{e}/hand" for e in self.solver_entities]

    def entities(self) -> set[str]:
        """Names checks may use: every robot's entity (a lone solver's is `robot`), its attachments' (`a/balloon`), and
        the solver's hand (`hands`)."""
        robots = {r.entity for r in self.robots} | set(self.attachments())
        return set(self.hands()) | robots | {m.name for m in self.movers} | {o.name for o in self.objects}

    def attachments(self) -> dict[str, str]:
        """Every robot's attachments' entities, each with its robot's: {"a/needle": "a", ...}."""
        return {e: r.entity for r in self.robots for e in r.attachments()}

    def check_names(self, world: WorldMap) -> list[str]:
        """Names the case uses that its world or its own entity list lacks."""
        missing = []
        spots = [r.spawn for r in self.robots] + [s for o in self.objects for s in o.spots()]
        for m in self.movers:
            spots += m.spots()
        missing += [f"spot {s}" for s in spots if s not in world.spots]
        trees = ([self.success] + list(self.answer.values())
                 + [m.check for m in self.milestones]
                 + [m.check for t in (self.tasks or []) for m in t.milestones]
                 + [st.check for view in self.sides() for st in view.stages if st.check is not None])
        for region in [r for t in trees for r in regions_in(t)]:
            if region not in world.regions:
                missing.append(f"region {region}")
        place_props = {
            str(p["name"]) for p in (world.extra.get("place") or {}).get("props") or []
            if isinstance(p, dict) and p.get("name")
        }
        arena_entrants: set[str] = set()
        if isinstance(self.arena, dict):
            for ent in self.arena.get("entrants") or []:
                if isinstance(ent, dict) and ent.get("id"):
                    arena_entrants.add(str(ent["id"]))
        known = self.entities() | place_props | {f"{n}/handle" for n in place_props} | arena_entrants
        # movers (a ball on the floor is an object mover, a mocap body) and loose objects (free bodies) share names
        names = (self.hands() + [r.entity for r in self.robots] + [m.name for m in self.movers]
                 + [o.name for o in self.objects])
        missing += [f"unique name ({n} is used twice)" for n in sorted({n for n in names if names.count(n) > 1})]
        missing += [f"entity {e}" for t in trees for e in entities_in(t) if e not in known]
        missing += [f"watched entity {e}" for e in (self.safety.watch or []) if e not in known]
        robots = {r.entity for r in self.robots}
        missing += [f"robot entity ({e} is no robot, and {leaf} names a robot)"
                    for leaf, field in (("motors_stopped", "entity"), ("parked", "entity"), ("hit", "shooter"),
                                        ("loaded", "entity"), ("on_pad", "entity"), ("fired", "entity"))
                    for t in trees for e in entities_in(t, leaf, field) if e in known and e not in robots]
        missing += [f"robot entity ({a['entity']} is no robot, and an inside with_offset moves with a robot's start)"
                    for t in trees for a in leaf_args(t, "inside") if a.get("with_offset") and a["entity"] in known
                    and a["entity"] not in robots]
        if any(entities_in(t, "on_pad") for t in trees) and (self.match is None or self.match.supply is None):
            missing += ["match `supply` (on_pad reads where its pads are)"]
        if self.match is not None and self.match.supply is not None:  # a pad is one of the case's loose objects
            objects = {o.name for o in self.objects}
            missing += [f"supply pad {p} (a pad is one of the case's objects)" for p in self.match.supply.pads
                        if p not in objects]
        for iv in (arg for t in trees for arg in leaf_args(t, "in_view")):
            obs_by = iv.get("by") if iv.get("by") is not None else iv.get("observer")
            if obs_by is not None and obs_by in known and obs_by not in robots:
                missing.append(f"in_view observer ({obs_by} is no robot, and in_view's `by` names one)")
            tgt = iv.get("entity")
            if tgt in robots and (obs_by is None or tgt == obs_by):
                missing.append(f"in_view target ({tgt} is a robot, and in_view looks for another entity)")
        objects = {o.name for o in self.objects}
        for held in (arg for t in trees for arg in leaf_args(t, "held")):
            if held.get("by") in known and held["by"] not in robots:
                missing.append(f"holder ({held['by']} is no robot, and held's `by` names one)")
            if held.get("entity") in known and held["entity"] not in objects:
                missing.append(f"held object ({held['entity']} is no loose object, and held's `entity` names one)")
        from .references import KINDS, kind  # inside: the references import `agents`, which imports this module

        for view in self.sides():  # a match's or roster's references are its sides'
            if self.roster is None or view.reference:
                missing += kind(view).unknown_names(view, world)
        for view in self.scripted_views():
            missing += KINDS["route"].unknown_names(view, world)
        return sorted(set(missing))


def says_name(text: str, name: str) -> bool:
    """Whether a text an agent reads has `name` as a word of its own, in any case: "The resident" names the mover
    `resident`, and a datasheet's "watchdog" does not name the dog. The one reading of the rule that no sentence an
    agent reads names a mover: `load_case` refuses a composed case that breaks it, and the scene rule leaves out of
    its cast a character it would name (rtb/core/scene.py)."""
    return re.search(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", text, re.IGNORECASE) is not None


def load_case(path_or_chain: str | Path, world: WorldMap | None = None) -> Case:
    """A case, from its file's path or from a chain's text (`house@hall/0: go:kitchen, dock`), validated against its
    world. The one seam of the short form (rtb/core/compose.py): a chain's mapping, or a file's that names a task by
    its block, is expanded here into what a file written out gives, so nothing after this knows which it was."""
    from . import (
        compose,  # inside: the composer's scene rule imports the references, which import this module
    )

    chain = compose.is_chain(path_or_chain)
    if not chain and isinstance(path_or_chain, str) and not Path(path_or_chain).is_file():
        from . import pairs

        resolved = pairs.file_of(path_or_chain)
        if resolved is not None:
            path_or_chain = resolved
    data = compose.parse(path_or_chain, world) if chain else yamlfile.load(path_or_chain)
    if not chain and isinstance(data, dict) and isinstance(data.get("world"), str):
        w_raw = data["world"]
        if not Path(w_raw).is_absolute():
            rel_world = (Path(path_or_chain).resolve().parent / w_raw).resolve()
            if rel_world.is_file():
                data = {**data, "world": str(rel_world)}
    if not chain and isinstance(data, dict):
        base_dir = Path(path_or_chain).resolve().parent
        # Resolve relative external robot package paths (`./robot_pkg`) so exported/created task folders are portable
        def _resolve_robot_entry(entry, key="name"):
            if isinstance(entry, dict) and isinstance(entry.get(key), str):
                rname = entry[key]
                if not Path(rname).is_absolute():
                    cand = (base_dir / rname).resolve()
                    if (cand / "traits.yaml").is_file():
                        return {**entry, key: str(cand)}
            return entry

        if isinstance(data.get("robot"), dict):
            r_new = _resolve_robot_entry(data["robot"])
            if r_new is not data["robot"]:
                data = {**data, "robot": r_new}
        for field, key in (("robots", "name"), ("roster", "robot")):
            if isinstance(data.get(field), list):
                data = {**data, field: [_resolve_robot_entry(r, key) for r in data[field]]}
        if isinstance(data.get("objects"), list):
            objs_new = []
            objs_changed = False
            for o in data["objects"]:
                if isinstance(o, dict):
                    for okey in ("mesh_package", "asset"):
                        if isinstance(o.get(okey), str) and not Path(o[okey]).is_absolute():
                            cand = (base_dir / o[okey]).resolve()
                            if cand.exists():
                                o = {**o, okey: str(cand)}
                                objs_changed = True
                objs_new.append(o)
            if objs_changed:
                data = {**data, "objects": objs_new}
        ref = data.get("reference")
        if isinstance(ref, dict) and ref.get("kind") == "python" and isinstance(ref.get("module"), str):
            m_raw = ref["module"]
            if not Path(m_raw).is_absolute():
                rel_mod = (base_dir / m_raw).resolve()
                if rel_mod.is_file():
                    data = {**data, "reference": {**ref, "module": str(rel_mod)}}
        arena = data.get("arena")
        if isinstance(arena, dict) and isinstance(arena.get("module"), str):
            a_raw = arena["module"]
            if not Path(a_raw).is_absolute():
                rel_mod = (base_dir / a_raw).resolve()
                if rel_mod.is_file():
                    data = {**data, "arena": {**arena, "module": str(rel_mod)}}
        if isinstance(data.get("tasks"), list):
            fixed_tasks = []
            changed_tasks = False
            for t in data["tasks"]:
                if isinstance(t, dict) and isinstance(t.get("reference"), dict):
                    tref = t["reference"]
                    if tref.get("kind") == "python" and isinstance(tref.get("module"), str) and not Path(tref["module"]).is_absolute():
                        rel_mod = (base_dir / tref["module"]).resolve()
                        if rel_mod.is_file():
                            t = {**t, "reference": {**tref, "module": str(rel_mod)}}
                            changed_tasks = True
                fixed_tasks.append(t)
            if changed_tasks:
                data = {**data, "tasks": fixed_tasks}
    if not chain and isinstance(data, dict) and "~" in str(data.get("id", "")):
        raise ValueError(f"case {data.get('id')}: a case file's `id` has no `~`: that marks the id made for a chain's "
                         f"text, so that a chain never reads a file's baseline; give the file an id without it")
    composed = compose.is_short(data)
    if composed:
        if not isinstance(data.get("world"), str):
            raise ValueError(f"case {data.get('id')}: a case names its `world`")
        try:
            world = world or compose.world_named(data["world"])
            data = compose.expand(data, world)
        except ValueError as e:
            raise ValueError(f"chain {path_or_chain!r}: {e}" if chain else str(e)) from None
    case = Case.model_validate(data)
    world = world or WorldMap.load(case.world)
    if case.part is not None:
        raise ValueError(f"case {case.id}: a case file gives no `part`: it marks one task of a case in the making")
    if case.side is not None or case.stages:
        raise ValueError(f"case {case.id}: a case file gives no `side` or `stages` at the top: they mark one side's "
                         "view of a match, and a side gives its stages in `match.sides`")
    missing = sorted({m for leg in case.legs() for m in leg.check_names(world)} | set(case.check_names(world)))
    if missing:
        raise ValueError(f"case {case.id}: unknown {', '.join(missing)}")
    if len(case.objects) > 1:
        from .placement import object_starts  # inside: it imports this module

        try:
            for seed in dict.fromkeys(case.seeds.dev + case.seeds.test):
                object_starts(case, world.for_seed(seed), seed)
        except ValueError as e:
            raise ValueError(f"case {case.id}: {e}") from None
    # Held on a case the composer made. A file written out in full is held to it by the test over cases/
    # (tests/test_live_path.py), since one fixture older than the rule, tests/fixtures/q01.yaml, asks about the mover
    # `resident` by that word.
    for i, told in enumerate((case.tasks or [case]) if composed else [], 1):
        named = sorted(m.name for m in case.movers
                       if any(says_name(text, m.name) for text in (told.say, told.brief.text, told.brief.directions)))
        if named:
            raise ValueError(f"case {case.id}: {f'task {i}' if case.tasks else 'its task'} names {', '.join(named)} in "
                             f"what it tells the agent ({told.say!r}, or its brief), and no sentence an agent reads "
                             f"names a mover: give the mover another name, or say it another way")
    for i, leg in enumerate(case.legs() if case.tasks else []):
        if uses_answer(leg.success):
            raise ValueError(f"case {case.id}: task {i + 1} asks a question (`answered`), which a case with `tasks` "
                             f"does not take yet: an Inspect is a case of its own")
        if first_then(compile_check(leg.success, world)) is not None:
            raise ValueError(f"case {case.id}: task {i + 1} has parts of its own (`then`): give each as a task")
    trees = [("success", case.success)] + [(f"answer {name!r}", tree) for name, tree in case.answer.items()]
    trees += [(f"side {view.side}'s stage {st.name!r}", st.check) for view in case.sides() for st in view.stages
              if st.check is not None]
    for label, tree in trees:
        try:
            compile_check(tree, world)
        except (TypeError, KeyError, ValueError) as e:
            raise ValueError(f"case {case.id}: {label} check is malformed: {e}") from None
    if uses_answer(case.success) != bool(case.answer) or any(uses_answer(t) for t in case.answer.values()):
        raise ValueError(f"case {case.id}: a case that asks a question gives its `answer` and checks it with "
                         f"`answered` in its success check, and one that asks none does neither")
    for view in case.sides():  # a match's category is each side's
        if case.roster is None:
            then = first_then(compile_check(view.success, world))
            parts = len(then.parts) if then is not None else 1
            if len(case.category) != parts:
                raise ValueError(f"case {case.id}: category names {len(case.category)} parts and the success check"
                                 f"{'' if view.side is None else f' of side {view.side}'} has {parts}: give one category per "
                                 "part of its first `then`, or one for a check without")
        if view.side is not None and case.match is not None:
            from .references import SIDE_KINDS, kind

            if not kind(view).drives_sides:
                raise ValueError(f"case {case.id}: side {view.side}'s reference is of kind "
                                 f"{view.reference.get('kind')!r}, which drives a lone solver only; a side's is one of "
                                 f"{SIDE_KINDS}")
    return case
