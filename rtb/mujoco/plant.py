"""The MuJoCo plant: builds a case's world, attaches its robot, steps physics, controllers and movers.

- World: `scene.assemble` puts the world builder's geometry, region markers, loose objects, movers and the robots in one
  MjSpec (see scene.py); the plant compiles it and binds the robots to the model. Each robot is in `adapters`, by
  entity. A lone solver is "robot" (`adapter`), a match uses "a" and "b", and a roster names its own entities.
  Scripted robots also get an adapter, with their routes driven by the episode.
- A match's robots are each a solver's, with all a solver's own: its link or replay (`add_link`, `add_replay`, by entity),
  its number in the scene (`Robot.unit`: a 0, b 1), its report, its pacing and its record, saved in its side's part of
  the trial's record (rtb/record's `side`), and each may carry the launcher (its pellets below) and a camera of its own
  (below).
- Stepping: physics at the robots' timestep; every adapter's controllers before every physics step; movers advance at 50
  Hz using the robots' true positions for yielding. How the controllers run is the build's `stepping`, one of four: a
  lone robot's in turn on this thread (`One`); two whose per-step work waits on a program outside this process (a
  Crazyflie's firmware: the robot base's `splits`) each begun, a then b, and then each ended, a then b (`Split`): both
  firmwares run at once with no thread, the world reading their DONEs in that fixed order whichever finished first
  (rtb/hosts/firmware.py, "Two at once"); two on the real-time host under their one boot and one pacer (`Joint`, its
  `boot`); any other two each in a thread of its own, the physics step waiting for both (`Threads`, on its `pool`, a
  thread for each robot, which a joint boot uses too). The build moves it from `One` to the build's, and closing the
  robots back to `One` (`_stepping_to`, against `_STEPPING_NEXT`). Each touches only its own robot's controls and
  reads the shared state, so the run is the same to the bit either way.
  `step(dt)` runs whole physics steps up to the requested time, so the plant's clock can
  trail the runner's by under one step (float sums over many ticks now and then drop the last).
- Truth: positions of every robot, its attachments' points (`attachments`, by entity: `a/balloon`'s centre;
  rtb/mujoco/attachments.py) with their footprints, every mover and every case object; contacts are MuJoCo's, mapped to entity names
  (a robot touching another is one pair), accumulated over the last `step` call (so a touch between ticks is not
  lost; contacts.py), with `engine_contacts=True`. Its extras: each robot's facts (`robots`, by entity, read with
  `State.robot`): touching anything static but the floor, fallen, and its true yaw (`yaw`, which a kit's pilot and
  the push reference read); and each loose object's (`objects`, read with `State.object`): touching anything static,
  the floor included (`held`), and for one that is set going (`ObjectSpec.velocity`) when it was released
  (`released_t`: objects.py's `Releases`, stepped with the movers). Once
  the episode has said which entities the case's `in_view` checks and the in-process agent look for (`look_for`), and
  a lone solver has a camera, also each of its cameras' views and the lines of sight from each to those entities
  (`cameras`, `sight`: sight.py), with no rendering; otherwise neither is computed (a match's checks look for nothing).
- Camera: a robot option `camera: {hz, width, height, fovy, pitch_deg}` gives the robot its kit's front camera,
  mounted where its adapter says (`camera_mount`), and capability `camera.front`. Each solver's camera is an `Eye`
  (eye.py) in `eyes`, by entity: a lone solver's, and in a match each side's, with a part of its own in its device's
  renderer, its own pictures (its side's `eyes/` in `record_dir`, a/eyes and b/eyes) and its own observation; neither
  side is served the other's pictures (`cam_cfg` and `camera` are a lone solver's). Frames are rendered only when the
  plant is made with `render=True` (`python -m rtb.trial` does; scripted runs and tests do not): its device's renderer
  draws the world's visual model (rtb/render/camera.py) from the poses at each frame time while physics keeps running,
  and `observe` returns the newest frame, stamped with the simulation time it shows. A kit's camera may add the video
  link's latency (a frame is served once it is `latency_s` old) and drop the stamp for the agent (`agent_obs`: raw
  video has no capture time; the harness keeps it). Worlds without a layout have no visual model.
  With `record_dir` (the trial's record) given when the plant is made, every picture is also kept in its robot's `eyes/`
  there, in a folder of its camera's name (a trial keeps what its robot's cameras saw).
  A robot's further cameras (`camera_views`: LeKiwi's wrist camera) are drawn by the same camera, one slot, after the
  front one and from the same moment's poses: the frame holds each one's picture under `views` (name: picture), so
  they reach `observe` together, with the front frame's time, latency and stamp. The referee's lines of sight
  (`look_for`) are every camera's (`view_fields`: the wrist camera's as the agent gets its picture, turned upright).
  The camera also draws the case's loose objects and its other robots, and the robot's own links when its adapter says
  its camera can see them (`camera_sees_self`: an arm's gripper, the K1's feet), posed each frame, but for the links
  the adapter names as the camera's housing (`camera_housing`: the K1's head shell) and the parts that lie wholly
  within the render's near clip of one of its cameras (`lens_housing`: LeKiwi's front lens box). The camera's
  configuration and worker are in camera.py, and what one robot's camera draws and when in eye.py.
- Pellets: a robot that `fires` (the Crazyflie with its launcher deck) hands the plant its shots after each control
  step (`Robot.fired`); the plant fires them into `pellets` (pellets.py), which applies their pushes around the next
  physics step and flies the pellets after it. What a robot's pellets struck over the last `step` call is its fact
  `struck` (entities, as the contacts name them), only when there is any; every camera draws the streaks and marks
  (in a match both drones' cameras, each its own shots from 1 m out), and the run's record keeps them with the poses.
  With no robot that fires, none of this runs.
- Supply pads: a match with `supply` (the hunt) serves a robot that fires once it has stayed on a pad, its motors
  stopped, for the pads' `park_s`, at the end of each `step` call (supply.py): its kit's `resupply`. Its kit's own facts
  (`Robot.facts`: a launcher's rounds, shots and services) are in its facts for the referee, and so is the pad its
  centre is over (`on_pad`, the pad's name or None, by the service's own `Supply.on_pad`), which the check `on_pad`
  reads, so a stage and the service never disagree about where a pad is.
- Spectators: each spectator (`add_spectator`) is told of the built scene once, before the robot boots (the run's record:
  rtb/record), and `record_geometry` exports the robots' and the objects' visual geoms for it (rtb/record/poses.py).
- The robot answers for its commands: which it refuses, its interface, what `observe` reports and its camera's
  configuration (`Robot.refuse`, `interface`, `observe`, `camera_config`); the plant asks,
  puts `t` first and the camera frame last. A kit (rtb/kits/, a real product) takes only its own SDK's commands,
  checked by its sheet; `observe` is then {t, state, camera?} and any key the sheet lists, where `state` is what the
  product reports (never the true pose). Its camera is the sheet's, on the body the sheet names (a head that turns),
  and its frames reach `observe` only while the kit streams; the case sets only the camera's rate.
- Setup: what the build and the boot read is in place before them. `record_dir` and `streams_exchanged` are given when
  the plant is made, and fixed. Links, replays and spectators are added by others before the reset (`add_link`,
  `add_replay`, `add_spectator`), and a plant runs episode after episode. Its `setup` says where it is: open (made, or
  its robots closed, as each build first does), built (its robots bound, not started: the build has fixed this
  episode's links and replays, so one added now is refused by name, never silently left out) and reset (its spectators
  told, its robots started: what is added now is the next build's and the next reset's).
- An onboard program (LeKiwi's host: `Robot.start`, `save`, `close`): the plant tells each solver's robot its wire
  (`add_link`, by `Wire.attach`) or the log to replay (`add_replay`) before reset, and its camera's
  frames (`camera_feed`, the newest the video link has delivered at a time) once the first is in; each robot starts its
  program at the end of reset, in the order of `adapters`, saves its record with the episode's, and ends it when the
  plant resets or closes.
"""

from __future__ import annotations

import contextlib
import enum
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING

import mujoco
import numpy as np

from .. import record
from ..core.case import Case
from ..core.checks import State
from ..core.placement import object_starts, objects_present
from ..core.rng import domain_key, rng_stream, side_rng
from ..core.plant import Plant
from ..core.schedule import Ticker
from ..core.world import WorldMap
from ..moves import no_move, refused
from . import diverged
from .contacts import Contacts
from .eye import Eye
from .geoms import export_geometry, write_npz
from .body import SensorGeometry
from .model_cache import compiled as compile_scene
from .movers import MoverBodies, mover_zspan
from .multirate import MultiRateSchedule
from .objects import Releases, object_bodies
from .pellets import Pellets, Target
from .robots.base import Robot
from .scene import prefix_of
from .sight import Sight, sight_views
from .stations import station_bodies, worked_geoms
from .supply import Supply

if TYPE_CHECKING:
    from ..hosts.realtime.kit import JointBoot

# Rates, in simulated seconds. Physics steps at the robot's own timestep; the robot's control tick runs inside the
# robot (`adapter.control`, before every physics step); the movers run here, on the physics steps where their ticker
# falls due; camera frames are requested at the camera's `hz`.
MOVER_DT = 0.02  # 50 Hz


class Setup(enum.Enum):
    """Where a plant's setup is (the module's text, "Setup")."""

    OPEN = "open"
    BUILT = "built"
    RESET = "reset"


_SETUP_NEXT: dict[Setup, frozenset[Setup]] = {
    Setup.OPEN: frozenset({Setup.BUILT}),
    Setup.BUILT: frozenset({Setup.RESET, Setup.OPEN}),
    Setup.RESET: frozenset({Setup.OPEN}),
}


@dataclass(frozen=True)
class One:
    """A lone robot's controllers, in turn on the physics step's thread (the module's text, "Stepping")."""


@dataclass(frozen=True)
class Split:
    """Two robots' per-step work each begun, then each ended, in order (the module's text, "Stepping")."""


@dataclass(frozen=True)
class Threads:
    """Two robots' controllers each in a thread of `pool` (the module's text, "Stepping")."""

    pool: ThreadPoolExecutor


@dataclass(frozen=True)
class Joint:
    """Two robots on the real-time host under their one boot and one pacer (`boot`), started on `pool`'s threads (the
    module's text, "Stepping")."""

    boot: JointBoot
    pool: ThreadPoolExecutor
    local: tuple[Robot, ...]


Stepping = One | Split | Threads | Joint
_ONE, _SPLIT = One(), Split()
_STEPPING_NEXT: dict[type, frozenset[type]] = {
    One: frozenset({Split, Threads, Joint}),
    Split: frozenset({One}),
    Threads: frozenset({One}),
    Joint: frozenset({One}),
}


class MujocoPlant(Plant):
    engine = "mujoco"
    # Only offline sweeps wait for each exposure. A live world never waits for the renderer.
    on_exposure = None

    def __init__(
        self,
        render: bool = False,
        record_dir: Path | None = None,
        streams_exchanged: bool = False,
        *,
        direct_dev: bool = False,
        headless_physics: bool = False,
    ):
        self.adapters: dict[str, Robot] = {}  # each robot's body, by entity
        self.render = render
        self._direct_dev = bool(direct_dev)
        self._headless_physics = bool(headless_physics and not render and record_dir is None)
        self._record_dir, self._streams_exchanged = record_dir, streams_exchanged
        self.eyes: dict[str, Eye] = {}  # each solver's camera, by entity, for those that have one (eye.py)
        self.sights: dict[str, Sight] = {}  # per-entity lines of sight for the referee's in_view checks (`look_for`)
        self._links: dict = {}  # each solver's product wire a client drives its robot over, by entity (`Wire.attach`)
        self._replays: dict[str, Path] = {}  # each solver's run log its robot replays, by entity (rtb/testing/replay.py)
        self.stepping: Stepping = _ONE  # the build's (the module's text, "Stepping"); only `_stepping_to` sets it
        self._spectators: list = []  # each told once of the built scene, before the robot boots (rtb/record/)
        self.setup = Setup.OPEN  # the module's text, "Setup"
        self.supply: Supply | None = None  # a match's supply pads (supply.py), from `build`
        self.schedule: MultiRateSchedule | None = None
        self._step_idx: int = 0
        self._keyframes = None
        self._physics_ring = None
        self._realism = None
        self._driven = None
        self.surface_friction = None

    @property
    def record_dir(self) -> Path | None:
        """The trial's record, whose robots' `eyes/` keep every camera's pictures (a match's: each side's), or None:
        given when made."""
        return self._record_dir

    @property
    def streams_exchanged(self) -> bool:
        """A match's two robots each on the other's noise stream (`build`; the mirror gate's exchange,
        rtb/core/runner.py's `gate_match`): given when made."""
        return self._streams_exchanged

    @property
    def adapter(self) -> Robot | None:
        """A lone solver's robot; None in a match, whose two are `adapters["a"]` and `["b"]`."""
        return self.adapters.get("robot")

    def body(self, robot: str = "robot") -> Robot:
        return self.adapters[robot]

    def lag_line_s(self, robot: str = "robot") -> float:
        return self.body(robot).lag_line_s

    def invalidate_sights(self) -> None:
        """A probe changed poses without advancing time. Every observer's view may have changed."""
        for sight in self.sights.values():
            sight.invalidate()

    @property
    def cam_cfg(self) -> dict | None:
        """A lone solver's camera's configuration; None without one, and in a match (each side's: `eyes`)."""
        eye = self.eyes.get("robot")
        return None if eye is None else eye.cfg

    @property
    def camera(self):
        """A lone solver's camera's renderer; None without one, on a plant that does not render, and in a match."""
        eye = self.eyes.get("robot")
        return None if eye is None else eye.camera

    @property
    def capabilities(self) -> set[str]:
        return set() if self.adapter is None else self._capabilities("robot")

    def _capabilities(self, robot: str) -> set[str]:
        """A robot's own, and `camera.front` for a solver the case gave a camera."""
        camera = {"camera.front"} if robot in self.eyes else set()
        return set(self.body(robot).capabilities) | camera

    # ---------------------------------------------------------------- setup
    @property
    def links(self) -> MappingProxyType:
        """Each solver's wire, by entity, as `add_link` was given them: read-only (rtb/core/runner.py's match reads
        which sides a client drives over its wire)."""
        return MappingProxyType(self._links)

    def add_link(self, entity: str, wire) -> None:
        """The product wire a client drives `entity`'s robot over (`Wire.attach`), for the next build."""
        self._unbuilt("add_link")
        self._links[entity] = wire

    def add_replay(self, entity: str, log: Path) -> None:
        """The run log `entity`'s robot replays (rtb/testing/replay.py), for the next build."""
        self._unbuilt("add_replay")
        self._replays[entity] = log

    def add_spectator(self, spectator) -> None:
        """`spectator(case, seed)` is told once of the built scene at the next reset, before the robot boots
        (rtb/record/). Taken in every setup: one added while built is this reset's, one added once reset the next's."""
        self._spectators.append(spectator)

    def _unbuilt(self, call: str) -> None:
        """Refuses `call` between the build and its reset, which the build has fixed the links and replays of."""
        if self.setup is Setup.BUILT:
            raise refused("MujocoPlant", call, self.setup)

    def _setup_to(self, new: Setup) -> None:
        """The one move of `setup` (the module's text), refused by name where `_SETUP_NEXT` doesn't hold it."""
        if new not in _SETUP_NEXT[self.setup]:
            raise no_move("MujocoPlant", self.setup, new)
        self.setup = new

    def _stepping_to(self, new: Stepping) -> None:
        """The one move of `stepping` (the module's text, "Stepping"), refused by name where `_STEPPING_NEXT` doesn't
        hold it."""
        if type(new) not in _STEPPING_NEXT[type(self.stepping)]:
            raise no_move("MujocoPlant", self.stepping, new)
        self.stepping = new

    # ---------------------------------------------------------------- build
    def reset(self, case: Case, seed: int) -> dict:
        self.build(case, seed)
        spectators, self._spectators = self._spectators, []
        self._setup_to(Setup.RESET)
        for spectator in spectators:
            spectator(case, seed)
        stepping = self.stepping
        if isinstance(stepping, Joint):
            for robot in stepping.local:
                robot.start(case, seed)
            stepping.boot.boot(case, seed, stepping.pool, self._park_until_ready(stepping.local))
        else:
            for robot in self.adapters.values():  # each boots in turn, the world's clock stopped (a kit's `start`)
                robot.start(case, seed)
        if self._realism is not None:
            self._realism.publish(float(self.data.time), self.adapters, reset=True)
        return self.observe(next(iter(self.adapters)))

    def _park_until_ready(self, local):
        """Hold the unpowered peers at spawn during the computers' pre-trial boot only."""
        if not local:
            return None
        model, data = self.model, self.data
        bodies = set().union(*(a.view.bodies for a in local))
        joint = np.isin(model.jnt_bodyid, list(bodies))
        pos = np.repeat(joint, np.diff(np.append(model.jnt_qposadr, model.nq)))
        vel = joint[model.dof_jntid]
        q, v = data.qpos[pos], data.qvel[vel]

        def park():
            data.qpos[pos], data.qvel[vel] = q, v
            data.qacc_warmstart[vel] = 0.

        return park

    def build(self, case: Case, seed: int) -> None:
        """The episode's scene at its start, every robot bound and its camera set, with no robot started: what `start`
        runs (a kit's firmware, its maker's programs) runs only in `reset`. Without a step, the truth stands every
        body where the seed puts it (rtb/testing/inaction.py's resting facts)."""
        world = WorldMap.load(case.world).for_seed(seed)
        self.world = world
        self.seed = int(seed)
        self._close_robots()
        for spec in case.scripted:
            if spec.entity in self._links or spec.entity in self._replays:
                raise ValueError(f"{case.id}: scripted robot {spec.entity} takes its commands from its route")
        self.model, self.movers, self.adapters = compile_scene(
            case, world, seed, direct_dev=self._direct_dev, headless_physics=self._headless_physics
        )
        self.realized_perturbations = None
        friction_scale = 1.0
        if case.perturbations is not None and case.perturbations.active:
            realized = case.perturbations.sample(seed)
            self.realized_perturbations = realized.to_dict()
            friction_scale = float(realized.friction_scale)
            if abs(realized.mass_scale - 1.0) > 1e-9:
                # Scale all dynamic bodies; keep micro-quadrotor Crazyflie within physical thrust-to-weight flight envelope
                cf_bodies: set[int] = set()
                for entity, ad in self.adapters.items():
                    if getattr(ad, "name", "") == "crazyflie":
                        pref = prefix_of(entity)
                        for b in range(1, self.model.nbody):
                            if (self.model.body(b).name or "").startswith(pref):
                                cf_bodies.add(b)
                if cf_bodies:
                    cf_scale = max(0.75, min(1.18, float(realized.mass_scale)))
                    for b in range(1, self.model.nbody):
                        sc = cf_scale if b in cf_bodies else float(realized.mass_scale)
                        self.model.body_mass[b] *= sc
                        self.model.body_inertia[b] *= sc
                else:
                    self.model.body_mass[1:] *= realized.mass_scale
                    self.model.body_inertia[1:] *= realized.mass_scale
            if abs(realized.friction_scale - 1.0) > 1e-9:
                self.model.geom_friction[:, 0] *= realized.friction_scale
                if self.model.npair > 0:
                    self.model.pair_friction[:, :2] *= realized.friction_scale
            if any(abs(v) > 1e-12 for v in realized.wind_mps):
                self.model.opt.wind[:3] = realized.wind_mps
                # Ensure MuJoCo computes aerodynamic drag when wind is injected into vacuum-default worlds
                if float(self.model.opt.density) <= 0.0:
                    self.model.opt.density = 1.225
                if float(self.model.opt.viscosity) <= 0.0:
                    self.model.opt.viscosity = 1.8e-5
            if abs(realized.light_scale - 1.0) > 1e-9 and self.model.nlight > 0:
                self.model.light_diffuse[:] = np.clip(self.model.light_diffuse * realized.light_scale, 0.0, 2.0)
                self.model.light_ambient[:] = np.clip(self.model.light_ambient * realized.light_scale, 0.0, 2.0)
        from .tribology import SpatialFloorFriction

        self.surface_friction = SpatialFloorFriction.from_scene(
            self.model, case, world, seed, friction_scale=friction_scale, adapters=self.adapters
        )
        self.data = mujoco.MjData(self.model)
        # Apply seed-specific freejoint loose-object poses directly into MjData.qpos & MjModel.qpos0
        # so multi-seed rollouts share one cached MjModel (~5 ms copy) instead of recompiling MjSpec per seed.
        obj_starts = object_starts(case, world, seed)
        for o in objects_present(case, seed):
            if o.shape == "knife":
                continue
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"object/{o.name}")
            if bid >= 0 and int(self.model.body_jntnum[bid]) == 1:
                jid = int(self.model.body_jntadr[bid])
                if int(self.model.jnt_type[jid]) == int(mujoco.mjtJoint.mjJNT_FREE):
                    qadr = int(self.model.jnt_qposadr[jid])
                    ox, oy, oz, oyaw = obj_starts[o.name]
                    q = [float(ox), float(oy), float(oz), math.cos(oyaw * 0.5), 0.0, 0.0, math.sin(oyaw * 0.5)]
                    self.data.qpos[qadr : qadr + 7] = q
                    self.model.qpos0[qadr : qadr + 7] = q
        if self.streams_exchanged and len(self.adapters) != 2:
            raise ValueError(f"{case.id}: noise streams are exchanged between a match's two robots, not "
                             f"{len(self.adapters)}")
        streams = list(self.adapters)
        if self.streams_exchanged:
            streams.reverse()
        geometry = SensorGeometry()
        imu_drift = float(case.realism.resolved()["imu_bias_drift"])
        for i, (entity, robot) in enumerate(self.adapters.items()):
            robot.sensor_geometry = geometry
            robot.world, robot.unit, robot.entity = world, i, entity
            robot.surface_map = self.surface_friction
            robot.link, robot.replay_of = self._links.get(entity), self._replays.get(entity)
            robot.noise_stream = stream = streams[i]
            robot.imu_bias_drift = imu_drift
            rng = rng_stream(seed, "robot", stream) if case.roster else side_rng(seed, stream)
            robot.bind(self.model, self.data, prefix_of(entity), rng)
        self.mover_bodies = MoverBodies(self.model, self.movers)
        self.mover_bodies.write(self.data)
        mujoco.mj_forward(self.model, self.data)
        if self.surface_friction is not None:
            self.surface_friction.sync(self.model, self.data, force=True)
        # each robot's body origin as the plant set it down on its spawn's floor: the level a ground body's drop is
        # measured from (`_facts`' set_down_z; rtb/core/safety.py, `DROP_M`). Every kit is set down at rest, within
        # 5 mm of where it settles unpowered (DROP_M's measures)
        self.set_down = {entity: float(self.data.xpos[a.view.root][2]) for entity, a in self.adapters.items()}
        self.object_bodies = object_bodies(self.model, case, seed)
        self.station_bodies = station_bodies(self.model)  # a station's board and tray, drawn as the objects are
        self.objects = {o.name: o for o in objects_present(case, seed)}
        # Discover articulated object joints (`articulated/<obj>/<joint>`) and handle sites (`articulated/<obj>/handle`)
        self.articulated_joints: dict[str, dict[str, int]] = {}
        self.articulated_bodies: dict[str, int] = {}
        self.articulated_moving_bodies: list[int] = []
        self.articulated_handles: dict[str, int] = {}
        articulated_geoms: set[int] = set()
        for j in range(self.model.njnt):
            jname = self.model.joint(j).name
            if jname.startswith("articulated/"):
                parts = jname.split("/", 2)
                if len(parts) == 3:
                    self.articulated_joints.setdefault(parts[1], {})[parts[2]] = int(self.model.jnt_qposadr[j])
        for b in range(self.model.nbody):
            bname = self.model.body(b).name
            if bname.startswith("articulated/"):
                if bname.count("/") == 1:
                    self.articulated_bodies[bname.split("/", 1)[1]] = b
                if int(self.model.body_jntnum[b]) > 0:
                    self.articulated_moving_bodies.append(b)
        for s in range(self.model.nsite):
            sname = self.model.site(s).name
            if sname.startswith("articulated/") and sname.endswith("/handle"):
                self.articulated_handles[sname.split("/")[1]] = s
        walkable_geoms: set[int] = set()
        fixed_bases = [self.data.xpos[a.view.root] for a in self.adapters.values() if getattr(a, "fixed", False)]
        for g in range(self.model.ngeom):
            gname = self.model.geom(g).name
            if gname.startswith("articulated/"):
                articulated_geoms.add(g)
            elif gname.startswith(("place/ramp/", "place/stairs/", "place/hfield/", "place/road/")) or gname.endswith("/raised_floor"):
                walkable_geoms.add(g)
            elif gname.startswith("place/") and gname.endswith("/top"):
                # Walkable low platform/deck (<= 0.55 m, e.g. loading_deck) OR tabletop work surface supporting a mounted arm
                top_z = float(self.data.geom_xpos[g][2] + self.model.geom_size[g][2])
                if top_z <= 0.55 or any(abs(float(bp[2]) - top_z) <= 0.18 for bp in fixed_bases):
                    walkable_geoms.add(g)
        self.releases = Releases(self.model, case, seed)  # the objects set going, and when each was (objects.py)
        self.sights = {}
        robot_bodies = {entity: robot.view.bodies for entity, robot in self.adapters.items()}
        # Identify end-effector / gripper / finger bodies on manipulator-equipped robots so `held` rejects chassis bumps
        _grip_tokens = ("gripper", "finger", "jaw", "hand", "palm", "rubber_tip", "wrist_3", "ee_", "end_link")
        gripper_bodies: dict[str, set[int]] = {}
        for entity, robot in self.adapters.items():
            if robot.hand_pos() is None and not getattr(getattr(robot, "traits", None), "manipulators", None):
                continue
            gb: set[int] = set()
            for bid in robot.view.bodies:
                bname = (self.model.body(bid).name or "").lower()
                if any(tok in bname for tok in _grip_tokens):
                    gb.add(int(bid))
            if gb:
                gripper_bodies[entity] = gb
        self.attachments = {f"{entity}/{name}": (entity, body) for entity, robot in self.adapters.items()
                            for name, body in robot.attachments.items()}
        self.contacts = Contacts(
            self.model, robot_bodies, self.movers, self.object_bodies, self.attachments,
            set(worked_geoms(self.model, case, world)) | articulated_geoms | walkable_geoms,
            gripper_bodies=gripper_bodies,
        )  # station + articulated + walkable Place terrain/decks: never false-positive static bumps
        self.pellets = None
        if any(a.fires for a in self.adapters.values()):
            targets = {entity: Target(a.view.root, frozenset(a.view.bodies), float(a.radius))
                       for entity, a in self.adapters.items()}
            self.pellets = Pellets(self.model, self.data, targets, self.contacts.geom_entity, self.contacts.names)
        self.supply = None
        supply = case.match.supply if case.match is not None else None
        if supply is not None:  # the hunt's pads (supply.py): each one's centre and half side, as placed on this seed
            starts = object_starts(case, world, seed)
            spec = {o.name: o for o in case.objects}
            self.supply = Supply({p: (starts[p][0], starts[p][1], spec[p].extent()[0] / 2) for p in supply.pads
                                  if p in starts}, supply.park_s)
            for a in self.adapters.values():
                if a.fires:
                    a.start_empty = supply.start_empty
        self.t_target, self.mover_ticker = 0.0, Ticker(MOVER_DT)
        dt_base = float(self.model.opt.timestep)
        self.schedule = MultiRateSchedule(
            dt_base_s=dt_base,
            dividers={e: a.step_divider for e, a in self.adapters.items()},
            entity_dts={e: dt_base * a.step_divider for e, a in self.adapters.items()},
        )
        self._step_idx = 0
        self._samplers = [a for a in self.adapters.values() if hasattr(a, "sample_sensors")]
        for robot in self._samplers:
            robot.sample_sensors(float(self.data.time))
        self._realism = None
        if case.realism.physics_active:
            from .realism import RealismEngine

            self._realism = RealismEngine(case.realism, case, seed)
            self._realism.publish(float(self.data.time), self.adapters)
        from .driven import DrivenDynamics

        driven = DrivenDynamics(self.model, case, world, seed, self.object_bodies)
        self._driven = driven if driven.active else None
        if self._keyframes is not None:
            self._keyframes.close()
            self._keyframes = None
        self._physics_ring = None
        if self._record_dir is not None:
            from ..record.capture import KeyframeTape, PhysicsRingBuffer

            self._keyframes = KeyframeTape(record.world(self._record_dir) / "keyframes.mjstate", self.model)
            self._keyframes.maybe_capture(self.model, self.data, force=True)
            probes = {a: read for robot in self.adapters.values() for a, read in robot.motor_probes}
            self._physics_ring = PhysicsRingBuffer(self.model, motor_probes=probes)
            self._physics_ring.maybe_sample(self.model, self.data, force=True)
        self._start_camera(case, world, seed)
        if len(self.adapters) > 1:
            robots = list(self.adapters.values())
            if all(a.splits for a in robots):
                self._stepping_to(_SPLIT)
            else:
                pool = ThreadPoolExecutor(len(robots), thread_name_prefix="rtb-tick")
                computers = [a for a in robots if getattr(a, "on_wall_clock", False)]
                if computers:
                    from ..hosts.realtime.kit import (
                        JointBoot,  # a match on the real-time host: one boot, one pacer
                    )

                    local = tuple(a for a in robots if not getattr(a, "on_wall_clock", False))
                    self._stepping_to(Joint(JointBoot(computers, self.model, self.data), pool, local))
                else:
                    self._stepping_to(Threads(pool))
        self._setup_to(Setup.BUILT)

    def _start_camera(self, case: Case, world: WorldMap, seed: int) -> None:
        """Each solver's camera, where its case gives it one (`eyes`), started when the plant renders."""
        self._close_eyes()
        for view in case.sides():
            entity = view.side or view.robot.entity
            cfg = self.adapters[entity].camera_config(view.robot.options.get("camera"))
            if cfg is not None:
                cfg["seed"] = domain_key("camera", int(cfg.get("seed", seed)), self.adapters[entity].noise_stream)
                self.eyes[entity] = Eye(self, entity, cfg, on_exposure=self.on_exposure)
        if not self.render or not self.eyes:
            return
        if "layout" not in world.extra and "place" not in world.extra:
            raise ValueError(f"world {world.name} has no render scene (no layout); its robots cannot have cameras")
        for entity, eye in self.eyes.items():
            eye.start(world, seed, None if self.record_dir is None else record.eyes(self.record_dir, entity))

    def sight_views(self) -> dict | None:
        """Each of a lone solver's cameras' pose, vertical field and aspect, by name (the truth's `cameras` extra);
        None without a camera, and in a match."""
        return None if self.cam_cfg is None else sight_views(self.adapter, self.cam_cfg)

    def look_for(self, reach: dict[str, float]) -> None:
        """From now on the truth carries each camera-equipped robot's views and lines of sight to `reach` (sight.py)."""
        if not reach or not self.eyes:
            self.sights = {}
            return
        self.sights = {entity: Sight(self, reach, entity=entity) for entity in self.eyes}

    def radio_los_fn(self):
        """Return a MuJoCo geometry raycast LOS callback for `RadioMedium`."""
        from .radio import mujoco_los_fn

        return mujoco_los_fn(self)

    # ---------------------------------------------------------------- run
    def refuse(self, cmd: dict, robot: str = "robot") -> str | None:
        return self.body(robot).refuse(cmd, self._capabilities(robot))

    def interface(self, robot: str = "robot") -> dict | None:
        return self.body(robot).interface()

    def command(self, cmd: dict, robot: str = "robot") -> dict:
        reason = self.refuse(cmd, robot)
        if reason:
            return {"ok": False, "reason": reason}
        if self._realism is not None and self._realism.enqueue_command(float(self.data.time), robot, cmd):
            return {"ok": True, "delayed_ms": self._realism.cfg["control_delay_ms"]}
        return self.body(robot).command(cmd, float(self.data.time))

    def step(self, dt: float) -> None:
        m, d = self.model, self.data
        self.t_target += dt
        h = m.opt.timestep
        self.contacts.clear()
        pellets = self.pellets
        if pellets is not None:
            pellets.struck.clear()
        stepping = self.stepping
        kind = type(stepping)
        eyes = list(self.eyes.values())
        multirate = self.schedule is not None and self.schedule.is_multirate
        while d.time + 0.5 * h <= self.t_target:
            if self.mover_ticker.fire(float(d.time)):
                robots = [(a.view.pos()[:2], a.radius) for a in self.adapters.values()]
                self.movers.step(float(d.time), MOVER_DT, robots)
                self.mover_bodies.write(d)
                if self.releases.objects:
                    self.releases.step(m, d, float(d.time), robots[0] if robots else None)
            if self._realism is not None:
                self._realism.before_control(float(d.time), self.adapters)
            if kind is Joint:
                # The host paces every physics step. Each controller retains its own period.
                stepping.boot.control(float(d.time))
                for robot in stepping.local:
                    if self._step_idx % robot.step_divider == 0:
                        robot.control(float(d.time))
            elif multirate:
                now_t = float(d.time)
                due = [a for a in self.adapters.values() if self._step_idx % a.step_divider == 0]
                if due:
                    splitters = [a for a in due if a.splits]
                    direct = [a for a in due if not a.splits]
                    for a in splitters:
                        a.control_begin(now_t)
                    if len(direct) > 1 and isinstance(stepping, Threads):
                        for done in [stepping.pool.submit(a.control, now_t) for a in direct]:
                            done.result()
                    else:
                        for a in direct:
                            a.control(now_t)
                    for a in splitters:
                        a.control_end(now_t)
            elif kind is Split:  # each robot's per-step work set going, then each waited for, in order
                for a in self.adapters.values():
                    a.control_begin(float(d.time))
                for a in self.adapters.values():
                    a.control_end(float(d.time))
            elif kind is One:
                for a in self.adapters.values():
                    a.control(float(d.time))
            else:  # each robot's controllers at once (the module's text), the step waiting for every one
                for done in [stepping.pool.submit(a.control, float(d.time)) for a in self.adapters.values()]:
                    done.result()
            for eye in eyes:
                eye.tick()
            if self.surface_friction is not None:
                self.surface_friction.sync(m, d)
            if self._driven is not None:
                self._driven.before_step(m, d, self.contacts)
            if self._realism is not None:
                self._realism.before_step(m, d, self.adapters, self.object_bodies)
            try:
                if pellets is None:
                    diverged.step(m, d)
                else:
                    for entity, a in self.adapters.items():
                        for shot in a.fired():
                            pellets.fire(entity, shot, float(d.time))
                    pellets.apply()
                    diverged.step(m, d)
                    pellets.release()
                    pellets.fly(float(d.time), h)
            finally:
                if self._driven is not None:
                    self._driven.after_step(d)
                if self._realism is not None:
                    self._realism.after_step(d, m)
            self._step_idx += 1
            self.contacts.collect(d)
            for robot in self._samplers:
                if robot.sample_sensors(float(d.time)) and self._realism is not None:
                    self._realism.publish_state(float(d.time), robot)
            if self._realism is not None:
                self._realism.publish(float(d.time), self.adapters)
        if self.supply is not None:
            self.supply.step(float(d.time), self.adapters)
        if self._keyframes is not None:
            self._keyframes.maybe_capture(m, d)
        if self._physics_ring is not None:
            self._physics_ring.maybe_sample(m, d)
        for eye in eyes:
            eye.tick()

    # ---------------------------------------------------------------- read
    def render_depth(self, robot: str = "robot") -> np.ndarray | None:
        """Render a pixel-aligned float32 realistic metric depth map (metres) matching `robot`'s primary RGB camera."""
        from ..render.place_service import draw_pose
        from .camera import degrade_depth, depth_limits

        eye = self.eyes.get(robot)
        if eye is None:
            return None
        w = int(eye.cfg.get("width", 640))
        h = int(eye.cfg.get("height", 480))
        fovy = float(eye.cfg.get("fovy", 74.0))
        cache = getattr(self, "_depth_renderers", None)
        if cache is None:
            cache = self._depth_renderers = {}
        raw_d = draw_pose(self.model, self.data, cache, eye.pose(), w, h, fovy,
                          hide_geoms=eye.lens_housing(), depth=True)
        drng = rng_stream(self.seed, "explicit_depth", self.body(robot).noise_stream, round(self.data.time * 1e9))
        d_min, d_max = depth_limits(getattr(self.adapters.get(robot), "name", ""))
        return degrade_depth(raw_d, min_m=d_min, max_m=d_max, rng=drng)

    def observe(self, robot: str = "robot") -> dict:
        """t, then what the robot reports (`Robot.observe`), then the newest camera frame the video link has delivered
        (one at least the camera's latency old). The frame keeps its `t` here; a product whose stream carries none
        loses it in `agent_obs`."""
        a = self.body(robot)
        now = float(self.data.time)
        obs = self._realism.observation(a.noise_stream) if self._realism is not None else None
        if obs is None:
            obs = {"t": now, **a.observe()}
        eye = self.eyes.get(robot)
        if eye is not None and eye.camera is not None:  # its own camera's, never another's
            frame = eye.ready(now)
            if frame is not None:
                obs["camera"] = frame
        return obs

    def agent_obs(self, obs: dict, robot: str | None = None) -> dict:
        frame = obs.get("camera")
        adapter = self.adapters[robot] if robot and robot in self.adapters else next(iter(self.adapters.values()))
        if frame is None or adapter.camera_stamped:
            return obs
        return {**obs, "camera": {k: v for k, v in frame.items() if k != "t"}}

    def truth(self) -> State:
        pos = {entity: a.view.pos() for entity, a in self.adapters.items()} | self.movers.positions()
        for entity, a in self.adapters.items():
            hand = a.hand_pos()
            if hand is not None:
                pos["hand" if entity == "robot" else f"{entity}/hand"] = hand
        frames = {}
        for name, (_, b) in self.attachments.items():  # an attachment's point: a balloon's centre, a needle's tip
            pos[name] = self.data.xpos[b].copy()
        for name, b in self.object_bodies.items():
            pos[name] = self.data.xpos[b].copy()
            frames[name] = self.data.xmat[b].reshape(3, 3).copy()
        for name, b in self.articulated_bodies.items():
            pos.setdefault(name, self.data.xpos[b].copy())
        for name, s_id in self.articulated_handles.items():
            pos[f"{name}/handle"] = self.data.site_xpos[s_id].copy()
        zspan = {entity: (float(pos[entity][2]) - a.half_height, float(pos[entity][2]) + a.half_height)
                 for entity, a in self.adapters.items()}
        zspan |= {mv.name: mover_zspan(mv.kind, mv.radius) for mv in self.movers}
        for entity, a in self.adapters.items():
            hkey = "hand" if entity == "robot" else f"{entity}/hand"
            if hkey in pos:
                hz = float(pos[hkey][2])
                zspan[hkey] = (hz - 0.03, hz + 0.03)
        for name, (robot, _) in self.attachments.items():
            r_att = float(self.adapters[robot].ATTACHMENTS[name.split("/", 1)[1]].radius)
            pz = float(pos[name][2])
            zspan[name] = (pz - r_att, pz + r_att)
        for name in self.object_bodies:
            zspan[name] = self.objects[name].zspan(float(pos[name][2]))
        for name in self.articulated_bodies:
            if name in pos and name not in zspan:
                az = float(pos[name][2])
                zspan[name] = (az - 0.12, az + 0.12)
        extra = {"robots": {entity: self._facts(entity) for entity in self.adapters}}
        if self.contacts.gripper_objects:
            extra["gripper_contacts"] = {r: set(objs) for r, objs in self.contacts.gripper_objects.items()}
        if frames:
            extra["object_frames"] = frames  # each object's rotation matrix, for privileged references
            # each object's facts (`State.object`): touching anything static (floor included), orientation (`up_z`,
            # `yaw`), and when an object with `velocity` was released (`released_t`)
            extra["objects"] = {
                name: {
                    "touching_static": self.contacts.object_static[name],
                    "up_z": float(rot[2, 2]),
                    "yaw": float(math.atan2(float(rot[1, 0]), float(rot[0, 0]))),
                    **({"released_t": self.releases.at[name]} if name in self.releases.at else {}),
                }
                for name, rot in frames.items()
            }
        if self.articulated_joints:
            objs_extra = extra.setdefault("objects", {})
            for name, jmap in self.articulated_joints.items():
                entry = objs_extra.setdefault(name, {})
                entry.setdefault("touching_static", True)
                entry["articulated"] = True
                entry["joints"] = {j: float(self.data.qpos[qadr]) for j, qadr in jmap.items()}
        if self.sights:  # only for a case whose checks name in_view
            cams_by_ent: dict[str, dict] = {}
            sight_by_ent: dict[str, dict] = {}
            for ent, sg in self.sights.items():
                c_ent, s_ent = sg.now(pos)
                cams_by_ent[ent] = c_ent
                sight_by_ent[ent] = s_ent
            extra["cameras_by_entity"] = cams_by_ent
            extra["sight_by_entity"] = sight_by_ent
            primary_ent = "robot" if "robot" in cams_by_ent else next(iter(cams_by_ent))
            extra["cameras"] = cams_by_ent[primary_ent]
            extra["sight"] = sight_by_ent[primary_ent]
        radius = {entity: a.radius for entity, a in self.adapters.items()} | self.movers.radii()
        radius |= {name: self.adapters[robot].ATTACHMENTS[name.split("/", 1)[1]].radius
                   for name, (robot, _) in self.attachments.items()}
        return State(t=float(self.data.time), pos=pos, radius=radius, contacts=set(self.contacts.pairs),
                     engine_contacts=True, zspan=zspan, extra=extra)

    def _facts(self, entity: str) -> dict:
        """One robot's facts for the referee (`State.robot`)."""
        a = self.adapters[entity]
        facts = {"touching_static": self.contacts.static_touch[entity], "fallen": a.fallen(),
                 "yaw": float(a.view.yaw()), "up_z": float(a.view.up_z())}
        stopped = a.motors_stopped()
        if stopped is not None:  # a flyer's: landed means the motors are off, not a hover just above the floor
            facts["motors_stopped"] = stopped
        else:  # a ground body's level, which a drop is measured from: a flyer goes down a level by flying there
            facts["set_down_z"] = self.set_down[entity]
        struck = self.pellets.struck.get(entity) if self.pellets is not None else None
        if struck:  # what its pellets stopped on over the last step (pellets.py)
            facts["struck"] = sorted(struck)
        if self.supply is not None:  # the pad its centre is over, as the pads' service judges it (supply.py), or None
            facts["on_pad"] = self.supply.on_pad(a.view.pos()[:2])
        return {**facts, **a.facts()}  # its own: a launcher's rounds, shots and services

    def settle(self) -> None:
        import time

        # A single wall budget for all cameras. The physics clock has already stopped.
        deadline = time.monotonic() + 1.0
        for eye in self.eyes.values():
            if eye.camera is not None:
                eye.camera.settle(deadline)

    def failed(self, *, realtime: bool = False) -> bool:
        return (any(eye.failed(realtime) for eye in self.eyes.values())
                or any(robot.failed() for robot in self.adapters.values()))

    def report(self, robot: str = "robot") -> dict:
        eye = self.eyes.get(robot)
        camera = eye.report() if eye is not None else None
        return {**self.body(robot).report(), **({} if camera is None else {"camera": camera}),
                **self.body(robot).physics_report(),
                **({} if self._realism is None else {"realism_engine": self._realism.report()})}

    def restore_state(self, state_vec: np.ndarray) -> None:
        """Restore a full MuJoCo physics checkpoint (from `world/keyframes.mjstate`) for time-travel `rtb fork`."""
        from ..record.capture import restore_keyframe

        restore_keyframe(self.model, self.data, state_vec)
        if self.surface_friction is not None:
            self.surface_friction.sync(self.model, self.data, force=True)
        self.t_target = float(self.data.time)
        self.contacts.clear()
        self.contacts.collect(self.data)
        for robot in self._samplers:
            robot.sample_sensors(self.t_target, reset=True)
        if self._realism is not None:
            self._realism.publish(self.t_target, self.adapters, reset=True)

    def save(self, out_dir: Path) -> None:
        """Each robot's own record, in its `robot/` in the trial's record (rtb/record)."""
        for entity, robot in self.adapters.items():
            folder = record.robot(out_dir, entity)
            folder.mkdir(parents=True, exist_ok=True)
            robot.save(folder)
        if self._physics_ring is not None:
            self._physics_ring.maybe_sample(self.model, self.data, force=True)
            self._physics_ring.dump(record.world(out_dir) / "physics.bin")
        if self._keyframes is not None:
            self._keyframes.maybe_capture(self.model, self.data, force=True)
            self._keyframes.close()
            self._keyframes = None

    def pace(self, wait) -> None:
        if any(getattr(robot, "on_wall_clock", False) for robot in self.adapters.values()):
            return  # wall-clock hosts already pace every physics step (`JointBoot.control`)
        for robot in self.adapters.values():
            robot.pace(wait)

    # ---------------------------------------------------------------- spectators
    def _robot_bodies(self) -> list[int]:
        """Every robot's bodies with its attachments', the solver's first."""
        return [b for a in self.adapters.values() for b in [*sorted(a.view.bodies), *a.attachments.values()]]

    def _object_body_ids(self) -> list[int]:
        """The loose objects' bodies, moving articulated bodies, then station bodies: drawn besides the world."""
        return [*self.object_bodies.values(), *self.articulated_moving_bodies, *self.station_bodies]

    def record_geometry(self, npz_path: Path) -> dict:
        """What the record keeps of this episode's drawn bodies besides the world, its meshes written to `npz_path`: the
        bodies' `ids` in the order the pose log gives their poses; for a camera following the robot all of them (`geometry`), and for
        the robot's own camera (`camera_geometry`, None without one or with nothing to draw) those in `camera_bodies`,
        indices into `ids`, the same camera's leaving out what `_start_camera`'s does."""
        ids = self._robot_bodies() + self._object_body_ids()
        geometry, arrays = export_geometry(self.model, ids)
        write_npz(npz_path, arrays)
        out = {"ids": ids, "geometry": {**geometry, "npz": npz_path.name}, "camera_geometry": None,
               "camera_bodies": []}
        eye = self.eyes.get("robot")
        seen = eye.camera_bodies() if eye is not None else []
        if seen:  # its meshes are among the file's
            out["camera_geometry"] = {**export_geometry(self.model, seen, leave_out=eye.lens_housing())[0],
                                      "npz": npz_path.name}
            out["camera_bodies"] = [ids.index(b) for b in seen]
        return out

    def _close_robots(self) -> None:
        """The robots closed, and the setup open again for the next build."""
        if self.setup is not Setup.OPEN:
            self._setup_to(Setup.OPEN)
        self._samplers = []
        robots, self.adapters = getattr(self, "adapters", {}), {}
        stepping = self.stepping
        if type(stepping) is not One:
            self._stepping_to(_ONE)
        with contextlib.ExitStack() as closing:  # each robot closed in turn, whatever one before raised; then the pool
            if isinstance(stepping, (Threads, Joint)):
                closing.callback(stepping.pool.shutdown)
            for robot in reversed(list(robots.values())):
                closing.callback(robot.close)

    def _close_eyes(self) -> None:
        eyes, self.eyes = self.eyes, {}
        for eye in eyes.values():
            eye.close()
        drens = getattr(self, "_depth_renderers", None)
        if drens:
            for ren in drens.values():
                try:
                    ren.close()
                except Exception:
                    pass
            drens.clear()

    def close(self) -> None:
        try:
            if self._physics_ring is not None and self._record_dir is not None:
                phys_path = record.world(self._record_dir) / "physics.bin"
                if not phys_path.exists():
                    self._physics_ring.maybe_sample(self.model, self.data, force=True)
                    self._physics_ring.dump(phys_path)
                self._physics_ring = None
            if self._keyframes is not None:
                self._keyframes.close()
                self._keyframes = None
            self._close_robots()
        finally:
            self._close_eyes()
