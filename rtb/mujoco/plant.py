"""The MuJoCo plant: builds a case's world (scene.py), binds its robots, and steps the physics, their controllers and
the movers.
- Robots are in `adapters`, by entity: a lone solver is "robot", a match's two are "a" and "b", a roster names its own.
- `step(dt)` runs whole physics steps up to the requested time, so its clock can trail the runner's by under one. Two
  robots' controllers each have a thread and touch only their own controls, so a run is the same to the bit.
- The truth's contacts are those of the whole last `step`, so a touch between ticks isn't lost.
- `observe` gives what the product reports, never the true pose. A robot's camera (eye.py) is never served to the other
  side.
"""

from __future__ import annotations

import contextlib
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import MappingProxyType

import mujoco
import numpy as np

from .. import record
from ..core.case import Case
from ..core.checks import State
from ..core.placement import objects_present
from ..core.rng import domain_key, rng_stream, side_rng
from ..core.plant import Plant
from ..core.schedule import Ticker
from ..core.world import WorldMap
from ..places import compiler
from ..record.capture import PhysicsTape, restore_keyframe
from . import diverged
from .articulated import Articulated
from .body import SensorGeometry
from .contacts import Contacts
from .driven import DrivenDynamics
from .eye import Eye
from .friction import Underfoot
from .geoms import SetDown, export_geometry, static_plan, walkable, write_npz
from .model_cache import compiled
from .movers import MoverBodies, mover_zspan
from .objects import Releases, place_objects
from .realism import RealismEngine, perturb
from .robots.base import Robot
from .scene import prefix_of
from .sight import Sight, sight_views
from .stations import station_bodies, worked_geoms

MOVER_DT = 0.02  # 50 Hz
HAND_R = 0.05  # m, a robot's hand's as people see it: they give way to it as to its base, and don't walk into a held-out arm


def _around(point, half: float) -> tuple[float, float]:
    """The heights from `half` below a point to as much above it."""
    return float(point[2]) - half, float(point[2]) + half


class MujocoPlant(Plant):
    engine = "mujoco"
    # only offline sweeps wait for each exposure: a live world never waits for the renderer
    on_exposure = None

    def __init__(
        self,
        render: bool = False,
        record_dir: Path | None = None,
        streams_exchanged: bool = False,
        *,
        direct_dev: bool = False,
    ):
        self.adapters: dict[str, Robot] = {}  # each robot's body, by entity
        self.render = render
        self._direct_dev = bool(direct_dev)
        self.record_dir = record_dir
        self.streams_exchanged = streams_exchanged  # each of a match's two is on the other's, for the mirror gate
        self.eyes: dict[str, Eye] = {}  # each solver's camera, by entity, for those that have one (eye.py)
        self.sights: dict[str, Sight] = {}  # per-entity lines of sight for the referee's in_view checks (`look_for`)
        self._links: dict = {}  # each solver's product wire a client drives its robot over, by entity (`Wire.attach`)
        self._replays: dict[str, Path] = {}  # each solver's run log its robot replays, by entity (rtb/testing/replay.py)
        self._spectators: list = []  # each told once of the built scene, before the robot boots (rtb/record/)
        self.paced: list = []  # those of a world's several robots that boot and keep the clock together (`reset`)
        self._pool: ThreadPoolExecutor | None = None  # a thread for each of several robots' controllers
        self._tape: PhysicsTape | None = None  # what `record_dir` keeps of the physics (rtb/record/capture.py)

    @property
    def adapter(self) -> Robot | None:
        """A lone solver's robot; None in a match."""
        return self.adapters.get("robot")

    def body(self, robot: str = "robot") -> Robot:
        return self.adapters[robot]

    def lag_line_s(self, robot: str = "robot") -> float:
        return self.body(robot).lag_line_s

    def invalidate_sights(self) -> None:
        """A probe changed poses without advancing time."""
        for sight in self.sights.values():
            sight.invalidate()

    @property
    def cam_cfg(self) -> dict | None:
        """A lone solver's camera's configuration; None in a match."""
        eye = self.eyes.get("robot")
        return None if eye is None else eye.cfg

    @property
    def camera(self):
        """A lone solver's camera's renderer; None on a plant that doesn't render."""
        eye = self.eyes.get("robot")
        return None if eye is None else eye.camera

    @property
    def capabilities(self) -> set[str]:
        return set() if self.adapter is None else self._capabilities("robot")

    def _capabilities(self, robot: str) -> set[str]:
        camera = {"camera.front"} if robot in self.eyes else set()
        return set(self.body(robot).capabilities) | camera

    @property
    def links(self) -> MappingProxyType:
        return MappingProxyType(self._links)

    def add_link(self, entity: str, wire) -> None:
        """The product wire a client drives `entity`'s robot over, for the next build."""
        self._links[entity] = wire

    def add_replay(self, entity: str, log: Path) -> None:
        """The run log `entity`'s robot replays, for the next build."""
        self._replays[entity] = log

    def add_spectator(self, spectator) -> None:
        """`spectator(case, seed)` is told once of the built scene at the next reset, before the robot boots."""
        self._spectators.append(spectator)

    def reset(self, case: Case, seed: int) -> dict:
        self.build(case, seed)
        spectators, self._spectators = self._spectators, []
        for spectator in spectators:
            spectator(case, seed)
        if self.paced:
            self._boot_together(case, seed)
        else:
            for robot in self.adapters.values():  # each boots in turn, the world's clock stopped (a kit's `start`)
                robot.start(case, seed)
        if self._realism is not None:
            self._realism.publish(float(self.data.time), self.adapters, reset=True)
        return self.observe(next(iter(self.adapters)))

    def _boot_together(self, case: Case, seed: int) -> None:
        """Boots a world's several robots, one or more of them on the wall's clock, whose computers all boot in the one
        world. A robot with none there is held where it stands meanwhile."""
        model, data = self.model, self.data
        still = [a for a in self.adapters.values() if not a.on_wall_clock]
        for robot in still:
            robot.start(case, seed)
        joint = np.isin(model.jnt_bodyid, [b for a in still for b in a.view.bodies])
        pos = np.repeat(joint, np.diff(np.append(model.jnt_qposadr, model.nq)))
        vel = joint[model.dof_jntid]
        q, v = data.qpos[pos], data.qvel[vel]

        def hold():
            data.qpos[pos], data.qvel[vel] = q, v
            data.qacc_warmstart[vel] = 0.0

        def control(t):
            hold()
            self.paced[0].control_together(self.paced, t)

        self.paced[0].boot_together(self.paced, model, data, case, seed, control)
        if still:
            hold()
            mujoco.mj_forward(model, data)

    def build(self, case: Case, seed: int) -> None:
        """The episode's scene at its start, every robot bound and its camera set, with no robot's program started."""
        self._close_robots()
        for spec in case.scripted:
            if spec.entity in self._links or spec.entity in self._replays:
                raise ValueError(f"{case.id}: scripted robot {spec.entity} takes its commands from its route")
        self.world = world = WorldMap.load(case.world).for_seed(seed)
        self.seed = int(seed)
        if self.render and self._direct_dev:  # a trial's world has no network: its host fetched them (prepare_camera)
            compiler.fetch(world, case.objects)  # a loose thing's looks are in the physics' model
        self.model, self.movers, self.adapters = compiled(case, world, seed, direct_dev=self._direct_dev)
        self.underfoot = Underfoot(self.model, world.extra.get("place"), perturb(self.model, case, seed))
        self.data = mujoco.MjData(self.model)
        self.objects = {o.name: o for o in objects_present(case, seed)}
        self.object_bodies = place_objects(self.model, self.data, case, world, seed)
        self._bind(case)
        self.mover_bodies = MoverBodies(self.model, self.movers)
        self.mover_bodies.write(self.data)
        mujoco.mj_forward(self.model, self.data)
        self.underfoot.sync(self.model, self.data)
        self.set_down = {entity: SetDown(self.model, self.data, a.view.root, a.view.bodies)
                         for entity, a in self.adapters.items()}
        self.station_bodies = station_bodies(self.model)  # a station's board and tray, drawn as the objects are
        self.articulated = Articulated(self.model)
        self.releases = Releases(self.model, case, seed)  # the objects set going, and when each was (objects.py)
        self.sights = {}
        self.attachments = {f"{entity}/{name}": (entity, body) for entity, robot in self.adapters.items()
                            for name, body in robot.attachments.items()}
        mounts = [float(self.data.xpos[a.view.root][2]) for a in self.adapters.values() if a.fixed]
        self.contacts = Contacts(self.model, self.adapters, self.movers, self.object_bodies,
                                 {*worked_geoms(self.model, case, world), *self.articulated.geoms,
                                  *walkable(self.model, self.data, mounts)})
        self.t_target, self.mover_ticker = 0.0, Ticker(MOVER_DT)
        self._step_idx = 0
        for robot in self.adapters.values():
            robot.sample_sensors(float(self.data.time))
        self._realism = None
        if case.realism.physics_active:
            self._realism = RealismEngine(case.realism, case, seed, self.world.regions)
            self._realism.publish(float(self.data.time), self.adapters)
        driven = DrivenDynamics(self.model, case, world, seed, self.object_bodies)
        self._driven = driven if driven.active else None
        self._end_tape()
        if self.record_dir is not None:
            probes = {a: read for robot in self.adapters.values() for a, read in robot.motor_probes}
            self._tape = PhysicsTape(record.world(self.record_dir), self.model, self.data, probes)
        self._start_camera(case, world, seed)
        if len(self.adapters) > 1:
            self._pool = ThreadPoolExecutor(len(self.adapters), thread_name_prefix="rtb-tick")
            self.paced = [a for a in self.adapters.values() if a.on_wall_clock]

    def _bind(self, case: Case) -> None:
        streams = list(self.adapters)
        if self.streams_exchanged:
            if len(streams) != 2:
                raise ValueError(f"{case.id}: noise streams are exchanged between a match's two robots, not {len(streams)}")
            streams.reverse()
        self.sensor_geometry = SensorGeometry()
        imu_drift = float(case.realism.numbers()["imu_bias_drift"])
        for i, ((entity, robot), stream) in enumerate(zip(self.adapters.items(), streams)):
            robot.sensor_geometry, robot.underfoot = self.sensor_geometry, self.underfoot
            robot.world, robot.unit, robot.entity = self.world, i, entity
            robot.link, robot.replay_of = self._links.get(entity), self._replays.get(entity)
            robot.noise_stream, robot.imu_bias_drift = stream, imu_drift
            rng = rng_stream(self.seed, "robot", stream) if case.roster else side_rng(self.seed, stream)
            robot.bind(self.model, self.data, prefix_of(entity), rng)

    def _start_camera(self, case: Case, world: WorldMap, seed: int) -> None:
        self._close_eyes()
        for view in case.sides():
            entity = view.side or view.robot.entity
            cfg = self.adapters[entity].camera_config(view.robot.options.get("camera"))
            if cfg is not None:
                cfg["seed"] = domain_key("camera", int(cfg.get("seed", seed)), self.adapters[entity].noise_stream)
                self.eyes[entity] = Eye(self, entity, cfg, on_exposure=self.on_exposure)
        if self.render:
            for entity, eye in self.eyes.items():
                eye.start(world, seed, None if self.record_dir is None else record.eyes(self.record_dir, entity))

    def sight_views(self) -> dict | None:
        return None if self.cam_cfg is None else sight_views(self.adapter, self.cam_cfg)

    def look_for(self, reach: dict[str, float]) -> None:
        """From now on the truth carries each camera's view and lines of sight to `reach` (sight.py)."""
        self.sights = {entity: Sight(self, reach, entity) for entity in self.eyes} if reach else {}

    def radio_los_fn(self):
        from .radio import mujoco_los_fn

        return mujoco_los_fn(self)

    def refuse(self, cmd: dict, robot: str = "robot") -> str | None:
        return self.body(robot).refuse(cmd, self._capabilities(robot))

    def command(self, cmd: dict, robot: str = "robot") -> dict:
        reason = self.refuse(cmd, robot)
        if reason:
            return {"ok": False, "reason": reason}
        if self._realism is not None and self._realism.delay(float(self.data.time), self.body(robot), cmd):
            return {"ok": True, "delayed_ms": self._realism.cfg["control_delay_ms"]}
        return self.body(robot).command(cmd, float(self.data.time))

    def step(self, dt: float) -> None:
        m, d = self.model, self.data
        self.t_target += dt
        h = m.opt.timestep
        self.contacts.clear()
        eyes = list(self.eyes.values())
        while d.time + 0.5 * h <= self.t_target:
            if self.mover_ticker.fire(float(d.time)):
                robots = [(a.view.pos(), a.radius) for a in self.adapters.values()]
                robots += [(hand, HAND_R) for a in self.adapters.values() if (hand := a.hand_pos()) is not None]
                self.movers.step(float(d.time), MOVER_DT, robots)
                self.mover_bodies.write(d)
                if self.releases.objects:
                    self.releases.step(m, d, float(d.time), robots[0])
            if self._realism is not None:
                self._realism.before_control(float(d.time), self.adapters)
            self._control(float(d.time))
            for eye in eyes:
                eye.tick()
            self.underfoot.sync(m, d)
            if self._driven is not None:
                self._driven.before_step(m, d, self.contacts)
            if self._realism is not None:
                self._realism.before_step(m, d, self.adapters, self.object_bodies)
            try:
                diverged.step(m, d)
            finally:
                if self._driven is not None:
                    self._driven.after_step()
                if self._realism is not None:
                    self._realism.after_step(d)
            self._step_idx += 1
            self.contacts.collect(d)
            for robot in self.adapters.values():
                robot.sample_sensors(float(d.time))
            if self._realism is not None:
                self._realism.publish(float(d.time), self.adapters)
        if self._tape is not None:
            self._tape.look()
        for eye in eyes:
            eye.tick()

    def _control(self, t: float) -> None:
        """Each robot's controllers whose own step begins, several robots' at once and the physics step waiting for
        every one. A real-time host paces every physics step, so its robots come first."""
        due = [a for a in self.adapters.values() if a not in self.paced and self._step_idx % a.step_divider == 0]
        if self.paced:
            self.paced[0].control_together(self.paced, t)
        if self._pool is None or len(due) < 2:
            for robot in due:
                robot.control(t)
        else:
            for done in [self._pool.submit(robot.control, t) for robot in due]:
                done.result()

    def observe(self, robot: str = "robot") -> dict:
        """t, then what the robot reports, then the newest camera frame the video link has delivered."""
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

    @property
    def on_wall_clock(self) -> bool:
        return any(robot.on_wall_clock for robot in self.adapters.values())

    def before_ready(self) -> None:
        for robot in self.adapters.values():
            robot.before_ready()

    def truth(self) -> State:
        d = self.data
        pos = {entity: a.view.pos() for entity, a in self.adapters.items()}
        zspan = {entity: _around(pos[entity], a.half_height) for entity, a in self.adapters.items()}
        radius = {entity: a.radius for entity, a in self.adapters.items()} | self.movers.radii()
        pos |= self.movers.positions()
        zspan |= {mv.name: mover_zspan(mv.kind, mv.radius) for mv in self.movers}
        for entity, a in self.adapters.items():
            if (hand := a.hand_pos()) is not None:
                name = "hand" if entity == "robot" else f"{entity}/hand"
                pos[name], zspan[name] = hand, _around(hand, 0.03)
        for name, (entity, b) in self.attachments.items():  # its point: a balloon's centre, a needle's tip
            radius[name] = self.adapters[entity].ATTACHMENTS[name.split("/", 1)[1]].radius
            pos[name], zspan[name] = d.xpos[b].copy(), _around(d.xpos[b], radius[name])
        for name, b in self.object_bodies.items():
            pos[name], zspan[name] = d.xpos[b].copy(), self.objects[name].zspan(float(d.xpos[b][2]))
        for name, b in self.articulated.bodies.items():
            pos[name], zspan[name] = d.xpos[b].copy(), _around(d.xpos[b], 0.12)
        for name, site in self.articulated.handles.items():
            pos[f"{name}/handle"] = d.site_xpos[site].copy()
        frames = {name: d.xmat[b].reshape(3, 3).copy() for name, b in self.object_bodies.items()}
        things = {name: {
            "touching_static": self.contacts.object_static[name],
            "up_z": float(rot[2, 2]),
            "yaw": float(math.atan2(float(rot[1, 0]), float(rot[0, 0]))),
            **({"released_t": self.releases.at[name]} if name in self.releases.at else {}),
        } for name, rot in frames.items()}
        things |= {name: {"touching_static": True, "articulated": True,
                          "joints": {joint: float(d.qpos[at]) for joint, at in joints.items()}}
                   for name, joints in self.articulated.joints.items()}
        extra = {"robots": {entity: self._facts(entity) for entity in self.adapters}}
        if self.contacts.gripper_objects:
            extra["gripper_contacts"] = {robot: set(held) for robot, held in self.contacts.gripper_objects.items()}
        if frames:
            extra["object_frames"] = frames  # each object's rotation matrix, for privileged references
        if things:
            extra["objects"] = things
        if self.sights:  # only for a case whose checks name in_view
            seen = {entity: sight.now(pos, zspan) for entity, sight in self.sights.items()}
            extra["cameras_by_entity"] = {entity: cameras for entity, (cameras, _) in seen.items()}
            extra["sight_by_entity"] = {entity: sight for entity, (_, sight) in seen.items()}
            extra["cameras"], extra["sight"] = seen.get("robot") or next(iter(seen.values()))
        return State(t=float(d.time), pos=pos, radius=radius, contacts=set(self.contacts.pairs), engine_contacts=True,
                     zspan=zspan, extra=extra)

    def _facts(self, entity: str) -> dict:
        a = self.adapters[entity]
        facts = {"touching_static": self.contacts.static_touch[entity], "fallen": a.fallen(),
                 "yaw": float(a.view.yaw()), "up_z": float(a.view.up_z())}
        stopped = a.motors_stopped()
        if stopped is not None:  # a flyer's: landed means the motors are off, not a hover just above the floor
            facts["motors_stopped"] = stopped
        else:  # a ground body's: a flyer goes down a level by flying there
            facts["dropped_m"] = self.set_down[entity].dropped(self.data)
        return {**facts, **a.facts()}

    def settle(self) -> None:
        # one wall budget for all cameras: the physics clock has already stopped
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
                **({} if self._realism is None else {"realism_engine": self._realism.report()})}

    def restore_state(self, state_vec: np.ndarray) -> None:
        restore_keyframe(self.model, self.data, state_vec)
        self.underfoot.sync(self.model, self.data)
        self.t_target = float(self.data.time)
        self.contacts.clear()
        self.contacts.collect(self.data)
        for robot in self.adapters.values():
            robot.sample_sensors(self.t_target, reset=True)
        if self._realism is not None:
            self._realism.publish(self.t_target, self.adapters, reset=True)

    def save(self, out_dir: Path) -> None:
        for entity, robot in self.adapters.items():
            folder = record.robot(out_dir, entity)
            folder.mkdir(parents=True, exist_ok=True)
            robot.save(folder)
        if self._tape is not None:
            self._tape.keyframe()
            self._end_tape()

    def _end_tape(self) -> None:
        tape, self._tape = self._tape, None
        if tape is not None:
            tape.close()

    def pace(self, wait) -> None:
        if self.on_wall_clock:
            return  # wall-clock hosts already pace every physics step (`control_together`)
        for robot in self.adapters.values():
            robot.pace(wait)

    def drawn_bodies(self) -> list[int]:
        """What the record gives the poses of, in its lines' order: every robot's bodies, then the loose objects'."""
        robots = [b for a in self.adapters.values() for b in [*sorted(a.view.bodies), *a.attachments.values()]]
        return [*robots, *self.object_bodies.values(), *self.articulated.moving, *self.station_bodies]

    def record_geometry(self, npz_path: Path) -> dict:
        """The `drawn_bodies`' geoms, for the record's pages, their meshes written to `npz_path`."""
        geometry, arrays = export_geometry(self.model, self.drawn_bodies())
        write_npz(npz_path, arrays)
        return {**geometry, "npz": npz_path.name}

    def static_plan(self) -> dict:
        return static_plan(self.model, self.data)

    def _close_robots(self) -> None:
        robots, self.adapters, self.paced = self.adapters, {}, []
        pool, self._pool = self._pool, None
        with contextlib.ExitStack() as closing:  # each robot closed in turn, whatever one before raised; then the pool
            if pool is not None:
                closing.callback(pool.shutdown)
            for robot in reversed(list(robots.values())):
                closing.callback(robot.close)

    def _close_eyes(self) -> None:
        eyes, self.eyes = self.eyes, {}
        for eye in eyes.values():
            eye.close()

    def close(self) -> None:
        with contextlib.ExitStack() as closing:
            closing.callback(self._close_eyes)
            closing.callback(self._close_robots)
            self._end_tape()
