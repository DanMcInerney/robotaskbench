"""The MuJoCo robot base, which every kit (rtb/kits/base.py) builds on.

`Robot` builds its body into the scene (`build`), binds to the compiled model (`bind`), runs the control tick
(`control`, which the plant calls before every physics step) and answers the plant's questions about its body (the
referee's facts, the camera) and about its commands: which it refuses (`refuse`), what its interface is
(`interface`), what it reports (`observe`) and what camera the case's option gives it (`camera_config`). The plant
only delegates; each kit answers for itself.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from types import MappingProxyType

import mujoco
import numpy as np

from ...core.clock import LAG_FLAG_S
from ..body import BodyView


def link_motion(model, data, body: int) -> tuple[np.ndarray, np.ndarray]:
    """FLU angular velocity and specific force at the link origin, in link axes."""
    if not data.flg_rnepost:  # shared inverse dynamics, once even with several IMUs
        mujoco.mj_rnePostConstraint(model, data)
    # XBODY uses the same link origin and axes as the AHRS. BODY uses the inertia frame.
    acc = np.empty(6)
    mujoco.mj_objectAcceleration(model, data, mujoco.mjtObj.mjOBJ_XBODY, body, acc, 1)
    gyro = data.xmat[body].reshape(3, 3).T @ data.cvel[body, :3]
    return gyro, acc[3:]


def flight_state(plant, robot):
    """Root state for the current simulator frame, independent of the IMU clock."""
    view = robot.view
    if isinstance(view, BodyView):
        return view.pos(), view.lin_vel(), view.quat()
    return view.pos(), plant.data.cvel[view.root, 3:6], plant.data.xquat[view.root]


def onboard_imu(plant, robot):
    """A bridge reads the hardware sample. Bare bodies without sensor hardware supply ideal inertial motion."""
    if hasattr(robot, "imu_sample"):
        sample = robot.imu_sample()
        return sample.t, sample.value["angular_velocity"], sample.value["linear_acceleration"]
    return plant.data.time, *link_motion(plant.model, plant.data, robot.view.root)


class Robot(ABC):
    name = "?"
    capabilities: frozenset[str] = frozenset()
    lag_line_s = LAG_FLAG_S  # the most its world may lag the wall's clock before its run is flagged (rtb/core/clock.py)
    root = "?"  # unprefixed name of the root body: free-floating, unless `fixed`
    fixed = False  # True: the root is welded to the world where the scene attaches it (an arm bolted to its station)

    # What the referee knows of the body and the agent does not.
    radius = 0.3  # footprint radius for the referee and for movers' yielding
    half_height = 0.25  # vertical half-extent about the body origin, for gaps to entities above or below

    # Front camera: mount in the root body's frame (x forward, z up), pitch (negative looks down) and vertical field of
    # view, used when the case's robot options include `camera` (rtb/mujoco/plant.py).
    camera_mount = {"pos": (0.1, 0.0, 0.1), "pitch_deg": 0.0, "fovy": 70.0}
    camera_sees_self = False  # True: the robot's own camera draws its body (an arm sees its gripper)
    camera_housing: tuple[str, ...] = ()  # unprefixed links it then leaves out: the shell its lens looks out of
    camera_stamped = True  # whether a frame reaches the agent with the time it was taken (a kit's sheet decides)
    camera_latency_s = 0.0  # how old a frame is when the agent can first read it (a kit's sheet decides)
    world = None  # the case's world map, set by the plant before `bind` (a kit that senses what lies below uses it)
    # The scene sets both options before building the robot.
    physics = "basic"
    look = "basic"
    # What the plant tells each solver's robot before `start` (a kit with firmware in the loop uses them: the Crazyflie's):
    link = None  # the product's wire its client drives it over (`python -m rtb.trial --wire`), or None in the world
    replay_of = None  # a run's log to replay in place of the onboard firmware (its fw.log), or None
    unit = 0  # its number among the scene's solvers, from 0: a lone solver's 0, a match's a 0 and b 1 (a unique ID)
    entity = "robot"  # its solver's entity: a lone solver's `robot`, a match's `a` or `b` (a real-time kit's volume)
    noise_stream = "robot"  # follows the entity, except in the mirror leg of a noise-exchanged match
    imu_bias_drift = 0.0  # additional gyro random walk (rad/s per sqrt(s)) for an onboard IMU
    firmware_build = None  # its firmware in the loop's build (rtb/kits/firmware_build.py's FirmwareBuild), or None
    camera_feed = None  # when the plant renders: its camera's frame at a simulation time (inf: the newest), or None
    camera_report = None  # when the plant renders: its camera's own report (rtb/mujoco/eye.py's `Eye.report`), or None
    fires = False  # True: it carries a launcher, whose shots it hands the plant (`fired`; rtb/mujoco/pellets.py)
    attached: tuple[str, ...] = ()  # the attachments its case fitted, by name (rtb/mujoco/attachments.py; a kit's `attach`)
    attachments: Mapping[str, int] = MappingProxyType({})  # once bound: each attachment's body, by name; none in `view.bodies`
    step_divider: int = 1  # >1 only in heterogeneous multi-rate scenes (rtb/mujoco/multirate.py)

    @property
    def control_dt(self) -> float:
        """This robot's effective control timestep (`model.opt.timestep * step_divider`)."""
        return float(self.model.opt.timestep) * self.step_divider

    def __init__(self, options: dict | None = None):
        self.options = dict(options or {})

    # ---------------------------------------------------------------- set-up
    @abstractmethod
    def build(self, scene: mujoco.MjSpec, prefix: str, pos, yaw: float) -> None:
        """Copy the robot's <option> into the scene, then attach it at (pos, yaw) under `prefix`."""

    def bind(self, model: mujoco.MjModel, data: mujoco.MjData, prefix: str, rng: np.random.Generator) -> None:
        """Called after compile, before the first step; subclasses extend it to set initial joints and controls."""
        self.model, self.data, self.rng = model, data, rng
        self.view = BodyView(model, data, prefix, self.root, fixed=self.fixed)
        # each attachment is an entity of its own (`<prefix><name>`), so its body is not the robot's
        self.attachments = {name: model.body(prefix + name).id for name in self.attached}
        self.view.bodies -= set(self.attachments.values())
        self._next_tick = 0.0
        # Static MJCF fallback. Bind only this robot's outputs, before any controller can change modes.
        ids = self.view.actuators
        limited = model.actuator_forcelimited[ids].astype(bool)
        motor = ((model.actuator_biastype[ids] == mujoco.mjtBias.mjBIAS_NONE)
                 & (model.actuator_gaintype[ids] == mujoco.mjtGain.mjGAIN_FIXED))
        self._bounded_ids, self._direct_motor_ids = ids[limited], ids[~limited & motor]
        self._rated = model.actuator_forcerange[self._bounded_ids]
        self._gain = model.actuator_gainprm[self._direct_motor_ids, 0]

    def set_supply(self, fraction: float) -> None:
        """Before control. Estimate available effort from nominal limits or direct motor gains.
        Kits with electrical models or variable actuator modes override this at the device."""
        if self._bounded_ids.size:
            self.model.actuator_forcerange[self._bounded_ids] = self._rated * fraction
        if self._direct_motor_ids.size:
            self.model.actuator_gainprm[self._direct_motor_ids, 0] = self._gain * fraction

    # Optional (actuator ID, private readout) pairs. Only a recording samples them.
    motor_probes: tuple = ()

    def angular_controls(self):
        """Indices taking absolute radians and needing the case's estimated command deadband."""
        return ()

    # ---------------------------------------------------------------- what the plant asks of a robot
    @abstractmethod
    def refuse(self, cmd: dict, capabilities: set[str]) -> str | None:
        """Why the robot refuses a command before trying it, or None. `capabilities` are the plant's: the robot's own
        and `camera.front` when the case gave it a camera."""

    @abstractmethod
    def interface(self) -> dict:
        """The kit's own interface: its commands and the tools' text."""

    @abstractmethod
    def observe(self) -> dict:
        """What the robot reports now, as the fields `observe` returns after `t`."""

    @abstractmethod
    def camera_config(self, option) -> dict | None:
        """The camera the case's robot option asks for, merged over the defaults and the robot's mount; None when the
        robot has no camera."""

    def failed(self) -> bool:
        """True only for a terminal testbed failure also recorded in the robot's report."""
        return False

    def report(self) -> dict:
        """Facts for the result that the agent is not told (a kit's own error replies); default none."""
        return {}

    PHYSICS_CALIBRATED: tuple[str, ...] = ()

    def physics_report(self) -> dict:
        """Report the calibrated components and their per-episode parameters."""
        if self.physics == "basic":
            return {}
        return {"physics": {"calibrated": list(self.PHYSICS_CALIBRATED), **self.physics_facts()}}

    def physics_facts(self) -> dict:
        """Parameters sampled for this robot from the episode seed."""
        return {}

    # ---------------------------------------------------------------- onboard firmware
    @classmethod
    def firmware_identity(cls) -> dict:
        """A firmware in the loop, by content, for the episode cache's key: no import reaches its program. Its build's
        (`FirmwareBuild.identity`); none for a robot without one."""
        return cls.firmware_build.identity() if cls.firmware_build is not None else {}

    def start(self, case, seed: int) -> None:
        """At the end of the plant's reset, its camera's first frame in: start the robot's onboard firmware (the
        Crazyflie's), which runs up to the episode's 0 here. Default none."""

    def pace(self, wait) -> None:
        """Over the wire, after `start`: `wait(s)` returns at simulated time s's moment on the wall clock, for onboard
        firmware serving the solver's own client to wake at (the Crazyflie's; `Plant.pace`). Default nothing."""

    def save(self, out_dir) -> None:
        """Save the robot's own record with the episode's (the Crazyflie's fw.log); default nothing."""

    def close(self) -> None:
        """End the onboard firmware; the plant calls it when it closes or resets. Default nothing."""

    # ---------------------------------------------------------------- control
    def control(self, t: float) -> None:
        """Before every physics step: the control tick at control_dt, then the per-step work. The next tick is due
        control_dt after the one that ran, not after the one that was due."""
        self.control_begin(t)
        self.control_end(t)

    # A robot whose per-step work waits on a program outside this process (a firmware's exchange) can do it in two
    # halves: `every_step_begin` sets it going and `every_step_end` waits for it. With two such robots in one world the
    # plant begins both before it ends either, so both programs run at once and the step waits for the slower,
    # whichever finishes first (rtb/mujoco/plant.py's `step`).
    splits = False

    def control_begin(self, t: float) -> None:
        """The first half of `control`: the control tick when due, then `every_step_begin`."""
        if t + 1e-9 >= self._next_tick:
            self._next_tick = t + self.control_dt
            self.tick(t)
        self.every_step_begin(t)

    def control_end(self, t: float) -> None:
        """The second half of `control`: `every_step_end`."""
        self.every_step_end(t)

    def tick(self, t: float) -> None:
        """The control tick: the robot's controllers, at control_dt."""

    def every_step(self, t: float) -> None:
        """Per-physics-step work, such as a 500 Hz flight controller."""

    def every_step_begin(self, t: float) -> None:
        """The per-step work set going (`splits`); default all of `every_step`."""
        self.every_step(t)

    def every_step_end(self, t: float) -> None:
        """The per-step work waited for (`splits`); default nothing."""

    # ---------------------------------------------------------------- the referee's facts
    def hand_pos(self) -> np.ndarray | None:
        """An arm's hand point in the world, which the truth reports as entity "hand"; None for a body without one."""
        return None

    def fallen(self) -> bool:
        """The fall threshold is 60 degrees with calibrated physics and about 72 degrees otherwise."""
        thresh = 0.50 if getattr(self, "physics", "basic") == "calibrated" else 0.3
        return self.view.up_z() < thresh

    def facts(self) -> dict:
        """The robot's own further facts for the referee (`State.robot`): a launcher's `rounds`, `shots` and
        `supplied`. Default none."""
        return {}

    def fired(self) -> list:
        """The shots it fired since the plant last asked (rtb/mujoco/pellets.py's `Shot`s, in the world frame), which
        the plant asks after every robot's control and before the physics step. Default none: only a robot that
        `fires` has any."""
        return []

    def motors_stopped(self) -> bool | None:
        """For a flyer's landing: are its motors off, by its own state (a kit's state machine)?
        None for a body that does not fly: it has no such fact, and the truth carries none."""
        return None

    # ---------------------------------------------------------------- the camera
    def camera_body(self) -> int:
        """The body the camera is mounted on: the root."""
        return self.view.root

    def camera_frame(self, *, data=None) -> tuple[np.ndarray, np.ndarray]:
        """(position, rotation matrix) of the body the camera is mounted on."""
        b = self.camera_body()
        d = self.data if data is None else data
        return d.xpos[b], d.xmat[b].reshape(3, 3)

    def camera_views(self) -> list[dict]:
        """Further cameras, drawn with the front one at its rate (a kit's: LeKiwi's wrist camera): none."""
        return []

    def view_poses(self, upright: bool = False, *, data=None) -> list[list[float]]:
        """The further cameras' world poses now, in `camera_views`' order."""
        return []

    @property
    def camera_name(self) -> str:
        """The first camera's name, which an `in_view` check may give (a kit's is its sheet's: the K1's `head`)."""
        return "front"

    def view_fields(self) -> list[dict]:
        """The further cameras the referee's lines of sight look through too (rtb/mujoco/sight.py), as the agent gets
        their pictures now: each one's name, lens body, pose, vertical field and aspect (a kit's: LeKiwi's wrist
        camera): none."""
        return []
