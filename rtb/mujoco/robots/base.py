"""The MuJoCo robot base, which every kit builds on, and which answers the plant's questions about its body and
commands."""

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
    # XBODY uses the AHRS's link origin and axes, BODY the inertia frame's
    acc = np.empty(6)
    mujoco.mj_objectAcceleration(model, data, mujoco.mjtObj.mjOBJ_XBODY, body, acc, 1)
    gyro = data.xmat[body].reshape(3, 3).T @ data.cvel[body, :3]
    return gyro, acc[3:]


class Robot(ABC):
    name = "?"
    capabilities: frozenset[str] = frozenset()
    lag_line_s = LAG_FLAG_S  # the most its world may lag the wall's clock before its run is flagged (rtb/core/clock.py)
    root = "?"  # unprefixed name of the root body: free-floating, unless `fixed`
    fixed = False  # True: the root is welded to the world where the scene attaches it (an arm bolted to its station)

    radius = 0.3  # footprint radius for the referee and for movers' yielding
    half_height = 0.25  # vertical half-extent about the body origin, for gaps to entities above or below

    # by the last part of the bodies' names; the materials are rtb/core/materials.yaml's
    hands: tuple[str, ...] = ()
    hand_material = "rubber_grip"
    feet: tuple[str, ...] = ()
    foot_material = "rubber_tire"
    own_contacts = False  # True: its policy walks only on the contact solver it was trained with, so the scene keeps the model's
    underfoot = None  # what the floor is of, place by place (rtb/mujoco/friction.py's `Underfoot`), set by the plant

    # its mount in the root body's frame (x forward, z up), pitch (negative looks down) and vertical field of view
    camera_mount = {"pos": (0.1, 0.0, 0.1), "pitch_deg": 0.0, "fovy": 70.0}
    camera_housing: tuple[str, ...] = ()  # unprefixed links it then leaves out: the shell its lens looks out of
    # True: its own computer runs on the wall's clock and each physics step waits for it, so no solver holds the world.
    # Several robots of a world boot and step together (`boot_together`, `control_together` in rtb/hosts/realtime/kit.py)
    on_wall_clock = False
    camera_latency_s = 0.0  # how old a frame is when the agent can first read it (a kit's sheet decides)
    world = None  # the case's world map, set by the plant before `bind` (a kit that senses what lies below uses it)
    # what the plant tells each solver's robot before `start`
    link = None  # the product's wire its client drives it over (`python -m rtb.trial --wire`), or None in the world
    replay_of = None  # a run's log to replay in place of the onboard firmware, or None
    unit = 0  # its number among the scene's solvers, from 0: a lone solver's 0, a match's a 0 and b 1 (a unique ID)
    entity = "robot"  # its solver's entity: a lone solver's `robot`, a match's `a` or `b` (a real-time kit's volume)
    noise_stream = "robot"  # follows the entity, except in the mirror leg of a noise-exchanged match
    gyro_walk = 0.0005  # how far an onboard gyro's zero wanders by itself (rad/s per sqrt(s))
    imu_bias_drift = 0.0  # additional gyro random walk (rad/s per sqrt(s)) for an onboard IMU
    camera_feed = None  # when the plant renders: its camera's frame at a simulation time (inf: the newest), or None
    camera_report = None  # when the plant renders: its camera's own report (rtb/mujoco/eye.py's `Eye.report`), or None
    attached: tuple[str, ...] = ()  # the attachments its case fitted, by name (rtb/mujoco/attachments.py; a kit's `attach`)
    attachments: Mapping[str, int] = MappingProxyType({})  # once bound: each attachment's body, by name; none in `view.bodies`
    step_divider: int = 1  # >1 only in heterogeneous multi-rate scenes (rtb/mujoco/multirate.py)
    traits = None  # an imported robot's description (imported.py); None for a kit
    sheet = None  # a kit's commands (rtb/kits/sheet.py); None for an imported robot, which takes RTB's verbs
    quick = False  # True: a stand-in for its own software moves it (rtb/kits/quick.py)

    @property
    def place(self) -> dict | None:
        return self.world.extra.get("place") if self.world else None

    @property
    def control_dt(self) -> float:
        return float(self.model.opt.timestep) * self.step_divider

    def __init__(self, options: dict | None = None):
        self.options = dict(options or {})

    @abstractmethod
    def build(self, scene: mujoco.MjSpec, prefix: str, pos, yaw: float) -> None:
        """Copy the robot's <option> into the scene, then attach it at (pos, yaw) under `prefix`."""

    def bind(self, model: mujoco.MjModel, data: mujoco.MjData, prefix: str, rng: np.random.Generator) -> None:
        """After the compile and before the first step. Subclasses set the first joints and controls here."""
        self.model, self.data, self.rng = model, data, rng
        self.view = BodyView(model, data, prefix, self.root, fixed=self.fixed)
        # an attachment is an entity of its own, so its body is not the robot's
        self.attachments = {name: model.body(prefix + name).id for name in self.attached}
        self.view.bodies -= set(self.attachments.values())
        self._next_tick = 0.0
        # Bind only this robot's outputs, before any controller can change modes
        ids = self.view.actuators
        limited = model.actuator_forcelimited[ids].astype(bool)
        motor = ((model.actuator_biastype[ids] == mujoco.mjtBias.mjBIAS_NONE)
                 & (model.actuator_gaintype[ids] == mujoco.mjtGain.mjGAIN_FIXED))
        self._bounded_ids, self._direct_motor_ids = ids[limited], ids[~limited & motor]
        self._rated = model.actuator_forcerange[self._bounded_ids]
        self._gain = model.actuator_gainprm[self._direct_motor_ids, 0]

    def set_supply(self, fraction: float) -> None:
        """Scales the effort its motors have, before control. A kit whose motors change modes overrides it."""
        if self._bounded_ids.size:
            self.model.actuator_forcerange[self._bounded_ids] = self._rated * fraction
        if self._direct_motor_ids.size:
            self.model.actuator_gainprm[self._direct_motor_ids, 0] = self._gain * fraction

    # (actuator ID, private readout) pairs, which only a recording samples
    motor_probes: tuple = ()

    def angular_controls(self):
        """The actuators that take absolute radians and need the case's command deadband."""
        return ()

    @abstractmethod
    def refuse(self, cmd: dict, capabilities: set[str]) -> str | None:
        """Why the robot refuses a command before trying it, or None. `capabilities` include a camera the case gave
        it."""

    @abstractmethod
    def observe(self) -> dict:
        """The fields `observe` returns after `t`."""

    @abstractmethod
    def camera_config(self, option) -> dict | None:
        """The camera the case's option asks for, over the defaults and the robot's mount; None without one."""

    def failed(self) -> bool:
        """True only for a terminal testbed failure that the robot's report also has."""
        return False

    def report(self) -> dict:
        """Facts for the result that the agent is not told."""
        return {}

    def before_ready(self) -> None:
        """Told once, before anyone pays for a solver: it raises if the run is void already."""

    def start(self, case, seed: int) -> None:
        """At the end of the plant's reset: starts its onboard firmware and runs it up to the episode's 0."""

    def pace(self, wait) -> None:
        """After `start`: `wait(s)` returns at simulated time s's moment on the wall's clock, for firmware to wake
        at."""

    def save(self, out_dir) -> None:
        """Saves the robot's own record with the episode's."""

    def close(self) -> None:
        """Ends the onboard firmware."""

    def control(self, t: float) -> None:
        """Before every physics step: the control tick when it is due, control_dt after the last one that ran."""
        if t + 1e-9 >= self._next_tick:
            self._next_tick = t + self.control_dt
            self.tick(t)

    def tick(self, t: float) -> None:
        """The robot's controllers, at control_dt."""

    def sample_sensors(self, t: float, *, reset: bool = False) -> None:
        """After every physics step: takes each reading that is due. `reset`: the world was put back to an earlier
        moment."""

    def hand_pos(self) -> np.ndarray | None:
        """An arm's hand point in the world, the truth's entity "hand"; None for a body without one."""
        return None

    def hand_bodies(self) -> list[int]:
        """Those it holds a thing with, so that a bump of its chassis is not `held`; none where their names don't
        say."""
        words = ("gripper", "finger", "jaw", "hand", "palm", "rubber_tip", "wrist_3", "ee_", "end_link")
        if self.hand_pos() is None:
            return []
        return [b for b in self.view.bodies if any(word in self.model.body(b).name.lower() for word in words)]

    def fallen(self) -> bool:
        return not self.fixed and self.view.up_z() < 0.5

    def facts(self) -> dict:
        return {}

    def motors_stopped(self) -> bool | None:
        """Whether a flyer's motors are off, by its own state; None for a body that does not fly."""
        return None

    def senses_index(self) -> list[dict]:
        """Its streams for the run's record (rtb/record/senses.py)."""
        return []

    def senses(self) -> dict:
        """Each stream's newest value, by name: only what this step already holds, with no ray, render or model call."""
        return {}

    def camera_body(self) -> int:
        return self.view.root

    def camera_frame(self, *, data=None) -> tuple[np.ndarray, np.ndarray]:
        b = self.camera_body()
        d = self.data if data is None else data
        return d.xpos[b], d.xmat[b].reshape(3, 3)

    def camera_views(self) -> list[dict]:
        """Further cameras, drawn with the front one at its rate."""
        return []

    def view_poses(self, upright: bool = False, *, data=None) -> list[list[float]]:
        """The further cameras' world poses now, in `camera_views`' order."""
        return []

    def optical_mounts(self, data, poses) -> dict | None:
        """Where its cameras' optical frames are as a picture is taken, for a wire that says so; else None."""
        return None

    @property
    def camera_name(self) -> str:
        """The first camera's name, which an `in_view` check may give."""
        return "front"

    def view_fields(self) -> list[dict]:
        """The further cameras the referee's lines of sight look through: name, lens body, pose, vertical field and
        aspect."""
        return []
