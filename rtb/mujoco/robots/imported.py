"""Universal trait-driven MuJoCo `Robot` adapter for any imported L0/L1/L2 robot package.

Drives any locomotion family (`diff`, `omni`, `ackermann`, `legged`, `rotor`, `vtol`, `marine`) and any
manipulator (`arm` / `bimanual` / mobile-arm / humanoid) directly from its `traits.yaml` + Menagerie or local MJCF
with zero per-robot Python code in RTB's core. Also exposes low-level `set_joints`, `set_actuators`, and `set_hil`
hooks used by the L1 family bridges (`ros2_control`, `lerobot`, `ardupilot`, `px4`).
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from enum import Enum, auto
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from ...core.materials import contact_pair, resolve_material, rolling_resistance
from ...core.rng import rng_stream
from ...core.schedule import Slots
from ...moves import no_move
from ...robots.traits import ManipulatorTrait, RobotTraits, traits_for
from ..assets import OPTION_FIELDS, attach, copy_options, menagerie_spec
from ..body import SensorGeometry
from ..camera import camera_matrix, imported_views
from .base import Robot, link_motion


# Authentic hardware motor & gripper force/torque ceilings (N or N*m, symmetric [-lim, +lim]) activated under
# `physics: calibrated` for Menagerie/imported robots whose XML leaves actuators unbounded or over-strong. Keys match
# exact actuator names or trailing suffix/substring (e.g. `gripper` matches `left/gripper` and `right/gripper`).
DEFAULT_CALIBRATED_FORCE_LIMITS: dict[str, dict[str, float]] = {
    "franka_panda": {
        "actuator8": 45.0,     # Franka Emika Panda Hand max continuous pinch (~45-70 N total, not 267-445 N!)
    },
    "stretch3": {
        "gripper": 20.0,       # Hello Robot Stretch 3 compliant gripper (~20 N max pinch)
        "wrist_yaw": 2.0,      # Dynamixel XL430
        "wrist_pitch": 4.1,    # Dynamixel XM430
        "wrist_roll": 2.0,     # Dynamixel XL430
        "head_pan": 1.5,
        "head_tilt": 1.5,
    },
    "aloha": {
        "waist": 4.1,          # Interbotix ViperX 300s Dynamixel XM430
        "shoulder": 20.0,      # Dual XM540
        "elbow": 20.0,         # Dual XM540
        "forearm_roll": 4.1,   # XM430
        "wrist_angle": 10.6,   # XM540
        "wrist_rotate": 4.1,   # XM430
        "gripper": 25.0,       # XM430 linear rack (~25 N pinch)
    },
    "unitree_g1": {
        "hip_": 88.0,
        "knee_": 139.0,
        "ankle_": 50.0,
        "waist_": 50.0,
        "shoulder_": 25.0,
        "elbow_": 25.0,
        "wrist_": 5.0,
        "_hand_": 1.5,         # Dexterous finger joints (not infinite 500 N*m/rad!)
    },
    "delivery_rover": {
        "steer_": 16.0,        # High-torque Ackermann steering servo ceiling (N*m)
        "drive_": 18.0,        # Rear hub drive motor ceiling (N*m; traction-limited by rubber tires)
    },
}

# Realistic compliant position-servo `(kp, kd)` overrides under `physics: calibrated` for Menagerie grippers/hands
# whose raw XML stiffness (e.g. Stretch 3 kp=4000, Unitree G1 fingers kp=500) causes ballistic impact pop-out.
DEFAULT_CALIBRATED_GRIP_GAINS: dict[str, dict[str, tuple[float, float]]] = {
    "franka_panda": {
        "actuator8": (1500.0, 40.0),  # Real Panda Hand continuous grip stiffness (kp=100 XML was only ~0.6N/finger!)
    },
    "stretch3": {
        "gripper": (320.0, 28.0),
    },
    "unitree_g1": {
        "_hand_": (18.0, 0.9),
    },
}


def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


def _match_force_limit(act_name: str, limits: dict[str, Any]) -> Any:
    if act_name in limits:
        return limits[act_name]
    tail = act_name.rsplit("/", 1)[-1]
    if tail in limits:
        return limits[tail]
    low = act_name.lower()
    for pat, val in limits.items():
        if pat.lower() in low:
            return val
    return None


@dataclass(frozen=True, slots=True)
class SensorSample:
    """A device replaces its entire reading at acquisition. Only value enters the public observation."""

    t: float
    value: Any


@dataclass(frozen=True, slots=True)
class GpsFix(SensorSample):
    """Navigation fields carried by GLOBAL_POSITION_INT alongside the geographic fix."""

    relative_altitude_m: float
    velocity_enu: tuple[float, float, float]


class FlightPhase(Enum):
    """Explicit aerial flight lifecycle for `rotor` and `vtol` imported robots."""

    GROUNDED = auto()
    HOVERING = auto()
    CRUISING = auto()
    LANDING = auto()


_FLIGHT_NEXT: dict[FlightPhase, frozenset[FlightPhase]] = {
    FlightPhase.GROUNDED: frozenset({FlightPhase.HOVERING, FlightPhase.LANDING}),
    FlightPhase.HOVERING: frozenset({FlightPhase.CRUISING, FlightPhase.LANDING, FlightPhase.GROUNDED}),
    FlightPhase.CRUISING: frozenset({FlightPhase.HOVERING, FlightPhase.LANDING}),
    FlightPhase.LANDING: frozenset({FlightPhase.GROUNDED, FlightPhase.HOVERING}),
}


@dataclass(frozen=True)
class _ImpHold:
    pass


@dataclass(frozen=True)
class _ImpLand:
    pass


@dataclass(frozen=True)
class _ImpGoto:
    target_xyz: np.ndarray
    target_yaw: float | None = None


@dataclass(frozen=True)
class _ImpVel:
    vel: np.ndarray  # [vx, vy, vz, yaw_rate]
    ttl_t: float


@dataclass(frozen=True)
class _ImpAckermann:
    speed: float
    steer: float
    ttl_t: float


@dataclass(frozen=True)
class _ImpRaw:
    ctrl: np.ndarray | None = None
    wrench: np.ndarray | None = None


_ImpCmd = _ImpHold | _ImpLand | _ImpGoto | _ImpVel | _ImpAckermann | _ImpRaw
_IMP_ALL = frozenset({_ImpHold, _ImpLand, _ImpGoto, _ImpVel, _ImpAckermann, _ImpRaw})
_IMP_CMD_NEXT: dict[type, frozenset[type]] = {k: _IMP_ALL for k in _IMP_ALL}


class ImportedRobot(Robot):
    """Generic MuJoCo adapter backed by a portable robot package directory (`traits.yaml` + Menagerie / `model.xml`)."""

    def __init__(self, package_dir: str | Path, options: dict | None = None):
        super().__init__(options)
        self.sensor_geometry = SensorGeometry()  # standalone, replaced by the shared scene when part of a plant
        self.package_dir = Path(package_dir).resolve()
        self.traits: RobotTraits = traits_for(self.package_dir)
        self.name = self.traits.name
        self.root = self.traits.root_body
        self.fixed = self.traits.fixed_base
        self.radius = float(self.traits.footprint_radius_m)
        self.half_height = float(self.traits.height_m) * 0.5
        self.capabilities = self.traits.capabilities()
        self._model_path = self.package_dir / (self.traits.model_file or "model.xml")
        self._spawn_z_target: float = 0.0

        # Runtime command & flight state (explicit FSMs)
        self._cmd: _ImpCmd = _ImpHold()
        self._flight: FlightPhase = FlightPhase.GROUNDED
        self._ee_targets: dict[str, np.ndarray] = {}
        self._ee_orient_targets: dict[str, tuple[float | None, float | None]] = {}
        self._joint_targets: dict[str, float] = {}
        self._grip_amount: dict[str, float] = {}  # arm_name -> 0.0 (open) .. 1.0 (closed)
        self._hover_z: float = float(self.traits.locomotion.cruise_z_m or 0.8)
        self._gait_phase: float = 0.0
        self._last_t: float = 0.0
        self._nominal_stand_z: float = float(
            (self.traits.extra or {}).get("stand_z_m", self.traits.spawn_z_m or 0.0)
        )
        # Real-actuator controller state (populated in bind())
        self._rotor_aids: list[int] = []
        self._rotor_B_pinv: np.ndarray | None = None
        self._rotor_lo: np.ndarray | None = None
        self._rotor_hi: np.ndarray | None = None
        self._motor_thrust: np.ndarray | None = None
        self._leg_kind: str = "none"  # "quadruped" | "biped" | "none"
        self._quad_legs: list[dict[str, Any]] = []
        self._biped_feet: tuple[int, int] | None = None
        self._biped_geom: tuple[float, float, float, float] = (0.118, 0.305, 0.300, -0.570)
        self._biped_step_t: float = 0.0
        self._biped_stance: str = "left"
        self._biped_sw_start: np.ndarray | None = None
        self._biped_st_yaw0: float = 0.0
        self._biped_sw_yaw0: float = 0.0
        self._ee_approach_local: dict[str, np.ndarray] = {}

        mount, *self._extra_cam_specs = imported_views(self.traits, {"camera": True})
        self._front_cam_body_name = mount.pop("body")
        mount.pop("name")
        self.camera_mount = mount

    def _cmd_to(self, cmd: _ImpCmd) -> None:
        if type(cmd) not in _IMP_CMD_NEXT[type(self._cmd)]:
            raise no_move("ImportedRobot command", self._cmd, cmd)
        self._cmd = cmd

    def _flight_to(self, phase: FlightPhase) -> None:
        if phase not in _FLIGHT_NEXT[self._flight]:
            raise no_move("ImportedRobot flight", self._flight, phase)
        self._flight = phase

    def _arm_flight(self) -> None:
        if self.traits.locomotion.kind not in ("rotor", "vtol"):
            return
        if self._flight in (FlightPhase.GROUNDED, FlightPhase.LANDING):
            self._flight_to(FlightPhase.HOVERING)

    @property
    def _vtol_mode(self) -> str:
        return "cruise" if self._flight is FlightPhase.CRUISING else "hover"

    @property
    def _mode_name(self) -> str:
        c = self._cmd
        if isinstance(c, _ImpHold):
            return "hold"
        if isinstance(c, _ImpLand):
            return "land"
        if isinstance(c, _ImpGoto):
            return "move_to_point"
        if isinstance(c, _ImpVel):
            return "move_by_speed"
        if isinstance(c, _ImpAckermann):
            return "drive_ackermann"
        return "raw"

    # ---------------------------------------------------------------- build & bind
    def _load_child_spec(self) -> mujoco.MjSpec:
        if self.traits.menagerie_model:
            try:
                spec = menagerie_spec(self.traits.menagerie_model, self.traits.menagerie_entry)
            except Exception:
                if not self._model_path.is_file():
                    raise
                spec = mujoco.MjSpec.from_file(str(self._model_path))
        else:
            spec = mujoco.MjSpec.from_file(str(self._model_path))
        # Drop child keyframes before attach() so MuJoCo never warns about un-namespaced pending keyframes
        for key in list(spec.keys):
            spec.delete(key)
        # Auto-attach declared virtual EE pinch site when Menagerie XML omits one (e.g. Franka Panda hand fingertips)
        ee_site_pos = (self.traits.extra or {}).get("ee_site_pos")
        if ee_site_pos and self.traits.manipulators:
            existing_sites = {s.name for s in spec.sites}
            for m in self.traits.manipulators:
                if m.ee_site and m.ee_site not in existing_sites and m.ee_body:
                    try:
                        b = spec.body(m.ee_body)
                        if b is not None:
                            b.add_site(name=m.ee_site, pos=[float(v) for v in ee_site_pos[:3]], size=[0.006, 0, 0], group=4)
                    except Exception:
                        pass
        return spec

    def physics_report(self) -> dict:
        if self.physics != "calibrated":
            return {}
        feats: list[str] = ["motor limits"]
        if self.traits.locomotion.kind in ("diff", "omni", "ackermann"):
            feats.append("wheel traction")
        elif self.traits.locomotion.kind == "legged":
            feats.append("foot traction")
        return {"physics": {"calibrated": feats}}

    def build(self, scene: mujoco.MjSpec, prefix: str, pos, yaw: float) -> None:
        child = self._load_child_spec()
        # Match wheel velocity actuator range to declared `max_speed_mps` (accounting for actuator gear ratio!)
        if self.traits.locomotion.kind == "diff" and self.traits.locomotion.max_speed_mps > 0:
            r_w = float(self.traits.locomotion.actuators.get("wheel_radius_m", 0.055))
            base_rad_s = float(self.traits.locomotion.max_speed_mps) / max(0.02, r_w) * 1.4
            for act in child.actuators:
                if "wheel" in act.name.lower() and act.ctrllimited:
                    gear = max(1.0, abs(float(act.gear[0]))) if len(act.gear) else 1.0
                    req_ctrl = base_rad_s * gear
                    lo, hi = float(act.ctrlrange[0]), float(act.ctrlrange[1])
                    if hi < req_ctrl:
                        act.ctrlrange = [-req_ctrl, req_ctrl]
        # Under physics calibrated, enforce realistic actuator force/torque limits & compliant gripper servo gains
        if self.physics == "calibrated":
            # Mobile robots (e.g. Stretch 3) must NOT have Menagerie `gravcomp="1"` erasing 4.78 kg of arm weight
            # from ground reaction forces & tipping moments. Fixed-base arms like Franka Panda run firmware gravity
            # compensation on their bolted base, which does not affect base stability.
            if not self.traits.fixed_base:
                for b in child.bodies:
                    if float(b.gravcomp) != 0.0:
                        b.gravcomp = 0.0
            if self.traits.name == "stretch3":
                # Menagerie Stretch 3 sets wheel joint damping=30 N*m/(rad/s), halving top speed to 0.49 m/s,
                # and relies on gravcomp="1" to hold the lead-screw lift against its 46.9 N arm weight.
                for j in child.joints:
                    if "wheel" in j.name.lower():
                        j.damping = [0.8, 0.0, 0.0]
                for act in child.actuators:
                    low_a = act.name.lower()
                    if "wheel" in low_a:
                        act.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
                        act.forcerange = [-18.0, 18.0]
                    elif low_a == "lift":
                        # Real Stretch 3 uses a ball-screw lead-screw lift (stiff, non-backdrivable hold)
                        act.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
                        act.forcerange = [-110.0, 110.0]
                        act.gainprm[0] = 1600.0
                        act.biasprm[1] = -1600.0
                        act.biasprm[2] = -160.0
            elif self.traits.name == "franka_panda":
                # Replace Menagerie Panda's 4-nub U-slot (which self-wedges 10 mm cylinders at 258 N) with a flat
                # compliant inner pad flush to y=0, and widen actuator8 ctrlrange so full close maintains ~25-40 N
                # pinch preload even on thin (<=4 mm) parts.
                for b in child.bodies:
                    if "finger" not in b.name.lower():
                        continue
                    for g in b.geoms:
                        cls_name = g.classname.name if g.classname is not None else ""
                        if cls_name == "fingertip_pad_collision_1":
                            g.pos = [0.0, 0.003, 0.0445]
                            g.size = [0.0085, 0.003, 0.0085]
                        elif cls_name.startswith("fingertip_pad_collision_"):
                            g.contype = 0
                            g.conaffinity = 0
                for act in child.actuators:
                    if act.name == "actuator8":
                        act.ctrlrange = [-140.0, 255.0]
                # The pads are thinner than the overlap that preload gives empty fingers. Contact between them would then
                # push the wrong way and hold the hand shut for good, so the joint limits alone stop the fingers.
                child.add_exclude(bodyname1="left_finger", bodyname2="right_finger")
            limits = {**DEFAULT_CALIBRATED_FORCE_LIMITS.get(self.traits.name, {}), **self.traits.actuator_force_limits}
            gains = DEFAULT_CALIBRATED_GRIP_GAINS.get(self.traits.name, {})
            for act in child.actuators:
                if limits:
                    lim = _match_force_limit(act.name, limits)
                    if lim is not None and float(lim) > 0.0:
                        lim_f = float(lim)
                        act.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
                        act.forcerange = [-lim_f, lim_f]
                if gains:
                    gd = _match_force_limit(act.name, gains)
                    if gd is not None and int(act.biastype) == int(mujoco.mjtBias.mjBIAS_AFFINE):
                        kp, kd = float(gd[0]), float(gd[1])
                        old_kp = abs(float(act.biasprm[1]))
                        old_gain = float(act.gainprm[0])
                        # Preserve calibrated ctrlrange scaling (e.g. Franka actuator8 ctrl in [0, 255] -> 0..0.04m)
                        if old_kp > 1e-6 and abs(old_gain - old_kp) > 1e-3 * old_kp:
                            act.gainprm[0] = old_gain * (kp / old_kp)
                        else:
                            act.gainprm[0] = kp
                        act.biasprm[1] = -kp
                        act.biasprm[2] = -kd
        # Normalize options cleanly so multi-robot scenes with mixed Menagerie models never collide on `<option>`
        target_dt = min(float(scene.option.timestep or 0.002), float(self.traits.timestep_s or 0.002))
        want_implicit = int(child.option.integrator) in (
            int(mujoco.mjtIntegrator.mjINT_IMPLICIT),
            int(mujoco.mjtIntegrator.mjINT_IMPLICITFAST),
        )
        if len(scene.worldbody.bodies) > 0:
            # Preserve implicit integration when stiff high-DOF robots (e.g. Unitree G1 / Stretch 3) need it
            if want_implicit:
                scene.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
            scene.option.timestep = min(float(scene.option.timestep or 0.002), target_dt)
            for name in OPTION_FIELDS:
                setattr(child.option, name, getattr(scene.option, name))
        else:
            copy_options(child, scene, timestep=target_dt)

        spawn_z = float(pos[2])
        self._spawn_z_target = spawn_z
        if not self.traits.fixed_base and self.traits.spawn_z_m > 0.0:
            spawn_z = max(spawn_z, float(self.traits.spawn_z_m))
        spawn_pos = (float(pos[0]), float(pos[1]), spawn_z)
        attach(scene, child, prefix, spawn_pos, yaw)

    def angular_controls(self):
        # Reuse the same static actuator mapping as control. A normalized tendon or a slider
        # does not take radians. Passive backlash joints already model their own play.
        if any("_backlash" in name for name in self._joint_ids):
            return
        m = self.model
        for name, joint in self._act_joint.items():
            a = self._act_ids[name]
            if (self._act_is_pos[name] and m.jnt_type[self._joint_ids[joint]] == mujoco.mjtJoint.mjJNT_HINGE
                    and m.actuator_gear[a, 0] == 1 and m.actuator_gainprm[a, 0] == -m.actuator_biasprm[a, 1]):
                yield a

    def bind(self, model: mujoco.MjModel, data: mujoco.MjData, prefix: str, rng: np.random.Generator) -> None:
        super().bind(model, data, prefix, rng)
        self.prefix = prefix
        self._joint_ids: dict[str, int] = {}
        self._joint_qadr: dict[str, int] = {}
        self._joint_dadr: dict[str, int] = {}
        self._free_qadr: int | None = None
        for j in range(model.njnt):
            full = model.joint(j).name
            if not full.startswith(prefix):
                continue
            jtype = int(model.jnt_type[j])
            if jtype == int(mujoco.mjtJoint.mjJNT_FREE):
                self._free_qadr = int(model.jnt_qposadr[j])
                continue
            short = full[len(prefix):]
            self._joint_ids[short] = j
            self._joint_qadr[short] = int(model.jnt_qposadr[j])
            self._joint_dadr[short] = int(model.jnt_dofadr[j])
        if self._free_qadr is None and not self.fixed and self.view.qadr is not None:
            self._free_qadr = int(self.view.qadr)

        self._act_ids: dict[str, int] = {}
        self._act_joint: dict[str, str] = {}
        self._act_is_pos: dict[str, bool] = {}
        for a in range(model.nu):
            full = model.actuator(a).name
            if not full.startswith(prefix):
                continue
            short = full[len(prefix):]
            self._act_ids[short] = a
            # Position servo actuators in MuJoCo have negative biasprm[1] (= -kp)
            self._act_is_pos[short] = float(model.actuator_biasprm[a, 1]) < -1e-6
            trntype = int(model.actuator_trntype[a])
            tid = int(model.actuator_trnid[a, 0])
            if trntype == int(mujoco.mjtTrn.mjTRN_JOINT) and 0 <= tid < model.njnt:
                jname = model.joint(tid).name
                if jname.startswith(prefix):
                    self._act_joint[short] = jname[len(prefix):]

        # Build per-manipulator lookup tables (supports single-arm, bimanual, and mobile manipulators)
        self._manip_order: list[str] = []
        self._manip_traits: dict[str, ManipulatorTrait] = {}
        self._ee_site_ids: dict[str, int] = {}
        self._ee_body_ids: dict[str, int] = {}
        self._arm_act_names: dict[str, list[str]] = {}
        self._grip_act_names: dict[str, list[str]] = {}
        self._manip_joint_set: set[str] = set()
        self._manip_act_set: set[str] = set()

        for m in self.traits.manipulators:
            mname = m.name
            self._manip_order.append(mname)
            self._manip_traits[mname] = m
            if m.ee_site:
                sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, prefix + m.ee_site)
                if sid >= 0:
                    self._ee_site_ids[mname] = sid
            if m.ee_body:
                bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, prefix + m.ee_body)
                if bid >= 0:
                    self._ee_body_ids[mname] = bid

            # Resolve arm & gripper actuators explicitly declared in traits (or fall back to name matching)
            arm_acts: list[str] = []
            grip_acts: list[str] = []
            if m.gripper_actuators:
                grip_acts = [a for a in m.gripper_actuators if a in self._act_ids]
            elif m.gripper_joints:
                gj_set = set(m.gripper_joints)
                grip_acts = [a for a, j in self._act_joint.items() if j in gj_set]
            else:
                grip_acts = [
                    a for a in self._act_ids
                    if any(k in (a + self._act_joint.get(a, "")).lower() for k in ("grip", "finger", "jaw"))
                    and (len(self.traits.manipulators) == 1 or mname.lower() in a.lower())
                ]

            if m.actuators:
                arm_acts = [a for a in m.actuators if a in self._act_ids and a not in grip_acts]
            elif m.joints:
                j_set = set(m.joints)
                arm_acts = [a for a, j in self._act_joint.items() if j in j_set and a not in grip_acts]
                # Include any declared tendon actuators
                for ta in m.tendon_actuators:
                    if ta in self._act_ids and ta not in arm_acts and ta not in grip_acts:
                        arm_acts.append(ta)
            else:
                arm_acts = [
                    a for a in self._act_ids
                    if a not in grip_acts
                    and a in self._act_joint
                    and not any(k in (a + self._act_joint[a]).lower() for k in ("wheel", "steer", "drive", "head", "hip", "knee", "ankle", "waist"))
                ]

            self._arm_act_names[mname] = arm_acts
            self._grip_act_names[mname] = grip_acts
            self._manip_act_set.update(arm_acts)
            self._manip_act_set.update(grip_acts)
            self._manip_joint_set.update(m.joints)
            self._manip_joint_set.update(m.gripper_joints)
            for ta_joints in m.tendon_actuators.values():
                self._manip_joint_set.update(ta_joints)
            for a in (*arm_acts, *grip_acts):
                if a in self._act_joint:
                    self._manip_joint_set.add(self._act_joint[a])

        # Resolve optional custom front camera body & extra camera bodies
        self._front_cam_bid: int | None = None
        if self._front_cam_body_name:
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, prefix + self._front_cam_body_name)
            if bid >= 0:
                self._front_cam_bid = bid
        self._extra_cam_bids: list[int] = []
        for cs in self._extra_cam_specs:
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, prefix + cs["body"])
            self._extra_cam_bids.append(bid if bid >= 0 else self.view.root)

        # Resolve wheel actuators (supports 2WD & 4WD diff drive: wheel_left/right, left_wheel*, wheel_fl_left*, etc.)
        self._left_wheel_aids: list[int] = []
        self._right_wheel_aids: list[int] = []
        for aname, aid in self._act_ids.items():
            low = aname.lower()
            if "wheel" not in low and not (self.traits.locomotion.kind == "ackermann" and "drive" in low):
                continue
            if "left" in low or "rl" in low:
                self._left_wheel_aids.append(aid)
            elif "right" in low or "rr" in low:
                self._right_wheel_aids.append(aid)
        self._left_wheel_aid: int | None = self._left_wheel_aids[0] if self._left_wheel_aids else None
        self._right_wheel_aid: int | None = self._right_wheel_aids[0] if self._right_wheel_aids else None
        self._lidar_geom = np.array([-1], dtype=np.int32)
        self._lidar_own = set(self.view.bodies)
        self._lidar_pos = np.array([0.0, 0.0, 0.09], dtype=float)
        self._lidar_bid: int = self.view.root
        self._lidar_cfg = self.sensor_cfg("lidar") or {}
        self._lidar_z_off = 0.09
        for s in self.traits.sensors:
            if s.kind == "lidar":
                ex = self._lidar_cfg
                if "pos" in ex and len(ex["pos"]) >= 3:
                    self._lidar_pos = np.array([float(ex["pos"][0]), float(ex["pos"][1]), float(ex["pos"][2])], dtype=float)
                    self._lidar_z_off = float(ex["pos"][2])
                if s.body:
                    lbid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, prefix + s.body)
                    if lbid >= 0:
                        self._lidar_bid = int(lbid)
                break

        # Resolve foot bodies for terrain-adaptive standing height on legged robots
        self._foot_body_ids: list[int] = [
            b for b in self.view.bodies
            if any(k in model.body(b).name.lower() for k in ("foot", "ankle_roll", "calf"))
        ]

        # Apply default standing / neutral posture (from `default_qpos` in traits)
        self._default_q: dict[str, float] = {}
        for jname, qval in self.traits.default_qpos.items():
            if jname in self._joint_qadr:
                data.qpos[self._joint_qadr[jname]] = float(qval)
                self._default_q[jname] = float(qval)

        # Initialize actuator ctrl to match initial/default joint positions (and open grippers)
        for aname, aid in self._act_ids.items():
            jname = self._act_joint.get(aname)
            if jname is not None and jname in self._joint_qadr and self._act_is_pos.get(aname, False):
                data.ctrl[aid] = float(data.qpos[self._joint_qadr[jname]])
            elif aname in self.traits.default_qpos:
                data.ctrl[aid] = float(self.traits.default_qpos[aname])
        for mname, m in self._manip_traits.items():
            self._grip_amount[mname] = 0.0  # start open
            self._apply_gripper(mname, 0.0)

        # Auto-detect actual driven wheel radius from MuJoCo geoms when traits omit `wheel_radius_m`
        self._detected_wheel_r: float | None = None
        if self.traits.locomotion.kind in ("diff", "ackermann"):
            radii: list[float] = []
            for g in range(model.ngeom):
                bid = int(model.geom_bodyid[g])
                if bid not in self.view.bodies or int(model.geom_contype[g]) <= 0:
                    continue
                bn = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or "").lower()
                gn = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "").lower()
                if any(k in bn or k in gn for k in ("wheel", "tire")) and int(model.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
                    radii.append(float(model.geom_size[g, 0]))
            if radii:
                self._detected_wheel_r = float(np.median(radii))

        loc = self.traits.locomotion
        ack = loc.kind == "ackermann"
        self._track_m = float(loc.track_m or (0.53 if ack else 0.34))
        self._wheel_radius = float(loc.actuators.get("wheel_radius_m") or self._detected_wheel_r or (0.09 if ack else 0.055))
        self._encoders = ()
        if loc.kind in ("diff", "ackermann") and self._left_wheel_aids and self._right_wheel_aids:
            joints = {aid: self._act_joint[name] for name, aid in self._act_ids.items() if name in self._act_joint}
            pairs = tuple([joints[i] for i in side if i in joints] for side in (self._left_wheel_aids, self._right_wheel_aids))
            if all(pairs):
                self._encoders = pairs

        # Swivel support caster spheres on diff-drive bases (e.g., Stretch 3) should roll freely rather than act as
        # high-friction rubber brakes opposing the driven wheels. Similarly, wheel-less L0 planar URDFs driven via
        # `_apply_planar_wrench` already enforce calibrated tire traction & rolling drag in software, so their flat root
        # chassis geoms must not add a second 1.0 static friction brake against the floor.
        if self.traits.locomotion.kind == "diff" and self._left_wheel_aids and self._right_wheel_aids:
            for g in range(model.ngeom):
                if (
                    int(model.geom_bodyid[g]) == self.view.root
                    and int(model.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_SPHERE)
                    and int(model.geom_contype[g]) > 0
                ):
                    model.geom_friction[g] = [0.015, 0.001, 0.0001]
                    model.geom_priority[g] = 2
        elif self.traits.locomotion.kind in ("diff", "omni") and not (self._left_wheel_aids and self._right_wheel_aids):
            for g in range(model.ngeom):
                if int(model.geom_bodyid[g]) == self.view.root and int(model.geom_contype[g]) > 0:
                    model.geom_friction[g] = [0.015, 0.001, 0.0001]
                    model.geom_priority[g] = 2

        self._total_mass = float(sum(model.body_mass[b] for b in self.view.bodies))
        mujoco.mj_forward(model, data)

        # The extension of a tendon servo is the transmission length, not
        # any single joint. A zero target would retract an already extended arm.
        for arm in self._arm_act_names.values():
            for name in arm:
                aid = self._act_ids[name]
                if (self._act_is_pos[name] and name not in self.traits.default_qpos
                        and model.actuator_trntype[aid] == mujoco.mjtTrn.mjTRN_TENDON):
                    data.ctrl[aid] = data.actuator_length[aid]

        # Auto-ground free-base robots whose Menagerie XML spawns elevated above the floor in their standing/neutral
        # posture (e.g., Unitree Go2 straight-leg z=0.445 -> flexed standing z=0.330, Skydio X2 z=0.10 -> z=0.002).
        if not self.fixed and self.traits.spawn_z_m == 0.0 and self._free_qadr is not None:
            low_bots: list[float] = []
            for g in range(model.ngeom):
                bid = int(model.geom_bodyid[g])
                if bid not in self.view.bodies or int(model.geom_contype[g]) <= 0:
                    continue
                gtype = int(model.geom_type[g])
                gz = float(data.geom_xpos[g][2])
                if gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
                    low_bots.append(gz - float(model.geom_size[g, 0]))
                elif gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
                    R_g = data.geom_xmat[g].reshape(3, 3)
                    half_z = float(np.sum(np.abs(R_g[2, :]) * model.geom_size[g]))
                    low_bots.append(gz - half_z)
                elif gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
                    R_g = data.geom_xmat[g].reshape(3, 3)
                    low_bots.append(gz - float(model.geom_size[g, 0]) - abs(float(R_g[2, 2])) * float(model.geom_size[g, 1]))
                elif gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
                    R_g = data.geom_xmat[g].reshape(3, 3)
                    r_c, h_c = float(model.geom_size[g, 0]), float(model.geom_size[g, 1])
                    cos_t = abs(float(R_g[2, 2]))
                    sin_t = math.sqrt(max(0.0, 1.0 - cos_t * cos_t))
                    low_bots.append(gz - (h_c * cos_t + r_c * sin_t))
            if low_bots:
                min_bot = min(low_bots)
                gap = min_bot - float(self._spawn_z_target)
                if gap > 0.008:
                    data.qpos[self._free_qadr + 2] -= (gap - 0.002)
                    mujoco.mj_forward(model, data)

        # Compute nominal standing clearance from root for legged robots & float waterline for marine hulls
        root_z = float(data.xpos[self.view.root][2])
        self._water_z = max(root_z + 0.07, 0.14)
        if self.traits.locomotion.kind == "legged":
            if self._nominal_stand_z <= 0.0:
                self._nominal_stand_z = max(0.22, root_z)

        # Auto-extract physical N-rotor allocation matrix B from MuJoCo site-thrust actuators (Skydio X2, etc.)
        self._rotor_aids = []
        self._rotor_B_pinv = None
        self._rotor_lo = None
        self._rotor_hi = None
        self._motor_thrust = None
        self._vtol_pusher_aid: int | None = None
        self._boat_prop_aid: int | None = None
        self._boat_rudder_aid: int | None = None
        self._land_contact_s: float = 0.0
        self._flight_int = np.zeros(3, dtype=float)
        if self.traits.locomotion.kind in ("rotor", "vtol"):
            cols: list[list[float]] = []
            lo_list: list[float] = []
            hi_list: list[float] = []
            com_local = np.asarray(model.body_ipos[self.view.root], dtype=float)
            for aname, aid in self._act_ids.items():
                if int(model.actuator_trntype[aid]) != int(mujoco.mjtTrn.mjTRN_SITE):
                    continue
                sid = int(model.actuator_trnid[aid, 0])
                gear = np.asarray(model.actuator_gear[aid], dtype=float)
                fz_g = float(gear[2])
                if abs(fz_g) < 1e-4:
                    if self.traits.locomotion.kind == "vtol" and (abs(float(gear[0])) > 1e-4 or "pusher" in aname.lower()):
                        self._vtol_pusher_aid = aid
                    continue
                spos = np.asarray(model.site_pos[sid], dtype=float)
                arm = spos - com_local
                cols.append([
                    fz_g,
                    float(arm[1] * fz_g + gear[3]),
                    float(-arm[0] * fz_g + gear[4]),
                    float(gear[5]),
                ])
                self._rotor_aids.append(aid)
                lo_v, hi_v = float(model.actuator_ctrlrange[aid, 0]), float(model.actuator_ctrlrange[aid, 1])
                lo_list.append(lo_v if hi_v > lo_v else 0.0)
                hi_list.append(hi_v if hi_v > lo_v else 25.0)
            if len(self._rotor_aids) >= 4:
                B = np.column_stack(cols)
                self._rotor_B_pinv = np.linalg.pinv(B)
                self._rotor_lo = np.asarray(lo_list, dtype=float)
                self._rotor_hi = np.asarray(hi_list, dtype=float)
                self._motor_thrust = np.zeros(len(self._rotor_aids), dtype=float)
        elif self.traits.locomotion.kind == "marine":
            for aname, aid in self._act_ids.items():
                low = aname.lower()
                if "prop" in low or "thrust" in low:
                    self._boat_prop_aid = aid
                elif "rudder" in low or "yaw" in low:
                    self._boat_rudder_aid = aid

        # Auto-detect legged kinematics family (quadruped vs biped) for 100% pure-actuator locomotion
        self._leg_kind = "none"
        self._quad_legs = []
        self._biped_feet = None
        self._biped_step_t = 0.0
        self._biped_stance = "left"
        self._biped_sw_start = None
        self._biped_idle_s = 0.0
        self._biped_after_stride = False
        if self.traits.locomotion.kind == "legged":
            quad_prefixes = ("FL", "FR", "RL", "RR")
            if all(
                f"{lp}_hip" in self._act_ids and f"{lp}_thigh" in self._act_ids and f"{lp}_calf" in self._act_ids
                for lp in quad_prefixes
            ):
                self._leg_kind = "quadruped"
                for lp, side_s, ph_off in (("FL", +1.0, 0.0), ("FR", -1.0, 0.5), ("RL", +1.0, 0.5), ("RR", -1.0, 0.0)):
                    hip_b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, prefix + f"{lp}_hip")
                    thigh_b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, prefix + f"{lp}_thigh")
                    calf_b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, prefix + f"{lp}_calf")
                    hx, hy = (float(model.body_pos[hip_b][0]), float(model.body_pos[hip_b][1])) if hip_b >= 0 else (0.1934 if lp[0] == "F" else -0.1934, 0.0465 * side_s)
                    l_hip = abs(float(model.body_pos[thigh_b][1])) if thigh_b >= 0 else 0.0955
                    l1 = abs(float(model.body_pos[calf_b][2])) if calf_b >= 0 else 0.213
                    # Foot sphere offset inside calf body (default = l1)
                    l2 = l1
                    if calf_b >= 0:
                        for g in range(model.ngeom):
                            if int(model.geom_bodyid[g]) == calf_b and int(model.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_SPHERE) and int(model.geom_contype[g]) > 0:
                                l2 = max(0.08, abs(float(model.geom_pos[g][2])))
                                break
                    self._quad_legs.append({
                        "name": lp,
                        "hx": hx,
                        "hy": hy,
                        "side": side_s,
                        "ph_off": ph_off,
                        "l_hip": l_hip,
                        "l1": l1,
                        "l2": l2,
                        "hip_act": f"{lp}_hip",
                        "thigh_act": f"{lp}_thigh",
                        "calf_act": f"{lp}_calf",
                        "hip_j": self._act_joint.get(f"{lp}_hip", f"{lp}_hip_joint"),
                        "thigh_j": self._act_joint.get(f"{lp}_thigh", f"{lp}_thigh_joint"),
                        "calf_j": self._act_joint.get(f"{lp}_calf", f"{lp}_calf_joint"),
                    })
            elif (
                "left_hip_pitch_joint" in self._act_ids
                and "right_hip_pitch_joint" in self._act_ids
                and "left_knee_joint" in self._act_ids
                and "left_ankle_pitch_joint" in self._act_ids
            ):
                self._leg_kind = "biped"
                lf_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, prefix + "left_ankle_roll_link")
                rf_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, prefix + "right_ankle_roll_link")
                if lf_id >= 0 and rf_id >= 0:
                    self._biped_feet = (int(lf_id), int(rf_id))
                self._biped_geom = (0.118, 0.305, 0.300, -0.570)

        # Auto-detect local finger approach axis for orientation-regularized tabletop arm IK
        self._ee_approach_local = {}
        self._ee_orient_targets.clear()
        for mname in self._manip_order:
            bid = self._ee_body_ids.get(mname)
            sid = self._ee_site_ids.get(mname)
            if bid is not None and sid is not None:
                R_b = data.xmat[bid].reshape(3, 3)
                d_loc = R_b.T @ (data.site_xpos[sid] - data.xpos[bid])
                n_d = float(np.linalg.norm(d_loc))
                if n_d > 0.01:
                    self._ee_approach_local[mname] = d_loc / n_d

        # Allocate IK scratch & precomputed Jacobian tables ONLY for robots with manipulators (saves ~10 MB/robot)
        self._ik_scratch = mujoco.MjData(model) if self.traits.manipulators else None
        self._ik_jacp = np.zeros((3, model.nv), dtype=float) if self.traits.manipulators else None
        self._ik_jacr = np.zeros((3, model.nv), dtype=float) if self.traits.manipulators else None
        self._ik_act_entries: dict[str, list[tuple[str, int, list[tuple[int, int, int, float]]]]] = {}
        self._tendon_joint_to_act: dict[str, tuple[str, list[str]]] = {}
        for mname in self._manip_order:
            m = self._manip_traits[mname]
            entries: list[tuple[str, int, list[tuple[int, int, int, float]]]] = []
            for aname in self._arm_act_names.get(mname, ()):
                aid = self._act_ids[aname]
                if aname in m.tendon_actuators:
                    jlist = [j for j in m.tendon_actuators[aname] if j in self._joint_dadr]
                    if jlist:
                        w = 1.0 / len(jlist)
                        entries.append((aname, aid, [(self._joint_ids[j], self._joint_dadr[j], self._joint_qadr[j], w) for j in jlist]))
                        for j in jlist:
                            self._tendon_joint_to_act[j] = (aname, jlist)
                elif aname in self._act_joint:
                    j = self._act_joint[aname]
                    if j in self._joint_dadr:
                        entries.append((aname, aid, [(self._joint_ids[j], self._joint_dadr[j], self._joint_qadr[j], 1.0)]))
            self._ik_act_entries[mname] = entries
        self._ik_cached_ctrl: dict[str, list[tuple[int, float]]] = {}
        self._ik_dirty: set[str] = set()
        self._ik_tick: int = 0
        self._ee_approach_targets: dict[str, np.ndarray] = {}
        self._slew_ctrl: dict[int, float] = {}
        self._quad_terr_pitch: float = 0.0
        self._quad_terr_roll: float = 0.0
        self._quad_hold_yaw: float | None = None
        self._cmd = _ImpHold()
        self._flight = FlightPhase.GROUNDED
        for arm in self._grip_amount:
            self._grip_amount[arm] = 0.
        self._ee_targets.clear()
        self._joint_targets.clear()
        self._gait_phase = 0.0
        self._last_t = 0.0
        self._sensor_seed = int(rng.bit_generator.random_raw())
        self._imu_rng = rng_stream(self._sensor_seed, "imu")
        self._gps_rng = rng_stream(self._sensor_seed, "gps")
        self._range_rng = rng_stream(self._sensor_seed, "rangefinder")
        self._wrench_rng = rng_stream(self._sensor_seed, "force_torque")
        self._gps_drift = np.zeros(2, dtype=float)
        self._gps_last_t = 0.0
        self._gps_denied = False
        gps = self.sensor_cfg("gps") or {}
        regions = getattr(self.world, "regions", {})
        self._gps_masks = [regions[r] for r in gps.get("denied_regions") or [] if r in regions]
        self._imu_bid: int = self.view.root
        imu_sensor = next((s for s in self.traits.sensors if s.kind == "imu"), None)
        if imu_sensor is not None and imu_sensor.body:
            ibid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, prefix + imu_sensor.body)
            if ibid >= 0:
                self._imu_bid = int(ibid)
        self._imu_gyro_bias = self._imu_rng.normal(0.0, 0.0015, size=3)
        self._imu_accel_bias = self._imu_rng.normal(0.0, 0.015, size=3)
        self._imu_yaw_drift = 0.0
        self._imu_last_t = 0.0

        self._ee_contact_bodies: set[int] = set(self._ee_body_ids.values())
        for b in self.view.bodies:
            bname = model.body(b).name.lower()
            if any(k in bname for k in ("hand", "finger", "gripper", "jaw", "wrist_yaw_link")):
                self._ee_contact_bodies.add(b)
        # Bind wrist F/T sensor reference body & its kinematic subtree strictly from traits.yaml (prevents cross-arm leakage!)
        ft_sensor = next((s for s in self.traits.sensors if s.kind == "force_torque"), None)
        ft_ref = next(iter(self._ee_body_ids.values()), self.view.root)
        if ft_sensor is not None and ft_sensor.body:
            fbid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, prefix + ft_sensor.body)
            if fbid >= 0:
                ft_ref = int(fbid)
        self._ft_ref_bid: int = int(ft_ref)
        ft_sub: set[int] = set()
        if self._ft_ref_bid != self.view.root:
            for b in self.view.bodies:
                cur = int(b)
                while cur > 0:
                    if cur == self._ft_ref_bid:
                        ft_sub.add(int(b))
                        break
                    cur = int(model.body_parentid[cur])
        self._ft_contact_bodies: set[int] = ft_sub if ft_sub else set(self._ee_contact_bodies)

        # Only the producer advances sensors. Disabled sensors have neither clock nor work.
        self.samples: dict[str, SensorSample] = {}
        self.packet_samples = self.samples  # a simulated state link snapshots these on successful delivery
        self._gps_home_z = None
        self._sensors = []
        cls = type(self)  # unbound sampling functions keep the model and data acyclic
        for kind, name, default_hz, take in (
            ("imu", "imu", 100, cls._take_imu),
            ("gps", "gps", 5, cls._take_gps),
            ("rangefinder", "proximity", 15, cls._take_proximity),
            ("bumper", "bumper", 20, cls._take_bumpers),
            ("force_torque", "force_torque", 50, cls._take_force_torque),
            ("lidar", "lidar", 10, cls._take_lidar),
        ):
            cfg = self.sensor_cfg(kind)
            if cfg is not None:
                hz = float(cfg.get("hz", default_hz))
                if not math.isfinite(hz) or hz <= 0:
                    raise ValueError(f"{kind} sensor needs a finite positive hz")
                self._sensors.append((name, Slots(hz), take))
                if name == "lidar":
                    self.scan_period = 1.0 / hz

    def sample_sensors(self, t: float, *, reset: bool = False) -> bool:
        """Return whether a GPS lock transition needs immediate delivery between regular packets."""
        denied = bool(self._gps_masks) and any(region.contains(self.view.pos()) for region in self._gps_masks)
        transition = self._gps_denied != denied
        self._gps_denied = denied
        for name, slots, take in self._sensors:
            if reset:
                slots.n = 0
            if slots.due(t):
                slots.take(t)
            elif not (name == "gps" and transition):
                continue
            value = take(self)
            if name == "gps":
                z = float(self.view.pos()[2])
                if self._gps_home_z is None:
                    self._gps_home_z = z
                self.samples[name] = GpsFix(t, value, z - self._gps_home_z, tuple(self.view.lin_vel()))
            else:
                self.samples[name] = SensorSample(t, value)
        return transition

    # ---------------------------------------------------------------- cameras
    def camera_body(self) -> int:
        if self._front_cam_bid is not None:
            return self._front_cam_bid
        return self.view.root

    def camera_views(self) -> list[dict]:
        return [
            {
                "name": cs["name"],
                "width": cs["width"],
                "height": cs["height"],
                "fovy": cs["fovy"],
            }
            for cs in self._extra_cam_specs
        ]

    def optical_mounts(self, data, poses):
        """ROS optical frames in base_link, sampled at exposure even for moving wrists."""
        root = self.view.root
        base = data.xmat[root].reshape(3, 3).T
        mounts = {}
        for name, pose in zip(["camera_link", *(f"camera_{c['name']}_link" for c in self._extra_cam_specs)],
                              poses, strict=True):
            xyz = base @ (np.asarray(pose[:3]) - data.xpos[root])
            # MuJoCo looks along -Z with Y up. Optical frames look along Z with Y down.
            rot = base @ np.reshape(pose[3:], (3, 3)) * [1, -1, -1]
            quat = np.empty(4)
            mujoco.mju_mat2Quat(quat, rot.ravel())
            mounts[name] = (xyz.tolist(), quat.tolist())
        return mounts

    def view_poses(self, upright: bool = False, *, data=None) -> list[list[float]]:
        d = self.data if data is None else data
        out: list[list[float]] = []
        for cs, bid in zip(self._extra_cam_specs, self._extra_cam_bids):
            pos = d.xpos[bid]
            rot = d.xmat[bid].reshape(3, 3)
            mat = camera_matrix(
                pos,
                rot,
                cs["pos"],
                math.radians(cs["pitch_deg"]),
                math.radians(cs.get("yaw_deg", 0.0)),
            )
            out.append(list(mat))
        return out

    # ---------------------------------------------------------------- interface
    def refuse(self, cmd: dict, capabilities: set[str]) -> str | None:
        verb = cmd.get("verb")
        if not isinstance(verb, str):
            return "command must include string `verb`"
        known = {
            "move_to_point", "move_by_speed", "drive_ackermann", "stop", "hold", "land",
            "move_hand_to", "grip", "set_joints", "set_actuators",
        }
        if verb not in known:
            return f"{self.traits.name}: unknown verb {verb!r}"
        if verb in ("move_to_point", "move_by_speed", "drive_ackermann") and "base.planar" not in capabilities:
            return f"{self.traits.name}: fixed-base robot has no locomotion capability"
        if verb == "land" and "base.flight" not in capabilities:
            return f"{self.traits.name}: robot does not fly"
        if verb == "move_hand_to" and "arm.ee" not in capabilities:
            return f"{self.traits.name}: robot has no manipulator"
        return None

    def interface(self) -> dict:
        return {
            "robot": self.traits.name,
            "onboarding_level": self.traits.onboarding_level,
            "bridge": self.traits.bridge,
            "locomotion": self.traits.locomotion.kind,
            "capabilities": sorted(self.capabilities),
            "manipulators": list(self._manip_order),
            "joints": sorted(self._joint_ids),
            "actuators": sorted(self._act_ids),
        }

    def camera_config(self, option) -> dict | None:
        views = imported_views(self.traits, {**self.options, "camera": option})
        return {k: v for k, v in views[0].items() if k not in ("name", "body")} if views else None

    # ---------------------------------------------------------------- composable sensors (S0-S6)
    def sensor_cfg(self, kind: str) -> dict[str, Any] | None:
        return self.traits.sensor_cfg(kind, self.options)

    def has_sensor(self, kind: str) -> bool:
        if kind == "depth":
            camera = self.camera_config(self.options.get("camera"))
            return bool(camera and camera["depth"])
        return self.sensor_cfg(kind) is not None

    def imu_sample(self) -> SensorSample:
        if "imu" not in self.samples:
            raise ValueError(f"{self.entity}: no onboard IMU reading available")
        return self.samples["imu"]

    def sense_imu(self) -> dict[str, Any]:
        return copy.deepcopy(self.imu_sample().value)

    def _take_imu(self) -> dict[str, Any]:
        """True 3D body-frame IMU: noisy AHRS quaternion (x, y, z, w), angular velocity (rad/s), and specific force (m/s^2).

        Uses MuJoCo `mj_rnePostConstraint` + `mj_objectAcceleration(..., flg_local=1)` on the declared IMU body
        so linear specific force is exact (0 in free-fall, +g at rest) and stateless across repeated calls at the
        same timestamp.
        """
        bid = self._imu_bid
        t = float(self.data.time)
        d = self.sensor_geometry.motion_at(self.model, self.data)
        q_wxyz = d.xquat[bid]
        gyro_true_b, accel = link_motion(self.model, d, bid)
        spec_true_b = np.clip(accel, -60.0, 60.0)

        # Update slow gyro bias random walk & AHRS yaw drift only when simulation time advances
        dt = t - self._imu_last_t
        if dt > 1e-6:
            self._imu_gyro_bias = np.clip(
                self._imu_gyro_bias + self._imu_rng.normal(0.0, math.hypot(0.0005, self.imu_bias_drift) * math.sqrt(dt), size=3),
                -0.02,
                0.02,
            )
            self._imu_yaw_drift = _clamp(
                self._imu_yaw_drift + float(self._imu_gyro_bias[2]) * dt,
                -0.08,
                0.08,
            )
            self._imu_last_t = t

        gyro_b = gyro_true_b + self._imu_gyro_bias + self._imu_rng.normal(0.0, 0.003, size=3)
        spec_b = spec_true_b + self._imu_accel_bias + self._imu_rng.normal(0.0, 0.03, size=3)

        # Realistic AHRS attitude noise (~0.15 deg roll/pitch + slow yaw drift)
        d_rpy = np.array([
            float(self._imu_rng.normal(0.0, 0.0025)),
            float(self._imu_rng.normal(0.0, 0.0025)),
            self._imu_yaw_drift + float(self._imu_rng.normal(0.0, 0.003)),
        ], dtype=float)
        dq = np.array([1.0, 0.5 * d_rpy[0], 0.5 * d_rpy[1], 0.5 * d_rpy[2]], dtype=float)
        dq /= float(np.linalg.norm(dq))
        q_noisy = np.empty(4, dtype=np.float64)
        mujoco.mju_mulQuat(q_noisy, q_wxyz, dq)
        return {
            "orientation_xyzw": [round(float(q_noisy[1]), 5), round(float(q_noisy[2]), 5), round(float(q_noisy[3]), 5), round(float(q_noisy[0]), 5)],
            "angular_velocity": [round(float(v), 5) for v in gyro_b],
            "linear_acceleration": [round(float(v), 4) for v in spec_b],
        }

    def _is_ray_transparent(self, gid: int) -> bool:
        m = self.model
        if gid < 0:
            return False
        bid = int(m.geom_bodyid[gid])
        if bid in self._lidar_own:
            return True
        # Invisible collision-only proxy geoms (group 3, alpha=0) represent opaque solids in Place/headless scenes.
        if int(m.geom_group[gid]) == 3 and int(m.geom_contype[gid]) > 0:
            return False
        mid = int(m.geom_matid[gid])
        alpha = float(m.mat_rgba[mid, 3]) if mid >= 0 else float(m.geom_rgba[gid, 3])
        return alpha < 0.5

    def _take_gps(self) -> dict[str, Any] | None:
        """Simulated GNSS/GPS fix supporting `rtk`, `field`, and `urban_canyon` noise profiles, rate limiting,
        sky-view ray occlusion, and `denied_regions`."""
        cfg = self.sensor_cfg("gps")
        if cfg is None:
            return None
        t = float(self.data.time)
        pos = np.asarray(self.view.pos(), dtype=float)
        mode = str(cfg.get("mode", "field")).lower()
        defaults = {
            "rtk": (0.05, 0.0, 0.6, 0.0),
            "field": (0.55, 0.015, 1.4, 0.0),
            "urban_canyon": (1.6, 0.06, 3.2, 0.05),
        }
        d_sig, d_drift, d_hdop, d_spike = defaults.get(mode, defaults["field"])
        sigma = float(cfg.get("sigma_m", d_sig))
        drift_rate = float(cfg.get("drift_mps", d_drift))
        hdop = float(cfg.get("hdop", d_hdop))
        spike_p = float(cfg.get("multipath_prob", d_spike))

        denied = self._gps_denied
        # Dynamic urban-canyon / structure sky-occlusion check via 6 upper-hemisphere rays + zenith ray
        if not denied and bool(cfg.get("sky_occlusion", mode == "urban_canyon")):
            m, d = self.model, self.sensor_geometry.at(self.model, self.data)
            sky_orig = pos + np.array([0.0, 0.0, 0.25], dtype=np.float64)
            gg = np.array([1, 1, 1, 1, 0, 0], dtype=np.uint8)
            gout = self._lidar_geom
            n_occ = 0
            elev = math.radians(38.0)
            ce, se = math.cos(elev), math.sin(elev)
            for k in range(6):
                az = k * (math.tau / 6.0)
                rdir = np.array([ce * math.cos(az), ce * math.sin(az), se], dtype=np.float64)
                dist = float(mujoco.mj_ray(m, d, sky_orig, rdir, gg, 1, self.view.root, gout))
                if 0.0 <= dist < 35.0 and not self._is_ray_transparent(int(gout[0])):
                    n_occ += 1
            if n_occ > 0:
                hdop *= 1.0 + 0.35 * n_occ
                sigma *= 1.0 + 0.25 * n_occ
                spike_p = min(0.45, spike_p + 0.04 * n_occ)
            if n_occ >= 6:
                z_dist = float(mujoco.mj_ray(m, d, sky_orig, np.array([0.0, 0.0, 1.0]), gg, 1, self.view.root, gout))
                if 0.0 <= z_dist < 15.0 and not self._is_ray_transparent(int(gout[0])):
                    denied = True

        if denied:
            res: dict[str, Any] = {
                "status": -1,
                "denied": True,
                "mode": mode,
                "lat": float("nan"),
                "lon": float("nan"),
                "alt": float("nan"),
                "enu_m": None,
                "hdop": 99.9,
                "sigma_m": round(sigma, 3),
            }
            self._gps_last_t = t
            return res

        dt = max(0.0, t - self._gps_last_t)
        self._gps_last_t = t
        if drift_rate > 0.0 and dt > 0.0:
            # Exact time-stepped Ornstein-Uhlenbeck bounded correlated drift (tau = 40 s)
            decay = math.exp(-dt / 40.0)
            self._gps_drift = decay * self._gps_drift + self._gps_rng.normal(0.0, drift_rate * math.sqrt(dt), size=2)
            self._gps_drift = np.clip(self._gps_drift, -3.5 * max(sigma, 0.5), 3.5 * max(sigma, 0.5))
        noise_xy = self._gps_rng.normal(0.0, sigma, size=2) + self._gps_drift
        if spike_p > 0.0 and float(self._gps_rng.random()) < spike_p:
            noise_xy += self._gps_rng.normal(0.0, sigma * 2.2, size=2)
        noise_z = float(self._gps_rng.normal(0.0, sigma * 1.4))
        ex, ey, ez = float(pos[0] + noise_xy[0]), float(pos[1] + noise_xy[1]), float(pos[2] + noise_z)
        lat0 = float(cfg.get("origin_lat", 39.1031))
        lon0 = float(cfg.get("origin_lon", -84.5120))
        alt0 = float(cfg.get("origin_alt", 150.0))
        lat = lat0 + ey / 111320.0
        lon = lon0 + ex / (111320.0 * math.cos(math.radians(lat0)))
        alt = alt0 + ez
        res = {
            "status": 0,
            "denied": False,
            "mode": mode,
            "lat": round(lat, 8),
            "lon": round(lon, 8),
            "alt": round(alt, 3),
            "enu_m": [round(ex, 4), round(ey, 4), round(ez, 4)],
            "hdop": round(hdop, 2),
            "sigma_m": round(sigma, 3),
        }
        return res

    def _take_proximity(self) -> list[dict[str, Any]]:
        """Multi-directional ultrasonic/IR closeness ring (`sensor_msgs/Range`-compatible dicts) in full 3D body frame."""
        cfg = self.sensor_cfg("rangefinder")
        if cfg is None:
            return []
        min_r = float(cfg.get("min_range_m", 0.03))
        max_r = float(cfg.get("max_range_m", 2.5))
        fov_deg = float(cfg.get("fov_deg", 16.0))
        noise_std = float(cfg.get("noise_std", 0.01))
        default_beams = [
            {"name": "front", "yaw_deg": 0.0},
            {"name": "front_left", "yaw_deg": 38.0},
            {"name": "front_right", "yaw_deg": -38.0},
            {"name": "left", "yaw_deg": 90.0},
            {"name": "right", "yaw_deg": -90.0},
            {"name": "rear", "yaw_deg": 180.0},
        ]
        beams = cfg.get("beams") or default_beams
        root = self.view.root
        m, d = self.model, self.sensor_geometry.at(self.model, self.data)
        R = d.xmat[root].reshape(3, 3)
        z_off = float(cfg.get("z_offset_m", max(0.06, self.half_height * 0.45)))
        origin = d.xpos[root] + R @ np.array([0.0, 0.0, z_off], dtype=np.float64)
        geom_out = self._lidar_geom
        geomgroup = np.array([1, 1, 1, 1, 0, 0], dtype=np.uint8)
        r_mount = float(cfg.get("mount_radius_m", max(0.03, self.radius * 0.45)))
        cone_offsets = (-math.radians(fov_deg * 0.45), 0.0, math.radians(fov_deg * 0.45))

        results: list[dict[str, Any]] = []
        for b in beams:
            bname = str(b.get("name", "range"))
            byaw = math.radians(float(b.get("yaw_deg", 0.0)))
            bpitch = math.radians(float(b.get("pitch_deg", 0.0)))
            cp, sp = math.cos(bpitch), math.sin(bpitch)
            best = max_r
            hit_any = False
            for da in cone_offsets:
                ang = byaw + da
                dir_b = np.array([cp * math.cos(ang), cp * math.sin(ang), sp], dtype=np.float64)
                direction = R @ dir_b
                ray_orig = origin + direction * r_mount
                total = 0.0
                for _ in range(6):
                    dist = float(mujoco.mj_ray(m, d, ray_orig, direction, geomgroup, 1, root, geom_out))
                    if dist < 0.0:
                        break
                    gid = int(geom_out[0])
                    if self._is_ray_transparent(gid):
                        step_d = dist + 0.005
                        total += step_d
                        if total >= max_r:
                            break
                        ray_orig = ray_orig + direction * step_d
                        continue
                    cand = total + dist
                    if cand < best:
                        best = cand
                        hit_any = True
                    break
            val = best + float(self._range_rng.normal(0.0, noise_std)) if hit_any else max_r
            val = _clamp(val, min_r, max_r)
            results.append({
                "name": bname,
                "range_m": round(val, 4),
                "min_range_m": min_r,
                "max_range_m": max_r,
                "fov_rad": round(math.radians(fov_deg), 4),
                "hit": hit_any,
            })
        return results

    def _take_bumpers(self) -> dict[str, bool] | None:
        """Directional contact bumper zones (`front_left`, `front_center`, `front_right`, `rear`, `any`)."""
        if self.sensor_cfg("bumper") is None:
            return None
        m, d = self.model, self.data
        own = self._lidar_own
        root = self.view.root
        rpos = np.asarray(d.xpos[root], dtype=float)
        R = d.xmat[root].reshape(3, 3)
        fl = fc = fr = rear = False
        for ci in range(int(d.ncon)):
            con = d.contact[ci]
            b1 = int(m.geom_bodyid[con.geom1])
            b2 = int(m.geom_bodyid[con.geom2])
            if (b1 in own) == (b2 in own):
                continue
            # Ignore vertical support contacts (ground/floor/ramp/sidewalk supporting wheels, casters, or feet)
            normal = np.asarray(con.frame[:3], dtype=float)
            if abs(float(normal[2])) > 0.72:
                continue
            own_gid = con.geom1 if (b1 in own) else con.geom2
            own_bid = b1 if (b1 in own) else b2
            gname = (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, own_gid) or "").lower()
            bname = (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, own_bid) or "").lower()
            if abs(float(normal[2])) > 0.45 and any(
                tok in gname or tok in bname for tok in ("wheel", "tire", "caster", "foot", "toe", "sole")
            ):
                continue
            cpos = np.asarray(con.pos, dtype=float)
            rel = R.T @ (cpos - rpos)
            ang = math.degrees(math.atan2(float(rel[1]), float(rel[0])))
            if -25.0 <= ang <= 25.0:
                fc = True
            elif 25.0 < ang <= 105.0:
                fl = True
            elif -105.0 <= ang < -25.0:
                fr = True
            else:
                rear = True
        return {
            "front_left": fl,
            "front_center": fc,
            "front_right": fr,
            "rear": rear,
            "any": bool(fl or fc or fr or rear),
        }

    def _take_force_torque(self) -> dict[str, Any] | None:
        """6-axis wrist/end-effector contact force/torque wrench `(force, torque)` in declared sensor body frame."""
        cfg = self.sensor_cfg("force_torque")
        if cfg is None:
            return None
        m, d = self.model, self.data
        ee_bodies = self._ft_contact_bodies
        if not ee_bodies:
            return {"force": [0.0, 0.0, 0.0], "torque": [0.0, 0.0, 0.0], "norm_n": 0.0}
        ref_bid = self._ft_ref_bid
        ref_pos = np.asarray(d.xpos[ref_bid], dtype=float)
        ref_R = d.xmat[ref_bid].reshape(3, 3)
        f_world = np.zeros(3, dtype=float)
        t_world = np.zeros(3, dtype=float)
        c_wrench = np.zeros(6, dtype=np.float64)
        for ci in range(int(d.ncon)):
            con = d.contact[ci]
            b1 = int(m.geom_bodyid[con.geom1])
            b2 = int(m.geom_bodyid[con.geom2])
            in1, in2 = (b1 in ee_bodies), (b2 in ee_bodies)
            if in1 == in2:
                continue
            mujoco.mj_contactForce(m, d, ci, c_wrench)
            # con.frame rows are [normal, tangent1, tangent2]; c_wrench[:3] is force, [3:6] is torsional torque on geom2
            cf_R = np.asarray(con.frame, dtype=float).reshape(3, 3)
            f_c = cf_R.T @ c_wrench[:3]
            tau_c = cf_R.T @ c_wrench[3:6]
            sign = 1.0 if in2 else -1.0
            fi = sign * f_c
            f_world += fi
            t_world += np.cross(np.asarray(con.pos, dtype=float) - ref_pos, fi) + sign * tau_c
        f_ee = ref_R.T @ f_world + self._wrench_rng.normal(0.0, float(cfg.get("force_noise_n", 0.06)), size=3)
        t_ee = ref_R.T @ t_world + self._wrench_rng.normal(0.0, float(cfg.get("torque_noise_nm", 0.004)), size=3)
        return {
            "force": [round(float(v), 4) for v in f_ee],
            "torque": [round(float(v), 5) for v in t_ee],
            "norm_n": round(float(np.linalg.norm(f_ee)), 4),
        }

    def senses_index(self) -> list[dict]:
        return []

    def _resolve_arm(self, arm: str | None = None) -> str | None:
        if not self._manip_order:
            return None
        if arm is None:
            return self._manip_order[0]
        if arm in self._manip_traits:
            return arm
        for name in self._manip_order:
            if name.lower() == str(arm).lower():
                return name
        return self._manip_order[0]

    def hand_pos(self, arm: str | None = None) -> np.ndarray | None:
        mname = self._resolve_arm(arm)
        if mname is None:
            return None
        if mname in self._ee_site_ids:
            return self.data.site_xpos[self._ee_site_ids[mname]].copy()
        if mname in self._ee_body_ids:
            return self.data.xpos[self._ee_body_ids[mname]].copy()
        return None

    def motors_stopped(self) -> bool | None:
        if self.traits.locomotion.kind in ("rotor", "vtol"):
            return self._flight is FlightPhase.GROUNDED
        return None

    def _controlled(self) -> bool:
        """Only an active drive demand or an arm target can explain new motion."""
        cmd = self._cmd
        if self._ee_targets or self._joint_targets or any(self._grip_amount.values()):
            return True
        if self._flight is not FlightPhase.GROUNDED:
            return True
        if isinstance(cmd, _ImpVel):
            return self.data.time <= cmd.ttl_t and bool(cmd.vel.any())
        if isinstance(cmd, _ImpAckermann):
            return self.data.time <= cmd.ttl_t and bool(cmd.speed or cmd.steer)
        return isinstance(cmd, (_ImpGoto, _ImpRaw))

    def facts(self) -> dict:
        out: dict[str, Any] = {
            "controlled": self._controlled(),
            "locomotion": self.traits.locomotion.kind,
            "joints": {name: float(self.data.qpos[adr]) for name, adr in self._joint_qadr.items()},
        }
        if self.traits.locomotion.kind == "vtol":
            out["flight_mode"] = self._vtol_mode
        if len(self._manip_order) >= 2:
            hands = {}
            for mname in self._manip_order:
                hp = self.hand_pos(mname)
                if hp is not None:
                    hands[mname] = [float(v) for v in hp]
            if hands:
                out["hands"] = hands
        return out

    # ---------------------------------------------------------------- commands
    def command(self, cmd: dict, t: float) -> dict:
        v = cmd["verb"]
        if v in ("stop", "hold"):
            self._cmd_to(_ImpHold())
            return {"ok": True}
        if v == "land":
            self._cmd_to(_ImpLand())
            if self.traits.locomotion.kind in ("rotor", "vtol") and self._flight is not FlightPhase.LANDING:
                self._flight_to(FlightPhase.LANDING)
            return {"ok": True}
        if v == "move_to_point":
            z = float(cmd.get("z", self._hover_z if self.traits.locomotion.kind in ("rotor", "vtol") else 0.0))
            target_xyz = np.array([float(cmd["x"]), float(cmd["y"]), z], dtype=float)
            target_yaw = float(cmd["yaw"]) if cmd.get("yaw") is not None else None
            self._cmd_to(_ImpGoto(target_xyz=target_xyz, target_yaw=target_yaw))
            self._arm_flight()
            return {"ok": True}
        if v == "move_by_speed":
            vel = np.array([
                float(cmd.get("vx", 0.0)),
                float(cmd.get("vy", 0.0)),
                float(cmd.get("vz", 0.0)),
                float(cmd.get("yaw_rate", 0.0)),
            ], dtype=float)
            self._cmd_to(_ImpVel(vel=vel, ttl_t=t + float(cmd.get("ttl_s", 1.0))))
            self._arm_flight()
            return {"ok": True}
        if v == "drive_ackermann":
            self._cmd_to(_ImpAckermann(
                speed=float(cmd.get("speed", 0.0)),
                steer=float(cmd.get("steer", 0.0)),
                ttl_t=t + float(cmd.get("ttl_s", 1.0)),
            ))
            return {"ok": True}
        if v == "move_hand_to":
            mname = self._resolve_arm(cmd.get("arm"))
            if mname is None:
                return {"ok": False, "reason": "no manipulator"}
            self._ee_targets[mname] = np.array([float(cmd["x"]), float(cmd["y"]), float(cmd["z"])], dtype=float)
            app = cmd.get("approach")
            if app == "free":
                self._ee_approach_targets[mname] = np.zeros(3, dtype=float)
            elif isinstance(app, (list, tuple)) and len(app) >= 3:
                av = np.array([float(app[0]), float(app[1]), float(app[2])], dtype=float)
                an = float(np.linalg.norm(av))
                if an > 1e-6:
                    self._ee_approach_targets[mname] = av / an
            else:
                self._ee_approach_targets.pop(mname, None)
            self._ik_dirty.add(mname)
            # Clear explicit joint overrides for this arm so IK takes effect
            for a in self._arm_act_names.get(mname, ()):
                self._joint_targets.pop(a, None)
                j = self._act_joint.get(a)
                if j:
                    self._joint_targets.pop(j, None)
                m_tr = self._manip_traits.get(mname)
                if m_tr is not None and a in m_tr.tendon_actuators:
                    for tj in m_tr.tendon_actuators[a]:
                        self._joint_targets.pop(tj, None)
            return {"ok": True}
        if v == "grip":
            mname = self._resolve_arm(cmd.get("arm"))
            if "amount" in cmd:
                amt = _clamp(float(cmd["amount"]), 0.0, 1.0)
            else:
                amt = 1.0 if bool(cmd.get("close", True)) else 0.0
            for k in (mname,) if mname is not None else self._grip_amount:
                self._grip_amount[k] = amt
            return {"ok": True}
        if v == "set_joints":
            targets = cmd.get("joints") or {}
            for k, val in targets.items():
                ks = str(k)
                self._joint_targets[ks] = float(val)
                # Clear IK target only on the arm whose joint (or tendon joint) is explicitly commanded
                tendon_hit = self._tendon_joint_to_act.get(ks)
                for mname, acts in self._arm_act_names.items():
                    if ks in acts or (tendon_hit is not None and tendon_hit[0] in acts) or any(self._act_joint.get(a) == ks for a in acts):
                        self._ee_targets.pop(mname, None)
                        self._ik_cached_ctrl.pop(mname, None)
            return {"ok": True}
        if v == "set_actuators":
            vals = cmd.get("values")
            raw_ctrl = None
            if isinstance(vals, dict):
                for name, val in vals.items():
                    if name in self._act_ids:
                        self.data.ctrl[self._act_ids[name]] = float(val)
            elif isinstance(vals, (list, tuple)):
                ordered = [self._act_ids[k] for k in self._act_ids]
                raw_ctrl = np.asarray(vals[: len(ordered)], dtype=float)
            self._cmd_to(_ImpRaw(ctrl=raw_ctrl))
            self._arm_flight()
            return {"ok": True}
        return {"ok": False, "reason": f"unhandled verb {v!r}"}

    # ---------------------------------------------------------------- control loop
    def control(self, t: float) -> None:
        loc = self.traits.locomotion.kind
        root = self.view.root
        # Clear previous applied wrench on root body before computing fresh forces
        self.data.xfrc_applied[root, :] = 0.0

        if isinstance(self._cmd, _ImpRaw):
            if self._cmd.ctrl is not None:
                for idx, aid in enumerate(self._act_ids.values()):
                    if idx < len(self._cmd.ctrl):
                        self.data.ctrl[aid] = float(self._cmd.ctrl[idx])
            if self._cmd.wrench is not None:
                self.data.xfrc_applied[root, :] = self._cmd.wrench
            return

        if loc in ("diff", "omni"):
            self._step_planar(t, holonomic=(loc == "omni"))
        elif loc == "legged":
            self._step_legged(t)
        elif loc == "ackermann":
            self._step_ackermann(t)
        elif loc in ("rotor", "vtol"):
            self._step_flight(t, vtol=(loc == "vtol"))
        elif loc == "marine":
            self._step_marine(t)

        if self.traits.manipulators:
            self._step_manipulators()
        elif self._joint_targets:
            self._apply_direct_joint_targets()

        self._last_t = t

    def _desired_planar_vel(self, t: float) -> tuple[float, float, float]:
        """Compute desired (vx_body, vy_body, yaw_rate) from active mode."""
        max_v = max(0.3, float(self.traits.locomotion.max_speed_mps or 0.8))
        max_w = max(0.5, float(self.traits.locomotion.max_yaw_rate_rad_s or 2.0))
        cmd = self._cmd
        if isinstance(cmd, _ImpVel):
            if t > cmd.ttl_t:
                return 0.0, 0.0, 0.0
            return (
                _clamp(float(cmd.vel[0]), -max_v, max_v),
                _clamp(float(cmd.vel[1]), -max_v, max_v),
                _clamp(float(cmd.vel[3]), -max_w, max_w),
            )
        if isinstance(cmd, _ImpGoto):
            pos = self.view.pos()
            yaw = self.view.yaw()
            dx, dy = float(cmd.target_xyz[0] - pos[0]), float(cmd.target_xyz[1] - pos[1])
            dist = math.hypot(dx, dy)
            if dist < 0.12:
                if cmd.target_yaw is not None:
                    err = math.remainder(cmd.target_yaw - yaw, math.tau)
                    return 0.0, 0.0, _clamp(2.0 * err, -max_w, max_w)
                return 0.0, 0.0, 0.0
            heading = math.atan2(dy, dx)
            err = math.remainder(heading - yaw, math.tau)
            w = _clamp(2.2 * err, -max_w, max_w)
            if self.traits.locomotion.kind == "omni":
                c, s = math.cos(-yaw), math.sin(-yaw)
                sp = min(max_v, 1.8 * dist)
                return sp * (c * dx - s * dy) / dist, sp * (s * dx + c * dy) / dist, w
            if self.traits.locomotion.kind == "legged":
                # Turn toward target first before walking forward (natural biped/quadruped turning!)
                w_cap = min(max_w, 0.85 if self._leg_kind == "biped" else 1.4)
                w = _clamp(1.8 * err, -w_cap, w_cap)
                align = max(0.0, math.cos(err)) if abs(err) < 0.85 else 0.0
                v_cap = min(max_v, 0.65 if self._leg_kind == "biped" else 1.4)
                v = min(v_cap, 1.2 * dist) * align
                return v, 0.0, w
            align = max(0.0, math.cos(err))
            v = min(max_v, 1.8 * dist) * (align if abs(err) < 1.2 else 0.0)
            return v, 0.0, w
        return 0.0, 0.0, 0.0

    def _apply_planar_wrench(self, fx: float, fy: float, tz: float, half_track: float) -> None:
        """Apply planar drive wrench on root body; under `physics: calibrated`, cap by real tire-surface traction & rolling drag."""
        root = self.view.root
        if self.physics != "calibrated":
            self.data.xfrc_applied[root, 0] = fx
            self.data.xfrc_applied[root, 1] = fy
            self.data.xfrc_applied[root, 5] = tz
            return
        pos = self.view.pos()
        smap = getattr(self, "surface_map", None)
        surf_mat = smap.surface_at(float(pos[0]), float(pos[1])) if smap is not None else "wood"
        f_scale = float(smap.friction_scale) if smap is not None else 1.0
        wmat = resolve_material(
            self.options.get("wheel_material") or self.traits.contact_materials.get("wheel"),
            default="rubber_tire",
        )
        mu_slide = max(0.02, contact_pair(wmat, surf_mat).mu_slide * f_scale)
        c_rr = rolling_resistance(wmat, surf_mat)
        n_total = self._total_mass * 9.81 * max(0.0, float(self.view.up_z()))
        f_max = mu_slide * n_total
        t_max = f_max * max(0.12, half_track)
        f_mag = math.hypot(fx, fy)
        if f_mag > f_max > 0.0:
            s = f_max / f_mag
            fx *= s
            fy *= s
        elif f_max <= 0.0:
            fx = fy = 0.0
        tz = min(max(tz, -t_max), t_max)
        # Subtract surface rolling resistance drag (e.g. plush rugs drag heavier than tile/hardwood)
        vel_w = self.data.cvel[root, 3:6]
        ang_w = self.data.cvel[root, 0:3]
        sp = math.hypot(float(vel_w[0]), float(vel_w[1]))
        if sp > 1e-6:
            f_rr = c_rr * n_total * math.tanh(sp / 0.025)
            fx -= f_rr * (float(vel_w[0]) / sp)
            fy -= f_rr * (float(vel_w[1]) / sp)
        tz -= c_rr * n_total * max(0.12, half_track) * 0.7 * math.tanh(float(ang_w[2]) / 0.15)
        self.data.xfrc_applied[root, 0] = fx
        self.data.xfrc_applied[root, 1] = fy
        self.data.xfrc_applied[root, 5] = tz

    def scan_lidar(self, *, num_rays: int | None = None, range_min: float | None = None,
                   range_max: float | None = None, noise_std: float | None = None) -> tuple[list[float], float, float]:
        """Read the native scan. An author's diagnostic raycast cannot alter the sensor's next scan."""
        scan = self.samples.get("lidar")
        if (scan is not None and num_rays in (None, len(scan.value[0]))
                and range_min is None and range_max is None and noise_std is None):
            ranges, low, high = scan.value
            return ranges.copy(), low, high
        return self._take_lidar(num_rays=num_rays, range_min=range_min, range_max=range_max, noise_std=noise_std)

    def _take_lidar(
        self,
        *,
        num_rays: int | None = None,
        range_min: float | None = None,
        range_max: float | None = None,
        noise_std: float | None = None,
    ) -> tuple[list[float], float, float]:
        """360-degree 2D LiDAR raycast in full 3D sensor body frame (angle 0 = +x forward, CCW positive).

        Vectorized via `mujoco.mj_multiRay`, transforming mount offset & scan plane by full body rotation `R`,
        skipping own bodies, `contype == 0` visual ghosts, and translucent glass (`mat_rgba[3] < 0.5`).
        """
        cfg = self._lidar_cfg
        n_rays = max(1, int(num_rays if num_rays is not None else cfg.get("num_rays", 360)))
        r_min = float(range_min if range_min is not None else cfg.get("range_min", 0.12))
        r_max = float(range_max if range_max is not None else cfg.get("range_max", 10.0))
        n_std = float(noise_std if noise_std is not None else cfg.get("noise_std", 0.006))

        bid = self._lidar_bid
        m, d = self.model, self.sensor_geometry.at(self.model, self.data)
        R = d.xmat[bid].reshape(3, 3)
        origin = np.asarray(d.xpos[bid] + R @ self._lidar_pos, dtype=np.float64)
        angles = np.linspace(0.0, math.tau, n_rays, endpoint=False)
        dirs_local = np.column_stack((np.cos(angles), np.sin(angles), np.zeros(n_rays, dtype=np.float64)))
        dirs_world = np.ascontiguousarray(dirs_local @ R.T, dtype=np.float64)

        geomgroup = np.array([1, 1, 1, 1, 0, 0], dtype=np.uint8)
        geomids = np.full(n_rays, -1, dtype=np.int32)
        dists = np.full(n_rays, -1.0, dtype=np.float64)
        mujoco.mj_multiRay(
            m, d, origin, dirs_world.reshape(-1), geomgroup, True, bid, geomids, dists, None, n_rays, r_max
        )

        rng = rng_stream(self._sensor_seed, "lidar", round(self.data.time * 1e9))
        noise = rng.normal(0.0, n_std, size=n_rays) if n_std > 0.0 else np.zeros(n_rays)
        geom_out = self._lidar_geom
        out: list[float] = []
        for i in range(n_rays):
            dist = float(dists[i])
            gid = int(geomids[i])
            hit_dist = math.inf
            if dist >= 0.0:
                if not self._is_ray_transparent(gid):
                    if r_min <= dist <= r_max:
                        hit_dist = _clamp(dist + float(noise[i]), r_min, r_max)
                else:
                    # Step past own-body / visual ghost / translucent glass along this ray only
                    direction = dirs_world[i]
                    step_d = dist + 0.005
                    total = step_d
                    ray_orig = origin + direction * step_d
                    for _ in range(6):
                        if total >= r_max:
                            break
                        d2 = float(mujoco.mj_ray(m, d, ray_orig, direction, geomgroup, 1, bid, geom_out))
                        if d2 < 0.0:
                            break
                        g2 = int(geom_out[0])
                        if self._is_ray_transparent(g2):
                            sd = d2 + 0.005
                            total += sd
                            ray_orig = ray_orig + direction * sd
                            continue
                        cand = total + d2
                        if r_min <= cand <= r_max:
                            hit_dist = _clamp(cand + float(noise[i]), r_min, r_max)
                        break
            out.append(hit_dist)
        return out, r_min, r_max

    def _step_planar(self, t: float, *, holonomic: bool) -> None:
        vx_d, vy_d, w_d = self._desired_planar_vel(t)
        if not holonomic:
            vy_d = 0.0
        half_track = self._track_m * 0.5
        # Drive real wheel velocity actuators (2WD or 4WD diff drive) — ZERO fake xfrc_applied!
        if self._left_wheel_aids and self._right_wheel_aids and not holonomic:
            r_w = self._wheel_radius
            wl = (vx_d - w_d * half_track) / max(0.015, r_w)
            wr = (vx_d + w_d * half_track) / max(0.015, r_w)
            for aid in self._left_wheel_aids:
                g_raw = float(self.model.actuator_gear[aid, 0])
                gear = g_raw if abs(g_raw) > 1e-3 else 1.0
                cmd_l = wl * gear
                lo, hi = float(self.model.actuator_ctrlrange[aid, 0]), float(self.model.actuator_ctrlrange[aid, 1])
                self.data.ctrl[aid] = _clamp(cmd_l, lo, hi) if hi > lo else cmd_l
            for aid in self._right_wheel_aids:
                g_raw = float(self.model.actuator_gear[aid, 0])
                gear = g_raw if abs(g_raw) > 1e-3 else 1.0
                cmd_r = wr * gear
                lo, hi = float(self.model.actuator_ctrlrange[aid, 0]), float(self.model.actuator_ctrlrange[aid, 1])
                self.data.ctrl[aid] = _clamp(cmd_r, lo, hi) if hi > lo else cmd_r
            return
        # Fallback only for L0 wheel-less or holonomic omni bases without explicit omni wheel actuators in XML
        root = self.view.root
        yaw = self.view.yaw()
        c, s = math.cos(yaw), math.sin(yaw)
        vel_w = self.data.cvel[root, 3:6]
        ang_w = self.data.cvel[root, 0:3]
        des_wx = c * vx_d - s * vy_d
        des_wy = s * vx_d + c * vy_d
        kp_v = 45.0 * self._total_mass
        kp_w = 4.0 * self._total_mass
        fx = kp_v * (des_wx - float(vel_w[0]))
        fy = kp_v * (des_wy - float(vel_w[1]))
        tz = kp_w * (w_d - float(ang_w[2]))
        self._apply_planar_wrench(fx, fy, tz, half_track)

    @staticmethod
    def _quad_leg_ik(
        x: float,
        y: float,
        z: float,
        side: float,
        l_hip: float,
        l1: float,
        l2: float,
    ) -> tuple[float, float, float]:
        """Exact analytical 3-DOF quadruped leg IK in hip-joint frame (x fwd, y left, z up)."""
        yz2 = y * y + z * z
        d_yz = math.sqrt(max(1e-6, yz2 - l_hip * l_hip))
        q_hip = _clamp(math.atan2(y, -z) - math.atan2(side * l_hip, d_yz), -0.85, 0.85)
        r = _clamp(math.hypot(x, d_yz), abs(l1 - l2) + 0.04, l1 + l2 - 0.015)
        cos_k = _clamp((r * r - l1 * l1 - l2 * l2) / (2.0 * l1 * l2), -0.999, 0.999)
        q_calf = _clamp(-math.acos(cos_k), -2.65, -0.85)
        alpha = math.atan2(-x, d_yz)
        beta = math.acos(_clamp((r * r + l1 * l1 - l2 * l2) / (2.0 * l1 * r), -0.999, 0.999))
        q_thigh = _clamp(alpha + beta, -1.2, 3.0)
        return q_hip, q_thigh, q_calf

    def _step_quadruped(self, vx_cmd: float, vy_cmd: float, wz_cmd: float, dt: float) -> None:
        """Pure 12-motor analytical-IK Raibert diagonal trotting controller — ZERO xfrc_applied."""
        root = self.view.root
        R = self.data.xmat[root].reshape(3, 3)
        pitch = math.asin(_clamp(-float(R[2, 0]), -1.0, 1.0))
        roll = math.atan2(float(R[2, 1]), float(R[2, 2]))
        vel_b = R.T @ self.data.cvel[root, 3:6]
        ang_b = R.T @ self.data.cvel[root, 0:3]

        # Estimate terrain slope from foot ground-contact normals so attitude leveling aligns to ramps (up to 25 deg)
        # instead of fighting hills!
        n_sum = np.zeros(3, dtype=float)
        n_cnt = 0
        own = self._lidar_own
        m, d = self.model, self.data
        for ci in range(int(d.ncon)):
            con = d.contact[ci]
            b1 = int(m.geom_bodyid[con.geom1])
            b2 = int(m.geom_bodyid[con.geom2])
            if (b1 in own) == (b2 in own):
                continue
            nv = np.asarray(con.frame[:3], dtype=float)
            # Ensure normal points upward (+Z)
            if float(nv[2]) < 0.0:
                nv = -nv
            if float(nv[2]) > 0.65:
                n_sum += nv
                n_cnt += 1
        if n_cnt > 0:
            n_avg = n_sum / max(1e-6, float(np.linalg.norm(n_sum)))
            yaw = self.view.yaw()
            cy, sy = math.cos(yaw), math.sin(yaw)
            n_fwd = cy * float(n_avg[0]) + sy * float(n_avg[1])
            n_left = -sy * float(n_avg[0]) + cy * float(n_avg[1])
            # Uphill (+x going up +z) tilts normal toward -x (n_fwd < 0), body nose-up has pitch < 0 -> terr_pitch = +atan2(n_fwd, nz)
            terr_p = _clamp(math.atan2(n_fwd, max(0.3, float(n_avg[2]))), -0.45, 0.45)
            terr_r = _clamp(-math.atan2(n_left, max(0.3, float(n_avg[2]))), -0.35, 0.35)
            alpha_t = min(1.0, dt * 5.0)
            self._quad_terr_pitch = (1.0 - alpha_t) * self._quad_terr_pitch + alpha_t * terr_p
            self._quad_terr_roll = (1.0 - alpha_t) * self._quad_terr_roll + alpha_t * terr_r

        pitch_err = pitch - self._quad_terr_pitch
        roll_err = roll - self._quad_terr_roll

        # Gentle heading-hold damping during pure straight-line travel (eliminates cross-track yaw drift on ramps/decks)
        wz_eff = wz_cmd
        if abs(wz_cmd) < 1e-3 and abs(vx_cmd) > 0.05:
            cur_yaw = self.view.yaw()
            if self._quad_hold_yaw is None:
                self._quad_hold_yaw = cur_yaw
            yaw_err = math.remainder(self._quad_hold_yaw - cur_yaw, math.tau)
            wz_eff = _clamp(1.6 * yaw_err - 0.35 * float(ang_b[2]), -0.6, 0.6)
        else:
            self._quad_hold_yaw = None

        speed = math.hypot(vx_cmd, vy_cmd) + 0.35 * abs(wz_eff)
        walking = speed > 0.03
        freq = 3.2
        duty = 0.54
        if walking:
            self._gait_phase = (self._gait_phase + freq * dt) % 1.0
        t_stance = duty / freq
        nom_h = max(0.24, min(0.34, float(self._nominal_stand_z) - 0.015))
        step_h = 0.095 if abs(self._quad_terr_pitch) > 0.06 else 0.088

        for leg in self._quad_legs:
            hx, hy, side = leg["hx"], leg["hy"], leg["side"]
            l_hip, l1, l2 = leg["l_hip"], leg["l1"], leg["l2"]
            ry = hy + side * l_hip
            s = (self._gait_phase + leg["ph_off"]) % 1.0

            if not walking:
                dz_att = (
                    -0.38 * pitch_err * hx - 0.06 * float(ang_b[1]) * hx
                    + 0.38 * roll_err * ry + 0.06 * float(ang_b[0]) * ry
                )
                fx_hip = 0.0
                fy_hip = side * l_hip
                fz_hip = -nom_h + _clamp(dz_att, -0.055, 0.055)
            else:
                vx_leg = vx_cmd - wz_eff * ry
                vy_leg = vy_cmd + wz_eff * hx
                vx_now = float(vel_b[0]) - float(ang_b[2]) * ry
                vy_now = float(vel_b[1]) + float(ang_b[2]) * hx
                acc_bias_x = _clamp(0.085 * (vx_leg - vx_now), -0.075, 0.075)
                acc_bias_y = _clamp(0.095 * (vy_leg - vy_now), -0.06, 0.06)
                stride_x = _clamp(0.72 * t_stance * vx_leg, -0.155, 0.155)
                stride_y = _clamp(0.62 * t_stance * vy_leg, -0.085, 0.085)
                x_touch = stride_x - acc_bias_x
                x_lift = -stride_x - acc_bias_x
                y_touch = side * l_hip + stride_y - acc_bias_y
                y_lift = side * l_hip - stride_y - acc_bias_y
                if s < duty:
                    u = s / duty
                    fx_hip = x_touch + (x_lift - x_touch) * u
                    fy_hip = y_touch + (y_lift - y_touch) * u
                    dz_att = (
                        -0.36 * pitch_err * hx - 0.05 * float(ang_b[1]) * hx
                        + 0.36 * roll_err * ry + 0.05 * float(ang_b[0]) * ry
                    )
                    fz_hip = -nom_h + _clamp(dz_att, -0.055, 0.055)
                else:
                    u = (s - duty) / (1.0 - duty)
                    u_s = 0.5 - 0.5 * math.cos(math.pi * u)
                    fx_hip = x_lift + (x_touch - x_lift) * u_s
                    fy_hip = y_lift + (y_touch - y_lift) * u_s
                    fz_hip = -nom_h + step_h * math.sin(math.pi * u)

            qh, qt, qc = self._quad_leg_ik(fx_hip, fy_hip, fz_hip, side, l_hip, l1, l2)
            for aname, jname, q_des, kp, kd in (
                (leg["hip_act"], leg["hip_j"], qh, 70.0, 2.5),
                (leg["thigh_act"], leg["thigh_j"], qt, 85.0, 2.8),
                (leg["calf_act"], leg["calf_j"], qc, 95.0, 3.0),
            ):
                if jname in self._joint_targets:
                    q_des = self._joint_targets[jname]
                elif aname in self._joint_targets:
                    q_des = self._joint_targets[aname]
                aid = self._act_ids[aname]
                lo, hi = float(self.model.actuator_ctrlrange[aid, 0]), float(self.model.actuator_ctrlrange[aid, 1])
                if self._act_is_pos.get(aname, False):
                    self.data.ctrl[aid] = _clamp(q_des, lo, hi) if hi > lo else q_des
                else:
                    q_now = float(self.data.qpos[self._joint_qadr[jname]])
                    qd_now = float(self.data.qvel[self._joint_dadr[jname]])
                    tau = kp * (q_des - q_now) - kd * qd_now
                    self.data.ctrl[aid] = _clamp(tau, lo, hi) if hi > lo else tau

    @staticmethod
    def _biped_leg_ik(
        x_foot: float,
        y_foot: float,
        z_foot: float,
        side_y: float,
        l1: float,
        l2: float,
        pitch_pelvis: float,
        roll_pelvis: float,
        yaw_foot: float = 0.0,
    ) -> tuple[float, float, float, float, float, float]:
        """Exact analytical 6-DOF humanoid leg IK keeping foot sole parallel to horizontal ground."""
        dy = y_foot - side_y
        dz = -z_foot
        q_hroll = math.atan2(dy, max(0.25, dz))
        d_yz = math.hypot(dy, dz)
        r_leg = _clamp(math.hypot(x_foot, d_yz), 0.25, l1 + l2 - 0.015)
        cos_k = _clamp((r_leg * r_leg - l1 * l1 - l2 * l2) / (2.0 * l1 * l2), -0.999, 0.999)
        q_knee = math.acos(cos_k)
        alpha = math.atan2(x_foot, d_yz)
        beta = math.acos(_clamp((r_leg * r_leg + l1 * l1 - l2 * l2) / (2.0 * l1 * r_leg), -0.999, 0.999))
        q_hpitch = -(alpha + beta)
        q_apitch = -(q_hpitch + q_knee) - pitch_pelvis
        q_aroll = -q_hroll - roll_pelvis
        return q_hpitch, q_hroll, yaw_foot, q_knee, q_apitch, q_aroll

    def _set_biped_joint(self, aname: str, val: float) -> None:
        if aname in self._joint_targets:
            return  # handled smoothly by _apply_direct_joint_targets
        aid = self._act_ids.get(aname)
        if aid is None:
            return
        lo, hi = float(self.model.actuator_ctrlrange[aid, 0]), float(self.model.actuator_ctrlrange[aid, 1])
        self.data.ctrl[aid] = _clamp(val, lo, hi) if hi > lo else val

    def _step_biped(self, vx_cmd: float, vy_cmd: float, wz_cmd: float, dt: float) -> None:
        """Pure joint-actuated LIPM Capture-Point bipedal walking & balance controller — ZERO xfrc_applied."""
        vx_cmd = _clamp(vx_cmd, -0.22, 0.50)
        vy_cmd = _clamp(vy_cmd, -0.18, 0.18)
        wz_cmd = _clamp(wz_cmd, -0.75, 0.75)
        root = self.view.root
        R = self.data.xmat[root].reshape(3, 3)
        pitch = math.asin(_clamp(-float(R[2, 0]), -1.0, 1.0))
        roll = math.atan2(float(R[2, 1]), float(R[2, 2]))
        vel_b = R.T @ self.data.cvel[root, 3:6]
        ang_b = R.T @ self.data.cvel[root, 0:3]

        # Whole-body center of mass in O(1) directly from MuJoCo subtree_com (updated every mj_step)
        com = self.data.subtree_com[root]

        if self._biped_feet is None:
            return
        lf_id, rf_id = self._biped_feet
        lf, rf = self.data.xpos[lf_id], self.data.xpos[rf_id]
        side_y, l1, l2, nom_z = self._biped_geom

        speed = math.hypot(vx_cmd, vy_cmd) + 0.35 * abs(wz_cmd)
        step_T = 0.36
        self._biped_idle_s = self._biped_idle_s + dt if speed < 0.03 else 0.0
        # Never abort a bipedal step mid-swing: finish planting the swing foot cleanly before double-support standing!
        if speed < 0.03 and self._biped_sw_start is None:
            # Double-support ankle-strategy CoM balance (smoothly recover posture from walk crouch with zero jerk)
            rel = R.T @ (com - 0.5 * (lf + rf))
            ex = float(rel[0]) - 0.025
            # After touchdown the pelvis frame masks a backward lean. Apply
            # pitch feedback during double support, leaving initial stance alone.
            if self._biped_after_stride:
                ex += 0.45 * pitch
            ey = float(rel[1])
            ap_b = _clamp(+2.8 * ex + 0.65 * float(vel_b[0]), -0.40, 0.40)
            ar_b = _clamp(-3.0 * ey - 0.85 * float(vel_b[1]), -0.28, 0.28)
            hp_p = _clamp(+0.8 * pitch + 0.14 * float(ang_b[1]), -0.25, 0.25)
            hr_p = _clamp(+0.9 * roll + 0.16 * float(ang_b[0]), -0.24, 0.24)
            kn0 = float(self._default_q.get("left_knee_joint", 0.25))
            cur_kn = float(getattr(self, "_biped_stand_kn", kn0))
            cur_kn = cur_kn + _clamp(kn0 - cur_kn, -0.45 * dt, 0.45 * dt)
            self._biped_stand_kn = cur_kn
            hp_s = -0.5 * cur_kn
            ap_s = -0.5 * cur_kn
            for sname in ("left", "right"):
                self._set_biped_joint(f"{sname}_hip_pitch_joint", hp_s + hp_p)
                self._set_biped_joint(f"{sname}_hip_roll_joint", hr_p)
                self._set_biped_joint(f"{sname}_hip_yaw_joint", 0.0)
                self._set_biped_joint(f"{sname}_knee_joint", cur_kn)
                self._set_biped_joint(f"{sname}_ankle_pitch_joint", ap_s + ap_b)
                self._set_biped_joint(f"{sname}_ankle_roll_joint", ar_b)
            self._set_biped_joint(
                "waist_pitch_joint",
                _clamp(-1.0 * pitch - 0.18 * float(ang_b[1]) - 3.5 * ex, -0.45, 0.45),
            )
            self._set_biped_joint(
                "waist_roll_joint",
                _clamp(-1.2 * roll - 0.22 * float(ang_b[0]) - 2.6 * ey, -0.35, 0.35),
            )
            self._set_biped_joint("waist_yaw_joint", 0.0)
            self._biped_step_t = 0.0
            return

        if self._biped_sw_start is None:
            sw_id = rf_id if self._biped_stance == "left" else lf_id
            p_sw = R.T @ (self.data.xpos[sw_id] - self.data.xpos[root])
            self._biped_sw_start = np.array([float(p_sw[0]), float(p_sw[1]), nom_z], dtype=float)
            self._biped_st_yaw0 = 0.0
            self._biped_sw_yaw0 = 0.0
        self._biped_step_t += dt
        if self._biped_step_t >= step_T:
            self._biped_step_t -= step_T
            # Sampling speed only at touchdown aliases the lateral sway of a
            # walker stepping in place. After three complete left/right cycles
            # without a command, also allow double support if the capture
            # point lies between the planted feet and over the soles.
            balanced = math.hypot(float(vel_b[0]), float(vel_b[1])) < 0.08
            if not balanced and self._biped_idle_s >= 6 * step_T:
                midpoint = .5 * (lf + rf)
                horizon = math.sqrt(max(.01, float(com[2] - midpoint[2])) / 9.81)
                capture = R.T @ (com - midpoint) + horizon * vel_b
                balanced = -.055 < capture[0] < .125 and abs(capture[1]) < .5 * math.dist(lf[:2], rf[:2]) + .035
            if speed < 0.03 and balanced and abs(roll) < 0.12:
                self._biped_after_stride = True
                lkn = float(self.data.qpos[self._joint_qadr["left_knee_joint"]]) if "left_knee_joint" in self._joint_qadr else 0.45
                rkn = float(self.data.qpos[self._joint_qadr["right_knee_joint"]]) if "right_knee_joint" in self._joint_qadr else 0.45
                self._biped_stand_kn = 0.5 * (lkn + rkn)
                self._biped_sw_start = None
                self._biped_step_t = 0.0
                return
            self._biped_stance = "right" if self._biped_stance == "left" else "left"
            sw_id = rf_id if self._biped_stance == "left" else lf_id
            p_sw = R.T @ (self.data.xpos[sw_id] - self.data.xpos[root])
            self._biped_sw_start = np.array([float(p_sw[0]), float(p_sw[1]), nom_z], dtype=float)
            st_j = f"{self._biped_stance}_hip_yaw_joint"
            sw_nm = "right" if self._biped_stance == "left" else "left"
            sw_j = f"{sw_nm}_hip_yaw_joint"
            self._biped_st_yaw0 = float(self.data.qpos[self._joint_qadr[st_j]]) if st_j in self._joint_qadr else 0.0
            self._biped_sw_yaw0 = float(self.data.qpos[self._joint_qadr[sw_j]]) if sw_j in self._joint_qadr else 0.0

        u = _clamp(self._biped_step_t / step_T, 0.0, 1.0)
        u_s = 0.5 - 0.5 * math.cos(math.pi * u)
        vx_now, vy_now = float(vel_b[0]), float(vel_b[1])
        st_name = self._biped_stance
        sw_name = "right" if st_name == "left" else "left"
        st_sy = +side_y if st_name == "left" else -side_y
        sw_sy = -st_sy

        # LIPM Capture-Point swing touchdown placement (zero braking offset + pitch/roll stabilization)
        x_td = _clamp(0.45 * step_T * vx_cmd + 0.24 * (vx_now - vx_cmd) + 0.28 * pitch, -0.22, 0.28)
        y_cp = sw_sy + 0.45 * step_T * vy_cmd + 0.30 * (vy_now - vy_cmd) - 0.22 * roll
        y_td = _clamp(y_cp, -0.28, -0.075) if sw_sy < 0 else _clamp(y_cp, 0.075, 0.28)

        x_sw = float(self._biped_sw_start[0]) * (1.0 - u_s) + x_td * u_s
        y_sw = float(self._biped_sw_start[1]) * (1.0 - u_s) + y_td * u_s
        z_sw = nom_z + 0.060 * math.sin(math.pi * u)

        x_st = 0.45 * step_T * vx_cmd * (0.5 - u)
        y_st = st_sy
        z_st = nom_z

        # Continuous hip-yaw turning (unwind stance foot smoothly -> turn swing foot cleanly in air; zero snap at swap!)
        yaw_step = _clamp(0.35 * step_T * wz_cmd, -0.15, 0.15)
        yaw_st = self._biped_st_yaw0 * (1.0 - u_s) + (-yaw_step) * u_s
        yaw_sw = self._biped_sw_yaw0 * (1.0 - u_s) + (+yaw_step) * u_s

        hp_p = _clamp(+1.4 * pitch + 0.24 * float(ang_b[1]), -0.35, 0.35)
        hr_p = _clamp(+1.4 * roll + 0.24 * float(ang_b[0]), -0.28, 0.28)

        st_id = lf_id if st_name == "left" else rf_id
        rel_st = R.T @ (com - self.data.xpos[st_id])
        ap_st = _clamp(+1.2 * (float(rel_st[0]) - 0.032 - 0.045 * vx_cmd) + 0.22 * (vx_now - vx_cmd), -0.32, 0.32)
        ar_st = _clamp(-1.3 * float(rel_st[1]) - 0.24 * vy_now, -0.24, 0.24)

        hp_st_j, hr_st_j, hy_st_j, kn_st_j, ap_st_j, ar_st_j = self._biped_leg_ik(
            x_st, y_st, z_st, st_sy, l1, l2, pitch, roll, yaw_st
        )
        hp_sw_j, hr_sw_j, hy_sw_j, kn_sw_j, ap_sw_j, ar_sw_j = self._biped_leg_ik(
            x_sw, y_sw, z_sw, sw_sy, l1, l2, pitch, roll, yaw_sw
        )

        self._set_biped_joint(f"{st_name}_hip_pitch_joint", hp_st_j + hp_p)
        self._set_biped_joint(f"{st_name}_hip_roll_joint", hr_st_j + hr_p)
        self._set_biped_joint(f"{st_name}_hip_yaw_joint", hy_st_j)
        self._set_biped_joint(f"{st_name}_knee_joint", kn_st_j)
        self._set_biped_joint(f"{st_name}_ankle_pitch_joint", ap_st_j + ap_st)
        self._set_biped_joint(f"{st_name}_ankle_roll_joint", ar_st_j + ar_st)

        self._set_biped_joint(f"{sw_name}_hip_pitch_joint", hp_sw_j)
        self._set_biped_joint(f"{sw_name}_hip_roll_joint", hr_sw_j)
        self._set_biped_joint(f"{sw_name}_hip_yaw_joint", hy_sw_j)
        self._set_biped_joint(f"{sw_name}_knee_joint", kn_sw_j)
        self._set_biped_joint(f"{sw_name}_ankle_pitch_joint", ap_sw_j)
        self._set_biped_joint(f"{sw_name}_ankle_roll_joint", ar_sw_j)

        self._set_biped_joint("waist_pitch_joint", _clamp(-0.9 * pitch - 0.15 * float(ang_b[1]), -0.30, 0.30))
        self._set_biped_joint("waist_roll_joint", _clamp(-0.9 * roll - 0.15 * float(ang_b[0]), -0.25, 0.25))
        self._set_biped_joint("waist_yaw_joint", 0.0)
        # Counter-swing arms only when not actively commanded by arm IK or set_joints
        l_sw = x_sw if sw_name == "left" else x_st
        r_sw = x_sw if sw_name == "right" else x_st
        if "left" not in self._ee_targets:
            self._set_biped_joint("left_shoulder_pitch_joint", 0.15 - 1.4 * r_sw)
        if "right" not in self._ee_targets:
            self._set_biped_joint("right_shoulder_pitch_joint", 0.15 - 1.4 * l_sw)

    def _step_legged(self, t: float) -> None:
        """Pure joint-actuated legged locomotion (quadruped Raibert trot & biped LIPM walk) — ZERO xfrc_applied."""
        vx_d, vy_d, w_d = self._desired_planar_vel(t)
        dt = max(0.001, min(0.05, t - self._last_t)) if t > self._last_t else float(self.model.opt.timestep)
        if self._leg_kind == "quadruped":
            self._step_quadruped(vx_d, vy_d, w_d, dt)
            return
        if self._leg_kind == "biped":
            self._step_biped(vx_d, vy_d, w_d, dt)
            return
        # Generic fallback for arbitrary L0 legged XML: pure joint PD standing posture, ZERO anti-gravity xfrc_applied!
        for aname, aid in self._act_ids.items():
            if aname in self._manip_act_set:
                continue
            jname = self._act_joint.get(aname)
            if jname is None or jname in self._manip_joint_set:
                continue
            q_des = self._joint_targets.get(jname, self._joint_targets.get(aname, self._default_q.get(jname, 0.0)))
            lo, hi = float(self.model.actuator_ctrlrange[aid, 0]), float(self.model.actuator_ctrlrange[aid, 1])
            if self._act_is_pos.get(aname, False):
                self.data.ctrl[aid] = _clamp(q_des, lo, hi) if hi > lo else q_des
            else:
                q_now = float(self.data.qpos[self._joint_qadr[jname]])
                qd_now = float(self.data.qvel[self._joint_dadr[jname]])
                tau = 55.0 * (q_des - q_now) - 2.2 * qd_now
                self.data.ctrl[aid] = _clamp(tau, lo, hi) if hi > lo else tau

    def _step_ackermann(self, t: float) -> None:
        """100% real-wheel Ackermann steering + rear differential drive — ZERO fake xfrc_applied."""
        max_v = max(0.5, float(self.traits.locomotion.max_speed_mps or 2.5))
        max_steer = float(self.traits.locomotion.max_steer_rad or 0.52)
        wb = float(self.traits.locomotion.wheelbase_m or 0.54)
        track = self._track_m
        half_track = 0.5 * track
        r_w = self._wheel_radius

        cmd = self._cmd
        if isinstance(cmd, _ImpAckermann):
            v_des = _clamp(cmd.speed, -max_v, max_v) if t <= cmd.ttl_t else 0.0
            steer = _clamp(cmd.steer, -max_steer, max_steer) if t <= cmd.ttl_t else 0.0
        elif isinstance(cmd, _ImpVel):
            if t > cmd.ttl_t:
                v_des, steer = 0.0, 0.0
            else:
                v_des = _clamp(float(cmd.vel[0]), -max_v, max_v)
                w = float(cmd.vel[3])
                # When reversing (v_des < 0), turning the front wheels opposite yields the commanded CCW yaw_rate
                v_sign = -1.0 if v_des < -0.05 else 1.0
                steer = _clamp(math.atan2(wb * w * v_sign, max(0.25, abs(v_des))), -max_steer, max_steer)
        elif isinstance(cmd, _ImpGoto):
            pos = self.view.pos()
            yaw = self.view.yaw()
            dx, dy = float(cmd.target_xyz[0] - pos[0]), float(cmd.target_xyz[1] - pos[1])
            dist = math.hypot(dx, dy)
            if dist < 0.18:
                v_des, steer = 0.0, 0.0
            else:
                alpha = math.remainder(math.atan2(dy, dx) - yaw, math.tau)
                lookahead = max(0.6, min(2.2, dist))
                if abs(alpha) < 1.5:
                    steer = _clamp(math.atan2(2.0 * wb * math.sin(alpha), lookahead), -max_steer, max_steer)
                    v_des = min(max_v, 1.35 * dist) * max(0.35, math.cos(0.5 * alpha))
                else:
                    # Reverse smoothly while turning front wheels opposite to swing rear around
                    rev_alpha = math.remainder(alpha + math.pi, math.tau)
                    steer = _clamp(-math.atan2(2.0 * wb * math.sin(rev_alpha), lookahead), -max_steer, max_steer)
                    v_des = -min(1.2, 0.8 * dist)
        else:
            v_des, steer = 0.0, 0.0

        # True Ackermann inner/outer steering angles & rear differential wheel speed split
        if abs(steer) > 1e-4:
            r_turn = wb / math.tan(steer)
            min_r = 0.72 * track
            if abs(r_turn) < min_r:
                r_turn = math.copysign(min_r, r_turn)
            steer_fl = _clamp(math.atan(wb / (r_turn - half_track)), -max_steer * 1.06, max_steer * 1.06)
            steer_fr = _clamp(math.atan(wb / (r_turn + half_track)), -max_steer * 1.06, max_steer * 1.06)
            v_rl = v_des * (r_turn - half_track) / r_turn
            v_rr = v_des * (r_turn + half_track) / r_turn
        else:
            steer_fl = steer_fr = 0.0
            v_rl = v_rr = v_des

        for name, aid in self._act_ids.items():
            low = name.lower()
            lo, hi = float(self.model.actuator_ctrlrange[aid, 0]), float(self.model.actuator_ctrlrange[aid, 1])
            if "steer" in low:
                s_val = steer_fl if ("fl" in low or "left" in low) else (steer_fr if ("fr" in low or "right" in low) else steer)
                self.data.ctrl[aid] = _clamp(s_val, lo, hi) if hi > lo else s_val
            elif "drive" in low or "wheel" in low:
                v_w = v_rl if ("rl" in low or "left" in low) else (v_rr if ("rr" in low or "right" in low) else v_des)
                g_raw = float(self.model.actuator_gear[aid, 0])
                gear = g_raw if abs(g_raw) > 1e-3 else 1.0
                w_cmd = (v_w / max(0.02, r_w)) * gear
                self.data.ctrl[aid] = _clamp(w_cmd, lo, hi) if hi > lo else w_cmd

    def _step_flight(self, t: float, *, vtol: bool) -> None:
        """Real 4-rotor cascaded geometric SO(3) flight controller with ESC spin-up lag, contact landing & integral trim."""
        root = self.view.root
        g = abs(float(self.model.opt.gravity[2])) or 9.81
        dt = max(0.001, min(0.05, t - self._last_t)) if t > self._last_t else float(self.model.opt.timestep)
        pos = self.view.pos()
        vel = np.asarray(self.data.cvel[root, 3:6], dtype=float)
        ang_w = np.asarray(self.data.cvel[root, 0:3], dtype=float)
        R = self.data.xmat[root].reshape(3, 3)
        omega_b = R.T @ ang_w
        yaw = self.view.yaw()
        max_v = max(1.0, float(self.traits.locomotion.max_speed_mps or 6.0))
        max_z = max(0.5, float(self.traits.locomotion.max_climb_mps or 2.5))
        max_w = max(0.6, min(2.0, float(self.traits.locomotion.max_yaw_rate_rad_s or 1.8)))

        # Authentic quadratic aerodynamic drag relative to wind ONLY in vacuum worlds (opt.density == 0);
        # Place worlds set opt.density=1.20 so MuJoCo already applies native fluid drag via qfrc_passive (zero double-counting!).
        wind = np.asarray(self.model.opt.wind[:3], dtype=float)
        v_air = vel - wind
        sp_air = float(np.linalg.norm(v_air))
        use_manual_drag = float(self.model.opt.density) <= 0.01
        drag = (-0.5 * 1.225 * (0.035 * self._total_mass) * sp_air * v_air) if use_manual_drag else np.zeros(3, dtype=float)
        if use_manual_drag and self._flight is not FlightPhase.GROUNDED:
            self.data.xfrc_applied[root, 0:3] = drag

        cmd = self._cmd
        des_yaw: float | None = None
        if isinstance(cmd, _ImpLand):
            # Contact-based touchdown detection works at ANY elevation (rooftops, hills, loading decks, z=1.5m pads!)
            own = self._lidar_own
            in_ground_contact = False
            for ci in range(int(self.data.ncon)):
                con = self.data.contact[ci]
                b1 = int(self.model.geom_bodyid[con.geom1])
                b2 = int(self.model.geom_bodyid[con.geom2])
                if (b1 in own) != (b2 in own):
                    in_ground_contact = True
                    break
            if (in_ground_contact or pos[2] <= 0.12) and abs(float(vel[2])) < 0.08:
                self._land_contact_s += dt
            else:
                self._land_contact_s = 0.0
            if self._land_contact_s >= 0.22:
                self._land_contact_s = 0.0
                self._flight_int[:] = 0.0
                if self._flight is not FlightPhase.GROUNDED:
                    self._flight_to(FlightPhase.GROUNDED)
                self._cmd_to(_ImpHold())
                if self._motor_thrust is not None:
                    self._motor_thrust[:] = 0.0
                    for aid in self._rotor_aids:
                        self.data.ctrl[aid] = 0.0
                if self._vtol_pusher_aid is not None:
                    self.data.ctrl[self._vtol_pusher_aid] = 0.0
                return
            vx_w, vy_w, vz_w, w_des = 0.0, 0.0, -0.55, 0.0
            des_yaw = yaw
        elif isinstance(cmd, _ImpGoto):
            self._land_contact_s = 0.0
            d = cmd.target_xyz - pos
            d_xy = math.hypot(float(d[0]), float(d[1]))
            sp = min(max_v, 1.85 * d_xy)
            vx_w = (float(d[0]) / d_xy * sp) if d_xy > 0.05 else 0.0
            vy_w = (float(d[1]) / d_xy * sp) if d_xy > 0.05 else 0.0
            vz_w = _clamp(1.8 * float(d[2]), -max_z, max_z)
            if cmd.target_yaw is not None:
                des_yaw = cmd.target_yaw
            elif d_xy > 0.6:
                des_yaw = math.atan2(float(d[1]), float(d[0]))
            else:
                des_yaw = yaw
            w_des = _clamp(2.0 * math.remainder(des_yaw - yaw, math.tau), -max_w, max_w)
        elif isinstance(cmd, _ImpVel) and t <= cmd.ttl_t:
            self._land_contact_s = 0.0
            c, s = math.cos(yaw), math.sin(yaw)
            vx_b = _clamp(float(cmd.vel[0]), -max_v, max_v)
            vy_b = _clamp(float(cmd.vel[1]), -max_v, max_v)
            vx_w, vy_w = c * vx_b - s * vy_b, s * vx_b + c * vy_b
            vz_w = _clamp(float(cmd.vel[2]), -max_z, max_z)
            w_des = _clamp(float(cmd.vel[3]), -max_w, max_w)
            des_yaw = yaw + w_des * 0.25
        elif self._flight is not FlightPhase.GROUNDED:
            self._land_contact_s = 0.0
            vx_w, vy_w, vz_w, w_des = 0.0, 0.0, 0.0, 0.0
            des_yaw = yaw
        else:
            self._land_contact_s = 0.0
            self._flight_int[:] = 0.0
            # Grounded idle: smoothly spin rotors down to zero
            if self._motor_thrust is not None:
                alpha_off = dt / (0.04 + dt)
                self._motor_thrust *= (1.0 - alpha_off)
                for aid, val in zip(self._rotor_aids, self._motor_thrust):
                    self.data.ctrl[aid] = float(val)
            if self._vtol_pusher_aid is not None:
                self.data.ctrl[self._vtol_pusher_aid] = 0.0
            return

        if vtol and self._flight in (FlightPhase.HOVERING, FlightPhase.CRUISING):
            horiz_speed = math.hypot(float(vel[0]), float(vel[1]))
            want_flight = FlightPhase.CRUISING if horiz_speed > 1.2 else FlightPhase.HOVERING
            if want_flight is not self._flight:
                self._flight_to(want_flight)

        # Clamped integral velocity/altitude trim (compensates battery voltage sag & sustained headwinds!)
        if not isinstance(cmd, _ImpLand):
            self._flight_int[0] = _clamp(self._flight_int[0] + 0.55 * (vx_w - float(vel[0])) * dt, -2.8, 2.8)
            self._flight_int[1] = _clamp(self._flight_int[1] + 0.55 * (vy_w - float(vel[1])) * dt, -2.8, 2.8)
            self._flight_int[2] = _clamp(self._flight_int[2] + 1.40 * (vz_w - float(vel[2])) * dt, -4.5, 4.5)
        else:
            self._flight_int *= max(0.0, 1.0 - 2.0 * dt)

        # Outer velocity loop -> desired world acceleration (strictly bounded by realistic Skydio cruise tilt <= 20 deg!)
        a_des = np.array([
            2.4 * (vx_w - float(vel[0])) + float(self._flight_int[0]),
            2.4 * (vy_w - float(vel[1])) + float(self._flight_int[1]),
            3.6 * (vz_w - float(vel[2])) + float(self._flight_int[2]),
        ], dtype=float)
        a_des[2] = _clamp(float(a_des[2]), -0.55 * g, 0.85 * g)
        # Bound horizontal accel relative to total vertical thrust (g + a_z) so tilt NEVER exceeds 20 deg even descending!
        max_a_xy = max(0.25 * g, g + float(a_des[2])) * math.tan(math.radians(20.0))
        a_xy_mag = math.hypot(float(a_des[0]), float(a_des[1]))
        if a_xy_mag > max_a_xy > 0.0:
            a_des[0] *= max_a_xy / a_xy_mag
            a_des[1] *= max_a_xy / a_xy_mag

        # Desired thrust vector -> body +Z alignment & collective thrust projected onto ACTUAL rotor-disk normal R[:, 2]
        f_des = self._total_mass * (a_des + np.array([0.0, 0.0, g], dtype=float))
        b3_des = f_des / max(1e-6, float(np.linalg.norm(f_des)))
        t_col = _clamp(float(np.dot(f_des, R[:, 2])), 0.1 * self._total_mass * g, 2.6 * self._total_mass * g)

        # Construct desired SO(3) rotation frame R_des
        y_ref = yaw if des_yaw is None else des_yaw
        b1_c = np.array([math.cos(y_ref), math.sin(y_ref), 0.0], dtype=float)
        b2_des = np.cross(b3_des, b1_c)
        n2 = float(np.linalg.norm(b2_des))
        if n2 < 1e-4:
            b1_c = np.array([-math.sin(y_ref), math.cos(y_ref), 0.0], dtype=float)
            b2_des = np.cross(b3_des, b1_c)
            n2 = float(np.linalg.norm(b2_des))
        b2_des /= max(1e-6, n2)
        b1_des = np.cross(b2_des, b3_des)
        R_des = np.column_stack([b1_des, b2_des, b3_des])

        # Geometric SO(3) attitude error in body frame & critically damped inertia-scaled torques
        E = 0.5 * (R_des.T @ R - R.T @ R_des)
        e_R = np.array([E[2, 1], E[0, 2], E[1, 0]], dtype=float)
        I_body = np.maximum(np.asarray(self.model.body_inertia[root], dtype=float), 1e-4)
        e_wz = float(omega_b[2]) - w_des
        tau_b = np.array([
            -90.0 * I_body[0] * e_R[0] - 22.0 * I_body[0] * float(omega_b[0]),
            -90.0 * I_body[1] * e_R[1] - 22.0 * I_body[1] * float(omega_b[1]),
            -22.0 * I_body[2] * e_R[2] - 7.5 * I_body[2] * e_wz,
        ], dtype=float)

        # Actuate VTOL horizontal pusher motor when forward velocity is commanded
        if vtol and self._vtol_pusher_aid is not None:
            v_fwd_des = math.cos(yaw) * vx_w + math.sin(yaw) * vy_w
            v_fwd_now = math.cos(yaw) * float(vel[0]) + math.sin(yaw) * float(vel[1])
            p_aid = self._vtol_pusher_aid
            p_lo, p_hi = float(self.model.actuator_ctrlrange[p_aid, 0]), float(self.model.actuator_ctrlrange[p_aid, 1])
            p_cmd = _clamp(2.5 * self._total_mass * max(0.0, v_fwd_des - 0.5 * v_fwd_now), p_lo, p_hi) if p_hi > p_lo else max(0.0, v_fwd_des)
            self.data.ctrl[p_aid] = p_cmd if v_fwd_des > 0.4 else 0.0

        if self._rotor_B_pinv is not None and self._motor_thrust is not None:
            # 100% genuine multi-rotor thrust allocation through MuJoCo site actuators + 35ms ESC/prop lag!
            u_cmd = self._rotor_B_pinv @ np.array([t_col, tau_b[0], tau_b[1], tau_b[2]], dtype=float)
            u_cmd = np.clip(u_cmd, self._rotor_lo, self._rotor_hi)
            alpha_m = dt / (0.035 + dt)
            self._motor_thrust = (1.0 - alpha_m) * self._motor_thrust + alpha_m * u_cmd
            for aid, val in zip(self._rotor_aids, self._motor_thrust):
                self.data.ctrl[aid] = float(val)
            return

        # Fallback for custom L0 drones without site actuators: thrust STRICTLY along actual body +Z axis R[:, 2]!
        f_world = t_col * R[:, 2] + drag
        t_world = R @ np.clip(tau_b, -0.5 * self._total_mass, 0.5 * self._total_mass)
        self.data.xfrc_applied[root, 0:3] = f_world
        self.data.xfrc_applied[root, 3:6] = t_world

    def _step_marine(self, t: float) -> None:
        """Real propeller/rudder actuation with clipped Archimedes buoyancy & hydrodynamic drag (zero force on land)."""
        root = self.view.root
        g = abs(float(self.model.opt.gravity[2])) or 9.81
        pos = self.view.pos()
        vel = self.data.cvel[root, 3:6]
        ang = self.data.cvel[root, 0:3]
        yaw = self.view.yaw()
        c, s = math.cos(yaw), math.sin(yaw)
        vx_d, _, w_d = self._desired_planar_vel(t)

        # Clipped Archimedes buoyancy: water acts ONLY on submerged hull depth (submerged > 0)!
        submerged = max(0.0, self._water_z - float(pos[2]))
        in_water = submerged > 1e-4
        v_fwd = c * float(vel[0]) + s * float(vel[1])
        v_lat = -s * float(vel[0]) + c * float(vel[1])

        if self._boat_prop_aid is not None:
            p_aid = self._boat_prop_aid
            lo, hi = float(self.model.actuator_ctrlrange[p_aid, 0]), float(self.model.actuator_ctrlrange[p_aid, 1])
            p_raw = 6.0 * self._total_mass * (vx_d - v_fwd) if in_water else 0.0
            self.data.ctrl[p_aid] = _clamp(p_raw, lo, hi) if hi > lo else p_raw
        if self._boat_rudder_aid is not None:
            r_aid = self._boat_rudder_aid
            lo, hi = float(self.model.actuator_ctrlrange[r_aid, 0]), float(self.model.actuator_ctrlrange[r_aid, 1])
            r_raw = 1.8 * self._total_mass * (w_d - float(ang[2])) if in_water else 0.0
            self.data.ctrl[r_aid] = _clamp(r_raw, lo, hi) if hi > lo else r_raw

        if not in_water:
            return

        # Hydrostatic Archimedes buoyancy (equilibrium at 4 cm draft) + hull hydrodynamic damping only while submerged
        mg = self._total_mass * g
        fz = min(2.2 * mg, (mg / 0.04) * submerged) - 8.0 * self._total_mass * float(vel[2])
        f_drag_fwd = -0.8 * v_fwd * abs(v_fwd) - 0.6 * self._total_mass * v_fwd
        f_drag_lat = -12.0 * self._total_mass * v_lat
        f_fwd = f_drag_fwd if self._boat_prop_aid is not None else (6.0 * self._total_mass * (vx_d - v_fwd) + f_drag_fwd)
        R = self.data.xmat[root].reshape(3, 3)
        err_att = np.cross(R[:, 2], np.array([0.0, 0.0, 1.0]))
        tx = 6.0 * self._total_mass * float(err_att[0]) - 1.2 * self._total_mass * float(ang[0])
        ty = 6.0 * self._total_mass * float(err_att[1]) - 1.2 * self._total_mass * float(ang[1])
        tz = -0.8 * self._total_mass * float(ang[2]) if self._boat_rudder_aid is not None else (1.8 * self._total_mass * (w_d - float(ang[2])))
        self.data.xfrc_applied[root, :] = [c * f_fwd - s * f_drag_lat, s * f_fwd + c * f_drag_lat, fz, tx, ty, tz]

    def _apply_gripper(self, mname: str, amount: float) -> None:
        m = self._manip_traits[mname]
        grip_acts = self._grip_act_names.get(mname, ())
        for aname in grip_acts:
            aid = self._act_ids[aname]
            lo, hi = float(self.model.actuator_ctrlrange[aid, 0]), float(self.model.actuator_ctrlrange[aid, 1])
            if hi <= lo:
                continue
            if aname in m.gripper_open_ctrl and aname in m.gripper_close_ctrl:
                v0 = float(m.gripper_open_ctrl[aname])
                v1 = float(m.gripper_close_ctrl[aname])
                self.data.ctrl[aid] = _clamp(v0 + amount * (v1 - v0), lo, hi)
            elif m.gripper_close_is_low:
                self.data.ctrl[aid] = hi - amount * (hi - lo)
            else:
                self.data.ctrl[aid] = lo + amount * (hi - lo)

    def _apply_direct_joint_targets(self) -> None:
        dt = float(self.model.opt.timestep)
        slew = 2.8 * dt if self._leg_kind == "biped" else None
        # Aggregate tendon joint overrides (e.g. Stretch 3 `joint_arm_l0..l3` -> tendon actuator `arm`)
        tendon_sums: dict[str, float] = {}
        for jname, val in self._joint_targets.items():
            hit = self._tendon_joint_to_act.get(jname)
            if hit is not None:
                aname, jlist = hit
                if aname not in tendon_sums:
                    tendon_sums[aname] = sum(
                        float(self._joint_targets.get(tj, self.data.qpos[self._joint_qadr[tj]]))
                        for tj in jlist
                    )
        for aname, aid in self._act_ids.items():
            jname = self._act_joint.get(aname, "")
            if jname and jname in self._joint_targets:
                tgt: float | None = self._joint_targets[jname]
            elif aname in self._joint_targets:
                tgt = self._joint_targets[aname]
            elif aname in tendon_sums:
                tgt = tendon_sums[aname]
            else:
                tgt = None
            if tgt is None:
                self._slew_ctrl.pop(aid, None)
                continue
            lo, hi = float(self.model.actuator_ctrlrange[aid, 0]), float(self.model.actuator_ctrlrange[aid, 1])
            tgt_c = _clamp(float(tgt), lo, hi) if hi > lo else float(tgt)
            if slew is not None:
                # Integrate slew in private `_slew_ctrl` (NEVER reading back realism-mutated `data.ctrl`!)
                if aid not in self._slew_ctrl:
                    if jname and jname in self._joint_qadr and self._act_is_pos.get(aname, False):
                        self._slew_ctrl[aid] = float(self.data.qpos[self._joint_qadr[jname]])
                    else:
                        self._slew_ctrl[aid] = float(self.data.ctrl[aid])
                cur = self._slew_ctrl[aid]
                nxt = cur + _clamp(tgt_c - cur, -slew, slew)
                self._slew_ctrl[aid] = nxt
                self.data.ctrl[aid] = nxt
            else:
                self.data.ctrl[aid] = tgt_c

    def _step_manipulators(self) -> None:
        self._ik_tick += 1
        # 1. Per-arm gripper targets (unless explicitly overridden via set_joints)
        for mname in self._manip_order:
            amt = self._grip_amount.get(mname, 0.0)
            grip_acts = self._grip_act_names.get(mname, ())
            overridden = any(
                (a in self._joint_targets) or (self._act_joint.get(a, "") in self._joint_targets)
                for a in grip_acts
            )
            if not overridden:
                self._apply_gripper(mname, amt)

        # 2. Direct joint / actuator targets (works alongside per-arm IK on other arms!)
        if self._joint_targets:
            self._apply_direct_joint_targets()

        # 3. Per-arm cached damped least-squares Jacobian IK (eliminates 500 Hz redundant re-solves!)
        biped_walking = self._leg_kind == "biped" and self._biped_sw_start is not None
        for mname, target in list(self._ee_targets.items()):
            # During humanoid walking, clamp distant world-frame hand targets into torso reach so IK cannot yank G1 over!
            eff_target = target
            if biped_walking:
                root_pos = self.data.xpos[self.view.root]
                R_root = self.data.xmat[self.view.root].reshape(3, 3)
                rel = R_root.T @ (target - root_pos)
                rel_c = np.array([
                    _clamp(float(rel[0]), 0.10, 0.42),
                    _clamp(float(rel[1]), -0.38, 0.38),
                    _clamp(float(rel[2]), -0.05, 0.35),
                ], dtype=float)
                eff_target = root_pos + R_root @ rel_c

            dirty = mname in self._ik_dirty
            cached = self._ik_cached_ctrl.get(mname)
            if not dirty and cached is not None:
                # Re-solve at 50 Hz (every 10 ticks) on mobile robots, or 5 Hz only if error remains >1.5 cm on fixed-base arms
                need_refresh = (not self.fixed and (self._ik_tick % 10 == 0))
                if self.fixed and (self._ik_tick % 100 == 0):
                    ee_now = self.hand_pos(mname)
                    if ee_now is not None and float(np.linalg.norm(eff_target - ee_now)) > 0.015:
                        need_refresh = True
                if not need_refresh:
                    for aid, val in cached:
                        self.data.ctrl[aid] = val
                    continue

            self._ik_dirty.discard(mname)
            self._solve_arm_ik(mname, eff_target)

    def _solve_arm_ik(self, mname: str, target: np.ndarray) -> None:
        act_entries = self._ik_act_entries.get(mname)
        scratch = self._ik_scratch
        jacp = self._ik_jacp
        if not act_entries or scratch is None or jacp is None:
            return

        sid = self._ee_site_ids.get(mname)
        bid = self._ee_body_ids.get(mname)
        app_loc = self._ee_approach_local.get(mname)
        custom_app = self._ee_approach_targets.get(mname)
        if custom_app is not None:
            use_orient = (app_loc is not None and bid is not None and len(act_entries) >= 6 and float(np.linalg.norm(custom_app)) > 0.5)
            des_dir = custom_app
        elif self._leg_kind == "biped":
            # Humanoid arms reach naturally without forcing straight-down tabletop grip orientation
            use_orient = False
            des_dir = np.array([0.0, 0.0, -1.0], dtype=float)
        else:
            use_orient = (app_loc is not None and bid is not None and len(act_entries) >= 6)
            des_dir = np.array([0.0, 0.0, -1.0], dtype=float)

        jacr = self._ik_jacr if use_orient else None
        scratch.qpos[:] = self.data.qpos
        lam = 0.05
        n_act = len(act_entries)
        I6 = (lam * lam) * np.eye(6)
        I3 = (lam * lam) * np.eye(3)

        def _run_iters(n_iter: int, orient_active: bool, w_rot: float) -> float:
            last_err = 999.0
            for _ in range(n_iter):
                mujoco.mj_kinematics(self.model, scratch)
                mujoco.mj_comPos(self.model, scratch)
                p_ee = scratch.site_xpos[sid] if sid is not None else scratch.xpos[bid]
                e_p = target - p_ee
                last_err = float(np.linalg.norm(e_p))
                if orient_active and bid is not None and app_loc is not None:
                    cur_dir = scratch.xmat[bid].reshape(3, 3) @ app_loc
                    e_r = np.cross(cur_dir, des_dir)
                    if float(np.dot(cur_dir, des_dir)) < -0.5:
                        e_r = np.array([0.0, 0.6, 0.0], dtype=float)
                    if last_err < 0.003 and float(np.linalg.norm(e_r)) < 0.06:
                        break
                elif last_err < 0.004:
                    break

                if sid is not None:
                    mujoco.mj_jacSite(self.model, scratch, jacp, jacr if orient_active else None, sid)
                else:
                    mujoco.mj_jacBody(self.model, scratch, jacp, jacr if orient_active else None, bid)

                if orient_active and jacr is not None:
                    J = np.zeros((6, n_act), dtype=float)
                    for col, (_, _, pairs) in enumerate(act_entries):
                        for _, dadr, _, w in pairs:
                            J[:3, col] += w * jacp[:, dadr]
                            J[3:, col] += (w * w_rot) * jacr[:, dadr]
                    e_vec = np.concatenate([
                        np.clip(e_p, -0.08, 0.08),
                        w_rot * np.clip(e_r, -0.35, 0.35),
                    ])
                    dq = J.T @ np.linalg.solve(J @ J.T + I6, e_vec)
                else:
                    J = np.zeros((3, n_act), dtype=float)
                    for col, (_, _, pairs) in enumerate(act_entries):
                        for _, dadr, _, w in pairs:
                            J[:, col] += w * jacp[:, dadr]
                    dq = J.T @ np.linalg.solve(J @ J.T + I3, np.clip(e_p, -0.08, 0.08))

                for col, (_, aid, pairs) in enumerate(act_entries):
                    if len(pairs) == 1:
                        jid, _, qadr, _ = pairs[0]
                        q_next = float(scratch.qpos[qadr]) + float(dq[col])
                        if self.model.jnt_limited[jid]:
                            lo, hi = float(self.model.jnt_range[jid, 0]), float(self.model.jnt_range[jid, 1])
                            q_next = _clamp(q_next, lo, hi)
                        elif self.model.actuator_ctrllimited[aid] and self._act_is_pos.get(act_entries[col][0], False):
                            lo, hi = float(self.model.actuator_ctrlrange[aid, 0]), float(self.model.actuator_ctrlrange[aid, 1])
                            q_next = _clamp(q_next, lo, hi)
                        scratch.qpos[qadr] = q_next
                    else:
                        cur_sum = sum(float(scratch.qpos[qadr]) for _, _, qadr, _ in pairs)
                        nxt_sum = cur_sum + float(dq[col])
                        if self.model.actuator_ctrllimited[aid]:
                            lo, hi = float(self.model.actuator_ctrlrange[aid, 0]), float(self.model.actuator_ctrlrange[aid, 1])
                            nxt_sum = _clamp(nxt_sum, lo, hi)
                        share = nxt_sum / len(pairs)
                        for _, _, qadr, _ in pairs:
                            scratch.qpos[qadr] = share
            return last_err

        err = _run_iters(14, use_orient, 0.18)
        # If default downward tabletop orientation blocked reachability (e.g. horizontal drawer handle), relax orientation!
        if use_orient and custom_app is None and err > 0.025:
            _run_iters(10, False, 0.0)

        cached_out: list[tuple[int, float]] = []
        for aname, aid, pairs in act_entries:
            if len(pairs) == 1:
                _, dadr, qadr, _ = pairs[0]
                q_des = float(scratch.qpos[qadr])
                if self._act_is_pos.get(aname, True):
                    g_raw = float(self.model.actuator_gear[aid, 0])
                    gear = g_raw if abs(g_raw) > 1e-3 else 1.0
                    val = q_des / gear if abs(gear - 1.0) > 1e-3 else q_des
                else:
                    val = 45.0 * (q_des - float(self.data.qpos[qadr])) - 3.5 * float(self.data.qvel[dadr])
            else:
                val = float(sum(float(scratch.qpos[qadr]) for _, _, qadr, _ in pairs))
            if self.model.actuator_ctrllimited[aid]:
                lo, hi = float(self.model.actuator_ctrlrange[aid, 0]), float(self.model.actuator_ctrlrange[aid, 1])
                if hi > lo:
                    val = _clamp(val, lo, hi)
            self.data.ctrl[aid] = val
            cached_out.append((aid, val))
        self._ik_cached_ctrl[mname] = cached_out

    # ---------------------------------------------------------------- observe
    def observe(self) -> dict:
        pos = self.view.pos()
        yaw = self.view.yaw()
        joints_pos = {name: round(float(self.data.qpos[adr]), 5) for name, adr in self._joint_qadr.items()}
        joints_vel = {name: round(float(self.data.qvel[adr]), 5) for name, adr in self._joint_dadr.items()}
        vel = self.view.lin_vel()
        ang = self.view.ang_vel()
        obs: dict[str, Any] = {
            "pose": np.array([float(pos[0]), float(pos[1]), float(pos[2]), float(yaw)]),
            "velocity": [round(float(v), 5) for v in vel],
            "angular_velocity": [round(float(v), 5) for v in ang],
            "active": self._mode_name,
            "arrived": bool(
                isinstance(self._cmd, _ImpGoto)
                and float(np.linalg.norm(self._cmd.target_xyz[:2] - pos[:2])) < 0.25
            ),
            "joints": joints_pos,
            "joint_vel": joints_vel,
        }
        if self._encoders:
            # Cumulative wheel travel survives missed samples. Slip is already in the contact physics.
            def travel(values):
                left, right = (self._wheel_radius * sum(values[k] for k in side) / len(side) for side in self._encoders)
                return (left + right) / 2, (right - left) / self._track_m

            obs["encoders"] = {"travel": travel(joints_pos), "rate": travel(joints_vel)}
        hp = self.hand_pos()
        if hp is not None:
            obs["hand"] = [round(float(v), 5) for v in hp]
        if len(self._manip_order) >= 2:
            hands: dict[str, list[float]] = {}
            for mname in self._manip_order:
                h = self.hand_pos(mname)
                if h is not None:
                    hands[mname] = [round(float(v), 5) for v in h]
            if hands:
                obs["hands"] = hands
        if self.traits.locomotion.kind == "vtol":
            obs["flight_mode"] = self._vtol_mode
        obs.update(copy.deepcopy({k: s.value for k, s in self.samples.items() if k != "lidar"}))
        # The same sampled ranges and angular convention as the ROS LaserScan.
        if (scan := self.samples.get("lidar")) is not None:
            ranges, _, _ = scan.value
            obs["scan"] = {"t": scan.t, "first_deg": 0., "step_deg": 360. / len(ranges), "clockwise": False,
                           "mm": [round(r * 1000) if math.isfinite(r) else 0 for r in ranges]}
        return obs
