"""ALOHA's two arms: Google DeepMind's ALOHA 2 from MuJoCo's Menagerie, with the inertias its authors identified on a
real one, its joints turned by servos (`Followers`) in place of the model's position actuators.

`FOLLOWER` is Trossen's ViperX 300 S as Interbotix's `aloha_vx300s.yaml` sets it. The shoulder and the elbow have two
servos each: the second takes the first's commands by its Secondary ID, and its horn is `OFF_COUNTS` off, which the
driver measures. `LEADER` is the arms a person would steer by. They have no body here: their servos answer and hold
still, since ALOHA's programs look for all four. ALOHA asks them for current control, so they are assumed XM430-W350s.

Assumed, with nothing published: `ARMATURE`, `OFF_COUNTS`, and a supply that holds 12 V.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, field

import mujoco
import numpy as np

from rtb.kits import xservo
from rtb.kits.xseries import REVERSE, Firmware, XM430W350, XM540W270
from rtb.kits.xl330 import joint_setup
from rtb.kits.xservo import COUNTS_PER_RAD, XServo
from rtb.mujoco.assets import menagerie_spec

SIDES = ("left", "right")
JOINTS = ("waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate")
FINGER = "left_finger"  # the gripper's servo drives it, and the model ties the right finger to it
ROOT = "table"
LENS = "lens"  # cam_high's body: x along its axis, z up in its picture
VOLTS = 12.0
CENTRE = 2048  # an encoder's middle: a joint's zero
# The gripper's linkage as a line between two ends: ALOHA's constants.py's angles at the servo (rad), and the model's
# fingers where they meet and at the 37 mm each that a real one opens to
# fingers shut and open, which a real one's 37 mm each match
GRIP_SHUT, GRIP_OPEN = 0.6197, 1.6214
FINGER_SHUT, FINGER_OPEN = 0.0083, 0.037  # m a finger
GRIP_RATIO = (GRIP_OPEN - GRIP_SHUT) / (FINGER_OPEN - FINGER_SHUT)  # rad a metre
GRIP_ZERO = CENTRE + (GRIP_SHUT - GRIP_RATIO * FINGER_SHUT) * COUNTS_PER_RAD

HOME = (0.0, -0.96, 1.16, 0.0, -0.3, 0.0)  # START_ARM_POSE
SLEEP = (0.0, -1.85, 1.6, 0.0, -1.86, 0.0)  # `sleep_positions`, as far as the joints go
LEADER_SLEEP = (0.0, -1.88, 1.6, 0.0, -1.6, 0.0, 0.0)  # aloha_wx250s.yaml's, the gripper's last

ARMATURE = {"waist": 0.14, "wrist_angle": 0.14, "wrist_rotate": 0.045}  # kg·m² at the horn, where the model has none
OFF_COUNTS = 20
LIMP_S = 2.0

COMMON = dict(BAUD_RATE=3, RETURN_DELAY_TIME=0, VELOCITY_LIMIT=131, SECONDARY_ID=255)


@dataclass(frozen=True)
class Horn:
    """How it is mounted is `XServo`'s `ratio` and `zero`."""

    id: int
    model: type[Firmware]
    joint: str
    ratio: float = 1.0
    zero: float = CENTRE
    settings: dict = field(default_factory=dict)

    def servo(self, mem=None) -> Firmware:
        """Over a register file, or over its own memory."""
        return self.model(self.id, mem=mem, **{**COMMON, **self.settings})


_SHOULDER, _ELBOW = (dict(MIN_POSITION_LIMIT=lo, MAX_POSITION_LIMIT=hi) for lo, hi in ((841, 2867), (898, 3094)))
FOLLOWER = (
    Horn(1, XM540W270, "waist"),
    Horn(2, XM540W270, "shoulder", -1.0, settings=dict(_SHOULDER, DRIVE_MODE=REVERSE)),
    Horn(3, XM540W270, "shoulder", settings=dict(_SHOULDER, SECONDARY_ID=2)),
    Horn(4, XM540W270, "elbow", -1.0, settings=dict(_ELBOW, DRIVE_MODE=REVERSE)),
    Horn(5, XM540W270, "elbow", settings=dict(_ELBOW, SECONDARY_ID=4)),
    Horn(6, XM540W270, "forearm_roll"),
    Horn(7, XM540W270, "wrist_angle", -1.0, settings=dict(DRIVE_MODE=REVERSE, MIN_POSITION_LIMIT=830, MAX_POSITION_LIMIT=3504)),
    Horn(8, XM430W350, "wrist_rotate"),
    Horn(9, XM430W350, FINGER, GRIP_RATIO, GRIP_ZERO, settings=dict(CURRENT_LIMIT=200)),
)
_LEADER = {2: dict(MIN_POSITION_LIMIT=819, MAX_POSITION_LIMIT=3345), 4: dict(MIN_POSITION_LIMIT=648, MAX_POSITION_LIMIT=3094)}
LEADER = tuple(Horn(i, XM430W350, joint, settings=settings) for i, joint, settings in (
    (1, "waist", {}), (2, "shoulder", _LEADER[2]), (3, "shoulder", dict(_LEADER[2], DRIVE_MODE=REVERSE, SECONDARY_ID=2)),
    (4, "elbow", _LEADER[4]), (5, "elbow", dict(_LEADER[4], DRIVE_MODE=REVERSE, SECONDARY_ID=4)), (6, "forearm_roll", {}),
    (7, "wrist_angle", dict(DRIVE_MODE=REVERSE, MIN_POSITION_LIMIT=910, MAX_POSITION_LIMIT=3447)), (8, "wrist_rotate", {}),
    (9, "gripper", {})))
MASTERS = tuple(h for h in FOLLOWER if h.settings.get("SECONDARY_ID", 255) == 255)  # one a joint, in the driver's order


def register_file(arm: str, servo_id: int) -> str:
    """`arm` is `follower_left`, `leader_right` and so on."""
    return f"{arm}/{servo_id}"


def body() -> mujoco.MjSpec:
    spec = menagerie_spec("aloha", "aloha")
    for key in list(spec.keys):
        spec.delete(key)
    for joint in spec.joints:
        name = joint.name.rpartition("/")[2]
        if name in JOINTS or name == FINGER:
            joint_setup(joint, ARMATURE.get(name, joint.armature))
        else:
            joint.damping = [0.0, 0.0, 0.0]  # the right finger's: the linkage's friction is the servo's
    for a in spec.actuators:
        a.gaintype, a.biastype = mujoco.mjtGain.mjGAIN_FIXED, mujoco.mjtBias.mjBIAS_NONE
        a.gainprm, a.biasprm = [1.0] + [0.0] * 9, [0.0] * 10
        a.inheritrange, a.ctrllimited, a.forcelimited = 0.0, mujoco.mjtLimited.mjLIMITED_FALSE, mujoco.mjtLimited.mjLIMITED_FALSE
    for side in SIDES:
        spec.camera(f"wrist_cam_{side}").name = f"cam_{side}_wrist"
    table = spec.worldbody.add_body(name=ROOT)
    # where the model's scene.xml has overhead_cam and worms_eye_cam
    table.add_body(name=LENS, pos=[0.0, -0.303794, 1.02524], quat=_lens([0.976332, 0.216277, 0.0, 0.0]))
    table.add_camera(name="cam_low", pos=[0.0, -0.377167, 0.0316055], quat=[0.672659, 0.739953, 0.0, 0.0])
    return spec


def _lens(camera_quat) -> list[float]:
    """The turn of a body whose x looks where a MuJoCo camera's -z does, its z the camera's y."""
    axes, out = np.zeros(4), np.zeros(4)
    mujoco.mju_mat2Quat(axes, np.array([0.0, -1.0, 0.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0]))
    mujoco.mju_mulQuat(out, np.array(camera_quat) / np.linalg.norm(camera_quat), axes)
    return out.tolist()


class Followers:
    """`registers(name)` gives each servo's register file, or None for memory of its own. `step_s` is how often `step`
    is called, every step of the world by default."""

    def __init__(self, model, data, prefix: str, registers, rng: np.random.Generator, step_s: float | None = None):
        self.model, self.data = model, data
        self.volts = VOLTS
        self.servos: dict[tuple[str, int], Firmware] = {}
        self.right_fingers = [int(model.joint(f"{prefix}{side}/right_finger").qposadr[0]) for side in SIDES]
        self.joints = []  # each joint: its angle's and speed's places, its motor, and (servo, loops) of each servo on it
        dt = step_s or float(model.opt.timestep)
        for side in SIDES:
            for master in MASTERS:
                joint = model.joint(f"{prefix}{side}/{master.joint}")
                actuator = model.actuator(f"{prefix}{side}/{'gripper' if master.joint == FINGER else master.joint}").id
                turned = []
                for horn in (h for h in FOLLOWER if h.joint == master.joint):
                    off = int(rng.integers(-OFF_COUNTS, OFF_COUNTS + 1)) if horn is not master else 0
                    servo = horn.servo(registers(register_file(f"follower_{side}", horn.id)))
                    self.servos[side, horn.id] = servo
                    turned.append((servo, XServo(horn.model, dt, horn.ratio, horn.zero + off)))
                self.joints.append((int(joint.qposadr[0]), int(joint.dofadr[0]), actuator, turned))

    def step(self) -> None:
        """Before a physics step: each joint read into its servos' registers, and what they ask of it on its motor."""
        q, v = self.data.qpos, self.data.qvel
        for at, dof, actuator, turned in self.joints:
            angle, speed = float(q[at]), float(v[dof])
            xservo.apply(self.model, self.data, actuator, dof,
                         *[loops.step(servo, angle, speed, self.volts) for servo, loops in turned])

    def place(self, pose, finger: float) -> None:
        """The fingers are `finger` metres open."""
        for i, (at, *_) in enumerate(self.joints):
            self.data.qpos[at] = (*pose, finger)[i % len(MASTERS)]
        self.data.qpos[self.right_fingers] = finger

    def present(self, side: str) -> list[float]:
        """The seven joints as Interbotix's driver reads them (rad), the gripper's its servo's."""
        return [(self.servos[side, h.id].present_position - CENTRE) / COUNTS_PER_RAD for h in MASTERS]


@functools.cache
def limp() -> tuple[tuple[float, ...], float]:
    """The six joints and the fingers of an arm in its sleep pose, once it has settled with its torque off."""
    model = body().compile()
    data = mujoco.MjData(model)
    arms = Followers(model, data, "", lambda name: None, np.random.default_rng(0))
    arms.place(SLEEP, FINGER_SHUT)
    for _ in range(round(LIMP_S / model.opt.timestep)):
        arms.step()
        mujoco.mj_step(model, data)
    at = [float(data.qpos[a]) for a, *_ in arms.joints[:len(MASTERS)]]
    return tuple(at[:6]), at[6]


def leader(registers) -> list[Firmware]:
    """A leader arm's nine servos, still in its sleep pose on a powered bus."""
    out = []
    for horn in LEADER:
        servo = horn.servo(registers(horn.id))
        angle = LEADER_SLEEP[(*JOINTS, "gripper").index(horn.joint)]
        servo.set("ENCODER", CENTRE + servo.sign * round(angle * COUNTS_PER_RAD))
        servo.supply(round(VOLTS * 10))
        servo.set("PRESENT_TEMPERATURE", xservo.TEMPERATURE_C)
        out.append(servo)
    return out
