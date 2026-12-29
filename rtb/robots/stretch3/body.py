"""The Stretch 3's body: MuJoCo Menagerie's `hello_robot_stretch_3`, every joint moved by a motor RTB models in place of
the model's position controllers. What `spec` changes in it:
- The lift and arm weigh what they weigh: the model floats them (`gravcomp`).
- The arm, lift and wheels are driven by forces from the stepper boards, with `ROTOR` (a NEMA 23's) and `FRICTION`
  assumed. The wheels are `stretch_body`'s 0.1016 m, and crowned: a flat tread's two edges fight each other in a turn.
- The head, wrist and gripper are DYNAMIXEL servos (`SERVOS`). Hello Robot says the head has an XL430-W250 and an
  XC430-W240, not which is which: the tilt is assumed the XC430's.
- The gripper's servo winds two bowed springs, so a spring (`GRIP`) is between its shaft and the fingers. It is as stiff
  as makes Hello Robot's homing (a PWM of 400 until it stalls) stall where `stretch_body` then says -100 %, at 14 N.
- The lift's height, the cameras' places and turns, and `HAND_KG` are Hello Robot's own URDF's (stretch_urdf's SE3).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco

from rtb.kits import xservo
from rtb.kits.xl330 import STIFF_SOLIMP_FRICTION, STIFF_SOLREF_FRICTION, joint_setup
from rtb.kits.xseries import XC430W240, XL430W250Full, XM430W350, XM540W270, Firmware

from .stepper import MOTOR, STEP_S

MODEL = "hello_robot_stretch_3"
WHEEL_R = 0.0508  # half of stretch_body's wheel_diameter_m
HEAD_CAMERA, GRIPPER_CAMERA = "d435i_camera_rgb", "d405_rgb"
ROTOR = {"arm": 3.0e-5, "lift": 4.8e-5, "left_wheel": 3.0e-5, "right_wheel": 3.0e-5}  # kg·m²
FRICTION = {"arm": 12.0, "lift": 15.0, "left_wheel": 0.3, "right_wheel": 0.3}  # N, and N·m at a wheel
WHEEL_DAMPING = 0.02  # N·m·s/rad
STOP = [2.0 * STEP_S, 1.0]  # the lift's and arm's ends are hard: homing takes its zero while it pushes on one
ARM_JOINTS = tuple(f"joint_arm_l{i}" for i in range(4))  # four sliding tubes, which the chain moves alike
JOINTS = {"lift": "joint_lift", "left_wheel": "joint_left_wheel", "right_wheel": "joint_right_wheel"}


@dataclass(frozen=True)
class Servo:
    """`gear` is the servo's turns for one of the joint's, `polarity` which way it counts, `zero` the count at the
    joint's zero, and `range` the counts at its stops."""

    chain: str
    id: int
    model: type[Firmware]
    joint: str
    gear: float
    polarity: int
    zero: int
    range: tuple[int, int]
    armature: float  # kg·m² at the joint: the rotor's through the gears (assumed)

    @property
    def ratio(self) -> float:
        return self.gear * self.polarity

    def angle(self, count: float) -> float:
        return self.polarity * (count - self.zero) * 2.0 * math.pi / 4096.0 / self.gear

    def travel(self) -> tuple[float, float]:
        a, b = (self.angle(t) for t in self.range)
        return min(a, b), max(a, b)


SERVOS = {
    "head_pan": Servo("head", 11, XL430W250Full, "joint_head_pan", 1.0, -1, 1250, (0, 3827), 0.007),
    "head_tilt": Servo("head", 12, XC430W240, "joint_head_tilt", 1.0, -1, 2048, (1775, 3150), 0.005),
    "wrist_yaw": Servo("wrist", 13, XC430W240, "joint_wrist_yaw", 2.4, -1, 7136, (0, 9340), 0.03),
    "stretch_gripper": Servo("wrist", 14, XL430W250Full, "joint_gripper_servo", 1.0, 1, 3279, (0, 9102), 0.007),
    "wrist_pitch": Servo("wrist", 15, XM540W270, "joint_wrist_pitch", 1.0, -1, 1024, (730, 2048), 0.02),
    "wrist_roll": Servo("wrist", 16, XM430W350, "joint_wrist_roll", 1.0, 1, 2048, (150, 3950), 0.012),
}

# `stretch_body`'s percent is 3,279 counts to the hundred: the pads just touch at 0 and are 9 cm apart at 70
_PER_PERCENT = 32.79 * 2.0 * math.pi / 4096.0  # the servo's rad
FINGER_SHUT, FINGER_90MM = -0.094, 0.159  # the model's finger angle with its pads touching, and 9 cm apart (measured in it)
FINGER_PER_RAD = (FINGER_90MM - FINGER_SHUT) / (70.0 * _PER_PERCENT)
SLIDE = 10.0  # the model's finger angle to its slide's metres
HAND_KG = {"link_d405": 0.072, "link_gripper_finger_left": 0.048, "link_gripper_finger_right": 0.048}
FINGER_RANGE = (-0.2, 0.6)  # rad: past shut, and the maker's URDF's limit
HOMING_NM = 0.37  # what an XL430 gives at a PWM of 400 and no speed, its gears' loss taken (xservo.py's figures)
# A a count of the wrist pitch's position loop, in Goal PWM's unit (inferred: ROBOTIS states none). In the current
# register's 2.69 mA the joint would stop 0.05 rad short, over the 0.03 Hello Robot's driver allows
PITCH_LOOP_A = 12.0 / xservo.MOTORS[XM540W270].ohm / xservo.FULL_DUTY
GRIP = HOMING_NM / (100.0 * _PER_PERCENT)  # N·m a rad of the servo's past the fingers

# stowed (stretch_body's `robot.stow`): metres, radians, and the gripper's percent
STOWED = {"arm": 0.0, "lift": 0.3, "head_pan": 0.0, "head_tilt": 0.0, "wrist_yaw": 3.0, "wrist_pitch": -0.62, "wrist_roll": 0.0,
          "stretch_gripper": 0.0}


def finger(servo_rad: float) -> float:
    """The model's finger angle where the spring is at rest, for the gripper's servo at an angle from its zero."""
    return FINGER_SHUT + FINGER_PER_RAD * servo_rad


def spec() -> mujoco.MjSpec:
    from rtb.mujoco.assets import menagerie_spec

    s = menagerie_spec(MODEL, "stretch")
    s.option.timestep = STEP_S
    for a in list(s.actuators):
        s.delete(a)
    for key in list(s.keys):
        s.delete(key)
    for body in s.bodies:
        body.gravcomp = 0.0
    for name, kg in HAND_KG.items():
        meshes = s.body(name).geoms
        was = sum(g.mass for g in meshes)
        for g in meshes:
            g.mass *= kg / was
    s.delete(s.joint("joint_head_nav_cam"))
    s.body("link_lift").pos[2] -= 0.005
    s.camera(HEAD_CAMERA).quat = [0.5, 0.5, -0.5, -0.5]
    s.camera(GRIPPER_CAMERA).pos = [0.0089, 0.0005, -0.0038]
    _drives(s)
    _gripper(s)
    for name, servo in SERVOS.items():
        joint = s.joint(servo.joint)
        joint.stiffness = [0.0] * 3
        joint.limited, joint.range = mujoco.mjtLimited.mjLIMITED_TRUE, list(servo.travel())
        joint_setup(joint, servo.armature)
        _motor(s, name, servo.joint)
    s.body("link_arm_l0").add_site(name="wrist_accel", pos=[0.0, 0.0, 0.0])
    s.add_sensor(name="wrist_accel", type=mujoco.mjtSensor.mjSENS_ACCELEROMETER, objtype=mujoco.mjtObj.mjOBJ_SITE,
                 objname="wrist_accel")
    s.body("laser").add_site(name="laser", pos=[0.0, 0.0, 0.0])
    return s


def _motor(s: mujoco.MjSpec, name: str, target: str, kind=mujoco.mjtTrn.mjTRN_JOINT) -> None:
    s.add_actuator(name=name, target=target, trntype=kind, ctrllimited=mujoco.mjtLimited.mjLIMITED_FALSE)


def _rubs(joint: mujoco.MjsJoint, friction: float) -> None:
    joint.frictionloss = friction
    joint.solref_friction, joint.solimp_friction = list(STIFF_SOLREF_FRICTION), list(STIFF_SOLIMP_FRICTION)


def _drives(s: mujoco.MjSpec) -> None:
    for name, target in JOINTS.items():
        joint = s.joint(target)
        joint.stiffness, joint.armature = [0.0] * 3, ROTOR[name] / MOTOR[name].ratio ** 2
        _rubs(joint, FRICTION[name])
        joint.solref_limit = STOP
        if name != "lift":
            joint.damping = [WHEEL_DAMPING, 0.0, 0.0]
            for g in joint.parent.geoms:
                if g.type == mujoco.mjtGeom.mjGEOM_CYLINDER:
                    g.type, g.size = mujoco.mjtGeom.mjGEOM_ELLIPSOID, [WHEEL_R, WHEEL_R, g.size[1]]
        _motor(s, name, target)
    for name in ARM_JOINTS:  # each tube moves a quarter of the reach, which the chain's force and the rotor act on
        joint = s.joint(name)
        joint.stiffness, joint.armature = [0.0] * 3, len(ARM_JOINTS) * ROTOR["arm"] / MOTOR["arm"].ratio ** 2
        _rubs(joint, FRICTION["arm"])
        joint.solref_limit = STOP
    _motor(s, "arm", "extend", mujoco.mjtTrn.mjTRN_TENDON)


def _gripper(s: mujoco.MjSpec) -> None:
    hand = s.body("link_SG3_gripper_body")
    shaft = hand.add_body(name="gripper_servo", pos=[0.0, 0.0, 0.0], mass=1e-3, inertia=[1e-6] * 3,
                          explicitinertial=True)
    shaft.add_joint(name="joint_gripper_servo", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0.0, 0.0, 1.0])
    slide = s.joint("joint_gripper_slide")
    slide.range = [x / SLIDE for x in FINGER_RANGE]
    slide.armature = 0.05
    for side in ("left", "right"):
        joint = s.joint(f"joint_gripper_finger_{side}_open")
        joint.stiffness, joint.range = [0.0] * 3, [FINGER_RANGE[0] - 0.05, FINGER_RANGE[1] + 0.05]
    per = FINGER_PER_RAD / SLIDE  # the slide's metres a rad of the servo's
    at_rest = FINGER_SHUT / SLIDE
    spring = s.add_tendon(name="gripper_spring", stiffness=[GRIP / per ** 2, 0.0, 0.0], damping=[2.0 / per ** 2 * 1e-3, 0.0, 0.0],
                          springlength=[at_rest, at_rest])
    spring.wrap_joint("joint_gripper_slide", 1.0)
    spring.wrap_joint("joint_gripper_servo", -per)
