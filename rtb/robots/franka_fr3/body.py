"""The Franka Research 3's body (arm v2.1) with the Franka Hand and two RealSense D435s, from Franka's own description
(third_party/franka, whose README has the pins): `fr3v2_1.urdf`, and the hand's xacro and inertials. An actuator's force
is a torque, and a spring and a damper, which the controller sets each millisecond (`bus`). The pads' grip and the
cameras' places and mount are RTB's."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from rtb.mujoco.assets import THIRD_PARTY

FOLDER = THIRD_PARTY / "franka"
URDF = FOLDER / "fr3v2_1.urdf"
PREFIX = "fr3v2_1_"  # of Franka's names in its URDF; the robot's own have none, as its controller serves them
STEP_S = 0.001
JOINTS = tuple(f"joint{i}" for i in range(1, 8))
FINGERS = ("finger_joint1", "finger_joint2")
FINGER_OPEN_M = 0.04
ACCELEROMETERS = tuple(f"link{i}_accelerometer_{at}" for at in ("top", "bottom") for i in range(6))
START = np.array([0.0, -math.pi / 4, 0.0, -3 * math.pi / 4, 0.0, math.pi / 2, math.pi / 4])  # libfranka's examples' first pose

# ---------------------------------------------------------------- the hand (franka_hand.xacro and its inertials.yaml)
FLANGE_TO_HAND_YAW = -math.pi / 4
HAND = dict(mass=0.6544, ipos=[-0.0000376, 0.0119128, 0.0207260], fullinertia=[0.00186, 0.00030, 0.00174, 0.0, 0.0, -0.00002])
FINGER = dict(mass=0.0291, ipos=[0.0, 0.0152850, 0.0219675], fullinertia=[8.49e-6, 8.53e-6, 1.77e-6, 0.0, 0.0, -1.06e-6])
FINGER_Z, TCP_Z = 0.0584, 0.1034
FINGER_BOXES = {  # each finger's: centre, whole size, turn about x
    "mount": ((0.0, 18.5e-3, 11e-3), (22e-3, 15e-3, 20e-3), 0.0),
    "carriage": ((0.0, 6.8e-3, 2.2e-3), (22e-3, 8.8e-3, 3.8e-3), 0.0),
    "slope": ((0.0, 15.9e-3, 28.35e-3), (17.5e-3, 7e-3, 23.5e-3), math.pi / 6),
    "pad": ((0.0, 7.58e-3, 45.25e-3), (17.5e-3, 15.2e-3, 18.5e-3), 0.0),
}
FINGER_DAMPING = 0.3
FINGER_ARMATURE = 0.15  # kg, of both fingers' motor through its belt (estimated: Franka gives none)

# ---------------------------------------------------------------- the cameras (their places are RTB's)
CAMERA_BOX = (0.0125, 0.045, 0.0125)  # its housing's half sizes, x the way it looks
CAMERA_KG = 0.072
WRIST_POS, WRIST_TILT = (0.085, 0.0, -0.02), math.radians(17.0)  # in the hand's frame, leaning in to the fingertips
FRONT_POS, FRONT_YAW, FRONT_PITCH = (0.10, -0.65, 0.75), math.radians(66.0), math.radians(-42.0)  # in the base's frame

# (contype, conaffinity): the arm meets the world and its things, and its own hand. No link meets another
ARM_BITS, HAND_BITS = (8, 1), (1, 1 | 8)
_COLOURS = {  # by eye from Franka's own diffuse colours: rgba, roughness, metalness
    "white": ((0.88, 0.88, 0.87, 1.0), 0.32, 0.0), "dark": ((0.055, 0.065, 0.07, 1.0), 0.45, 0.0),
    "metal": ((0.70, 0.71, 0.72, 1.0), 0.30, 0.85), "red": ((0.75, 0.05, 0.03, 1.0), 0.4, 0.0),
    "light": ((0.80, 0.86, 0.88, 1.0), 0.25, 0.0),
}


def _floats(text: str | None) -> list[float]:
    return [float(v) for v in (text or "0 0 0").split()]


def _quat(rpy) -> np.ndarray:
    """A URDF's rpy (about the fixed x, then y, then z) as MuJoCo's quaternion."""
    q = np.empty(4)
    mujoco.mju_euler2Quat(q, np.array(rpy, dtype=float), "XYZ")
    return q


def _axes(forward, up) -> np.ndarray:
    """The quaternion of a camera's frame, x the way it looks and z its picture's up."""
    q = np.empty(4)
    mujoco.mju_mat2Quat(q, np.column_stack([forward, np.cross(up, forward), up]).ravel())
    return q


def _looks(spec: mujoco.MjSpec, body, name: str) -> None:
    for file in sorted((FOLDER / "visual").glob(f"{name}_*.obj")):
        mesh = file.stem
        if spec.mesh(mesh) is None:
            spec.add_mesh(name=mesh, file=str(file))
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh, material=f"fr3_{mesh.rsplit('_', 1)[1]}", contype=0,
                      conaffinity=0, mass=0.0, group=2)


def _collides(spec: mujoco.MjSpec, body, name: str, bits: tuple[int, int]) -> None:
    spec.add_mesh(name=f"{name}_hull", file=str(FOLDER / "collision" / f"{name}.stl"))
    body.add_geom(name=f"{name}_shell", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"{name}_hull", contype=bits[0],
                  conaffinity=bits[1], mass=0.0, group=3)


def _camera(spec: mujoco.MjSpec, body, name: str, pos, quat, mass: float) -> None:
    at = body.add_body(name=f"{name}_camera", pos=list(pos), quat=list(quat))
    at.add_geom(name=f"{name}_camera_box", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[-CAMERA_BOX[0] - 0.002, 0.0, 0.0],
                size=list(CAMERA_BOX), material="fr3_metal", mass=mass, contype=ARM_BITS[0] if mass else 0,
                conaffinity=ARM_BITS[1] if mass else 0, group=2)
    at.add_site(name=f"{name}_lens", size=[0.004, 0, 0], group=4)


def _motor(spec: mujoco.MjSpec, name: str, joint: str) -> None:
    """An actuator whose force is ctrl + bias[1] q + bias[2] q' (`realtime.Body` sets them), within its range."""
    spec.add_actuator(name=name, target=joint, trntype=mujoco.mjtTrn.mjTRN_JOINT, gaintype=mujoco.mjtGain.mjGAIN_FIXED,
                      biastype=mujoco.mjtBias.mjBIAS_AFFINE, gainprm=[1.0] + [0.0] * 9, biasprm=[0.0] * 10,
                      forcelimited=True, forcerange=[-1.0, 1.0], ctrllimited=False)


def fr3_spec() -> mujoco.MjSpec:
    """Its base is `link0`, which the scene bolts down."""
    robot = ET.parse(URDF).getroot()
    links = {e.get("name").removeprefix(PREFIX): e for e in robot.iterfind("link")}
    spec = mujoco.MjSpec()
    spec.modelname = "franka_fr3"
    spec.compiler.degree = False
    o = spec.option
    o.timestep, o.integrator, o.cone, o.impratio = STEP_S, mujoco.mjtIntegrator.mjINT_IMPLICITFAST, mujoco.mjtCone.mjCONE_ELLIPTIC, 10.0
    o.iterations, o.ls_iterations = 20, 20
    for name, (rgba, rough, metal) in _COLOURS.items():
        spec.add_material(name=f"fr3_{name}", rgba=list(rgba), roughness=rough, metallic=metal)
    bodies = {"base": spec.worldbody}
    # Franka's order, parents first, then the accelerometers' places
    for joint in sorted(robot.iterfind("joint"), key=lambda j: "accelerometer" in j.get("name")):
        name, parent, child = (joint.get("name").removeprefix(PREFIX), *(joint.find(k).get("link").removeprefix(PREFIX)
                                                                       for k in ("parent", "child")))
        origin = joint.find("origin")
        pos, quat = _floats(origin.get("xyz")), _quat(_floats(origin.get("rpy")))
        if "accelerometer" in child:
            bodies[parent].add_site(name=child, pos=pos, quat=list(quat), size=[0.003, 0, 0], group=4)
            spec.add_sensor(name=child, type=mujoco.mjtSensor.mjSENS_ACCELEROMETER, objtype=mujoco.mjtObj.mjOBJ_SITE, objname=child)
            continue
        body = bodies[child] = bodies[parent].add_body(name=child, pos=pos, quat=list(quat))
        inertial = links[child].find("inertial")
        if inertial is not None:
            i = {k: float(v) for k, v in inertial.find("inertia").attrib.items()}
            body.mass, body.ipos = float(inertial.find("mass").get("value")), _floats(inertial.find("origin").get("xyz"))
            body.fullinertia, body.explicitinertial = [i[k] for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")], True
            _looks(spec, body, child)
            _collides(spec, body, child, ARM_BITS)
        if joint.get("type") == "revolute":
            limit, moves = joint.find("limit").attrib, joint.find("dynamics").attrib
            body.add_joint(name=name, type=mujoco.mjtJoint.mjJNT_HINGE, axis=_floats(joint.find("axis").get("xyz")),
                           range=[float(limit["lower"]), float(limit["upper"])], limited=True, frictionloss=float(moves["friction"]),
                           damping=[float(moves["damping"]), 0, 0], armature=float(moves["motor_inertia"]) * float(moves["gear_ratio"]) ** 2)
            _motor(spec, name, name)
    _hand(spec, bodies["link8"])
    ahead, (s, c) = np.array([math.cos(FRONT_YAW), math.sin(FRONT_YAW), 0.0]), (math.sin(FRONT_PITCH), math.cos(FRONT_PITCH))
    forward, up = c * ahead + [0.0, 0.0, s], -s * ahead + [0.0, 0.0, c]
    _camera(spec, bodies["link0"], "front", FRONT_POS, _axes(forward, up), 0.0)
    return spec


def _hand(spec: mujoco.MjSpec, flange) -> None:
    hand = flange.add_body(name="hand", quat=list(_quat([0.0, 0.0, FLANGE_TO_HAND_YAW])), explicitinertial=True, **HAND)
    _looks(spec, hand, "hand")
    _collides(spec, hand, "hand", HAND_BITS)
    hand.add_site(name="tcp", pos=[0.0, 0.0, TCP_Z], size=[0.004, 0, 0], group=4)
    for name, joint, turn in zip(("left_finger", "right_finger"), FINGERS, (0.0, math.pi)):
        finger = hand.add_body(name=name, pos=[0.0, 0.0, FINGER_Z], quat=list(_quat([0.0, 0.0, turn])), explicitinertial=True, **FINGER)
        finger.add_joint(name=joint, type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 1, 0], range=[0.0, FINGER_OPEN_M], limited=True,
                         damping=[FINGER_DAMPING, 0, 0], armature=FINGER_ARMATURE / 2, solref_limit=[0.004, 1.0],
                         solimp_limit=[0.95, 0.99, 0.001, 0.5, 2.0])  # closed on nothing, the pads stop where they meet
        _looks(spec, finger, "finger")
        for part, (pos, size, about_x) in FINGER_BOXES.items():
            finger.add_geom(name=f"{name}_{part}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=list(pos), size=[s / 2 for s in size],
                            quat=list(_quat([about_x, 0.0, 0.0])), mass=0.0, contype=HAND_BITS[0], conaffinity=HAND_BITS[1],
                            condim=6 if part == "pad" else 3, group=3)
    spec.add_exclude(bodyname1="left_finger", bodyname2="right_finger")  # the joints' stops, not a contact, end a closed hand's travel
    both = spec.add_equality(type=mujoco.mjtEq.mjEQ_JOINT, name1=FINGERS[1], name2=FINGERS[0], solref=[0.002, 1.0])
    both.data[:5] = [0.0, 1.0, 0.0, 0.0, 0.0]
    _motor(spec, "gripper", FINGERS[0])
    s, c = math.sin(WRIST_TILT), math.cos(WRIST_TILT)
    _camera(spec, hand, "wrist", WRIST_POS, _axes(np.array([-s, 0.0, c]), np.array([c, 0.0, s])), CAMERA_KG)
    hand.add_geom(name="wrist_camera_arm", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0.06, 0.0, -0.034], size=[0.02, 0.015, 0.003],
                  material="fr3_metal", mass=0.0, contype=0, conaffinity=0, group=2)  # from the flange to the camera: a look alone
