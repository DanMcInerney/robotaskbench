"""The reBot Arm B601-DM's body (Seeed Studio): Seeed's own MJCF and meshes, the Damiao motors as LeRobot drives them,
and the RealSense D405 on its wrist.

**The model** (`b601_spec`): Seeed-Projects/reBot-DevArm at `15a080e`, `Rebot_Arm_description/DM/mjcf/
rebotarm_b601_colored.xml` with its meshes, and the wrist camera's mount and D405 from `Camera/` (`d405.urdf`), fetched
into assets/cache on first use and each checked by its sha256 (`model_dir`), as the other kits' models are; 47 files,
22.1 MB, CERN-OHL-W-2.0 (`LICENSE`), fetched at setup time. The files stay as pinned; RTB edits
the spec it loads:
- **Out**: the MJCF's demo scene (its floor, table, three blocks, IK target, light and camera), and the palm's
  collision mesh, whose file (`collision/gripper_base.stl`) the repository does not have at the pin: a box of the
  palm's size takes its place (`PALM`).
- **The joints** are LeRobot's (`JOINTS`, `rebot_b601_follower` at lerobot `ae2b57f`, its `motor_family.py`): the MJCF's
  joint1 to joint6, shoulder pan to wrist roll, each read in degrees from the model's zero, which is the arm folded
  as it sits (the zero LeRobot's calibration sets, "the default sit-down position"; assumed one to one, as LeRobot's
  DM profile turns no joint's sign).
- **The motors** (`MOTORS`): Damiao 4340P on the first three joints, 4310 on the wrist's three and the gripper, as
  LeRobot's DM profile lists them. Each is a MuJoCo actuator in the motor's own units (`_motor`), limp as the motor
  is at power-on, whose law the kit sets each step from the motor's newest command on the bus
  (rtb/robots/b601/motors.py), up to the motor's peak torque (`PEAK_NM`, Damiao's figures: 27 and 7 N m). In MIT mode,
  LeRobot's, that is kp (q_goal - q) - kd q' with no velocity goal and no torque of its own (LeRobot sends 0 for both),
  so the arm sags under its own weight as LeRobot's does, no gravity compensated. LeRobot's DM profile's gains (`KP`,
  `KD`) reach the motor as motorbridge sends them: it clamps kd to the MIT frame's 0 to 5 (`KD_MAX`, its
  `protocol.rs`), so the profile's 12 on the first three joints is 5. The rotors' inertia through their gears
  (`ARMATURE`) and the joints' friction (`DAMPING`) are RTB's estimates.
- **The gripper** is the MJCF's two fingers on slides, 0 to 5 cm each, which RTB couples (`finger_right` is
  `-finger_left`) and drives with one actuator on `finger_left`, the 4310's pinion: its gear is -GRIP_RAD_PER_M, so
  its length is the pinion's angle, which runs 0 (shut) to -270 degrees (LeRobot's soft limit) over the fingers'
  whole travel, an RTB assumption. LeRobot drives it in Damiao's FORCE_POS mode, 900 degrees a second at the most and
  7% of the motor's torque (`GRIP_SPEED_DEG_S`, `GRIP_TORQUE_RATIO`): 0.07 of the 4310's 10 N m (motorbridge's
  torque range for the 4310) through the pinion is the force that closes both fingers (`GRIP_FORCE_N`). The mode's
  own loop (rtb/robots/b601/motors.py) is stiff on the fingers (`GRIP_KP`, `GRIP_KV`) and integrates its error
  (`GRIP_KI`): the fingers keep up with a moving goal, and squeeze a thing between them with the whole force whatever
  its width.
- **What collides**: the fingers' and the palm's geoms (the MJCF's, condim 6), and capsules RTB fits to each link's
  meshes (`LINKS`) and a box the base's size (`BASE`), which meet the world and its things and not each other
  (contype 8, conaffinity 1). The base is welded to its station: its box stops a thing pushed against it, and meets
  nothing static.
- **The grasp point**: a site `grasp` between the fingers' pads, 2.5 cm in from their tips (`GRASP`); the MJCF's `tcp`
  is inside the palm. A site `lens` marks the wrist camera's optical centre (its body's origin).
- **The wrist camera**: the D405 on Seeed's mount, as `d405.urdf` places them on the gripper (`gripper_end` is the
  MJCF's `end_link`), its `camera_link` the body `wrist_cam` (x forward, z up, as a kit's camera link is), the D405's
  housing a box (`d405.urdf`'s) and 72 g.
"""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np

from rtb.core import cachefile
from rtb.core.world import REPO

# ---------------------------------------------------------------- the robot as LeRobot knows it (motor_family.py, read)
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_yaw", "wrist_roll")
GRIPPER = "gripper"
MODEL_JOINTS = dict(zip(JOINTS, ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")))
MOTORS = {"shoulder_pan": "4340P", "shoulder_lift": "4340P", "elbow_flex": "4340P", "wrist_flex": "4310",
          "wrist_yaw": "4310", "wrist_roll": "4310", "gripper": "4310"}
KP = {"shoulder_pan": 45.0, "shoulder_lift": 45.0, "elbow_flex": 45.0, "wrist_flex": 8.0, "wrist_yaw": 9.0,
      "wrist_roll": 8.0, "gripper": 8.0}  # N m / rad
KD = {"shoulder_pan": 12.0, "shoulder_lift": 12.0, "elbow_flex": 12.0, "wrist_flex": 1.0, "wrist_yaw": 1.0,
      "wrist_roll": 1.0, "gripper": 0.3}  # N m s / rad, as LeRobot asks
KD_MAX = 5.0  # motorbridge's MIT frame: kd is clamped to 0..5 before it is sent
LIMITS_DEG = {"shoulder_pan": (-150.0, 150.0), "shoulder_lift": (-200.0, 1.0), "elbow_flex": (-200.0, 1.0),
              "wrist_flex": (-80.0, 90.0), "wrist_yaw": (-90.0, 90.0), "wrist_roll": (-90.0, 90.0),
              "gripper": (-270.0, 0.0)}  # LeRobot's soft limits, which send_action clips to
PEAK_NM = {"4340P": 27.0, "4310": 7.0}  # Damiao's peak torques
ARMATURE = {"4340P": 0.029, "4310": 0.0027}  # kg m^2 at the output: the rotor through its gear (RTB's estimate)
DAMPING = {"4340P": 0.3, "4310": 0.02}  # N m s / rad: the joint's own friction (RTB's estimate)
PROTOCOL_TMAX_4310 = 10.0  # N m: motorbridge's torque range for the 4310, of which FORCE_POS takes its ratio

# ---------------------------------------------------------------- the gripper
FINGER_TRAVEL_M = 0.05  # each finger's slide in the MJCF, shut to open
GRIP_RAD_PER_M = math.radians(270.0) / FINGER_TRAVEL_M  # the pinion: -270 degrees opens the fingers fully (assumed)
GRIP_SPEED_DEG_S = 900.0  # LeRobot's FORCE_POS velocity limit for the gripper
GRIP_TORQUE_RATIO = 0.07  # LeRobot's gripper_torque_ratio
GRIP_FORCE_N = GRIP_TORQUE_RATIO * PROTOCOL_TMAX_4310 * GRIP_RAD_PER_M  # both fingers' force, through the pinion
GRIP_KP = 12000.0  # N/m: the motor's own position loop in FORCE_POS, on the fingers (RTB's: stiff, limited by force)
# the rotor's inertia through the pinion, shared by the two coupled fingers (kg)
FINGER_ARMATURE = ARMATURE["4310"] * GRIP_RAD_PER_M ** 2 / 2
GRIP_KV = 2.0 * math.sqrt(GRIP_KP * 2 * FINGER_ARMATURE)  # critically damped
GRIP_KI = 2.0  # 1/s, a decade slower than the damped fingers, so a fast approach does not wind up the hold

# ---------------------------------------------------------------- RTB's additions, in the bodies' own frames
GRASP = (-0.025, 0.0, 0.0)  # in end_link: between the pads, 2.5 cm in from the tips (end_link's x points out of the hand)
PALM = {"pos": (-0.09, 0.0, 0.0), "size": (0.017, 0.09, 0.034)}  # half sizes: the gripper base's plate
# capsules fitted to each link's visual meshes (their extent in the link's frame, measured at the pin): from, to, radius
LINKS = {
    "link1": ((0.007, 0.0, 0.02), (0.007, 0.0, 0.065), 0.04),
    "link2": ((-0.26, 0.0, -0.035), (-0.005, 0.0, -0.035), 0.033),
    "link3": ((0.0, -0.03, -0.03), (0.245, -0.055, -0.03), 0.033),
    "link4": ((0.0, 0.0, -0.03), (0.09, -0.06, -0.03), 0.031),
    "link5": ((0.0, 0.0, 0.005), (0.0, 0.0, 0.06), 0.034),
    "link6": ((0.0, 0.0, 0.0), (0.0, 0.0, 0.045), 0.034),
}
BASE = {"pos": (0.0, 0.0, 0.042), "size": (0.07, 0.10, 0.042)}  # half sizes: the base's housing, on its station
ARM_BITS = (8, 1)  # (contype, conaffinity): the links meet the world and its things, and not each other
# d405.urdf's chain from gripper_end (the MJCF's end_link): the mount, then the camera (xyz, rpy)
MOUNT = ((-0.1201, 0.0003, 0.0507), (1.5827, 0.0024, 1.5515))
CAMERA = (((-0.0003, 0.0443, -0.0093), (-0.0225, -1.0448, -1.5460)), ((0.01085, 0.009, 0.021), (0.0, 0.0, 0.0)))
D405_MESH = ((0.0038, -0.009, 0.0), (math.pi / 2, 0.0, math.pi / 2))
D405_BOX = {"pos": (-0.0078, -0.009, 0.0), "size": (0.0115, 0.021, 0.021), "mass": 0.072}

# ---------------------------------------------------------------- the model's pin
MODEL_COMMIT = "15a080e22dd70275007104c50e4ba69719f5afb7"
MODEL_URL = f"https://raw.githubusercontent.com/Seeed-Projects/reBot-DevArm/{MODEL_COMMIT}"
MODEL_CACHE = REPO / "assets" / "cache" / "rebot_devarm" / MODEL_COMMIT[:7]
_DESC = "Rebot_Arm_description"
MODEL_XML = f"{_DESC}/DM/mjcf/rebotarm_b601_colored.xml"
_VIS, _COL, _SH = f"{_DESC}/DM/meshes/visual", f"{_DESC}/DM/meshes/mujoco_collision", f"{_DESC}/DM/meshes/shared"
MODEL_FILES = {  # repository path: its sha256 at the pin (47 files, 22.1 MB)
    "LICENSE": "e258a9c6833bfd17fb90252df8c33e29d13fabc2768508248927824c17878db7",
    f"{_DESC}/DM/urdf/ReBot_Arm_DM.urdf": "e88c94e6d5ab9bf3512bfa2b9fe157e683cc6bda0ec024e64fa3c3b674b190eb",
    MODEL_XML: "1ab5652c61ca7f7f7feed34be6d5afcbc91ad2f812c238fed00b6b3a9ddaf63d",
    f"{_DESC}/DM/mjcf/SOURCE_LICENSE.txt": "e258a9c6833bfd17fb90252df8c33e29d13fabc2768508248927824c17878db7",
    f"{_DESC}/Camera/urdf/d405.urdf": "595e3cea9e6c9b7d108c179958e76f07e28e936f6a90eaa38d1017e40af829af",
    f"{_DESC}/Camera/meshes/realsense/d405.stl": "a248f41149d12b28311829feecbe7a80cf1481fd05e0f5df2c4c7ecd556edd48",
    f"{_DESC}/Camera/meshes/mounts/D405_305_Mount.stl":
        "8f3b8ebbb55b1376c4d3341562ffde0bfc3ccf9dabdce2e233d8b5bd999ee276",
    f"{_VIS}/colored_base_link_hardware_black.stl": "12deea0cd6f358ba23c53d27ff63e6ed4c5dfdc4014dd4dbef0e04966e0ec184",
    f"{_VIS}/colored_base_link_matte_black.stl": "a692eb4c625b6fa5be2f7d7831c8fb358aa4c7aa1cefa2ff1c133e22779cb33e",
    f"{_VIS}/colored_base_link_silver_trim.stl": "da6fefa2ff02dd661b74a5454e7b090d91a3059249790af7241c4364edaf7283",
    f"{_VIS}/colored_gripper_base_hardware_black.stl": "9e89b784b7db552d5fea7c5f57a8317f4d23ace19e594bb59e18ada37471569e",
    f"{_VIS}/colored_gripper_base_metal.stl": "ac9032a968febcca070696e3f75f10d98727eb74548f1e502428a9b89ffdb187",
    f"{_VIS}/colored_gripper_base_seeed_yellow.stl": "5632650c7506d5ea9699fd7fee674c937ec764f98ce2123d80a5094d94c2e6f1",
    f"{_VIS}/colored_left_finger_finger_black.stl": "5473c38c7de9d4c8297e0a5134c14cfc8f9d6376b5d8257931ba4ae1b1e3dcda",
    f"{_VIS}/colored_left_finger_rack_metal.stl": "938e863507227a7dd96bd4bb2196a7b3361b2718c44cd39bc2ffc39482ab5455",
    f"{_VIS}/colored_link1_anodized_grey.stl": "8ba2520c9321fc5532f4ce52b2cf39a8f42f5f6eaef86524b313ea2a3942e5fa",
    f"{_VIS}/colored_link1_hardware_black.stl": "4825fcb6b569439a9dc6cce09547cb143316597a7fe0f63bd727e7bb42390ea9",
    f"{_VIS}/colored_link1_matte_black.stl": "e4f57546af71031f144fc67b59c4c64a93764ac25f6ed079fc5c2c4ee54fd768",
    f"{_VIS}/colored_link2_anodized_grey.stl": "a0ceb3fddf2f65db57f7e2518febc124d6847d8ce199ae4073e9902432628c94",
    f"{_VIS}/colored_link2_hardware_black.stl": "f50c02f1568b636edffd1a5eb5aab1abe4add9f3731c51c1f061525a43daacf2",
    f"{_VIS}/colored_link2_matte_black.stl": "f12463e6f38763bd96b3907d58bdbab4a93e297de72e891c28df02d701af984b",
    f"{_VIS}/colored_link2_seeed_yellow.stl": "56a5cd3550a46626f528a67de323e4835757140ed3d784bb5455a7db6442be39",
    f"{_VIS}/colored_link3_anodized_grey.stl": "b8687a7fdd6aef7d764a7364ae42d7637dc4f6c38e0a258e9d8b23c453f567bd",
    f"{_VIS}/colored_link3_hardware_black.stl": "e983eb537d06b7427e4391a7cbe343d8e03667033f32d2b20a98ab9ff55540ee",
    f"{_VIS}/colored_link3_matte_black.stl": "7dd5ecba918916ca4f7322731ea69a7b5012fa9a18ebd3d6017e6950610035e1",
    f"{_VIS}/colored_link3_seeed_yellow.stl": "39ab75600959b4ef82a10ff9e9e1c6fdd74a51ed5fb5ee192df5b8da69d2ae36",
    f"{_VIS}/colored_link4_anodized_grey.stl": "4ce8aff6c90e347c3bdf72506a681777e70b061d2df62fb9441bf350743093db",
    f"{_VIS}/colored_link4_hardware_black.stl": "9e26076a2565f53ccd9bd167947dabc7dd9c1186866094016d270b118a5c1234",
    f"{_VIS}/colored_link4_matte_black.stl": "faeffab64bf462b2c07a889a0fa70a5f326ab069e61f166f634f2729b45d4679",
    f"{_VIS}/colored_link4_seeed_yellow.stl": "380299025b1e0ebb312b8f91155cc69120b6b16756b8dbb34172ac425f252640",
    f"{_VIS}/colored_link5_anodized_grey.stl": "b1b4caeba17d30bb7999ccd54bfbaa8227d8a76a37cd0e6c66414455383fc24f",
    f"{_VIS}/colored_link5_hardware_black.stl": "75adf40d6c770d6d391134aa6fd380c1e18ff91ddda99c6472465ba3d48b8717",
    f"{_VIS}/colored_link5_matte_black.stl": "c4555b72ccfb8cd0af6876e823bd8e2f19ba42e555289f6e851073988cb19cae",
    f"{_VIS}/colored_link6_hardware_black.stl": "e4dedf8865e4cbf055701ccd3b3bf220b9d16b2fbc1cafabfb57fd9001aceb3d",
    f"{_VIS}/colored_link6_matte_black.stl": "4d122a7978946ba06d67f7dd03dbd81436a328b8856bcd60fa67fbf95dc1954d",
    f"{_VIS}/colored_right_finger_finger_black.stl": "caf83c51fb2d98cba27414ba903297a76f0bdbc22513b3e97b3cff44ecb80693",
    f"{_VIS}/colored_right_finger_rack_metal.stl": "0ae753bbf754c48ad918195c310735a397ae4d0d8250297af1ef3afe65d6d9f5",
    f"{_COL}/left_finger_front.stl": "936693f1bb04d9804eaf3acb372decd441114a9fd86bd0d9ee4b7809b45388fc",
    f"{_COL}/left_finger_mid.stl": "b6edbec6b4bdbee3b5f828b22782fb7cff9f7db97d1af1c2e1c48da246d7fb1c",
    f"{_COL}/left_finger_rear.stl": "06bdb9aafaf8b2d0f852627e4de35400cf4e6333a9f5221b294d03cb4831f069",
    f"{_COL}/right_finger_front.stl": "07a6f2151d34578f11d52a9ff62f0ac73187059a57a5a444608bd4b59d71de2c",
    f"{_COL}/right_finger_mid.stl": "75850c41f902f73424e18ce21c1bf3a07597f4b5a5bfbb7bb8be40874fe78ff2",
    f"{_COL}/right_finger_rear.stl": "69a9bd9e6e9f22b12c71e79522174b8f7bac408ba8610a27f167801727d99065",
    f"{_SH}/colored_left_finger_carriage_grey.stl": "f650b231f1d366e0413db8bd4f6e9925442fb576841914aad57dde5a9bae5c46",
    f"{_SH}/colored_left_finger_travel_stop_yellow.stl":
        "2fdf7c97d0388fe3c8a5fe2408a1d97201243be729cb1f7a3b56c3916c92da53",
    f"{_SH}/colored_right_finger_carriage_grey.stl": "efa43d88c9bed0a66ac84a9cf26ac1c5326178dc93b4a01e0e1dbfa5b4430d22",
    f"{_SH}/colored_right_finger_travel_stop_yellow.stl":
        "1d28609e4761077beac32d127aaefa23ffb1a615de766ce0b71256344f735e0b",
}
# what of the MJCF's scene goes: the demo's bodies, its own light and camera
DEMO_BODIES = ("task_table", "red_cube", "blue_block", "yellow_cylinder", "ik_target")


def model_dir() -> Path:
    """The pinned model's folder in assets/cache, fetched on first use (needs a network)."""
    return cachefile.fetch_pinned(MODEL_CACHE, MODEL_FILES, lambda name: f"{MODEL_URL}/{name}",
                                  "the reBot Arm B601-DM's model", f"reBot-DevArm {MODEL_COMMIT[:7]}",
                                  "rtb.robots.b601.body.model_dir()")


def _quat_rpy(rpy) -> np.ndarray:
    """A URDF rpy (fixed axes x, then y, then z) as MuJoCo's quaternion (w, x, y, z)."""
    r, p, y = rpy
    q = np.zeros(4)
    mujoco.mju_euler2Quat(q, np.array([r, p, y], dtype=float), "XYZ")
    return q


def joint_deg(name: str, q: float) -> float:
    """A joint's angle in LeRobot's public degrees (the model's zero, one to one; the gripper's from its fingers)."""
    return -q * GRIP_RAD_PER_M * 180.0 / math.pi if name == GRIPPER else math.degrees(q)


def _motor(s: mujoco.MjSpec, name: str, joint: str, gear: float) -> None:
    """A motor's actuator on `joint` (the module's text): MuJoCo's affine actuator in the motor's own units, `gear` from
    the joint's, its gain and bias 0 (limp) and its torque its peak at the most, until the kit sets them each step
    (rtb/robots/b601/motors.py)."""
    peak = PEAK_NM[MOTORS[name]]
    s.add_actuator(name=name, target=joint, trntype=mujoco.mjtTrn.mjTRN_JOINT, gear=[gear, 0.0, 0.0, 0.0, 0.0, 0.0],
                   gaintype=mujoco.mjtGain.mjGAIN_FIXED, biastype=mujoco.mjtBias.mjBIAS_AFFINE,
                   gainprm=[0.0] * 10, biasprm=[0.0] * 10, forcelimited=True, forcerange=[-peak, peak],
                   ctrllimited=False)


# Official Seeed Studio ReBot_Arm_DM.urdf material colors (sRGB; Filament linearizes robot materials cleanly)
# calibrated with physical bead-blasted anodized aluminum, satin Delrin, black-oxide hardware, & Seeed lime PBR!
URDF_MATERIAL_RGBA: dict[str, tuple[float, float, float, float]] = {
    "anodized_grey_mat": (0.74, 0.76, 0.77, 1.0),
    "hardware_black_mat": (0.045, 0.052, 0.055, 1.0),
    "matte_black_mat": (0.095, 0.102, 0.105, 1.0),
    "seeed_yellow_mat": (0.69, 0.81, 0.11, 1.0),
    "silver_trim_mat": (0.82, 0.84, 0.85, 1.0),
    "gripper_finger_black_mat": (0.095, 0.102, 0.105, 1.0),
    "gripper_carriage_grey_mat": (0.72, 0.74, 0.75, 1.0),
    "gripper_rack_metal_mat": (0.80, 0.82, 0.84, 1.0),
    "gripper_seeed_yellow_mat": (0.68, 0.80, 0.11, 1.0),
    "gripper_hardware_black_mat": (0.045, 0.052, 0.055, 1.0),
    "gripper_base_metal_mat": (0.78, 0.80, 0.82, 1.0),
}

# Authentic `(roughness, metallic)` per B601-DM surface finish
URDF_MATERIAL_PBR: dict[str, tuple[float, float]] = {
    "anodized_grey_mat": (0.28, 0.82),
    "hardware_black_mat": (0.30, 0.72),
    "matte_black_mat": (0.40, 0.18),
    "seeed_yellow_mat": (0.30, 0.12),
    "silver_trim_mat": (0.20, 0.90),
    "gripper_finger_black_mat": (0.38, 0.16),
    "gripper_carriage_grey_mat": (0.24, 0.86),
    "gripper_rack_metal_mat": (0.20, 0.90),
    "gripper_seeed_yellow_mat": (0.30, 0.12),
    "gripper_hardware_black_mat": (0.30, 0.72),
    "gripper_base_metal_mat": (0.22, 0.88),
}


def b601_spec() -> mujoco.MjSpec:
    """The B601-DM's body (the module's text): its root `base_link`, which the scene welds to its station."""
    folder = model_dir()
    s = mujoco.MjSpec.from_file(str(folder / MODEL_XML))
    s.modelname = "b601"
    for mat_name, rgba in URDF_MATERIAL_RGBA.items():
        mat = s.material(mat_name)
        if mat is not None:
            mat.rgba = list(rgba)
            if mat_name in URDF_MATERIAL_PBR:
                rough, metal = URDF_MATERIAL_PBR[mat_name]
                mat.roughness = rough
                mat.metallic = metal
    for name in DEMO_BODIES:
        s.delete(s.body(name))
    for el in (s.geom("floor"), s.camera("overhead_rgb"), s.light("key_light"), s.geom("gripper_palm_collision"),
               s.mesh("gripper_base_collision_mesh")):
        s.delete(el)
    for name in ("floor_mat", "table_mat", "pick_zone_mat", "place_zone_mat", "object_red_mat", "object_blue_mat",
                 "object_yellow_mat", "target_mat", "tcp_mat"):
        s.delete(s.material(name))
    s.delete(s.texture("floor_checker"))
    # the physics: LeKiwi's SO-101's (Menagerie's) options, a 2 ms step for the stiffer motors, noslip for grasps
    o = s.option
    o.timestep, o.integrator, o.cone, o.impratio = 0.002, mujoco.mjtIntegrator.mjINT_IMPLICITFAST, \
        mujoco.mjtCone.mjCONE_ELLIPTIC, 10.0
    o.iterations, o.ls_iterations, o.noslip_iterations = 20, 20, 3
    # the motors: each actuator in its motor's own units, limp until the kit gives it its motor's law (`motor`)
    for name, joint in MODEL_JOINTS.items():
        j, motor = s.joint(joint), MOTORS[name]
        j.armature, j.damping = ARMATURE[motor], [DAMPING[motor], 0.0, 0.0]
        _motor(s, name, joint, 1.0)
    # the gripper: two fingers on one pinion, its actuator the pinion's motor
    for finger in ("finger_left", "finger_right"):
        s.joint(finger).armature, s.joint(finger).damping = FINGER_ARMATURE, [0.0, 0.0, 0.0]
    coupling = s.add_equality(type=mujoco.mjtEq.mjEQ_JOINT, name1="finger_right", name2="finger_left",
                              solref=[0.002, 1.0])
    coupling.data[:5] = [0.0, -1.0, 0.0, 0.0, 0.0]
    _motor(s, GRIPPER, "finger_left", -GRIP_RAD_PER_M)
    # what collides: the base's housing, the palm, and a capsule on each link
    s.body("base_link").add_geom(name="base_shell", type=mujoco.mjtGeom.mjGEOM_BOX, pos=list(BASE["pos"]),
                                 size=list(BASE["size"]), contype=ARM_BITS[0], conaffinity=ARM_BITS[1], mass=0.0,
                                 rgba=[0, 0, 0, 0], group=3)
    end = s.body("end_link")
    end.add_geom(name="palm", type=mujoco.mjtGeom.mjGEOM_BOX, pos=list(PALM["pos"]), size=list(PALM["size"]),
                 contype=1, conaffinity=1, condim=6, friction=[1.2, 0.1, 0.02], mass=0.0, rgba=[0, 0, 0, 0], group=3)
    for link, (a, b, r) in LINKS.items():
        s.body(link).add_geom(name=f"{link}_shell", type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[*a, *b], size=[r, 0, 0],
                              contype=ARM_BITS[0], conaffinity=ARM_BITS[1], mass=0.0, rgba=[0, 0, 0, 0], group=3)
    end.add_site(name="grasp", pos=list(GRASP), size=[0.006, 0, 0], group=4)
    # the wrist camera: Seeed's mount and the D405, as d405.urdf places them
    cam = folder / f"{_DESC}/Camera/meshes"
    s.add_mesh(name="d405_mount_mesh", file=str(cam / "mounts/D405_305_Mount.stl"), scale=[0.001] * 3)
    s.add_mesh(name="d405_mesh", file=str(cam / "realsense/d405.stl"), scale=[0.001] * 3)
    visual = {"contype": 0, "conaffinity": 0, "mass": 0.0, "group": 2}
    mount = end.add_body(name="wrist_mount", pos=list(MOUNT[0]), quat=list(_quat_rpy(MOUNT[1])))
    mount.add_geom(name="d405_mount", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="d405_mount_mesh",
                   material="matte_black_mat", **visual)
    (p1, r1), (p2, r2) = CAMERA
    screw = mount.add_body(name="wrist_screw", pos=list(p1), quat=list(_quat_rpy(r1)))
    body = screw.add_body(name="wrist_cam", pos=list(p2), quat=list(_quat_rpy(r2)))
    body.add_geom(name="d405", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="d405_mesh", pos=list(D405_MESH[0]),
                  quat=list(_quat_rpy(D405_MESH[1])), material="anodized_grey_mat", **visual)
    body.add_geom(name="d405_box", type=mujoco.mjtGeom.mjGEOM_BOX, pos=list(D405_BOX["pos"]), size=list(D405_BOX["size"]),
                  mass=D405_BOX["mass"], contype=ARM_BITS[0], conaffinity=ARM_BITS[1], rgba=[0, 0, 0, 0], group=3)
    body.add_site(name="lens", size=[0.004, 0, 0], group=4)
    return s
