"""The Microduck's body: Pollen's MJCF as the walking policy v8
trained on it, the jaw RTB adds to it, and the IMU board at ID 200 on the servo bus.

**The model** (`duck_spec`): microduck_rl at `bae39f5`, `robot_allcollisions_backlash.xml`, its 38 meshes and licences, fetched into assets/cache on first use and each checked by its
blob's sha256 (`model_dir`), as the TurtleBot3's is. **The training commit**: v8 was trained at `3750776`; between it
and `bae39f5`, `src/mjlab_microduck/robot/` and `src/mjlab_microduck/actuator/` are identical and the tasks differ
only in `__init__.py`'s training hook and `distill.py`, with the same `uv.lock` pins of mjlab 1.3.0, MuJoCo 3.10.0 and
BAM `62bd8ce` (measured: `git diff --stat 3750776 bae39f5`, the builder of D2, 4 November), so the pin stays
`bae39f5`. The maker's files stay as pinned; RTB edits the spec it loads:
- **What training did to it** (mjlab 1.3.0 and microduck_rl's `MICRODUCK_ALLCOLLISIONS_BACKLASH_ROBOT_CFG`, read):
  - the XL330 housings' collision geoms named `<body>_<k>_servo_collision` (`name_servo_collision_geoms`), then
    `FULL_COLLISION`: every geom named `*_collision` collides (contype and conaffinity 1) with condim 1, but the feet
    (`left_foot_collision`, `right_foot_collision`) with condim 3, priority 1 and friction 1.0. The model's other
    collision geoms are unnamed and keep the MJCF's own settings: mjlab's "disable the others" looks each name up with
    `MjSpec.geom(name)`, and `geom("")` finds the model's first unnamed geom, a visual one already without collisions
    (measured under MuJoCo 3.10.0, training's, and 4.1.0, RTB's), so training collided with all 70;
  - each servo's hinge and actuator as BAM's backend builds them (rtb/kits/xl330.py's `joint_setup` and
    `actuator_setup`); the 14 backlash hinges keep the MJCF's (±1°, the class `backlash`);
  - the physics as the velocity task sets it for the rough terrain v8 trained on (`Mjlab-VelStand-Rough-Backlash`;
    mjlab's `velocity_env_cfg.py` and microduck_rl's `microduck_velocity_env_cfg.py`): a 5 ms step, implicitfast,
    Newton with 30 iterations and 50 line-search iterations, the pyramidal cone, impratio 1.
- **The jaw**: a body `jaw`, child of
  `jaw_soft`, takes the `jaw` mesh's visual and collision geoms, on a hinge `mouth` about `jaw_soft`'s y axis through
  `JAW_PIVOT`, from −5° (closed: the MJCF's pose, the joint's `ref`) to +30° (open), driven one to one by an XL330
  at ID 34 with BAM's law and no backlash; its mass the mesh's at PLA's density (`PLA_DENSITY`: 11.6 g), with its
  inertia, taken out of `jaw_soft` so the two together keep the MJCF's mass, centre and inertia at the closed pose; a
  site `jaw_tip` at the mesh's lowest point in `jaw_soft`'s frame (its tip, where `mouth_tip` is above it), on the
  beak's midline. The build checks that a positive angle opens the beak (`jaw_tip` moves away from `mouth_tip`). The
  mass, the pivot and the one-to-one drive are assumed.
- **The licences** (`LICENSE-MODELS.md`): the MJCF Apache-2.0, the meshes CC BY-NC-SA 4.0, by Pollen Robotics
  (https://github.com/pollen-robotics/microduck_rl); RTB splits no mesh: the jaw's geoms keep their mesh files.

**The IMU board**, the `imu_to_dxl` board at ID 200 on the servo bus, is the devices process's: it
answers `robotd` from rtb/robots/microduck/devices.py, over the tables' register file that this kit's physics samples
into at 100 Hz (`Kit.control`). This module has none of it.

**The head's chip**: the MJCF's `head_imu` site is the `zero3`'s BMI088 on the HAT
(read: `kinematics/src/head.rs`), its +x up, +y left and +z back in the head. The beta's LSM6DSV16X on the face board
has its +y up, +x to the head's right and +z back (read: `head_imu.rs`'s `MOUNT`, "head = [−z, −x, +y] of the sensor's",
head +x forward, +y left, +z up, found on a beta), so RTB adds a site at the same place with those axes, a quarter turn
about the old site's z, and MuJoCo's gyro and accelerometer on it. The head frame is the `tof` site's axes, the frame
the maker names "x forward, y left, z up" (assumed: nothing states which part of the head it levels), and that the chip
sits where the BMI088's site is is assumed: the face board's layout was not read (a research question).
"""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np

from rtb.core import cachefile
from rtb.core.world import REPO
from rtb.kits.xl330 import actuator_setup, joint_setup

# ---------------------------------------------------------------- the robot as robotd knows it (duck-control, read)
JOINT_NAMES = ("left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle", "neck_pitch",
               "head_pitch", "head_yaw", "head_roll", "mouth", "right_hip_yaw", "right_hip_roll", "right_hip_pitch",
               "right_knee", "right_ankle")  # duck_ipc_proto::JOINT_NAMES, wire order
JOINT_IDS = (20, 21, 22, 23, 24, 30, 31, 32, 33, 34, 10, 11, 12, 13, 14)  # duck_ipc_proto::JOINT_IDS
MOUTH = "mouth"
BUILT_HOMING = {13: -512, 23: -512}  # the knees' Homing Offset as built (model.rs KNEE_HOMING_OFFSET, KNEE_IDS)
# model.rs REST_POSITION, wire order: the pose a person sets the duck down in
REST_POSITION = (0.3129, 0.4050, -0.2338, 1.5493, 0.5522, 0.9572, 1.4787, -0.0129, -0.0522, -0.0121, 0.0353,
                 -0.5660, 0.2853, -1.4696, -0.4096)
MOUTH_CLOSED, MOUTH_OPEN = math.radians(-5.0), math.radians(30.0)  # model.rs

# ---------------------------------------------------------------- the model's pin
MODEL_COMMIT = "bae39f5900b318f7e87fc485c30a31213cfa14eb"
MODEL_URL = f"https://raw.githubusercontent.com/pollen-robotics/microduck_rl/{MODEL_COMMIT}"
ROBOT_DIR = "src/mjlab_microduck/robot/microduck"
MODEL_CACHE = REPO / "assets" / "cache" / "microduck_rl" / MODEL_COMMIT[:7]
MODEL_XML = f"{ROBOT_DIR}/robot_allcollisions_backlash.xml"
_MESHES = f"{ROBOT_DIR}/assets"
MODEL_FILES = {  # repository path: its blob's sha256 at the pin (21.6 MB)
    f"{ROBOT_DIR}/robot_allcollisions_backlash.xml": "ccee92e435e39eefc64ee99745823751492ae7f948d835c89701710717e71de8",
    f"{_MESHES}/ankle_left.stl": "2ec1bd89205b407efebaa9a8898ad9fea741389d87b80ecc5c96b21d1668119e",
    f"{_MESHES}/ankle_right.stl": "f83f388ae00787415e76b8ecaab769f08f25b8c4e90c1937ff0fc4d68d81722e",
    f"{_MESHES}/banana_pcb_locker.stl": "42ddde9d01bf5d91f88b99847017f14d97d2537ee27383c6d41dd8bf30a51134",
    f"{_MESHES}/bearing_roll.stl": "b5603a64b2d965ad75ea847767b5798130852e12a658fde7b5068fc457e2adcc",
    f"{_MESHES}/bottom_head_shell.stl": "1820f7cf96646b0fc0c431f07da87b91b13111bfa9857ab1bf2b1fc3388f8da2",
    f"{_MESHES}/elec_rpi_robot_hat_pcb.stl": "1a61582759d82b5b4df9b7d11099bf1bb3944fc77e6b74d3237adf24dd5d03d7",
    f"{_MESHES}/face_part.stl": "d0e89a173e7bdc8038c4d413f458140d8f42f1a2f098f67a887c2388eff31718",
    f"{_MESHES}/foot_left.stl": "a1f5d43456d0f522bd60870153795f1e8112c1adf9b8b4373b59608d9545c044",
    f"{_MESHES}/foot_right.stl": "54f97fa1f0e0e611d31329df9f3c3b17ffcca2d695c579d1d32cbe99e8a6c7ef",
    f"{_MESHES}/hip_l.stl": "e175896932d76dc7648cf939aa39cb7b1d188b783d91745adb9a4cec65e9052c",
    f"{_MESHES}/jaw.stl": "45cdbd319a4583095d8daa0db07dee726522a743d59acb82d27d82ded500a1cf",
    f"{_MESHES}/jaw_soft.stl": "2d2ade4e86df4b37ce313bb9b96023109dd04bab39dba08b154e76d332fbce2e",
    f"{_MESHES}/left_shell.stl": "2abde8e2b79c9b011cdb11957c67ab4287b45d7301affd4235ab81141118e331",
    f"{_MESHES}/leg.stl": "9a91cc1ae31ecd9e0c1ba93f3bb2ad8a12e29bff24ec27d1ac66c0c3037d9fcf",
    f"{_MESHES}/lens.stl": "b1c717432ff7666398de58adec6a1b7e03a7e45aa155dbfe27a6152ef19663e5",
    f"{_MESHES}/m12_lens_holder.stl": "031d5ffaf6247328cf6d020f6b6695ffb3f8d3f22cf923b85811351d89ecfd7c",
    f"{_MESHES}/motor_support.stl": "ce0aa5bef82c7474512d302568c341b9769b3005e0bdb91a19c2eaaba6dad480",
    f"{_MESHES}/neck.stl": "b6e86b886153be8a8a776c1cb219c074ee9e89c8bd431117662a2d9e504d7cb5",
    f"{_MESHES}/neck_pitch.stl": "a685ce65348ae4d0d49417c69a7a8871f8bbd54a6e3419362be9c334abd5d2ae",
    f"{_MESHES}/noenoeil.stl": "e1167b3d5ad7fbbe6e63296bcd0c6b61556611e6bc1367b15ecfd27e3abb72f5",
    f"{_MESHES}/np_f970.stl": "0e55a48281331b3b7b1a363d2e93b6012f37c52045b6dc922a149ca7c1b38388",
    f"{_MESHES}/pcb__raspberry_pi_zero_2_w.stl": "802cc66fc5447c67fc642d1339e55160df10f2ad04a65efd130e35fb7b2d3c90",
    f"{_MESHES}/power_support.stl": "ee45e397d3f3422f34940a4b61156c3c11c7e8c2b240451ce5f9ddd1622a130e",
    f"{_MESHES}/right_shell.stl": "3efba3e193cc6aa49d49a9c92cdded0504917397c9e2c5b8fe002a958e2f2d2b",
    f"{_MESHES}/seeed_bearing__configuration__22x16x4.stl":
        "295ee68ed9766c91fe06d3a2a49d39f7c2f56cc943395d293afdeb013123435e",
    f"{_MESHES}/seeed_bearing__configuration_default.stl":
        "e815f3483a2e7b80844f3c0938a47e53db38b12faed9b2d364414c19e4322da4",
    f"{_MESHES}/soft_mouth_top.stl": "3c2b52b0b6e2ce944a1e1b5a0838e1216be1ad3a34c8cdf91be186e634aec57b",
    f"{_MESHES}/sole_left.stl": "e028c8b09fecd4cb354d042bf7fd95a1a1bc2d524d760d62137fa8d74093fc23",
    f"{_MESHES}/sole_right.stl": "3f5068872f3add10eb967327651445bdfca635f5a8a01befa0ef05e462b72b4c",
    f"{_MESHES}/speaker.stl": "75a35f9bcf94cd8e52f99b3fd6ae667b48f52503f9075ee2f699eebe8e7b3ddf",
    f"{_MESHES}/top_head_shell.stl": "6d01f396f514c9d2185cf6b8250b1d8382ac3fa0702eb525bcb284f706196291",
    f"{_MESHES}/trunk_base.stl": "aa4f853ae555a8b765e585ce4519c0bbff325ce298ec15a1437792c52a0beac1",
    f"{_MESHES}/upper_leg_left.stl": "8cb1c12dfa6d366a318bb1ec16f585427b9a185afeb7738d0a6f41f5db46a07d",
    f"{_MESHES}/upper_leg_right.stl": "5caf996cc3e151b01f393cdc6a6a6a940c1d86179d8b7c7f5f85cf1f1ac2fb63",
    f"{_MESHES}/upper_leg_rigidity_plate.stl": "231b3e5f1e24d146d735dc158cbcfec0c95a0d0ca8c500f61f04d15d0b665652",
    f"{_MESHES}/xl330.stl": "96238ed0d020ce0009cf1a5aa4b6926176c800840318ee65e4375be2298d2744",
    f"{_MESHES}/yaw2roll.stl": "6c8f193ec7cb40be0f48eeb5fba81bce2c87f12e1aab3f77f1bc4981386e1495",
    f"{_MESHES}/yaw_roll_motion.stl": "b0c9902dee19f06cdb7fa930292e0e1c91e2dc59baa971211495b58ff76c3c60",
    "LICENSE": "2d3fd9ffffa70a4307498ec630b14a6b4731e010f8ddda92686eaf65733c2dfe",
    "LICENSE-MODELS.md": "51526767ce31785f88f318ede4870f4b0d466267c79ce6fb9009c682f798da30",
}

# ---------------------------------------------------------------- RTB's edits
JAW_PIVOT = (0.005, 0.0, -0.009)  # m, in jaw_soft's frame: the mesh's rear edge
JAW_AXIS = (0.0, 1.0, 0.0)  # jaw_soft's y: the beak's width; its sign makes a positive angle open (`check_jaw`)
PLA_DENSITY = 1240.0  # kg/m³ (assumed: the print material is not published)
SERVO_MESH = "xl330"
SERVO_SUFFIX = "_servo_collision"
FEET = ("left_foot_collision", "right_foot_collision")
STEP_S = 0.005  # the physics' step: mjlab's velocity task
HEAD_CHIP, HEAD_CHIP_GYRO, HEAD_CHIP_ACCEL = "head_lsm6dsv16x", "head_lsm6dsv16x_gyro", "head_lsm6dsv16x_accel"
HEAD_CHIP_IN_SITE = (math.sqrt(0.5), 0.0, 0.0, -math.sqrt(0.5))  # -90 degrees about `head_imu`'s z (the module's text)
SOLVER = {"iterations": 30, "ls_iterations": 50}  # the rough velocity task's (microduck_velocity_env_cfg.py)


def model_dir() -> Path:
    """microduck_rl's model files at the pin (`cachefile.fetch_pinned`)."""
    return cachefile.fetch_pinned(MODEL_CACHE, MODEL_FILES, lambda name: f"{MODEL_URL}/{name}", "the Microduck's model",
                                  f"microduck_rl {MODEL_COMMIT[:7]}", "rtb.robots.microduck.body.model_dir()")


def _mesh_frame_vertices(spec_dir: Path, geom: mujoco.MjsGeom, mesh: mujoco.MjsMesh) -> np.ndarray:
    """A mesh geom's vertices in its body's frame (the STL's own coordinates, scaled, at the geom's pose)."""
    from rtb.robots.turtlebot3.kit import stl_vertices

    v = stl_vertices(spec_dir / mesh.file) * np.asarray(mesh.scale)
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, np.asarray(geom.quat, float))
    return v @ rot.reshape(3, 3).T + np.asarray(geom.pos)


def _mass_properties(spec_dir: Path, mesh: mujoco.MjsMesh, pos, quat, density: float):
    """(mass, centre, 3x3 inertia about the centre) of a mesh at `pos`, `quat` in a body's frame, as MuJoCo computes
    them at `density`."""
    s = mujoco.MjSpec()
    s.meshdir = str(spec_dir)
    s.add_mesh(name="m", file=mesh.file, scale=list(mesh.scale), inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_EXACT)
    b = s.worldbody.add_body(name="b")
    b.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="m", pos=list(pos), quat=list(quat), density=density)
    m = s.compile()
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, m.body_iquat[1])
    r = rot.reshape(3, 3)
    return float(m.body_mass[1]), m.body_ipos[1].copy(), r @ np.diag(m.body_inertia[1]) @ r.T


def _body_inertia(body: mujoco.MjsBody) -> np.ndarray:
    """A body's explicit inertia as a 3x3 tensor in its frame, about its centre."""
    if body.fullinertia is not None and not np.isnan(body.fullinertia[0]):
        a = body.fullinertia
        return np.array([[a[0], a[3], a[4]], [a[3], a[1], a[5]], [a[4], a[5], a[2]]])
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, np.asarray(body.iquat, float))
    r = rot.reshape(3, 3)
    return r @ np.diag(body.inertia) @ r.T


def _shift(mass: float, d: np.ndarray) -> np.ndarray:
    """The parallel-axis term of a point mass at `d` from the reference point."""
    return mass * (float(d @ d) * np.eye(3) - np.outer(d, d))


def _set_inertia(body: mujoco.MjsBody, mass: float, centre: np.ndarray, inertia: np.ndarray) -> None:
    body.mass = mass
    body.ipos = centre.tolist()
    body.fullinertia = [inertia[0, 0], inertia[1, 1], inertia[2, 2], inertia[0, 1], inertia[0, 2], inertia[1, 2]]


def _jaw(s: mujoco.MjSpec, *, exclude_head: bool = False) -> None:
    """The jaw (the module's text): its body, hinge, mass, actuator and site."""
    head = s.body("jaw_soft")
    geoms = [g for g in head.geoms if g.meshname == "jaw"]
    if len(geoms) != 2:
        raise RuntimeError(f"jaw_soft holds {len(geoms)} `jaw` geoms, not its visual and collision ones")
    mesh = s.mesh("jaw")
    pivot = np.asarray(JAW_PIVOT)
    meshes = Path(s.meshdir)
    m_jaw, c_jaw, i_jaw = _mass_properties(meshes, mesh, geoms[0].pos, geoms[0].quat, PLA_DENSITY)
    m, c = head.mass, np.asarray(head.ipos, float)
    i_total = _body_inertia(head)
    m_soft = m - m_jaw
    c_soft = (m * c - m_jaw * c_jaw) / m_soft
    # about c: total = soft (about c_soft, shifted) + jaw (about c_jaw, shifted)
    i_soft = i_total - (i_jaw + _shift(m_jaw, c_jaw - c)) - _shift(m_soft, c_soft - c)
    if np.any(np.linalg.eigvalsh(i_soft) <= 0):
        raise RuntimeError("jaw_soft's inertia without the jaw is not positive definite")
    _set_inertia(head, m_soft, c_soft, i_soft)
    jaw = head.add_body(name="jaw", pos=pivot.tolist())
    _set_inertia(jaw, m_jaw, c_jaw - pivot, i_jaw)
    verts = _mesh_frame_vertices(meshes, geoms[0], mesh) - pivot
    tip = verts[np.argmin(verts[:, 2])] * (1.0, 0.0, 1.0)  # the mesh's lowest point, on the beak's midline
    for g in geoms:
        jaw.add_geom(name=g.name, type=g.type, meshname=g.meshname, pos=(np.asarray(g.pos) - pivot).tolist(),
                     quat=list(g.quat), contype=g.contype, conaffinity=g.conaffinity, group=g.group,
                     condim=g.condim, priority=g.priority, friction=list(g.friction), rgba=list(g.rgba),
                     material=g.material, density=g.density)
        s.delete(g)
    jaw.add_site(name="jaw_tip", pos=tip.tolist())
    hinge = jaw.add_joint(name=MOUTH, type=mujoco.mjtJoint.mjJNT_HINGE, axis=list(JAW_AXIS),
                          range=[MOUTH_CLOSED, MOUTH_OPEN], ref=MOUTH_CLOSED, limited=mujoco.mjtLimited.mjLIMITED_TRUE)
    joint_setup(hinge)
    act = s.add_actuator(name=MOUTH, target=MOUTH, trntype=mujoco.mjtTrn.mjTRN_JOINT)
    actuator_setup(act)
    if exclude_head:
        # Exclude adjacent head/neck bodies that overlap the split grandchild `jaw` collision mesh (~21 mm) on calibrated
        for other in ("yaw_roll_motion", "neck_pitch", "neck", "head"):
            if s.body(other) is not None:
                s.add_exclude(bodyname1="jaw", bodyname2=other)



def _collisions(s: mujoco.MjSpec) -> None:
    """Training's collision set (the module's text)."""
    counts: dict[str, int] = {}
    for g in s.geoms:
        if g.meshname != SERVO_MESH or (g.contype == 0 and g.conaffinity == 0):
            continue
        body = g.parent.name
        k = counts.get(body, 0)
        counts[body] = k + 1
        g.name = f"{body}_{k}{SERVO_SUFFIX}"
    for g in s.geoms:
        if not g.name.endswith("_collision"):
            continue
        foot = g.name in FEET
        g.contype, g.conaffinity = 1, 1
        g.condim = 3 if foot else 1
        g.priority = 1 if foot else 0
        if foot:
            g.friction[0] = 1.0


def _head_chip(s: mujoco.MjSpec) -> None:
    """The head's LSM6DSV16X: a site at the MJCF's `head_imu` with the chip's axes, and its sensors (the module's
    text)."""
    site = s.site("head_imu")
    quat = np.zeros(4)
    mujoco.mju_mulQuat(quat, site.quat, HEAD_CHIP_IN_SITE)
    site.parent.add_site(name=HEAD_CHIP, pos=site.pos, quat=quat)
    for name, kind in ((HEAD_CHIP_GYRO, mujoco.mjtSensor.mjSENS_GYRO),
                       (HEAD_CHIP_ACCEL, mujoco.mjtSensor.mjSENS_ACCELEROMETER)):
        s.add_sensor(name=name, type=kind, objtype=mujoco.mjtObj.mjOBJ_SITE, objname=HEAD_CHIP)


def duck_spec(*, physics: str = "basic") -> mujoco.MjSpec:
    """The Microduck's MJCF as RTB runs it (the module's text)."""
    d = model_dir()
    s = mujoco.MjSpec.from_file(str(d / MODEL_XML))
    s.meshdir = str(d / ROBOT_DIR / "assets")
    o = s.option
    o.timestep = STEP_S
    o.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    o.solver = mujoco.mjtSolver.mjSOL_NEWTON
    o.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
    o.iterations, o.ls_iterations = SOLVER["iterations"], SOLVER["ls_iterations"]
    o.tolerance, o.ls_tolerance, o.impratio, o.ccd_iterations = 1e-8, 0.01, 1.0, 50
    servos = [n for n in JOINT_NAMES if n != MOUTH]
    for name in servos:
        joint_setup(s.joint(name))
        actuator_setup(s.actuator(name))
    if {a.name for a in s.actuators} != set(servos):
        raise RuntimeError(f"the MJCF's actuators are not the 14 servos: {sorted(a.name for a in s.actuators)}")
    _collisions(s)
    _jaw(s, exclude_head=(physics == "calibrated"))
    check_jaw(s)
    _head_chip(s)
    return s


def check_jaw(s: mujoco.MjSpec) -> None:
    """A positive mouth angle opens the beak: `jaw_tip` moves away from `mouth_tip`."""
    m = s.compile()
    data = mujoco.MjData(m)
    q = m.jnt_qposadr[m.joint(MOUTH).id]
    gaps = []
    for angle in (MOUTH_CLOSED, MOUTH_OPEN):
        data.qpos[q] = angle
        mujoco.mj_kinematics(m, data)
        gaps.append(float(np.linalg.norm(data.site("jaw_tip").xpos - data.site("mouth_tip").xpos)))
    if not gaps[1] > gaps[0] + 0.01:
        raise RuntimeError(f"the jaw does not open with a positive angle: jaw_tip to mouth_tip {gaps[0] * 100:.2f} cm "
                           f"closed, {gaps[1] * 100:.2f} cm open")
