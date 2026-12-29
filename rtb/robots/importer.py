"""`rtb robots import`: a robot's folder (`model.xml` and `traits.yaml`) from a URDF or MJCF file, a model of MuJoCo
Menagerie's (`menagerie:NAME`) or a plain body to start from (`template:NAME`). What the model does not say is guessed
from its shape and names, for whoever adds the robot to correct."""

from __future__ import annotations

import shutil
from pathlib import Path

import yaml

from .traits import LocomotionKind, LocomotionTrait, ManipulatorTrait, RobotTraits, SensorTrait

TEMPLATES = Path(__file__).parent / "templates"
FAMILY_TEMPLATES = tuple(sorted(folder.name for folder in TEMPLATES.iterdir()))
# How a model's names give away how it moves, in the order they are looked for, and the speeds then assumed
NAMED = {"ackermann": ("steer",), "vtol": ("vtol", "pusher", "tilt"), "marine": ("rudder", "propeller"), "rotor": ("rotor", "thrust", "motor1"),
         "omni": ("omni", "mecanum"), "legged": ("hip", "knee", "thigh", "calf")}
SPEEDS = {"none": {}, "diff": dict(max_speed_mps=0.8, max_yaw_rate_rad_s=2.5), "omni": dict(max_speed_mps=0.8, max_yaw_rate_rad_s=2.5),
          "ackermann": dict(max_speed_mps=2.5, max_yaw_rate_rad_s=1.8), "legged": dict(max_speed_mps=0.6, max_yaw_rate_rad_s=1.8),
          "rotor": dict(max_speed_mps=2.0, max_yaw_rate_rad_s=3.0, max_climb_mps=1.2, cruise_z_m=0.8),
          "vtol": dict(max_speed_mps=4.0, max_yaw_rate_rad_s=2.0, max_climb_mps=1.5, cruise_z_m=1.2),
          "marine": dict(max_speed_mps=1.5, max_yaw_rate_rad_s=1.2)}


def _moves(names) -> str | None:
    """How a robot whose motors and joints have these names moves, if they say."""
    said = " ".join(names).lower()
    return next((kind for kind, words in NAMED.items() if any(word in said for word in words)), "diff" if "wheel" in said else None)


def import_robot(source: str | Path, out_dir: str | Path, *, name: str | None = None, locomotion: LocomotionKind | None = None,
                 fixed_base: bool | None = None) -> Path:
    """The new robot's folder, `out_dir`."""
    import mujoco

    from ..mujoco.assets import menagerie_spec

    if locomotion not in (None, *SPEEDS):
        raise ValueError(f"no way of moving {locomotion!r}: one of {', '.join(SPEEDS)}")
    out = Path(out_dir).resolve()
    kind, _, which = str(source).partition(":")
    if kind == "template":
        if which not in FAMILY_TEMPLATES:
            raise ValueError(f"unknown robot template {which!r}; available: {', '.join(FAMILY_TEMPLATES)}")
        shutil.copytree(TEMPLATES / which, out, dirs_exist_ok=True)
        traits = RobotTraits.model_validate(yaml.safe_load((out / "traits.yaml").read_text(encoding="utf-8")))
        traits = traits.model_copy(update={"name": name or which})
    elif kind == "menagerie":
        model, _, entry = which.partition(":")
        traits = guess(menagerie_spec(model, entry or None), name or model, locomotion).model_copy(
            update={"menagerie_model": model, "menagerie_entry": entry or None})
        out.mkdir(parents=True, exist_ok=True)
    else:
        file = Path(source).resolve()
        if not file.is_file():
            raise FileNotFoundError(f"robot source not found: {file}")
        out.mkdir(parents=True, exist_ok=True)
        if file.suffix.lower() == ".urdf":
            spec = mujoco.MjSpec.from_file(str(file))
            _take_meshes(spec, file, out)
            moves = locomotion or _moves(joint.name for joint in spec.joints) or "none"
            spec = _from_urdf(spec, free=moves != "none" if fixed_base is None else not fixed_base)
            (out / "model.xml").write_text(spec.to_xml(), encoding="utf-8")
        else:
            shutil.copy2(file, out / "model.xml")
            for folder in ("meshes", "assets", "textures"):
                if (file.parent / folder).is_dir():
                    shutil.copytree(file.parent / folder, out / folder, dirs_exist_ok=True)
        traits = guess(mujoco.MjSpec.from_file(str(out / "model.xml")), name or file.stem.replace("-", "_").replace(" ", "_"), locomotion)
    (out / "traits.yaml").write_text(yaml.safe_dump(traits.model_dump(mode="json", exclude_defaults=True), sort_keys=False), encoding="utf-8")
    return out


def _take_meshes(spec, file: Path, out: Path) -> None:
    """Copies the meshes a URDF names into the robot's folder. ROS's `package://NAME/...` is looked for in the folders over
    the file, where a clone may have the package by another name."""
    for i, mesh in enumerate(spec.meshes):
        package, _, inside = mesh.file.partition("package:/")[2].lstrip("/").partition("/")
        places = [folder / part for folder in file.parents for part in (f"{package}/{inside}", inside)] if inside else [file.parent / mesh.file]
        found = next((place for place in places if place.is_file()), None)
        if found is None:
            raise FileNotFoundError(f"{file.name} names a mesh that isn't here: {mesh.file}")
        (out / "meshes").mkdir(exist_ok=True)
        mesh.file = f"meshes/{i}_{found.name}"
        shutil.copyfile(found, out / mesh.file)
    spec.modelfiledir = str(out)


def _from_urdf(spec, *, free: bool):
    """One body that moves (`free`) or is bolted down, with a motor on every joint: a URDF names none."""
    import xml.etree.ElementTree as ET

    import mujoco

    spec.compiler.fusestatic = False  # it would melt the chassis into the world, and its mass with it
    roots = spec.worldbody.bodies
    if len(roots) != 1 or spec.worldbody.geoms or (roots[0].joints and not free):
        tree = ET.fromstring(spec.to_xml())
        world, base = tree.find("worldbody"), ET.Element("body", {"name": "base_link"})
        base.extend(list(world))
        world[:] = [base]
        folder, spec = spec.modelfiledir, mujoco.MjSpec.from_string(ET.tostring(tree, encoding="unicode"))
        spec.modelfiledir = folder
        roots = spec.worldbody.bodies
    if free and not roots[0].joints:
        roots[0].add_freejoint(name="root")
    turned = {motor.target for motor in spec.actuators}
    for joint in spec.joints:
        if joint.type not in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE) or joint.name in turned:
            continue
        motor = spec.add_actuator(name=f"act_{joint.name}", target=joint.name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        if "wheel" in joint.name.lower() and joint.limited != mujoco.mjtLimited.mjLIMITED_TRUE:
            motor.set_to_velocity(kv=1.0)
        else:
            motor.set_to_position(kp=40.0, kv=2.0)
            motor.ctrllimited, motor.ctrlrange = joint.limited, joint.range
        motor.forcelimited, motor.forcerange = True, [-35.0, 35.0]
    return spec


def guess(spec, name: str, locomotion: LocomotionKind | None = None) -> RobotTraits:
    import mujoco
    import numpy as np

    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    if m.nbody < 2:
        raise ValueError(f"{name}: its model has no body")
    root = int(np.flatnonzero(m.body_parentid[1:] == 0)[0]) + 1
    own = np.flatnonzero(m.geom_bodyid > 0)
    turned = d.geom_xmat[own].reshape(-1, 3, 3)
    middle = d.geom_xpos[own] + np.einsum("nij,nj->ni", turned, m.geom_aabb[own, :3])
    half = np.einsum("nij,nj->ni", np.abs(turned), m.geom_aabb[own, 3:])
    corner = np.abs(middle - d.xpos[root]) + half
    joints = {m.joint(j).name: j for j in range(m.njnt) if m.jnt_type[j] >= int(mujoco.mjtJoint.mjJNT_SLIDE)}  # a slide or a hinge
    fixed = not np.any(m.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
    if locomotion is None:
        locomotion = "none" if fixed else _moves([*(m.actuator(i).name for i in range(m.nu)), *joints]) or "diff"
    like = lambda *words: [j for j in joints if any(word in j.lower() for word in words)]
    fingers = like("grip", "finger", "jaw")
    arm = [j for j in (joints if fixed else like("arm", "shoulder", "elbow", "wrist", "joint")) if j not in fingers]
    return RobotTraits(
        name=name, root_body=m.body(root).name, fixed_base=fixed, mass_kg=float(m.body_mass[1:].sum()), timestep_s=m.opt.timestep,
        footprint_radius_m=round(max(0.05, float(np.hypot(corner[:, 0], corner[:, 1]).max())), 3),
        height_m=round(max(0.05, float((middle + half)[:, 2].max() - (middle - half)[:, 2].min())), 3),
        locomotion=LocomotionTrait(kind=locomotion, **SPEEDS[locomotion]),
        manipulators=[_arm(m, d, root, joints, arm, fingers)] if arm and (fixed or len(arm) > 2) else [],
        sensors=[SensorTrait(name=m.camera(c).name, kind="camera", hz=5.0, body=m.body(root).name) for c in range(m.ncam) if m.camera(c).name])


def _arm(m, d, root: int, joints: dict[str, int], arm: list[str], fingers: list[str]) -> ManipulatorTrait:
    """The hand is the last joint's body, and the reach what it gets to with the joints turned at random."""
    import mujoco
    import numpy as np

    hand, rng, far = int(m.jnt_bodyid[joints[arm[-1]]]), np.random.default_rng(0), []
    site = next((m.site(s).name for s in range(m.nsite) if m.site_bodyid[s] == hand and m.site(s).name), "")
    for _ in range(200):
        for name in arm:
            j = joints[name]
            d.qpos[m.jnt_qposadr[j]] = rng.uniform(*(m.jnt_range[j] if m.jnt_limited[j] else (-np.pi, np.pi)))
        mujoco.mj_kinematics(m, d)
        far.append(float(np.linalg.norm((d.site(site).xpos if site else d.xpos[hand]) - d.xpos[root])))
    return ManipulatorTrait(name="arm", dof=len(arm), reach_m=round(max(0.05, max(far)), 3), reach_min_m=round(min(far), 3),
                            gripper_max_m=0.06 if fingers else None, ee_body=m.body(hand).name, ee_site=site, joints=arm, gripper_joints=fingers)
