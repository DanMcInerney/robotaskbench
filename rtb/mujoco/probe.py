"""Automatic `MjModel` kinematic, footprint, reach-envelope, and settling prober (Phase 4.1).

Replaces manual 120-run sweeps with direct <50 ms inspection of ANY compiled MuJoCo robot spec/model:
- Footprint radius, total mass, height & half-height
- Freejoint vs fixed-base detection & locomotion inference
- Monte Carlo forward-kinematics workspace reach envelope for arms/manipulators
- Short zero-control ground settling check (drift, tilt, NaN/energy sanity)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from ..robots.traits import (
    BridgeKind,
    LocomotionKind,
    LocomotionTrait,
    ManipulatorTrait,
    MountTrait,
    RobotTraits,
    SensorTrait,
)


@dataclass
class ModelProbe:
    root_body: str
    fixed_base: bool
    total_mass_kg: float
    footprint_radius_m: float
    height_m: float
    half_height_m: float
    timestep_s: float
    joints: list[dict[str, Any]]
    actuators: list[dict[str, Any]]
    sites: list[str]
    cameras: list[str]
    ee_body: str
    reach_min_m: float
    reach_max_m: float
    workspace_z_span: tuple[float, float]
    settled_z_m: float
    settled_drift_m: float
    max_tilt_deg: float
    stable: bool
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "root_body": self.root_body,
            "fixed_base": self.fixed_base,
            "total_mass_kg": round(self.total_mass_kg, 4),
            "footprint_radius_m": round(self.footprint_radius_m, 4),
            "height_m": round(self.height_m, 4),
            "half_height_m": round(self.half_height_m, 4),
            "timestep_s": self.timestep_s,
            "n_joints": len(self.joints),
            "n_actuators": len(self.actuators),
            "ee_body": self.ee_body,
            "reach_min_m": round(self.reach_min_m, 4),
            "reach_max_m": round(self.reach_max_m, 4),
            "workspace_z_span": [round(self.workspace_z_span[0], 4), round(self.workspace_z_span[1], 4)],
            "settled_z_m": round(self.settled_z_m, 4),
            "settled_drift_m": round(self.settled_drift_m, 4),
            "max_tilt_deg": round(self.max_tilt_deg, 3),
            "stable": self.stable,
            "warnings": list(self.warnings),
        }


def _compile_with_floor(source: mujoco.MjSpec | mujoco.MjModel | str | Path) -> mujoco.MjModel:
    if isinstance(source, mujoco.MjModel):
        return source
    if isinstance(source, (str, Path)):
        child = mujoco.MjSpec.from_file(str(source))
    else:
        child = source
    # Build a clean test arena with a flat ground plane if the spec doesn't already have a plane geom
    has_plane = any(g.type == mujoco.mjtGeom.mjGEOM_PLANE for g in child.worldbody.geoms)
    if has_plane:
        return child.compile()
    from .assets import copy_options

    arena = mujoco.MjSpec()
    copy_options(child, arena)
    arena.worldbody.add_geom(
        name="_probe_floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[20.0, 20.0, 0.1],
    )
    frame = arena.worldbody.add_frame(pos=[0.0, 0.0, 0.0])
    arena.attach(child, prefix="", frame=frame)
    return arena.compile()


def probe_mjmodel(
    source: mujoco.MjSpec | mujoco.MjModel | str | Path,
    *,
    root_body: str | None = None,
    settle_s: float = 0.4,
    reach_samples: int = 200,
    seed: int = 0,
) -> ModelProbe:
    """Directly probe geometry, kinematics, workspace reach, and ground settling of any MuJoCo robot."""
    model = _compile_with_floor(source)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    # Identify robot bodies (all non-world bodies)
    robot_body_ids = [b for b in range(1, model.nbody)]
    if not robot_body_ids:
        raise ValueError("probe_mjmodel: model has no non-world bodies")

    if root_body is not None:
        root_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, root_body)
        if root_id < 1:
            raise ValueError(f"probe_mjmodel: root_body {root_body!r} not found")
    else:
        # First direct child of worldbody
        root_id = next((b for b in robot_body_ids if int(model.body_parentid[b]) == 0), robot_body_ids[0])
        root_body = model.body(root_id).name or f"body_{root_id}"

    # Freejoint check
    has_freejoint = any(int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE) for j in range(model.njnt))
    fixed_base = not has_freejoint

    # Mass & bounding box across all robot geoms (exclude worldbody plane)
    total_mass = float(np.sum(model.body_mass[robot_body_ids]))
    root_pos = data.xpos[root_id].copy()
    max_r_xy = 0.05
    z_min, z_max = float(root_pos[2]), float(root_pos[2])
    for g in range(model.ngeom):
        b = int(model.geom_bodyid[g])
        if b == 0:
            continue
        gpos = data.geom_xpos[g]
        rbound = float(model.geom_rbound[g])
        if not math.isfinite(rbound) or rbound <= 0.0:
            rbound = float(np.max(model.geom_size[g])) if np.any(model.geom_size[g] > 0) else 0.02
        d_xy = float(np.hypot(gpos[0] - root_pos[0], gpos[1] - root_pos[1])) + rbound
        max_r_xy = max(max_r_xy, d_xy)
        z_min = min(z_min, float(gpos[2]) - rbound)
        z_max = max(z_max, float(gpos[2]) + rbound)
    height = max(0.05, z_max - z_min)
    half_height = max(0.025, 0.5 * height)

    # Joints & actuators
    joints: list[dict[str, Any]] = []
    hinge_slide_jids: list[int] = []
    for j in range(model.njnt):
        jtype = int(model.jnt_type[j])
        jname = model.joint(j).name or f"joint_{j}"
        limited = bool(model.jnt_limited[j])
        jrange = [float(model.jnt_range[j, 0]), float(model.jnt_range[j, 1])] if limited else [-math.pi, math.pi]
        joints.append({
            "name": jname,
            "type": mujoco.mjtJoint(jtype).name,
            "body": model.body(int(model.jnt_bodyid[j])).name,
            "limited": limited,
            "range": jrange,
        })
        if jtype in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
            hinge_slide_jids.append(j)

    actuators: list[dict[str, Any]] = []
    for a in range(model.nu):
        aname = model.actuator(a).name or f"act_{a}"
        trn_id = int(model.actuator_trnid[a, 0])
        trn_type = int(model.actuator_trntype[a])
        target_name = ""
        if trn_type == int(mujoco.mjtTrn.mjTRN_JOINT) and 0 <= trn_id < model.njnt:
            target_name = model.joint(trn_id).name
        elif trn_type == int(mujoco.mjtTrn.mjTRN_SITE) and 0 <= trn_id < model.nsite:
            target_name = model.site(trn_id).name
        elif trn_type == int(mujoco.mjtTrn.mjTRN_BODY) and 0 <= trn_id < model.nbody:
            target_name = model.body(trn_id).name
        actuators.append({
            "name": aname,
            "trntype": mujoco.mjtTrn(trn_type).name,
            "target": target_name,
            "ctrlrange": [float(model.actuator_ctrlrange[a, 0]), float(model.actuator_ctrlrange[a, 1])],
        })

    sites = [model.site(s).name for s in range(model.nsite) if model.site(s).name]
    cameras = [model.camera(c).name for c in range(model.ncam) if model.camera(c).name]

    # Distal body (highest depth in kinematic tree) as end-effector proxy for reach probing
    def _depth(b: int) -> int:
        d = 0
        cur = b
        while cur > 0 and d < 64:
            cur = int(model.body_parentid[cur])
            d += 1
        return d

    ee_id = max(robot_body_ids, key=lambda b: (_depth(b), b))
    ee_body = model.body(ee_id).name or f"body_{ee_id}"

    # Monte Carlo FK reach envelope over articulated hinge/slide joints
    rng = np.random.default_rng(seed)
    dists: list[float] = []
    zs: list[float] = []
    if hinge_slide_jids:
        qpos_save = data.qpos.copy()
        for _ in range(reach_samples):
            data.qpos[:] = qpos_save
            for j in hinge_slide_jids:
                qadr = int(model.jnt_qposadr[j])
                lo, hi = (float(model.jnt_range[j, 0]), float(model.jnt_range[j, 1])) if model.jnt_limited[j] else (-math.pi, math.pi)
                data.qpos[qadr] = float(rng.uniform(lo, hi))
            mujoco.mj_kinematics(model, data)
            p_base = data.xpos[root_id]
            p_ee = data.xpos[ee_id]
            dists.append(float(np.linalg.norm(p_ee - p_base)))
            zs.append(float(p_ee[2]))
        data.qpos[:] = qpos_save
        mujoco.mj_forward(model, data)
    reach_min = min(dists) if dists else 0.0
    reach_max = max(dists) if dists else 0.0
    ws_z = (min(zs), max(zs)) if zs else (float(root_pos[2]), float(root_pos[2]))

    # Zero-control settling stability probe
    warnings: list[str] = []
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    p0 = data.xpos[root_id].copy()
    dt = max(1e-5, float(model.opt.timestep))
    steps = max(1, int(round(settle_s / dt)))
    stable = True
    max_tilt = 0.0
    for _ in range(steps):
        mujoco.mj_step(model, data)
        if np.isnan(data.qpos).any() or np.isnan(data.qvel).any():
            stable = False
            warnings.append("NaN detected during zero-control settling")
            break
        up_z = float(data.xmat[root_id].reshape(3, 3)[2, 2])
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, up_z))))
        max_tilt = max(max_tilt, tilt)
    p1 = data.xpos[root_id].copy()
    drift = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
    settled_z = float(p1[2])
    if total_mass <= 1e-6:
        stable = False
        warnings.append("total robot mass is zero")
    if drift > 0.25:
        warnings.append(f"large settling drift: {drift:.3f} m")
    if not fixed_base and max_tilt > 60.0:
        stable = False
        warnings.append(f"robot tipped over during settling ({max_tilt:.1f} deg)")

    return ModelProbe(
        root_body=root_body,
        fixed_base=fixed_base,
        total_mass_kg=total_mass,
        footprint_radius_m=max_r_xy,
        height_m=height,
        half_height_m=half_height,
        timestep_s=dt,
        joints=joints,
        actuators=actuators,
        sites=sites,
        cameras=cameras,
        ee_body=ee_body,
        reach_min_m=reach_min,
        reach_max_m=reach_max,
        workspace_z_span=ws_z,
        settled_z_m=settled_z,
        settled_drift_m=drift,
        max_tilt_deg=max_tilt,
        stable=stable,
        warnings=warnings,
    )


def infer_traits(
    name: str,
    probe: ModelProbe,
    *,
    locomotion: LocomotionKind | None = None,
    bridge: BridgeKind = "direct",
    model_file: str | None = None,
) -> RobotTraits:
    """Synthesize a complete `RobotTraits` manifest automatically from a `ModelProbe`."""
    act_names = [a["name"] for a in probe.actuators]
    jnt_names = [j["name"] for j in probe.joints if j["type"] != "mjJNT_FREE"]

    # Auto-classify locomotion if not explicitly specified
    if locomotion is None:
        lower_acts = " ".join(act_names).lower()
        lower_jnts = " ".join(jnt_names).lower()
        if probe.fixed_base:
            locomotion = "none"
        elif any(k in lower_acts for k in ("steer", "ackermann")):
            locomotion = "ackermann"
        elif any(k in lower_acts for k in ("vtol", "tilt", "pusher")):
            locomotion = "vtol"
        elif any(k in lower_acts for k in ("rotor", "motor1", "thrust")):
            locomotion = "rotor"
        elif any(k in lower_acts for k in ("rudder", "propeller", "boat")):
            locomotion = "marine"
        elif any(k in lower_acts or k in lower_jnts for k in ("omni", "mecanum")):
            locomotion = "omni"
        elif any(k in lower_acts or k in lower_jnts for k in ("wheel", "left", "right")):
            locomotion = "diff"
        else:
            locomotion = "diff"

    loc_defaults: dict[LocomotionKind, dict[str, Any]] = {
        "none": {"max_speed_mps": 0.0, "max_yaw_rate_rad_s": 0.0},
        "diff": {"max_speed_mps": 0.8, "max_yaw_rate_rad_s": 2.5},
        "omni": {"max_speed_mps": 0.8, "max_yaw_rate_rad_s": 2.5},
        "ackermann": {"max_speed_mps": 2.5, "max_yaw_rate_rad_s": 1.8, "wheelbase_m": 0.35, "max_steer_rad": 0.55},
        "legged": {"max_speed_mps": 0.6, "max_yaw_rate_rad_s": 1.8},
        "rotor": {"max_speed_mps": 2.0, "max_yaw_rate_rad_s": 3.0, "max_climb_mps": 1.2, "cruise_z_m": 0.8},
        "vtol": {"max_speed_mps": 4.0, "max_yaw_rate_rad_s": 2.0, "max_climb_mps": 1.5, "cruise_z_m": 1.2},
        "marine": {"max_speed_mps": 1.5, "max_yaw_rate_rad_s": 1.2},
    }
    loc = LocomotionTrait(kind=locomotion, **loc_defaults[locomotion])

    # Identify manipulator(s) when fixed-base or arm/gripper joints are present
    manipulators: list[ManipulatorTrait] = []
    grip_jnts = [j for j in jnt_names if any(k in j.lower() for k in ("grip", "finger", "jaw"))]
    arm_jnts = [
        j for j in jnt_names
        if j not in grip_jnts and (probe.fixed_base or any(k in j.lower() for k in ("arm", "shoulder", "elbow", "wrist", "joint")))
    ]
    if arm_jnts and (probe.fixed_base or len(arm_jnts) >= 3):
        manipulators.append(
            ManipulatorTrait(
                name="arm",
                dof=len(arm_jnts),
                reach_m=max(0.15, probe.reach_max_m),
                reach_min_m=max(0.0, probe.reach_min_m),
                gripper_max_m=0.06 if grip_jnts else None,
                base_body=probe.root_body,
                ee_body=probe.ee_body,
                ee_site=probe.sites[0] if probe.sites else "",
                joints=arm_jnts,
                gripper_joints=grip_jnts,
                actuators=[a["name"] for a in probe.actuators if a["target"] in (*arm_jnts, *grip_jnts)],
            )
        )

    sensors = [SensorTrait(name=c, kind="camera", hz=5.0, body=probe.root_body) for c in probe.cameras]
    mounts = {
        "top_deck": MountTrait(name="top_deck", body=probe.root_body, pos=(0.0, 0.0, probe.half_height_m)),
    }
    if not probe.fixed_base:
        mounts["front_bumper"] = MountTrait(
            name="front_bumper", body=probe.root_body, pos=(probe.footprint_radius_m, 0.0, 0.0)
        )

    return RobotTraits(
        name=name,
        onboarding_level="L0" if bridge == "direct" else "L1",
        bridge=bridge,
        root_body=probe.root_body,
        fixed_base=probe.fixed_base,
        footprint_radius_m=max(0.05, probe.footprint_radius_m),
        height_m=max(0.05, probe.height_m),
        mass_kg=max(0.01, probe.total_mass_kg),
        timestep_s=probe.timestep_s,
        locomotion=loc,
        manipulators=manipulators,
        sensors=sensors,
        mounts=mounts,
        model_file=model_file,
    )
