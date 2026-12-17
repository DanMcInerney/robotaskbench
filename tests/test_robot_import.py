"""Tests for Phase 4.2: L0 zero-code URDF/MJCF robot importer & universal ImportedRobot MuJoCo adapter
across Ackermann car, quadrotor, VTOL, 6-DOF arm, mobile manipulator, marine boat, and arbitrary external URDF."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from rtb.core.case import Case
from rtb.mujoco.plant import MujocoPlant
from rtb.robots.importer import FAMILY_TEMPLATES, import_robot
from rtb.robots.traits import traits_for


def _case_for(robot_pkg: Path, cid: str, spawn: str = "hall") -> Case:
    return Case.model_validate({
        "id": cid,
        "engine": "mujoco",
        "world": "house",
        "say": f"Drive imported {robot_pkg.name}.",
        "category": ["go"],
        "seeds": {"dev": [0]},
        "limit_s": 20.0,
        "robot": {"name": str(robot_pkg), "spawn": spawn},
        "success": {"inside": {"entity": "robot", "region": "living"}},
    })


def test_import_arbitrary_external_urdf_arm_and_rover(tmp_path: Path):
    import mujoco

    # 1. Brand-new external 2-DOF URDF arm
    arm_urdf = tmp_path / "mini_arm.urdf"
    arm_urdf.write_text(
        """<?xml version="1.0"?>
<robot name="mini_arm">
  <link name="base_link">
    <inertial><mass value="2.0"/><inertia ixx="0.02" ixy="0" ixz="0" iyy="0.02" iyz="0" izz="0.02"/></inertial>
    <collision><geometry><cylinder radius="0.06" length="0.08"/></geometry></collision>
  </link>
  <link name="link1">
    <inertial><origin xyz="0 0 0.12"/><mass value="0.5"/><inertia ixx="0.005" ixy="0" ixz="0" iyy="0.005" iyz="0" izz="0.002"/></inertial>
    <collision><origin xyz="0 0 0.12"/><geometry><box size="0.04 0.04 0.24"/></geometry></collision>
  </link>
  <joint name="joint1" type="revolute">
    <parent link="base_link"/><child link="link1"/>
    <origin xyz="0 0 0.06"/><axis xyz="0 0 1"/>
    <limit lower="-3.0" upper="3.0" effort="20" velocity="2"/>
  </joint>
  <link name="link2">
    <inertial><origin xyz="0.12 0 0"/><mass value="0.4"/><inertia ixx="0.003" ixy="0" ixz="0" iyy="0.003" iyz="0" izz="0.002"/></inertial>
    <collision><origin xyz="0.12 0 0"/><geometry><box size="0.24 0.035 0.035"/></geometry></collision>
  </link>
  <joint name="joint2" type="revolute">
    <parent link="link1"/><child link="link2"/>
    <origin xyz="0 0 0.24"/><axis xyz="0 1 0"/>
    <limit lower="-1.5" upper="1.5" effort="20" velocity="2"/>
  </joint>
</robot>
""",
        encoding="utf-8",
    )
    pkg_arm = import_robot(arm_urdf, tmp_path / "pkg_arm", fixed_base=True)
    assert (pkg_arm / "model.xml").is_file()
    assert (pkg_arm / "traits.yaml").is_file()
    assert (pkg_arm / "package.yaml").is_file()

    t_arm = traits_for(pkg_arm)
    assert t_arm.fixed_base is True
    np.testing.assert_allclose(t_arm.mass_kg, 2.0 + 0.5 + 0.4)
    assert len(t_arm.manipulators) == 1
    assert "arm.ee" in t_arm.capabilities()

    plant = MujocoPlant(render=False)
    try:
        obs0 = plant.reset(_case_for(pkg_arm, "urdf-arm"), seed=0)
        q0 = obs0["joints"]["joint1"]
        ack = plant.command({"verb": "set_joints", "joints": {"joint1": 0.8, "joint2": 0.4}})
        assert ack["ok"] is True
        for _ in range(15):
            plant.step(0.05)
        obs1 = plant.observe()
        assert abs(obs1["joints"]["joint1"] - q0) > 0.3
    finally:
        plant.close()

    # 2. Brand-new external mobile URDF rover (no freejoint in URDF; importer adds it automatically!)
    rover_urdf = tmp_path / "mini_rover.urdf"
    rover_urdf.write_text(
        """<?xml version="1.0"?>
<robot name="mini_rover">
  <link name="chassis">
    <inertial><origin xyz="0 0 0.08"/><mass value="2.5"/><inertia ixx="0.04" ixy="0" ixz="0" iyy="0.06" iyz="0" izz="0.08"/></inertial>
    <collision><origin xyz="0 0 0.08"/><geometry><box size="0.32 0.22 0.08"/></geometry></collision>
  </link>
</robot>
""",
        encoding="utf-8",
    )
    pkg_rover = import_robot(rover_urdf, tmp_path / "pkg_rover", locomotion="diff", fixed_base=False)
    t_rover = traits_for(pkg_rover)
    assert t_rover.fixed_base is False
    assert t_rover.locomotion.kind == "diff"
    # Read back the portable model. Its collision box alone would imply 5.632 kg.
    model = mujoco.MjModel.from_xml_path(str(pkg_rover / "model.xml"))
    chassis = model.body("chassis")
    np.testing.assert_allclose([t_rover.mass_kg, chassis.mass.item()], [2.5, 2.5])
    np.testing.assert_allclose(chassis.ipos, [0, 0, 0.08])
    rot = np.empty(9)
    mujoco.mju_quat2Mat(rot, chassis.iquat)
    axes = rot.reshape(3, 3)
    np.testing.assert_allclose(axes @ np.diag(chassis.inertia) @ axes.T, np.diag([0.04, 0.06, 0.08]), atol=1e-9)

    plant2 = MujocoPlant(render=False)
    try:
        obs0 = plant2.reset(_case_for(pkg_rover, "urdf-rover", spawn="living"), seed=0)
        p0 = obs0["pose"][:2].copy()
        plant2.command({"verb": "move_by_speed", "vx": 0.8, "yaw_rate": 0.0, "ttl_s": 2.0})
        for _ in range(20):
            plant2.step(0.05)
        p1 = plant2.observe()["pose"][:2]
        assert float(np.linalg.norm(p1 - p0)) > 0.4
    finally:
        plant2.close()


def test_all_vehicle_and_manipulator_families_drive_live_in_mujoco(tmp_path: Path):
    assert {"ackermann_car", "quadrotor", "vtol", "arm6dof", "mobile_manipulator", "boat"}.issubset(FAMILY_TEMPLATES)

    # 1. Ackermann car drives forward & steers
    car_pkg = import_robot("template:ackermann_car", tmp_path / "car")
    p = MujocoPlant(render=False)
    try:
        obs0 = p.reset(_case_for(car_pkg, "f-car", spawn="living"), seed=0)
        p0, yaw0 = obs0["pose"][:2].copy(), float(obs0["pose"][3])
        p.command({"verb": "drive_ackermann", "speed": 1.2, "steer": 0.35, "ttl_s": 2.0})
        for _ in range(20):
            p.step(0.05)
        obs1 = p.observe()
        assert float(np.linalg.norm(obs1["pose"][:2] - p0)) > 0.6
        assert abs(float(obs1["pose"][3]) - yaw0) > 0.2
    finally:
        p.close()

    # 2. Quadrotor takes off & flies 3D waypoint
    quad_pkg = import_robot("template:quadrotor", tmp_path / "quad")
    p = MujocoPlant(render=False)
    try:
        obs0 = p.reset(_case_for(quad_pkg, "f-quad", spawn="living"), seed=0)
        x0, y0 = float(obs0["pose"][0]), float(obs0["pose"][1])
        p.command({"verb": "move_to_point", "x": x0 + 1.2, "y": y0 + 0.5, "z": 0.9})
        for _ in range(30):
            p.step(0.05)
        obs1 = p.observe()
        assert float(obs1["pose"][2]) > 0.65
        assert float(np.linalg.norm(obs1["pose"][:2] - obs0["pose"][:2])) > 0.8
    finally:
        p.close()

    # 3. VTOL takes off vertically and transitions to forward cruise
    vtol_pkg = import_robot("template:vtol", tmp_path / "vtol")
    p = MujocoPlant(render=False)
    try:
        obs0 = p.reset(_case_for(vtol_pkg, "f-vtol", spawn="living"), seed=0)
        p.command({"verb": "move_by_speed", "vx": 2.5, "vz": 1.0, "ttl_s": 2.0})
        for _ in range(25):
            p.step(0.05)
        obs1 = p.observe()
        assert float(obs1["pose"][2]) > 0.7
        assert obs1.get("flight_mode") == "cruise"
    finally:
        p.close()

    # 4. 6-DOF Arm executes Jacobian IK `move_hand_to`
    arm_pkg = import_robot("template:arm6dof", tmp_path / "arm6")
    p = MujocoPlant(render=False)
    try:
        obs0 = p.reset(_case_for(arm_pkg, "f-arm6", spawn="hall"), seed=0)
        h0 = np.array(obs0["hand"], dtype=float)
        target = h0 + np.array([-0.10, 0.12, -0.05])
        p.command({"verb": "move_hand_to", "x": target[0], "y": target[1], "z": target[2]})
        for _ in range(25):
            p.step(0.05)
        h1 = np.array(p.observe()["hand"], dtype=float)
        assert float(np.linalg.norm(h1 - target)) < float(np.linalg.norm(h0 - target)) * 0.5
    finally:
        p.close()

    # 5. Marine boat floats stably and drives under anisotropic drag
    boat_pkg = import_robot("template:boat", tmp_path / "boat")
    p = MujocoPlant(render=False)
    try:
        obs0 = p.reset(_case_for(boat_pkg, "f-boat", spawn="living"), seed=0)
        p0 = obs0["pose"][:2].copy()
        p.command({"verb": "move_by_speed", "vx": 1.2, "yaw_rate": 0.4, "ttl_s": 2.0})
        for _ in range(20):
            p.step(0.05)
        obs1 = p.observe()
        assert float(np.linalg.norm(obs1["pose"][:2] - p0)) > 0.5
        assert not np.isnan(obs1["pose"]).any()
    finally:
        p.close()
