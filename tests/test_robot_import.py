"""A robot that is data, a model and its traits: imported from a URDF or a template, driven, and told what it can do."""

import shutil
from pathlib import Path

import mujoco
import numpy as np
import pytest
from compiles import Compiles

from rtb.core.case import Case, load_case
from rtb.mujoco.plant import MujocoPlant
from rtb.mujoco.robots import adapter_for
from rtb.mujoco.robots.imported import ImportedRobot
from rtb.robots.importer import FAMILY_TEMPLATES, guess, import_robot
from rtb.robots.traits import RobotTraits, traits_for

ARM = """<?xml version="1.0"?>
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
"""
ROVER = """<?xml version="1.0"?>
<robot name="mini_rover">
  <link name="chassis">
    <inertial><origin xyz="0 0 0.08"/><mass value="2.5"/><inertia ixx="0.04" ixy="0" ixz="0" iyy="0.06" iyz="0" izz="0.08"/></inertial>
    <collision><origin xyz="0 0 0.08"/><geometry><box size="0.32 0.22 0.08"/></geometry></collision>
  </link>
</robot>
"""
WHEEL = """
  <link name="{side}_wheel">
    <inertial><mass value="0.2"/><inertia ixx="0.0003" ixy="0" ixz="0" iyy="0.0005" iyz="0" izz="0.0003"/></inertial>
    <collision><geometry><cylinder radius="0.07" length="0.03"/></geometry></collision>
  </link>
  <joint name="{side}_wheel_joint" type="continuous">
    <parent link="chassis"/><child link="{side}_wheel"/>
    <origin xyz="0.08 {y} 0.05" rpy="-1.5708 0 0"/><axis xyz="0 0 1"/>
  </joint>
"""
CASTER = """
  <link name="caster">
    <inertial><mass value="0.1"/><inertia ixx="0.0001" ixy="0" ixz="0" iyy="0.0001" iyz="0" izz="0.0001"/></inertial>
    <collision><geometry><sphere radius="0.03"/></geometry></collision>
  </link>
  <joint name="caster_joint" type="fixed"><parent link="chassis"/><child link="caster"/><origin xyz="-0.12 0 0.01"/></joint>
"""


@pytest.fixture
def driven():
    """`driven(package, spawn, command, seconds)`: what the robot sees at the start of a case and after the command."""
    def drive(package: Path, spawn: str, command, seconds: float) -> tuple[dict, dict]:
        case = Case.model_validate({
            "id": "imported", "engine": "mujoco", "world": "house", "say": "Drive.", "category": ["go"], "seeds": {"dev": [0]},
            "limit_s": 20.0, "robot": {"name": str(package), "spawn": spawn},
            "success": {"inside": {"entity": "robot", "region": "living"}}})
        plant = MujocoPlant(render=False)
        try:
            before = plant.reset(case, seed=0)
            before = {**before, **{k: np.array(before[k], float) for k in ("pose", "hand") if before.get(k) is not None}}
            assert plant.command(command(before))["ok"]
            for _ in range(round(seconds / 0.05)):
                plant.step(0.05)
            return before, plant.observe()
        finally:
            plant.close()
    return drive


def test_an_arm_from_a_urdf_has_its_mass_and_moves_its_joints(tmp_path, driven):
    (tmp_path / "arm.urdf").write_text(ARM, encoding="utf-8")
    package = import_robot(tmp_path / "arm.urdf", tmp_path / "arm", fixed_base=True)
    traits = traits_for(package)
    assert traits.fixed_base and len(traits.manipulators) == 1 and "arm.ee" in traits.capabilities()
    np.testing.assert_allclose(traits.mass_kg, 2.0 + 0.5 + 0.4)
    before, after = driven(package, "hall",
                           lambda _: {"verb": "set_joints", "joints": {"joint1": 0.8, "joint2": 0.4}}, 0.75)
    assert abs(after["joints"]["joint1"] - before["joints"]["joint1"]) > 0.3


def test_a_rover_from_a_urdf_keeps_its_inertia_and_drives(tmp_path, driven):
    (tmp_path / "rover.urdf").write_text(ROVER, encoding="utf-8")
    package = import_robot(tmp_path / "rover.urdf", tmp_path / "rover", locomotion="diff", fixed_base=False)
    traits = traits_for(package)
    assert not traits.fixed_base and traits.locomotion.kind == "diff"
    # Its collision box alone would imply 5.632 kg
    chassis = mujoco.MjModel.from_xml_path(str(package / "model.xml")).body("chassis")
    np.testing.assert_allclose([traits.mass_kg, chassis.mass.item()], [2.5, 2.5])
    np.testing.assert_allclose(chassis.ipos, [0, 0, 0.08])
    rot = np.empty(9)
    mujoco.mju_quat2Mat(rot, chassis.iquat)
    axes = rot.reshape(3, 3)
    np.testing.assert_allclose(axes @ np.diag(chassis.inertia) @ axes.T, np.diag([0.04, 0.06, 0.08]), atol=1e-9)
    before, after = driven(package, "living",
                           lambda _: {"verb": "move_by_speed", "vx": 0.8, "yaw_rate": 0.0, "ttl_s": 2.0}, 1.0)
    assert np.linalg.norm(after["pose"][:2] - before["pose"][:2]) > 0.4


def test_a_urdf_with_wheels_and_meshes_drives_with_nothing_said(tmp_path, driven):
    """A ROS package's: its meshes by `package://`, and its wheels known by their joints' names."""
    package = tmp_path / "a_clone"  # not by the package's own name
    (package / "urdf").mkdir(parents=True)
    (package / "meshes").mkdir()
    (package / "meshes" / "chassis.obj").write_text("v .2 0 0\nv -.1 .1 0\nv -.1 -.1 0\nv 0 0 .1\nf 1 3 2\nf 1 2 4\nf 2 3 4\nf 3 1 4\n")
    look = '<visual><geometry><mesh filename="package://mini_rover/meshes/chassis.obj"/></geometry></visual>\n  </link>\n</robot>'
    wheels = "".join(WHEEL.format(side=side, y=y) for side, y in (("left", 0.14), ("right", -0.14))) + CASTER
    (package / "urdf" / "rover.urdf").write_text(ROVER.replace("  </link>\n</robot>", look).replace("</robot>", wheels + "</robot>"), encoding="utf-8")
    robot = import_robot(package / "urdf" / "rover.urdf", tmp_path / "rover")
    shutil.rmtree(package)
    traits = traits_for(robot)
    assert not traits.fixed_base and traits.locomotion.kind == "diff"
    before, after = driven(robot, "living", lambda _: {"verb": "move_by_speed", "vx": 0.5, "yaw_rate": 0.0, "ttl_s": 2.0}, 1.5)
    yaw = before["pose"][-1]
    assert (after["pose"][:2] - before["pose"][:2]) @ [np.cos(yaw), np.sin(yaw)] > 0.4


@pytest.mark.parametrize("family, command, seconds, far_m, high_m, turned_rad", [
    ("ackermann_car", lambda _: {"verb": "drive_ackermann", "speed": 1.2, "steer": 0.35, "ttl_s": 2.0}, 1.0, 0.6, None, 0.2),
    ("quadrotor", lambda o: {"verb": "move_to_point", "x": o["pose"][0] + 1.2, "y": o["pose"][1] + 0.5, "z": 0.9}, 2.5, 0.8,
     0.65, None),
    ("vtol", lambda _: {"verb": "move_by_speed", "vx": 2.5, "vz": 1.0, "ttl_s": 2.0}, 1.25, 1.0, 0.7, None),
    ("boat", lambda _: {"verb": "move_by_speed", "vx": 1.2, "yaw_rate": 0.4, "ttl_s": 2.0}, 1.0, 0.5, None, None)])
def test_each_familys_template_moves_as_its_kind_does(tmp_path, driven, family, command, seconds, far_m, high_m, turned_rad):
    before, after = driven(import_robot(f"template:{family}", tmp_path / family), "living", command, seconds)
    assert np.linalg.norm(after["pose"][:2] - before["pose"][:2]) > far_m
    assert high_m is None or after["pose"][2] > high_m
    assert turned_rad is None or abs(after["pose"][3] - before["pose"][3]) > turned_rad


def test_an_arms_template_carries_its_hand_toward_a_point(tmp_path, driven):
    assert "mobile_manipulator" in FAMILY_TEMPLATES
    goal = np.array([-0.10, 0.12, -0.05])
    before, after = driven(import_robot("template:arm6dof", tmp_path / "arm6"), "hall",
                           lambda o: {"verb": "move_hand_to", **dict(zip("xyz", map(float, o["hand"] + goal)))}, 1.25)
    assert np.linalg.norm(np.array(after["hand"]) - before["hand"] - goal) < np.linalg.norm(goal) * 0.5


def test_a_two_armed_robot_carries_each_hand_on_its_own():
    case = load_case("suites/standard/cases/task-06-kitchen-bimanual-cleanup.yaml")
    case.robot.name = "tests/fixtures/robots/two_arms"
    plant = MujocoPlant(render=False, direct_dev=True)
    try:
        plant.reset(case, 0)
        start = {side: np.array(p, dtype=float) for side, p in plant.observe()["hands"].items()}
        for side, by, close in (("left", (0.08, 0.04, -0.06), True), ("right", (-0.08, -0.04, -0.04), False)):
            goal = dict(zip("xyz", map(float, start[side] + by)))
            assert plant.command({"verb": "move_hand_to", "arm": side, **goal})["ok"]
            assert plant.command({"verb": "grip", "arm": side, "close": close})["ok"]
        for _ in range(20):
            plant.step(0.05)
        seen = plant.observe()
        assert all(np.linalg.norm(seen["hands"][side] - p) > 0.05 for side, p in start.items())
        assert seen["joints"]["left/left_finger"] < 0.018 and seen["joints"]["right/left_finger"] > 0.025
    finally:
        plant.close()


def test_a_changed_model_is_compiled_again_whatever_the_cache_holds(tmp_path, monkeypatch):
    monkeypatch.setenv("RTB_CACHE", str(tmp_path / "cache"))
    rover = Path("tests/fixtures/robots/custom_rover")
    package = shutil.copytree(rover, tmp_path / "custom")
    case = load_case(rover / "parking.yaml").with_robot(str(package))

    def chassis_mass():  # from the compiled model, in memory or on disk
        plant = MujocoPlant(render=False, direct_dev=True)
        try:
            plant.reset(case, 0)
            return float(plant.model.body_mass[plant.body("robot").view.root])
        finally:
            plant.close()

    compiles = Compiles(monkeypatch)
    original = chassis_mass()
    model = package / "model.xml"
    model.write_text(model.read_text().replace('mass="14.0"', 'mass="42.0"'))
    assert chassis_mass() == pytest.approx(original + 28)
    assert chassis_mass() == pytest.approx(original + 28)
    assert compiles.count == 2
    compiles.new_process()
    assert chassis_mass() == pytest.approx(original + 28)
    assert compiles.count == 2
    model.write_text(model.read_text().replace('mass="42.0"', 'mass="24.0"'))
    compiles.new_process()
    assert chassis_mass() == pytest.approx(original + 10)
    assert compiles.count == 3


def test_what_a_robot_can_do_follows_from_its_parts():
    assert {"base.flight", "base.planar", "locomotion.rotor"} <= traits_for("suites/standard/robots/holybro_x500").capabilities()
    arm = {"dof": 6, "reach_m": 0.6, "gripper_max_m": 0.08}
    humanoid = RobotTraits(name="humanoid", locomotion={"kind": "legged", "max_speed_mps": 0.8, "max_yaw_rate_rad_s": 1.5},
                           manipulators=[{"name": "left_arm", **arm}, {"name": "right_arm", **arm}])
    assert {"base.planar", "arm.ee", "arm.bimanual", "gripper.parallel"} <= humanoid.capabilities()


def test_a_legged_robot_rtb_has_no_walk_for_refuses_to_move_and_says_why():
    dog = ImportedRobot(RobotTraits(name="dog", locomotion={"kind": "legged", "max_speed_mps": 0.8, "max_yaw_rate_rad_s": 1.5}))
    for verb in ("move_by_speed", "move_to_point"):
        assert "no walk for this robot" in dog.refuse({"verb": verb}, dog.capabilities)
    assert dog.refuse({"verb": "set_joints"}, dog.capabilities) is None


def test_a_robots_traits_are_guessed_from_its_model():
    spec = mujoco.MjSpec()
    adapter_for("so101").build(spec, "", (0.0, 0.0, 0.0), 0.0)
    arm = guess(spec, "so101_guessed")
    assert arm.fixed_base and arm.locomotion.kind == "none"
    assert arm.mass_kg > 0.1 and arm.manipulators[0].reach_m > 0.20
    assert "arm.ee" in arm.capabilities()

    car = guess(mujoco.MjSpec.from_string("""
    <mujoco model="mini_car">
      <worldbody>
        <body name="chassis" pos="0 0 0.12">
          <freejoint name="root"/>
          <geom type="box" size="0.22 0.12 0.05" mass="3.0"/>
          <body name="wheel_fl" pos="0.16 0.13 -0.05">
            <joint name="steer_fl" type="hinge" axis="0 0 1" limited="true" range="-0.5 0.5"/>
            <geom type="cylinder" size="0.05 0.02" euler="90 0 0" mass="0.2"/>
          </body>
          <body name="wheel_rl" pos="-0.16 0.13 -0.05">
            <joint name="drive_rl" type="hinge" axis="0 1 0"/>
            <geom type="cylinder" size="0.05 0.02" euler="90 0 0" mass="0.2"/>
          </body>
        </body>
      </worldbody>
      <actuator>
        <position name="steer_act" joint="steer_fl" kp="20"/>
        <velocity name="drive_act" joint="drive_rl" kv="5"/>
      </actuator>
    </mujoco>"""), "mini_car")
    assert not car.fixed_base and car.locomotion.kind == "ackermann"
    assert car.mass_kg > 3.0 and 0.20 < car.footprint_radius_m < 0.35
