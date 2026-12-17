"""Tests for Phase 4.1: composable RobotTraits schema & direct MjModel kinematic/reach/settling probing."""

from __future__ import annotations

import mujoco

from rtb.mujoco.probe import infer_traits, probe_mjmodel
from rtb.mujoco.robots import adapter_for
from rtb.robots.traits import BUILTIN_TRAITS, ManipulatorTrait, RobotTraits, traits_for


def test_builtin_traits_cover_all_7_robots_and_synthesize_capabilities():
    assert set(BUILTIN_TRAITS) == {"turtlebot3", "crazyflie", "lekiwi", "microduck", "pupper", "so101", "b601"}

    cf = traits_for("crazyflie")
    assert {"base.flight", "base.planar", "locomotion.rotor"}.issubset(cf.capabilities())
    assert cf.supports_block("go") and not cf.supports_block("pickup")

    so = traits_for("so101")
    assert {"arm.ee", "gripper.parallel"}.issubset(so.capabilities())
    assert "base.planar" not in so.capabilities()
    assert so.supports_block("pickup") and so.supports_block("place")

    lk = traits_for("lekiwi")
    assert {"base.planar", "arm.ee", "gripper.parallel", "locomotion.omni"}.issubset(lk.capabilities())
    assert lk.supports_block("carry") and lk.supports_block("place")

    # Composable bimanual humanoid trait synthesizes arm.bimanual automatically
    humanoid = RobotTraits(
        name="demo_humanoid",
        locomotion={"kind": "legged", "max_speed_mps": 0.8, "max_yaw_rate_rad_s": 1.5},
        manipulators=[
            ManipulatorTrait(name="left_arm", dof=6, reach_m=0.6, gripper_max_m=0.08),
            ManipulatorTrait(name="right_arm", dof=6, reach_m=0.6, gripper_max_m=0.08),
        ],
    )
    assert {"base.planar", "arm.ee", "arm.bimanual", "gripper.parallel"}.issubset(humanoid.capabilities())


def test_probe_mjmodel_measures_real_kits_and_infers_traits():
    # Probe SO-101 arm directly from MuJoCo spec
    spec_arm = mujoco.MjSpec()
    adapter_for("so101").build(spec_arm, "", (0.0, 0.0, 0.0), 0.0)
    probe_arm = probe_mjmodel(spec_arm, settle_s=0.1, reach_samples=120)
    assert probe_arm.fixed_base is True
    assert probe_arm.stable is True
    assert probe_arm.total_mass_kg > 0.1
    assert probe_arm.reach_max_m > 0.20
    inferred_arm = infer_traits("so101_probed", probe_arm)
    assert inferred_arm.locomotion.kind == "none"
    assert len(inferred_arm.manipulators) == 1
    assert "arm.ee" in inferred_arm.capabilities()

    # Probe an Ackermann car MJCF directly
    ackermann_xml = """
    <mujoco model="mini_car">
      <option timestep="0.002"/>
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
    </mujoco>
    """
    probe_car = probe_mjmodel(mujoco.MjSpec.from_string(ackermann_xml), settle_s=0.2, reach_samples=20)
    assert probe_car.fixed_base is False
    assert probe_car.total_mass_kg > 3.0
    assert probe_car.footprint_radius_m > 0.20
    inferred_car = infer_traits("mini_car", probe_car)
    assert inferred_car.locomotion.kind == "ackermann"
    assert "locomotion.ackermann" in inferred_car.capabilities()
