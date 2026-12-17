"""L0 zero-code robot importer (`rtb robot import`): converts arbitrary URDF, MJCF, Menagerie models,
or built-in vehicle family templates into portable RTB robot packages (`model.xml` + `traits.yaml` + `package.yaml`)."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import yaml

from .traits import BridgeKind, LocomotionKind, RobotTraits

# Built-in procedural MJCF templates covering every major vehicle & manipulator family (zero external downloads).
FAMILY_TEMPLATES: dict[str, dict[str, Any]] = {
    "microros_esp32_car": {
        "locomotion": "diff",
        "traits_override": {
            "footprint_radius_m": 0.145,
            "height_m": 0.165,
            "mass_kg": 1.45,
            "locomotion": {
                "kind": "diff",
                "max_speed_mps": 0.55,
                "max_yaw_rate_rad_s": 1.85,
                "track_m": 0.196,
                "actuators": {"wheel_radius_m": 0.032},
            },
            "sensors": [
                {
                    "name": "front",
                    "kind": "camera",
                    "hz": 5.0,
                    "body": "chassis",
                    "extra": {
                        "pos": [0.055, 0.0, 0.082],
                        "pitch_deg": 17.5,
                        "yaw_deg": 0.0,
                        "fovy": 68.0,
                        "width": 640,
                        "height": 480,
                    },
                },
                {
                    "name": "lidar",
                    "kind": "lidar",
                    "hz": 10.0,
                    "body": "chassis",
                    "extra": {"pos": [-0.015, 0.0, 0.095], "rays": 360, "range_max": 10.0},
                },
            ],
        },
        "xml": """<mujoco model="microros_esp32_car">
  <compiler angle="radian"/>
  <option timestep="0.002" integrator="implicitfast" cone="elliptic" iterations="50"/>
  <asset>
    <material name="m_pla_shell" rgba="0.80 0.82 0.80 1" roughness="0.46" metallic="0.04"/>
    <material name="m_pla_deck" rgba="0.72 0.75 0.74 1" roughness="0.44" metallic="0.05"/>
    <material name="m_tire_rubber" rgba="0.11 0.11 0.12 1" roughness="0.86" metallic="0.02"/>
    <material name="m_wheel_hub" rgba="0.74 0.76 0.80 1" roughness="0.24" metallic="0.86"/>
    <material name="m_lidar_teal" rgba="0.09 0.34 0.32 1" roughness="0.32" metallic="0.42"/>
    <material name="m_lidar_cap" rgba="0.88 0.90 0.92 1" roughness="0.18" metallic="0.72"/>
    <material name="m_cam_black" rgba="0.10 0.11 0.13 1" roughness="0.36" metallic="0.18"/>
    <material name="m_cam_lens" rgba="0.04 0.06 0.12 1" roughness="0.06" metallic="0.65"/>
    <material name="m_esp32_pcb" rgba="0.10 0.42 0.18 1" roughness="0.38" metallic="0.14"/>
  </asset>
  <worldbody>
    <body name="chassis" pos="0 0 0.052">
      <freejoint name="root"/>
      <!-- Compact 3D-printed light-grey rectangular 4WD micro-ROS ESP32 chassis -->
      <geom name="body_lower" type="box" pos="0 0 0.004" size="0.105 0.078 0.022" mass="0.85" material="m_pla_shell"/>
      <geom name="body_upper" type="box" pos="-0.008 0 0.036" size="0.072 0.072 0.016" mass="0.22" material="m_pla_deck"/>
      <!-- Subtle ESP32 green PCB peeking out the rear-right side -->
      <geom name="esp32_pcb" type="box" pos="-0.02 -0.074 0.032" size="0.042 0.008 0.018" mass="0.03" contype="0" conaffinity="0" material="m_esp32_pcb"/>
      <!-- Spinning 2D LiDAR turret on top deck -->
      <geom name="lidar_base" type="cylinder" pos="-0.015 0 0.074" size="0.032 0.022" mass="0.14" contype="0" conaffinity="0" material="m_lidar_teal"/>
      <geom name="lidar_cap" type="cylinder" pos="-0.015 0 0.098" size="0.029 0.004" mass="0.02" contype="0" conaffinity="0" material="m_lidar_cap"/>
      <!-- Inclined white camera ramp + upward-tilted (+17.5 deg) black ESP32/USB wide-angle camera module -->
      <geom name="cam_wedge" type="box" pos="0.048 0 0.056" euler="0 -0.305 0" size="0.024 0.032 0.010" mass="0.02" contype="0" conaffinity="0" material="m_pla_shell"/>
      <geom name="cam_housing" type="box" pos="0.052 0 0.076" euler="0 -0.305 0" size="0.014 0.028 0.016" mass="0.03" contype="0" conaffinity="0" material="m_cam_black"/>
      <geom name="cam_lens" type="cylinder" pos="0.066 0 0.080" euler="0 1.265 0" size="0.009 0.006" mass="0.01" contype="0" conaffinity="0" material="m_cam_lens"/>
      <site name="imu_site" pos="0 0 0.02" size="0.008"/>
      <camera name="front" pos="0.055 0 0.082" xyaxes="0 -1 0 -0.3007 0 0.9537" fovy="68"/>
      <!-- 4WD rubber wheels with metallic silver hubs -->
      <body name="wheel_fl" pos="0.066 0.098 -0.020">
        <joint name="wheel_left_front_j" type="hinge" axis="0 1 0" damping="0.06" armature="0.008"/>
        <geom name="tire_fl" type="cylinder" size="0.032 0.014" euler="1.5708 0 0" mass="0.06" friction="0.45 0.003 0.0001" material="m_tire_rubber"/>
        <geom name="hub_fl" type="cylinder" size="0.016 0.015" euler="1.5708 0 0" mass="0.01" contype="0" conaffinity="0" material="m_wheel_hub"/>
      </body>
      <body name="wheel_rl" pos="-0.066 0.098 -0.020">
        <joint name="wheel_left_rear_j" type="hinge" axis="0 1 0" damping="0.06" armature="0.008"/>
        <geom name="tire_rl" type="cylinder" size="0.032 0.014" euler="1.5708 0 0" mass="0.06" friction="0.75 0.003 0.0001" material="m_tire_rubber"/>
        <geom name="hub_rl" type="cylinder" size="0.016 0.015" euler="1.5708 0 0" mass="0.01" contype="0" conaffinity="0" material="m_wheel_hub"/>
      </body>
      <body name="wheel_fr" pos="0.066 -0.098 -0.020">
        <joint name="wheel_right_front_j" type="hinge" axis="0 1 0" damping="0.06" armature="0.008"/>
        <geom name="tire_fr" type="cylinder" size="0.032 0.014" euler="1.5708 0 0" mass="0.06" friction="0.45 0.003 0.0001" material="m_tire_rubber"/>
        <geom name="hub_fr" type="cylinder" size="0.016 0.015" euler="1.5708 0 0" mass="0.01" contype="0" conaffinity="0" material="m_wheel_hub"/>
      </body>
      <body name="wheel_rr" pos="-0.066 -0.098 -0.020">
        <joint name="wheel_right_rear_j" type="hinge" axis="0 1 0" damping="0.06" armature="0.008"/>
        <geom name="tire_rr" type="cylinder" size="0.032 0.014" euler="1.5708 0 0" mass="0.06" friction="0.75 0.003 0.0001" material="m_tire_rubber"/>
        <geom name="hub_rr" type="cylinder" size="0.016 0.015" euler="1.5708 0 0" mass="0.01" contype="0" conaffinity="0" material="m_wheel_hub"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <velocity name="wheel_left_front" joint="wheel_left_front_j" kv="0.45" forcerange="-2.0 2.0" ctrlrange="-22 22"/>
    <velocity name="wheel_left_rear" joint="wheel_left_rear_j" kv="0.45" forcerange="-2.0 2.0" ctrlrange="-22 22"/>
    <velocity name="wheel_right_front" joint="wheel_right_front_j" kv="0.45" forcerange="-2.0 2.0" ctrlrange="-22 22"/>
    <velocity name="wheel_right_rear" joint="wheel_right_rear_j" kv="0.45" forcerange="-2.0 2.0" ctrlrange="-22 22"/>
  </actuator>
</mujoco>
""",
    },
    "ackermann_car": {
        "locomotion": "ackermann",
        "xml": """<mujoco model="ackermann_car">
  <compiler angle="radian"/>
  <option timestep="0.002" integrator="implicitfast" iterations="50"/>
  <worldbody>
    <body name="chassis" pos="0 0 0.10">
      <freejoint name="root"/>
      <geom name="body_box" type="box" size="0.22 0.11 0.04" mass="3.2" rgba="0.16 0.42 0.78 1"/>
      <geom name="cabin" type="box" pos="-0.02 0 0.055" size="0.10 0.09 0.025" mass="0.3" rgba="0.85 0.90 0.96 1"/>
      <site name="imu_site" pos="0 0 0.04" size="0.01"/>
      <camera name="front" pos="0.20 0 0.07" xyaxes="0 -1 0 0 0 1" fovy="65"/>
      <body name="steer_fl" pos="0.16 0.145 -0.04">
        <joint name="steer_fl_j" type="hinge" axis="0 0 1" limited="true" range="-0.55 0.55" damping="0.8"/>
        <geom name="knuckle_fl" type="cylinder" size="0.015 0.01" contype="0" conaffinity="0" mass="0.08" rgba="0.2 0.2 0.25 1"/>
        <body name="wheel_fl" pos="0 0 0">
          <joint name="wheel_fl_j" type="hinge" axis="0 1 0" damping="0.03"/>
          <geom name="tire_fl" type="cylinder" size="0.055 0.02" euler="1.5708 0 0" mass="0.25" friction="1.05 0.005 0.0001" rgba="0.12 0.12 0.14 1"/>
        </body>
      </body>
      <body name="steer_fr" pos="0.16 -0.145 -0.04">
        <joint name="steer_fr_j" type="hinge" axis="0 0 1" limited="true" range="-0.55 0.55" damping="0.8"/>
        <geom name="knuckle_fr" type="cylinder" size="0.015 0.01" contype="0" conaffinity="0" mass="0.08" rgba="0.2 0.2 0.25 1"/>
        <body name="wheel_fr" pos="0 0 0">
          <joint name="wheel_fr_j" type="hinge" axis="0 1 0" damping="0.03"/>
          <geom name="tire_fr" type="cylinder" size="0.055 0.02" euler="1.5708 0 0" mass="0.25" friction="1.05 0.005 0.0001" rgba="0.12 0.12 0.14 1"/>
        </body>
      </body>
      <body name="wheel_rl" pos="-0.16 0.145 -0.04">
        <joint name="drive_rl_j" type="hinge" axis="0 1 0" damping="0.1"/>
        <geom name="tire_rl" type="cylinder" size="0.055 0.02" euler="1.5708 0 0" mass="0.30" friction="1.2 0.005 0.0001" rgba="0.12 0.12 0.14 1"/>
      </body>
      <body name="wheel_rr" pos="-0.16 -0.145 -0.04">
        <joint name="drive_rr_j" type="hinge" axis="0 1 0" damping="0.1"/>
        <geom name="tire_rr" type="cylinder" size="0.055 0.02" euler="1.5708 0 0" mass="0.30" friction="1.2 0.005 0.0001" rgba="0.12 0.12 0.14 1"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="steer_fl" joint="steer_fl_j" kp="25" ctrlrange="-0.55 0.55"/>
    <position name="steer_fr" joint="steer_fr_j" kp="25" ctrlrange="-0.55 0.55"/>
    <velocity name="drive_rl" joint="drive_rl_j" kv="3.5" forcerange="-4.5 4.5" ctrlrange="-60 60"/>
    <velocity name="drive_rr" joint="drive_rr_j" kv="3.5" forcerange="-4.5 4.5" ctrlrange="-60 60"/>
  </actuator>
</mujoco>
""",
    },
    "quadrotor": {
        "locomotion": "rotor",
        "xml": """<mujoco model="quadrotor">
  <option timestep="0.002" integrator="implicitfast" iterations="50"/>
  <worldbody>
    <body name="base_link" pos="0 0 0.06">
      <freejoint name="root"/>
      <geom name="hub" type="box" size="0.07 0.07 0.025" mass="0.85" rgba="0.18 0.18 0.22 1"/>
      <geom name="arm1" type="capsule" fromto="-0.16 -0.16 0 0.16 0.16 0" size="0.012" mass="0.08" rgba="0.3 0.3 0.35 1"/>
      <geom name="arm2" type="capsule" fromto="-0.16 0.16 0 0.16 -0.16 0" size="0.012" mass="0.08" rgba="0.3 0.3 0.35 1"/>
      <geom name="skid_l" type="capsule" fromto="-0.09 0.08 -0.045 0.09 0.08 -0.045" size="0.008" mass="0.04" rgba="0.1 0.1 0.1 1"/>
      <geom name="skid_r" type="capsule" fromto="-0.09 -0.08 -0.045 0.09 -0.08 -0.045" size="0.008" mass="0.04" rgba="0.1 0.1 0.1 1"/>
      <site name="rotor_1" pos="0.16 0.16 0.02" size="0.015"/>
      <site name="rotor_2" pos="-0.16 0.16 0.02" size="0.015"/>
      <site name="rotor_3" pos="-0.16 -0.16 0.02" size="0.015"/>
      <site name="rotor_4" pos="0.16 -0.16 0.02" size="0.015"/>
      <camera name="front" pos="0.09 0 0.01" xyaxes="0 -1 0 0 0 1" fovy="70"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="rotor1_thrust" site="rotor_1" gear="0 0 1 0 0 0.02" ctrlrange="0 12"/>
    <motor name="rotor2_thrust" site="rotor_2" gear="0 0 1 0 0 -0.02" ctrlrange="0 12"/>
    <motor name="rotor3_thrust" site="rotor_3" gear="0 0 1 0 0 0.02" ctrlrange="0 12"/>
    <motor name="rotor4_thrust" site="rotor_4" gear="0 0 1 0 0 -0.02" ctrlrange="0 12"/>
  </actuator>
</mujoco>
""",
    },
    "vtol": {
        "locomotion": "vtol",
        "xml": """<mujoco model="vtol_aircraft">
  <option timestep="0.002" integrator="implicitfast" iterations="50"/>
  <worldbody>
    <body name="fuselage" pos="0 0 0.08">
      <freejoint name="root"/>
      <geom name="body" type="capsule" fromto="-0.22 0 0 0.22 0 0" size="0.04" mass="1.3" rgba="0.92 0.92 0.95 1"/>
      <geom name="wing" type="box" pos="0 0 0.01" size="0.08 0.34 0.008" mass="0.35" rgba="0.88 0.24 0.16 1"/>
      <geom name="gear_l" type="capsule" fromto="-0.10 0.10 -0.065 0.10 0.10 -0.065" size="0.01" mass="0.05" rgba="0.15 0.15 0.18 1"/>
      <geom name="gear_r" type="capsule" fromto="-0.10 -0.10 -0.065 0.10 -0.10 -0.065" size="0.01" mass="0.05" rgba="0.15 0.15 0.18 1"/>
      <site name="lift_fl" pos="0.14 0.18 0.03" size="0.015"/>
      <site name="lift_fr" pos="0.14 -0.18 0.03" size="0.015"/>
      <site name="lift_rl" pos="-0.14 0.18 0.03" size="0.015"/>
      <site name="lift_rr" pos="-0.14 -0.18 0.03" size="0.015"/>
      <site name="pusher_site" pos="-0.24 0 0.0" size="0.015"/>
      <camera name="front" pos="0.23 0 0.02" xyaxes="0 -1 0 0 0 1" fovy="70"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="vtol_lift1" site="lift_fl" gear="0 0 1 0 0 0.02" ctrlrange="0 15"/>
    <motor name="vtol_lift2" site="lift_fr" gear="0 0 1 0 0 -0.02" ctrlrange="0 15"/>
    <motor name="vtol_lift3" site="lift_rl" gear="0 0 1 0 0 -0.02" ctrlrange="0 15"/>
    <motor name="vtol_lift4" site="lift_rr" gear="0 0 1 0 0 0.02" ctrlrange="0 15"/>
    <motor name="vtol_pusher" site="pusher_site" gear="1 0 0 0 0 0" ctrlrange="0 20"/>
  </actuator>
</mujoco>
""",
    },
    "arm6dof": {
        "locomotion": "none",
        "xml": """<mujoco model="arm6dof">
  <compiler angle="radian"/>
  <option timestep="0.002" integrator="implicitfast" cone="elliptic" noslip_iterations="3" iterations="50"/>
  <worldbody>
    <body name="base_link" pos="0 0 0">
      <geom name="pedestal" type="cylinder" pos="0 0 0.04" size="0.07 0.04" mass="2.0" rgba="0.22 0.24 0.28 1"/>
      <body name="link1" pos="0 0 0.08">
        <joint name="joint1" type="hinge" axis="0 0 1" limited="true" range="-3.14 3.14" damping="1.5"/>
        <geom type="cylinder" pos="0 0 0.045" size="0.04 0.04" mass="0.6" rgba="0.28 0.52 0.85 1"/>
        <body name="link2" pos="0 0 0.10">
          <joint name="joint2" type="hinge" axis="0 1 0" limited="true" range="-1.8 1.8" damping="1.5"/>
          <geom type="capsule" fromto="0 0 0.03 0 0 0.19" size="0.025" mass="0.6" rgba="0.88 0.88 0.90 1"/>
          <body name="link3" pos="0 0 0.22">
            <joint name="joint3" type="hinge" axis="0 1 0" limited="true" range="-2.4 2.4" damping="1.2"/>
            <geom type="capsule" fromto="0.03 0 0 0.17 0 0" size="0.022" mass="0.5" rgba="0.28 0.52 0.85 1"/>
            <body name="link4" pos="0.20 0 0">
              <joint name="joint4" type="hinge" axis="1 0 0" limited="true" range="-3.14 3.14" damping="0.8"/>
              <geom type="cylinder" pos="0.03 0 0" euler="0 1.5708 0" size="0.02 0.025" mass="0.3" rgba="0.88 0.88 0.90 1"/>
              <body name="link5" pos="0.06 0 0">
                <joint name="joint5" type="hinge" axis="0 1 0" limited="true" range="-2.0 2.0" damping="0.6"/>
                <geom type="cylinder" pos="0.025 0 0" euler="0 1.5708 0" size="0.018 0.02" mass="0.2" rgba="0.28 0.52 0.85 1"/>
                <body name="ee_link" pos="0.05 0 0">
                  <joint name="joint6" type="hinge" axis="1 0 0" limited="true" range="-3.14 3.14" damping="0.4"/>
                  <geom type="box" pos="0.015 0 0" size="0.015 0.035 0.015" mass="0.15" rgba="0.2 0.2 0.22 1"/>
                  <site name="ee_site" pos="0.055 0 0" size="0.01" rgba="0.9 0.2 0.2 1"/>
                  <body name="finger_l" pos="0.03 0.028 0">
                    <joint name="gripper_l" type="slide" axis="0 -1 0" limited="true" range="0.0 0.022" damping="0.5"/>
                    <geom type="box" pos="0.025 0 0" size="0.025 0.005 0.01" mass="0.04" rgba="0.8 0.4 0.1 1"/>
                  </body>
                  <body name="finger_r" pos="0.03 -0.028 0">
                    <joint name="gripper_r" type="slide" axis="0 1 0" limited="true" range="0.0 0.022" damping="0.5"/>
                    <geom type="box" pos="0.025 0 0" size="0.025 0.005 0.01" mass="0.04" rgba="0.8 0.4 0.1 1"/>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <contact>
    <exclude body1="base_link" body2="link1"/>
    <exclude body1="link1" body2="link2"/>
    <exclude body1="link2" body2="link3"/>
    <exclude body1="link3" body2="link4"/>
    <exclude body1="link4" body2="link5"/>
    <exclude body1="link5" body2="ee_link"/>
    <exclude body1="ee_link" body2="finger_l"/>
    <exclude body1="ee_link" body2="finger_r"/>
  </contact>
  <actuator>
    <position name="act_j1" joint="joint1" kp="80" ctrlrange="-3.14 3.14"/>
    <position name="act_j2" joint="joint2" kp="80" ctrlrange="-1.8 1.8"/>
    <position name="act_j3" joint="joint3" kp="70" ctrlrange="-2.4 2.4"/>
    <position name="act_j4" joint="joint4" kp="40" ctrlrange="-3.14 3.14"/>
    <position name="act_j5" joint="joint5" kp="40" ctrlrange="-2.0 2.0"/>
    <position name="act_j6" joint="joint6" kp="30" ctrlrange="-3.14 3.14"/>
    <position name="act_grip_l" joint="gripper_l" kp="40" ctrlrange="0.0 0.022"/>
    <position name="act_grip_r" joint="gripper_r" kp="40" ctrlrange="0.0 0.022"/>
  </actuator>
</mujoco>
""",
    },
    "mobile_manipulator": {
        "locomotion": "diff",
        "xml": """<mujoco model="mobile_manipulator">
  <compiler angle="radian"/>
  <option timestep="0.002" integrator="implicitfast" cone="elliptic" noslip_iterations="3" iterations="50"/>
  <worldbody>
    <body name="base_link" pos="0 0 0.09">
      <freejoint name="root"/>
      <geom name="chassis" type="cylinder" size="0.18 0.06" mass="6.0" rgba="0.20 0.25 0.30 1"/>
      <camera name="front" pos="0.17 0 0.04" xyaxes="0 -1 0 0 0 1" fovy="65"/>
      <body name="wheel_l" pos="0 0.19 -0.03">
        <joint name="wheel_left_j" type="hinge" axis="0 1 0" damping="0.3"/>
        <geom type="cylinder" size="0.06 0.02" euler="1.5708 0 0" mass="0.4" friction="1.2 0.005 0.0001" rgba="0.1 0.1 0.1 1"/>
      </body>
      <body name="wheel_r" pos="0 -0.19 -0.03">
        <joint name="wheel_right_j" type="hinge" axis="0 1 0" damping="0.3"/>
        <geom type="cylinder" size="0.06 0.02" euler="1.5708 0 0" mass="0.4" friction="1.2 0.005 0.0001" rgba="0.1 0.1 0.1 1"/>
      </body>
      <geom name="caster_f" type="sphere" pos="0.13 0 -0.06" size="0.03" mass="0.2" priority="1" friction="0.01 0.001 0.0001" rgba="0.4 0.4 0.4 1"/>
      <geom name="caster_r" type="sphere" pos="-0.13 0 -0.06" size="0.03" mass="0.2" priority="1" friction="0.01 0.001 0.0001" rgba="0.4 0.4 0.4 1"/>
      <body name="arm_base" pos="0.05 0 0.08">
        <joint name="arm_j1" type="hinge" axis="0 0 1" limited="true" range="-3.14 3.14" damping="1.0"/>
        <geom type="cylinder" pos="0 0 0.04" size="0.04 0.04" mass="0.4" rgba="0.25 0.55 0.85 1"/>
        <body name="arm_upper" pos="0 0 0.08">
          <joint name="arm_j2" type="hinge" axis="0 1 0" limited="true" range="-1.6 1.6" damping="1.0"/>
          <geom type="capsule" fromto="0 0 0 0 0 0.20" size="0.024" mass="0.35" rgba="0.88 0.88 0.90 1"/>
          <body name="arm_fore" pos="0 0 0.20">
            <joint name="arm_j3" type="hinge" axis="0 1 0" limited="true" range="-2.2 2.2" damping="0.8"/>
            <geom type="capsule" fromto="0 0 0 0.18 0 0" size="0.02" mass="0.25" rgba="0.25 0.55 0.85 1"/>
            <body name="ee_link" pos="0.18 0 0">
              <joint name="arm_j4" type="hinge" axis="0 1 0" limited="true" range="-1.8 1.8" damping="0.5"/>
              <geom type="box" pos="0.02 0 0" size="0.02 0.03 0.012" mass="0.1" rgba="0.2 0.2 0.22 1"/>
              <site name="ee_site" pos="0.05 0 0" size="0.01"/>
              <body name="grip_l" pos="0.03 0.024 0">
                <joint name="gripper_l" type="slide" axis="0 -1 0" limited="true" range="0.0 0.024" damping="0.4"/>
                <geom type="box" pos="0.02 0 0" size="0.02 0.005 0.01" mass="0.03" rgba="0.9 0.45 0.1 1"/>
              </body>
              <body name="grip_r" pos="0.03 -0.024 0">
                <joint name="gripper_r" type="slide" axis="0 1 0" limited="true" range="0.0 0.024" damping="0.4"/>
                <geom type="box" pos="0.02 0 0" size="0.02 0.005 0.01" mass="0.03" rgba="0.9 0.45 0.1 1"/>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <velocity name="wheel_left" joint="wheel_left_j" kv="6.0" forcerange="-5 5" ctrlrange="-25 25"/>
    <velocity name="wheel_right" joint="wheel_right_j" kv="6.0" forcerange="-5 5" ctrlrange="-25 25"/>
    <position name="act_arm1" joint="arm_j1" kp="50" ctrlrange="-3.14 3.14"/>
    <position name="act_arm2" joint="arm_j2" kp="50" ctrlrange="-1.6 1.6"/>
    <position name="act_arm3" joint="arm_j3" kp="45" ctrlrange="-2.2 2.2"/>
    <position name="act_arm4" joint="arm_j4" kp="30" ctrlrange="-1.8 1.8"/>
    <position name="act_grip_l" joint="gripper_l" kp="35" ctrlrange="0.0 0.024"/>
    <position name="act_grip_r" joint="gripper_r" kp="35" ctrlrange="0.0 0.024"/>
  </actuator>
</mujoco>
""",
    },
    "boat": {
        "locomotion": "marine",
        "xml": """<mujoco model="surface_boat">
  <option timestep="0.002" integrator="implicitfast" iterations="50"/>
  <worldbody>
    <body name="hull" pos="0 0 0.08">
      <freejoint name="root"/>
      <geom name="keel" type="box" size="0.28 0.13 0.05" mass="4.0" rgba="0.12 0.52 0.65 1"/>
      <geom name="bow" type="sphere" pos="0.28 0 0" size="0.09" mass="0.4" rgba="0.95 0.95 0.97 1"/>
      <site name="thruster_site" pos="-0.29 0 0" size="0.015"/>
      <camera name="front" pos="0.25 0 0.08" xyaxes="0 -1 0 0 0 1" fovy="70"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="propeller_thrust" site="thruster_site" gear="1 0 0 0 0 0" ctrlrange="-15 25"/>
    <motor name="rudder_yaw" site="thruster_site" gear="0 0 0 0 0 1" ctrlrange="-6 6"/>
  </actuator>
</mujoco>
""",
    },
}


def _normalize_urdf_spec(spec, *, fixed_base: bool | None, locomotion: LocomotionKind | None):
    """Keep the URDF root body, choose its mobility and supply missing joint actuators."""
    import xml.etree.ElementTree as ET

    import mujoco

    wants_free = (fixed_base is False) or (
        fixed_base is None and locomotion is not None and locomotion != "none"
    )

    # URDF compilation normally fuses fixed links into their parent. Serializing
    # before setting mobility would fuse the chassis into the world and lose its inertia.
    spec.compiler.fusestatic = False
    roots = spec.worldbody.bodies
    root = roots[0] if len(roots) == 1 and not spec.worldbody.geoms else None
    if root is not None and wants_free and not root.joints:
        root.add_freejoint(name="root")
    has_clean_root = root is not None and (
        any(j.type == mujoco.mjtJoint.mjJNT_FREE for j in root.joints) if wants_free else not root.joints
    )
    if not has_clean_root:
        root_el = ET.fromstring(spec.to_xml())
        wb = root_el.find("worldbody")
        if wb is None:
            raise ValueError("URDF produced no <worldbody>")
        wrapper = ET.Element("body", {"name": "base_link"})
        if wants_free:
            ET.SubElement(wrapper, "freejoint", {"name": "root"})
        for child in list(wb):
            wb.remove(child)
            wrapper.append(child)
        wb.append(wrapper)
        spec = mujoco.MjSpec.from_string(ET.tostring(root_el, encoding="unicode"))

    # Add default position actuators for any unactuated hinge/slide joints
    existing_targets = {a.target for a in spec.actuators}
    stack = list(spec.worldbody.bodies)
    while stack:
        body = stack.pop()
        for j in body.joints:
            if j.type in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
                if j.name and j.name not in existing_targets:
                    act = spec.add_actuator()
                    act.name = f"act_{j.name}"
                    act.target = j.name
                    act.trntype = mujoco.mjtTrn.mjTRN_JOINT
                    act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
                    act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
                    kp = 40.0
                    act.gainprm[0] = kp
                    act.biasprm[1] = -kp
                    act.biasprm[2] = -2.0
                    act.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
                    act.forcerange = [-35.0, 35.0]
                    if j.limited:
                        act.ctrllimited = True
                        act.ctrlrange = [float(j.range[0]), float(j.range[1])]
                    existing_targets.add(j.name)
        stack.extend(body.bodies)
    return spec


def import_robot(
    source: str | Path,
    out_dir: str | Path,
    *,
    name: str | None = None,
    locomotion: LocomotionKind | None = None,
    bridge: BridgeKind = "direct",
    fixed_base: bool | None = None,
) -> Path:
    """Import an external URDF, MJCF XML, or `template:<family>` into a self-contained RTB robot package directory.

    Writes `model.xml`, `traits.yaml`, and `package.yaml` into `out_dir` and returns `Path(out_dir)`.
    """
    import mujoco

    from ..mujoco.probe import infer_traits, probe_mjmodel

    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    src_str = str(source)

    menagerie_model: str | None = None
    menagerie_entry: str | None = None
    if src_str.startswith("template:"):
        tpl_key = src_str.split(":", 1)[1].strip()
        if tpl_key not in FAMILY_TEMPLATES:
            raise ValueError(f"unknown robot template {tpl_key!r}; available: {sorted(FAMILY_TEMPLATES)}")
        tpl = FAMILY_TEMPLATES[tpl_key]
        robot_name = name or tpl_key
        locomotion = locomotion or tpl["locomotion"]
        (out / "model.xml").write_text(tpl["xml"], encoding="utf-8")
    elif src_str.startswith("menagerie:"):
        raw = src_str.split(":", 1)[1].strip()
        if ":" in raw:
            m_name, m_entry = [s.strip() for s in raw.split(":", 1)]
        else:
            m_name, m_entry = raw, None
        from ..mujoco.assets import REPO, menagerie_spec

        robot_name = name or m_name
        cache_dir = REPO / "assets" / "cache" / "menagerie" / m_name
        if cache_dir.is_dir():
            xml_candidates = sorted(cache_dir.glob("*.xml"))
            if not xml_candidates:
                raise FileNotFoundError(f"no .xml found inside cached menagerie folder {cache_dir}")
            for item in cache_dir.iterdir():
                dst = out / item.name
                if item.is_dir():
                    if dst.exists():
                        shutil.rmtree(dst)
                    shutil.copytree(item, dst)
                else:
                    shutil.copy2(item, dst)
            shutil.copy2(xml_candidates[0], out / "model.xml")
        else:
            # Resolve via pinned `mujoco-menagerie` cache (no redundant mesh copy into robot package)
            menagerie_model = m_name
            menagerie_entry = m_entry
            _ = menagerie_spec(m_name, m_entry)
    else:
        src_path = Path(src_str).resolve()
        if not src_path.is_file():
            raise FileNotFoundError(f"robot source not found: {src_path}")
        robot_name = name or src_path.stem.replace("-", "_").replace(" ", "_")
        if src_path.suffix.lower() == ".urdf":
            spec = mujoco.MjSpec.from_file(str(src_path))
            spec = _normalize_urdf_spec(spec, fixed_base=fixed_base, locomotion=locomotion)
            (out / "model.xml").write_text(spec.to_xml(), encoding="utf-8")
        else:
            # Copy MJCF and any sibling meshes/assets
            shutil.copy2(src_path, out / "model.xml")
            for sub in ("meshes", "assets", "textures"):
                sub_dir = src_path.parent / sub
                if sub_dir.is_dir():
                    dst = out / sub
                    if dst.exists():
                        shutil.rmtree(dst)
                    shutil.copytree(sub_dir, dst)

    if menagerie_model is not None:
        from ..mujoco.assets import menagerie_spec as _mspec

        probe = probe_mjmodel(_mspec(menagerie_model, menagerie_entry), settle_s=0.15, reach_samples=80)
    else:
        probe = probe_mjmodel(out / "model.xml", settle_s=0.25, reach_samples=120)
    traits: RobotTraits = infer_traits(
        robot_name,
        probe,
        locomotion=locomotion,
        bridge=bridge,
        model_file=None if menagerie_model is not None else "model.xml",
    )
    if menagerie_model is not None:
        traits = traits.model_copy(update={"menagerie_model": menagerie_model, "menagerie_entry": menagerie_entry})

    traits_data = traits.model_dump(mode="json")
    if src_str.startswith("template:"):
        tpl_ov = FAMILY_TEMPLATES[tpl_key].get("traits_override")
        if isinstance(tpl_ov, dict):
            for k, v in tpl_ov.items():
                if isinstance(v, dict) and isinstance(traits_data.get(k), dict):
                    traits_data[k] = {**traits_data[k], **v}
                else:
                    traits_data[k] = v
            traits = RobotTraits.model_validate(traits_data)
            traits_data = traits.model_dump(mode="json")
    (out / "traits.yaml").write_text(yaml.safe_dump(traits_data, sort_keys=False), encoding="utf-8")

    pkg_data = {
        "kind": "robot",
        "name": robot_name,
        "description": f"Imported {traits.locomotion.kind} robot ({traits.onboarding_level}/{traits.bridge})",
        **({"model": "model.xml"} if (out / "model.xml").is_file() else {}),
        "traits": traits_data,
        "probe": probe.to_dict(),
    }
    (out / "package.yaml").write_text(yaml.safe_dump(pkg_data, sort_keys=False), encoding="utf-8")
    return out
