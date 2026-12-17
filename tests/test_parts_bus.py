"""Tests for Phase 4.4: L2 declarative hardware parts-as-data (`STS3215`, `XL330`/`XL430`,
`Damiao`/`SocketCAN` MIT-mode CAN codec, `BNO08x`, `VL53L8CX`, `LDS03`)."""

from __future__ import annotations

import math

import pytest

from rtb.robots.parts_bus import (
    CanFrame,
    PartsBus,
    pack_mit_cmd,
    pack_mit_feedback,
    unpack_mit_cmd,
    unpack_mit_feedback,
)
from rtb.robots.traits import RobotTraits


def test_socketcan_mit_mode_codec_roundtrip():
    raw_cmd = pack_mit_cmd(pos=1.25, vel=-2.5, kp=120.0, kd=2.2, torque=1.5)
    assert len(raw_cmd) == 8
    decoded = unpack_mit_cmd(raw_cmd)
    assert decoded["pos"] == pytest.approx(1.25, abs=0.01)
    assert decoded["vel"] == pytest.approx(-2.5, abs=0.05)
    assert decoded["kp"] == pytest.approx(120.0, abs=0.3)
    assert decoded["kd"] == pytest.approx(2.2, abs=0.02)
    assert decoded["torque"] == pytest.approx(1.5, abs=0.05)

    frame = CanFrame(can_id=0x01, data=raw_cmd, timestamp_s=0.1)
    linux_bytes = frame.to_linux_struct()
    assert len(linux_bytes) == 16
    restored = CanFrame.from_linux_struct(linux_bytes, timestamp_s=0.1)
    assert restored.can_id == 0x01 and restored.data == raw_cmd

    fb = unpack_mit_feedback(pack_mit_feedback(motor_id=3, pos=-0.8, vel=1.1, torque=-0.4))
    assert fb["id"] == 3
    assert fb["pos"] == pytest.approx(-0.8, abs=0.01)
    assert fb["vel"] == pytest.approx(1.1, abs=0.05)
    assert fb["torque"] == pytest.approx(-0.4, abs=0.05)


def test_declarative_parts_bus_from_yaml_traits():
    traits = RobotTraits.model_validate({
        "name": "l2_custom_arm",
        "onboarding_level": "L2",
        "parts": [
            {"kind": "sts3215", "bus": "ttyACM0", "ids": [1, 2], "joints": ["wrist", "gripper"]},
            {"kind": "xl430", "bus": "ttyUSB0", "ids": [10], "joints": ["head_pan"]},
            {"kind": "damiao", "bus": "can0", "ids": [1, 2], "joints": ["shoulder", "elbow"]},
            {"kind": "bno08x", "bus": "imu0", "hz": 200.0},
            {"kind": "vl53l8cx", "bus": "tof0", "hz": 30.0},
            {"kind": "lds03", "bus": "lidar0", "hz": 10.0, "params": {"rays": 72}},
        ],
    })
    bus = PartsBus(traits.parts, seed=7)
    assert bus.summary() == {
        "sts3215_joints": ["gripper", "wrist"],
        "dynamixel_joints": ["head_pan"],
        "socketcan_buses": ["can0"],
        "sensors": ["bno08x", "vl53l8cx", "lds03"],
    }

    # Command Damiao shoulder over virtual SocketCAN
    can = bus.can_buses["can0"]
    can.send(CanFrame(can_id=1, data=pack_mit_cmd(pos=0.75, kp=80.0, kd=1.5)))
    # Command Dynamixel head_pan
    bus.dxl_regs["head_pan"]["goal_position"] = 2048 + 512  # +pi/4

    targets = bus.joint_targets()
    assert targets["shoulder"] == pytest.approx(0.75, abs=0.01)
    assert targets["head_pan"] == pytest.approx(math.pi / 4, abs=0.01)

    # Sync plant observation back into registers + CAN feedback + sensor readings
    readings = bus.sync_from_obs({
        "t": 0.5,
        "pose": [1.0, 2.0, 0.3, 0.25],
        "angular_velocity": [0.0, 0.0, 0.1],
        "joints": {"shoulder": 0.72, "elbow": -0.3, "wrist": 0.1, "head_pan": 0.78},
        "joint_vel": {"shoulder": 0.05},
    })
    assert readings["imu0"]["kind"] == "bno08x"
    assert readings["tof0"]["shape"] == [8, 8]
    assert readings["lidar0"]["rays"] == 72
    rx = can.recv_all()
    assert len(rx) == 2
    assert unpack_mit_feedback(rx[0].data)["pos"] == pytest.approx(0.72, abs=0.01)
