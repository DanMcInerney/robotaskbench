"""L2 declarative hardware parts-as-data bus (`rtb/robots/parts_bus.py`, Phase 4.4).

Allows any robot package to declare its datasheet-accurate hardware devices purely in `traits.yaml` (`parts: [...]`)
without writing custom Python drivers:
- `sts3215`: Feetech STS3215 serial servo register tables (`rtb/kits/sts3215.py`)
- `xl330` / `xl430`: Dynamixel Protocol 2.0 servo register tables
- `damiao` / `socketcan`: Virtual SocketCAN 8-byte CAN frame router + MIT-mode motor codec (`pack_mit_cmd` / `unpack_mit_feedback`)
- `bno08x`: 9-DOF IMU with deterministic seed-isolated gyro/accel noise
- `vl53l8cx`: 8x8 multi-zone ToF rangefinder array
- `lds03`: 360-degree 2D laser scan model
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from ..core.rng import rng_stream
from ..kits import sts3215

PartKind = Literal["sts3215", "xl330", "xl430", "damiao", "socketcan", "bno08x", "vl53l8cx", "lds03"]


class PartBinding(BaseModel):
    """One declarative hardware device binding in `RobotTraits.parts`."""

    model_config = ConfigDict(extra="forbid")
    kind: PartKind
    bus: str = "bus0"
    ids: list[int] = Field(default_factory=list)
    joints: list[str] = Field(default_factory=list)
    hz: float = Field(default=100.0, gt=0.0)
    params: dict[str, Any] = Field(default_factory=dict)


# --------------------------------------------------------------------------- SocketCAN + Damiao MIT-mode codec
@dataclass(frozen=True)
class CanFrame:
    can_id: int
    data: bytes
    timestamp_s: float = 0.0

    def to_linux_struct(self) -> bytes:
        """Encode in standard Linux SocketCAN `struct can_frame` format (`<IB3x8s`)."""
        padded = (self.data + b"\x00" * 8)[:8]
        return struct.pack("<IB3x8s", self.can_id & 0x1FFFFFFF, min(8, len(self.data)), padded)

    @classmethod
    def from_linux_struct(cls, raw: bytes, timestamp_s: float = 0.0) -> CanFrame:
        can_id, dlc, data = struct.unpack("<IB3x8s", raw[:16])
        return cls(can_id=can_id, data=data[:dlc], timestamp_s=timestamp_s)


def _float_to_uint(x: float, x_min: float, x_max: float, bits: int) -> int:
    span = x_max - x_min
    clipped = max(x_min, min(x_max, float(x)))
    return int(round((clipped - x_min) * ((1 << bits) - 1) / span))


def _uint_to_float(x_int: int, x_min: float, x_max: float, bits: int) -> float:
    return float(x_int) * (x_max - x_min) / float((1 << bits) - 1) + x_min


def pack_mit_cmd(
    pos: float,
    vel: float = 0.0,
    kp: float = 20.0,
    kd: float = 1.0,
    torque: float = 0.0,
    *,
    p_max: float = 12.5,
    v_max: float = 30.0,
    t_max: float = 10.0,
) -> bytes:
    """Pack a standard Damiao/MIT-mode 8-byte CAN command frame (16-bit p, 12-bit v, 12-bit kp, 12-bit kd, 12-bit t)."""
    p_u = _float_to_uint(pos, -p_max, p_max, 16)
    v_u = _float_to_uint(vel, -v_max, v_max, 12)
    kp_u = _float_to_uint(kp, 0.0, 500.0, 12)
    kd_u = _float_to_uint(kd, 0.0, 5.0, 12)
    t_u = _float_to_uint(torque, -t_max, t_max, 12)
    return bytes([
        (p_u >> 8) & 0xFF,
        p_u & 0xFF,
        (v_u >> 4) & 0xFF,
        ((v_u & 0xF) << 4) | ((kp_u >> 8) & 0xF),
        kp_u & 0xFF,
        (kd_u >> 4) & 0xFF,
        ((kd_u & 0xF) << 4) | ((t_u >> 8) & 0xF),
        t_u & 0xFF,
    ])


def unpack_mit_cmd(
    data: bytes,
    *,
    p_max: float = 12.5,
    v_max: float = 30.0,
    t_max: float = 10.0,
) -> dict[str, float]:
    """Decode an 8-byte MIT-mode CAN command frame back into `{pos, vel, kp, kd, torque}`."""
    if len(data) < 8:
        raise ValueError(f"MIT CAN command requires 8 bytes, got {len(data)}")
    b = data
    p_u = (b[0] << 8) | b[1]
    v_u = (b[2] << 4) | (b[3] >> 4)
    kp_u = ((b[3] & 0xF) << 8) | b[4]
    kd_u = (b[5] << 4) | (b[6] >> 4)
    t_u = ((b[6] & 0xF) << 8) | b[7]
    return {
        "pos": _uint_to_float(p_u, -p_max, p_max, 16),
        "vel": _uint_to_float(v_u, -v_max, v_max, 12),
        "kp": _uint_to_float(kp_u, 0.0, 500.0, 12),
        "kd": _uint_to_float(kd_u, 0.0, 5.0, 12),
        "torque": _uint_to_float(t_u, -t_max, t_max, 12),
    }


def pack_mit_feedback(
    motor_id: int,
    pos: float,
    vel: float = 0.0,
    torque: float = 0.0,
    *,
    p_max: float = 12.5,
    v_max: float = 30.0,
    t_max: float = 10.0,
) -> bytes:
    """Pack a Damiao/MIT-mode 8-byte CAN feedback frame."""
    p_u = _float_to_uint(pos, -p_max, p_max, 16)
    v_u = _float_to_uint(vel, -v_max, v_max, 12)
    t_u = _float_to_uint(torque, -t_max, t_max, 12)
    return bytes([
        motor_id & 0xFF,
        (p_u >> 8) & 0xFF,
        p_u & 0xFF,
        (v_u >> 4) & 0xFF,
        ((v_u & 0xF) << 4) | ((t_u >> 8) & 0xF),
        t_u & 0xFF,
        32,  # nominal MOS temp (C)
        34,  # nominal rotor temp (C)
    ])


def unpack_mit_feedback(
    data: bytes,
    *,
    p_max: float = 12.5,
    v_max: float = 30.0,
    t_max: float = 10.0,
) -> dict[str, float | int]:
    """Decode an 8-byte Damiao/MIT-mode CAN feedback frame."""
    if len(data) < 6:
        raise ValueError(f"MIT CAN feedback requires >= 6 bytes, got {len(data)}")
    b = data
    motor_id = b[0] & 0x0F
    p_u = (b[1] << 8) | b[2]
    v_u = (b[3] << 4) | (b[4] >> 4)
    t_u = ((b[4] & 0xF) << 8) | b[5]
    return {
        "id": motor_id,
        "pos": _uint_to_float(p_u, -p_max, p_max, 16),
        "vel": _uint_to_float(v_u, -v_max, v_max, 12),
        "torque": _uint_to_float(t_u, -t_max, t_max, 12),
    }


class SocketCANBus:
    """In-process virtual SocketCAN bus carrying Linux `struct can_frame` messages for Damiao/CAN actuators."""

    def __init__(self, name: str = "can0"):
        self.name = name
        self.rx_queue: list[CanFrame] = []
        self.tx_log: list[CanFrame] = []
        self.motor_cmds: dict[int, dict[str, float]] = {}

    def send(self, frame: CanFrame) -> None:
        self.tx_log.append(frame)
        if len(frame.data) == 8:
            self.motor_cmds[frame.can_id] = unpack_mit_cmd(frame.data)

    def push_feedback(self, motor_id: int, pos: float, vel: float = 0.0, torque: float = 0.0, t: float = 0.0) -> CanFrame:
        frame = CanFrame(can_id=0x100 + motor_id, data=pack_mit_feedback(motor_id, pos, vel, torque), timestamp_s=t)
        self.rx_queue.append(frame)
        return frame

    def recv_all(self) -> list[CanFrame]:
        out = list(self.rx_queue)
        self.rx_queue.clear()
        return out


# --------------------------------------------------------------------------- Declarative PartsBus
class PartsBus:
    """Instantiates and ticks all hardware parts declared in `RobotTraits.parts` purely from YAML."""

    def __init__(self, parts: list[dict[str, Any] | PartBinding], *, seed: int = 0):
        self.bindings = [p if isinstance(p, PartBinding) else PartBinding.model_validate(p) for p in parts]
        self.seed = int(seed)
        self._rng = rng_stream(self.seed, "parts_bus")

        self.sts_servos: dict[str, sts3215.Servo] = {}  # joint -> Servo
        self.dxl_regs: dict[str, dict[str, Any]] = {}  # joint -> register mirror (XL330/XL430)
        self.can_buses: dict[str, SocketCANBus] = {}
        self.can_joint_map: dict[tuple[str, int], str] = {}  # (bus, can_id) -> joint
        self.sensors: list[PartBinding] = []

        for b in self.bindings:
            if b.kind == "sts3215":
                ids = b.ids or list(range(1, len(b.joints) + 1))
                for sid, jname in zip(ids, b.joints):
                    self.sts_servos[jname] = sts3215.Servo(sid, 0, 0, 4095)
            elif b.kind in ("xl330", "xl430"):
                ids = b.ids or list(range(1, len(b.joints) + 1))
                for sid, jname in zip(ids, b.joints):
                    self.dxl_regs[jname] = {
                        "id": sid,
                        "model": b.kind,
                        "torque_enable": 1,
                        "goal_position": 2048,
                        "present_position": 2048,
                    }
            elif b.kind in ("damiao", "socketcan"):
                bus = self.can_buses.setdefault(b.bus, SocketCANBus(b.bus))
                ids = b.ids or list(range(1, len(b.joints) + 1))
                for cid, jname in zip(ids, b.joints):
                    self.can_joint_map[(bus.name, cid)] = jname
            else:
                self.sensors.append(b)

    def sync_from_obs(self, obs: dict[str, Any]) -> dict[str, Any]:
        """Update hardware part registers/CAN feedback from plant `obs` and synthesize declared sensor readings."""
        joints = obs.get("joints") or {}
        jvel = obs.get("joint_vel") or {}
        t = float(obs.get("t", 0.0))

        for jname, servo in self.sts_servos.items():
            if jname in joints:
                steps = int(round((float(joints[jname]) / math.tau) * 4096.0 + 2048.0)) % 4096
                servo.put(sts3215.PRESENT_POS, 2, steps)

        for jname, reg in self.dxl_regs.items():
            if jname in joints:
                reg["present_position"] = int(round((float(joints[jname]) / math.tau) * 4096.0 + 2048.0)) % 4096

        for (bus_name, cid), jname in self.can_joint_map.items():
            if jname in joints:
                self.can_buses[bus_name].push_feedback(
                    cid, float(joints[jname]), float(jvel.get(jname, 0.0)), 0.0, t=t
                )

        readings: dict[str, Any] = {}
        for s in self.sensors:
            if s.kind == "bno08x":
                noise_g = float(s.params.get("gyro_noise", 0.002))
                noise_a = float(s.params.get("accel_noise", 0.02))
                ang = np.asarray(obs.get("angular_velocity", [0.0, 0.0, 0.0]), dtype=float)
                yaw = float(obs["pose"][3]) if "pose" in obs else 0.0
                readings[s.bus] = {
                    "kind": "bno08x",
                    "yaw": round(yaw + float(self._rng.normal(0.0, 0.003)), 5),
                    "gyro": [round(float(x), 5) for x in (ang + self._rng.normal(0.0, noise_g, 3))],
                    "accel": [round(float(x), 5) for x in (np.array([0.0, 0.0, 9.81]) + self._rng.normal(0.0, noise_a, 3))],
                }
            elif s.kind == "vl53l8cx":
                z = float(obs["pose"][2]) if "pose" in obs else 0.5
                grid = np.clip(np.full((8, 8), max(0.02, z)) + self._rng.normal(0.0, 0.005, (8, 8)), 0.02, 4.0)
                readings[s.bus] = {"kind": "vl53l8cx", "shape": [8, 8], "min_m": round(float(grid.min()), 4)}
            elif s.kind == "lds03":
                n_rays = int(s.params.get("rays", 36))
                max_r = float(s.params.get("range_m", 3.5))
                readings[s.bus] = {
                    "kind": "lds03",
                    "rays": n_rays,
                    "range_m": max_r,
                    "ranges": [round(float(max_r), 3)] * n_rays,
                }
        return readings

    def joint_targets(self) -> dict[str, float]:
        """Extract latest joint position goals commanded over STS3215, Dynamixel, or SocketCAN buses."""
        targets: dict[str, float] = {}
        for jname, servo in self.sts_servos.items():
            if servo.mem[sts3215.TORQUE]:
                raw = servo.get(sts3215.GOAL_POS, 2)
                targets[jname] = (raw - 2048.0) * math.tau / 4096.0
        for jname, reg in self.dxl_regs.items():
            if reg["torque_enable"]:
                targets[jname] = (reg["goal_position"] - 2048.0) * math.tau / 4096.0
        for (bus_name, cid), jname in self.can_joint_map.items():
            cmd = self.can_buses[bus_name].motor_cmds.get(cid)
            if cmd is not None:
                targets[jname] = float(cmd["pos"])
        return targets

    def summary(self) -> dict[str, Any]:
        return {
            "sts3215_joints": sorted(self.sts_servos),
            "dynamixel_joints": sorted(self.dxl_regs),
            "socketcan_buses": sorted(self.can_buses),
            "sensors": [s.kind for s in self.sensors],
        }
