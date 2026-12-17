"""L1 ArduPilot SITL `SIM_JSON` wire-compatible UDP bridge (`rtb-bridge-ardupilot`).

Implements ArduPilot's exact `libraries/SITL/SIM_JSON.cpp` binary-in / JSON-out UDP protocol:
- Incoming UDP packet: little-endian `<HHI16H` (magic=18458, frame_rate, frame_count, 16 PWM `uint16` channels in
  `[1000..2000]`).
- Maps PWM channels to MuJoCo `ImportedRobot` commands by vehicle family:
  - `rotor` / `vtol`: channels 0..3 motor PWM (`1000..2000`) -> hover/climb thrust + roll/pitch/yaw mixer
  - `ackermann` / `diff`: ch0 steering PWM (`1000..2000` around 1500), ch2 throttle PWM (`1000..2000` around 1500)
  - `marine`: ch0 rudder PWM, ch2 thruster PWM
- Outgoing UDP reply: exact ArduPilot JSON sensor frame in NED coordinates:
  `\n{"timestamp": t, "imu": {"gyro": [...], "accel_body": [...]}, "position": [N, E, D], "attitude": [r, p, y],
  "velocity": [vN, vE, vD]}\n`.
"""

from __future__ import annotations

import json
import math
import socket
import struct
from typing import Any

import numpy as np

ARDUPILOT_MAGIC = 18458
SERVO_PACKET_FMT = "<HHI16H"
SERVO_PACKET_SIZE = struct.calcsize(SERVO_PACKET_FMT)


def pack_servo_packet(
    servos: list[int] | tuple[int, ...],
    *,
    frame_rate: int = 500,
    frame_count: int = 0,
) -> bytes:
    """Pack a 16-channel ArduPilot `SIM_JSON` servo PWM UDP packet."""
    ch = [int(max(1000, min(2000, s))) for s in list(servos)[:16]]
    while len(ch) < 16:
        ch.append(1500)
    return struct.pack(SERVO_PACKET_FMT, ARDUPILOT_MAGIC, int(frame_rate), int(frame_count), *ch)


def unpack_servo_packet(payload: bytes) -> tuple[int, int, tuple[int, ...]]:
    """Unpack an ArduPilot `SIM_JSON` servo packet -> `(frame_rate, frame_count, servos[16])`."""
    if len(payload) < SERVO_PACKET_SIZE:
        raise ValueError(f"ArduPilot servo packet too short: {len(payload)} < {SERVO_PACKET_SIZE}")
    magic, rate, count, *servos = struct.unpack(SERVO_PACKET_FMT, payload[:SERVO_PACKET_SIZE])
    if magic != ARDUPILOT_MAGIC:
        raise ValueError(f"bad ArduPilot SIM_JSON magic {magic:#x} (expected {ARDUPILOT_MAGIC:#x})")
    return int(rate), int(count), tuple(int(s) for s in servos)


class ArduPilotJsonBridge:
    """Real UDP `SIM_JSON` server bridging ArduPilot SITL (Copter, Rover/Ackermann, Boat) to `MujocoPlant`."""

    def __init__(self, plant, entity: str = "robot", *, host: str = "127.0.0.1", port: int = 0):
        self.plant = plant
        self.entity = entity
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.bind((host, port))
        self._sock.settimeout(0.05)
        self.host, self.port = self._sock.getsockname()
        self.frames = 0

    @property
    def address(self) -> tuple[str, int]:
        return (self.host, self.port)

    def apply_pwm(self, servos: tuple[int, ...]) -> None:
        """Convert 16 ArduPilot PWM channels (`[1000..2000]`) into locomotion commands on `self.entity`."""
        adapter = self.plant.body(self.entity)
        loc = adapter.traits.locomotion.kind
        max_v = float(adapter.traits.locomotion.max_speed_mps or 2.0)
        max_w = float(adapter.traits.locomotion.max_yaw_rate_rad_s or 2.0)
        max_z = float(adapter.traits.locomotion.max_climb_mps or 1.2)

        if loc == "ackermann":
            steer_norm = (servos[0] - 1500.0) / 500.0
            throttle_norm = (servos[2] - 1500.0) / 500.0
            max_steer = float(adapter.traits.locomotion.max_steer_rad or 0.55)
            self.plant.command({
                "verb": "drive_ackermann",
                "speed": throttle_norm * max_v,
                "steer": steer_norm * max_steer,
                "ttl_s": 0.5,
            }, robot=self.entity)
        elif loc in ("rotor", "vtol"):
            # Standard quad-X PWM channels 0..3 (1000=min, 1500=hover, 2000=max)
            m = [(s - 1000.0) / 1000.0 for s in servos[:4]]
            mean_t = sum(m) / 4.0
            if mean_t <= 0.02:
                self.plant.command({"verb": "stop"}, robot=self.entity)
            else:
                # 0.5 throttle = hover, >0.5 climbs, differential front/back pitches forward, left/right rolls/yaws
                vz = (mean_t - 0.5) * 2.0 * max_z
                vx = ((m[1] + m[2]) - (m[0] + m[3])) * max_v
                vy = ((m[2] + m[3]) - (m[0] + m[1])) * max_v
                wz = ((m[0] + m[2]) - (m[1] + m[3])) * max_w
                self.plant.command({
                    "verb": "move_by_speed",
                    "vx": vx,
                    "vy": vy,
                    "vz": vz,
                    "yaw_rate": wz,
                    "ttl_s": 0.5,
                }, robot=self.entity)
        else:
            # Rover (diff) or Boat (marine): ch0 steer/rudder, ch2 throttle
            yaw_norm = (servos[0] - 1500.0) / 500.0
            thr_norm = (servos[2] - 1500.0) / 500.0
            self.plant.command({
                "verb": "move_by_speed",
                "vx": thr_norm * max_v,
                "yaw_rate": yaw_norm * max_w,
                "ttl_s": 0.5,
            }, robot=self.entity)

    def build_sensor_frame(self) -> dict[str, Any]:
        """Build an exact ArduPilot `SIM_JSON` NED telemetry dictionary from MuJoCo state."""
        import mujoco

        from ..mujoco.robots.base import flight_state, onboard_imu

        adapter = self.plant.body(self.entity)
        pos, vel, quat = flight_state(self.plant, adapter)
        # SIM_JSON has one simulation clock for the whole frame, even between IMU ticks.
        _, gyro_b, accel_body = onboard_imu(self.plant, adapter)
        R = np.empty((3, 3))
        mujoco.mju_quat2Mat(R.ravel(), quat)

        # Euler angles (roll, pitch, yaw) from ENU rotation matrix -> ArduPilot NED convention
        roll = math.atan2(float(R[2, 1]), float(R[2, 2]))
        pitch = -math.asin(max(-1.0, min(1.0, float(R[2, 0]))))
        yaw_enu = math.atan2(float(R[1, 0]), float(R[0, 0]))
        yaw_ned = math.remainder(-yaw_enu, math.tau)

        return {
            "timestamp": round(float(self.plant.data.time), 6),
            "imu": {
                "gyro": [round(float(gyro_b[0]), 6), round(float(-gyro_b[1]), 6), round(float(-gyro_b[2]), 6)],
                "accel_body": [round(float(accel_body[0]), 6), round(float(-accel_body[1]), 6), round(float(-accel_body[2]), 6)],
            },
            # ENU (x, y, z) -> NED (N=x, E=-y, D=-z)
            "position": [round(float(pos[0]), 6), round(float(-pos[1]), 6), round(float(-pos[2]), 6)],
            "attitude": [round(roll, 6), round(-pitch, 6), round(yaw_ned, 6)],
            "velocity": [round(float(vel[0]), 6), round(float(-vel[1]), 6), round(float(-vel[2]), 6)],
        }

    def step_once(self, *, step_dt: float = 0.02, timeout: float = 2.0) -> dict[str, Any]:
        """Receive one UDP servo packet, apply PWM, advance MuJoCo by `step_dt`, and reply with JSON sensor frame."""
        self._sock.settimeout(timeout)
        payload, peer = self._sock.recvfrom(4096)
        _, _, servos = unpack_servo_packet(payload)
        self.apply_pwm(servos)
        if step_dt > 0:
            self.plant.step(float(step_dt))
        self.frames += 1
        frame = self.build_sensor_frame()
        wire = ("\n" + json.dumps(frame, separators=(",", ":")) + "\n").encode("utf-8")
        self._sock.sendto(wire, peer)
        return frame

    def close(self) -> None:
        try:
            self._sock.close()
        except OSError:
            pass
