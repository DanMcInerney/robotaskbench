"""L1 PX4 Simulator Lockstep HIL TCP bridge (`rtb-bridge-px4`).

Exchanges deterministic lockstep `HIL_ACTUATOR_CONTROLS` (`controls[16]` in `[-1..1]`) <-> `HIL_SENSOR` +
`HIL_STATE_QUATERNION` packets over a real loopback TCP socket, supporting PX4 Copter, Plane, VTOL, and Rover.
"""

from __future__ import annotations

import json
import math
import socket
from typing import Any

import numpy as np


class Px4LockstepBridge:
    """Deterministic lockstep TCP HIL bridge for PX4 Simulator vehicles (Copter / Plane / VTOL / Rover)."""

    def __init__(self, plant, entity: str = "robot", *, host: str = "127.0.0.1", port: int = 0):
        self.plant = plant
        self.entity = entity
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((host, port))
        self._sock.listen(4)
        self._sock.settimeout(0.05)
        self.host, self.port = self._sock.getsockname()
        self.steps = 0

    @property
    def address(self) -> tuple[str, int]:
        return (self.host, self.port)

    def apply_hil_actuator_controls(self, msg: dict[str, Any]) -> None:
        """Apply PX4 `HIL_ACTUATOR_CONTROLS` (`controls`: 16 floats in `[-1..1]`) onto `self.entity`."""
        controls = [float(x) for x in (msg.get("controls") or [0.0] * 16)]
        while len(controls) < 16:
            controls.append(0.0)
        adapter = self.plant.body(self.entity)
        loc = adapter.traits.locomotion.kind
        max_v = float(adapter.traits.locomotion.max_speed_mps or 3.0)
        max_z = float(adapter.traits.locomotion.max_climb_mps or 1.5)
        max_w = float(adapter.traits.locomotion.max_yaw_rate_rad_s or 2.0)

        if loc == "vtol":
            # controls[0..3]: lift rotors [0..1], controls[4]: forward pusher [0..1], controls[5]: yaw [-1..1]
            lift = sum(max(0.0, c) for c in controls[:4]) / 4.0
            pusher = max(0.0, controls[4])
            yaw_cmd = float(np.clip(controls[5], -1.0, 1.0))
            if lift <= 0.02 and pusher <= 0.02:
                self.plant.command({"verb": "stop"}, robot=self.entity)
            else:
                vz = (lift - 0.5) * 2.0 * max_z
                vx = pusher * max_v
                self.plant.command({
                    "verb": "move_by_speed",
                    "vx": vx,
                    "vy": 0.0,
                    "vz": vz,
                    "yaw_rate": yaw_cmd * max_w,
                    "ttl_s": 0.5,
                }, robot=self.entity)
        elif loc == "rotor":
            lift = sum(max(0.0, c) for c in controls[:4]) / 4.0
            if lift <= 0.02:
                self.plant.command({"verb": "stop"}, robot=self.entity)
            else:
                vz = (lift - 0.5) * 2.0 * max_z
                vx = (controls[1] + controls[2] - controls[0] - controls[3]) * max_v
                vy = (controls[2] + controls[3] - controls[0] - controls[1]) * max_v
                wz = (controls[0] + controls[2] - controls[1] - controls[3]) * max_w
                self.plant.command({
                    "verb": "move_by_speed",
                    "vx": vx,
                    "vy": vy,
                    "vz": vz,
                    "yaw_rate": wz,
                    "ttl_s": 0.5,
                }, robot=self.entity)
        elif loc == "ackermann":
            max_steer = float(adapter.traits.locomotion.max_steer_rad or 0.55)
            self.plant.command({
                "verb": "drive_ackermann",
                "speed": float(np.clip(controls[0], -1.0, 1.0)) * max_v,
                "steer": float(np.clip(controls[1], -1.0, 1.0)) * max_steer,
                "ttl_s": 0.5,
            }, robot=self.entity)
        else:
            self.plant.command({
                "verb": "move_by_speed",
                "vx": float(np.clip(controls[0], -1.0, 1.0)) * max_v,
                "yaw_rate": float(np.clip(controls[1], -1.0, 1.0)) * max_w,
                "ttl_s": 0.5,
            }, robot=self.entity)

    def build_hil_state(self) -> dict[str, Any]:
        """Emit PX4 `HIL_SENSOR` + `HIL_STATE_QUATERNION` frame from MuJoCo state."""
        from ..mujoco.robots.base import flight_state, onboard_imu

        adapter = self.plant.body(self.entity)
        t_usec = int(round(float(self.plant.data.time) * 1_000_000))
        pos, vel, quat = flight_state(self.plant, adapter)
        imu_t, gyro_b, acc = onboard_imu(self.plant, adapter)
        obs = self.plant.observe(self.entity)

        return {
            "time_usec": t_usec,
            "HIL_SENSOR": {
                "time_usec": round(imu_t * 1_000_000),
                "xacc": round(float(acc[0]), 5),
                "yacc": round(float(-acc[1]), 5),
                "zacc": round(float(-acc[2]), 5),
                "xgyro": round(float(gyro_b[0]), 5),
                "ygyro": round(float(-gyro_b[1]), 5),
                "zgyro": round(float(-gyro_b[2]), 5),
            },
            "HIL_STATE_QUATERNION": {
                "time_usec": t_usec,
                "attitude_quaternion": [round(float(q), 6) for q in quat],
                "x": round(float(pos[0]), 5),
                "y": round(float(pos[1]), 5),
                "z": round(float(pos[2]), 5),
                "vx": round(float(vel[0]), 5),
                "vy": round(float(vel[1]), 5),
                "vz": round(float(vel[2]), 5),
                "airspeed_mps": round(math.hypot(float(vel[0]), float(vel[1])), 4),
            },
            **({"flight_mode": obs["flight_mode"]} if "flight_mode" in obs else {}),
        }

    def serve_lockstep(self, conn: socket.socket, *, step_dt: float = 0.02, steps: int = 1) -> list[dict[str, Any]]:
        """Run `steps` deterministic lockstep HIL exchanges over an accepted TCP connection."""
        out: list[dict[str, Any]] = []
        buf = b""
        for _ in range(steps):
            while b"\n" not in buf:
                chunk = conn.recv(65536)
                if not chunk:
                    return out
                buf += chunk
            raw, buf = buf.split(b"\n", 1)
            req = json.loads(raw.decode("utf-8"))
            self.apply_hil_actuator_controls(req)
            self.plant.step(float(step_dt))
            self.steps += 1
            state = self.build_hil_state()
            conn.sendall((json.dumps(state) + "\n").encode("utf-8"))
            out.append(state)
        return out

    def accept(self, timeout: float = 2.0) -> socket.socket:
        self._sock.settimeout(timeout)
        conn, _ = self._sock.accept()
        conn.settimeout(timeout)
        return conn

    def close(self) -> None:
        try:
            self._sock.close()
        except OSError:
            pass
