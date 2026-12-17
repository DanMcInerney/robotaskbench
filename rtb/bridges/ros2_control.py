"""L1 ROS 2 `ros2_control` hardware-interface TCP JSON-lines bridge (`rtb-bridge-ros2`).

Exposes joint states (`name`, `position`, `velocity`), base odometry (`pose`, `twist`), and accepts `cmd_vel`
(`linear: {x, y, z}`, `angular: {z}`), `joint_trajectory` (`positions: {joint: rad}`), and `gripper` commands
over a real loopback TCP socket bound to any `ImportedRobot` in `MujocoPlant`.
"""

from __future__ import annotations

import json
import socket
from typing import Any


class Ros2ControlBridge:
    """Loopback TCP hardware-interface bridge translating ROS 2 `ros2_control` messages to/from a MuJoCo plant."""

    def __init__(self, plant, entity: str = "robot", *, host: str = "127.0.0.1", port: int = 0):
        self.plant = plant
        self.entity = entity
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((host, port))
        self._sock.listen(4)
        self._sock.settimeout(0.05)
        self.host, self.port = self._sock.getsockname()
        self.packets_in = 0
        self.packets_out = 0

    @property
    def address(self) -> tuple[str, int]:
        return (self.host, self.port)

    def build_state_message(self) -> dict[str, Any]:
        obs = self.plant.observe(self.entity)
        pose = obs["pose"]
        vel = obs.get("velocity", [0.0, 0.0, 0.0])
        ang = obs.get("angular_velocity", [0.0, 0.0, 0.0])
        joints = obs.get("joints") or {}
        jvel = obs.get("joint_vel") or {}
        names = sorted(joints)
        return {
            "t": float(obs["t"]),
            "joint_states": {
                "name": names,
                "position": [float(joints[n]) for n in names],
                "velocity": [float(jvel.get(n, 0.0)) for n in names],
            },
            "odom": {
                "pose": {"x": float(pose[0]), "y": float(pose[1]), "z": float(pose[2]), "yaw": float(pose[3])},
                "twist": {"vx": float(vel[0]), "vy": float(vel[1]), "vz": float(vel[2]), "wz": float(ang[2])},
            },
            **({"hand": obs["hand"]} if "hand" in obs else {}),
            **({"hands": obs["hands"]} if "hands" in obs else {}),
        }

    def apply_command(self, msg: dict[str, Any]) -> dict[str, Any]:
        """Translate a ROS 2 `cmd_vel` / `joint_trajectory` / `ee_target` / `gripper` payload into plant commands."""
        acks: list[dict[str, Any]] = []
        if "cmd_vel" in msg:
            cv = msg["cmd_vel"]
            lin = cv.get("linear") or {}
            ang = cv.get("angular") or {}
            acks.append(self.plant.command({
                "verb": "move_by_speed",
                "vx": float(lin.get("x", 0.0)),
                "vy": float(lin.get("y", 0.0)),
                "vz": float(lin.get("z", 0.0)),
                "yaw_rate": float(ang.get("z", 0.0)),
                "ttl_s": float(msg.get("ttl_s", 0.5)),
            }, robot=self.entity))
        if "joint_trajectory" in msg:
            jt = msg["joint_trajectory"]
            pos = jt.get("positions") or {}
            if isinstance(pos, list) and "names" in jt:
                pos = dict(zip(jt["names"], pos))
            acks.append(self.plant.command({"verb": "set_joints", "joints": pos}, robot=self.entity))
        if "ee_target" in msg:
            t = msg["ee_target"]
            if isinstance(t, dict):
                for arm_name, xyz in t.items():
                    acks.append(self.plant.command(
                        {"verb": "move_hand_to", "arm": str(arm_name), "x": float(xyz[0]), "y": float(xyz[1]), "z": float(xyz[2])},
                        robot=self.entity,
                    ))
            else:
                acks.append(self.plant.command(
                    {"verb": "move_hand_to", "x": float(t[0]), "y": float(t[1]), "z": float(t[2])},
                    robot=self.entity,
                ))
        if "gripper" in msg:
            g = msg["gripper"]
            if isinstance(g, dict):
                for arm_name, val in g.items():
                    cmd = {"verb": "grip", "arm": str(arm_name)}
                    if isinstance(val, bool):
                        cmd["close"] = val
                    else:
                        cmd["amount"] = float(val)
                    acks.append(self.plant.command(cmd, robot=self.entity))
            else:
                cmd = {"verb": "grip", "close": bool(g)} if isinstance(g, bool) else {"verb": "grip", "amount": float(g)}
                acks.append(self.plant.command(cmd, robot=self.entity))
        self.packets_in += 1
        ok = all(a.get("ok", False) for a in acks) if acks else True
        return {"ok": ok, "acks": acks}

    def serve_one(self, *, step_dt: float | None = None, timeout: float = 2.0) -> dict[str, Any]:
        """Accept one request connection, process one JSON line, optionally step MuJoCo, and reply with state."""
        self._sock.settimeout(timeout)
        conn, _ = self._sock.accept()
        with conn:
            conn.settimeout(timeout)
            buf = b""
            while b"\n" not in buf:
                chunk = conn.recv(65536)
                if not chunk:
                    break
                buf += chunk
            line = buf.split(b"\n", 1)[0].decode("utf-8").strip()
            req = json.loads(line) if line else {}
            res = self.apply_command(req) if req else {"ok": True, "acks": []}
            if step_dt is not None and step_dt > 0:
                self.plant.step(float(step_dt))
            reply = {"ack": res, "state": self.build_state_message()}
            conn.sendall((json.dumps(reply) + "\n").encode("utf-8"))
            self.packets_out += 1
            return reply

    def close(self) -> None:
        try:
            self._sock.close()
        except OSError:
            pass
