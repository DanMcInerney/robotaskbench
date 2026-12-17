"""L1 LeRobot `Robot` bridge (`rtb-bridge-lerobot`): exposes `<joint>.pos` & base velocity observations/actions
over a loopback TCP JSON-lines socket for any imported arm or mobile manipulator."""

from __future__ import annotations

import json
import socket
from typing import Any


class LeRobotBridge:
    """Loopback LeRobot-compatible JSON bridge (`<joint>.pos`, `x.vel`, `y.vel`, `theta.vel`)."""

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

    def get_observation(self) -> dict[str, Any]:
        obs = self.plant.observe(self.entity)
        out: dict[str, Any] = {"t": float(obs["t"])}
        for jname, q in (obs.get("joints") or {}).items():
            out[f"{jname}.pos"] = float(q)
        vel = obs.get("velocity") or [0.0, 0.0, 0.0]
        ang = obs.get("angular_velocity") or [0.0, 0.0, 0.0]
        out["x.vel"] = float(vel[0])
        out["y.vel"] = float(vel[1])
        out["theta.vel"] = float(ang[2])
        if "hand" in obs:
            out["hand"] = list(obs["hand"])
        if "hands" in obs:
            out["hands"] = {k: list(v) for k, v in obs["hands"].items()}
        return out

    def send_action(self, action: dict[str, Any]) -> dict[str, Any]:
        joints = {k[:-4]: float(v) for k, v in action.items() if k.endswith(".pos")}
        acks = []
        if joints:
            acks.append(self.plant.command({"verb": "set_joints", "joints": joints}, robot=self.entity))
        if "gripper" in action:
            g = action["gripper"]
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
        if any(k in action for k in ("x.vel", "y.vel", "theta.vel")):
            acks.append(self.plant.command({
                "verb": "move_by_speed",
                "vx": float(action.get("x.vel", 0.0)),
                "vy": float(action.get("y.vel", 0.0)),
                "yaw_rate": float(action.get("theta.vel", 0.0)),
                "ttl_s": float(action.get("ttl_s", 0.5)),
            }, robot=self.entity))
        self.packets_in += 1
        return {"ok": all(a.get("ok", False) for a in acks) if acks else True}

    def serve_one(self, *, step_dt: float | None = None, timeout: float = 2.0) -> dict[str, Any]:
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
            action = json.loads(line) if line else {}
            ack = self.send_action(action) if action else {"ok": True}
            if step_dt is not None and step_dt > 0:
                self.plant.step(float(step_dt))
            reply = {"ack": ack, "observation": self.get_observation()}
            conn.sendall((json.dumps(reply) + "\n").encode("utf-8"))
            self.packets_out += 1
            return reply

    def close(self) -> None:
        try:
            self._sock.close()
        except OSError:
            pass
