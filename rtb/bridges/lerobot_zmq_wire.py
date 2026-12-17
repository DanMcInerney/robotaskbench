"""Lean pure-`pyzmq` LeRobot 0.6.1 ZMQ wire (`LeRobotZmqWire`) for imported arms & mobile manipulators.

Speaks the exact wire protocol of unmodified LeRobot network hosts (`lekiwi_host` / ALOHA ZMQ):
- `zmq.PULL` on `tcp://<ROBOT_HOST>:5555` (`CONFLATE=1`, `RCVHWM=1`): JSON dict of joint positions in **degrees**
  (`<joint>.pos`, e.g. `left/shoulder.pos`, `right/shoulder.pos`, plus `gripper` / `left/gripper.pos` in `0..100%`)
  and optional mobile base velocities (`x.vel`, `y.vel`, `theta.vel` with 500 ms safety watchdog!).
- `zmq.PUSH` on `tcp://<ROBOT_HOST>:5556` (`SNDHWM=2`): JSON dict of joint positions in **degrees**, gripper `0..100%`,
  wrist force/torque & IMU telemetry, and base64-encoded JPEG frames for front + wrist (`wrist_left`, `wrist_right`)
  cameras.

Zero PyTorch imports, zero extra Docker containers (~25 MB RSS vs 600 MB–8 GB), 100% compatible with unmodified
`lerobot` ZMQ clients on a home or lab LAN!
"""

from __future__ import annotations

import json
import math
from typing import Any

from ..kits.wire import WIFI, WIFI_TOLERANCE, KitLink, Wire
from ..robots.traits import RobotTraits


def _traits_for_ref(robot_ref: str) -> RobotTraits | None:
    from ..core.categories import imported_traits

    return imported_traits(robot_ref)


def lerobot_zmq_about(robot_ref: str, options: dict, look: str = "basic", *, cmd_port: int = 5555, obs_port: int = 5556) -> str:
    """Authentic hardware brief for a LeRobot ZMQ robot host (zero RTB internals)."""
    traits = _traits_for_ref(robot_ref)
    name = traits.name if traits is not None else robot_ref
    arms = [m.name for m in traits.manipulators] if traits is not None else []
    joints = [j for m in (traits.manipulators if traits else ()) for j in m.joints]
    parts = [
        f"The robot (`{name}`) runs a LeRobot ZMQ host on your network at `$ROBOT_HOST`: "
        f"send JSON action dicts via `zmq.PUSH` to `tcp://$ROBOT_HOST:{cmd_port}` and receive JSON observations via "
        f"`zmq.PULL` from `tcp://$ROBOT_HOST:{obs_port}` (~20 Hz).",
        "Joint action/observation keys use `<joint>.pos` in **degrees** (gripper keys in **0..100%** where 0=open, 100=closed; "
        "bimanual arms expose independent left/right joint & gripper keys).",
    ]
    if joints:
        parts.append(f"Declared arms: {arms}; arm joints: {joints[:16]}.")
    if traits is not None and traits.locomotion.kind != "none":
        parts.append("Mobile base velocity keys: `x.vel` (m/s), `y.vel` (m/s), `theta.vel` (deg/s) with a 500 ms watchdog.")
    if traits is not None and traits.camera_enabled(options):
        from ..mujoco.camera import imported_views

        views = imported_views(traits, options)
        cam_names = ["front", *(v["name"] for v in views[1:])]
        parts.append(f"Cameras included as base64 JPEG strings under keys {cam_names} in each observation by default.")
        if views and views[0].get("depth"):
            parts.append('Send {"stream_depth": true} on the action socket for synchronized RGB-D. '
                         f'In this mode only fresh exposures ({views[0]["hz"]:g} Hz) include images. '
                         'Look for front_depth (aligned base64 16-bit PNG in millimetres, 0 invalid) '
                         'and camera_t (exposure time in seconds for all views). State continues at ~20 Hz. '
                         'Send {"stream_depth": false} to return to RGB.')
    return " ".join(parts)


class LeRobotZmqWire(Wire):
    """Pure-`pyzmq` LeRobot ZMQ wire (PULL :5555 CONFLATE, PUSH :5556 HWM=2, degrees + 0-100% gripper)."""

    logs_commands = True
    binds = True
    attach_after_reset = True

    def __init__(self, host: str, cmd_port: int = 5555, obs_port: int = 5556, *, robot_ref: str = ""):
        super().__init__(host)
        import zmq

        self.robot_ref = robot_ref
        self._entity = "robot"
        self._plant = None
        self._traits: RobotTraits | None = None
        self._ctx = zmq.Context()
        self._pull = self._ctx.socket(zmq.PULL)
        self._pull.setsockopt(zmq.CONFLATE, 1)
        self._pull.setsockopt(zmq.RCVHWM, 1)
        self._pull.setsockopt(zmq.LINGER, 0)
        if cmd_port == 0:
            self.cmd_port = int(self._pull.bind_to_random_port(f"tcp://{host}"))
        else:
            self._pull.bind(f"tcp://{host}:{cmd_port}")
            self.cmd_port = int(cmd_port)

        self._push = self._ctx.socket(zmq.PUSH)
        self._push.setsockopt(zmq.SNDHWM, 2)
        self._push.setsockopt(zmq.LINGER, 0)
        if obs_port == 0:
            self.obs_port = int(self._push.bind_to_random_port(f"tcp://{host}"))
        else:
            self._push.bind(f"tcp://{host}:{obs_port}")
            self.obs_port = int(obs_port)

        self._grip_joints: dict[str, tuple[str, float, float, bool]] = {}  # joint -> (arm_name, lo, hi, close_is_low)
        self._arm_grip_keys: dict[str, str] = {}  # key -> arm_name
        self._last_base_t = -1.0
        self._base_active = False
        self._last_pub_t = -1.0
        self._cam_enabled = True
        self._depth_enabled = False
        self._stream_depth = False
        self._sent_exposure = None
        self._imu_enabled = True

    def attach(self, plant, robot: str = "robot") -> None:
        self._plant = plant
        self._entity = robot
        self._stream_depth = False
        self._sent_exposure = None
        adapter = plant.body(robot)
        self._traits = getattr(adapter, "traits", None)
        if self._traits is None and self.robot_ref:
            self._traits = _traits_for_ref(self.robot_ref)
        opts = dict(getattr(adapter, "options", {}) or {})
        if self._traits is not None:
            from ..mujoco.camera import imported_views

            self._cam_enabled = self._traits.camera_enabled(opts)
            views = imported_views(self._traits, opts)
            self._depth_enabled = bool(views and views[0].get("depth"))
            self._imu_enabled = self._traits.sensor_cfg("imu", opts) is not None
            for m in self._traits.manipulators:
                self._arm_grip_keys[f"{m.name}_gripper.pos"] = m.name
                self._arm_grip_keys[f"{m.name}/gripper.pos"] = m.name
                for gj in m.gripper_joints:
                    jid = adapter._joint_ids.get(gj) if hasattr(adapter, "_joint_ids") else None
                    lo, hi = (
                        (float(adapter.model.jnt_range[jid, 0]), float(adapter.model.jnt_range[jid, 1]))
                        if jid is not None and adapter.model.jnt_limited[jid]
                        else (0.0, 0.04)
                    )
                    self._grip_joints[gj] = (m.name, lo, hi, bool(m.gripper_close_is_low))

    def waiting(self) -> bool:
        import zmq

        if self.is_cut:
            return False
        return bool(self._pull.poll(timeout=0, flags=zmq.POLLIN))

    def receive(self, ep, plant) -> None:
        import zmq

        if self.is_cut:
            while self._pull.poll(timeout=0, flags=zmq.POLLIN):
                try:
                    self._pull.recv(flags=zmq.NOBLOCK)
                except zmq.Again:
                    break
            return

        side = ep.sides[self._entity]
        got_base = False
        while self._pull.poll(timeout=0, flags=zmq.POLLIN):
            try:
                raw = self._pull.recv(flags=zmq.NOBLOCK)
            except zmq.Again:
                break
            try:
                action = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            if not isinstance(action, dict):
                continue

            if self._depth_enabled and isinstance(action.get("stream_depth"), bool):
                self._stream_depth = action["stream_depth"]

            joint_cmds: dict[str, float] = {}
            grip_cmds: dict[str, float] = {}
            for k, v in action.items():
                if not isinstance(v, (int, float)):
                    continue
                vf = float(v)
                if k in self._arm_grip_keys:
                    grip_cmds[self._arm_grip_keys[k]] = max(0.0, min(1.0, vf / 100.0))
                elif k == "gripper.pos":
                    amt = max(0.0, min(1.0, vf / 100.0))
                    if self._traits is not None and len(self._traits.manipulators) >= 2:
                        for m in self._traits.manipulators:
                            grip_cmds[m.name] = amt
                    else:
                        grip_cmds[""] = amt
                elif k.endswith(".pos"):
                    jname = k[:-4]
                    if jname in self._grip_joints:
                        arm_name, _lo, _hi, _cil = self._grip_joints[jname]
                        grip_cmds[arm_name] = max(0.0, min(1.0, vf / 100.0))
                    else:
                        # LeRobot ZMQ transmits arm joint targets in DEGREES -> convert to radians for MuJoCo
                        joint_cmds[jname] = math.radians(vf)
            if joint_cmds:
                side.command({"verb": "set_joints", "joints": joint_cmds})
            for arm_name, amt in grip_cmds.items():
                cmd = {"verb": "grip", "amount": amt}
                if arm_name:
                    cmd["arm"] = arm_name
                side.command(cmd)
            if any(k in action for k in ("x.vel", "y.vel", "theta.vel")):
                ack = side.command({
                    "verb": "move_by_speed",
                    "vx": float(action.get("x.vel", 0.0)),
                    "vy": float(action.get("y.vel", 0.0)),
                    "yaw_rate": math.radians(float(action.get("theta.vel", 0.0))),
                    "ttl_s": 0.5,
                })
                if ack["ok"]:
                    got_base = True
                    self._base_active = True
                    self._last_base_t = float(ep.t)

        # 500 ms safety watchdog for mobile base (identical to LeRobot lekiwi_host)
        if self._base_active and not got_base and (float(ep.t) - self._last_base_t) > 0.50:
            self._base_active = False
            side.command({"verb": "stop"})

    def send(self, ep, plant) -> None:
        import zmq

        if self.is_cut:
            return
        side = ep.sides[self._entity]
        raw_obs = side.obs if getattr(side, "obs", None) is not None else plant.observe(self._entity)
        obs = plant.agent_obs(raw_obs, self._entity) if hasattr(plant, "agent_obs") else raw_obs
        now = float(obs.get("t", ep.t))
        if now - self._last_pub_t < 0.045:
            return
        self._last_pub_t = now

        payload: dict[str, Any] = {"t": round(now, 4)}
        joints = obs.get("joints") or {}
        for jname, q_rad in joints.items():
            if jname in self._grip_joints:
                arm_name, lo, hi, close_is_low = self._grip_joints[jname]
                frac = (float(q_rad) - lo) / max(1e-6, hi - lo)
                pct = (1.0 - frac) * 100.0 if close_is_low else frac * 100.0
                pct_c = round(max(0.0, min(100.0, pct)), 2)
                payload[f"{jname}.pos"] = pct_c
                payload[f"{arm_name}_gripper.pos"] = pct_c
            else:
                payload[f"{jname}.pos"] = round(math.degrees(float(q_rad)), 3)

        if self._traits is not None and self._traits.locomotion.kind != "none":
            vel = obs.get("velocity") or [0.0, 0.0, 0.0]
            ang = obs.get("angular_velocity") or [0.0, 0.0, 0.0]
            payload["x.vel"] = round(float(vel[0]), 4)
            payload["y.vel"] = round(float(vel[1]), 4)
            payload["theta.vel"] = round(math.degrees(float(ang[2])), 3)

        if "force_torque" in obs:
            payload["force_torque"] = obs["force_torque"]
        if self._imu_enabled and "imu" in obs:
            payload["imu"] = obs["imu"]

        if self._cam_enabled:
            cam = obs.get("camera")
            # Repeating RGB-D at the state rate would queue stale images on the radio.
            # Never mark an exposure delivered until the nonblocking send succeeds.
            if isinstance(cam, dict) and (not self._stream_depth or cam.get("t") != self._sent_exposure):
                if cam.get("data"):
                    payload["front"] = cam["data"]
                    if self._stream_depth:
                        depth = cam["depth"]
                        if depth["format"] != "png16_mm" or not depth["data"]:
                            raise ValueError("missing aligned front depth")
                        payload["front_depth"] = depth["data"]
                        payload["camera_t"] = cam["t"]
                views = cam.get("views")
                if isinstance(views, dict):
                    for vname, vframe in views.items():
                        if isinstance(vframe, dict) and vframe.get("data"):
                            payload[str(vname)] = vframe["data"]

        try:
            self._push.send_string(json.dumps(payload, separators=(",", ":")), flags=zmq.NOBLOCK)
            if "camera_t" in payload:
                self._sent_exposure = payload["camera_t"]
        except zmq.Again:
            pass

    def address(self) -> dict:
        return {
            "LeRobot ZMQ cmd (PULL)": f"tcp://{self.host}:{self.cmd_port}",
            "LeRobot ZMQ obs (PUSH)": f"tcp://{self.host}:{self.obs_port}",
        }

    def cut(self) -> None:
        super().cut()

    def close(self) -> None:
        self.is_cut = True
        for sock in (self._pull, self._push):
            try:
                sock.close(linger=0)
            except Exception:
                pass
        try:
            self._ctx.term()
        except Exception:
            pass


def lerobot_kit_link(robot_ref: str) -> KitLink | None:
    """Construct a `KitLink` serving pure-`pyzmq` LeRobot ZMQ (:5555/:5556) for `robot_ref`."""
    traits = _traits_for_ref(robot_ref)
    if traits is None:
        return None
    has_cam = traits.camera_enabled({})

    class _BoundLeRobotZmqWire(LeRobotZmqWire):
        def __init__(self, host: str, port: int = 5555):
            super().__init__(host, cmd_port=port, obs_port=port + 1, robot_ref=robot_ref)

    return KitLink(
        wire=_BoundLeRobotZmqWire,
        about=lambda options, look="basic": lerobot_zmq_about(robot_ref, options, look),
        realtime=None,
        radio=WIFI,
        camera_on_link=has_cam,
        camera_stream=None,
        tolerance=WIFI_TOLERANCE,
        task_bands_s={},
        port_of=lambda side: 5555 if side in ("robot", "a") else 5565,
    )
