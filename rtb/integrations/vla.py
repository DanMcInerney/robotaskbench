"""Zero-glue VLA & Action-Chunking Policy Bridges (`rtb/integrations/vla.py`).

Connects external Vision-Language-Action (VLA) & imitation-learning policy servers directly to RTB's
zero-Docker `step_locked` runner or `RTBEnv` with zero custom glue code:
- `OpenPIClient`: speaks OpenPI (pi0 / pi0.5) JSON HTTP action-chunking protocol (`POST /infer`,
  sending `{observation: {state, images}, prompt}` and executing `execute_horizon` steps per chunk).
- `LeRobotPolicyClient`: speaks LeRobot policy server JSON protocol (`{observation.state, task}` -> `{action}`).
- `MockVLAServer`: zero-dependency stdlib HTTP server implementing both protocols for instant local testing.
- `evaluate_vla(...)`: one-function evaluation returning full RTB score, partial breakdown, and timing.
"""

from __future__ import annotations

import base64
import enum
import io
import json
import threading
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..core.agents import Agent
from ..core.case import Case
from ..core.http_retry import post_json_with_retry
from ..moves import no_move, refused
from ..trial.step_locked import run_step_locked


class _ServerPhase(enum.Enum):
    IDLE = "idle"
    SERVING = "serving"
    CLOSED = "closed"


_SERVER_NEXT: dict[_ServerPhase, frozenset[_ServerPhase]] = {
    _ServerPhase.IDLE: frozenset({_ServerPhase.SERVING, _ServerPhase.CLOSED}),
    _ServerPhase.SERVING: frozenset({_ServerPhase.CLOSED}),
    _ServerPhase.CLOSED: frozenset(),
}


def _encode_rgb_png_b64(rgb: np.ndarray) -> str:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _extract_state_vector(obs: dict[str, Any]) -> list[float]:
    pose = obs.get("pose")
    if pose is None and isinstance(obs.get("state"), dict):
        pose = obs["state"].get("pose")
    out = [float(x) for x in (pose or [0.0, 0.0, 0.0, 0.0])[:4]]
    while len(out) < 4:
        out.append(0.0)
    joints = obs.get("joints") or (obs.get("state", {}).get("joints") if isinstance(obs.get("state"), dict) else None)
    if isinstance(joints, dict):
        out.extend(float(v) for _, v in sorted(joints.items()) if isinstance(v, (int, float)))
    elif isinstance(joints, (list, tuple)):
        out.extend(float(v) for v in joints)
    return [round(v, 5) for v in out]


def _vec_to_rtb_command(robot_name: str, action: list[float] | dict[str, Any]) -> dict[str, Any]:
    if isinstance(action, dict):
        return action
    a = [float(x) for x in action]
    rname = Path(str(robot_name)).name.lower()
    if rname == "so101":
        names = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
        return {"verb": "send_action", **{f"{n}.pos": a[i] if i < len(a) else 0.0 for i, n in enumerate(names)}}
    if rname == "b601":
        names = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_yaw", "wrist_roll", "gripper")
        return {"verb": "send_action", **{f"{n}.pos": a[i] if i < len(a) else 0.0 for i, n in enumerate(names)}}
    if rname == "lekiwi":
        cmd: dict[str, Any] = {
            "verb": "send_action",
            "x.vel": a[0] if len(a) > 0 else 0.0,
            "y.vel": a[1] if len(a) > 1 else 0.0,
            "theta.vel": a[2] if len(a) > 2 else 0.0,
        }
        if len(a) >= 9:
            arm_names = ("arm_shoulder_pan", "arm_shoulder_lift", "arm_elbow_flex", "arm_wrist_flex", "arm_wrist_roll", "arm_gripper")
            for idx, n in enumerate(arm_names, start=3):
                cmd[f"{n}.pos"] = a[idx]
        return cmd
    if rname == "franka_panda":
        jnames = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "joint7")
        joints = {n: a[i] for i, n in enumerate(jnames) if i < len(a)}
        if len(a) > 7:
            joints["actuator8"] = 255.0 * max(0.0, min(1.0, 1.0 - a[7]))
        return {"verb": "set_joints", "joints": joints}
    if rname == "aloha":
        jnames = (
            "left/waist", "left/shoulder", "left/elbow", "left/forearm_roll", "left/wrist_angle", "left/wrist_rotate",
            "left/gripper",
            "right/waist", "right/shoulder", "right/elbow", "right/forearm_roll", "right/wrist_angle", "right/wrist_rotate",
            "right/gripper",
        )
        return {"verb": "set_joints", "joints": {n: a[i] for i, n in enumerate(jnames) if i < len(a)}}
    if rname == "delivery_rover":
        return {
            "verb": "drive_ackermann",
            "speed": a[0] if len(a) > 0 else 0.0,
            "steer": a[1] if len(a) > 1 else 0.0,
            "ttl_s": 0.25,
        }
    if rname in ("scout_drone", "crazyflie"):
        return {
            "verb": "move_by_speed",
            "vx": a[0] if len(a) > 0 else 0.0,
            "vy": a[1] if len(a) > 1 else 0.0,
            "vz": a[2] if len(a) > 2 else 0.0,
            "yaw_rate": a[3] if len(a) > 3 else 0.0,
            "ttl_s": 0.25,
        }
    if rname == "stretch3" and len(a) >= 7:
        # [lift, arm, wrist_yaw, wrist_pitch, wrist_roll, gripper, vx, wz]
        jnames = ("joint_lift", "arm", "joint_wrist_yaw", "joint_wrist_pitch", "joint_wrist_roll", "gripper")
        return {"verb": "set_joints", "joints": {n: a[i] for i, n in enumerate(jnames) if i < len(a)}}
    return {
        "verb": "move_by_speed",
        "vx": a[0] if len(a) > 0 else 0.0,
        "vy": a[1] if len(a) > 1 else 0.0,
        "yaw_rate": a[2] if len(a) > 2 else 0.0,
        "ttl_s": 0.2,
    }


class OpenPIClient(Agent):
    """Action-chunking HTTP client speaking the OpenPI (pi0 / pi0.5) inference protocol."""

    name = "openpi-vla"
    privileged = False
    speaks = "sdk"

    def __init__(
        self,
        url: str,
        *,
        execute_horizon: int = 8,
        endpoint: str = "/infer",
        timeout_s: float = 15.0,
    ):
        base = url.strip().rstrip("/")
        if base.startswith("openpi://"):
            base = "http://" + base[len("openpi://"):]
        elif base.startswith("policy://"):
            base = "http://" + base[len("policy://"):]
        self.url = base
        self.endpoint = endpoint if endpoint.startswith("/") else "/" + endpoint
        self.execute_horizon = max(1, int(execute_horizon))
        self.timeout_s = float(timeout_s)
        self._queue: deque[Any] = deque()
        self._prompt: str = ""
        self._robot_name: str = "turtlebot3"
        self.queries: int = 0

    def reset(self, case: Case, world, obs: dict) -> None:
        self._queue.clear()
        self._prompt = case.say
        self._robot_name = case.robot.name
        self.queries = 0

    def _query(self, obs: dict[str, Any]) -> list[Any]:
        images: dict[str, str] = {}
        cam = obs.get("camera")
        if isinstance(cam, dict):
            views = cam.get("views")
            if isinstance(views, dict) and views:
                for vname, arr in views.items():
                    if isinstance(arr, np.ndarray):
                        key = "base_0_rgb" if vname == "front" else f"{vname}_0_rgb"
                        images[key] = _encode_rgb_png_b64(arr)
            elif isinstance(cam.get("rgb"), np.ndarray):
                images["base_0_rgb"] = _encode_rgb_png_b64(cam["rgb"])
        payload = {
            "observation": {
                "state": _extract_state_vector(obs),
                "images": images,
            },
            "prompt": self._prompt,
            "robot": self._robot_name,
            "t": float(obs.get("t", 0.0)),
        }
        body = post_json_with_retry(f"{self.url}{self.endpoint}", payload, timeout_s=self.timeout_s)
        self.queries += 1
        if not isinstance(body, dict):
            return []
        actions = body.get("actions") or body.get("action_chunk")
        if isinstance(actions, list) and actions:
            return actions[:self.execute_horizon]
        if "action" in body:
            return [body["action"]]
        return []

    def act(self, obs: dict, truth=None) -> list[dict]:
        if not self._queue:
            chunk = self._query(obs)
            self._queue.extend(chunk)
        if not self._queue:
            return []
        nxt = self._queue.popleft()
        return [_vec_to_rtb_command(self._robot_name, nxt)]


class LeRobotPolicyClient(Agent):
    """Single-step or chunked HTTP client speaking LeRobot's `{observation.state, task}` -> `{action}` protocol."""

    name = "lerobot-policy"
    privileged = False
    speaks = "sdk"

    def __init__(self, url: str, *, endpoint: str = "/act", timeout_s: float = 15.0):
        base = url.strip().rstrip("/")
        if base.startswith("lerobot://"):
            base = "http://" + base[len("lerobot://"):]
        elif base.startswith("policy://"):
            base = "http://" + base[len("policy://"):]
        self.url = base
        self.endpoint = endpoint if endpoint.startswith("/") else "/" + endpoint
        self.timeout_s = float(timeout_s)
        self._task: str = ""
        self._robot_name: str = "turtlebot3"
        self.queries: int = 0

    def reset(self, case: Case, world, obs: dict) -> None:
        self._task = case.say
        self._robot_name = case.robot.name
        self.queries = 0

    def act(self, obs: dict, truth=None) -> list[dict]:
        payload: dict[str, Any] = {
            "observation.state": _extract_state_vector(obs),
            "task": self._task,
            "robot": self._robot_name,
            "t": float(obs.get("t", 0.0)),
        }
        cam = obs.get("camera")
        if isinstance(cam, dict):
            views = cam.get("views")
            if isinstance(views, dict) and views:
                for vname, arr in views.items():
                    if isinstance(arr, np.ndarray):
                        payload[f"observation.images.{vname}"] = _encode_rgb_png_b64(arr)
            elif isinstance(cam.get("rgb"), np.ndarray):
                payload["observation.images.front"] = _encode_rgb_png_b64(cam["rgb"])
        body = post_json_with_retry(f"{self.url}{self.endpoint}", payload, timeout_s=self.timeout_s)
        self.queries += 1
        act = body.get("action") if isinstance(body, dict) else None
        if act is None:
            return []
        return [_vec_to_rtb_command(self._robot_name, act)]


class MockVLAServer:
    """Zero-dependency stdlib HTTP server speaking both OpenPI (`/infer`) and LeRobot (`/act`) for testing."""

    def __init__(
        self,
        policy_fn: Callable[[dict[str, Any]], list[list[float]] | list[float]] | None = None,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
    ):
        self._policy_fn = policy_fn or (lambda req: [[0.2, 0.0, 0.0]] * 4)
        self._host = host
        self._port = port
        self._srv: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._phase = _ServerPhase.IDLE
        self._lock = threading.Lock()
        self.requests: list[dict[str, Any]] = []

    def _to(self, new: _ServerPhase) -> None:
        if new not in _SERVER_NEXT[self._phase]:
            raise no_move("MockVLAServer", self._phase, new)
        self._phase = new

    @property
    def url(self) -> str:
        if self._srv is None:
            raise refused("MockVLAServer", "url", self._phase)
        h, p = self._srv.server_address[:2]
        return f"http://{h}:{p}"

    def start(self) -> str:
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002
                return

            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
                parent.requests.append({"path": self.path, "body": body})
                out = parent._policy_fn(body)
                if self.path.rstrip("/") == "/infer":
                    chunk = out if (isinstance(out, list) and out and isinstance(out[0], (list, dict))) else [out]
                    resp = {"actions": chunk}
                else:
                    act = out[0] if (isinstance(out, list) and out and isinstance(out[0], (list, dict))) else out
                    resp = {"action": act}
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        with self._lock:
            self._to(_ServerPhase.SERVING)
            self._srv = ThreadingHTTPServer((self._host, self._port), _Handler)
            self._thread = threading.Thread(target=self._srv.serve_forever, daemon=True)
            self._thread.start()
        return self.url

    def close(self) -> None:
        with self._lock:
            if self._phase is _ServerPhase.CLOSED:
                return
            was_serving = self._phase is _ServerPhase.SERVING
            self._to(_ServerPhase.CLOSED)
            srv, th = self._srv, self._thread
            self._srv, self._thread = None, None
        if srv is not None:
            if was_serving:
                srv.shutdown()
                if th is not None:
                    th.join(timeout=5.0)
            srv.server_close()

    def __enter__(self) -> MockVLAServer:
        self.start()
        return self

    def __exit__(self, *args) -> None:
        self.close()


def evaluate_vla(
    case_or_chain: Case | str | Path,
    url: str,
    *,
    protocol: str = "openpi",
    robot: str | None = None,
    seed: int = 0,
    execute_horizon: int = 8,
    cameras: list[str] | tuple[str, ...] | None = ("front", "third_person"),
    camera_size: tuple[int, int] = (224, 224),
    visual_dr: bool | dict[str, Any] = False,
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run one zero-Docker evaluation of an OpenPI or LeRobot VLA policy server with live GPU-rendered RGB views."""
    client: Agent = (
        LeRobotPolicyClient(url)
        if protocol.lower() == "lerobot" or url.startswith("lerobot://")
        else OpenPIClient(url, execute_horizon=execute_horizon)
    )
    res = run_step_locked(
        case_or_chain,
        robot=robot,
        seed=seed,
        agent=client,
        cameras=cameras,
        camera_size=camera_size,
        visual_dr=visual_dr,
        out_dir=out_dir,
    )
    res["vla_protocol"] = protocol
    res["vla_queries"] = getattr(client, "queries", 0)
    return res
