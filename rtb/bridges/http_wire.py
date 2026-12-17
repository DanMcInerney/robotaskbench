"""Lean home-network HTTP REST + MJPEG wire (`HttpRestRobotWire`) for Wi-Fi / LAN robots.

Allows any solver (or real LAN client) to control and observe a robot using standard HTTP requests just like a
consumer/home-network robot (`GET /state`, `GET /camera.jpg`, `GET /camera/<view>.jpg`, `GET /camera.mjpeg`,
`POST /cmd_vel`, `POST /joints`, `POST /gripper`, `POST /ackermann`, `POST /land`, `POST /stop`) with zero
external dependencies and ~15 MB RSS!
"""

from __future__ import annotations

import base64
import json
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from ..kits.wire import WIFI, WIFI_TOLERANCE, KitLink, Wire
from ..robots.traits import RobotTraits


def _traits_for_ref(robot_ref: str) -> RobotTraits | None:
    from ..core.categories import imported_traits

    return imported_traits(robot_ref)


def http_wire_about(robot_ref: str, options: dict, look: str = "basic", *, port: int = 8080) -> str:
    traits = _traits_for_ref(robot_ref)
    name = traits.name if traits is not None else robot_ref
    camera = ("`GET /camera.jpg`, `GET /camera/<view>.jpg`, `GET /camera.mjpeg`, "
              if traits is not None and traits.camera_enabled(options) else "")
    return (
        f"The robot (`{name}`) exposes a standard HTTP REST + MJPEG API on your network at `http://$ROBOT_HOST:{port}`: "
        "`GET /state` (JSON sensors: imu, joints, gps, proximity, bumper, force_torque — no ground-truth world pose), "
        f"{camera}and JSON POST commands "
        "`POST /cmd_vel`, `POST /ackermann`, `POST /joints`, `POST /gripper`, `POST /land`, `POST /stop`."
    )


class HttpRestRobotWire(Wire):
    """Stdlib threaded HTTP REST + MJPEG wire bound at `http://<host>:<port>`."""

    logs_commands = True
    binds = True

    def __init__(self, host: str, port: int = 8080, *, robot_ref: str = ""):
        super().__init__(host)
        self.robot_ref = robot_ref
        self._entity = "robot"
        self._pending: queue.SimpleQueue[dict[str, Any]] = queue.SimpleQueue()
        self._lock = threading.Lock()
        self._state_json: bytes = b"{}"
        self._cam_jpg: bytes = b""
        self._views_jpg: dict[str, bytes] = {}
        self._srv: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.port = int(port)
        self._start_http()

    def _start_http(self) -> None:
        wire = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def _reply_json(self, code: int, body: dict[str, Any]) -> None:
                raw = json.dumps(body).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:  # noqa: N802
                if wire.is_cut:
                    self.send_error(503)
                    return
                if self.path == "/state":
                    with wire._lock:
                        raw = wire._state_json
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                elif self.path == "/camera.jpg":
                    with wire._lock:
                        jpg = wire._cam_jpg
                    if not jpg:
                        self.send_error(503, "no frame")
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(jpg)))
                    self.end_headers()
                    self.wfile.write(jpg)
                elif self.path.startswith("/camera/") and self.path.endswith(".jpg"):
                    vname = self.path[len("/camera/"):-4]
                    with wire._lock:
                        jpg = wire._views_jpg.get(vname, b"")
                    if not jpg:
                        self.send_error(404)
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(jpg)))
                    self.end_headers()
                    self.wfile.write(jpg)
                elif self.path == "/camera.mjpeg":
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.end_headers()
                    try:
                        while not wire.is_cut:
                            with wire._lock:
                                jpg = wire._cam_jpg
                            if jpg:
                                self.wfile.write(
                                    b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                    + str(len(jpg)).encode()
                                    + b"\r\n\r\n" + jpg + b"\r\n"
                                )
                                self.wfile.flush()
                            time.sleep(0.08)
                    except OSError:
                        pass
                else:
                    self.send_error(404)

            def do_POST(self) -> None:  # noqa: N802
                if wire.is_cut:
                    self.send_error(503)
                    return
                n = int(self.headers.get("Content-Length", "0") or "0")
                raw = self.rfile.read(min(n, 262144)) if n > 0 else b"{}"
                try:
                    data = json.loads(raw.decode("utf-8")) if raw else {}
                except (UnicodeDecodeError, json.JSONDecodeError):
                    self._reply_json(400, {"ok": False, "error": "invalid json"})
                    return
                if self.path == "/cmd_vel":
                    wire._pending.put({
                        "verb": "move_by_speed",
                        "vx": float(data.get("vx", 0.0)),
                        "vy": float(data.get("vy", 0.0)),
                        "vz": float(data.get("vz", 0.0)),
                        "yaw_rate": float(data.get("yaw_rate", data.get("wz", 0.0))),
                        "ttl_s": float(data.get("ttl_s", 0.6)),
                    })
                elif self.path == "/ackermann":
                    wire._pending.put({
                        "verb": "drive_ackermann",
                        "speed": float(data.get("speed", 0.0)),
                        "steer": float(data.get("steer", 0.0)),
                        "ttl_s": float(data.get("ttl_s", 0.6)),
                    })
                elif self.path == "/joints":
                    joints = data.get("joints") if isinstance(data.get("joints"), dict) else data
                    wire._pending.put({"verb": "set_joints", "joints": {str(k): float(v) for k, v in joints.items()}})
                elif self.path == "/gripper":
                    cmd: dict[str, Any] = {"verb": "grip", "amount": float(data.get("amount", 1.0 if data.get("close", True) else 0.0))}
                    if data.get("arm"):
                        cmd["arm"] = str(data["arm"])
                    wire._pending.put(cmd)
                elif self.path == "/land":
                    wire._pending.put({"verb": "land"})
                elif self.path == "/stop":
                    wire._pending.put({"verb": "stop"})
                else:
                    self._reply_json(404, {"ok": False, "error": f"unknown endpoint {self.path}"})
                    return
                self._reply_json(200, {"ok": True})

        srv = ThreadingHTTPServer((self.host, self.port), _Handler)
        self.port = int(srv.server_address[1])
        self._srv = srv
        self._thread = threading.Thread(target=srv.serve_forever, daemon=True, name="rtb-http-wire")
        self._thread.start()

    def attach(self, plant, robot: str = "robot") -> None:
        self._entity = robot

    def waiting(self) -> bool:
        return not self._pending.empty()

    def receive(self, ep, plant) -> None:
        if self.is_cut:
            while not self._pending.empty():
                try:
                    self._pending.get_nowait()
                except queue.Empty:
                    break
            return
        side = ep.sides[self._entity]
        while not self._pending.empty():
            try:
                cmd = self._pending.get_nowait()
            except queue.Empty:
                break
            side.command(cmd)

    def send(self, ep, plant) -> None:
        if self.is_cut:
            return
        side = ep.sides[self._entity]
        obs = side.obs if getattr(side, "obs", None) is not None else plant.observe(self._entity)
        # Strip world-frame oracle fields — emit strictly real hardware sensors!
        safe_state: dict[str, Any] = {"t": round(float(obs.get("t", ep.t)), 4)}
        for k in ("joints", "joint_vel", "imu", "proximity", "bumper", "force_torque", "flight_mode"):
            if k in obs:
                safe_state[k] = obs[k]
        if isinstance(obs.get("gps"), dict):
            safe_state["gps"] = {k: v for k, v in obs["gps"].items() if k != "enu_m"}
        cam = obs.get("camera")
        jpg = b""
        views_jpg: dict[str, bytes] = {}
        if isinstance(cam, dict):
            if cam.get("data"):
                jpg = base64.b64decode(cam["data"])
            if isinstance(cam.get("views"), dict):
                for vn, vf in cam["views"].items():
                    if isinstance(vf, dict) and vf.get("data"):
                        views_jpg[str(vn)] = base64.b64decode(vf["data"])
        raw_state = json.dumps(safe_state, separators=(",", ":")).encode("utf-8")
        with self._lock:
            self._state_json = raw_state
            if jpg:
                self._cam_jpg = jpg
            if views_jpg:
                self._views_jpg.update(views_jpg)

    def address(self) -> dict:
        return {"HTTP REST + MJPEG": f"http://{self.host}:{self.port}"}

    def cut(self) -> None:
        super().cut()

    def close(self) -> None:
        self.is_cut = True
        if self._srv is not None:
            try:
                self._srv.shutdown()
                self._srv.server_close()
            except Exception:
                pass
            self._srv = None


def http_kit_link(robot_ref: str) -> KitLink | None:
    traits = _traits_for_ref(robot_ref)
    if traits is None:
        return None
    has_cam = traits.camera_enabled({})

    class _BoundHttpWire(HttpRestRobotWire):
        def __init__(self, host: str, port: int = 8080):
            super().__init__(host, port=port, robot_ref=robot_ref)

    return KitLink(
        wire=_BoundHttpWire,
        about=lambda options, look="basic": http_wire_about(robot_ref, options, look),
        realtime=None,
        radio=WIFI,
        camera_on_link=has_cam,
        camera_stream=None,
        tolerance=WIFI_TOLERANCE,
        task_bands_s={},
        port_of=lambda side: 8080 if side in ("robot", "a") else 8081,
    )
