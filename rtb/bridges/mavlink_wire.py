"""Lean in-process MAVLink v2 UDP wire (`MavlinkUdpWire`) for ArduPilot / PX4 drones & vehicles.

Speaks authentic binary MAVLink v2 (`0xFD` framing, exact X.25 CRC-16 with official CRC_EXTRA seeds) over UDP
(`udp://<ROBOT_HOST>:14550`, zero extra Docker containers, ~20 MB RSS), plus an optional companion HTTP MJPEG /
snapshot camera server (`http://<ROBOT_HOST>:19860/snapshot.jpg`, `/stream.mjpeg`).

100% wire-compatible with unmodified `pymavlink`, `MAVSDK`, `QGroundControl`, or raw UDP MAVLink v2 clients —
making aerial tasks such as `task-28`, `task-29`, `task-30`, `task-35`, and `task-36` solvable over a real flight-controller
protocol including genuine `MAV_CMD_NAV_TAKEOFF`, `SET_POSITION_TARGET_LOCAL_NED`, and `MAV_CMD_NAV_LAND` disarming!
"""

from __future__ import annotations

import base64
import math
import queue
import socket
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from ..kits.wire import WIFI, WIFI_TOLERANCE, CameraStream, KitLink, Wire
from ..robots.traits import RobotTraits

MAVLINK2_STX = 0xFD

# Official MAVLink v2 message IDs and CRC_EXTRA bytes (from common.xml / minimal.xml)
MSG_HEARTBEAT = 0
MSG_SYS_STATUS = 1
MSG_SET_MODE = 11
MSG_ATTITUDE = 30
MSG_LOCAL_POSITION_NED = 32
MSG_GLOBAL_POSITION_INT = 33
MSG_COMMAND_LONG = 76
MSG_COMMAND_ACK = 77
MSG_SET_POSITION_TARGET_LOCAL_NED = 84

CRC_EXTRA: dict[int, int] = {
    MSG_HEARTBEAT: 50,
    MSG_SYS_STATUS: 124,
    MSG_SET_MODE: 89,
    MSG_ATTITUDE: 39,
    MSG_LOCAL_POSITION_NED: 185,
    MSG_GLOBAL_POSITION_INT: 104,
    MSG_COMMAND_LONG: 152,
    MSG_COMMAND_ACK: 143,
    MSG_SET_POSITION_TARGET_LOCAL_NED: 143,
}

# Official MAV_CMD codes
MAV_CMD_NAV_LAND = 21
MAV_CMD_NAV_TAKEOFF = 22
MAV_CMD_DO_SET_MODE = 176
MAV_CMD_COMPONENT_ARM_DISARM = 400

MAV_RESULT_ACCEPTED = 0
MAV_RESULT_UNSUPPORTED = 3


def mavlink_crc16(data: bytes, crc_extra: int) -> int:
    """Exact MAVLink X.25 CRC-16-CCITT (MCRF4XX) with trailing CRC_EXTRA byte."""
    crc = 0xFFFF
    for b in data:
        tmp = b ^ (crc & 0xFF)
        tmp ^= (tmp << 4) & 0xFF
        crc = ((crc >> 8) ^ (tmp << 8) ^ (tmp << 3) ^ (tmp >> 4)) & 0xFFFF
    tmp = (crc_extra & 0xFF) ^ (crc & 0xFF)
    tmp ^= (tmp << 4) & 0xFF
    crc = ((crc >> 8) ^ (tmp << 8) ^ (tmp << 3) ^ (tmp >> 4)) & 0xFFFF
    return crc


def pack_mavlink2(msgid: int, payload: bytes, *, seq: int = 0, sysid: int = 1, compid: int = 1) -> bytes:
    """Pack a valid MAVLink v2 frame (zero-trimmed payload per MAVLink2 wire spec)."""
    trimmed = payload.rstrip(b"\x00")
    if not trimmed:
        trimmed = b"\x00"
    header = struct.pack(
        "<BBBBBBBHB",
        MAVLINK2_STX,
        len(trimmed),
        0,  # incompat_flags
        0,  # compat_flags
        seq & 0xFF,
        sysid & 0xFF,
        compid & 0xFF,
        msgid & 0xFFFF,
        (msgid >> 16) & 0xFF,
    )
    crc = mavlink_crc16(header[1:] + trimmed, CRC_EXTRA.get(msgid, 0))
    return header + trimmed + struct.pack("<H", crc)


def unpack_mavlink2(frame: bytes) -> tuple[int, int, int, bytes] | None:
    """Parse one MAVLink v2 frame -> `(msgid, sysid, compid, zero_padded_payload)` or None if invalid."""
    if len(frame) < 12 or frame[0] != MAVLINK2_STX:
        return None
    plen = frame[1]
    if len(frame) < 12 + plen:
        return None
    sysid = frame[5]
    compid = frame[6]
    msgid = frame[7] | (frame[8] << 8) | (frame[9] << 16)
    payload = frame[10 : 10 + plen]
    crc_rx = struct.unpack_from("<H", frame, 10 + plen)[0]
    if msgid in CRC_EXTRA:
        crc_calc = mavlink_crc16(frame[1 : 10 + plen], CRC_EXTRA[msgid])
        if crc_rx != crc_calc:
            return None
    # Pad trailing omitted zero bytes back to 64 bytes for safe struct.unpack_from
    return msgid, sysid, compid, payload + b"\x00" * max(0, 64 - len(payload))


def pack_command_long(
    command: int,
    p1: float = 0.0,
    p2: float = 0.0,
    p3: float = 0.0,
    p4: float = 0.0,
    p5: float = 0.0,
    p6: float = 0.0,
    p7: float = 0.0,
    *,
    target_sys: int = 1,
    target_comp: int = 1,
    confirmation: int = 0,
    seq: int = 0,
    sysid: int = 255,
    compid: int = 190,
) -> bytes:
    """Build a MAVLink2 `COMMAND_LONG` (msgid=76) UDP packet (wire format: 7*float, H, B, B, B)."""
    payload = struct.pack(
        "<7fHBBB",
        float(p1), float(p2), float(p3), float(p4), float(p5), float(p6), float(p7),
        int(command), int(target_sys), int(target_comp), int(confirmation),
    )
    return pack_mavlink2(MSG_COMMAND_LONG, payload, seq=seq, sysid=sysid, compid=compid)


def _enu_ned(x, y, z):
    """Swap east and north, invert the vertical. Its own inverse. GPS longitude follows world x."""
    return float(y), float(x), -float(z)


def _compass(yaw):
    """Counterclockwise from east to clockwise from north, or vice versa."""
    return math.remainder(math.pi / 2 - yaw, math.tau)


def pack_set_position_target_local_ned(
    *,
    x: float = 0.0,
    y: float = 0.0,
    z: float = 0.0,
    vx: float = 0.0,
    vy: float = 0.0,
    vz: float = 0.0,
    yaw: float = 0.0,
    yaw_rate: float = 0.0,
    type_mask: int = 0b0000_0111_1100_0111,  # default: velocity + yaw_rate control
    coordinate_frame: int = 8,  # MAV_FRAME_BODY_NED (8) or MAV_FRAME_LOCAL_NED (1)
    time_boot_ms: int = 0,
    target_sys: int = 1,
    target_comp: int = 1,
    seq: int = 0,
    sysid: int = 255,
    compid: int = 190,
) -> bytes:
    """Build a MAVLink2 `SET_POSITION_TARGET_LOCAL_NED` (msgid=84) UDP packet."""
    payload = struct.pack(
        "<I11fHBBB",
        int(time_boot_ms),
        float(x), float(y), float(z),
        float(vx), float(vy), float(vz),
        0.0, 0.0, 0.0,  # afx, afy, afz
        float(yaw), float(yaw_rate),
        int(type_mask),
        int(target_sys), int(target_comp), int(coordinate_frame),
    )
    return pack_mavlink2(MSG_SET_POSITION_TARGET_LOCAL_NED, payload, seq=seq, sysid=sysid, compid=compid)


def _traits_for_ref(robot_ref: str) -> RobotTraits | None:
    from ..core.categories import imported_traits

    return imported_traits(robot_ref)


def mavlink_about(robot_ref: str, options: dict, look: str = "basic", *, port: int = 14550, cam_port: int = 19860) -> str:
    """Authentic hardware brief for a MAVLink2 UDP flight controller (zero RTB internals)."""
    traits = _traits_for_ref(robot_ref)
    name = traits.name if traits is not None else robot_ref
    cam_on = traits is not None and traits.camera_enabled(options)
    telemetry = ["`HEARTBEAT` (1 Hz)", "`SYS_STATUS` (2 Hz)", "`LOCAL_POSITION_NED` (20 Hz, relative NED from takeoff origin)"]
    if traits is not None:
        imu = traits.sensor_cfg("imu", options)
        if imu is not None:
            hz = min(20., float(imu.get("hz", 20)))
            telemetry.append(f"`ATTITUDE` (up to {hz:g} Hz, FRD/NED)")
        gps = traits.sensor_cfg("gps", options)
        if gps is not None:
            hz = min(5., float(gps.get("hz", 5)))
            telemetry.append(f"`GLOBAL_POSITION_INT` (up to {hz:g} Hz when GNSS lock is available)")
    parts = [
        f"The drone (`{name}`) runs an ArduPilot-compatible MAVLink v2 flight controller on your network at "
        f"`udp://$ROBOT_HOST:{port}` (send any MAVLink2 packet such as `HEARTBEAT` to register your GCS return address).",
        "Telemetry streamed over MAVLink2: " + ", ".join(telemetry) + ".",
        "Commands accepted: `COMMAND_LONG` (`MAV_CMD_COMPONENT_ARM_DISARM=400`, `MAV_CMD_NAV_TAKEOFF=22` with `param7=altitude_m`, "
        "`MAV_CMD_NAV_LAND=21` to descend & disarm cleanly, `MAV_CMD_DO_SET_MODE=176`), `SET_MODE` (custom_mode=9 LAND), and "
        "`SET_POSITION_TARGET_LOCAL_NED` (msgid=84, velocity+yaw_rate or relative NED position setpoint; `MAV_FRAME_BODY_NED=8` or `LOCAL_NED=1`).",
    ]
    if cam_on:
        parts.append(
            f"Onboard camera stream: HTTP JPEG snapshot at `http://$ROBOT_HOST:{cam_port}/snapshot.jpg` and MJPEG at "
            f"`http://$ROBOT_HOST:{cam_port}/stream.mjpeg`."
        )
    return " ".join(parts)


class MavlinkUdpWire(Wire):
    """In-process MAVLink v2 UDP flight-controller wire + companion HTTP MJPEG camera server."""

    logs_commands = True
    binds = True

    def __init__(self, host: str, port: int = 14550, *, robot_ref: str = "", cam_port: int = 19860):
        super().__init__(host)
        self.robot_ref = robot_ref
        self.port = int(port)
        self._cam_port = int(cam_port)
        self._entity = "robot"
        self._plant = None
        self._traits: RobotTraits | None = None
        self._pending: queue.SimpleQueue[dict[str, Any]] = queue.SimpleQueue()
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((host, self.port))
        self.port = int(self._sock.getsockname()[1])
        self._sock.setblocking(False)
        self._peers: set[tuple[str, int]] = set()
        self._seq = 0
        self._armed = False
        self._custom_mode = 4  # GUIDED
        self._spawn_xyz: tuple[float, float, float] | None = None
        self._last_hb_t = -10.0
        self._last_nav_t = -10.0
        self._last_att_t = -10.0
        self._has_imu = self._has_gps = True
        self._last_gps_t = -10.0
        self._last_sys_t = -10.0
        # Companion HTTP camera server
        self._cam_enabled = False
        self._cam_lock = threading.Lock()
        self._latest_jpg: bytes = b""
        self._http: ThreadingHTTPServer | None = None
        self._http_thread: threading.Thread | None = None

    def _next_seq(self) -> int:
        s = self._seq
        self._seq = (self._seq + 1) & 0xFF
        return s

    def _start_camera_http(self) -> None:
        wire = self

        class _CamHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:  # noqa: N802
                if wire.is_cut:
                    self.send_error(503)
                    return
                if self.path.startswith("/snapshot"):
                    with wire._cam_lock:
                        jpg = wire._latest_jpg
                    if not jpg:
                        self.send_error(503, "no frame yet")
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(jpg)))
                    self.end_headers()
                    self.wfile.write(jpg)
                elif self.path.startswith("/stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.end_headers()
                    try:
                        while not wire.is_cut:
                            with wire._cam_lock:
                                jpg = wire._latest_jpg
                            if jpg:
                                self.wfile.write(
                                    b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                    + str(len(jpg)).encode()
                                    + b"\r\n\r\n"
                                    + jpg
                                    + b"\r\n"
                                )
                                self.wfile.flush()
                            time.sleep(0.08)
                    except OSError:
                        pass
                else:
                    self.send_error(404)

        try:
            srv = ThreadingHTTPServer((self.host, self._cam_port), _CamHandler)
            self._cam_port = int(srv.server_address[1])
            self._http = srv
            self._http_thread = threading.Thread(target=srv.serve_forever, daemon=True, name="mavlink-mjpeg")
            self._http_thread.start()
        except OSError:
            self._http = None

    def attach(self, plant, robot: str = "robot") -> None:
        self._plant = plant
        self._entity = robot
        self._traits = _traits_for_ref(self.robot_ref) if self.robot_ref else None
        adapter = plant.body(robot) if hasattr(plant, "body") and robot in getattr(plant, "adapters", {}) else None
        opts = dict(getattr(adapter, "options", {}) or {})
        traits = getattr(adapter, "traits", None) or self._traits
        if traits is not None:
            self._has_imu = traits.sensor_cfg("imu", opts) is not None
            self._has_gps = traits.sensor_cfg("gps", opts) is not None
        self._cam_enabled = traits is not None and traits.camera_enabled(opts)
        if self._cam_enabled:
            self._start_camera_http()

    def _send_to_peers(self, pkt: bytes) -> None:
        if self.is_cut or not self._peers:
            return
        for peer in list(self._peers):
            try:
                self._sock.sendto(pkt, peer)
            except OSError:
                pass

    def _send_ack(self, peer: tuple[str, int], command: int, result: int = MAV_RESULT_ACCEPTED) -> None:
        payload = struct.pack("<HB", int(command), int(result))
        pkt = pack_mavlink2(MSG_COMMAND_ACK, payload, seq=self._next_seq())
        try:
            self._sock.sendto(pkt, peer)
        except OSError:
            pass

    def _drain_udp(self) -> None:
        while True:
            try:
                data, peer = self._sock.recvfrom(4096)
            except BlockingIOError:
                break
            except OSError:
                break
            if self.is_cut:
                continue
            self._peers.add(peer)
            parsed = unpack_mavlink2(data)
            if parsed is None:
                continue
            msgid, _sysid, _compid, pl = parsed
            if msgid == MSG_HEARTBEAT:
                # Immediately reply with a heartbeat so GCS/pymavlink wait_heartbeat() succeeds instantly
                self._send_to_peers(self._pack_heartbeat())
            elif msgid == MSG_SET_MODE:
                custom_mode, _tsys, _bmode = struct.unpack_from("<IBB", pl, 0)
                self._custom_mode = int(custom_mode)
                if self._custom_mode == 9:  # ArduCopter LAND
                    self._pending.put({"verb": "land"})
            elif msgid == MSG_COMMAND_LONG:
                p1, p2, p3, p4, p5, p6, p7, cmd_id, _ts, _tc, _cf = struct.unpack_from("<7fHBBB", pl, 0)
                if cmd_id == MAV_CMD_COMPONENT_ARM_DISARM:
                    self._armed = p1 >= 0.5
                    if not self._armed:
                        self._pending.put({"verb": "land"})
                    self._send_ack(peer, cmd_id, MAV_RESULT_ACCEPTED)
                elif cmd_id == MAV_CMD_NAV_TAKEOFF:
                    self._armed = True
                    self._custom_mode = 4
                    alt = max(0.4, float(p7) if p7 > 0.1 else 1.5)
                    # Relative takeoff altitude above current spawn Z
                    z_base = self._spawn_xyz[2] if self._spawn_xyz is not None else 0.0
                    x_cur = self._spawn_xyz[0] if self._spawn_xyz is not None else 0.0
                    y_cur = self._spawn_xyz[1] if self._spawn_xyz is not None else 0.0
                    if self._plant is not None and self._entity in getattr(self._plant, "adapters", {}):
                        pos = self._plant.body(self._entity).view.pos()
                        x_cur, y_cur, z_base = float(pos[0]), float(pos[1]), float(pos[2])
                    self._pending.put({"verb": "move_to_point", "x": x_cur, "y": y_cur, "z": z_base + alt})
                    self._send_ack(peer, cmd_id, MAV_RESULT_ACCEPTED)
                elif cmd_id == MAV_CMD_NAV_LAND:
                    self._custom_mode = 9
                    self._pending.put({"verb": "land"})
                    self._send_ack(peer, cmd_id, MAV_RESULT_ACCEPTED)
                elif cmd_id == MAV_CMD_DO_SET_MODE:
                    self._custom_mode = int(p2)
                    if self._custom_mode == 9:
                        self._pending.put({"verb": "land"})
                    self._send_ack(peer, cmd_id, MAV_RESULT_ACCEPTED)
                else:
                    self._send_ack(peer, cmd_id, MAV_RESULT_UNSUPPORTED)
            elif msgid == MSG_SET_POSITION_TARGET_LOCAL_NED:
                (
                    _t_ms, x_n, y_e, z_d, vx_n, vy_e, vz_d, _ax, _ay, _az,
                    yaw_ned, yaw_rate_ned, type_mask, _ts, _tc, coord_frame,
                ) = struct.unpack_from("<I11fHBBB", pl, 0)
                self._armed = True
                use_pos = (type_mask & 0b0000_0000_0000_0111) == 0
                use_vel = (type_mask & 0b0000_0000_0011_1000) == 0
                use_yaw_rate = (type_mask & 0b0000_1000_0000_0000) == 0
                if use_vel:
                    # Convert NED/FRD velocity to RTB ENU body frame (+x fwd, +y left, +z up, +wz CCW)
                    wz_enu = -float(yaw_rate_ned) if use_yaw_rate else 0.0
                    if coord_frame in (8, 9):  # BODY_NED / BODY_OFFSET_NED
                        vx_b, vy_b, vz_u = float(vx_n), -float(vy_e), -float(vz_d)
                    else:
                        # LOCAL_NED -> body ENU
                        yaw_cur = 0.0
                        if self._plant is not None and self._entity in getattr(self._plant, "adapters", {}):
                            yaw_cur = float(self._plant.body(self._entity).view.yaw())
                        vx_w, vy_w, vz_u = _enu_ned(vx_n, vy_e, vz_d)
                        c, s = math.cos(-yaw_cur), math.sin(-yaw_cur)
                        vx_b = c * vx_w - s * vy_w
                        vy_b = s * vx_w + c * vy_w
                    self._pending.put({
                        "verb": "move_by_speed",
                        "vx": vx_b, "vy": vy_b, "vz": vz_u, "yaw_rate": wz_enu, "ttl_s": 0.8,
                    })
                elif use_pos and self._spawn_xyz is not None:
                    sx, sy, sz = self._spawn_xyz
                    dx, dy, dz = _enu_ned(x_n, y_e, z_d)
                    cmd = {"verb": "move_to_point", "x": sx + dx, "y": sy + dy, "z": sz + dz}
                    if (type_mask & 0b0000_0100_0000_0000) == 0:
                        cmd["yaw"] = _compass(yaw_ned)
                    self._pending.put(cmd)

    def _pack_heartbeat(self) -> bytes:
        base_mode = 0x81 if self._armed else 0x01  # MAV_MODE_FLAG_SAFETY_ARMED | CUSTOM_MODE_ENABLED
        payload = struct.pack("<IBBBBB", self._custom_mode, 2, 3, base_mode, 4, 3)  # QUADROTOR, ARDUPILOTMEGA, ACTIVE
        return pack_mavlink2(MSG_HEARTBEAT, payload, seq=self._next_seq())

    def waiting(self) -> bool:
        self._drain_udp()
        return not self._pending.empty()

    def receive(self, ep, plant) -> None:
        self._drain_udp()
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

    def _update_camera(self, obs):
        # Update camera snapshot buffer even before a GCS peer connects
        if self._cam_enabled:
            cam = obs.get("camera")
            if isinstance(cam, dict) and cam.get("data"):
                jpg = base64.b64decode(cam["data"])
                with self._cam_lock:
                    self._latest_jpg = jpg

    def send(self, ep, plant) -> None:
        if self.is_cut:
            return
        self._drain_udp()
        side = ep.sides[self._entity]
        obs = side.obs if getattr(side, "obs", None) is not None else plant.observe(self._entity)
        now = float(obs.get("t", ep.t))
        t_ms = int(round(max(0.0, now) * 1000.0))

        self._update_camera(obs)

        pose = obs.get("pose")
        if pose is not None and self._spawn_xyz is None:
            self._spawn_xyz = (float(pose[0]), float(pose[1]), float(pose[2]))

        adapter = plant.body(self._entity) if hasattr(plant, "body") and self._entity in getattr(plant, "adapters", {}) else None
        if adapter is not None and hasattr(adapter, "motors_stopped"):
            stopped = adapter.motors_stopped()
            if stopped is True:
                self._armed = False

        if not self._peers:
            return

        if now - self._last_hb_t >= 0.95:
            self._last_hb_t = now
            self._send_to_peers(self._pack_heartbeat())

        if now - self._last_sys_t >= 0.48:
            self._last_sys_t = now
            # SYS_STATUS (msgid=1): 3*I sensors, H load, H voltage_mV, h current_cA, 6*H errors, b battery_remaining
            pl_sys = struct.pack("<IIIHHhHHHHHHb", 0, 0, 0, 0, 15200, -1, 0, 0, 0, 0, 0, 0, 95)
            self._send_to_peers(pack_mavlink2(MSG_SYS_STATUS, pl_sys, seq=self._next_seq()))

        # Feedback belongs to the delivered packet. Hardware may already have a newer sample.
        samples = {} if obs.get("obs_dropped") else getattr(adapter, "packet_samples", {})
        if now - self._last_nav_t >= 0.045:
            self._last_nav_t = now
            attitude = samples.get("imu")
            if self._has_imu and attitude is not None and self._last_att_t < attitude.t <= now:
                self._last_att_t = attitude.t
                imu = attitude.value
                q = imu["orientation_xyzw"]
                qx, qy, qz, qw = float(q[0]), float(q[1]), float(q[2]), float(q[3])
                # Convert quaternion (xyzw) -> roll, pitch, yaw (NED/FRD)
                sinr = 2.0 * (qw * qx + qy * qz)
                cosr = 1.0 - 2.0 * (qx * qx + qy * qy)
                roll = math.atan2(sinr, cosr)
                sinp = max(-1.0, min(1.0, 2.0 * (qw * qy - qz * qx)))
                pitch = -math.asin(sinp)
                siny = 2.0 * (qw * qz + qx * qy)
                cosy = 1.0 - 2.0 * (qy * qy + qz * qz)
                yaw_ned = _compass(math.atan2(siny, cosy))
                g = imu["angular_velocity"]
                pl_att = struct.pack("<I6f", round(attitude.t * 1000), roll, pitch, yaw_ned,
                                         float(g[0]), -float(g[1]), -float(g[2]))
                self._send_to_peers(pack_mavlink2(MSG_ATTITUDE, pl_att, seq=self._next_seq()))

            if pose is not None and self._spawn_xyz is not None:
                sx, sy, sz = self._spawn_xyz
                vel = obs.get("velocity") or [0.0, 0.0, 0.0]
                # Relative LOCAL_POSITION_NED from takeoff origin (zero world-frame GT leakage!)
                pl_pos = struct.pack(
                    "<I6f",
                    t_ms,
                    *_enu_ned(pose[0] - sx, pose[1] - sy, pose[2] - sz),
                    *_enu_ned(*vel),
                )
                self._send_to_peers(pack_mavlink2(MSG_LOCAL_POSITION_NED, pl_pos, seq=self._next_seq()))

        fix = samples.get("gps")
        if (self._has_gps and fix is not None and fix.t <= now and fix.t - self._last_gps_t >= 0.19
                and not fix.value.get("denied")):
            self._last_gps_t = fix.t
            gps = fix.value
            pl_gps = struct.pack(
                "<IiiiihhhH",
                round(fix.t * 1000), round(gps["lat"] * 1e7), round(gps["lon"] * 1e7),
                round(gps["alt"] * 1000), round(fix.relative_altitude_m * 1000),
                *(round(v * 100) for v in _enu_ned(*fix.velocity_enu)),
                65535,  # unknown heading, common.xml GLOBAL_POSITION_INT
            )
            self._send_to_peers(pack_mavlink2(MSG_GLOBAL_POSITION_INT, pl_gps, seq=self._next_seq()))

    def address(self) -> dict:
        out = {"MAVLink2 UDP": f"udp://{self.host}:{self.port}"}
        if self._http is not None:
            out["Camera HTTP MJPEG"] = f"http://{self.host}:{self._cam_port}/stream.mjpeg"
        return out

    def cut(self) -> None:
        super().cut()

    def close(self) -> None:
        self.is_cut = True
        try:
            self._sock.close()
        except OSError:
            pass
        if self._http is not None:
            try:
                self._http.shutdown()
                self._http.server_close()
            except Exception:
                pass
            self._http = None


def mavlink_kit_link(robot_ref: str) -> KitLink | None:
    """Construct a `KitLink` serving authentic MAVLink2 UDP (:14550) + HTTP MJPEG (:19860) for `robot_ref`."""
    traits = _traits_for_ref(robot_ref)
    if traits is None:
        return None
    has_cam = traits.camera_enabled({})

    wire = MavlinkUdpWire
    brief = lambda options, look="basic": mavlink_about(robot_ref, options, look)
    if traits.bridge == "px4_sitl":
        from .px4_wire import Px4Wire, about

        wire = Px4Wire
        brief = lambda options, look="basic": about(traits, options, look)

    class _BoundMavlinkWire(wire):
        def __init__(self, host: str, port: int = 14550):
            super().__init__(host, port=port, robot_ref=robot_ref)

    cam_stream = (
        CameraStream(
            option="camera_stream",
            port=19860,
            link=WIFI,
            about="Camera frames are also served at `http://$ROBOT_HOST:19860/snapshot.jpg`.",
        )
        if has_cam
        else None
    )
    return KitLink(
        wire=_BoundMavlinkWire,
        about=brief,
        realtime=None,
        radio=WIFI,
        camera_on_link=has_cam,
        camera_stream=cam_stream,
        tolerance=WIFI_TOLERANCE,
        task_bands_s={},
        port_of=lambda side: 14550 if side in ("robot", "a") else 14551,
    )
