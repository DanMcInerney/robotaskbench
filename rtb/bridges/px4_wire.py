"""A solver's MAVLink over UDP, on PX4's companion serial link."""
from __future__ import annotations

import base64
import os
import select
import socket
import struct
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from pymavlink.dialects.v20 import common as mav

from ..render.optics import imported_views
from ..robots import imported_traits
from ..kits.wire import WIFI, CameraStream, KitLink, Wire

MAVLINK, CAMERA = 14550, 19860


def about(robot, options):
    has = lambda kind: robot.sensor_cfg(kind, options) is not None
    camera = "Camera switched off for this trial."
    if views := imported_views(robot, options):
        v = views[0]
        camera = (f"Its camera looks forward, {-v['pitch_deg']:g} degrees below level, and sees {v['fovy']:g} degrees high: "
                  f"{v['width']} x {v['height']} colour JPEGs, {v['hz']:g} new ones a second. "
                  "`http://$ROBOT_HOST:19860/snapshot.jpg` gives the newest, and /stream.mjpeg all of them.")
    gps, compass = has("gps"), robot.extra["px4"]["compass"]
    sensors = ["GPS"] * gps + ["compass"] * compass + ["IMU", "barometer"] + (
        ["downward range sensor with optical flow"] if has("optical_flow") else [])
    if gps:
        frame = ("It has a global position and a home, so takeoff, goto, missions and return to launch all work. "
                 "Local position is north, east and down of where it was switched on.")
    else:
        north = "magnetic north, by its compass" if compass else "north along the initial heading"
        frame = (f"No GPS, so no global position or home: takeoff, goto, missions and return to launch are refused. Fly with "
                 f"Offboard setpoints and Telemetry.position_velocity_ned(), relative to where it was switched on ({north}, "
                 "east, down).")
    return (
        f"PX4 v1.16.1 flies it, with the settings PX4 ships for this airframe. MAVLink 2 on udp://$ROBOT_HOST:14550. {camera}\n"
        f"Sensors PX4 has: {', '.join(sensors)}. {frame}\n"
        "Python MAVSDK 4.5.0 is installed: from mavsdk import Mavsdk, Configuration, ComponentType, and each plugin from its own "
        "module, as from mavsdk.plugins.offboard import Offboard, PositionNedYaw. "
        "Mavsdk(Configuration.create_with_component_type(ComponentType.GROUND_STATION)), "
        "then add_any_connection('udpout://<ROBOT_HOST>:14550'). "
        "Offboard needs setpoints streamed for a second before Offboard.start() and all the while after"
        + ("" if gps else ", and with no GPS Offboard.start() comes before Action.arm()") + ". PX4 disarms by "
        "itself some seconds after a landing, which is done once its motors have stopped. Parameters can be read and set. "
        "Rebooting it, its shell, its file transfer and its log are not available."
    )


# What a ground station or a companion computer sends a drone. Left out is what would feed PX4's simulated sensors, its
# shell (126), its files (110) and other parts' own reports, such as the battery's (147)
_MESSAGES = {
    0, 2, 4, 111,  # heartbeat, clock, ping, time offset
    11, 66, 75, 76,  # mode, streams, commands
    20, 21, 23,  # parameters
    40, 41, 43, 44, 45, 47, 51, 73,  # missions
    48, 69, 82, 84, 86, 144,  # origin, sticks, attitude, local and global setpoints, a target to follow
    102, 233, 330, 331,  # a companion's position fix, GPS corrections, obstacle distances, odometry
}
# How many programs share the link. A new one takes the place of one that has gone quiet, as one that has ended does
# (MAVLink's heartbeat is every second)
_PROGRAMS, _QUIET_S = 4, 3.
# restarting, or failure injection: neither would leave a drone to fly
_REFUSED_COMMANDS = {mav.MAV_CMD_PREFLIGHT_REBOOT_SHUTDOWN, mav.MAV_CMD_INJECT_FAILURE}
_REFUSED_PARAMS = ("SIM_", "SYS_HITL", "SYS_FAILURE_EN")  # the simulator's own


def read(parser, packet):
    """The one whole MAVLink 2 message a packet is, or None."""
    if len(packet) < 12 or packet[0] != 0xfd or packet[2] or len(packet) != packet[1] + 12:
        return None
    try:
        return parser.decode(bytearray(packet))
    except (mav.MAVError, IndexError, ValueError, struct.error):
        return None


def permitted(msg):
    """Whether a solver's message goes to PX4, which itself refuses what a real one would."""
    if msg is None or msg.get_msgId() not in _MESSAGES:
        return False
    if msg.get_msgId() in (mav.MAVLINK_MSG_ID_COMMAND_LONG, mav.MAVLINK_MSG_ID_COMMAND_INT):
        return msg.command not in _REFUSED_COMMANDS
    return msg.get_msgId() != mav.MAVLINK_MSG_ID_PARAM_SET or not msg.param_id.startswith(_REFUSED_PARAMS)


def denied(msg):
    """PX4's own answer to a command it will not do, for one that is not passed on. None for anything else."""
    if getattr(msg, "command", None) not in _REFUSED_COMMANDS:
        return None
    px4 = mav.MAVLink(None, srcSystem=1, srcComponent=mav.MAV_COMP_ID_AUTOPILOT1)
    return px4.command_ack_encode(msg.command, mav.MAV_RESULT_DENIED, 0, 0, msg.get_srcSystem(),
                                  msg.get_srcComponent()).pack(px4)


class Telem:
    """The far end of PX4's MAVLink port. The power monitor reports on it too, so only whole messages go in."""

    def __init__(self):
        self.out = bytearray()
        self.power = mav.MAVLink(None, srcSystem=1, srcComponent=mav.MAV_COMP_ID_BATTERY)

    @property
    def room(self) -> bool:
        return len(self.out) < 8192

    def battery(self, charge, cells):
        status = self.power.battery_status_encode(
            0, mav.MAV_BATTERY_FUNCTION_PROPULSION, mav.MAV_BATTERY_TYPE_LIPO, 32767,
            [round(3300 + 750 * charge)] * cells + [65535] * (10 - cells), -1, -1, -1, round(100 * charge))
        self.out.extend(status.pack(self.power))
        self.power.seq = (self.power.seq + 1) % 256
        if len(self.out) > 16384:
            raise RuntimeError("PX4 stopped reading its companion link")


def written(serial, out: bytearray):
    if out:
        try:
            del out[:os.write(serial, out)]
        except BlockingIOError:
            pass


def drained(serial):
    data = b""
    for _ in range(8):
        try:
            data += os.read(serial, 8192)
        except BlockingIOError:
            break
    return data


class _Pictures(BaseHTTPRequestHandler):
    """The companion computer's camera server: the newest picture, or all of them."""

    def log_message(self, *_):
        pass

    def do_GET(self):  # noqa: N802
        wire = self.server.wire
        picture = wire.picture  # once: the next one may come in between
        if self.path.startswith("/snapshot") and picture and not wire.is_cut:
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(picture)))
            self.end_headers()
            self.wfile.write(picture)
        elif self.path.startswith("/stream") and not wire.is_cut:
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            sent = None
            try:
                while not wire.is_cut:
                    if (picture := wire.picture) and picture is not sent:
                        sent = picture
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n%b\r\n"
                                         % (len(picture), picture))
                    time.sleep(0.02)
            except OSError:
                pass
        else:
            self.send_error(503 if self.path.startswith(("/snapshot", "/stream")) else 404)


class Px4Wire(Wire):
    logs_commands = False
    binds = True

    def __init__(self, host: str, port: int = MAVLINK):
        super().__init__(host)
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((host, port))
        self._sock.setblocking(False)
        self.port = self._sock.getsockname()[1]
        self._heard = {}  # when each program on the link was last heard, by its address
        self.picture, self._taken = b"", None  # the newest, and when it was taken
        self._pictures = None

    def attach(self, plant, robot="robot"):
        self._entity = robot
        self.rx = mav.MAVLink(None)
        self.tx = mav.MAVLink(None)
        plant.add_link(robot, self)

    def start(self, adapter, delay_ms):
        self.delay = float(delay_ms) / 1000
        self.pending = deque()
        self.telem = Telem()
        if adapter.traits.camera_enabled(adapter.options):
            self._pictures = ThreadingHTTPServer((self.host, CAMERA), _Pictures)
            self._pictures.wire = self
            threading.Thread(target=self._pictures.serve_forever, daemon=True, name="px4-pictures").start()

    def waiting(self):
        return bool(select.select([self._sock], [], [], 0)[0])

    def receive(self, ep, plant):
        # `pump` does both directions, at the IMU's rate
        pass

    def pump(self, fc, t, charge=None, cells=3):
        # the power monitor is on the aircraft's side of the radio, and reports during the boot too
        if charge is not None:
            self.telem.battery(charge, cells)
        if t is not None and not self.is_cut:
            for _ in range(32):
                try:
                    packet, peer = self._sock.recvfrom(2048)
                except BlockingIOError:
                    break
                if not permitted(msg := read(self.rx, packet)):
                    if no := denied(msg):
                        self._tell(no, [peer])
                    continue
                if peer not in self._heard and len(self._heard) >= _PROGRAMS:
                    quiet = min(self._heard, key=self._heard.get)
                    if t - self._heard[quiet] < _QUIET_S:
                        continue
                    del self._heard[quiet]
                self._heard[peer] = t
                if len(self.pending) < 256:
                    self.pending.append((t + self.delay, packet))
            while self.pending and self.pending[0][0] <= t and self.telem.room:
                self.telem.out.extend(self.pending.popleft()[1])
        written(fc.serial, self.telem.out)
        for msg in self.tx.parse_buffer(drained(fc.serial)) or ():
            if not self.is_cut:
                self._tell(msg.get_msgbuf(), self._heard)

    def send(self, ep, plant):
        picture = (ep.sides[self._entity].obs or {}).get("camera")
        if self._pictures and picture and picture.get("data") and picture["t"] != self._taken:
            self.picture, self._taken = base64.b64decode(picture["data"]), picture["t"]

    def _tell(self, packet, peers):
        for peer in peers:
            try:
                self._sock.sendto(packet, peer)
            except OSError:  # it has gone, or its network has
                pass

    def address(self):
        return {"MAVLink 2": f"udp://{self.host}:{self.port}",
                **({"camera": f"http://{self.host}:{CAMERA}/stream.mjpeg"} if self._pictures else {})}

    def close(self):
        self.is_cut = True
        self._sock.close()
        if self._pictures:
            self._pictures.shutdown()
            self._pictures.server_close()


def kit_link(robot):
    traits = imported_traits(robot)
    return KitLink(wire=Px4Wire, about=lambda options: about(traits, options), realtime=None, radio=WIFI,
                   camera_stream=CameraStream(port=CAMERA, link=WIFI) if traits.camera_enabled({}) else None)
