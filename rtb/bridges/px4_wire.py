"""A solver's UDP MAVLink endpoint on the PX4 companion serial link."""
from __future__ import annotations

import math
import os
import select
import struct
from collections import deque

from pymavlink.dialects.v20 import common as mav

from .mavlink_wire import MavlinkUdpWire


def about(robot, options, look="basic"):
    camera = ("RGB camera http://$ROBOT_HOST:19860/snapshot.jpg or /stream.mjpeg."
              if robot.camera_enabled(options) else "Camera switched off for this trial.")
    return (
        f"{robot.name} — native PX4 v1.16.1, MAVLink 2. {camera}\n"
        "Python MAVSDK 4.5.0 is installed. Connect as ComponentType.GROUND_STATION with "
        "Mavsdk.add_any_connection('udpout://<ROBOT_HOST>:14550') using the value of ROBOT_HOST. "
        "Downward optical flow and range, IMU and barometer. No GPS, global home or lateral ranging. "
        "Use Telemetry.position_velocity_ned() relative to launch (north along initial heading, east right, down positive). "
        "For flight, stream a zero Offboard.set_velocity_body(VelocityBodyYawspeed(0,0,0,0)) for at least one second, "
        "then Offboard.start(), Action.arm(), then a negative down velocity to climb. Keep the client alive. "
        "Use Action.land() and wait for disarm. Global takeoff and return-to-home are unavailable. "
        "Flight commands, local setpoints and telemetry only. No shell, file transfers or parameter writes."
    )


# The serial device is privileged. Allow only flight and telemetry traffic.
_MESSAGES = {0, 4, 11, 20, 21, 66, 69, 82, 84, 111}
_COMMANDS = {mav.MAV_CMD_NAV_LAND, mav.MAV_CMD_DO_SET_MODE,
             mav.MAV_CMD_SET_MESSAGE_INTERVAL, mav.MAV_CMD_GET_MESSAGE_INTERVAL, mav.MAV_CMD_REQUEST_MESSAGE,
             mav.MAV_CMD_REQUEST_AUTOPILOT_CAPABILITIES}


def permitted(parser, packet):
    if len(packet) < 12 or packet[0] != 0xfd or packet[2] or len(packet) != packet[1] + 12:
        return False
    try:
        msg = parser.decode(bytearray(packet))
    except (mav.MAVError, IndexError, ValueError, struct.error):
        return False
    if msg.get_msgId() == mav.MAVLINK_MSG_ID_COMMAND_LONG:
        if msg.command == mav.MAV_CMD_COMPONENT_ARM_DISARM:
            # PX4 rounds this argument before interpreting it. Only allow the normal, unset force flag.
            return msg.param2 == 0 or math.isnan(msg.param2)
        return msg.command in _COMMANDS
    return msg.get_msgId() in _MESSAGES


class Px4Wire(MavlinkUdpWire):
    logs_commands = False

    def attach(self, plant, robot="robot"):
        self._entity = robot
        self.rx = mav.MAVLink(None)
        self.tx = mav.MAVLink(None)
        plant.add_link(robot, self)

    def start(self, adapter, delay_ms):
        self.delay = float(delay_ms) / 1000
        self.pending = deque()
        self.serial_out = bytearray()
        self.power = mav.MAVLink(None, srcSystem=1, srcComponent=mav.MAV_COMP_ID_BATTERY)
        self._cam_enabled = adapter.traits.camera_enabled(adapter.options)
        if self._cam_enabled:
            self._start_camera_http()
            if self._http is None:
                raise RuntimeError("PX4 camera port unavailable")

    def waiting(self):
        return bool(select.select([self._sock], [], [], 0)[0])

    def receive(self, ep, plant):
        # The simulator thread services both directions at the IMU rate.
        pass

    def pump(self, serial, t, charge=None):
        # The robot's power monitor is on the aircraft side of the radio, including during boot.
        if charge is not None:
            cell_mv = round(3300 + 750 * charge)
            status = self.power.battery_status_encode(
                0, mav.MAV_BATTERY_FUNCTION_PROPULSION, mav.MAV_BATTERY_TYPE_LIPO, 32767,
                [cell_mv] * 3 + [65535] * 7, -1, -1, -1, round(100 * charge))
            self.serial_out.extend(status.pack(self.power))
            self.power.seq = (self.power.seq + 1) % 256
            if len(self.serial_out) > 16384:
                raise RuntimeError("PX4 stopped reading its companion link")
        if t is not None and not self.is_cut:
            for _ in range(32):
                try:
                    packet, peer = self._sock.recvfrom(2048)
                except BlockingIOError:
                    break
                if not permitted(self.rx, packet):
                    continue
                if len(self._peers) >= 4 and peer not in self._peers:
                    continue
                self._peers.add(peer)
                if len(self.pending) < 256:
                    self.pending.append((t + self.delay, packet))
            while self.pending and self.pending[0][0] <= t and len(self.serial_out) < 8192:
                self.serial_out.extend(self.pending.popleft()[1])
        # Keep partial writes in order across ticks. A power sample must never split a control frame.
        if self.serial_out:
            try:
                sent = os.write(serial, self.serial_out)
            except BlockingIOError:
                pass
            else:
                del self.serial_out[:sent]
        for _ in range(8):
            try:
                data = os.read(serial, 8192)
            except BlockingIOError:
                break
            for msg in self.tx.parse_buffer(data) or ():
                self._send_to_peers(msg.get_msgbuf())

    def send(self, ep, plant):
        if self._cam_enabled and not self.is_cut:
            self._update_camera(ep.sides[self._entity].obs or {})
