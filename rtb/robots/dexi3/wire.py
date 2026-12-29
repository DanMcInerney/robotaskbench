"""The DEXI 3's own link: its Raspberry Pi on the trial's network, with DroneBlocks' ROS 2 services and topics,
rosbridge, and mavlink-router's ports."""

from __future__ import annotations

from rtb.hosts.realtime.kit import RealtimeWire
from rtb.kits.wire import WIFI, KitLink

from .realtime import MAVLINK_PORTS, REALTIME

_LINK = (
    "The robot is DroneBlocks' DEXI 3: a Raspberry Pi with DroneBlocks' own programs (dexi_bringup), and PX4 v1.16.1, which flies it. The Pi is at "
    "$ROBOT_HOST, ROS 2 Jazzy, domain 0. Your ROS 2 has the message packages dexi_interfaces and px4_msgs (release/1.16).\n"
    "Fly it with the service /dexi/flight/command (dexi_interfaces/srv/FlightCommand), one command at a time, answered when it is done or refused. "
    "`command` is one of: arm, disarm, offboard_takeoff (value: metres up; arm first), land; fly_forward, fly_backward, fly_left, fly_right, fly_up, fly_down "
    "(value: metres); yaw_left, yaw_right (value: degrees); goto_ned, hold_ned (north, east, down in metres, yaw in degrees); set_velocity_body (north "
    "is forward, east right, down down, m/s, and yaw degrees/s, until stop_velocity); circle; start_offboard_heartbeat, stop_offboard_heartbeat, "
    "switch_offboard_mode, switch_hold_mode. `timeout` is in seconds, 0 for none. /dexi/offboard_manager (dexi_interfaces/msg/OffboardNavCommand) takes the "
    "same commands with no answer, from a publisher that is reliable and transient local.\n"
    "PX4's own topics are /fmu/in/* and /fmu/out/* (px4_msgs, best effort). A program that streams its own setpoints publishes true on "
    "/dexi/pause_setpoints first. rosbridge is on ws://$ROBOT_HOST:9090 and needs no message packages. "
    f"MAVLink 2 is on udp://$ROBOT_HOST:{MAVLINK_PORTS[0]} and :{MAVLINK_PORTS[1]}, one program on each: Python MAVSDK 4.5.0 is installed, "
    f"add_any_connection('udpout://<ROBOT_HOST>:{MAVLINK_PORTS[0]}'). "
    "PX4 holds that link to 1,200 bytes a second, so ask for the rate of what you need.\n"
    "PX4 has an IMU, a barometer, and a downward range sensor with optical flow. No GPS or compass, so no global position or home: `takeoff`, "
    "missions and return to launch don't work, and `offboard_takeoff` does. Its position is north, east and down of where it "
    "was switched on, with north along its heading then, and both the position and the heading drift. PX4 disarms by itself some seconds after a landing, which is done once its motors have stopped. A transmitter is on with nobody at it, "
    "its mode switch at Position: a drone whose setpoints stop holds where it is, in the air, until something lands it."
)
_CAMERA = (
    "\nThe camera is on the nose, 15 degrees below level: /cam0/image_raw (sensor_msgs/Image, bgra8, 768 x 432, 30 a second), "
    "/cam0/image_raw/compressed (JPEG) and /cam0/camera_info. Take the JPEG: the raw pictures are 320 Mbit/s, more than the drone's Wi-Fi "
    "carries, and while anything outside the drone subscribes to them everything else on the Wi-Fi is late."
)


def about(options: dict) -> str:
    return _LINK + ("\nThe camera is switched off in this run." if options.get("camera") is False else _CAMERA)


class Wire(RealtimeWire):

    def address(self) -> dict:
        return {"ROS 2 (Fast DDS, domain 0)": self.host, "rosbridge (WebSocket)": f"{self.host}:9090",
                "MAVLink (UDP)": f"{self.host}:{MAVLINK_PORTS[0]}"}


KIT_LINK = KitLink(wire=Wire, about=about, realtime=REALTIME, radio=WIFI)
