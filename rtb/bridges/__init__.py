"""L1 reusable robot family bridges: wire-compatible protocol servers connecting MuJoCo `ImportedRobot` bodies to
`ros2_control`, `lerobot`, `ardupilot` (SIM_JSON/UDP), and `px4` (Simulator Lockstep HIL/TCP)."""

from __future__ import annotations

from .ardupilot import ARDUPILOT_MAGIC, ArduPilotJsonBridge, pack_servo_packet
from .http_wire import HttpRestRobotWire, http_kit_link
from .lerobot import LeRobotBridge
from .lerobot_zmq_wire import LeRobotZmqWire, lerobot_kit_link
from .mavlink_wire import MavlinkUdpWire, mavlink_kit_link
from .px4 import Px4LockstepBridge
from .ros2_control import Ros2ControlBridge

BRIDGES = {
    "ros2": Ros2ControlBridge,
    "lerobot": LeRobotBridge,
    "ardupilot": ArduPilotJsonBridge,
    "px4": Px4LockstepBridge,
}

# Declarative L1 container base recipes (built only when upstream toolchain downloads are approved per §6 #2).
BRIDGE_RECIPES = {
    "ros2": {
        "image": "rtb-bridge-ros2",
        "protocol": "ros2_control_tcp_json",
        "supports": ["diff", "omni", "ackermann", "legged", "none"],
        "upstream": "ros-jazzy-ros2-control + ros-jazzy-ros2-controllers",
    },
    "lerobot": {
        "image": "rtb-bridge-lerobot",
        "protocol": "lerobot_tcp_json",
        "supports": ["none", "omni", "diff"],
        "upstream": "lerobot",
    },
    "ardupilot": {
        "image": "rtb-bridge-ardupilot",
        "protocol": "ardupilot_sim_json_udp",
        "supports": ["rotor", "vtol", "ackermann", "diff", "marine"],
        "upstream": "ArduPilot SITL (ArduCopter / ArduRover / ArduPlane)",
    },
    "px4": {
        "image": "rtb-bridge-px4",
        "protocol": "px4_hil_lockstep_tcp",
        "supports": ["rotor", "vtol", "ackermann"],
        "upstream": "PX4-Autopilot SITL (lockstep MAVLink HIL)",
    },
}

__all__ = [
    "ARDUPILOT_MAGIC",
    "BRIDGES",
    "BRIDGE_RECIPES",
    "ArduPilotJsonBridge",
    "HttpRestRobotWire",
    "LeRobotBridge",
    "LeRobotZmqWire",
    "MavlinkUdpWire",
    "Px4LockstepBridge",
    "Ros2ControlBridge",
    "http_kit_link",
    "lerobot_kit_link",
    "mavlink_kit_link",
    "pack_servo_packet",
]
