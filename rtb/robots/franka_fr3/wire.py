"""The FR3's own link: Franka's control interface at the robot's address, and the two cameras' ROS 2 topics. The robot's
is a cable, whose client must answer within a millisecond. The cameras' is USB 3, so a picture doesn't hold it back."""

from __future__ import annotations

import math

from rtb.hosts.realtime.kit import RealtimeWire
from rtb.kits.wire import KitLink, Link

from .body import FRONT_PITCH, FRONT_POS, FRONT_YAW, WRIST_POS, WRIST_TILT
from .camera import FOVY_DEG, FRONT, HEIGHT, WIDTH, WRIST, topic
from .realtime import CAMERA_LATENCY_S, REALTIME

_LINK = (
    "The robot is a Franka Research 3 (arm v2.1) with the Franka Hand, bolted down, at the address in the environment variable ROBOT_HOST. "
    "It takes the Franka Control Interface, Franka's own: libfranka 0.21.3 or its Python binding pylibfranka (robot interface version 10, "
    "gripper version 3), the arm on port 1337 and the hand on port 1338. Both are on your computer, with Franka's examples, in /opt/libfranka. "
    "The brakes are open and the interface is on. Your computer has no real-time kernel, so open the robot with RealtimeConfig kIgnore. "
    "Every motion type is there: joint and Cartesian positions and velocities, torques, and the asynchronous position control for "
    "slower programs. The limits, the reflexes and their error names are Franka's; after a reflex call automaticErrorRecovery. "
    "The base frame is at the middle of the arm's foot, x ahead and z up. The end effector's frame is Franka's for its hand, between the "
    "fingertips and 0.1034 m past the flange, z the way the fingers point and y the way they open; the fingers' ends are 9 mm further. "
    "There is no wrist force sensor: contact is in the state's O_F_ext_hat_K and tau_ext_hat_filtered, which Franka estimates from the joints' torques."
)


def _numbers(values) -> str:
    return "[" + ", ".join(f"{v:.3f}" for v in values) + "]"


def _camera(options: dict) -> str:
    from rtb.render.optics import served_hz

    from .kit import SHEET

    camera = options.get("camera")
    if camera is False:
        return "\nThe cameras are switched off in this run."
    depth = isinstance(camera, dict) and camera.get("depth")
    s, c = math.sin(FRONT_PITCH), math.cos(FRONT_PITCH)
    front = (c * math.cos(FRONT_YAW), c * math.sin(FRONT_YAW), s)
    return (
        f"\nTwo Intel RealSense D435 cameras publish on ROS 2, domain 0, by Intel's names, {WIDTH} x {HEIGHT} at {served_hz(camera, SHEET.cameras[0]):g} a second, "
        f"{FOVY_DEG} degrees high: {topic(FRONT)} and {topic(WRIST)} (sensor_msgs/Image, rgb8), each with its camera_info"
        + (f", and {topic(FRONT, 'aligned_depth_to_color')} (16UC1, millimetres, 0 where it has none) with its own, each pair with one stamp" if depth else "")
        + f". A picture reaches you about {1000 * CAMERA_LATENCY_S:.0f} ms after its stamp, which is when it was taken. Your computer's discovery profile names ROBOT_HOST. The front camera is on a stand, its lens at {_numbers(FRONT_POS)} m in the base's frame, "
        f"looking along {_numbers(front)} with its picture level. The wrist camera is on the hand, its lens at {_numbers(WRIST_POS)} m in the hand's own frame "
        f"(the end effector's, 0.1034 m back along z), looking along {_numbers((-math.sin(WRIST_TILT), 0.0, math.cos(WRIST_TILT)))}, "
        "the picture's top toward the hand's +x.")


def about(options: dict) -> str:
    return _LINK + _camera(options)


class Wire(RealtimeWire):

    def address(self) -> dict:
        return {"Franka Control Interface": f"{self.host}:1337"}


KIT_LINK = KitLink(wire=Wire, about=about, realtime=REALTIME, radio=Link(delay_ms=0.05, rate_mbit=20_000.0))
