"""The TurtleBot3 Burger's camera: ROBOTIS's documented option, a Raspberry Pi Camera Module v2, as camera.launch.py
runs it with camera_ros. That has no sensor to open here, so RTB's node (rtb/kits/ros_camera_feed.py) stands in for it,
with the same name and topics. The world draws the case's rate, where the real camera gives about 30 (assumed).
camera_info is the pinhole's, as on a calibrated Burger: an uncalibrated one publishes zeros."""

from __future__ import annotations

from rtb.hosts.realtime import PICTURES, Unit
from rtb.kits import ros_camera_feed

WIDTH, HEIGHT = 640, 480  # camera.launch.py's defaults
FOVY_DEG = 48.8  # the Camera Module v2's vertical field, the whole sensor's (its 1640 x 1232 mode)
# In the base's frame, level: camera_link's place in ROBOTIS's Gazebo model, 0.076 m ahead of the wheels' axis and 0.093
# m above base_link (assumed: ROBOTIS documents no dimension of the mount)
POS = (0.076, 0.0, 0.103)
NAMESPACE, FRAME_ID = "/camera", "camera"  # camera_ros's node's name and its default frame_id
TOPICS = (f"{NAMESPACE}/image_raw", f"{NAMESPACE}/image_raw/compressed", f"{NAMESPACE}/camera_info")
LOOKS_HZ = 600  # the node's looks at the ring a second: a picture waits under 2 ms


def unit(user: str, cwd: str) -> Unit:
    return Unit("camera", ros_camera_feed.argv(PICTURES, NAMESPACE, FRAME_ID, WIDTH, HEIGHT, LOOKS_HZ, FOVY_DEG), user, cwd=cwd)
