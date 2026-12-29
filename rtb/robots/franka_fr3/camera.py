"""The station's two Intel RealSense D435s, and the node of each in the place of Intel's `realsense2_camera`.

    python3 camera.py front|wrist
"""

from __future__ import annotations

import sys

if __package__:
    from rtb.kits.picture_ring import Part, raw_parts
else:  # run as a file in the robot's computer, with both beside it
    from picture_ring import Part, raw_parts

NAMES = FRONT, WRIST = "front", "wrist"
WIDTH, HEIGHT, HZ, FOVY_DEG = 640, 360, 15.0, 42.5  # a D435's colour, at one of its own sizes and rates
PARTS: tuple[Part, ...] = tuple(part for name in NAMES for part in raw_parts(name, WIDTH, HEIGHT))
RING = "/run/rtb/camera/pictures"  # rtb/hosts/realtime's PICTURES


def topic(name: str, stream: str = "color") -> str:
    return f"/camera/{name}/{stream}/image_raw"


def main(name: str) -> None:
    import rclpy
    import realsense_feed

    rclpy.init()
    streams = ("color", "aligned_depth_to_color") if name == FRONT else ("color",)
    realsense_feed.publish(rclpy.create_node(name, namespace="/camera", start_parameter_services=False), RING, PARTS, name,
                           tuple(topic(name, stream) for stream in streams), FOVY_DEG, f"{name}_color_optical_frame")


if __name__ == "__main__":
    main(sys.argv[1])
