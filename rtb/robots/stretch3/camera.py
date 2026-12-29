"""The Stretch 3's D435i and D405, and their node in the place of the `realsense2_camera_node` that Hello Robot's
multi_camera.launch.py starts for each, at 424 x 240 and 15 a second. The head's is here at 640 x 360, a D435i's size.

    python3 camera.py camera|gripper_camera
"""

from __future__ import annotations

import sys

if __package__:
    from rtb.kits.picture_ring import Part, raw_parts
else:  # run as a file in the robot's computer, with both beside it
    from picture_ring import Part, raw_parts

HEAD, GRIPPER = "camera", "gripper_camera"
LENSES = {HEAD: (640, 360, 42.5), GRIPPER: (424, 240, 58.0)}  # width, height, degrees high
HZ = 15.0
PARTS: tuple[Part, ...] = tuple(part for name, (width, height, _) in LENSES.items() for part in raw_parts(name, width, height))
RING = "/run/rtb/camera/pictures"  # rtb/hosts/realtime's PICTURES


def main(name: str) -> None:
    import rclpy
    import realsense_feed

    rclpy.init()
    streams = ("color", "aligned_depth_to_color") if name == HEAD else ("color",)
    realsense_feed.publish(rclpy.create_node(name, start_parameter_services=False), RING, PARTS, name,
                           tuple(f"/{name}/{stream}/image_raw" for stream in streams), LENSES[name][2],
                           f"{name}_color_optical_frame")


if __name__ == "__main__":
    main(sys.argv[1])
