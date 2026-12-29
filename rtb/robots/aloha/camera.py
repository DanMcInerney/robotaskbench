"""ALOHA's four RealSense D405s, and their node in the PC in place of the `realsense2_camera_node` that ALOHA's launch
file starts for each. ALOHA's rs_cam.yaml asks for 60 pictures a second. RTB draws `HZ`, so that two trials' renderers
fit on one GPU (measured: at 30, four cameras take 0.24 s of a second). A case may ask for 60 (`camera: {hz: 60}`)."""

from __future__ import annotations

import sys

if __package__:
    from rtb.kits.picture_ring import Part, raw_parts
else:  # run as a file in the PC, with both beside it
    from picture_ring import Part, raw_parts

NAMES = ("cam_high", "cam_low", "cam_left_wrist", "cam_right_wrist")
WIDTH, HEIGHT, FOVY_DEG = 640, 480, 58.0  # a D405's 58 degrees, across the 480 rows (assumed for this size)
HZ = 30.0
PARTS: tuple[Part, ...] = tuple(part for name in NAMES for part in raw_parts(name, WIDTH, HEIGHT))
RING = "/run/rtb/camera/pictures"  # rtb/hosts/realtime's PICTURES


def main() -> None:
    import rclpy
    import realsense_feed

    rclpy.init(args=sys.argv)
    node = rclpy.create_node("camera", start_parameter_services=False)
    name = node.get_namespace().strip("/")
    if name not in NAMES:
        sys.exit(f"RoboTaskBench draws ALOHA's cameras as {', '.join(NAMES)}: there is no {name!r}")
    realsense_feed.publish(node, RING, PARTS, name, ("~/color/image_rect_raw",), FOVY_DEG)


if __name__ == "__main__":
    main()
