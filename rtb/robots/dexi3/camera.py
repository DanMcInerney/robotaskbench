"""RTB's node in the place of camera_ros's `camera_node`, which needs a sensor: DroneBlocks' launch file starts it by
that name and gets the same topics and formats. The world draws the real lens's field without its distortion."""

from __future__ import annotations

import os
import sys
import time

import numpy as np

LOOKS_HZ = 500  # at the ring: a picture waits under 2 ms


def bgra(bgr, width: int, height: int) -> np.ndarray:
    out = np.full(width * height * 4, 255, np.uint8)
    out.reshape(-1, 4)[:, :3] = np.frombuffer(bgr, np.uint8).reshape(-1, 3)
    return out


def main() -> None:
    import array

    import rclpy
    from ros_camera_feed import Frames, jpeg, lens_fields, stamp
    from sensor_msgs.msg import CameraInfo, CompressedImage, Image

    rclpy.init(args=sys.argv)
    node = rclpy.create_node("camera", start_parameter_services=False, automatically_declare_parameters_from_overrides=True)
    asked = {key: node.get_parameter(key).value for key in ("format", "width", "height", "frame_id", "jpeg_quality")}
    width, height = int(asked["width"]), int(asked["height"])
    if asked["format"] != "XRGB8888":
        sys.exit(f"this camera gives XRGB8888, not {asked['format']}")
    raw = node.create_publisher(Image, "~/image_raw", 1)
    compressed = node.create_publisher(CompressedImage, "~/image_raw/compressed", 1)
    info_out = node.create_publisher(CameraInfo, "~/camera_info", 1)
    image = Image(width=width, height=height, encoding="bgra8", step=width * 4)
    packed = CompressedImage(format="jpg")
    info = CameraInfo(width=width, height=height)
    for field, value in lens_fields(None, width, height, float(os.environ["RTB_LENS_FOVY_DEG"])).items():
        setattr(info, field, value)
    for message in (image, packed, info):
        message.header.frame_id = str(asked["frame_id"])
    frames = Frames(os.environ["RTB_PICTURES"], width, height)
    node.get_logger().info(f"camera ready: {width} x {height}")
    while rclpy.ok():
        got = frames.next(time.monotonic_ns())
        if got is not None:
            stamped = stamp(got.shown, time.monotonic_ns(), node.get_clock().now().nanoseconds)
            for message in (image, packed, info):
                message.header.stamp.sec, message.header.stamp.nanosec = stamped
            image.data = array.array("B", bgra(frames.picture, width, height).tobytes())
            raw.publish(image)
            if compressed.get_subscription_count():
                packed.data = array.array("B", jpeg(frames.picture, width, height, int(asked["jpeg_quality"])))
                compressed.publish(packed)
            info_out.publish(info)
        time.sleep(1 / LOOKS_HZ)


if __name__ == "__main__":
    main()
