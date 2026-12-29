"""RealSense cameras on a ROS 2 robot, from the pictures the world draws: a node in the robot's container in the place
of Intel's `realsense2_camera`. As that does, only while someone listens, it publishes colour (`rgb8`) and, where the
case has depth (`align_depth.enable:=true`), `aligned_depth_to_color/image_raw` (`16UC1`, millimetres, 0 for none), each
with its `camera_info`. A pair has one stamp. The infrared, the point cloud, the IMU and the settings are not there.

    python3 realsense_feed.py --ring /run/rtb/camera/pictures --namespace /camera/camera --width 640 --height 480 \\
        --fovy-deg 42.5

It needs rclpy and sensor_msgs, and picture_ring.py beside it.
"""

from __future__ import annotations

import argparse
import array
import math
import os
import sys
import time

if __package__:
    from .picture_ring import RAW_DEPTH, Part, Ring, depth_part, raw_parts, read_lens
else:  # run as a file in the robot's image
    from picture_ring import RAW_DEPTH, Part, Ring, depth_part, raw_parts, read_lens

CAMERA = "camera"  # the ring's part, where it holds one camera's
FRAME_ID = "camera_color_optical_frame"


def argv(ring: str, folder: str, namespace: str, width: int, height: int, fovy_deg: float) -> tuple[str, ...]:
    return ("python3", f"{folder}/realsense_feed.py", "--ring", ring, "--namespace", namespace, "--width", str(width),
            "--height", str(height), "--fovy-deg", str(fovy_deg))


def publish(node, path: str, parts: tuple[Part, ...], camera: str, topics: tuple[str, ...], fovy_deg: float,
            frame: str = FRAME_ID) -> None:
    """Until ROS ends, publish the ring's part `camera` on the first of `topics`, and its aligned depth, if the world
    draws any, on the second. The ring at `path` holds `parts`. `frame` is the lens's in the robot's tf."""
    import rclpy
    from sensor_msgs.msg import CameraInfo, Image

    part = next(p for p in parts if p.name == camera)
    w, h = part.width, part.height

    def announce(topic: str):
        return node.create_publisher(Image, topic, 1), node.create_publisher(CameraInfo, f"{topic.rpartition('/')[0]}/camera_info", 1)

    out = [announce(topics[0])]
    f = h / 2 / math.tan(math.radians(fovy_deg) / 2)
    cx, cy = w / 2, h / 2
    info = CameraInfo(width=w, height=h, distortion_model="plumb_bob", d=[0.0] * 5,
                      k=[f, 0.0, cx, 0.0, f, cy, 0.0, 0.0, 1.0], r=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                      p=[f, 0.0, cx, 0.0, 0.0, f, cy, 0.0, 0.0, 0.0, 1.0, 0.0])
    images = [Image(width=w, height=h, encoding=encoding, step=w * size) for encoding, size in (("rgb8", 3), ("16UC1", 2))]
    for message in (info, *images):
        message.header.frame_id = frame

    ring, buffers = None, []
    while rclpy.ok():
        time.sleep(0.004)
        if ring is None:  # the lens file is there before the ring, and says whether there is depth
            if not os.path.exists(path):
                continue
            if (read_lens(path) or {}).get("depth") == RAW_DEPTH:
                parts += (depth_part(parts[0].width, parts[0].height),)
                out += [announce(topic) for topic in topics[1:]]  # one that is off has no topics to wait on
            buffers = [array.array("B", bytes(p.room)) if p.name in (camera, RAW_DEPTH) else None for p in parts]
            ring = Ring(path, parts)
            continue
        if not any(publisher.get_subscription_count() for pair in out for publisher in pair):
            continue
        got = ring.next(time.monotonic_ns(), buffers)
        if got is None:
            continue
        shown = node.get_clock().now().nanoseconds - (time.monotonic_ns() - got.shown)
        for (pictures, infos), image, picture in zip(out, images, filter(None, buffers)):
            image.header.stamp.sec, image.header.stamp.nanosec = divmod(shown, 1_000_000_000)
            info.header.stamp = image.header.stamp
            image.data = picture
            pictures.publish(image)
            infos.publish(info)


def main(args: list[str]) -> None:
    parser = argparse.ArgumentParser(description="Publish the world's pictures as Intel's realsense2_camera does.")
    parser.add_argument("--ring", required=True)
    parser.add_argument("--namespace", required=True)
    parser.add_argument("--width", required=True, type=int)
    parser.add_argument("--height", required=True, type=int)
    parser.add_argument("--fovy-deg", required=True, type=float)
    a = parser.parse_args(args)
    import rclpy

    rclpy.init()
    node = rclpy.create_node("camera", namespace="/camera", start_parameter_services=False)
    publish(node, a.ring, raw_parts(CAMERA, a.width, a.height), CAMERA,
            tuple(f"{a.namespace}/{stream}/image_raw" for stream in ("color", "aligned_depth_to_color")), a.fovy_deg)


if __name__ == "__main__":
    main(sys.argv[1:])
