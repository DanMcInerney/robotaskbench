"""A ROS 2 robot's camera, from the pictures the world draws: a node in the robot's container in the place of
`camera_ros`'s `camera_node` (its `src/CameraNode.cpp` at `ac71910`). It publishes each new picture once, in that node's
order and from one thread: `<namespace>/image_raw` (`bgr8`), `image_raw/compressed` (a JPEG, only while someone
subscribes) and `camera_info`. Each publisher is reliable with a queue of 1, as that node's are, so a raw reader on a
slow link delays every topic, as on the robot. `/diagnostics`, QoS overrides and parameters are not offered.

It needs rclpy, sensor_msgs and Pillow, and picture_ring.py beside it.
"""

from __future__ import annotations

import argparse
import array
import io
import math
import sys
import time

if __package__:
    from .picture_ring import Picture, Ring, raw_parts, read_lens
else:  # run as a file in the robot's image
    from picture_ring import Picture, Ring, raw_parts, read_lens

CAMERA, CHANNELS = "camera", 3
JPEG_QUALITY = 95  # camera_node's `jpeg_quality`, unless set
IMAGE_DIR = "/opt/rtb/camera"  # in a robot's image: this file and picture_ring.py
SAY_EVERY_S = 60.0


class Frames:
    """The ring's `bgr8` pictures, the newest in `picture`. `lens(said)` first gets the world's lens, or None."""

    def __init__(self, path: str, width: int, height: int, lens=lambda said: None):
        self.ring, self.lens = Ring(path, raw_parts(CAMERA, width, height, CHANNELS)), lens
        size = width * height * CHANNELS
        self.picture, self._spare = array.array("B", bytes(size)), array.array("B", bytes(size))

    def next(self, now_ns: int) -> Picture | None:
        first = not self.ring.taken
        got = self.ring.next(now_ns, [self._spare])
        if got is None:
            return None
        if first:
            self.lens(read_lens(self.ring.path))
        self.picture, self._spare = self._spare, self.picture
        return got


def stamp(shown_ns: int, monotonic_ns: int, clock_ns: int) -> tuple[int, int]:
    """A picture's stamp, (s, ns), on the ROS clock, `clock_ns` now. The others are CLOCK_MONOTONIC's."""
    return divmod(clock_ns - (monotonic_ns - shown_ns), 1_000_000_000)


def intrinsics(width: int, height: int, fovy_deg: float) -> tuple[list[float], list[float]]:
    """A pinhole's `k`, row-major 3 x 3, and `p`, 3 x 4, as CameraInfo has them."""
    f = height / 2.0 / math.tan(math.radians(fovy_deg) / 2.0)
    cx, cy = width / 2.0, height / 2.0
    return [f, 0.0, cx, 0.0, f, cy, 0.0, 0.0, 1.0], [f, 0.0, cx, 0.0, 0.0, f, cy, 0.0, 0.0, 0.0, 1.0, 0.0]


def lens_fields(lens: dict | None, width: int, height: int, fovy_deg: float | None) -> dict | None:
    """camera_info's distortion_model, d, k, p and r: the world's `lens`, else the pinhole of `fovy_deg`, else None."""
    if lens is not None:
        return lens
    if fovy_deg is None:
        return None
    k, p = intrinsics(width, height, fovy_deg)
    return {"distortion_model": "plumb_bob", "d": [0.0] * 5, "k": k, "p": p,
            "r": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]}


def jpeg(bgr, width: int, height: int, quality: int = JPEG_QUALITY) -> bytes:
    from PIL import Image

    out = io.BytesIO()
    Image.frombuffer("RGB", (width, height), bgr, "raw", "BGR", 0, 1).save(out, "JPEG", quality=quality)
    return out.getvalue()


def send(picture, width: int, height: int, stamped: tuple[int, int], image, packed, info, raw, compressed, info_out) -> bool:
    """Publish in `camera_node`'s order. True when a JPEG was made."""
    for message in (image, packed, info):
        message.header.stamp.sec, message.header.stamp.nanosec = stamped
    image.data = picture  # an array of bytes, which the message takes uncopied
    raw.publish(image)
    made = bool(compressed.get_subscription_count())
    if made:
        packed.data = array.array("B", jpeg(picture, width, height))
        compressed.publish(packed)
    info_out.publish(info)
    return made


def argv(ring: str, namespace: str, frame_id: str, width: int, height: int, looks_hz: float,
         fovy_deg: float | None = None) -> tuple[str, ...]:
    return ("python3", f"{IMAGE_DIR}/ros_camera_feed.py", "--ring", ring, "--namespace", namespace, "--frame-id", frame_id,
            "--width", str(width), "--height", str(height), "--looks-hz", f"{looks_hz:g}",
            *(() if fovy_deg is None else ("--fovy-deg", str(fovy_deg))))


def arguments(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Publish the world's pictures as camera_ros's camera_node does.")
    parser.add_argument("--ring", required=True, help="the ring's path in the camera's volume")
    parser.add_argument("--namespace", required=True, help="the topics' namespace, as /camera")
    parser.add_argument("--frame-id", required=True)
    parser.add_argument("--width", required=True, type=int)
    parser.add_argument("--height", required=True, type=int)
    parser.add_argument("--looks-hz", required=True, type=float, help="how often the ring is looked at for a new picture")
    parser.add_argument("--fovy-deg", type=float, help="the drawn lens's vertical field; without it camera_info has no lens")
    return parser.parse_args(argv)


def main(argv: list[str]) -> None:
    args = arguments(argv)
    import rclpy
    from sensor_msgs.msg import CameraInfo, CompressedImage, Image

    namespace = "/" + args.namespace.strip("/")
    rclpy.init()
    # no parameter services: with nobody spinning them, a `ros2 param` call would never return
    node = rclpy.create_node(namespace.strip("/").replace("/", "_"), start_parameter_services=False)
    raw = node.create_publisher(Image, f"{namespace}/image_raw", 1)
    compressed = node.create_publisher(CompressedImage, f"{namespace}/image_raw/compressed", 1)
    info_out = node.create_publisher(CameraInfo, f"{namespace}/camera_info", 1)

    info = CameraInfo()
    info.header.frame_id, info.width, info.height = args.frame_id, args.width, args.height

    def lens(said: dict | None) -> None:
        fields = lens_fields(said, args.width, args.height, args.fovy_deg)
        if fields is not None:
            info.distortion_model, info.d, info.k = fields["distortion_model"], fields["d"], fields["k"]
            info.p, info.r = fields["p"], fields["r"]

    frames = Frames(args.ring, args.width, args.height, lens)
    image = Image()
    image.header.frame_id, image.width, image.height = args.frame_id, args.width, args.height
    image.encoding, image.is_bigendian, image.step = "bgr8", 0, args.width * CHANNELS
    packed = CompressedImage()
    packed.header.frame_id, packed.format = args.frame_id, "jpg"

    period = 1.0 / args.looks_hz
    published = jpegs = 0
    age_sum = age_max = 0
    say_at = time.monotonic() + SAY_EVERY_S
    while rclpy.ok():
        now = time.monotonic()
        got = frames.next(time.monotonic_ns())
        if got is not None:
            stamped = stamp(got.shown, time.monotonic_ns(), node.get_clock().now().nanoseconds)
            jpegs += send(frames.picture, args.width, args.height, stamped, image, packed, info, raw, compressed, info_out)
            published += 1
            age = time.monotonic_ns() - got.shown
            age_sum, age_max = age_sum + age, max(age_max, age)
        if now >= say_at:
            say_at += SAY_EVERY_S
            mean = age_sum / published / 1e6 if published else 0.0
            print(f"camera: {published} pictures published, {jpegs} as JPEGs too, {frames.ring.torn} torn reads; pictures "
                  f"{mean:.1f} ms old when published on average, {age_max / 1e6:.1f} ms at most", flush=True)
        time.sleep(period)


if __name__ == "__main__":
    main(sys.argv[1:])
