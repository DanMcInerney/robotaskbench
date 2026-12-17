"""A ROS 2 robot's camera, from the pictures the world draws: a node in the robot's container, in the place of
`camera_ros`'s `camera_node`, which needs a camera and a libcamera this robot's computer doesn't have here. It publishes what `camera_node` publishes, by its names:

- `<namespace>/image_raw`, sensor_msgs/Image, `bgr8`, each picture as the world drew it;
- `<namespace>/image_raw/compressed`, sensor_msgs/CompressedImage, the same picture as a JPEG (`format` "jpg"), made
  only while someone subscribes, which is `camera_node`'s rule and keeps the robot's CPU for a consumer who asks;
- `<namespace>/camera_info`, sensor_msgs/CameraInfo, with each picture: the lens RTB drew it through, the world's word
  of it where it gives one beside the ring (rtb/kits/picture_ring.py's `read_lens`: under a case's look calibrated the
  product's own, the Pupper's fisheye in the double-sphere model, D its xi and alpha), else a pinhole with no
  distortion when `--fovy-deg` gives its vertical field (look basic's); with neither, the size alone, as a
  `camera_node` with no calibration file publishes (`lens_fields`).

Read in camera_ros's `src/CameraNode.cpp` at the Pupper's pin, `ac71910`: each publisher is made with a queue of 1 and
the default QoS, so reliable (lines 343 to 346); a raw sensor format's JPEG says `format = "jpg"` (line 232, in
`compressImageMsg`) at `jpeg_quality`, 95 unless set (line 333), and is made only while the compressed topic has a
subscriber (line 757); the frame id is `camera` unless set (line 290). This node has those. `camera_node`'s fourth topic,
`/diagnostics`, is not published, and its QoS overrides by parameter are not offered.

**The order is `camera_node`'s**: a picture's raw message, then its JPEG, then its camera_info (lines 784 to 789), in
turn in one thread, as there. So where a raw reader on a slow link makes a 4.4 MB message's send slow (measured on the
TurtleBot3's link, 27 November 2026: 5 a second of the JPEG fell to about 2), the JPEG and camera_info of that picture wait
behind it and the pictures that come meanwhile are skipped for every topic. The product's node sends in the same order
through the same middleware, so the stand-in does as it does and is no kinder. The publishers stay reliable, as
`camera_node`'s are: a best-effort one would give nothing to a reliable subscriber, which is what `ros2 topic echo` and
most consumers make.

**The stamp** is the robot's own clock at the instant the picture shows: the clock every other topic on the robot is
stamped with, so a consumer may line a picture up with /tf or /joint_states by stamp, as on the robot. It is not the
moment the node publishes, and not the episode's seconds. The ring gives each picture that instant on the machine's
CLOCK_MONOTONIC (the first, drawn before the episode, the moment it was written), which both containers read alike
(rtb/kits/picture_ring.py, "The clock"), so the node takes the picture's age by it and steps its own ROS clock back by
as much (`stamp`).

**The pictures** are the newest in the ring in the camera's volume (rtb/kits/picture_ring.py, which lies beside this
file in the robot's image, `IMAGE_DIR`: its layout, its reader and the camera's delay, which neither the Pupper's sheet
nor the TurtleBot3's states), already `bgr8`. Each new one is published once, when it is
found: the ring is looked at `--looks-hz` times a second, so a picture waits one such period at most, whatever the
camera's own rate, which is the world's to keep. Until the world has made the ring, and on a run with no camera, nothing is published, as by a camera
that gives no frames. A ring of another size than the camera's ends the node, saying so: its unit's exit is in the
run's record.

    python3 ros_camera_feed.py --ring /run/rtb/camera/pictures --namespace /camera --frame-id camera \
        --width 1400 --height 1050 --looks-hz 100 [--fovy-deg 133]

(`argv` makes that line for a kit's unit.) The node offers no parameter services: camera_ros's parameters are not
there, and a `ros2 param` call against services with nobody spinning them would never return.

The node needs rclpy and sensor_msgs, and Pillow for the JPEG (the Pupper's image has 10.2.0 from Ubuntu's
python3-pil). What needs no ROS (`Frames`, `stamp`, `intrinsics`, `jpeg`, `send`'s order) is tested without it
(tests/test_picture_ring.py). A line a minute in its log says what it published and how old the pictures were.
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
else:  # run as a file in the robot's image, with picture_ring.py beside it
    from picture_ring import Picture, Ring, raw_parts, read_lens

CAMERA, CHANNELS = "camera", 3  # the ring's part (`raw_parts`), and its bgr8
JPEG_QUALITY = 95  # camera_node's `jpeg_quality`, unless set (the module's text)
IMAGE_DIR = "/opt/rtb/camera"  # in a robot's image: this file, with picture_ring.py beside it
SAY_EVERY_S = 60.0


class Frames:
    """The ring's pictures for a camera of `width` x `height` in `bgr8`, each once (the module's text). `picture` is the
    newest read whole, in a buffer of its own. `lens(said)` is told, before the first picture is given, the lens the
    world says its pictures are drawn through (`read_lens`; None where it says none)."""

    def __init__(self, path: str, width: int, height: int, lens=lambda said: None):
        self.ring, self.lens = Ring(path, raw_parts(CAMERA, width, height, CHANNELS)), lens
        size = width * height * CHANNELS
        self.picture, self._spare = array.array("B", bytes(size)), array.array("B", bytes(size))

    def next(self, now_ns: int) -> Picture | None:
        """A picture newer than the last one given, at `now_ns` (CLOCK_MONOTONIC), now in `picture` (`Ring.next`)."""
        first = not self.ring.taken
        got = self.ring.next(now_ns, [self._spare])
        if got is None:
            return None
        if first:
            self.lens(read_lens(self.ring.path))
        self.picture, self._spare = self._spare, self.picture
        return got


def stamp(shown_ns: int, monotonic_ns: int, clock_ns: int) -> tuple[int, int]:
    """A picture's header stamp, whole seconds and nanoseconds (the module's text): the robot's clock, `clock_ns` now,
    stepped back by the picture's age, from the instant it shows to now, `monotonic_ns`, both on CLOCK_MONOTONIC."""
    return divmod(clock_ns - (monotonic_ns - shown_ns), 1_000_000_000)


def intrinsics(width: int, height: int, fovy_deg: float) -> tuple[list[float], list[float]]:
    """A pinhole's camera matrix and projection matrix (CameraInfo's `k`, row-major 3 x 3, and `p`, 3 x 4) for a
    picture of this size drawn with this vertical field, square pixels, its centre the picture's."""
    f = height / 2.0 / math.tan(math.radians(fovy_deg) / 2.0)
    cx, cy = width / 2.0, height / 2.0
    return [f, 0.0, cx, 0.0, f, cy, 0.0, 0.0, 1.0], [f, 0.0, cx, 0.0, 0.0, f, cy, 0.0, 0.0, 0.0, 1.0, 0.0]


def lens_fields(lens: dict | None, width: int, height: int, fovy_deg: float | None) -> dict | None:
    """camera_info's lens (the module's text): the world's word of it (`lens`), else the pinhole of `fovy_deg`, else
    None, the size alone. Its distortion_model, d, k, p and r."""
    if lens is not None:
        return lens
    if fovy_deg is None:
        return None
    k, p = intrinsics(width, height, fovy_deg)
    return {"distortion_model": "plumb_bob", "d": [0.0] * 5, "k": k, "p": p,
            "r": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]}


def jpeg(bgr, width: int, height: int, quality: int = JPEG_QUALITY) -> bytes:
    """A `bgr8` picture's JPEG, in its own colours."""
    from PIL import Image

    out = io.BytesIO()
    Image.frombuffer("RGB", (width, height), bgr, "raw", "BGR", 0, 1).save(out, "JPEG", quality=quality)
    return out.getvalue()


def send(picture, width: int, height: int, stamped: tuple[int, int], image, packed, info, raw, compressed, info_out) -> bool:
    """One picture's three messages, stamped and published in `camera_node`'s order, raw, JPEG, camera_info (the
    module's text, "The order"); the JPEG only while its topic has a subscriber. True when a JPEG was made."""
    for message in (image, packed, info):
        message.header.stamp.sec, message.header.stamp.nanosec = stamped
    image.data = picture  # an array of bytes, which the message takes as it is
    raw.publish(image)
    made = bool(compressed.get_subscription_count())
    if made:
        packed.data = array.array("B", jpeg(picture, width, height))
        compressed.publish(packed)
    info_out.publish(info)
    return made


def argv(ring: str, namespace: str, frame_id: str, width: int, height: int, looks_hz: float,
         fovy_deg: float | None = None) -> tuple[str, ...]:
    """The node's command line in a robot's image, for a kit's unit (the module's text)."""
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
    node = rclpy.create_node(namespace.strip("/").replace("/", "_"), start_parameter_services=False)
    raw = node.create_publisher(Image, f"{namespace}/image_raw", 1)
    compressed = node.create_publisher(CompressedImage, f"{namespace}/image_raw/compressed", 1)
    info_out = node.create_publisher(CameraInfo, f"{namespace}/camera_info", 1)

    info = CameraInfo()
    info.header.frame_id, info.width, info.height = args.frame_id, args.width, args.height

    def lens(said: dict | None) -> None:  # the lens, before the first picture (`lens_fields`)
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
        if now >= say_at:  # a line a minute, for the unit's log
            say_at += SAY_EVERY_S
            mean = age_sum / published / 1e6 if published else 0.0
            print(f"camera: {published} pictures published, {jpegs} as JPEGs too, {frames.ring.torn} torn reads; pictures "
                  f"{mean:.1f} ms old when published on average, {age_max / 1e6:.1f} ms at most", flush=True)
        time.sleep(period)


if __name__ == "__main__":
    main(sys.argv[1:])
