"""A robot's camera on its PC, as LeRobot's zmq camera reads it: the reBot B601-DM's wrist camera and the SO-101's
(rtb/robots/b601/realtime.py, rtb/robots/so101/realtime.py). A unit in the robot's container, run in LeRobot's
environment (pyzmq, OpenCV, NumPy) as `feed.py CAMERA WIDTH HEIGHT PORT`, so the robot's image holds nothing of RTB's
world but this file and picture_ring.py beside it. It publishes on the PC's loopback at PORT, a message each 1/30 s of
the wall, as LeRobot 0.7.0's own image server sends a camera's frames (lerobot/cameras/zmq/image_server.py):
`{"timestamps": {CAMERA: t}, "images": {CAMERA: base64 JPEG}}`, `t` the wall's time (`time.time()`) at which the picture
shows.

**The picture** is the newest that shows at least the camera's delay ago, its sheet's `latency_s`, which the ring keeps
(rtb/kits/picture_ring.py: its layout, its reader and the delay's rule), RGB as the renderer drew it, WIDTH x HEIGHT. So
none reaches a program on the PC sooner than the datasheet says, however fast the world drew it. It's read with
`pread`, never mapped, and kept only if it wasn't torn. It is encoded once, when it is new, as LeRobot's image server
encodes its camera's frame: `cv2.imencode` of the RGB array at quality 80, which takes it for BGR, so the JPEG has red
and blue swapped, and LeRobot's zmq camera, which decodes with `cv2.imdecode` and turns nothing, gives the follower its
RGB picture back.

**Every period sends** that picture, new or not, where LeRobot's image server sends an empty message when its
camera has no new frame: LeRobot's zmq camera counts a message with no picture as a failed read and stops after ten in a
row, so a camera drawn at the case's rate (5 pictures a second in a station's cases) would stop it; a real camera sends
30 a second. Until the first picture, and on a run with no camera, the picture is a still mid-grey: LeRobot's zmq camera
waits for one as it connects. A late wake skips the periods it missed, so the rate on the wall stays at 30 or under. A
line a minute in its log says what it sent and how old the pictures were when first sent.
"""

import base64
import json
import os
import sys
import time

import numpy as np
import zmq

if __package__:
    from rtb.kits.picture_ring import Ring, depth_part, raw_parts, read_lens
else:  # run as a file in the robot's image under `python -I`, which leaves the file's own folder off the path
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from picture_ring import Ring, depth_part, raw_parts, read_lens

FPS = 30
QUALITY = 80  # LeRobot's image server's `encode_image`
PERIOD_NS = 1_000_000_000 // FPS
RING = "/run/rtb/camera/pictures"  # rtb/hosts/realtime's PICTURES, in the camera's volume


def encoded(rgb: np.ndarray) -> str:
    """A picture as LeRobot's image server sends it (the module's text): base64 of the JPEG of its RGB array. OpenCV is
    LeRobot's environment's, which RTB's own has not: imported here, so RTB's tests import this module."""
    import cv2

    ok, jpeg = cv2.imencode(".jpg", rgb, [int(cv2.IMWRITE_JPEG_QUALITY), QUALITY])
    if not ok:
        raise RuntimeError("OpenCV could not encode the picture")
    return base64.b64encode(jpeg.tobytes()).decode("ascii")


class Feed:
    """What each period sends for the camera `camera`, its pictures `width` x `height`: the module's text."""

    def __init__(self, ring_path: str, camera: str, width: int, height: int, encode=encoded):
        self.camera, self.encode = camera, encode
        self.path = ring_path
        self.ring = None
        self.buffers = []
        self.calibration = None
        self.rgb = np.full((height, width, 3), 128, np.uint8)  # mid-grey until the first picture
        self.message = self._message(time.time(), encode(self.rgb))
        self.pictures = self.age_sum = self.age_max = 0

    def _message(self, shown_wall: float, picture: str, depth=None) -> str:
        message = {"timestamps": {self.camera: shown_wall}, "images": {self.camera: picture}}
        if depth is not None:
            message["depth"] = {self.camera: depth}
            message["camera_info"] = {self.camera: self.calibration}
        return json.dumps(message)

    def at(self, now_ns: int, wall: float) -> str:
        """The message of `now_ns` (CLOCK_MONOTONIC), which is `wall` on the wall's clock."""
        if self.ring is None:
            # The writer publishes the lens before the ring. The PC can start first.
            if not os.path.exists(self.path):
                return self.message
            h, w = self.rgb.shape[:2]
            parts = raw_parts(self.camera, w, h)
            self.buffers = [self.rgb]
            lens = read_lens(self.path) or {}
            if lens.get("depth") == "png16_mm":
                self.calibration = lens["camera_info"]
                parts += (depth_part(w, h),)
                self.buffers.append(bytearray(parts[-1].room))
            self.ring = Ring(self.path, parts)
        picture = self.ring.next(now_ns, self.buffers)
        if picture is not None:
            age = now_ns - picture.shown
            depth = self.buffers[1][:picture.sizes[1]].decode("ascii") if len(self.buffers) > 1 else None
            self.message = self._message(wall - age / 1e9, self.encode(self.rgb), depth)
            self.pictures += 1
            self.age_sum, self.age_max = self.age_sum + age, max(self.age_max, age)
        return self.message


def serve(camera: str, width: int, height: int, port: int, host: str = "127.0.0.1", ring_path: str = RING) -> None:
    context = zmq.Context()
    pub = context.socket(zmq.PUB)
    pub.setsockopt(zmq.SNDHWM, 20)  # LeRobot's image server's
    pub.bind(f"tcp://{host}:{port}")
    feed = Feed(ring_path, camera, width, height)
    due = time.monotonic_ns()
    sent = said = 0
    while True:
        now = time.monotonic_ns()
        if now < due:
            time.sleep((due - now) / 1e9)
            continue
        try:
            pub.send_string(feed.at(now, time.time()), zmq.NOBLOCK)
        except zmq.Again:
            pass
        sent += 1
        due += PERIOD_NS * max(1, (now - due) // PERIOD_NS + 1)
        if sent >= said + FPS * 60:  # a line a minute, for the unit's log
            said = sent
            mean = feed.age_sum / feed.pictures / 1e6 if feed.pictures else 0.0
            print(f"feed: {sent} messages sent, {feed.pictures} pictures, {feed.ring.torn} torn reads; pictures "
                  f"{mean:.1f} ms old as they were taken on average, {feed.age_max / 1e6:.1f} ms at most", flush=True)


if __name__ == "__main__":
    name, w, h, p = sys.argv[1:5]
    serve(name, int(w), int(h), int(p))
