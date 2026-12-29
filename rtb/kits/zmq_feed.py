"""A robot's camera on its PC, as LeRobot's zmq camera reads it: `feed.py CAMERA WIDTH HEIGHT PORT`, run in LeRobot's
environment in the robot's container, with picture_ring.py beside it. It sends what LeRobot 0.7.0's image server does
(lerobot/cameras/zmq/image_server.py): `{"timestamps": {CAMERA: t}, "images": {CAMERA: base64 JPEG}}`, `t` when the
picture shows, as `time.time()`. It sends the newest picture each 1/30 s, new or not, since that camera stops after ten
messages without one, and a mid-grey still until the first, since it waits for one as it connects.
"""

import base64
import json
import os
import sys
import time

import numpy as np
import zmq

if __package__:
    from rtb.kits.picture_ring import Ring, raw_parts
else:  # run in the robot's image under `python -I`, which leaves the file's own folder off the path
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from picture_ring import Ring, raw_parts

FPS = 30
QUALITY = 80  # LeRobot's image server's `encode_image`
PERIOD_NS = 1_000_000_000 // FPS
RING = "/run/rtb/camera/pictures"  # rtb/hosts/realtime's PICTURES


def encoded(rgb: np.ndarray) -> str:
    """A picture as LeRobot's image server sends it: `imencode` takes the RGB for BGR, so the JPEG has red and blue
    swapped, and LeRobot's camera swaps them back. OpenCV is LeRobot's environment's, not RTB's."""
    import cv2

    ok, jpeg = cv2.imencode(".jpg", rgb, [int(cv2.IMWRITE_JPEG_QUALITY), QUALITY])
    if not ok:
        raise RuntimeError("OpenCV could not encode the picture")
    return base64.b64encode(jpeg.tobytes()).decode("ascii")


class Feed:
    def __init__(self, ring_path: str, camera: str, width: int, height: int, encode=encoded):
        self.camera, self.encode = camera, encode
        self.ring = Ring(ring_path, raw_parts(camera, width, height))
        self.rgb = np.full((height, width, 3), 128, np.uint8)
        self.message = self._message(time.time(), encode(self.rgb))
        self.pictures = self.age_sum = self.age_max = 0

    def _message(self, shown_wall: float, picture: str) -> str:
        return json.dumps({"timestamps": {self.camera: shown_wall}, "images": {self.camera: picture}})

    def at(self, now_ns: int, wall: float) -> str:
        """The message at `now_ns` (CLOCK_MONOTONIC), which is `wall` on the wall's clock."""
        picture = self.ring.next(now_ns, (self.rgb,))
        if picture is not None:
            age = now_ns - picture.shown
            self.message = self._message(wall - age / 1e9, self.encode(self.rgb))
            self.pictures += 1
            self.age_sum, self.age_max = self.age_sum + age, max(self.age_max, age)
        return self.message


def serve(camera: str, width: int, height: int, port: int, host: str = "127.0.0.1", ring_path: str = RING) -> None:
    context = zmq.Context()
    pub = context.socket(zmq.PUB)
    pub.setsockopt(zmq.SNDHWM, 20)  # as LeRobot's image server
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
        if sent >= said + FPS * 60:
            said = sent
            mean = feed.age_sum / feed.pictures / 1e6 if feed.pictures else 0.0
            print(f"feed: {sent} messages sent, {feed.pictures} pictures, {feed.ring.torn} torn reads; pictures "
                  f"{mean:.1f} ms old as they were taken on average, {feed.age_max / 1e6:.1f} ms at most", flush=True)


if __name__ == "__main__":
    name, w, h, p = sys.argv[1:5]
    serve(name, int(w), int(h), int(p))
