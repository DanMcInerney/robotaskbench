"""LeKiwi's cameras as LeRobot's zmq camera reads them: a unit in the robot's container that publishes a message each
1/30 s on loopback, as LeRobot's image server does (lerobot/cameras/zmq/image_server.py): `{"timestamps": {name: t},
"images": {name: base64 JPEG}}`. The pair is the newest from at least the sheet's 0.1 s ago, and mid-grey until the
first or in a run that doesn't render: LeRobot's camera waits for a frame as it connects."""

import base64
import json
import os
import sys
import time

import zmq

if __package__:
    from rtb.kits.picture_ring import Part, Ring
else:  # run as a file in the robot's image under `python -I`, which leaves the file's own folder off the path
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from picture_ring import Part, Ring

PORT = 7902  # lekiwi.realtime's FEED_PORT
FPS = 30
PERIOD_NS = 1_000_000_000 // FPS
SIZES = {"front": (640, 480), "wrist": (480, 640)}  # width, height
PARTS = tuple(Part(name, w, h, w * h * 3, fills=False) for name, (w, h) in SIZES.items())  # lekiwi.realtime's
RING = "/run/rtb/camera/pictures"  # rtb/hosts/realtime's PICTURES, in the camera's volume


def grey(width: int, height: int) -> bytes:
    import cv2
    import numpy as np

    ok, jpeg = cv2.imencode(".jpg", np.full((height, width, 3), 128, np.uint8))
    return jpeg.tobytes()


def message(shown_wall: float, pictures: dict[str, bytes]) -> str:
    return json.dumps({"timestamps": {name: shown_wall for name in pictures},
                       "images": {name: base64.b64encode(p).decode("ascii") for name, p in pictures.items()}})


class Feed:
    """`still` is each camera's picture until the first pair."""

    def __init__(self, ring_path: str, still: dict[str, bytes]):
        self.ring = Ring(ring_path, PARTS)
        self.room = [bytearray(part.room) for part in PARTS]
        self.message = message(time.time(), still)
        self.pairs = self.age_sum = self.age_max = 0

    def at(self, now_ns: int, wall: float) -> str:
        """The message of `now_ns` (CLOCK_MONOTONIC), which is `wall` on the wall's clock."""
        pair = self.ring.next(now_ns, self.room)
        if pair is not None:
            age = now_ns - pair.shown
            pictures = {part.name: bytes(memoryview(room)[:size])
                        for part, room, size in zip(PARTS, self.room, pair.sizes)}
            self.message = message(wall - age / 1e9, pictures)
            self.pairs, self.age_sum, self.age_max = self.pairs + 1, self.age_sum + age, max(self.age_max, age)
        return self.message


def serve(host: str = "127.0.0.1", port: int = PORT, ring_path: str = RING) -> None:
    context = zmq.Context()
    pub = context.socket(zmq.PUB)
    pub.setsockopt(zmq.SNDHWM, 2)  # a subscriber that falls behind loses old pairs, never the newest
    pub.bind(f"tcp://{host}:{port}")
    feed = Feed(ring_path, {name: grey(w, h) for name, (w, h) in SIZES.items()})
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
            mean = feed.age_sum / feed.pairs / 1e6 if feed.pairs else 0.0
            print(f"feed: {sent} messages sent, {feed.pairs} pairs, {feed.ring.torn} torn reads; pairs {mean:.1f} ms "
                  f"old at their first send on average, {feed.age_max / 1e6:.1f} ms at most", flush=True)


if __name__ == "__main__":
    serve(*(sys.argv[1:2] or ["127.0.0.1"]))
