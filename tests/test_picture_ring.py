"""A camera's pictures from the world to a robot's own computer (rtb/kits/picture_ring.py), and the part of the ROS
camera node that needs no ROS (rtb/kits/ros_camera_feed.py). No stack and no container: the ring is a file, and the
reader's clock is the test's.

- A picture the world writes is the picture the robot reads, with its time, each part at its own length.
- None is given before the camera's delay, from the instant it shows: the newest that old is, each once. At each
  product's rate the ring is deep enough for it, however the writer and the reader fall.
- A read the writer lapped, and a picture whose write never ended, are torn, and refused.
- The robot's side may truncate its own camera's file: the world writes on.
- The reader imports the standard library alone, since the robot's image holds that one file of RTB's.
- The world's side counts a picture that didn't reach the ring, and never raises on the renderer's thread.
- The node's side: each new picture once, a ring of another camera refused, a stamp on the robot's clock at the instant
  the picture shows, a pinhole's matrix from its field, and a JPEG in the picture's own colours.

The node itself, with rclpy, runs in the Pupper's stack (tests/test_pupper_login.py's camera episode). What reaches a
solver's program on LeKiwi and the B601, and how old, is tests/test_seal.py's and tests/test_b601_stack.py's.
"""

from __future__ import annotations

import io
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from rtb.kits import picture_ring, ros_camera_feed
from rtb.kits.picture_ring import LOOK_EVERY_NS, Crossing, Part, Picture, Pictures, PictureRing, Ring, raw_parts

pytestmark = pytest.mark.skipif(not hasattr(os, "posix_fallocate"),
                                reason="the ring is Linux's, as the containers of the robots that use it are")

WIDTH, HEIGHT, BYTES = 4, 2, 24  # a small camera's `bgr8`
PARTS = raw_parts("camera", WIDTH, HEIGHT)
MS = 1_000_000
AFTER = 1 << 62  # later on CLOCK_MONOTONIC than any picture is written: a ring with no delay gives its newest
# The layout, as the module's text states it: a header of 32 bytes and 32 for each part, then the slots, each 24 bytes
# and 8 for each part before its pictures
SLOTS_AT, SLOT_BYTES = 32 + 32, 24 + 8 + BYTES


def picture(n: int) -> bytes:
    return bytes([n]) * BYTES


def test_a_picture_the_world_writes_is_the_picture_the_robot_reads_with_its_time(tmp_path: Path) -> None:
    path = tmp_path / "camera" / "pictures"
    reader, got, at = Ring(str(path), PARTS), bytearray(BYTES), 5 * LOOK_EVERY_NS
    assert reader.next(at, [got]) is None  # not made yet
    ring = PictureRing(Crossing(str(path)), PARTS)
    assert path.stat().st_size == SLOTS_AT + 3 * SLOT_BYTES  # its whole room, taken as it's made
    before = time.monotonic_ns()
    ring.write(0.2, [picture(1)])
    assert reader.next(at + LOOK_EVERY_NS - 1, [got]) is None  # looked for once a second, until it's there
    assert reader.next(AFTER, [got]) is not None and got == picture(1)
    for n in range(2, 9):
        ring.write(n / 5, [picture(n)])
    read = reader.next(AFTER, [got])
    assert got == picture(8) and (read.t, read.sizes) == (8 / 5, (BYTES,)), read
    assert before <= read.shown <= time.monotonic_ns()  # not told when it shows: stamped as it was written
    assert reader.next(AFTER, [got]) is None and reader.torn == 0  # the same picture is not given twice
    for wrong in ([bytes(BYTES + 1)], [bytes(BYTES - 1)], [picture(1), picture(2)]):  # a raw picture fills its room
        with pytest.raises(ValueError, match="where the ring's are"):
            ring.write(1.0, wrong)
    with pytest.raises(ValueError, match="camera: a buffer of 23 bytes, where its room is 24"):
        ring.write(1.8, [picture(9)])
        reader.next(AFTER, [bytearray(BYTES - 1)])
    ring.close()


def test_a_picture_of_several_parts_is_read_whole_each_part_at_its_own_length(tmp_path: Path) -> None:
    path = str(tmp_path / "camera" / "pictures")
    parts = (Part("front", 4, 2, 24, fills=False), Part("wrist", 2, 4, 24, fills=False), *PARTS)
    ring, reader = PictureRing(Crossing(path), parts), Ring(path, parts)
    room = [bytearray(24) for _ in parts]
    for n, sizes in enumerate([(24, 3, 24), (1, 24, 24), (0, 2, 24)], 1):  # one longer than the one after it in its slot
        for _ in range(3):  # every slot
            ring.write(n / 5, [bytes([n]) * sizes[0], bytes([n + 10]) * sizes[1], bytes([n + 20]) * sizes[2]])
        read = reader.next(AFTER, room)
        assert read.sizes == sizes and [bytes(r[:s]) for r, s in zip(room, sizes)] == [
            bytes([n + 10 * i]) * s for i, s in enumerate(sizes)], (n, read)
    with pytest.raises(ValueError, match="wrist: a picture of 25 bytes, where the ring's are at most 24"):
        ring.write(1.0, [b"", bytes(25), picture(1)])
    with pytest.raises(ValueError, match="holds .*front.* where this camera's are"):
        Ring(path, PARTS).next(0, [bytearray(BYTES)])  # another camera's reader
    ring.close()


def test_a_picture_is_given_once_it_shows_as_long_ago_as_its_cameras_delay_and_no_sooner(tmp_path: Path) -> None:
    """A 100 ms camera (LeKiwi's), by the instant each picture shows, whenever it was written."""
    path = str(tmp_path / "camera" / "pictures")
    ring, reader, got = PictureRing(Crossing(path, delay_s=0.1, hz=30), PARTS), Ring(path, PARTS), bytearray(BYTES)
    t0 = 7_000 * MS  # the first picture's instant
    ring.write(0.0, [picture(1)], t0)
    assert reader.next(t0 + 50 * MS, [got]) is None  # 50 ms old: the robot's program doesn't have it yet
    assert reader.next(t0 + 100 * MS - 1, [got]) is None and got == bytes(BYTES)
    assert reader.next(t0 + 100 * MS, [got]) == Picture(0.0, t0, (BYTES,)) and got == picture(1)
    assert reader.next(t0 + 100 * MS, [got]) is None  # once
    for n in (2, 3, 4):
        ring.write(n / 30, [picture(n)], t0 + (n - 1) * 30 * MS)  # they show at 30, 60 and 90 ms
    assert reader.next(t0 + 129 * MS, [got]) is None
    assert reader.next(t0 + 165 * MS, [got]).shown == t0 + 60 * MS and got == picture(3)  # the newest that old, of two
    ring.write(5 / 30, [picture(5)], t0 + 70 * MS)  # its drawing stalled: written as it was already old enough
    assert reader.next(t0 + 171 * MS, [got]).shown == t0 + 70 * MS and got == picture(5)
    assert reader.next(t0 + 190 * MS, [got]) is None and reader.torn == 0  # an older one is not given after it
    ring.close()
    with pytest.raises(ValueError, match="a camera's delay of 0.1 s at 0 pictures a second"):
        Crossing(path, delay_s=0.1)  # its ring's depth needs the rate


@pytest.mark.parametrize("delay_s, hz, step_ms", [(0.1, 30, 5), (0.1, 5, 5), (0.07, 30, 2), (0.07, 5, 2), (0.07, 100, 3),
                                                  (0.0, 30, 2), (0.0, 5, 1)])
def test_a_ring_is_deep_enough_for_its_cameras_delay_at_its_rate(tmp_path: Path, monkeypatch, delay_s, hz, step_ms) -> None:
    """Each picture asked for at the first physics step once it's due, so two come nearer than a period by up to a step,
    and drawn at once, the most that can wait in the ring; a reader at 30 a second, at each phase against them, and the
    writer writing the next picture whole and beginning another while it reads. It always gets the newest picture that
    old, none torn or written over: with the ring's old three slots, every read of a delayed 30 a second was lost."""
    steps = [step_ms * MS * math.ceil(round(n * 1000 / hz / step_ms, 6)) for n in range(2 * hz)]  # when each shows
    real = os.preadv
    for phase in range(33):
        path = str(tmp_path / f"{phase}" / "pictures")
        ring = PictureRing(Crossing(path, delay_s=delay_s, hz=hz), PARTS)
        reader, got, written, last = Ring(path, PARTS), bytearray(BYTES), 0, 0

        def write(n: int) -> None:
            ring.write(n / hz, [picture(n)], 1 + steps[n - 1])

        def during(fd, buffers, at):
            nonlocal written
            if written < len(steps):
                written += 1
                write(written)
            with open(path, "r+b") as f:  # and the one after it, begun
                f.seek(SLOTS_AT + (written + 1) % ring.slots * SLOT_BYTES)
                f.write(struct.pack("<Q", 2 * written + 1))
            return real(fd, buffers, at)

        monkeypatch.setattr(picture_ring.os, "preadv", during)
        for tick in range(45):
            now = 1 + phase * MS + tick * 1_000 * MS // 30
            while written < len(steps) and 1 + steps[written] <= now:
                written += 1
                write(written)
            due = sum(1 + shows + round(delay_s * 1e9) <= now for shows in steps)
            read = reader.next(now, [got])
            assert (read is not None) == (due > last), (phase, tick, due, last, reader.torn)
            if read is not None:
                assert got == picture(due) and read.shown == 1 + steps[due - 1], (phase, tick, due, read)
            last = due
        assert reader.torn == 0 and last > hz, (phase, last)
        monkeypatch.setattr(picture_ring.os, "preadv", real)
        ring.close()


def test_a_read_the_writer_laps_and_a_write_that_never_ended_are_torn(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "camera" / "pictures"
    ring, reader = PictureRing(Crossing(str(path)), PARTS), Ring(str(path), PARTS)
    ring.write(0.2, [picture(1)])
    got = bytearray(BYTES)
    real = os.preadv

    def lapped(fd, buffers, at):  # the writer comes round to this slot while the reader has its picture half read
        n = real(fd, buffers, at)
        for k in range(2, 5):
            ring.write(k / 5, [picture(k)])
        return n

    monkeypatch.setattr(picture_ring.os, "preadv", lapped)
    assert reader.next(AFTER, [got]) is None and reader.torn == 1
    monkeypatch.setattr(picture_ring.os, "preadv", real)
    assert reader.next(AFTER, [got]).t == 4 / 5 and got == picture(4)
    # the writer come round to the newest's own slot, begun and never ended: its sequence odd
    ring.write(1.0, [picture(5)])
    with open(path, "r+b") as f:
        f.seek(SLOTS_AT + 5 % 3 * SLOT_BYTES)
        f.write(struct.pack("<Q", 2 * 8 - 1))
    assert reader.next(AFTER, [got]) is None and reader.torn == 2 and got == picture(4)
    ring.write(1.2, [picture(6)])
    assert reader.next(AFTER, [got]).t == 1.2 and got == picture(6)  # another slot's, whole
    ring.close()


def test_the_robots_side_may_truncate_its_cameras_file_and_the_world_writes_on(tmp_path: Path) -> None:
    path = tmp_path / "camera" / "pictures"
    ring, reader = PictureRing(Crossing(str(path)), PARTS), Ring(str(path), PARTS)
    ring.write(0.2, [picture(1)])
    got = bytearray(BYTES)
    assert reader.next(AFTER, [got]) is not None
    os.truncate(path, 0)  # the robot's side, hacking its own camera's feed
    assert reader.next(AFTER, [got]) is None
    ring.write(0.4, [picture(2)])
    assert reader.next(AFTER, [got]).t == 0.4 and got == picture(2)
    ring.close()


READ_ALONE = """
import json, sys
sys.path.insert(0, sys.argv[1])
import picture_ring
got = bytearray(24)
t = picture_ring.Ring(sys.argv[2], picture_ring.raw_parts("camera", 4, 2)).next(1 << 62, [got]).t
loaded = {name.split(".")[0] for name in sys.modules}
print(json.dumps({"t": t, "picture": list(got), "not_standard": sorted(loaded - set(sys.stdlib_module_names) - {"picture_ring", "__main__"})}))
"""


def test_the_reader_runs_on_the_standard_library_alone(tmp_path: Path) -> None:
    """As in the robot's image: the one file, in a folder of its own, read by a Python that has no site-packages (-S)
    and none of this repository on its path (-I)."""
    alone = tmp_path / "image"
    alone.mkdir()
    shutil.copy(Path(picture_ring.__file__), alone / "picture_ring.py")
    path = tmp_path / "camera" / "pictures"
    ring = PictureRing(Crossing(str(path)), PARTS)
    ring.write(1.4, [picture(7)])
    ran = subprocess.run([sys.executable, "-I", "-S", "-c", READ_ALONE, str(alone), str(path)], capture_output=True, text=True,
                         timeout=60)
    ring.close()
    assert ran.returncode == 0, ran.stderr
    assert json.loads(ran.stdout) == {"t": 1.4, "picture": list(picture(7)), "not_standard": []}


def test_the_worlds_side_writes_each_picture_converted_and_counts_one_the_ring_refused(tmp_path: Path) -> None:
    rgb = np.arange(BYTES, dtype=np.uint8).reshape(HEIGHT, WIDTH, 3)
    bgr = rgb[..., ::-1].tobytes()  # the conversion, stated here: each pixel's bytes in the other order
    path = tmp_path / "camera" / "pictures"
    pictures = Pictures(Crossing(str(path)), PARTS, lambda picture, views: [np.ascontiguousarray(picture[..., ::-1])])
    pictures(0.2, rgb)  # as a camera's `raw`
    pictures(0.4, rgb, {})  # as its `tap`
    reader, got = Ring(str(path), PARTS), bytearray(BYTES)
    assert reader.next(AFTER, [got]).t == 0.4 and reader.taken == 2 and got == bgr
    report = pictures.report()
    assert (report["written"], report["failed"], report["error"], report["last_t"]) == (2, 0, None, 0.4), report
    pictures(0.6, rgb[:1])  # a picture of another size: counted, not raised, and the ring keeps its newest
    assert reader.next(AFTER, [got]) is None
    report = pictures.report()
    assert (report["written"], report["failed"], report["last_t"]) == (2, 1, 0.4) and "ValueError" in report["error"], report
    pictures.close()
    pictures(0.8, rgb)  # a picture the renderer finishes as the world closes
    assert pictures.report()["written"] == 2 and pictures.report()["failed"] == 1

    blocked = tmp_path / "not-a-folder"
    blocked.write_text("")
    refused = Pictures(Crossing(str(blocked / "camera" / "pictures")), PARTS, lambda picture, views: [picture.tobytes()])
    refused(0.0, rgb)
    refused(0.2, rgb)
    report = refused.report()
    assert (report["written"], report["failed"], report["last_t"]) == (0, 2, None) and report["error"], report


def test_the_node_takes_each_new_picture_once_and_refuses_a_ring_of_another_size(tmp_path: Path) -> None:
    path = tmp_path / "camera" / "pictures"
    frames = ros_camera_feed.Frames(str(path), WIDTH, HEIGHT)
    assert frames.next(0) is None  # no ring yet: a camera that gives no frames
    ring = PictureRing(Crossing(str(path)), PARTS)
    assert frames.next(AFTER) is None  # a ring, and no picture
    ring.write(0.2, [picture(1)])
    read = frames.next(AFTER)
    assert read.t == 0.2 and read.shown <= time.monotonic_ns() and bytes(frames.picture) == picture(1)
    assert frames.next(AFTER) is None  # the same picture is not given twice
    ring.write(0.4, [picture(2)])
    ring.write(0.6, [picture(3)])
    assert frames.next(AFTER).t == 0.6 and bytes(frames.picture) == picture(3)  # the newest, when it fell behind
    assert frames.next(AFTER) is None and frames.ring.torn == 0
    ring.close()

    other = tmp_path / "other" / "pictures"
    ring = PictureRing(Crossing(str(other)), raw_parts("camera", WIDTH, HEIGHT, 2))  # another camera's: two bytes a pixel
    with pytest.raises(ValueError, match="room=16.*where this camera's are .*room=24"):
        ros_camera_feed.Frames(str(other), WIDTH, HEIGHT).next(AFTER)
    ring.close()


def test_a_header_stamp_is_the_robots_clock_when_the_picture_shows_not_when_it_is_published(tmp_path: Path) -> None:
    second = 1_000_000_000
    # shown at 5.000 s of the machine's monotonic clock and published at 5.250 s, when the robot's clock reads
    # 1,700,000,100.100 s: the stamp is 250 ms before that
    assert ros_camera_feed.stamp(5 * second, 5 * second + 250_000_000, 1_700_000_100 * second + 100_000_000) == (
        1_700_000_099, 850_000_000)
    assert ros_camera_feed.stamp(5 * second, 5 * second, 7 * second) == (7, 0)  # no age: the clock, its parts in range


def test_camera_info_is_the_pinhole_the_picture_was_drawn_through() -> None:
    # 90 degrees high: the focal length is half the height, in pixels, and the centre is the picture's
    k, p = ros_camera_feed.intrinsics(1400, 1050, 90.0)
    assert np.allclose(k, [525, 0, 700, 0, 525, 525, 0, 0, 1]) and np.allclose(p, [525, 0, 700, 0, 0, 525, 525, 0, 0, 0, 1, 0])
    # a ray 30 degrees up from the axis lands where a pinhole of 60 degrees high has its top edge
    k, _ = ros_camera_feed.intrinsics(640, 480, 60.0)
    assert math.isclose(k[5] - k[4] * math.tan(math.radians(30.0)), 0.0, abs_tol=1e-9)


def test_the_jpeg_is_the_picture_in_its_own_colours() -> None:
    from PIL import Image

    width, height = 64, 48
    bgr = np.zeros((height, width, 3), np.uint8)
    bgr[:, :width // 2] = (255, 0, 0)  # blue, as bgr8 has it
    bgr[:, width // 2:] = (0, 0, 255)  # red
    data = ros_camera_feed.jpeg(bgr.tobytes(), width, height)
    got = np.asarray(Image.open(io.BytesIO(data)).convert("RGB")).astype(int)
    assert got.shape == (height, width, 3)
    assert np.abs(got[height // 2, width // 4] - (0, 0, 255)).max() <= 4, got[height // 2, width // 4]  # blue on the left
    assert np.abs(got[height // 2, 3 * width // 4] - (255, 0, 0)).max() <= 4, got[height // 2, 3 * width // 4]


class Published:
    """A publisher's stand-in, which has no ROS: what was published on it, in the order of all of them."""

    def __init__(self, name: str, order: list, subscribers: int = 1):
        self.name, self.order, self.subscribers = name, order, subscribers

    def get_subscription_count(self) -> int:
        return self.subscribers

    def publish(self, message) -> None:
        self.order.append((self.name, message))


def message():
    from types import SimpleNamespace

    return SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(sec=0, nanosec=0)), data=None)


@pytest.mark.parametrize("subscribers", [1, 0])
def test_a_pictures_messages_are_sent_in_camera_nodes_order_and_the_jpeg_only_to_a_subscriber(subscribers) -> None:
    """camera_ros's `src/CameraNode.cpp` at ac71910, lines 784 to 789: `pub_image`, then `pub_image_compressed`, then
    `pub_ci`."""
    from PIL import Image

    width, height = 64, 48
    bgr = bytes([255, 0, 0]) * (width * height)  # blue
    order: list = []
    image, packed, info = message(), message(), message()
    made = ros_camera_feed.send(bgr, width, height, (12, 400_000_000), image, packed, info, Published("raw", order),
                                Published("compressed", order, subscribers), Published("info", order))
    assert made == bool(subscribers)
    assert [name for name, _ in order] == ["raw", *(["compressed"] if subscribers else []), "info"]
    assert all((m.header.stamp.sec, m.header.stamp.nanosec) == (12, 400_000_000) for _, m in order)
    sent = dict(order)
    assert sent["raw"] is image and bytes(image.data) == bgr and sent["info"] is info
    if subscribers:
        got = Image.open(io.BytesIO(bytes(packed.data)))
        assert got.size == (width, height) and np.abs(np.asarray(got.convert("RGB"))[10, 10].astype(int) - (0, 0, 255)).max() <= 4
    else:
        assert packed.data is None  # none made: the robot's CPU is a consumer's who asks


def test_the_node_takes_the_command_line_the_kits_start_it_with() -> None:
    args = ros_camera_feed.arguments(["--ring", "/run/rtb/camera/pictures", "--namespace", "/camera", "--frame-id", "camera",
                                      "--width", "1400", "--height", "1050", "--looks-hz", "100"])
    assert (args.ring, args.namespace, args.frame_id, args.width, args.height, args.looks_hz, args.fovy_deg) == (
        "/run/rtb/camera/pictures", "/camera", "camera", 1400, 1050, 100.0, None)
    # and the line a kit's unit is given is one the node takes, from the folder the robots' images hold it in
    line = ros_camera_feed.argv("/run/rtb/camera/pictures", "/camera", "camera", 640, 480, 600, 48.8)
    assert line[:2] == ("python3", "/opt/rtb/camera/ros_camera_feed.py")
    args = ros_camera_feed.arguments(list(line[2:]))
    assert (args.ring, args.width, args.height, args.looks_hz, args.fovy_deg) == ("/run/rtb/camera/pictures", 640, 480, 600.0, 48.8)
    with pytest.raises(SystemExit):
        ros_camera_feed.arguments(["--ring", "/run/rtb/camera/pictures"])  # a camera with no size


def test_a_reader_refuses_a_slot_from_the_writers_first_byte_of_a_picture_to_its_last(tmp_path: Path) -> None:
    """The writer's half of the protocol, on a ring of five slots: while it writes picture 6 over picture 1's, at each
    of its writes there, a reader for whom picture 1 is the newest old enough is refused it, and one for whom any
    picture is gets 5, until the header names 6, which it does only once that is whole."""
    path = str(tmp_path / "camera" / "pictures")
    ring = PictureRing(Crossing(path, delay_s=0.1, hz=1), PARTS)
    assert ring.slots == 5
    for n in range(1, 6):
        ring.write(n / 5, [picture(n)], n * 1_000 * MS)

    def given(now_ns: int) -> tuple[float | None, int]:  # what a reader gets then, its time, and what it counts torn
        reader, got = Ring(path, PARTS), bytearray(BYTES)
        read = reader.next(now_ns, [got])
        assert read is None or got == picture(round(5 * read.t))
        return read and read.t, reader.torn

    put, seen, slot = ring._put, [], SLOTS_AT + 6 % 5 * SLOT_BYTES

    def watched(data, at):  # before each of the writer's writes into the slot, and after its last
        if slot <= at < slot + SLOT_BYTES:
            seen.append((given(1_500 * MS), given(AFTER)))
        put(data, at)
        if slot <= at < slot + SLOT_BYTES:
            seen.append((given(1_500 * MS), given(AFTER)))

    ring._put = watched
    ring.write(6 / 5, [picture(6)], 6_000 * MS)
    ring._put = put
    assert len(seen) == 8  # the slot's four writes: the sequence odd, the picture, its other words, the sequence even
    assert seen[0] == ((1 / 5, 0), (1.0, 0))  # before the first: picture 1, whole
    assert seen[1:] == [((None, 1), (1.0, 0))] * 7, seen  # from the first on: refused, and 6 not yet named
    assert (given(1_500 * MS), given(AFTER)) == ((None, 0), (6 / 5, 0))
    ring.close()


def test_a_picture_carries_the_instant_it_shows_not_the_instant_it_was_written(tmp_path: Path) -> None:
    """A draw that stalled and was done again seconds later still says when its picture shows: the world's side asks
    its clock (`Crossing`'s `shown`), and only a picture the world has no clock for (None) is stamped as it's written."""
    path = str(tmp_path / "camera" / "pictures")
    origin = time.monotonic_ns() - 60 * 1_000_000_000  # the episode's 0 on the machine's clock, a minute ago
    pictures = Pictures(Crossing(path, lambda t: None if t < 0 else origin + round(t * 1e9)), PARTS,
                        lambda rgb, views: [rgb.tobytes()])
    rgb = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    reader, got = Ring(path, PARTS), bytearray(BYTES)
    before = time.monotonic_ns()
    pictures(-1.0, rgb)  # before the episode: no moment on the wall
    assert before <= reader.next(AFTER, [got]).shown <= time.monotonic_ns()
    pictures(12.4, rgb)
    read = reader.next(AFTER, [got])
    assert (read.t, read.shown) == (12.4, origin + 12_400_000_000)
    # and the node's stamp of it is the robot's clock then: 47.6 s before now, however late it was written
    now = time.monotonic_ns()
    sec, nanosec = ros_camera_feed.stamp(read.shown, now, 1_700_000_000 * 1_000_000_000)
    assert abs((1_700_000_000 - sec) + (0 - nanosec) / 1e9 - (now - origin) / 1e9 + 12.4) < 1e-6
    pictures.close()


def test_a_ros_cameras_picture_is_bgr8_and_one_of_another_size_is_refused() -> None:
    rgb = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    rgb[..., 0], rgb[..., 2] = 200, 30  # red 200, blue 30
    convert = picture_ring.bgr8(WIDTH, HEIGHT)
    assert convert(rgb) == (bytes([30, 0, 200]) * (WIDTH * HEIGHT),)
    for other in (rgb[:, :2], rgb.astype(np.float32)):
        with pytest.raises(ValueError, match="the camera's picture is"):
            convert(other)


def test_a_ring_with_no_room_for_it_leaves_no_descriptor_open(tmp_path: Path, monkeypatch) -> None:
    opened = []
    real_open = os.open

    def keep(*args, **kwargs):
        opened.append(real_open(*args, **kwargs))
        return opened[-1]

    def full(fd, at, size):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(picture_ring.os, "open", keep)
    monkeypatch.setattr(picture_ring.os, "posix_fallocate", full)
    with pytest.raises(OSError, match="No space"):
        PictureRing(Crossing(str(tmp_path / "camera" / "pictures")), PARTS)
    (fd,) = opened
    with pytest.raises(OSError):
        os.fstat(fd)  # closed
