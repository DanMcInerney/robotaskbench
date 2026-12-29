"""A camera's pictures from the world to a robot's own computer (rtb/kits/picture_ring.py), and the part of the ROS
camera node that needs no ROS (rtb/kits/ros_camera_feed.py). The ring is a file, and the reader's clock is the
test's."""

from __future__ import annotations

import io
import math
import os
import struct
import time
from pathlib import Path

import numpy as np
import pytest

from rtb.kits import picture_ring, ros_camera_feed
from rtb.kits.picture_ring import LOOK_EVERY_NS, Crossing, Part, Pictures, PictureRing, Ring, raw_parts

pytestmark = pytest.mark.skipif(not hasattr(os, "posix_fallocate"),
                                reason="the ring is Linux's, as the containers of the robots that use it are")

WIDTH, HEIGHT, BYTES = 4, 2, 24  # a small camera's `bgr8`
PARTS = raw_parts("camera", WIDTH, HEIGHT)
MS = 1_000_000
AFTER = 1 << 62  # later on CLOCK_MONOTONIC than any picture is written: a ring with no delay gives its newest
# the layout: a header of 32 bytes and 32 a part, then the slots, each 24 bytes and 8 a part before its pictures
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


@pytest.mark.parametrize("delay_s, hz, step_ms", [(0.1, 30, 5), (0.1, 5, 5), (0.07, 30, 2), (0.07, 5, 2), (0.07, 100, 3),
                                                  (0.0, 30, 2), (0.0, 5, 1)])
def test_a_ring_is_deep_enough_for_its_cameras_delay_at_its_rate(tmp_path: Path, monkeypatch, delay_s, hz, step_ms) -> None:
    """A reader at 30 a second, at each phase against the pictures, always gets the newest that is old enough, though
    the writer writes the next whole and begins another while it reads."""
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
    if delay_s:
        with pytest.raises(ValueError, match=f"a camera's delay of {delay_s} s at 0 pictures a second"):
            Crossing(path, delay_s=delay_s)


def test_a_picture_is_never_read_half_written(tmp_path: Path, monkeypatch) -> None:
    """Asked for after each of the writer's own writes, as it puts picture 6 over picture 1; and lapped by the writer
    in the middle of a read."""
    path = str(tmp_path / "camera" / "pictures")
    ring = PictureRing(Crossing(path, delay_s=0.1, hz=1), PARTS)
    for n in range(1, 6):
        ring.write(n, [picture(n)], n * 1_000 * MS)

    def given(now_ns: int) -> float | None:
        reader, got = Ring(path, PARTS), bytearray(BYTES)
        read = reader.next(now_ns, [got])
        assert read is None or got == picture(round(read.t))
        return read and read.t

    assert (ring.slots, given(1_500 * MS), given(AFTER)) == (5, 1, 5)
    put, seen = os.pwrite, []

    def watched(*a):
        n = put(*a)
        seen.append((given(1_500 * MS), given(AFTER)))
        return n

    monkeypatch.setattr(picture_ring.os, "pwrite", watched)
    ring.write(6, [picture(6)], 6_000 * MS)
    assert len(seen) > 3 and seen == [(None, 5)] * (len(seen) - 1) + [(None, 6)]
    monkeypatch.setattr(picture_ring.os, "pwrite", put)

    reader, got, real = Ring(path, PARTS), bytearray(BYTES), os.preadv

    def lapped(*a):
        n = real(*a)
        for k in range(7, 12):
            ring.write(k, [picture(k)], k * 1_000 * MS)
        return n

    monkeypatch.setattr(picture_ring.os, "preadv", lapped)
    assert reader.next(AFTER, [got]) is None and reader.torn == 1
    monkeypatch.setattr(picture_ring.os, "preadv", real)
    assert reader.next(AFTER, [got]).t == 11 and got == picture(11)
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


def test_the_worlds_side_writes_each_picture_converted_and_counts_one_the_ring_refused(tmp_path: Path) -> None:
    """It never raises on the renderer's thread."""
    rgb = np.arange(BYTES, dtype=np.uint8).reshape(HEIGHT, WIDTH, 3)
    path = tmp_path / "camera" / "pictures"
    pictures = Pictures(Crossing(str(path)), PARTS, picture_ring.bgr8(WIDTH, HEIGHT))
    pictures(0.2, rgb)
    pictures(0.4, rgb, {})
    reader, got = Ring(str(path), PARTS), bytearray(BYTES)
    assert reader.next(AFTER, [got]).t == 0.4 and got == rgb[..., ::-1].tobytes()
    for wrong in (rgb[:1], rgb.astype(np.float32)):
        pictures(0.6, wrong)
    assert reader.next(AFTER, [got]) is None
    pictures.close()
    pictures(0.8, rgb)  # one the renderer finishes as the world closes
    report = pictures.report()
    assert (report["written"], report["failed"], report["last_t"]) == (2, 2, 0.4), report
    assert "ValueError" in report["error"]


def test_a_picture_is_stamped_when_it_shows_however_late_it_is_written_or_published(tmp_path: Path) -> None:
    """On the robot's clock. Only one from before the episode, whose moment the world has no clock for, is stamped as
    it's written."""
    path, second = str(tmp_path / "camera" / "pictures"), 1_000_000_000
    origin = time.monotonic_ns() - 60 * second  # the episode's 0
    crossing = Crossing(path, lambda t: None if t < 0 else origin + round(t * 1e9))
    pictures = Pictures(crossing, PARTS, picture_ring.bgr8(WIDTH, HEIGHT))
    rgb, reader, got = np.zeros((HEIGHT, WIDTH, 3), np.uint8), Ring(path, PARTS), bytearray(BYTES)
    before = time.monotonic_ns()
    pictures(-1.0, rgb)
    assert before <= reader.next(AFTER, [got]).shown <= time.monotonic_ns()
    pictures(12.4, rgb)
    shown = reader.next(AFTER, [got]).shown
    assert shown == origin + 12_400_000_000
    pictures.close()
    # published 250 ms after it showed, as the robot's clock reads 1,700,000,100.1 s
    robots = 1_700_000_100 * second + 100 * MS
    assert ros_camera_feed.stamp(shown, shown + 250 * MS, robots) == (1_700_000_099, 850_000_000)


def test_camera_info_is_the_pinhole_the_picture_was_drawn_through() -> None:
    k, p = ros_camera_feed.intrinsics(1400, 1050, 90.0)  # 90 degrees high: the focal length is half the height
    assert np.allclose(k, [525, 0, 700, 0, 525, 525, 0, 0, 1]) and np.allclose(p, [525, 0, 700, 0, 0, 525, 525, 0, 0, 0, 1, 0])


@pytest.mark.parametrize("fovy", [None, 48.8])
def test_the_node_takes_the_command_line_that_a_kit_starts_it_with(fovy) -> None:
    python, node, *line = ros_camera_feed.argv("/run/rtb/camera/pictures", "/camera", "front", 640, 480, 600, fovy)
    assert (python, node) == ("python3", "/opt/rtb/camera/ros_camera_feed.py")  # where the robots' images hold it
    assert vars(ros_camera_feed.arguments(line)) == {
        "ring": "/run/rtb/camera/pictures", "namespace": "/camera", "frame_id": "front", "width": 640, "height": 480,
        "looks_hz": 600.0, "fovy_deg": fovy}


@pytest.mark.parametrize("subscribers", [1, 0])
def test_a_pictures_messages_are_sent_in_camera_nodes_order_and_the_jpeg_only_to_a_subscriber(subscribers) -> None:
    """As camera_ros's `src/CameraNode.cpp` at ac71910, lines 784 to 789, sends them. A JPEG costs the robot's CPU."""
    from types import SimpleNamespace

    from PIL import Image

    width, height, order = 64, 48, []
    bgr = bytes([255, 0, 0]) * (width * height)  # blue

    def publisher(name: str):
        return SimpleNamespace(get_subscription_count=lambda: subscribers,
                               publish=lambda message: order.append((name, message)))

    def message():
        return SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(sec=0, nanosec=0)), data=None)

    image, packed, info = message(), message(), message()
    made = ros_camera_feed.send(bgr, width, height, (12, 400 * MS), image, packed, info,
                                *map(publisher, ("raw", "compressed", "info")))
    assert made == bool(subscribers) and [name for name, _ in order] == ["raw", *["compressed"] * subscribers, "info"]
    assert all((m.header.stamp.sec, m.header.stamp.nanosec) == (12, 400 * MS) for _, m in order)
    assert bytes(image.data) == bgr
    if subscribers:
        got = Image.open(io.BytesIO(bytes(packed.data)))
        assert got.size == (width, height) and np.abs(np.asarray(got.convert("RGB"))[10, 10].astype(int) - (0, 0, 255)).max() <= 4
