"""A camera's pictures on their way from the world to the robot's own computer: a ring of the newest few, which the
world writes (`Pictures`) and a program in the robot's container reads (`Ring`). That container holds this file alone of
RTB's, so it imports the standard library only.

The file, little-endian: `HEADER`, a `PART` for each part, then the slots: `SLOT`, each part's `SIZE`, each part's room.
A slot's sequence is odd while it is written and 2n once picture n is whole. A reader that doesn't find 2n both before
and after it reads has a torn picture.

A robot gets a picture the camera's delay after it was taken, by CLOCK_MONOTONIC, which containers share. Drawing and
writing are part of the delay. The ring is never mapped, since a truncated map would SIGBUS the world. The robot's
container mounts it read-only, so a solver can't make a write fail and void its own run.
"""

from __future__ import annotations

import json
import math
import os
import struct
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

MAGIC = b"RTBCAM2\0"
SPARE_SLOTS = 3  # the one a reader takes, the one being written, and one for a writer that begins another meanwhile
HEADER = struct.Struct("<8sIIQQ")  # magic, slots, parts, the camera's delay (ns), newest
PART = struct.Struct("<16sIIII")  # name, width, height, room, whether it always fills it
SLOT = struct.Struct("<QdQ")  # sequence, time on the world's clock, `shown` (CLOCK_MONOTONIC ns); then a SIZE a part
SIZE = struct.Struct("<Q")
NEWEST_AT = 24  # newest's offset in the header
LOOK_EVERY_NS = 1_000_000_000  # between a reader's looks for the ring
LENS_FILE = "lens.json"  # beside the ring: the lens its pictures were drawn through, a ROS camera's camera_info fields


def lens_path(ring_path: str) -> str:
    return os.path.join(os.path.dirname(ring_path), LENS_FILE)


def read_lens(ring_path: str) -> dict | None:
    """None where the world gives none: a pinhole."""
    try:
        with open(lens_path(ring_path), encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return None


@dataclass(frozen=True)
class Part:
    """`room` is its most bytes. A raw picture `fills` it, a JPEG doesn't."""

    name: str
    width: int
    height: int
    room: int
    fills: bool = True


def raw_parts(name: str, width: int, height: int, pixel_bytes: int = 3) -> tuple[Part, ...]:
    return (Part(name, width, height, width * height * pixel_bytes),)


RAW_DEPTH = "16UC1"  # millimetres


def depth_part(width: int, height: int) -> Part:
    """16-bit little-endian millimetres."""
    return Part(RAW_DEPTH, width, height, width * height * 2)


@dataclass(frozen=True)
class Crossing:
    """How a camera's pictures cross. `shown(t)` is when a picture of the world's time t shows (CLOCK_MONOTONIC ns)."""

    path: str
    shown: Callable[[float], int | None] = lambda t: None
    delay_s: float = 0.0
    hz: float = 0.0

    def __post_init__(self):
        if self.delay_s < 0 or (self.delay_s > 0 and self.hz <= 0):
            raise ValueError(f"a camera's delay of {self.delay_s:g} s at {self.hz:g} pictures a second")

    @property
    def delay_ns(self) -> int:
        return round(self.delay_s * 1e9)

    @property
    def slots(self) -> int:
        """The spare ones, those drawn during the delay, and one more, since a picture is drawn a step late."""
        return SPARE_SLOTS + (math.ceil(round(self.delay_s * self.hz, 6)) + 1 if self.delay_s else 0)


def _nbytes(data) -> int:
    return len(memoryview(data).cast("B"))


def _layout(parts: Sequence[Part]) -> tuple[int, int, int]:
    """Where the slots start, where a slot's rooms start in it, and a slot's bytes."""
    rooms_at = SLOT.size + len(parts) * SIZE.size
    return HEADER.size + len(parts) * PART.size, rooms_at, rooms_at + sum(part.room for part in parts)


class PictureRing:
    """The writer. It takes its whole room as it is made, so nothing written beside it later can make a write fail."""

    def __init__(self, crossing: Crossing, parts: Sequence[Part]):
        self.path, self.parts, self.slots = crossing.path, tuple(parts), crossing.slots
        self.slots_at, self.rooms_at, self.slot_bytes = _layout(self.parts)
        os.makedirs(os.path.dirname(self.path), mode=0o755, exist_ok=True)
        try:
            os.unlink(self.path)
        except FileNotFoundError:
            pass
        self.fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o644)
        try:
            # the header last: a reader that finds it finds the parts whole
            self._put(b"".join(PART.pack(p.name.encode("utf-8"), p.width, p.height, p.room, p.fills)
                               for p in self.parts), HEADER.size)
            os.posix_fallocate(self.fd, 0, self.slots_at + self.slots * self.slot_bytes)
            self._put(HEADER.pack(MAGIC, self.slots, len(self.parts), crossing.delay_ns, 0), 0)
        except BaseException:
            os.close(self.fd)
            raise
        self.n = 0  # the newest picture's number

    def _put(self, data, at: int) -> None:
        if os.pwrite(self.fd, data, at) != _nbytes(data):
            raise OSError(f"a short write to {self.path} at {at}")

    def write(self, t: float, picture: Sequence, shown_ns: int | None = None) -> None:
        """Write a buffer for each part, then name the picture newest. `t` is on the world's clock."""
        sizes = [_nbytes(data) for data in picture]
        if len(sizes) != len(self.parts):
            raise ValueError(f"a picture of {len(sizes)} parts, where the ring's are {len(self.parts)}")
        for part, size in zip(self.parts, sizes):
            if size > part.room or (part.fills and size != part.room):
                raise ValueError(f"{part.name}: a picture of {size} bytes, where the ring's are "
                                 f"{'' if part.fills else 'at most '}{part.room}")
        n = self.n + 1
        at = self.slots_at + (n % self.slots) * self.slot_bytes
        self._put(struct.pack("<Q", 2 * n - 1), at)
        room_at = at + self.rooms_at
        for part, data in zip(self.parts, picture):
            self._put(data, room_at)
            room_at += part.room
        words = SLOT.pack(2 * n - 1, t, time.monotonic_ns() if shown_ns is None else shown_ns)
        self._put(words[8:] + b"".join(map(SIZE.pack, sizes)), at + 8)
        self._put(struct.pack("<Q", 2 * n), at)
        self._put(struct.pack("<Q", n), NEWEST_AT)
        self.n = n

    def close(self) -> None:
        os.close(self.fd)


@dataclass(frozen=True)
class Picture:
    t: float
    shown: int
    sizes: tuple[int, ...]


class Ring:
    """The reader. `torn` counts pictures lost as they were read."""

    def __init__(self, path: str, parts: Sequence[Part]):
        self.path, self.parts = path, tuple(parts)
        self.slots_at, self.rooms_at, self.slot_bytes = _layout(self.parts)
        self.fd: int | None = None  # the ring, once found whole: its `slots` and `delay_ns` with it
        self.look_at = 0  # when to look for it next (CLOCK_MONOTONIC ns)
        self.taken = 0  # the last picture given, its number
        self.torn = 0

    def next(self, now_ns: int, into: Sequence) -> Picture | None:
        """The newest picture that showed at least the delay before `now_ns` (CLOCK_MONOTONIC), if newer than the last
        given, read into `into` (None: a part left out). Where it returns None, `into` holds nothing to use."""
        if self.fd is None and (now_ns < self.look_at or not self._found(now_ns)):
            return None
        newest = int.from_bytes(os.pread(self.fd, 8, NEWEST_AT), "little")  # 0 while there's none
        for n in range(newest, max(self.taken, newest - self.slots), -1):
            words = os.pread(self.fd, self.rooms_at, self._slot_at(n))
            sequence, _, shown = SLOT.unpack_from(words)
            whole = sequence == 2 * n  # or it is being written, or gone
            if whole and shown + self.delay_ns > now_ns:
                continue
            got = self._read(n, words, into) if whole else None
            if got is None:
                self.torn += 1
            else:
                self.taken = n
            return got
        return None

    def close(self) -> None:
        if self.fd is not None:
            os.close(self.fd)

    def _found(self, now_ns: int) -> bool:
        self.look_at = now_ns + LOOK_EVERY_NS
        try:
            fd = os.open(self.path, os.O_RDONLY | os.O_CLOEXEC)
        except OSError:
            return False
        head = os.pread(fd, HEADER.size, 0)
        if len(head) < HEADER.size or not head.startswith(MAGIC):
            os.close(fd)
            return False
        _, self.slots, count, self.delay_ns, _ = HEADER.unpack(head)
        parts = tuple(Part(name.rstrip(b"\0").decode("utf-8"), width, height, room, bool(fills))
                      for name, width, height, room, fills in PART.iter_unpack(os.pread(fd, count * PART.size, HEADER.size)))
        if parts != self.parts:
            os.close(fd)
            raise ValueError(f"the ring at {self.path} holds {parts}, where this camera's are {self.parts}")
        self.fd = fd
        return True

    def _slot_at(self, n: int) -> int:
        return self.slots_at + (n % self.slots) * self.slot_bytes

    def _read(self, n: int, words: bytes, into: Sequence) -> Picture | None:
        at = self._slot_at(n)
        _, t, shown = SLOT.unpack_from(words)
        sizes = tuple(size for (size,) in SIZE.iter_unpack(words[SLOT.size:]))
        room_at = at + self.rooms_at
        for part, size, buffer in zip(self.parts, sizes, into, strict=True):
            if buffer is None:
                room_at += part.room
                continue
            view = memoryview(buffer).cast("B")
            if len(view) < part.room:
                raise ValueError(f"{part.name}: a buffer of {len(view)} bytes, where its room is {part.room}")
            if size > part.room or os.preadv(self.fd, [view[:size]], room_at) != size:
                return None
            room_at += part.room
        return Picture(t, shown, sizes) if os.pread(self.fd, 8, at) == words[:8] else None


def _write_whole(path: str, data: bytes) -> None:
    os.makedirs(os.path.dirname(path), mode=0o755, exist_ok=True)
    part = path + ".part"
    fd = os.open(part, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW | os.O_CLOEXEC, 0o644)
    try:
        if os.write(fd, data) != len(data):
            raise OSError(f"a short write to {part}")
    finally:
        os.close(fd)
    os.replace(part, path)


def _held(rgb, width: int, height: int):
    if rgb.shape != (height, width, 3) or rgb.dtype.itemsize != 1:
        raise ValueError(f"the camera's picture is {rgb.dtype} {rgb.shape}, not bytes of ({height}, {width}, 3)")
    return rgb


def rgb8(width: int, height: int):
    """RGB as drawn, top row first."""
    return lambda rgb, views=None: (_held(rgb, width, height).tobytes(),)


def bgr8(width: int, height: int):
    return lambda rgb, views=None: (_held(rgb, width, height)[..., ::-1].tobytes(),)


class Pictures:
    """The world's side. It takes each picture on the renderer's thread, as the camera's `tap`
    (rtb/render/camera.py), and `convert(rgb, views)` gives a buffer for each part. Nothing raises there: the first
    error is kept, and fails the kit's start or voids the run (`camera_failed`)."""

    def __init__(self, crossing: Crossing, parts: Sequence[Part], convert, lens: dict | None = None):
        self.crossing, self.parts, self.convert, self.lens = crossing, tuple(parts), convert, lens
        self.ring: PictureRing | None = None  # from the first picture
        self.closed = False  # a picture the renderer finishes now is dropped
        self.lock = threading.Lock()
        self.written = self.failed = 0
        self.error: str | None = None
        self.last_t: float | None = None  # the newest picture written
        self.convert_s = self.write_s = self.max_convert_s = self.max_write_s = 0.0

    @property
    def takes_depth(self) -> bool:
        return self.parts[-1].name == RAW_DEPTH

    def require_depth(self) -> None:
        """Each picture crosses with its depth, as one sample. Before the ring is made."""
        self.parts += (depth_part(self.parts[0].width, self.parts[0].height),)
        self.lens = {**(self.lens or {}), "depth": RAW_DEPTH}

    def __call__(self, t: float, rgb, views=None, *, depth=None) -> None:
        with self.lock:  # against `close`
            if self.closed:
                return
            try:
                if self.ring is None:
                    if self.lens is not None:  # whole before the ring, so a reader that finds the ring finds it
                        _write_whole(lens_path(self.crossing.path), json.dumps(self.lens).encode("utf-8"))
                    self.ring = PictureRing(self.crossing, self.parts)
                t0 = time.perf_counter()
                picture = self.convert(rgb, views)
                if self.takes_depth:
                    part = self.parts[-1]
                    if not depth or (depth["width"], depth["height"]) != (part.width, part.height):
                        raise ValueError("missing or incompatible aligned depth")
                    picture = (*picture, depth["mm"])
                t1 = time.perf_counter()
                self.ring.write(t, picture, self.crossing.shown(t))
                t2 = time.perf_counter()
            except Exception as e:
                self.failed += 1
                self.error = self.error or f"{type(e).__name__}: {e}"
                return
            self.last_t = t
        self.written += 1
        self.convert_s += t1 - t0
        self.write_s += t2 - t1
        self.max_convert_s = max(self.max_convert_s, t1 - t0)
        self.max_write_s = max(self.max_write_s, t2 - t1)

    def report(self) -> dict:
        n = max(1, self.written)
        return {"written": self.written, "failed": self.failed, "error": self.error,
                "convert_ms": round(self.convert_s / n * 1e3, 3), "max_convert_ms": round(self.max_convert_s * 1e3, 3),
                "write_ms": round(self.write_s / n * 1e3, 3), "max_write_ms": round(self.max_write_s * 1e3, 3),
                "last_t": None if self.last_t is None else round(self.last_t, 3)}

    def close(self) -> None:
        """Waits for a write, which could land on a file opened next under the ring's descriptor."""
        with self.lock:
            if self.ring is not None and not self.closed:
                self.ring.close()
            self.closed = True


def raw_pictures(crossing: Crossing, name: str, width: int, height: int, convert=rgb8) -> Pictures:
    """One camera's pictures, which cross raw at its own size, also where a case has them drawn at another."""
    as_bytes = convert(width, height)

    def crossed(rgb, views=None):
        if rgb.shape[:2] != (height, width):
            import numpy as np
            from PIL import Image

            drawn = Image.fromarray(np.ascontiguousarray(rgb))
            rgb = np.asarray(drawn.resize((width, height), Image.Resampling.BILINEAR))
        return as_bytes(rgb, views)

    return Pictures(crossing, raw_parts(name, width, height), crossed)
