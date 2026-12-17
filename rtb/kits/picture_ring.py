"""A camera's pictures on their way from the world to the robot's own computer: a
ring of the newest few in the camera's volume, which the world's renderer writes and a unit in the robot's container
reads. Frames can't cross by network, since the world has none, so they cross in a file both containers see. One
module for both sides and for every kit whose camera crosses this way: LeKiwi's pair (rtb/robots/lekiwi/realtime.py),
the B601's (rtb/robots/b601/kit.py), the Microduck's (rtb/robots/microduck/camera.py), and the Pupper's and the
TurtleBot3's, which rtb/kits/ros_camera_feed.py publishes.

It imports the standard library only, so the robot's image holds this one file of RTB's and nothing of its world
(tests/test_picture_ring.py reads a ring with nothing else importable).

**The ring**, little-endian:
- a header of 32 bytes: `MAGIC`, the slots and the parts (u32 each), the camera's delay in nanoseconds (u64, below), then
  the newest picture's number (u64; 0 while there's none);
- each part, 32 bytes (`Part`): its name, its width and height, its room (its most bytes) and whether it always fills it;
- the slots, each its sequence (u64), odd while it's being written and twice its picture's number once it's whole; the
  picture's time on the world's clock (f64); the instant it shows on CLOCK_MONOTONIC (u64: `shown`), or, where the
  writer isn't told it, when it was written; each part's bytes (u64 each); then each part's room.

A picture is one part or more, drawn together: whatever bytes the kit's camera carries, a fixed count of them for a raw
one (the Microduck's UYVY, a ROS camera's `bgr8`, the B601's RGB) and its own for a JPEG (LeKiwi's front and wrist).
Picture n goes in slot n % slots, then the header names it newest. A reader takes the slot's words, the picture, then
the slot's sequence again: unless both sequences are 2n the writer has lapped it while it read, and it's torn.

**The camera's delay.** A product's picture reaches its robot's programs some time after it was taken (the sheet's
`latency_s`: LeKiwi's 0.1 s, the B601's 0.07 s; the Pupper's, the TurtleBot3's and the Microduck's sheets state none),
and the datasheet tells the solver so. The world's own stages (the draw, the encoding, the write) are part of that
time and not on top of it, and they take what they take, so the delay is kept where it ends, as the robot's unit takes
a picture. One rule for every kit: `Ring.next` is the one way to read a picture, and gives the newest that shows at
least the delay ago; with no delay stated, that's the newest. The delay is the sheet's alone: the kits' base gives it
to the ring with the camera's rate (`Crossing`) and the header carries it, so no unit in a robot's image has a copy.

**Its depth** (`Crossing.slots`) comes from those two. A picture waits out the delay in the ring with those drawn after
it, and at `hz` pictures a second at most ceil(delay x hz) + 1 show within one delay: the one more because a picture is
asked for at the physics step after it's due, so two may be nearer than a period by up to a step. Beside them are the
picture a reader takes, the one being written, and one more, for a writer that begins another as the reader reads. So
three slots with no delay, as the ring always had, and seven for LeKiwi or the B601 at 30 pictures a second.

**The clock.** `shown` is CLOCK_MONOTONIC's, which counts from the machine's boot, and the reader compares it with its
own. Both containers read one clock while neither's time namespace has an offset. On a DGX Spark's Docker 29.6.2 (30
November 2026) a container has a time namespace of its own, not the machine's, and its offsets are 0
(`/proc/self/timens_offsets`); RTB sets none.

**Written, not mapped, in a volume of its own** (`PictureRing`). The world makes the file (O_EXCL, O_NOFOLLOW) and
writes it with `pwrite`. On the real-time host it lies in the camera's volume (rtb/hosts/realtime's `CAMERA`), which
the robot's container mounts read-only: nothing a program or a login there does, as root too, can truncate, refill or
replace it, or take its room, so a solver cannot make a write fail and void its own run as the machine's doing. The
ring is still written as if it could: a truncate would only make the next write extend the file, where a shared mapping
would SIGBUS the world, and it takes its whole room as it's made (`posix_fallocate`), so nothing written
beside it later can fill what it writes into, and a volume already full fails its making.

**On the camera's thread** (`Pictures`, the camera's `raw` or `tap`: rtb/render/camera.py). The world's step thread
only asks for pictures (rtb/mujoco/eye.py): it never renders, turns, encodes or writes one. A write that fails (a
ring the robot's side truncated, on a volume someone filled) is counted, and the next picture tries again. Nothing on
the renderer's thread raises: the first error is kept, the kit's start fails by it when the first picture didn't reach
the ring, and the kit's report counts the rest, which makes a live run's record invalid (rtb/core/voids.py's
`camera_failed`). A writer's phase (`WriterPhase`, its moves in `WRITER_NEXT`): `Unmade` until a picture makes the ring
(one that fails to tries again at the next), `Writing` into it, then `Closed` as the world closes, which drops a
picture the renderer finishes after.

**Read, not mapped** (`Ring`): with `pread`, into the reader's own buffers, and kept only if it wasn't torn. A reader's
phase (`ReaderPhase`, its moves in `READER_NEXT`): `Looking`, once each `LOOK_EVERY_NS`, until the ring is there with
its header whole, then `Found`, for good. A ring of another camera's parts raises, so its unit ends: the first picture
is in the ring before power-on, so that's in the robot's boot, which fails by the unit's name. Only a mistake of RTB's
own makes one: the robot's image and the world's are of one tree, and the robot's container cannot write the ring.

**The lens the pictures were drawn through**, where the world says (`Pictures`' `lens`: a ROS camera's camera_info
fields, under a case's look calibrated the product's own lens, rtb/mujoco/lens.py): `LENS_FILE` beside the ring, JSON, written
whole before the ring is made, so a reader that finds the ring finds it (`read_lens`). The world writes none under basic,
whose pinhole the reader's own unit names (rtb/kits/ros_camera_feed.py's `--fovy-deg`).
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
SPARE_SLOTS = 3  # the one a reader takes, the one being written, and one more (the module's text, "Its depth")
HEADER = struct.Struct("<8sIIQQ")  # magic, slots, parts, the camera's delay (ns), newest
PART = struct.Struct("<16sIIII")  # name, width, height, room, whether it always fills it
SLOT = struct.Struct("<QdQ")  # sequence, time, shown (CLOCK_MONOTONIC ns); then each part's bytes, a SIZE each
SIZE = struct.Struct("<Q")
NEWEST_AT = 24  # the header's newest, by offset
LOOK_EVERY_NS = 1_000_000_000  # a reader's looks for the ring, until it's there
LENS_FILE = "lens.json"  # beside the ring: the lens its pictures were drawn through (the module's text)


def _no_move(owner: str, old, new) -> RuntimeError:
    """A move a table doesn't hold, refused in rtb/moves.py's words (this module imports the standard library alone,
    so not that module)."""
    return RuntimeError(f"{owner}: no move from {type(old).__name__} to {type(new).__name__}")


def lens_path(ring_path: str) -> str:
    return os.path.join(os.path.dirname(ring_path), LENS_FILE)


def read_lens(ring_path: str) -> dict | None:
    """The lens the world says the ring's pictures were drawn through (the module's text), or None where it says none."""
    try:
        with open(lens_path(ring_path), encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return None


@dataclass(frozen=True)
class Part:
    """One of a picture's parts: its name (its camera's), its size in pixels, and its room, its most bytes. One that
    `fills` its room always does (a raw picture); one that doesn't has its own length each time (a JPEG)."""

    name: str
    width: int
    height: int
    room: int
    fills: bool = True


def raw_parts(name: str, width: int, height: int, pixel_bytes: int = 3) -> tuple[Part, ...]:
    """The parts of a camera whose pictures cross raw: the one, of `pixel_bytes` a pixel."""
    return (Part(name, width, height, width * height * pixel_bytes),)


def depth_part(width: int, height: int) -> Part:
    """Room for a base64 PNG16 including worst-case uncompressed pixels and row headers."""
    return Part("png16_mm", width, height, width * height * 3 + 4096, fills=False)


@dataclass(frozen=True)
class Crossing:
    """How a camera's pictures cross, whatever its kit: the ring's `path`; the instant a picture of the world's time t
    shows, on CLOCK_MONOTONIC in nanoseconds (`shown(t)`; None where the world has no clock to say it by: before its
    episode, the first picture, of the scene as it's built, which is then stamped as it's written); and the camera's
    delay (its sheet's `latency_s`) and the pictures a second it's asked for (`hz`), which give the ring's depth."""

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
        """The ring's depth (the module's text). The product is rounded before its ceiling, so no float's last bit
        adds a slot."""
        return SPARE_SLOTS + (math.ceil(round(self.delay_s * self.hz, 6)) + 1 if self.delay_s else 0)


def _nbytes(data) -> int:
    return len(memoryview(data).cast("B"))


class PictureRing:
    """The ring's writer (the module's text), made at the crossing's path for pictures of these parts."""

    def __init__(self, crossing: Crossing, parts: Sequence[Part]):
        self.path, self.parts, self.slots = crossing.path, tuple(parts), crossing.slots
        self.slots_at = HEADER.size + len(self.parts) * PART.size
        self.rooms_at = SLOT.size + len(self.parts) * SIZE.size  # in a slot
        self.slot_bytes = self.rooms_at + sum(part.room for part in self.parts)
        os.makedirs(os.path.dirname(self.path), mode=0o755, exist_ok=True)
        try:
            os.unlink(self.path)
        except FileNotFoundError:
            pass
        self.fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o644)
        try:
            # the header last, so a reader that finds it finds the parts whole
            self._put(b"".join(PART.pack(p.name.encode("utf-8"), p.width, p.height, p.room, p.fills)
                               for p in self.parts), HEADER.size)
            os.posix_fallocate(self.fd, 0, self.slots_at + self.slots * self.slot_bytes)  # its room, now (the module's text)
            self._put(HEADER.pack(MAGIC, self.slots, len(self.parts), crossing.delay_ns, 0), 0)
        except BaseException:  # a volume with no room for it: the descriptor isn't left open
            os.close(self.fd)
            raise
        self.n = 0  # the newest picture's number

    def _put(self, data, at: int) -> None:
        if os.pwrite(self.fd, data, at) != _nbytes(data):
            raise OSError(f"a short write to {self.path} at {at}")

    def write(self, t: float, picture: Sequence, shown_ns: int | None = None) -> None:
        """Picture n+1, a buffer for each part, whole, then named newest: its time on the world's clock, and the
        instant it shows on CLOCK_MONOTONIC (`shown_ns`; None: now, as it's written). Raises OSError on a write that
        fails, ValueError on a picture that isn't of these parts."""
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
class Looking:
    """No ring yet: not made, or not whole. Looked for from `at` (CLOCK_MONOTONIC ns)."""

    at: int = 0


@dataclass(frozen=True)
class Found:
    """The ring open (`fd`), and its header's word of its slots and its camera's delay."""

    fd: int
    slots: int
    delay_ns: int


ReaderPhase = Looking | Found
READER_NEXT: dict[type, frozenset[type]] = {Looking: frozenset({Looking, Found}), Found: frozenset()}


@dataclass(frozen=True)
class Picture:
    """A picture read: its time on the world's clock, the instant it shows (CLOCK_MONOTONIC ns: the module's text), and
    each part's bytes."""

    t: float
    shown: int
    sizes: tuple[int, ...]


class Ring:
    """The world's pictures of these parts, read (the module's text), in its `phase`. `next` is all of it: each picture
    at most once, and none before the camera's delay has passed. `torn` counts those lost as they were read."""

    def __init__(self, path: str, parts: Sequence[Part]):
        self.path, self.parts = path, tuple(parts)
        self.slots_at = HEADER.size + len(self.parts) * PART.size
        self.rooms_at = SLOT.size + len(self.parts) * SIZE.size  # in a slot
        self.slot_bytes = self.rooms_at + sum(part.room for part in self.parts)
        self.phase: ReaderPhase = Looking()
        self.taken = 0  # the last picture given, its number
        self.torn = 0

    def _to(self, new: ReaderPhase) -> ReaderPhase:
        if type(new) not in READER_NEXT[type(self.phase)]:
            raise _no_move("Ring", self.phase, new)
        self.phase = new
        return new

    def next(self, now_ns: int, into: Sequence) -> Picture | None:
        """At `now_ns` (CLOCK_MONOTONIC), the newest picture that shows at least the camera's delay ago, where it's
        newer than the last one given: read into `into`, a writable buffer for each part, its room long at least. None
        when there's no ring yet or no such picture, or when it was torn as it was read or had been written over
        (counted: `torn`); `into` then holds nothing to use. Raises ValueError on a ring of another camera's parts."""
        phase = self.phase
        if isinstance(phase, Looking):
            if now_ns < phase.at:
                return None
            phase = self._to(self._look(now_ns))
            if isinstance(phase, Looking):
                return None
        newest = self._newest(phase)
        for n in range(newest, max(self.taken, newest - phase.slots), -1):
            words = self._words(phase, n)
            if words is not None and SLOT.unpack_from(words)[2] + phase.delay_ns > now_ns:
                continue  # it shows too little ago: the one before it
            got = None if words is None else self._read(phase, n, words, into)
            if got is None:
                self.torn += 1
            else:
                self.taken = n
            return got
        return None

    def _look(self, now_ns: int) -> ReaderPhase:
        later = Looking(now_ns + LOOK_EVERY_NS)
        try:
            fd = os.open(self.path, os.O_RDONLY | os.O_CLOEXEC)
        except OSError:
            return later
        head = os.pread(fd, HEADER.size, 0)
        magic, slots, count, delay_ns, _ = HEADER.unpack(head) if len(head) == HEADER.size else (b"", 0, 0, 0, 0)
        if magic != MAGIC:
            os.close(fd)
            return later
        parts = tuple(Part(name.rstrip(b"\0").decode("utf-8"), width, height, room, bool(fills))
                      for name, width, height, room, fills in PART.iter_unpack(os.pread(fd, count * PART.size, HEADER.size)))
        if parts != self.parts:
            os.close(fd)
            raise ValueError(f"the ring at {self.path} holds {parts}, where this camera's are {self.parts}")
        return Found(fd, slots, delay_ns)

    def _newest(self, ring: Found) -> int:
        """The newest picture's number; 0 while there's none."""
        got = os.pread(ring.fd, 8, NEWEST_AT)
        return struct.unpack("<Q", got)[0] if len(got) == 8 else 0

    def _slot_at(self, ring: Found, n: int) -> int:
        return self.slots_at + (n % ring.slots) * self.slot_bytes

    def _words(self, ring: Found, n: int) -> bytes | None:
        """The words of picture `n`'s slot; None if it's being written or holds another picture."""
        words = os.pread(ring.fd, self.rooms_at, self._slot_at(ring, n))
        return words if len(words) == self.rooms_at and SLOT.unpack_from(words)[0] == 2 * n else None

    def _read(self, ring: Found, n: int, words: bytes, into: Sequence) -> Picture | None:
        """Picture `n`, whose slot's words were `words`, into `into`; None if it was torn."""
        at = self._slot_at(ring, n)
        _, t, shown = SLOT.unpack_from(words)
        sizes = tuple(size for (size,) in SIZE.iter_unpack(words[SLOT.size:]))
        room_at = at + self.rooms_at
        for part, size, buffer in zip(self.parts, sizes, into, strict=True):
            view = memoryview(buffer).cast("B")
            if len(view) < part.room:
                raise ValueError(f"{part.name}: a buffer of {len(view)} bytes, where its room is {part.room}")
            if size > part.room or os.preadv(ring.fd, [view[:size]], room_at) != size:
                return None
            room_at += part.room
        return Picture(t, shown, sizes) if os.pread(ring.fd, 8, at) == words[:8] else None


def _write_whole(path: str, data: bytes) -> None:
    """`data` at `path`, whole or not at all: written beside it, then moved into its place."""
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
    """The renderer's picture, refused if it's of another size or kind."""
    if rgb.shape != (height, width, 3) or rgb.dtype.itemsize != 1:
        raise ValueError(f"the camera's picture is {rgb.dtype} {rgb.shape}, not bytes of ({height}, {width}, 3)")
    return rgb


def rgb8(width: int, height: int):
    """The converter (`Pictures`) of a camera whose pictures cross as the renderer draws them (height x width x 3 bytes
    of RGB, top row first: the B601's and the SO-101's, which their feed encodes on the robot's side,
    rtb/kits/zmq_feed.py), a picture of another size or kind refused."""
    return lambda rgb, views=None: (_held(rgb, width, height).tobytes(),)


def bgr8(width: int, height: int):
    """The converter (`Pictures`) of a ROS camera's pictures: the renderer's (height x width x 3 bytes of RGB, top row
    first) as `bgr8`'s bytes, and a picture of another size or kind refused."""
    return lambda rgb, views=None: (_held(rgb, width, height)[..., ::-1].tobytes(),)


@dataclass(frozen=True)
class Unmade:
    """No picture has reached a ring yet: the next makes it."""


@dataclass(frozen=True)
class Writing:
    """The ring made: each picture written into it."""

    ring: PictureRing


@dataclass(frozen=True)
class Closed:
    """Closed as the world closes: a picture the renderer finishes after is dropped."""


WriterPhase = Unmade | Writing | Closed
WRITER_NEXT: dict[type, frozenset[type]] = {Unmade: frozenset({Writing, Closed}), Writing: frozenset({Closed}),
                                            Closed: frozenset({Closed})}


class Pictures:
    """A camera's pictures into its ring, the world's side: called with each picture's time and RGB on the renderer's
    thread (the module's text), as the camera's `raw` (`pictures(t, rgb)`) or its `tap` (`pictures(t, rgb, views)`, the
    further cameras' by name). `convert(rgb, views)` gives the picture as the robot's cameras carry it, a buffer for
    each of `parts`. Each carries the instant it shows (`crossing`'s `shown`), so one whose drawing stalled and was
    done again seconds later still says when it was taken, not when it was ready. The ring is made at the first
    picture, after the lens the pictures are drawn through where it is given (`lens`, the module's text). `wrote` is a
    kit's own keep of a picture that reached the ring."""

    def __init__(self, crossing: Crossing, parts: Sequence[Part], convert, lens: dict | None = None):
        self.crossing, self.parts, self.convert, self.lens = crossing, tuple(parts), convert, lens
        self.phase: WriterPhase = Unmade()  # the module's text
        self.lock = threading.Lock()
        self.written = self.failed = 0
        self.error: str | None = None  # the first, by name
        self.last_t: float | None = None  # the newest picture written, its time
        self.convert_s = self.write_s = self.max_convert_s = self.max_write_s = 0.0

    def _to(self, new: WriterPhase) -> WriterPhase:
        if type(new) not in WRITER_NEXT[type(self.phase)]:
            raise _no_move("Pictures", self.phase, new)
        self.phase = new
        return new

    @property
    def takes_depth(self) -> bool:
        return self.parts[-1].name == "png16_mm"

    def require_depth(self) -> None:
        """Publish one atomic RGB-D sample. Advertise the layout before creating the ring."""
        primary = self.parts[0]
        self.parts += (depth_part(primary.width, primary.height),)
        self.lens = {**(self.lens or {}), "depth": "png16_mm"}

    def __call__(self, t: float, rgb, views=None, *, depth=None) -> None:
        with self.lock:  # the renderer's thread's alone, but for `close`
            phase = self.phase
            if isinstance(phase, Closed):  # a picture the renderer finishes as the world closes
                return
            try:
                if isinstance(phase, Unmade):
                    if self.lens is not None:  # whole before the ring, which a reader finds it by
                        _write_whole(lens_path(self.crossing.path), json.dumps(self.lens).encode("utf-8"))
                    phase = self._to(Writing(PictureRing(self.crossing, self.parts)))
                t0 = time.perf_counter()
                picture = self.convert(rgb, views)
                if self.takes_depth:
                    part = self.parts[-1]
                    if not depth or (depth["width"], depth["height"], depth["format"]) != (
                            part.width, part.height, part.name) or not depth["data"]:
                        raise ValueError("missing or incompatible aligned depth")
                    picture = (*picture, depth["data"].encode("ascii"))
                t1 = time.perf_counter()
                phase.ring.write(t, picture, self.crossing.shown(t))
                t2 = time.perf_counter()
            except Exception as e:  # on the renderer's thread: kept, never raised there
                self.failed += 1
                self.error = self.error or f"{type(e).__name__}: {e}"
                return
            self.last_t = t
            self.wrote(t, rgb)
        self.written += 1
        self.convert_s += t1 - t0
        self.write_s += t2 - t1
        self.max_convert_s = max(self.max_convert_s, t1 - t0)
        self.max_write_s = max(self.max_write_s, t2 - t1)

    def wrote(self, t: float, rgb) -> None:
        """Picture `rgb` of time `t` is in the ring: nothing more to keep of it, unless a kit says."""

    def report(self) -> dict:
        n = max(1, self.written)
        return {"written": self.written, "failed": self.failed, "error": self.error,
                "convert_ms": round(self.convert_s / n * 1e3, 3), "max_convert_ms": round(self.max_convert_s * 1e3, 3),
                "write_ms": round(self.write_s / n * 1e3, 3), "max_write_ms": round(self.max_write_s * 1e3, 3),
                "last_t": None if self.last_t is None else round(self.last_t, 3)}

    def close(self) -> None:
        """After a picture being written, if one is, so its write can't land on a file the world opens next under the
        ring's descriptor."""
        with self.lock:
            phase = self.phase
            self._to(Closed())
            if isinstance(phase, Writing):
                phase.ring.close()
