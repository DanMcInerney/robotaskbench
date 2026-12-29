"""The tables: the memory shared by the world's two processes, the physics process (the `plant` side) and the devices
process (the `devices` side), which answers the robot's device calls from it. A kit lays them out (`Layout`) in one
memfd:
- `Registers`: a device's register file as plain bytes. Each side writes only its own items and has a generation
  counter, odd while it writes, by which the other never reads half of a `group`.
- `Sample`: the newest value of a fixed struct, written by one side under a seqlock.
- `Stream`: a ring of records from one side to the other. A writer with no room drops the record and counts it.

A reader waits for a writer in the middle of a write, looking and then sleeping: at SCHED_FIFO it may have preempted the
fair-class writer, and only a real sleep gives the CPU back. ARM64 reorders stores and loads, so each counter needs a
`fence`. This must import on any host, so nothing of Linux is imported at its top.
"""

from __future__ import annotations

import mmap
import os
import struct
import time
from contextlib import contextmanager
from dataclasses import dataclass

from ..fence import fence

PLANT, DEVICES = "plant", "devices"  # the two sides
TRIES = 8  # a sample's reader's copies, at most, before it takes the last whole one it had
STUCK_S = 1.0  # a reader waits this long on one odd generation before it takes its writer for dead
_LOOKS = 256  # the looks before the first sleep, about 15 µs: longer than a group on another CPU takes (measured: 8 µs)
NAP_S = 50e-6
_ALIGN = 8
_GENS = struct.Struct("<II")  # a register file's head: the plant's and the devices' generations
_SEQ = struct.Struct("<I")  # a sample's head (padded to 8)
_RING = struct.Struct("<QQQ")  # a stream's head: head, tail, records dropped
_LENGTH = struct.Struct("<I")  # a record's length, before it in the ring
# <linux/fcntl.h>'s: not every build of Python's fcntl has them (uv's has none)
F_ADD_SEALS = 1033
F_SEAL_SEAL, F_SEAL_SHRINK, F_SEAL_GROW, F_SEAL_FUTURE_WRITE = 0x1, 0x2, 0x4, 0x10


@dataclass(frozen=True)
class Registers:
    name: str
    size: int  # bytes


@dataclass(frozen=True)
class Sample:
    name: str
    fmt: str  # a struct format, little-endian
    writer: str  # PLANT or DEVICES


@dataclass(frozen=True)
class Stream:
    name: str
    size: int  # the ring's bytes, records' lengths included
    writer: str  # PLANT or DEVICES


Entry = Registers | Sample | Stream
_KINDS = {k.__name__: k for k in (Registers, Sample, Stream)}


def _aligned(n: int) -> int:
    return (n + _ALIGN - 1) // _ALIGN * _ALIGN


def _bytes(entry: Entry) -> int:
    if isinstance(entry, Registers):
        return _GENS.size + _aligned(entry.size)
    if isinstance(entry, Sample):
        return _ALIGN + _aligned(struct.calcsize(entry.fmt))
    return _RING.size + _aligned(entry.size)


class Layout:
    """A kit's tables, in order: each entry's place (`offset`) and the whole size, the same on both sides."""

    def __init__(self, *entries: Entry):
        self.entries = entries
        self.offset: dict[str, int] = {}
        at = 0
        for entry in entries:
            if entry.name in self.offset:
                raise ValueError(f"two entries named {entry.name!r}")
            if not isinstance(entry, Registers) and entry.writer not in (PLANT, DEVICES):
                raise ValueError(f"{entry.name}: a writer is {PLANT!r} or {DEVICES!r}, not {entry.writer!r}")
            self.offset[entry.name] = at
            at += _bytes(entry)
        self.size = max(at, _ALIGN)
        self._by_name = {e.name: e for e in entries}

    def __getitem__(self, name: str) -> Entry:
        return self._by_name[name]

    def to_json(self) -> list[dict]:
        return [{"kind": type(e).__name__, **e.__dict__} for e in self.entries]

    @classmethod
    def from_json(cls, rows: list[dict]) -> Layout:
        return cls(*(_KINDS[r["kind"]](**{k: v for k, v in r.items() if k != "kind"}) for r in rows))


class RegisterFile:
    """A register file's bytes as one side sees them, indexed and sliced as a bytearray, a slice copied whole."""

    def __init__(self, view: memoryview, gens: memoryview, mine: int):
        self._mem, self._gens, self._mine, self._theirs = view, gens, mine, 1 - mine

    def __len__(self) -> int:
        return len(self._mem)

    def __getitem__(self, key):
        if isinstance(key, int):  # one byte: never torn
            return self._mem[key]
        gens, theirs = self._gens, self._theirs
        looks, held, since = 0, None, 0.0
        while True:
            g = gens[theirs]
            if not g & 1:
                fence()
                got = bytes(self._mem[key])
                fence()
                if gens[theirs] == g:
                    return got
            elif self._mine and gens[1] & 1:  # both sides inside a group, each reading: one must not wait for the other, and
                return bytes(self._mem[key])  # it is the devices side, whose answers the robot's clock is waiting on
            elif g != held:
                held, looks, since = g, 0, time.monotonic()
            else:
                looks += 1
                if looks >= _LOOKS:
                    if time.monotonic() - since > STUCK_S:  # its writer stopped mid-write: it has died, and what it left is all
                        return bytes(self._mem[key])
                    time.sleep(NAP_S)  # the writer may want this CPU: a real sleep, which gives it up even from SCHED_FIFO

    def __setitem__(self, key, value) -> None:
        with self.group():
            self._mem[key] = value

    @contextmanager
    def group(self):
        """Writes made inside it are one group, of which the other side sees all or none. One inside another is part of
        it."""
        gens, mine = self._gens, self._mine
        g = gens[mine]
        if g & 1:
            yield
            return
        gens[mine] = (g + 1) & 0xFFFFFFFF
        fence()
        try:
            yield
        finally:
            fence()
            gens[mine] = (g + 2) & 0xFFFFFFFF


class SampleValue:
    def __init__(self, buffer: memoryview, at: int, entry: Sample, side: str):
        self._buffer, self._seq, self._at = buffer, memoryview(buffer)[at:at + 4].cast("I"), at + _ALIGN
        self._struct = struct.Struct(entry.fmt)
        self._writes, self.name = side == entry.writer, entry.name
        self._last: tuple | None = None  # the last whole copy read

    def write(self, *values) -> None:
        if not self._writes:
            raise PermissionError(f"{self.name} is written by the other side")
        seq = self._seq
        n = seq[0]
        seq[0] = (n + 1) & 0xFFFFFFFF
        fence()
        self._struct.pack_into(self._buffer, self._at, *values)
        fence()
        seq[0] = (n + 2) & 0xFFFFFFFF

    def read(self) -> tuple:
        seq, since = self._seq, 0.0
        while True:
            for _ in range(TRIES):
                n = seq[0]
                if n & 1:
                    continue
                fence()
                got = self._struct.unpack_from(self._buffer, self._at)
                fence()
                if seq[0] == n:
                    self._last = got
                    return got
            if self._last is not None:
                return self._last
            since = since or time.monotonic()
            if time.monotonic() - since > STUCK_S:
                raise RuntimeError(f"{self.name}: its writer stopped in the middle of its first value")
            time.sleep(NAP_S)


class StreamRing:
    """A `Stream`: `put` is False when the ring has no room for the record, and `take` the oldest record or None."""

    def __init__(self, buffer: memoryview, at: int, entry: Stream, side: str):
        self._head = memoryview(buffer)[at:at + _RING.size].cast("Q")  # head, tail, dropped
        self._ring = memoryview(buffer)[at + _RING.size:at + _RING.size + entry.size]
        self._size, self._writes, self.name = entry.size, side == entry.writer, entry.name

    @property
    def dropped(self) -> int:
        return self._head[2]

    def put(self, record: bytes) -> bool:
        if not self._writes:
            raise PermissionError(f"{self.name} is written by the other side")
        head, tail = self._head[0], self._head[1]
        need = _LENGTH.size + len(record)
        if need > self._size - (head - tail):
            self._head[2] += 1
            return False
        fence()  # the reader is done with the room the tail gave back
        self._copy_in(head, _LENGTH.pack(len(record)))
        self._copy_in(head + _LENGTH.size, record)
        fence()
        self._head[0] = head + need
        return True

    def take(self) -> bytes | None:
        if self._writes:
            raise PermissionError(f"{self.name} is read by the other side")
        head, tail = self._head[0], self._head[1]
        if tail == head:
            return None
        fence()
        n = _LENGTH.unpack(self._copy_out(tail, _LENGTH.size))[0]
        record = self._copy_out(tail + _LENGTH.size, n)
        fence()  # the record is copied out before the writer may have its room
        self._head[1] = tail + _LENGTH.size + n
        return record

    def _copy_in(self, at: int, data: bytes) -> None:
        i = at % self._size
        first = min(len(data), self._size - i)
        self._ring[i:i + first] = data[:first]
        self._ring[:len(data) - first] = data[first:]

    def _copy_out(self, at: int, n: int) -> bytes:
        i = at % self._size
        first = min(n, self._size - i)
        return bytes(self._ring[i:i + first]) + bytes(self._ring[:n - first])


def sealed_memfd(name: str, size: int, *more: int) -> tuple[int, mmap.mmap]:
    """A memfd of `size` zeros, mapped and sealed so that it never shrinks or grows, with `more` seals besides."""
    import fcntl  # Linux's: the module imports on any host

    fd = os.memfd_create(name, os.MFD_ALLOW_SEALING | os.MFD_CLOEXEC)
    os.ftruncate(fd, size)
    mapped = mmap.mmap(fd, size)
    mapped[:size] = bytes(size)  # its pages are there from now on
    seals = F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL
    for seal in more:
        seals |= seal
    fcntl.fcntl(fd, F_ADD_SEALS, seals)
    return fd, mapped


class Tables:
    """A `Layout` over a buffer, as `side` sees it. `create` makes the world's memfd (Linux) and `open` maps the one it
    was handed. `fd` is None over a buffer of the caller's, for a body with no devices process."""

    def __init__(self, layout: Layout, buffer, side: str, fd: int | None = None):
        if side not in (PLANT, DEVICES):
            raise ValueError(f"a side is {PLANT!r} or {DEVICES!r}, not {side!r}")
        if len(buffer) != layout.size:
            raise ValueError(f"a buffer of {len(buffer)} bytes for tables of {layout.size}")
        self.layout, self.side, self.fd = layout, side, fd
        self._buffer = buffer
        self._view = memoryview(buffer)
        self._made: dict[str, object] = {}

    @classmethod
    def create(cls, layout: Layout, side: str = PLANT) -> Tables:
        fd, mapped = sealed_memfd("rtb-tables", layout.size)
        return cls(layout, mapped, side, fd)

    @classmethod
    def open(cls, layout: Layout, fd: int, side: str = DEVICES) -> Tables:
        size = os.fstat(fd).st_size
        if size != layout.size:
            raise ValueError(f"tables of {size} bytes where the layout has {layout.size}")
        return cls(layout, mmap.mmap(fd, size), side, fd)

    def _entry(self, name: str, kind: type):
        entry = self.layout[name]
        if not isinstance(entry, kind):
            raise TypeError(f"{name} is a {type(entry).__name__}, not a {kind.__name__}")
        return entry, self.layout.offset[name]

    def registers(self, name: str) -> RegisterFile:
        if name not in self._made:
            entry, at = self._entry(name, Registers)
            gens = self._view[at:at + _GENS.size].cast("I")
            body = self._view[at + _GENS.size:at + _GENS.size + entry.size]
            self._made[name] = RegisterFile(body, gens, 0 if self.side == PLANT else 1)
        return self._made[name]

    def sample(self, name: str) -> SampleValue:
        if name not in self._made:
            entry, at = self._entry(name, Sample)
            self._made[name] = SampleValue(self._view, at, entry, self.side)
        return self._made[name]

    def stream(self, name: str) -> StreamRing:
        if name not in self._made:
            entry, at = self._entry(name, Stream)
            self._made[name] = StreamRing(self._view, at, entry, self.side)
        return self._made[name]

    def close(self) -> None:
        """Closes the memfd's descriptor, once the devices process has its own: the mapping keeps the memory."""
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None


def seed_of(rng) -> dict:
    """A numpy generator as JSON, which `generator` rebuilds in the devices process, to draw the same."""
    import numpy as np

    seq = rng.bit_generator.seed_seq
    entropy = [int(x) for x in seq.entropy] if isinstance(seq.entropy, (list, tuple, np.ndarray)) else int(seq.entropy)
    return {"bit_generator": type(rng.bit_generator).__name__, "entropy": entropy, "spawn_key": [int(x) for x in seq.spawn_key]}


def generator(seed: dict):
    import numpy as np

    return np.random.Generator(getattr(np.random, seed["bit_generator"])(
        np.random.SeedSequence(seed["entropy"], spawn_key=tuple(seed["spawn_key"]))))
