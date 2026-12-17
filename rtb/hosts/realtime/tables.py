"""The tables: the world's shared memory between its two processes, the physics
process (the `plant` side: MuJoCo and the kit's plant) and the devices process (the `devices` side, devices.py: the robot's
device calls answered from here). The robot's container never sees them.

A kit lays them out (`Layout`) from three kinds of entry, each 8-byte aligned in one memfd that the physics process makes and
seals against resizing (`Tables.create`) and the devices process opens (`Tables.open`):
- `Registers(name, size)`: a device's register file as plain bytes, a servo's control table. Each side writes its own items,
  never the other's: the plant the present values, the devices process what the robot's program writes. Each side has a
  generation counter (u32) per file, odd while it writes and even after. A side's copy of a span retries while the other
  side's counter is odd or changed, so no word is read half written, and no several that a side writes in one `group`; only
  a counter held at one odd value for `STUCK_S`, a writer that died mid-write, ends the retries with what it left. A writer
  the machine took off its CPU mid-write is waited for, so its reader is late (which the gate sees) and never reads half.
  The wait looks `_LOOKS` times (about 15 µs, longer than a group on another CPU takes to end: the physics' is 8 µs at
  the median) and then sleeps `NAP_S` between looks, about 52 µs at SCHED_FIFO and 100 µs in the fair class (its timer
  slack), so it assumes sparse groups, as the kits' are (one a step for each servo). A reader at SCHED_FIFO (the
  Burger's devices process) that woke on the CPU of the fair-class writer it waits for has preempted it, and only a
  sleep of more than nothing lets that writer back on: at SCHED_FIFO a `sleep(0)` returns at once, and a yield gives the
  CPU to no thread of a lower class, so it waited for the kernel to move the writer or the whole `STUCK_S`. In the fair
  class a `sleep(0)` sleeps the timer slack, which is why the fault never showed there.
  Both sides can be inside a group and reading at once (a servo's write checked against its limits, the physics sensing a
  step): there the devices side copies without waiting, so neither waits on the other, and may see half of the plant's group.
  `RegisterFile` is a file's `mem` for the code that already reads and writes a servo's bytes (rtb/kits/servobus.py's
  `Registers`): it takes an index or a slice, as a bytearray does.
- `Sample(name, fmt, writer)`: the newest value of a fixed struct, written by one side, under a seqlock (a u32 counter, odd
  while written). A reader copies and retries, `TRIES` times at the most, then takes the last whole copy it had.
- `Stream(name, size, writer)`: a ring of length-prefixed records from one side to the other, its head and tail u64. A writer
  with no room drops the record and counts it.

The counters rely on each item being written by one copy, and on `fence` (rtb/hosts/fence.py) between a record and its
counter: nothing on x86-64, whose stores and loads keep their program order, and a memory barrier on ARM64, which reorders
them. This module imports nothing of Linux at its top, so any host can read it.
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
TRIES = 8  # a sample's reader's copies at the most before it takes the last whole one it had
STUCK_S = 1.0  # a register file's reader waits this long on one odd generation before it takes its writer for dead
_LOOKS = 256  # ... looking this many times first (about 15 µs), with no sleep and no clock
NAP_S = 50e-6  # ... and then sleeping this long between looks (about 52 µs at SCHED_FIFO, 100 in the fair class), so a
#               writer it preempted gets its CPU back
_ALIGN = 8
_GENS = struct.Struct("<II")  # a register file's head: the plant's and the devices' generations
_SEQ = struct.Struct("<I")  # a sample's head (padded to 8)
_RING = struct.Struct("<QQQ")  # a stream's head: head, tail, records dropped
_LENGTH = struct.Struct("<I")  # a record's length, before it in the ring
# <linux/fcntl.h>'s numbers for a memfd's seals, the same on every Linux: not every build of Python's fcntl has them
# (uv's own CPython has none of them)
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
    """A register file's bytes as one side sees them: `file[i]` and `file[a:b]` read (a slice as bytes, copied whole
    against the other side's generation), `file[i] = v` and `file[a:b] = data` write, each a group of its own, or in the
    one `group()` makes of several."""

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
        """Writes made inside it are one group: this side's generation stays odd from the first to the end of the last, so the
        other side's copy of a span sees all of them or none. One inside a group is part of it (the model's rule that
        takes back a value it refused: servobus.py's `Registers.group`)."""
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
    """A `Sample`'s newest value: `write(*values)` on its writer's side, `read()` on the other."""

    def __init__(self, buffer: memoryview, at: int, entry: Sample, side: str):
        self._buffer, self._seq, self._at = buffer, memoryview(buffer)[at:at + 4].cast("I"), at + _ALIGN
        self._struct = struct.Struct(entry.fmt)
        self._writes, self.name = side == entry.writer, entry.name
        self._last = self._struct.unpack(bytes(self._struct.size))  # the last whole copy read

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
        seq = self._seq
        for _ in range(TRIES):
            n = seq[0]
            if n & 1:
                continue
            fence()
            got = self._struct.unpack_from(self._buffer, self._at)
            fence()
            if seq[0] == n:
                self._last = got
                break
        return self._last


class StreamRing:
    """A `Stream`: `put(record)` on its writer's side, False and counted (`dropped`) when the ring has no room for it;
    `take()` on the other, the oldest record or None."""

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
    """A memfd of `size` bytes of zeros (Linux), mapped, and sealed so that it never shrinks or grows and takes no other
    seal, with `more` seals besides (`F_SEAL_FUTURE_WRITE`): its descriptor and its mapping."""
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
    """A `Layout` over a buffer, as `side` sees it: `registers(name)`, `sample(name)`, `stream(name)`, one object per entry.
    `create` makes the world's memfd (Linux) and `open` maps the one it was handed; `fd` is it, None over a buffer of the
    caller's (a test's, or a body held with no devices process behind it)."""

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
        """Its memfd's descriptor, once the devices process has its own (the mapping keeps the memory)."""
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None


def seed_of(rng) -> dict:
    """A numpy generator as JSON, for a kit's `devices_config`: its bit generator's class, and its seed sequence's entropy and
    spawn key. `generator` rebuilds it in the devices process, a child the kit spawned, so it draws what the kit's would have."""
    import numpy as np

    seq = rng.bit_generator.seed_seq
    entropy = [int(x) for x in seq.entropy] if isinstance(seq.entropy, (list, tuple, np.ndarray)) else int(seq.entropy)
    return {"bit_generator": type(rng.bit_generator).__name__, "entropy": entropy, "spawn_key": [int(x) for x in seq.spawn_key]}


def generator(seed: dict):
    """The generator `seed_of` described."""
    import numpy as np

    return np.random.Generator(getattr(np.random, seed["bit_generator"])(
        np.random.SeedSequence(seed["entropy"], spawn_key=tuple(seed["spawn_key"]))))
