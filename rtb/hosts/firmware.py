"""A maker's microcontroller firmware, unmodified, as a native Linux program that the world starts and steps in lockstep
with the simulation, one tick (1 ms) at a time. This is the world's side; the C side is firmware/common/rtb_transport.h.

A memfd holds a header, a GO record (to the firmware) and a DONE record (from it), each beginning with a u32 sequence
number, and an eventfd each way wakes the other side. A tick:
1. The world writes GO's fields, stores its seq last and signals go. The firmware runs to its next boundary, writes DONE
   with the same seq last, signals done and blocks.
2. A DONE that is a WAIT (`Layout.turn_kind`) means the firmware must hear back from a bus: `on_wait` writes a RESUME
   into GO, which goes as the next turn.
3. A DONE with a status says the firmware ended itself, and the next tick finds it gone.

A program that misses DEADLINE_S is `hung`, and one that has exited is `crashed`: RTB's own failure, never scored. The
wall clock only ever ends a run, never changes one.
"""

from __future__ import annotations

import errno
import gzip
import hashlib
import os
import shutil
import struct
import subprocess
import tempfile
import time
import zlib
from collections.abc import Iterator
from dataclasses import dataclass
from enum import Enum, auto
from pathlib import Path
from typing import Callable

from . import x86
from .child import Starter
from .fence import fence

DEADLINE_S = 2.0  # wall seconds the world waits for a DONE, or for the program's exit after a status
SPIN_MAX_NS = 100_000  # the world's spin is the last tick's firmware time plus 20 %, at most this
STOP_SEQ = 0xFFFFFFFF  # GO's seq that ends a run cleanly (rtb_transport.h's RTB_TRANSPORT_STOP)
TAIL = 4000  # characters of the program's output in an error
_U32 = struct.Struct("<I")


class FirmwareFailure(RuntimeError):
    """RTB's own failure: `status` is "hung" or "crashed", and the run is invalid."""

    def __init__(self, status: str, detail: str):
        super().__init__(f"firmware {status}: {detail}")
        self.status = status


class NoIA32Emulation(OSError):
    """A 32-bit firmware program on a Linux kernel that runs none: its exec failed with ENOEXEC."""

    def __init__(self, binary: Path):
        super().__init__(errno.ENOEXEC, f"{binary} is a 32-bit x86 program and this Linux kernel will not run it: its "
                         "IA32 emulation is off. Boot the kernel with ia32_emulation=1, or run RTB on a host whose "
                         "kernel has it (see docs/architecture.md)")


def elf_class(path: Path) -> int | None:
    with open(path, "rb") as f:
        ident = f.read(5)
    return {1: 32, 2: 64}.get(ident[4]) if ident[:4] == b"\x7fELF" and len(ident) == 5 else None


@dataclass(frozen=True)
class Layout:
    """Where a robot's records sit in the region (byte offsets), what the world writes first, and how its program ends."""

    size: int  # the whole region
    go: int  # GO; its first u32 is its seq
    done: int  # DONE; its first u32 is its seq
    status: int  # DONE's status word (u32, 0 while running), from the region's start
    turn_kind: int  # DONE's kind word (u32, 0 = the tick's end, else a WAIT), from the region's start
    header: bytes  # at offset 0 before the program starts
    exit_stopped: int  # the program's exit code after a stop


class Record:
    """The world's mirror of one of a robot's C records: (name, C type, count) for each field, little-endian, by C's
    rules of alignment. Implicit padding is refused. `nested`: the records a field may be."""
    FORMATS = {"uint32_t": "I", "float": "f", "uint64_t": "Q", "uint8_t": "s", "char": "s"}
    SIZES = {"uint32_t": 4, "float": 4, "uint64_t": 8, "uint8_t": 1, "char": 1}

    def __init__(self, name: str, fields: list[tuple[str, str, int]], nested: dict[str, Record] | None = None):
        self.name, self.fields = name, fields
        self.offset: dict[str, int] = {}
        self.span: dict[str, tuple[int, int]] = {}  # each field's bytes: (offset, size)
        fmt, at = "<", 0
        for fname, ctype, count in fields:
            sub = (nested or {}).get(ctype)
            size = sub.size if sub else self.SIZES[ctype]
            align = 4 if sub else size
            if at % align:
                raise ValueError(f"{name}.{fname} would need padding")
            self.offset[fname] = at
            self.span[fname] = (at, size * count)
            if sub:
                fmt += sub.fmt[1:] * count
            elif self.FORMATS[ctype] == "s":
                fmt += f"{count}s"
            else:
                fmt += self.FORMATS[ctype] * count
            at += size * count
        self.size, self.fmt = at, fmt
        self.struct = struct.Struct(fmt)
        if self.struct.size != at:
            raise ValueError(f"{name}: format {fmt} is {self.struct.size} bytes, the fields {at}")


class Woke(Enum):
    DONE = auto()
    EXIT = auto()
    TIMEOUT = auto()


class _Exchange:
    """The region and the eventfds a program shares with the world, and what the world waits on: the done eventfd, and
    the program's end."""

    def __init__(self, size: int):
        import mmap

        self.fd = os.memfd_create("rtb-firmware")
        os.ftruncate(self.fd, size)
        self.mm = mmap.mmap(self.fd, size)
        self.region = memoryview(self.mm)
        self.go_fd, self.done_fd = os.eventfd(0), os.eventfd(0)
        self.pidfd: int | None = None

    def popen(self, argv: list[str], **kw) -> subprocess.Popen:
        import select

        fds = (self.fd, self.go_fd, self.done_fd)
        argv = [*argv, "--exchange-fd", str(self.fd), "--go-fd", str(self.go_fd), "--done-fd", str(self.done_fd)]
        proc = Starter.of_this_process().popen(argv, pass_fds=fds, **kw)
        self.pidfd = os.pidfd_open(proc.pid)
        self.poll = select.poll()
        self.poll.register(self.done_fd, select.POLLIN)
        self.poll.register(self.pidfd, select.POLLIN)
        return proc

    def signal_go(self) -> None:
        os.eventfd_write(self.go_fd, 1)

    def wait(self, timeout_s: float) -> Woke:
        events = dict(self.poll.poll(max(0, int(timeout_s * 1000) + 1)))
        if self.done_fd in events:
            os.eventfd_read(self.done_fd)
            return Woke.DONE
        return Woke.EXIT if events else Woke.TIMEOUT

    def close(self) -> None:
        self.region.release()
        self.mm.close()
        for fd in (self.fd, self.go_fd, self.done_fd, self.pidfd):
            if fd is not None:
                os.close(fd)


class Firmware:
    """One firmware program, running from here to its `stop` or its end. The caller writes GO's fields into `region`,
    calls `tick`, and reads DONE from `region`. `n` is the tick, `seq` the turns exchanged."""

    def __init__(self, binary: Path, layout: Layout):
        if not Path(binary).is_file():
            raise FileNotFoundError(f"no firmware program at {binary}")
        self.binary, self.layout = Path(binary), layout
        # QEMU orders none of an x86 program's stores: its DONE is read only after its wake-up, never spun on
        self.emulated = not x86.native()
        self.ex = _Exchange(layout.size)
        self.region = self.ex.region
        self.region[:len(layout.header)] = layout.header
        self.n = 0
        self.seq = 0
        self.status = 0
        self.fw_ns = SPIN_MAX_NS  # the last tick's firmware time (signal to DONE seen)
        self.blocked = 0  # turns the spin did not catch
        self.waits = 0  # WAITs answered
        self.wall_ns = 0  # wall time from each GO to its DONE seen
        fd, log_path = tempfile.mkstemp(prefix="rtb-firmware-", suffix=".log")
        self.log_path = Path(log_path)
        with open(fd, "ab") as log:
            try:
                self.proc = self.ex.popen(x86.command(self.binary), stdin=subprocess.DEVNULL, stdout=log,
                                          stderr=subprocess.STDOUT)
            except OSError as e:
                if e.errno == errno.ENOEXEC and elf_class(self.binary) == 32 and x86.native():
                    raise NoIA32Emulation(self.binary) from e
                raise

    def tick(self, on_wait: Callable[[], None]) -> None:
        """GO is in the region: publishes it, and waits for DONE. `on_wait` answers each WAIT on the way."""
        self._turn()
        while self.status == 0 and _U32.unpack_from(self.region, self.layout.turn_kind)[0]:
            on_wait()
            self.waits += 1
            self._turn()
        self.n += 1

    def _turn(self) -> None:
        """One GO published and its DONE waited for."""
        seq, t0 = self.seq + 1, time.perf_counter_ns()
        fence()  # GO's fields before its seq (rtb_transport.h's release store)
        _U32.pack_into(self.region, self.layout.go, seq)
        self.ex.signal_go()
        if self.emulated or not self._spin(seq, t0):
            self._block(seq, t0)
        fence()  # DONE's seq before its fields (the program's release store)
        self.fw_ns = time.perf_counter_ns() - t0
        self.wall_ns += self.fw_ns
        self.seq = seq
        self.status = _U32.unpack_from(self.region, self.layout.status)[0]

    def _spin(self, seq: int, t0: int) -> bool:
        """Whether DONE came within the last tick's time plus 20 %."""
        region, done, unpack, clock = self.region, self.layout.done, _U32.unpack_from, time.perf_counter_ns
        end = t0 + min(self.fw_ns + self.fw_ns // 5, SPIN_MAX_NS)
        while unpack(region, done)[0] != seq:
            if clock() > end:
                return False
        return True

    def _block(self, seq: int, t0: int) -> None:
        """Waits for the turn's wake-up, and only then looks at DONE's seq: the eventfd's lock in the kernel orders an
        emulated program's writes before it. A wake-up can be one the spin left behind, so the seq decides."""
        self.blocked += 1
        deadline = t0 / 1e9 + DEADLINE_S
        while True:
            left = deadline - time.perf_counter_ns() / 1e9
            why = self.ex.wait(left) if left > 0 else Woke.TIMEOUT
            if _U32.unpack_from(self.region, self.layout.done)[0] == seq:
                if why is Woke.EXIT:  # it wrote this turn's DONE, woke the world and ended, its wake-up not yet read
                    self.ex.wait(0)
                return
            if why is Woke.EXIT:
                self._fail("crashed", f"the process exited ({self.proc.wait()}) during tick {self.n}")
            if why is Woke.TIMEOUT:
                self._fail("hung", f"no DONE for tick {self.n} within {DEADLINE_S:.0f} s")

    def _fail(self, status: str, why: str) -> None:
        self.kill()
        raise FirmwareFailure(status, f"{self.binary.name}: {why}\n{self.output()[-TAIL:]}")

    def stop(self) -> None:
        """Ends the run cleanly: a running program must exit with exit_stopped in time."""
        code = self.proc.poll()
        if code is not None:
            self._fail("crashed", f"the process had already exited ({code}) when the run stopped")
        _U32.pack_into(self.region, self.layout.go, STOP_SEQ)
        self.ex.signal_go()
        try:
            code = self.proc.wait(timeout=DEADLINE_S)
        except subprocess.TimeoutExpired:
            self._fail("hung", f"the process did not stop within {DEADLINE_S:.0f} s")
        if code != self.layout.exit_stopped:
            self._fail("crashed", f"the process exited {code} when stopped")

    def kill(self) -> None:
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait()

    def output(self) -> str:
        return self.log_path.read_text(encoding="utf-8", errors="replace")

    def close(self) -> None:
        self.kill()
        self.ex.close()
        self.log_path.unlink(missing_ok=True)


class TickLog:
    """What crossed the hardware line, a record a tick: its number, then `name=value` for each field that changed since
    the last. Saved as gzip with no name or time in its header, so equal runs give equal files; `sha16` is the text's.
    Each record is compressed as it is written: gzip's own file would save up 128 kB and stall a tick."""

    def __init__(self):
        self.last: dict[str, str] = {}
        self.h = hashlib.sha256()
        self.z = zlib.compressobj(9, zlib.DEFLATED, 16 + zlib.MAX_WBITS)  # gzip's format
        self.file = tempfile.TemporaryFile(prefix="rtb-ticks-")

    def write(self, n: int, fields: dict[str, str]) -> None:
        changed = [f"{k}={v}" for k, v in fields.items() if self.last.get(k) != v]
        self.last.update(fields)
        line = (" ".join((str(n), *changed)) + "\n").encode()
        self.h.update(line)
        self.file.write(self.z.compress(line))

    @property
    def sha16(self) -> str:
        return self.h.hexdigest()[:16]

    def save(self, path: Path) -> None:
        """What is written so far; more may be written after."""
        self.file.seek(0)
        with open(path, "wb") as f:
            shutil.copyfileobj(self.file, f)  # leaves the file at its end
            f.write(self.z.copy().flush())

    def close(self) -> None:
        self.file.close()

    @staticmethod
    def read(path: Path) -> Iterator[tuple[int, dict[str, str]]]:
        """(tick, every field as it stood at that tick), record by record."""
        state: dict[str, str] = {}
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                n, *fields = line.split()
                for field in fields:
                    k, _, v = field.partition("=")
                    state[k] = v
                yield int(n), dict(state)
