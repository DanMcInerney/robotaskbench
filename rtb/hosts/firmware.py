"""Firmware built for the PC: a maker's microcontroller firmware, unmodified, as a native program the world starts as
its child and steps in lockstep with the simulation, one tick at a time. RTB's board layer sits below the maker's code in the program
(firmware/<robot>/); this module is the world's side, the same for every such robot. The robot's own records (what
GO and DONE hold, the persist area) are in its kit (rtb/robots/crazyflie/firmware.py for the Crazyflie).

**The exchange.** One shared region and two wake-ups, created by the world before it starts the program. The C side
of this, which knows no robot's records, is firmware/common/rtb_transport.h, which every firmware program links as it
is (the Crazyflie's now, the OpenCR's next); this module mirrors it, and nothing else:
- Linux: a memfd holding the region and two eventfds, inherited: `PROGRAM --exchange-fd M --go-fd G --done-fd D ...`;
- Windows: a file mapping and two auto-reset events in the session's `Local\\` namespace, named by this process, a
  counter and random bits, and created fresh (an existing name is an error), so parallel episodes never share one:
  `PROGRAM --exchange NAME ...`, the events being NAME.go and NAME.done.
The region holds a header the world writes before each power-on, a GO record (world to firmware) and a DONE record
(firmware to world), each beginning with a u32 sequence number, and whatever else the robot keeps there (a persist
area). A robot's `Layout` says where each sits and how its program's exit codes read: the robot's records header
(the Crazyflie's bsp/exchange.h) is its contract, mirrored in its kit with `Record`s (a C struct's fields as a struct
format, with their offsets).

**A tick n** (n ms since this power-on, for the Crazyflie). The world writes GO(n)'s fields into the region, then
`tick` stores GO's seq = n + 1 last and signals go. The firmware, blocked at its tick boundary, reads GO(n), runs to its
next boundary, writes DONE(n) with seq = n + 1 last, signals done and blocks at once. The world spins on DONE's seq for
up to the last tick's firmware time plus 20 %, at most 100 µs, then blocks on done. So a tick pays one wake of the
firmware, and the world's spin burns at most about one firmware tick of CPU (§3). An emulated program's DONE is never
spun on: it is read only after the program's done wake-up (`_signalled`).

**Turns**. A robot whose firmware writes to a bus it must hear
back from inside a tick says where DONE's kind word sits (`Layout.turn_kind`). A DONE whose kind is not 0 is then a
WAIT, not the tick's end: `tick`'s `on_wait` reads it and writes a RESUME into GO, which goes as the next turn, until a
DONE of kind 0 ends the tick. The sequence numbers count turns since power-on (`seq`), so with no `turn_kind` (the
Crazyflie) GO's seq is n + 1, as above.

**Two at once.** `tick` is `publish` (GO out, the program running) then `collect` (DONE waited for). A world with two
firmwares publishes both before it collects either, so both programs run at once and the world waits for the slower;
it collects them in a fixed order, so what it reads never depends on which finished first (rtb/mujoco/plant.py's
`step`, two Crazyflies in a match).

**Waiting busy.** An emulated program's turn takes about 0.3 to 0.45 ms of the world's 1 ms (QEMU on the DGX Spark), so
a world that sleeps on its wake-up sleeps half of each ms; Linux then counts the world's thread as half-busy, runs it on
the slower cores of a big-little machine and wakes it late, and a match of two Crazyflies on the wall's clock fell
behind real time. With `busy_wait` (the Crazyflie's kit sets it when it is paced
to the wall's clock) the world looks for the wake-up without sleeping, yielding the core at each look, then reads it
as before: the order of what it reads is the same, and only the wall time changes.

**The guard.** Simulated time moves only when the firmware reaches its boundary, so a task spinning without reading the
clock, or a firmware stuck before its scheduler, would leave the world waiting for ever. The world waits on DONE with a
wall deadline of `DEADLINE_S` and watches the process (a pidfd on Linux, the process handle on Windows):
- `hung`: the deadline passed;
- `crashed`: the process exited without a status (any exit but the status's own after a DONE carrying it).
Either ends the process and raises `FirmwareFailure`: an RTB-side failure, never scored and never cached (decision 1).

**Ending with a status.** A DONE whose status word is not 0 says the firmware ended itself (the Crazyflie: an assert, a
watchdog, a reset, the bootloader), and the program exits with the layout's `exit_base` + status. `finish` waits for
that exit, before anything else: a tick, a stop or a power-on of a program whose status it has not accounted for
raises, naming the call (`Firmware`'s power);
`start` powers the firmware on again: the header with `boots` + 1, both sequence numbers cleared, and the rest of the
region (the persist area: an EEPROM, a RAM section a reset leaves, a radio chip that keeps running) as the last boot
left it, as an MCU reset leaves them.

**The tick log** (`TickLog`): what crossed the hardware line each tick, one record a tick with only the fields that
changed, compressed as it is written (gzip, in a temporary file, so a run's length costs no memory). A robot's kit
names the fields. One that logs GO whole, the firmware's input (the Crazyflie's), can run its firmware again on any
platform without the physics (§5).

**Stopping.** `stop` ends a run cleanly: GO's seq = `STOP_SEQ` in place of the next GO, and go; the program exits at
once with the layout's `exit_stopped`, inside the deadline, or the run is `crashed` or `hung` as above. A process
that had already exited when the run stops, with no status that `finish` accounted for, is `crashed` too. `close` ends
the process where it is (after a failure) and releases the exchange.

**Ending with its world.** A program never outlives the world's process, however that ends (it returns with the
firmware never stopped, or is killed): a program left behind would sleep on its exchange for good, as nothing else
holds the wake-up it waits on. Windows: every program is in one job that ends them when its last handle, the world's,
closes (`_job_assign`). Linux: each program asks the kernel for SIGKILL at its parent's death before it execs
(rtb/hosts/child.py's `Starter`).

Determinism: the world's wall clock only ever ends a run (the guard), never changes one.
"""

from __future__ import annotations

import errno
import gzip
import hashlib
import itertools
import os
import secrets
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

from ..moves import refused
from . import machine, x86
from .child import Starter
from .fence import fence

DEADLINE_S = 2.0  # wall seconds the world waits for a DONE, or for the program's exit after a status (§3)
SPIN_MAX_NS = 100_000  # the world's spin is the last tick's firmware time plus 20 %, at most this
STOP_SEQ = 0xFFFFFFFF  # GO's seq that ends a run cleanly (rtb_transport.h's RTB_TRANSPORT_STOP)
TAIL = 4000  # characters of the program's output in an error
_U32 = struct.Struct("<I")


class FirmwareFailure(RuntimeError):
    """RTB-side failure of a firmware process: `status` is "hung" or "crashed". The run is invalid."""

    def __init__(self, status: str, detail: str):
        super().__init__(f"firmware {status}: {detail}")
        self.status = status


class NoIA32Emulation(OSError):
    """The host kernel rejected the 32-bit firmware executable with ENOEXEC."""

    def __init__(self, binary: Path):
        super().__init__(errno.ENOEXEC, f"{binary} is a 32-bit x86 program and this Linux kernel will not run it: its "
                         "IA32 emulation is off. Boot the kernel with ia32_emulation=1, or run RTB on a host whose "
                         "kernel has it (see docs/architecture.md)")


def elf_class(path: Path) -> int | None:
    """32 or 64 for an ELF file (its EI_CLASS), else None"""
    with open(path, "rb") as f:
        ident = f.read(5)
    return {1: 32, 2: 64}.get(ident[4]) if ident[:4] == b"\x7fELF" and len(ident) == 5 else None


@dataclass(frozen=True)
class Layout:
    """Where a robot's records sit in the region (byte offsets), its header, and its program's exit codes."""
    size: int  # the whole region
    go: int  # GO; its first u32 is its seq
    done: int  # DONE; its first u32 is its seq
    status: int  # DONE's status word (u32, 0 while running), from the region's start
    header: Callable[[int], bytes]  # what the world writes at offset 0 before power-on number `boots` (1, 2, ...)
    exit_base: int  # a program that ends with status s exits with exit_base + s
    exit_stopped: int  # the program's exit code after a stop
    turn_kind: int | None = None  # DONE's kind word (u32, 0 = the tick's end, else a WAIT), from the region's start


class Record:
    """The world's mirror of one of a robot's C records (its exchange header's structs): (name, C type, count) for
    each field, little-endian, each field's offset by the C rules (natural alignment; a record with implicit padding
    is refused, so the header must spell its padding out). `nested` names the records a field may have as its type.
    tests/c_header.py checks a mirror against its header, field by field and offset by offset."""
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


# ---------------------------------------------------------------- the transport, per platform


class Woke(Enum):
    """What a wait on the exchange woke for: done signalled, the process's exit, or the time up."""

    DONE = auto()
    EXIT = auto()
    TIMEOUT = auto()


class _LinuxExchange:
    def __init__(self, size: int):
        import mmap

        self.fd = os.memfd_create("rtb-firmware")
        os.ftruncate(self.fd, size)
        self.mm = mmap.mmap(self.fd, size)
        self.region = memoryview(self.mm)
        self.go_fd, self.done_fd = os.eventfd(0), os.eventfd(0)

    def argv(self) -> list[str]:
        return ["--exchange-fd", str(self.fd), "--go-fd", str(self.go_fd), "--done-fd", str(self.done_fd)]

    def popen(self, argv: list[str], **kw) -> subprocess.Popen:
        return Starter.of_this_process().popen(argv, pass_fds=(self.fd, self.go_fd, self.done_fd), **kw)

    def watch(self, proc: subprocess.Popen) -> None:
        import select

        self.pidfd = os.pidfd_open(proc.pid)
        self.poll = select.poll()
        self.poll.register(self.done_fd, select.POLLIN)
        self.poll.register(self.pidfd, select.POLLIN)

    def unwatch(self) -> None:
        if getattr(self, "pidfd", None) is not None:
            os.close(self.pidfd)
            self.pidfd = None

    def signal_go(self) -> None:
        os.eventfd_write(self.go_fd, 1)

    def wait(self, timeout_s: float) -> Woke:
        """Blocks until done is signalled, the process exits or the time is up."""
        events = dict(self.poll.poll(max(0, int(timeout_s * 1000) + 1)))
        if self.done_fd in events:
            os.eventfd_read(self.done_fd)
            return Woke.DONE
        if self.pidfd in events:
            return Woke.EXIT
        return Woke.TIMEOUT

    def busy_wait(self, deadline_s: float) -> None:
        """Returns once done is signalled or the process exits (neither read: `wait` reads it), or at the deadline
        (`time.perf_counter` seconds), without sleeping: each look yields the core to anything else ready on it."""
        poll, clock = self.poll.poll, time.perf_counter
        while not poll(0) and clock() < deadline_s:
            os.sched_yield()

    def close(self) -> None:
        self.unwatch()
        self.region.release()
        self.mm.close()
        for fd in (self.fd, self.go_fd, self.done_fd):
            os.close(fd)


class _WindowsExchange:
    _count = itertools.count()

    def __init__(self, size: int):
        import ctypes
        from ctypes import wintypes

        self.ctypes = ctypes
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.CreateFileMappingW.restype = wintypes.HANDLE
        k.CreateFileMappingW.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD,
                                         wintypes.DWORD, wintypes.LPCWSTR]
        k.MapViewOfFile.restype = ctypes.c_void_p
        k.MapViewOfFile.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, ctypes.c_size_t]
        k.UnmapViewOfFile.argtypes = [ctypes.c_void_p]
        k.CreateEventW.restype = wintypes.HANDLE
        k.CreateEventW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.BOOL, wintypes.LPCWSTR]
        k.SetEvent.argtypes = [wintypes.HANDLE]
        k.OpenProcess.restype = wintypes.HANDLE
        k.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        k.WaitForMultipleObjects.restype = wintypes.DWORD
        k.WaitForMultipleObjects.argtypes = [wintypes.DWORD, ctypes.c_void_p, wintypes.BOOL, wintypes.DWORD]
        k.CloseHandle.argtypes = [wintypes.HANDLE]
        self.k = k
        self.name = f"Local\\rtb-fw-{os.getpid()}-{next(self._count)}-{secrets.token_hex(4)}"
        self.mapping = self._fresh(k.CreateFileMappingW(wintypes.HANDLE(-1), None, 0x04, 0, size, self.name),
                                   self.name)  # PAGE_READWRITE, backed by the paging file
        self.view = k.MapViewOfFile(self.mapping, 0xF001F, 0, 0, size)  # FILE_MAP_ALL_ACCESS
        if not self.view:
            raise OSError(f"MapViewOfFile {self.name} failed (error {ctypes.get_last_error()})")
        self.region = memoryview((ctypes.c_char * size).from_address(self.view)).cast("B")
        self.go = self._fresh(k.CreateEventW(None, False, False, self.name + ".go"), self.name + ".go")
        self.done = self._fresh(k.CreateEventW(None, False, False, self.name + ".done"), self.name + ".done")
        self.proc = None

    def _fresh(self, handle, name: str):
        err = self.ctypes.get_last_error()
        if not handle:
            raise OSError(f"creating {name} failed (error {err})")
        if err == 183:  # ERROR_ALREADY_EXISTS: another exchange holds the name
            self.k.CloseHandle(handle)
            raise OSError(f"{name} already exists")
        return handle

    def argv(self) -> list[str]:
        return ["--exchange", self.name]

    def popen(self, argv: list[str], **kw) -> subprocess.Popen:
        return subprocess.Popen(argv, **kw)  # `watch` puts it in the world's job

    def watch(self, proc: subprocess.Popen) -> None:
        # SYNCHRONIZE | PROCESS_SET_QUOTA | PROCESS_TERMINATE: wait on it and put it in the world's job
        self.proc = self.k.OpenProcess(0x00100000 | 0x0100 | 0x0001, False, proc.pid)
        if not self.proc:
            raise OSError(f"OpenProcess {proc.pid} failed (error {self.ctypes.get_last_error()})")
        _job_assign(self.k, self.ctypes, self.proc)
        self.handles = (self.ctypes.c_void_p * 2)(self.done, self.proc)

    def unwatch(self) -> None:
        if self.proc:
            self.k.CloseHandle(self.proc)
            self.proc = None

    def signal_go(self) -> None:
        if not self.k.SetEvent(self.go):
            raise OSError(f"SetEvent {self.name}.go failed (error {self.ctypes.get_last_error()})")

    def wait(self, timeout_s: float) -> Woke:
        r = self.k.WaitForMultipleObjects(2, self.handles, False, max(0, int(timeout_s * 1000) + 1))
        if r == 0:
            return Woke.DONE
        if r == 1:
            return Woke.EXIT
        if r == 0x102:  # WAIT_TIMEOUT
            return Woke.TIMEOUT
        raise OSError(f"waiting on {self.name}.done failed ({r:#x}, error {self.ctypes.get_last_error()})")

    def busy_wait(self, deadline_s: float) -> None:
        """Nothing: Windows runs no emulated program (x86.py), so `wait` blocks."""

    def close(self) -> None:
        self.unwatch()
        self.region.release()
        self.k.UnmapViewOfFile(self.view)
        for h in (self.go, self.done, self.mapping):
            self.k.CloseHandle(h)


_job = None


def _job_assign(k, ctypes, process) -> None:
    """Every firmware process of this world goes into one job that ends them when the world's process ends, however
    it ends (a killed test worker leaves no firmware waiting on its exchange)."""
    global _job
    if _job is None:
        from ctypes import wintypes

        class Basic(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                        ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                        ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                        ("SchedulingClass", wintypes.DWORD)]

        class Extended(ctypes.Structure):
            _fields_ = [("BasicLimitInformation", Basic), ("IoInfo", ctypes.c_uint64 * 6),
                        ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                        ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

        k.CreateJobObjectW.restype = wintypes.HANDLE
        k.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        k.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        k.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        job = k.CreateJobObjectW(None, None)
        info = Extended()
        info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not job or not k.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
            raise OSError(f"the firmware's job object failed (error {ctypes.get_last_error()})")
        _job = job  # held for the process's life: its handle closing (at exit) ends every firmware in it
    if not k.AssignProcessToJobObject(_job, process):
        raise OSError(f"AssignProcessToJobObject failed (error {ctypes.get_last_error()})")


# ---------------------------------------------------------------- the process


class Power(Enum):
    """Where a `Firmware`'s program is, in the exchange's words (`Firmware`'s text)."""

    OFF = auto()
    READY = auto()
    PUBLISHED = auto()
    ENDED = auto()
    FAILED = auto()


_NEXT: dict[Power, frozenset[Power]] = {
    Power.OFF: frozenset({Power.READY}),
    Power.READY: frozenset({Power.PUBLISHED, Power.OFF, Power.FAILED}),
    Power.PUBLISHED: frozenset({Power.READY, Power.ENDED, Power.OFF, Power.FAILED}),
    Power.ENDED: frozenset({Power.OFF, Power.FAILED}),
    Power.FAILED: frozenset({Power.READY}),
}


class Firmware:
    """One firmware program in the loop: its exchange, its process (started again at each power-on), and its ticks.

    The caller writes GO(n)'s fields into `region` (everything but its seq), calls `tick`, and reads DONE(n) from
    `region`; `n` is the tick of this power-on and `seq` the turns exchanged in it (n with no WAITs). `status` is DONE's
    status word after a tick. `proc` is the process of the latest power-on.

    Its program is one `power` at a time: off, before a power-on and once its end is accounted for (`stop`, or `finish`
    after a status); ready, at its tick boundary, waiting for GO (`start`, and each tick's DONE); published, GO out and
    its DONE owed (`publish`, until `collect`); ended, after a DONE with a status, its exit owed to `finish`; failed, hung
    or crashed and killed (`FirmwareFailure`), until a power-on again. A call out of its turn raises, naming it and the
    power: GO published twice, a DONE collected with no GO out, a tick or a stop of a program that ended with a status
    `finish` has not accounted for, a power-on of one that runs. `_to` makes each move against `_NEXT` but a tick's two:
    `publish` and `collect`, on the tick's path, assign `power` plainly, each behind its guard, which is the table's
    check. A power-on whose watch of its new process fails kills that process, its power unmoved."""

    proc: subprocess.Popen

    def __init__(self, binary: Path, layout: Layout, args: list[str]):
        if not Path(binary).is_file():
            raise FileNotFoundError(f"no firmware program at {binary}")
        self.binary, self.layout, self.args = Path(binary), layout, list(args)
        # an x86 program under QEMU (x86.py): its DONE is read only after its done wake-up, never by a spin, as QEMU
        # orders none of its stores
        self.emulated = not x86.native()
        self.ex = _LinuxExchange(layout.size) if machine.host().posix else _WindowsExchange(layout.size)
        self.region = self.ex.region
        self.power = Power.OFF
        self.boots = 0
        self.n = 0
        self.seq = 0
        self.status = 0
        fd, log_path = tempfile.mkstemp(prefix="rtb-firmware-", suffix=".log")
        os.close(fd)
        self.log_path = Path(log_path)
        self.fw_ns = SPIN_MAX_NS  # the last tick's firmware time (signal to DONE seen)
        self.ticks = self.blocked = 0  # ticks served, and turns the spin did not catch
        self.waits = 0  # WAITs answered
        self.wall_ns = 0  # wall time from each GO to its DONE seen (`tick`, or `publish` to `collect`)
        self._go_ns = 0  # when the GO `publish` sent went, which `collect` waits on
        self.busy_wait = False  # an emulated program's done wake-up looked for without sleeping (§ "Waiting busy")

    def _to(self, new: Power, call: str) -> None:
        """The move to `new` that `call` makes, which raises by name out of its turn."""
        if new not in _NEXT[self.power]:
            raise self._refused(call)
        self.power = new

    def _refused(self, call: str) -> RuntimeError:
        return refused("Firmware", call, self.power)

    # ---- power
    def start(self) -> None:
        """Power the firmware on: a fresh process on the same region, header for the next boot, seqs cleared."""
        if self.power is not Power.OFF and self.power is not Power.FAILED:
            raise self._refused("start")
        self.boots += 1
        header = self.layout.header(self.boots)
        self.region[:len(header)] = header
        _U32.pack_into(self.region, self.layout.go, 0)
        _U32.pack_into(self.region, self.layout.done, 0)
        self.n, self.seq, self.status = 0, 0, 0
        with open(self.log_path, "ab") as log:
            try:
                self.proc = self.ex.popen([*x86.command(self.binary), *self.ex.argv(), *self.args],
                                          stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            except OSError as e:
                if machine.host().linux and e.errno == errno.ENOEXEC and elf_class(self.binary) == 32 and x86.native():
                    raise NoIA32Emulation(self.binary) from e
                raise
        try:
            self.ex.watch(self.proc)
        except BaseException:  # unwatched, the process would run on with its power unmoved, past `kill` and `close`
            self.proc.kill()
            self.proc.wait()
            self.ex.unwatch()
            raise
        self._to(Power.READY, "start")

    def tick(self, on_wait: Callable[[], None] | None = None) -> None:
        """GO(n) is in the region: publish it, and wait for DONE(n) (spin, then block, guarded). With the layout's
        `turn_kind`, each WAIT on the way is `on_wait`'s to answer: it reads the WAIT and writes the RESUME's fields
        into GO, which is published as the next turn."""
        self.publish()
        self.collect(on_wait)

    def publish(self) -> None:
        """The first half of `tick`: GO(n) published, the firmware running, nothing waited for. `collect` waits for its
        DONE; between the two the world may publish another firmware's GO, so two run at once (two drones in one
        world: rtb/mujoco/plant.py's `step`)."""
        if self.power is not Power.READY:
            raise self._refused("publish")
        self._go_ns = self._go()
        self.power = Power.PUBLISHED

    def collect(self, on_wait: Callable[[], None] | None = None) -> None:
        """The second half of `tick`: DONE(n) waited for (and each WAIT on the way answered, as `tick` says)."""
        if self.power is not Power.PUBLISHED:
            raise self._refused("collect")
        self._done(self.seq + 1, self._go_ns)
        kind = self.layout.turn_kind
        while kind is not None and self.status == 0 and _U32.unpack_from(self.region, kind)[0]:
            if on_wait is None:
                raise RuntimeError(f"the firmware's DONE in tick {self.n} is a WAIT, and tick has no on_wait")
            on_wait()
            self.waits += 1
            self._turn()
        self.power = Power.ENDED if self.status else Power.READY
        self.ticks += 1
        self.n += 1

    def _turn(self) -> None:
        """One GO published and its DONE waited for."""
        self._done(self.seq + 1, self._go())

    def _go(self) -> int:
        """GO published, its seq the turns so far and 1: when."""
        t0 = time.perf_counter_ns()
        fence()  # GO's fields before its seq (rtb_transport.h's release store)
        _U32.pack_into(self.region, self.layout.go, self.seq + 1)
        self.ex.signal_go()
        return t0

    def _done(self, seq: int, t0: int) -> None:
        """GO `seq`'s DONE waited for (spin, then block, guarded), `t0` when GO went."""
        region, done = self.region, self.layout.done
        unpack, clock = _U32.unpack_from, time.perf_counter_ns
        if self.emulated:
            self._signalled(seq, t0)
        else:
            spin_end = t0 + min(self.fw_ns + self.fw_ns // 5, SPIN_MAX_NS)
            while unpack(region, done)[0] != seq:
                if clock() > spin_end:
                    self._block(seq, t0)
                    break
        fence()  # DONE's seq before its fields (the program's release store)
        now = clock()
        self.fw_ns = now - t0
        self.wall_ns += self.fw_ns
        self.seq = seq
        self.status = _U32.unpack_from(region, self.layout.status)[0]

    def _signalled(self, seq: int, t0: int) -> None:
        """An emulated program's turn: wait for its done wake-up first, then look at DONE's seq, until it is this turn's.
        The program wakes the world once a turn, after its writes, and every wake-up is read here, so DONE's seq is looked
        at only after a wake-up is read, and the kernel's lock behind that wake-up orders the program's writes before it.
        A program that ended is judged as `_block` judges it."""
        self.blocked += 1
        deadline = t0 / 1e9 + DEADLINE_S
        if self.busy_wait:
            self.ex.busy_wait(deadline)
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

    def _block(self, seq: int, t0: int) -> None:
        self.blocked += 1
        deadline = t0 / 1e9 + DEADLINE_S
        while _U32.unpack_from(self.region, self.layout.done)[0] != seq:
            left = deadline - time.perf_counter_ns() / 1e9
            why = self.ex.wait(left) if left > 0 else Woke.TIMEOUT
            if why is Woke.EXIT and _U32.unpack_from(self.region, self.layout.done)[0] != seq:
                self._fail("crashed", f"the process exited ({self.proc.wait()}) during tick {self.n}")
            if why is Woke.TIMEOUT and _U32.unpack_from(self.region, self.layout.done)[0] != seq:
                self._fail("hung", f"no DONE for tick {self.n} within {DEADLINE_S:.0f} s")

    def finish(self) -> int:
        """After a DONE with a status: wait for the process's exit, which must be exit_base + status. Returns it."""
        if self.power is not Power.ENDED:
            raise self._refused("finish")
        status = self.status
        try:
            code = self.proc.wait(timeout=DEADLINE_S)
        except subprocess.TimeoutExpired:
            self._fail("hung", f"the process did not exit within {DEADLINE_S:.0f} s of ending with status {status}")
        self.ex.unwatch()
        if code != self.layout.exit_base + status:
            self._fail("crashed", f"the process ended with status {status} but exited {code}")
        self._to(Power.OFF, "finish")  # its end is accounted for
        return status

    def _fail(self, status: str, why: str) -> None:
        self.kill()
        raise FirmwareFailure(status, f"{self.binary.name}, boot {self.boots}: {why}\n{self.output()[-TAIL:]}")

    def stop(self) -> None:
        """End the run cleanly (the episode's end): a running program must exit with exit_stopped in time. With no
        process to stop (off: it ended with a status, which `finish` accounted for, or it stopped) there is nothing to do;
        a process that has already exited on its own (killed from outside, say, at the last tick) is `crashed`, and so
        is one that failed. One that ended with a status is `finish`'s first."""
        if self.power is Power.OFF:
            return
        if self.power is Power.ENDED:
            raise self._refused("stop")
        code = self.proc.poll()
        if code is not None:
            self._fail("crashed", f"the process had already exited ({code}) when the run stopped")
        _U32.pack_into(self.region, self.layout.go, STOP_SEQ)
        self.ex.signal_go()
        try:
            code = self.proc.wait(timeout=DEADLINE_S)
        except subprocess.TimeoutExpired:
            self._fail("hung", f"the process did not stop within {DEADLINE_S:.0f} s")
        self.ex.unwatch()
        if code != self.layout.exit_stopped:
            self._fail("crashed", f"the process exited {code} when stopped")
        self._to(Power.OFF, "stop")

    def kill(self) -> None:
        """End the process where it is (a failure)."""
        if self.power is not Power.OFF:
            if self.proc.poll() is None:
                self.proc.kill()
                self.proc.wait()
            if self.power is not Power.FAILED:
                self._to(Power.FAILED, "kill")
        self.ex.unwatch()

    def output(self) -> str:
        """Everything the program printed, every boot."""
        try:
            return self.log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""

    def close(self) -> None:
        self.kill()
        self.ex.close()
        self.log_path.unlink(missing_ok=True)


# ---------------------------------------------------------------- the tick log


class TickLog:
    """What crossed the hardware line, one record per tick: the tick's number, then `name=value` for each field that
    changed since the tick before (every field at the first record). Values are the robot's text, without spaces;
    the reader carries unchanged fields forward. Saved as gzip with no name or time in its header, so equal runs give
    equal files; `sha16` is the text's.

    Each record is compressed as it is written, into a file of its own that goes with it (`close`, or the process's
    end), so a run's log takes the same memory however long the run. Compressing a line takes 7 us of the tick (one
    in a thousand over 120 us, 140 at the most), and gzip's own file would save up 128 kB and stall a tick for 1.5 ms
    (both measured on the 73,750 lines of an h3-go-find-dock run, away from any world, on a DGX Spark, 30 November)."""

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
