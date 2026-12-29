"""The machine RTB runs on: what differs between hosts, and the machine's own facts, each a method of `host()`, read
each time it is asked for.

`Host.kind` is `linux` (on the machine itself), `wsl2` (its CPUs are virtual and alike, its GPU has no interrupt line,
and it sees no steal time), `guest` (Linux in any other VM), `windows` (beside Docker Desktop's VM) or `posix`
(untried).

The standard library only, and nothing of RTB: files that run in a build stage's own image import this.
"""

from __future__ import annotations

import json
import os
import platform
import socket
import subprocess
import sys
import weakref
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

MACHINE_ENV = "RTB_MACHINE"  # a parent's `block()`, as JSON, for the processes and containers it starts
# Two capacities are one class unless one is past this many times the other: kernel/sched/fair.c's `capacity_greater`
SAME_CLASS = 1078 / 1024
ARCHES = {"aarch64": "arm64", "arm64": "arm64", "x86_64": "x86_64", "amd64": "x86_64"}
DOCKER_INFO_S = 10.0  # for `docker info` to answer, at most: a wedged engine costs a process this once
_CORE_ORDER = {"core": 0, "atom": 1, "lowpower": 2}  # an x86 hybrid's kinds, by the kernel's names for them, fastest first


def wsl(kernel: str) -> bool:
    """Whether a kernel's name (`platform.release()`, or `docker info`'s `KernelVersion`) is a WSL one's."""
    return "microsoft" in kernel.lower()


@dataclass(frozen=True)
class Cpu:
    """One logical CPU. `core`: its SMT siblings, itself among them. `capacity`: the kernel's `cpu_capacity`, 1024 the
    machine's fastest. `kind`: an ARM core's part, or an x86 hybrid's "core", "atom" or "lowpower". None where
    unsaid."""

    index: int
    online: bool = True
    core: tuple[int, ...] = ()
    package: int | None = None
    capacity: int | None = None
    max_khz: int | None = None
    kind: str | None = None


@dataclass(frozen=True)
class CpuClass:
    cpus: tuple[int, ...]
    cores: tuple[tuple[int, ...], ...]
    capacity: int | None = None
    max_mhz: float | None = None
    kind: str | None = None


@dataclass(frozen=True)
class Usable:
    """The CPUs this process may run on: `affinity` its scheduler mask's, `cpuset` and `quota` (in CPUs) its cgroup's,
    and `count` how many CPUs' time it may take. Its containers answer to Docker's limits instead."""

    online: tuple[int, ...]
    affinity: tuple[int, ...]
    cpuset: tuple[int, ...] | None = None
    quota: float | None = None

    @property
    def cpus(self) -> tuple[int, ...]:
        allowed = set(self.online) & set(self.affinity)
        return tuple(sorted(allowed if self.cpuset is None else allowed & set(self.cpuset)))

    @property
    def count(self) -> float:
        return len(self.cpus) if self.quota is None else min(float(len(self.cpus)), self.quota)


@dataclass(frozen=True)
class Irq:
    """One interrupt line: how many it has taken since boot, on which CPUs (`took`), where it may be sent (`affinity`)
    and where it is sent now (`routed`, empty where the kernel doesn't say)."""

    number: int
    name: str
    count: int
    took: tuple[int, ...]
    affinity: tuple[int, ...] = ()
    routed: tuple[int, ...] = ()


@dataclass(frozen=True)
class GpuInterrupts:
    """A GPU's interrupt lines. `cpus` take them: those the lines that have fired are routed to, or every line's with
    none fired."""

    device: str
    driver: str | None
    vendor: str | None
    irqs: tuple[Irq, ...]

    @property
    def took(self) -> tuple[int, ...]:
        return tuple(sorted({cpu for irq in self.irqs for cpu in irq.took}))

    @property
    def cpus(self) -> tuple[int, ...]:
        fired = [irq for irq in self.irqs if irq.count]
        return tuple(sorted({cpu for irq in fired or self.irqs for cpu in (irq.routed or irq.took)}))


@dataclass(frozen=True)
class Memory:
    """The machine's memory, in GB of 2**30 bytes. `available_gb` is what a new stack can take, and `of` names where it
    is from: `MemAvailable`, or Windows' free commit, which Docker's VM draws on. `limit_gb` is this process's
    cgroup's."""

    total_gb: float
    available_gb: float
    of: str
    limit_gb: float | None = None


@dataclass(frozen=True)
class Answered:
    value: object


@dataclass(frozen=True)
class Absent:
    """What would answer isn't on this machine, so asking again is no use."""

    why: str


@dataclass(frozen=True)
class Unanswered:
    """What would answer is here and didn't this time, so asking again may help."""

    why: str


@dataclass(frozen=True)
class Docker:
    """What Docker's engine says of itself. The CPUs and memory are its containers', under Docker Desktop a VM's."""

    version: str
    cpus: int | None
    memory_gb: float | None
    kernel: str
    os: str
    arch: str
    cgroup: str | None = None
    cgroup_driver: str | None = None


def classes_of(cpus: list[Cpu]) -> tuple[list[CpuClass], str | None]:
    """The online CPUs by capacity class, fastest first, and what told them apart (None: nothing did): `cpu_capacity`
    where the kernel gives it (ARM), else kind and highest frequency (an x86 hybrid)."""
    live = [c for c in cpus if c.online]
    if not live:
        return [], None
    told = any(c.capacity is not None for c in live)
    kind = (lambda c: None) if told else (lambda c: c.kind)
    speed = (lambda c: c.capacity or 0) if told else (lambda c: c.max_khz or 0)
    groups: list[list[Cpu]] = []
    for c in sorted(live, key=lambda c: (_CORE_ORDER.get(kind(c), 0), -speed(c), c.index)):
        top = groups[-1][0] if groups else None
        if top is not None and kind(top) == kind(c) and speed(top) <= speed(c) * SAME_CLASS:
            groups[-1].append(c)
        else:
            groups.append([c])
    by = "cpu_capacity" if told else "core kind and highest frequency" if len(groups) > 1 else None
    online = {c.index for c in live}
    out = []
    for group in groups:
        members = tuple(sorted(c.index for c in group))
        cores = sorted({tuple(i for i in (c.core or (c.index,)) if i in online) for c in group})
        capacity = max((c.capacity for c in group if c.capacity is not None), default=None)
        khz = max((c.max_khz for c in group if c.max_khz is not None), default=None)
        kinds = sorted({c.kind for c in group if c.kind})
        out.append(CpuClass(members, tuple(cores), capacity, None if khz is None else round(khz / 1000, 1),
                            ", ".join(kinds) or None))
    return out, by


class Host:
    """Any other POSIX system, with only what Python itself can say. linux.py and windows.py are the hosts RTB runs
    on."""

    kind = "posix"
    windows = False
    posix = os.name == "posix"
    linux = False
    wsl = False  # a WSL kernel: its clock and its cgroup tree are shared with Windows' other distributions

    def name(self) -> str:
        return socket.gethostname()

    @property
    def machine(self) -> str:
        return platform.machine()

    @property
    def arch(self) -> str:
        """Under one name on every host: "arm64" or "x86_64"."""
        return ARCHES.get(self.machine.lower(), self.machine.lower())

    @property
    def system(self) -> str:
        return platform.system()

    def release(self) -> str:
        return platform.release()

    def os_name(self) -> str:
        return platform.platform()

    def model(self) -> str | None:
        return None

    def platform_name(self) -> str:
        """The system, machine and C library. Each C library's sin, cos, atan2 and pow round differently, so a replay is
        exact only where this is the same."""
        return " ".join(part for part in (platform.system(), platform.machine(), *platform.libc_ver()) if part)

    def cpus(self) -> list[Cpu]:
        return [Cpu(i) for i in range(os.cpu_count() or 1)]

    def cpu_count(self) -> int:
        return sum(1 for c in self.cpus() if c.online)

    def classes(self) -> list[CpuClass]:
        return classes_of(self.cpus())[0]

    def classes_by(self) -> str | None:
        return classes_of(self.cpus())[1]

    def cpu_model(self) -> str | None:
        return platform.processor() or None

    def usable(self) -> Usable:
        every = tuple(c.index for c in self.cpus() if c.online)
        mask = getattr(os, "sched_getaffinity", None)
        return Usable(every, tuple(sorted(mask(0))) if mask else every)

    def gpu_interrupts(self) -> list[GpuInterrupts]:
        return []

    def gpu_interrupt_cpus(self) -> tuple[int, ...]:
        """The CPUs that take any GPU's interrupts: none where the machine shows no such line (a paravirtual GPU)."""
        return tuple(sorted({cpu for gpu in self.gpu_interrupts() for cpu in gpu.cpus}))

    def memory(self) -> Memory:
        raise OSError(f"the machine's memory isn't read on {self.system}")

    def free_gb(self) -> float:
        return self.memory().available_gb

    def virtualisation(self) -> str:
        """The layer between this kernel and the hardware: "none", "wsl2", "kvm", "hyperv", "vmware", "xen", "apple"…"""
        return "unread"

    def in_container(self) -> bool:
        return False

    def psi(self) -> bool:
        return False

    def cgroup_v2(self) -> bool:
        return False

    def wsl_gpu(self) -> bool:
        return os.path.exists("/dev/dxg")

    def ask_docker(self) -> Answered | Absent | Unanswered:
        """What Docker's engine says of itself. An answer or an absence stands for the process; `Unanswered` is asked
        again."""
        if self._docker_said is None:
            said = self._docker_info()
            if isinstance(said, Unanswered):
                return said
            self._docker_said = Answered(_docker_of(said.value)) if isinstance(said, Answered) else said
        return self._docker_said

    _docker_said: Answered | Absent | None = None

    def _docker_info(self) -> Answered | Absent | Unanswered:
        return _ask_docker()

    def docker(self) -> Docker | None:
        """The same for a record or a person. A decision must tell an absent Docker from a silent one (`ask_docker`)."""
        said = self.ask_docker()
        return said.value if isinstance(said, Answered) else None

    def _lock_file(self, f, wait: bool = False, shared: bool = False) -> bool:
        """Locks the open file `f`, waiting or only if it is free now, and says whether it did. Windows has no `shared`
        lock."""
        import fcntl

        try:
            fcntl.flock(f.fileno(), (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | (0 if wait else fcntl.LOCK_NB))
            return True
        except OSError:
            if wait:  # not another's lock: a file system that has none
                raise
            return False

    def _unlock_file(self, f) -> None:
        import fcntl

        fcntl.flock(f.fileno(), fcntl.LOCK_UN)

    def apart(self) -> dict:
        """`subprocess`'s arguments for a child that a terminal's Ctrl-C doesn't reach."""
        return {"start_new_session": True}

    def block(self) -> dict:
        try:
            total = round(self.memory().total_gb, 1)
        except OSError:
            total = None
        docker = self.docker()
        return {
            "host": self.name(),
            "kind": self.kind,
            "model": self.model(),
            "arch": self.arch,
            "cpu": self.cpu_model(),
            "cpus": self.cpu_count(),
            "classes": [{"kind": c.kind, "cpus": len(c.cpus), "cores": len(c.cores), "capacity": c.capacity,
                         "max_mhz": c.max_mhz} for c in self.classes()],
            "memory_gb": total,
            "kernel": self.release(),
            "os": self.os_name(),
            "virtualisation": self.virtualisation(),
            "container": self.in_container(),
            "psi": self.psi(),
            "cgroup_v2": self.cgroup_v2(),
            "docker": None if docker is None else {"version": docker.version, "cpus": docker.cpus,
                                                   "memory_gb": docker.memory_gb, "kernel": docker.kernel,
                                                   "os": docker.os},
        }

    def facts(self) -> dict:
        usable = self.usable()
        try:
            memory = self.memory()
            mem = {"total_gb": round(memory.total_gb, 2), "available_gb": round(memory.available_gb, 2),
                   "available_is": memory.of, "limit_gb": None if memory.limit_gb is None else round(memory.limit_gb, 2)}
        except OSError as e:
            mem = {"unread": str(e)}
        return {
            "machine": self.block(),
            "cpus": [{"cpu": c.index, "online": c.online, "core": list(c.core), "package": c.package,
                      "capacity": c.capacity, "max_khz": c.max_khz, "kind": c.kind} for c in self.cpus()],
            "classes": [{"kind": c.kind, "capacity": c.capacity, "max_mhz": c.max_mhz, "cpus": list(c.cpus),
                         "cores": [list(core) for core in c.cores]} for c in self.classes()],
            "classes_by": self.classes_by(),
            "usable": {"cpus": list(usable.cpus), "count": usable.count, "online": list(usable.online),
                       "affinity": list(usable.affinity),
                       "cpuset": None if usable.cpuset is None else list(usable.cpuset), "quota": usable.quota},
            "gpu_interrupts": [{"device": g.device, "driver": g.driver, "vendor": g.vendor, "cpus": list(g.cpus),
                                "took": list(g.took),
                                "irqs": [{"irq": i.number, "name": i.name, "count": i.count, "took": list(i.took),
                                          "affinity": list(i.affinity), "routed": list(i.routed)} for i in g.irqs]}
                               for g in self.gpu_interrupts()],
            "gpu_interrupt_cpus": list(self.gpu_interrupt_cpus()),
            "wsl_gpu": self.wsl_gpu(),
            "memory": mem,
        }


class Lock:
    """A lock held on a file, across processes and between this one's threads. `take` or `wait_for` makes one, held
    until `let_go`.

    It is unlocked, then closed: a POSIX lock belongs to the open file, and a child being started has a copy of its
    descriptor until its exec, so a close alone may leave it held (measured). A forked Python process closes its copies
    as it starts, without unlocking, or it would keep a dead parent's locks held."""

    def __init__(self, path: Path, f):
        self.path, self._f = Path(path), f
        _HELD.add(self)

    @classmethod
    def take(cls, path: Path) -> Lock | None:
        """`path`'s lock if it is free now, the file made where there is none; None where another holds it."""
        f = _opened(path)
        if host()._lock_file(f):
            return cls(path, f)
        f.close()
        return None

    @classmethod
    def wait_for(cls, path: Path) -> Lock:
        f = _opened(path)
        while not host()._lock_file(f, wait=True):
            pass
        return cls(path, f)

    def let_go(self) -> None:  # and returns None: `lock = lock.let_go()`
        """Again, or in a process forked from its holder's, it does nothing."""
        f, self._f = self._f, None
        if f is not None:
            _HELD.discard(self)
            try:
                host()._unlock_file(f)
            finally:
                f.close()

    def __enter__(self) -> Lock:
        return self

    def __exit__(self, *_) -> None:
        self.let_go()

    def __del__(self) -> None:
        self.let_go()


_HELD: weakref.WeakSet[Lock] = weakref.WeakSet()  # this process's locks


def _opened(path: Path):
    """A lock's file, open. One this process may only read must be there."""
    try:
        return open(path, "a+b")
    except OSError:
        return open(path, "rb")


def _close_copies() -> None:
    for lock in list(_HELD):
        f, lock._f = lock._f, None
        if f is not None:
            f.close()
    _HELD.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_close_copies)


def held(path: Path) -> bool:
    """Whether anyone holds `path`'s lock now, this process too. A shared lock, so two that look at once don't take one
    another for a holder."""
    try:
        f = open(path, "r+b")
    except OSError:
        return False
    try:
        free = host()._lock_file(f, shared=True)
        if free:
            host()._unlock_file(f)
    finally:
        f.close()
    return not free


file_lock = Lock.wait_for  # `with file_lock(path):`, a block's lock


def _ask_docker() -> Answered | Absent | Unanswered:
    """`docker info`, as JSON. With `Popen`, not `subprocess.run`, which tests stand in for to record Docker's
    commands."""
    try:
        with subprocess.Popen(["docker", "info", "--format", "{{json .}}"], stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="utf-8",
                              errors="replace") as asked:
            try:
                said, _ = asked.communicate(timeout=DOCKER_INFO_S)
            except subprocess.TimeoutExpired:
                asked.kill()
                return Unanswered(f"`docker info` didn't answer in {DOCKER_INFO_S:g} s")
        info = json.loads(said)
    except FileNotFoundError:
        return Absent("there is no `docker` on this machine")
    except Exception as e:  # noqa: BLE001 (whatever it was, Docker said nothing, and may the next time)
        return Unanswered(f"`docker info` failed: {type(e).__name__}: {e}")
    if not isinstance(info, dict) or not info.get("ServerVersion"):
        errors = info.get("ServerErrors") if isinstance(info, dict) else None
        return Unanswered(f"Docker's engine doesn't answer: {'; '.join(errors) if errors else 'is it running?'}")
    return Answered(info)


def _docker_of(info: dict) -> Docker:
    memory = info.get("MemTotal")
    return Docker(version=str(info["ServerVersion"]), cpus=info.get("NCPU"),
                  memory_gb=round(memory / 2**30, 1) if isinstance(memory, (int, float)) and memory else None,
                  kernel=str(info.get("KernelVersion", "")), os=str(info.get("OperatingSystem", "")),
                  arch=str(info.get("Architecture", "")),
                  cgroup=None if info.get("CgroupVersion") is None else str(info["CgroupVersion"]),
                  cgroup_driver=info.get("CgroupDriver"))


@lru_cache(maxsize=1)
def host() -> Host:
    if sys.platform == "win32":
        from .windows import Windows

        return Windows()
    if sys.platform.startswith("linux"):
        from . import linux

        return linux.of(linux.Files())
    return Host()


_MEASURED: str | None = None  # `_measured`'s


def _measured() -> str:
    """This machine's block as JSON, measured once a process; again while Docker hasn't answered."""
    global _MEASURED
    if _MEASURED is not None:
        return _MEASURED
    here = host()
    text = json.dumps(here.block())
    if here._docker_said is not None:
        _MEASURED = text
    return text


def block() -> dict:
    """A record's `machine`: what the process that started this one passed (`RTB_MACHINE`), since a container sees its
    own name and no Docker; else this machine's."""
    given = os.environ.get(MACHINE_ENV)
    if given:
        try:
            found = json.loads(given)
        except ValueError:
            found = None
        if isinstance(found, dict) and "host" in found:
            return found
    return json.loads(_measured())


def environment() -> dict[str, str]:
    return {MACHINE_ENV: json.dumps(block(), separators=(",", ":"))}
