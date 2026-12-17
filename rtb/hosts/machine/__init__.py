"""The machine RTB runs on, behind one adapter: what differs between hosts, and the machine's own facts, measured.

RTB asked what machine this is in about 26 files (`sys.platform`, `os.name`, `platform.system()`, the word
"microsoft" in a kernel's name). It asks here instead: `host()` is
this process's `Host`, and a fact about the machine is one of its methods, read from the machine each time it is
asked for and never a constant in the code.

**The hosts** (`Host.kind`):
- `linux`: Linux on the machine itself (a DGX Spark). linux.py reads its /proc and /sys.
- `wsl2`: a Linux guest of Hyper-V under Windows (a WSL2 distribution, or a container of Docker Desktop's), told by
  its kernel's name as it was before (`wsl`). It reads the same files and sees less: its CPUs are Hyper-V's virtual
  ones, alike, with no capacity or frequency to tell them by; the GPU is a paravirtual device with no interrupt
  line of its own; and it sees no steal time (hyperv.py's text).
- `guest`: Linux in any other virtual machine (a cloud's KVM guest, a Mac's VM, VMware), named by what the guest
  can read without privilege (`linux.virtualisation`).
- `windows`: Windows itself, where `rtb` runs today beside Docker Desktop's VM (windows.py): the commit that is
  free, Hyper-V's counters for the VM's CPUs (hyperv.py), `msvcrt`'s locks, a program's `.exe`.
- `posix`: any other POSIX system (a Mac's own Python). Nobody has run RTB there: it answers as the code did
  before the adapter, which read /proc and found none.

**The facts** (each a method of `Host`, None or empty where the machine doesn't show it):
- `cpus()`, each logical CPU with its core's SMT siblings, capacity, highest frequency and kind; `classes()`, the
  online ones grouped by capacity class, fastest first (`classes_of`); `usable()`, the ones this process may run on
  (its affinity, its cgroup's set and CPU-time limit); `docker()`, Docker's own count, which differs wherever Docker
  runs in a VM, and `ask_docker()`, which tells a machine with no Docker (`Absent`) from a Docker that didn't answer
  this time (`Unanswered`): only the first, and an answer, are kept for the process, and a decision waits for one of
  them (rtb/hosts/room.py's `sure`).
- `gpu_interrupts()`, each GPU's interrupt lines, where each is routed now and which CPUs have taken it since boot;
  `gpu_interrupt_cpus()`, the CPUs to keep a world off.
- `memory()` and `free_gb()`: Linux's `MemAvailable`, or Windows' commit free.
- `virtualisation()`, `in_container()`, `psi()` (whether CPU pressure can be read), `cgroup_v2()`.
- `vm_counters()` and `vm_commit_gb()`: Hyper-V's counters for Docker's VM, on Windows alone.

**What a host does its own way:** a lock on a file, across processes (`Lock`, below), `resident_bytes`, `venv_python`, `apart` (a child out of a terminal's Ctrl-C), `platform_name` (the
result's `platform`) and `describe`. The predicates `windows`, `posix` and `linux` are the old tests under their own
names (`sys.platform == "win32"`, `os.name == "posix"`, `sys.platform.startswith("linux")`), for a branch that
asks nothing more: the same decision as before, made here.

**A record's `machine`** (`block()`, which rtb/core/provenance.py's `stamp` puts in every record): the stable facts,
so a result says which machine made it: its host name, kind, model, architecture, CPU, how many CPUs and cores in
each class, memory, kernel, OS, virtualisation, whether it was measured from inside a container, PSI, cgroup v2, and
Docker's version, CPUs, memory and kernel. The GPUs are rtb/hosts/gpus.py's to add (build B1). A process started
by RTB takes its parent's block from `RTB_MACHINE` (`environment`), as it takes the tree from `RTB_TREE`: a test
worker asks Docker nothing again, and a container, which sees its own name and no Docker, names the host's machine.

`python -m rtb.hosts.machine` prints what RTB believes about this machine (`--json`, `--block`), and `--capture FILE`
saves what it read to believe it, which `--from FILE` reads back on any machine: the fixtures of
tests/test_machine.py are such files (tests/fixtures/hosts/, each saying in its `what` whether it is a capture or
was written from documentation).

The standard library only, and nothing of RTB: rtb/hosts/x86.py and rtb/kits/firmware_build.py import it, and they
run in a build stage's own image.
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
# Two capacities are one class unless the greater is past this many times the lesser: the kernel's own margin for
# "a greater capacity" (kernel/sched/fair.c's `capacity_greater`, about 5 %). A Spark's ten Cortex-X925 read 997,
# 1017 and 1024 and its ten Cortex-A725 718 and 731 (29 November 2026): two classes, not five.
SAME_CLASS = 1078 / 1024
ARCHES = {"aarch64": "arm64", "arm64": "arm64", "x86_64": "x86_64", "amd64": "x86_64"}
DOCKER_INFO_S = 10.0  # for `docker info` to answer, at most: a wedged engine costs a process this once (0.06 s on a Spark)
_CORE_ORDER = {"core": 0, "atom": 1, "lowpower": 2}  # an x86 hybrid's kinds, by the kernel's names for them, fastest first


def wsl(kernel: str) -> bool:
    """Whether a kernel's name is a WSL one's (`platform.release()`, or `docker info`'s `KernelVersion`): the test
    rtb/install/doctor.py made for the clock every WSL distribution shares and for the cgroup tree they share."""
    return "microsoft" in kernel.lower()


def wsl2(kernel: str) -> bool:
    """Whether a kernel's name is WSL2's own ("...-microsoft-standard-WSL2"): the test docker_cli.py's `docker_on_wsl2`
    makes of a Docker whose containers reach the GPU through D3D12."""
    return "microsoft-standard-wsl2" in kernel.lower()


@dataclass(frozen=True)
class Cpu:
    """One logical CPU. `core` is its core's logical CPUs, itself among them (its SMT siblings; itself alone with
    none). `capacity` is the kernel's `cpu_capacity` (1024 the machine's fastest), `max_khz` the highest frequency
    its cpufreq driver gives, `kind` what the kernel calls its sort (an ARM core by its part, "Cortex-X925"; an x86
    hybrid's "core", "atom" or "lowpower"): each None where the machine doesn't say."""

    index: int
    online: bool = True
    core: tuple[int, ...] = ()
    package: int | None = None
    capacity: int | None = None
    max_khz: int | None = None
    kind: str | None = None


@dataclass(frozen=True)
class CpuClass:
    """The online CPUs of one capacity class (`classes_of`): `cpus`, their whole `cores` (each its SMT siblings), and
    the class's top `capacity` and `max_mhz` and its `kind`, each None where the machine doesn't say."""

    cpus: tuple[int, ...]
    cores: tuple[tuple[int, ...], ...]
    capacity: int | None = None
    max_mhz: float | None = None
    kind: str | None = None


@dataclass(frozen=True)
class Usable:
    """The CPUs this process may run on: `online`, the machine's; `affinity`, the ones its scheduler mask names;
    `cpuset`, the ones its cgroup may use (None unread); and `quota`, its cgroup's limit on CPU time, in CPUs (the
    tightest `cpu.max` up its tree; None with none). `cpus` is where it may run, and `count` how many CPUs' time it
    may take. Docker's own count is `Host.docker`'s: its containers answer to its daemon's limits, not this
    process's."""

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
    """One interrupt line: its number and /proc/interrupts' name for it, how many it has taken since boot (`count`)
    and on which CPUs (`took`), where it may be sent (`affinity`, its `smp_affinity_list`) and where it is sent now
    (`routed`, its `effective_affinity_list`; empty where the kernel doesn't say)."""

    number: int
    name: str
    count: int
    took: tuple[int, ...]
    affinity: tuple[int, ...] = ()
    routed: tuple[int, ...] = ()


@dataclass(frozen=True)
class GpuInterrupts:
    """A GPU's interrupt lines: `device` (a PCI address, or a platform device's name), its `driver` and PCI `vendor`.
    `cpus` are the CPUs that take them: where each line that has fired is routed now (where it fired, with no
    routing to read), and with none fired yet, where every line is routed. On a Spark the GB10 has eight lines routed
    to CPUs 10 to 17 and only two have ever fired, on CPUs 10 and 12 (29 November 2026): `cpus` is (10, 12)."""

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
    """The machine's memory, in GB of 2**30 bytes: `total_gb`; `available_gb`, what a new
    stack can take, which `of` names (Linux's `MemAvailable`; Windows' commit free, which Docker's VM draws on as it
    grows); and `limit_gb`, this process's cgroup's own limit (None with none)."""

    total_gb: float
    available_gb: float
    of: str
    limit_gb: float | None = None


@dataclass(frozen=True)
class Answered:
    """A question of the machine, answered."""

    value: object


@dataclass(frozen=True)
class Absent:
    """What would answer isn't on this machine, which no second question changes (`why`)."""

    why: str


@dataclass(frozen=True)
class Unanswered:
    """What would answer is here and didn't, this time (`why`): nothing is known, and it may answer the next."""

    why: str


@dataclass(frozen=True)
class Docker:
    """What Docker's engine says of itself (`docker info`): its `version`, the CPUs and memory its containers have
    (a VM's, under Docker Desktop: fewer than the machine's), and the `kernel` and `os` they run on."""

    version: str
    cpus: int | None
    memory_gb: float | None
    kernel: str
    os: str
    arch: str
    cgroup: str | None = None
    cgroup_driver: str | None = None


def classes_of(cpus: list[Cpu]) -> tuple[list[CpuClass], str | None]:
    """The online CPUs by capacity class, fastest first, and what told them apart (None: nothing did, and they are
    one class). By `cpu_capacity` where the kernel gives it (ARM; a class ends where a capacity is more than
    SAME_CLASS under the class's top). Else by kind and highest frequency, the same margin between frequencies of one
    kind: an x86 hybrid's P, E and low-power E cores (Arrow Lake H has all three) by the kernel's own names for its
    kinds and each one's `cpuinfo_max_freq`. A guest of a hypervisor that shows neither is one class."""
    live = [c for c in cpus if c.online]
    if not live:
        return [], None
    by = None
    if any(c.capacity is not None for c in live):
        by = "cpu_capacity"
        ordered = sorted(live, key=lambda c: (-(c.capacity or 0), c.index))
        groups: list[list[Cpu]] = []
        for c in ordered:
            if groups and (groups[-1][0].capacity or 0) <= (c.capacity or 0) * SAME_CLASS:
                groups[-1].append(c)
            else:
                groups.append([c])
    else:
        ordered = sorted(live, key=lambda c: (_CORE_ORDER.get(c.kind or "", 0), -(c.max_khz or 0), c.index))
        groups = []
        for c in ordered:
            top = groups[-1][0] if groups else None
            if top is not None and top.kind == c.kind and (top.max_khz or 0) <= (c.max_khz or 0) * SAME_CLASS:
                groups[-1].append(c)
            else:
                groups.append([c])
        if len(groups) > 1:
            by = "core kind and highest frequency"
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
    """Any other POSIX system (the module's text): RTB's own ways there are POSIX's, and the machine's facts are what
    Python itself can say, since nobody has run RTB there to read more. linux.py and windows.py are the hosts RTB
    runs on."""

    kind = "posix"
    windows = False  # `sys.platform == "win32"` (and `os.name == "nt"`, which is the same host)
    posix = os.name == "posix"
    linux = False  # `sys.platform.startswith("linux")`
    wsl = False  # a WSL kernel (`wsl`): its clock and its cgroup tree are shared with Windows' other distributions

    # ---- which machine

    def name(self) -> str:
        return socket.gethostname()

    @property
    def machine(self) -> str:
        """The architecture as Python names it (`platform.machine()`: "aarch64", "x86_64", "AMD64")."""
        return platform.machine()

    @property
    def arch(self) -> str:
        """The architecture under one name on every host: "arm64" or "x86_64" (else Python's own, in lower case)."""
        return ARCHES.get(self.machine.lower(), self.machine.lower())

    @property
    def system(self) -> str:
        """The operating system as Python names it (`platform.system()`: "Linux", "Windows", "Darwin")."""
        return platform.system()

    @property
    def python_platform(self) -> str:
        """Python's own word for the platform (`sys.platform`), for a line that says where it ran."""
        return sys.platform

    def release(self) -> str:
        """The kernel's release (`uname -r`)."""
        return platform.release()

    def os_name(self) -> str:
        return platform.platform()

    def model(self) -> str | None:
        """The machine's own name for itself (its firmware's vendor and product), None where it gives none."""
        return None

    def platform_name(self) -> str:
        """The system, machine and C library this process runs on ("Linux x86_64 glibc 2.39", "Windows AMD64"): the C
        library's sin, cos, atan2 and pow, which MuJoCo's contacts and the kits call, round differently on each. A
        result's `platform` (rtb/core/episode.py), by which a replay knows where it is exact: always this process's."""
        return " ".join(part for part in (platform.system(), platform.machine(), *platform.libc_ver()) if part)

    def describe(self, release: bool = False) -> str:
        """Where a bench ran, for its report: "Linux aarch64, Python 3.12.3", the kernel's release after the system
        with `release`."""
        parts = (platform.system(), *([platform.release()] if release else []), platform.machine())
        return f"{' '.join(parts)}, Python {platform.python_version()}"

    # ---- its CPUs

    def cpus(self) -> list[Cpu]:
        """Every logical CPU the machine has. Here, as many as Python counts, with nothing known of any."""
        return [Cpu(i) for i in range(os.cpu_count() or 1)]

    def cpu_count(self) -> int:
        """The logical CPUs online."""
        return sum(1 for c in self.cpus() if c.online)

    def classes(self) -> list[CpuClass]:
        return classes_of(self.cpus())[0]

    def classes_by(self) -> str | None:
        """What told the classes apart (`classes_of`), None when nothing did."""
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
        """The CPUs that take a GPU's interrupts (`GpuInterrupts.cpus`, every GPU's): none where the machine shows no
        such line (a guest whose GPU is paravirtual, a machine with no GPU)."""
        return tuple(sorted({cpu for gpu in self.gpu_interrupts() for cpu in gpu.cpus}))

    def cpu_times(self) -> tuple[int, int]:
        """The machine's CPU time so far, (busy, all), in its own unit."""
        raise OSError(f"the machine's CPU time isn't read on {self.system}")

    # ---- its memory

    def memory(self) -> Memory:
        raise OSError(f"the machine's memory isn't read on {self.system}")

    def free_gb(self) -> float:
        """The machine's free memory, in GB: Windows' commit free, or Linux's `MemAvailable`."""
        return self.memory().available_gb

    def memory_ceiling_gb(self) -> float:
        """The most `free_gb` could ever be, with nothing else on the machine: its memory, or Windows' commit limit."""
        return self.memory().total_gb

    # ---- what it runs under

    def virtualisation(self) -> str:
        """The layer between this kernel and the hardware: "none", "wsl2", "kvm", "hyperv", "vmware", "xen", "apple"
        (a Mac's VM) and so on (linux.py's `virtualisation`). Here, unread."""
        return "unread"

    def in_container(self) -> bool:
        return False

    def psi(self) -> bool:
        """Whether the kernel's CPU pressure can be read (/proc/pressure/cpu), which the real-time gate reads."""
        return False

    def cgroup_v2(self) -> bool:
        return False

    def wsl_gpu(self) -> bool:
        """Whether this process has WSL2's GPU device (/dev/dxg), its own or a container's."""
        return os.path.exists("/dev/dxg")

    def ask_docker(self) -> Answered | Absent | Unanswered:
        """What Docker's engine says of itself (a `Docker`), or why there is nothing to say. Once it has answered, or
        isn't on this machine, that stands for the process; `Unanswered` is asked again each time, which takes
        DOCKER_INFO_S at the most."""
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
        """What Docker's engine says of itself, for a record or a person: None when there is no `docker` here or it
        doesn't answer, which a decision must tell apart (`ask_docker`)."""
        said = self.ask_docker()
        return said.value if isinstance(said, Answered) else None

    # ---- Docker's VM, as Windows sees it (hyperv.py)

    def vm_counters(self):
        """Hyper-V's counters for Docker's VM, opened, and None; or None, and why there are none to open (here: this
        isn't Windows, and Docker's containers are the machine's own)."""
        return None, f"Hyper-V's counters are Windows', and this is {self.system}"

    def vm_commit_gb(self) -> float | None:
        """What Docker's VM's process holds of Windows' commit now, in GB; None where there is no such VM."""
        return None

    # ---- a host's own way

    def _lock_file(self, f, wait: bool = False, shared: bool = False) -> bool:
        """`Lock`'s way to lock the open file `f`, and whether it did: waiting for it, or only if it is free now;
        `shared` with other shared locks, where the host has those (Windows has none: exclusive there)."""
        import fcntl

        try:
            fcntl.flock(f.fileno(), (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | (0 if wait else fcntl.LOCK_NB))
            return True
        except OSError:
            if wait:  # not another's lock: a file system that has none
                raise
            return False

    def _unlock_file(self, f) -> None:
        """`Lock`'s way to unlock a file it locked."""
        import fcntl

        fcntl.flock(f.fileno(), fcntl.LOCK_UN)

    def resident_bytes(self) -> int:
        """This process's resident memory, as the operating system counts it."""
        with open("/proc/self/statm", "rb") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")

    def venv_python(self, venv: Path) -> Path:
        """A virtual environment's own Python."""
        return Path(venv) / "bin" / "python"

    def apart(self) -> dict:
        """`subprocess`'s arguments for a child apart from this process's group, which a terminal's Ctrl-C doesn't
        reach (rtb/hosts/docker_cli.py's `APART`)."""
        return {"start_new_session": True}

    # ---- for a record, and for a person

    def block(self) -> dict:
        """A record's `machine` (the module's text): the stable facts, each None where this machine doesn't say."""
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
        """Everything RTB believes about this machine, as plain data: the block, and what moves (the CPUs one by one,
        what this process may use, the GPU's interrupt lines, the memory free now)."""
        usable = self.usable()
        try:
            memory = self.memory()
            mem = {"total_gb": round(memory.total_gb, 2), "available_gb": round(memory.available_gb, 2),
                   "available_is": memory.of, "limit_gb": None if memory.limit_gb is None else round(memory.limit_gb, 2)}
        except OSError as e:
            mem = {"unread": str(e)}
        counters, unread = self.vm_counters()
        if counters is not None:
            counters.close()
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
            "hyperv_counters": "readable" if counters is not None else unread,
        }


class Lock:
    """A lock held on a file, across processes and between this one's threads: made by `take` or `wait_for`, so there is
    no `Lock` that isn't held until `let_go`, which lets it go at once. It is the one way RTB locks a file (the slots,
    the tickets, the keepers, a build), and `held` the one way it looks at another's.

    **It is unlocked, then closed.** A POSIX lock belongs to the open file, which every copy of its descriptor shares,
    so closing one copy lets go only if it is the last. Every child a thread of this process starts has a copy until
    its exec, and a forked Python process (a pool's worker) for as long as it lives. Measured on a DGX Spark, 30 November
    2026, with four threads starting `true` one after another: a lock let go by its `close` alone was still held right
    after it 252 times in 4,000, and one unlocked first, never.

    **A dead process's locks are free**, as the slots count on: the kernel closes its copies. A child that is past its
    exec has none (Python opens files that no exec keeps), and a forked Python process closes its copies as it starts
    (`_close_copies`), without unlocking them, since its parent still holds those locks. Until 30 November 2026 a
    worker forked while its parent held a slot kept it held after the parent was killed, for as long as the worker
    lived."""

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
        """`path`'s lock, once it is free."""
        f = _opened(path)
        while not host()._lock_file(f, wait=True):
            pass
        return cls(path, f)

    def let_go(self) -> None:  # and returns None: `lock = lock.let_go()`
        """Let it go (the class's text). Again, or in a process forked from its holder's, it does nothing."""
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
    """A lock's file, open: made where there is none. One this process may only read is opened as it is, since a lock
    writes nothing (a world's container has the cache read-only, its lock files among it): that one must be there."""
    try:
        return open(path, "a+b")
    except OSError:
        return open(path, "rb")


def _close_copies() -> None:
    """In a process just forked from one that holds locks: its copies of their files closed, the locks left held."""
    for lock in list(_HELD):
        f, lock._f = lock._f, None
        if f is not None:
            f.close()
    _HELD.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_close_copies)


def held(path: Path) -> bool:
    """Whether anyone holds `path`'s lock now, this process among them; False where there is no file. It looks with a
    shared lock, for an instant, where the host has those, so two that look at once never take one another for a
    holder; one that takes the lock in that instant finds it held, and tries again as for any holder."""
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
    """`docker info`, as Docker's JSON; `Absent` with no `docker` on this machine, and `Unanswered` with no answer in
    DOCKER_INFO_S, an engine that is down, or whatever else goes wrong in the asking. It is asked with `Popen`, not
    `subprocess.run`, which tests of the world lane and the seal stand in for to record Docker's commands: a record's
    stamp is none of theirs."""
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
    """This process's host (the module's text), found once."""
    if sys.platform == "win32":
        from .windows import Windows

        return Windows()
    if sys.platform.startswith("linux"):
        from . import linux

        return linux.of(linux.Files())
    return Host()


_MEASURED: str | None = None  # `_measured`'s


def _measured() -> str:
    """This machine's block as JSON, measured once a process; again where Docker hadn't answered, which a later
    record may say."""
    global _MEASURED
    if _MEASURED is not None:
        return _MEASURED
    here = host()
    text = json.dumps(here.block())
    if here._docker_said is not None:
        _MEASURED = text
    return text


def block() -> dict:
    """A record's `machine` (the module's text): the block the process that started this one measured, where it
    passed one (`RTB_MACHINE`), else this machine's as measured here, once for a process's every record. The caller's
    own copy."""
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
    """What a process RTB starts is given so that its records name this machine (`block`): for a child's environment,
    or a container's (`-e`)."""
    return {MACHINE_ENV: json.dumps(block(), separators=(",", ":"))}
