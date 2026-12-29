"""Linux's hosts: the machine itself (`Linux`), a guest of Hyper-V under Windows (`Wsl2`) and any other guest (`Guest`),
all from the same files of /proc and /sys, none of which needs privilege. `Recording` keeps every answer (`Files`), and
`Captured` gives them again, so what RTB would believe on a machine can be read on any other.
"""

from __future__ import annotations

import json
import os
import platform
import re
import socket

from . import Absent, Answered, Cpu, GpuInterrupts, Host, Irq, Memory, Unanswered, Usable, _ask_docker, wsl

CPU = "/sys/devices/system/cpu"
CGROUP = "/sys/fs/cgroup"
PCI = "/sys/bus/pci/devices"
DMI = "/sys/class/dmi/id"
HYBRID = {"cpu_core": "core", "cpu_atom": "atom", "cpu_lowpower": "lowpower"}  # an x86 hybrid's PMUs, each with its CPUs
# ARM's own cores by MIDR part number (implementer 0x41), as `lscpu` names them
ARM_PARTS = {0xd03: "Cortex-A53", 0xd05: "Cortex-A55", 0xd07: "Cortex-A57", 0xd08: "Cortex-A72", 0xd09: "Cortex-A73",
             0xd0a: "Cortex-A75", 0xd0b: "Cortex-A76", 0xd0c: "Neoverse-N1", 0xd0d: "Cortex-A77", 0xd40: "Neoverse-V1",
             0xd41: "Cortex-A78", 0xd44: "Cortex-X1", 0xd46: "Cortex-A510", 0xd47: "Cortex-A710", 0xd48: "Cortex-X2",
             0xd49: "Neoverse-N2", 0xd4d: "Cortex-A715", 0xd4e: "Cortex-X3", 0xd4f: "Neoverse-V2", 0xd80: "Cortex-A520",
             0xd81: "Cortex-A720", 0xd82: "Cortex-X4", 0xd84: "Neoverse-V3", 0xd85: "Cortex-X925", 0xd87: "Cortex-A725"}
# The first of these found in a guest's firmware's vendor and product names (/sys/class/dmi/id) names its hypervisor.
DMI_NAMES = (("kvm", "kvm"), ("qemu", "qemu"), ("vmware", "vmware"), ("virtualbox", "virtualbox"), ("innotek", "virtualbox"),
             ("xen", "xen"), ("parallels", "parallels"), ("bhyve", "bhyve"), ("apple virtualization", "apple"),
             ("hyper-v", "hyperv"), ("virtual machine", "hyperv"), ("google compute engine", "kvm"),
             ("amazon ec2", "kvm"), ("openstack", "kvm"), ("digitalocean", "kvm"), ("hetzner", "kvm"))
CLOCKS = (("kvm-clock", "kvm"), ("hyperv_clocksource", "hyperv"), ("xen", "xen"))  # a guest's paravirtual clock names it


def _text(path: str) -> str | None:
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    except (OSError, ValueError):
        return None


def _names(path: str) -> list[str]:
    try:
        return sorted(os.listdir(path))
    except OSError:
        return []


def _link(path: str) -> str | None:
    try:
        return os.path.basename(os.readlink(path))
    except OSError:
        return None


def _uname() -> dict:
    return {"release": platform.release(), "machine": platform.machine(), "node": socket.gethostname()}


def _affinity() -> list[int] | None:
    try:
        return sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return None


ANSWERS = {"files": _text, "names": _names, "links": _link, "exists": os.path.exists,  # each of a path
           "uname": _uname, "affinity": _affinity, "docker": _ask_docker}  # and of the machine
# What RTB reads of Docker's answer: the rest names the machine's networks and plugins
DOCKER_SAID = ("ServerVersion", "NCPU", "MemTotal", "KernelVersion", "OperatingSystem", "Architecture", "CgroupVersion",
               "CgroupDriver")


class Files:
    """What the machine says of itself now, every question put through `answer`. A missing or unreadable file is None,
    and a missing directory empty."""

    def answer(self, kind: str, *path: str):
        return ANSWERS[kind](*path)

    def text(self, path: str) -> str | None:
        return self.answer("files", path)

    def names(self, path: str) -> list[str]:
        return self.answer("names", path) or []

    def link(self, path: str) -> str | None:
        """The last name of what a symbolic link points to (a device's driver, a DRM card's device)."""
        return self.answer("links", path)

    def exists(self, path: str) -> bool:
        return bool(self.answer("exists", path))

    def uname(self) -> dict:
        return self.answer("uname")

    def affinity(self) -> list[int] | None:
        return self.answer("affinity")

    def docker(self) -> Answered | Absent | Unanswered:
        return self.answer("docker")


class Recording(Files):
    """The same, each question asked once and its answer kept."""

    def __init__(self) -> None:
        self.kept: dict[tuple, object] = {}

    def answer(self, kind: str, *path: str):
        if (kind, *path) not in self.kept:
            self.kept[kind, *path] = super().answer(kind, *path)
        return self.kept[kind, *path]

    def capture(self, what: str) -> dict:
        """Everything read so far, for `Captured`. It is made to be shown, so the host's name, and that of the
        application whose scope this process ran in, are replaced."""
        out: dict = {"what": what}
        for (kind, *path), said in self.kept.items():
            if path:
                out.setdefault(kind, {})[path[0]] = said
            else:
                out[kind] = said
        docker = out["docker"]
        out["docker"] = {k: docker.value.get(k) for k in DOCKER_SAID} if isinstance(docker, Answered) else None
        out["uname"] = {**out["uname"], "node": "host"}
        return json.loads(re.sub(r"app-[^/\\\"]+?-(\d+)\.scope", r"app-shell-\1.scope", json.dumps(out)))


class Captured(Files):
    """The same from a capture: what it doesn't hold isn't there."""

    def __init__(self, capture: dict):
        self.held = capture

    def answer(self, kind: str, *path: str):
        held = self.held.get(kind)
        return (held or {}).get(*path) if path else held

    def docker(self) -> Answered | Absent:
        info = self.answer("docker")
        return Answered(info) if info else Absent("the capture has no Docker")


def ids(text: str | None) -> tuple[int, ...]:
    """The kernel's list of CPUs ("0-3,8,10-11") as numbers."""
    out: list[int] = []
    for part in (text or "").strip().split(","):
        first, dash, last = part.strip().partition("-")
        if first.isdigit() and (not dash or last.isdigit()):
            out += range(int(first), int(last if dash else first) + 1)
    return tuple(out)


def _number(text: str | None) -> int | None:
    text = (text or "").strip()
    return int(text) if text.isdigit() else None


def virtualisation(files: Files) -> str:
    """The layer between this kernel and the hardware, by the first source that names one; "none" may also be a
    hypervisor that hides itself. "hypervisor" is an x86 CPU's flag, which doesn't say which. "linuxkit" is Docker
    Desktop's VM."""
    release = files.uname()["release"]
    if wsl(release):
        return "wsl2" if "wsl2" in release.lower() else "wsl"
    kind = (files.text("/sys/hypervisor/type") or "").strip().lower()
    if kind:
        return kind
    clocks = (files.text("/sys/devices/system/clocksource/clocksource0/available_clocksource") or "").lower()
    for needle, name in CLOCKS:
        if needle in clocks:
            return name
    product = (files.text(f"{DMI}/product_name") or "").strip().lower()
    names = " ".join((files.text(f"{DMI}/{k}") or "").strip().lower()
                     for k in ("sys_vendor", "product_name", "board_vendor", "bios_vendor"))
    for needle, name in DMI_NAMES:
        if needle in names and not (needle == "amazon ec2" and product.endswith(".metal")):
            return name
    tree = (files.text("/sys/firmware/devicetree/base/hypervisor/compatible") or "").lower()
    for name in ("kvm", "xen", "vmware"):
        if name in tree:
            return name
    if " hypervisor" in _flags(files):
        return "hypervisor"
    for name in ("linuxkit", "orbstack"):
        if name in release.lower():
            return name
    return "none"


def _flags(files: Files) -> str:
    for line in (files.text("/proc/cpuinfo") or "").splitlines():
        if line.startswith(("flags", "Features")):
            return " " + line.partition(":")[2].strip()
    return ""


def of(files: Files) -> "Linux":
    under = virtualisation(files)
    if wsl(files.uname()["release"]):
        return Wsl2(files, under)
    return Linux(files, under) if under == "none" else Guest(files, under)


class Linux(Host):
    kind = "linux"
    posix = True
    linux = True

    def __init__(self, files: Files, under: str = "none"):
        self.files, self._under = files, under

    def name(self) -> str:
        return self.files.uname()["node"]

    @property
    def machine(self) -> str:
        return self.files.uname()["machine"]

    def release(self) -> str:
        return self.files.uname()["release"]

    def os_name(self) -> str:
        for line in (self.files.text("/etc/os-release") or "").splitlines():
            if line.startswith("PRETTY_NAME="):
                return line.partition("=")[2].strip().strip('"')
        return f"Linux {self.release()}"

    def model(self) -> str | None:
        vendor, product = ((self.files.text(f"{DMI}/{k}") or "").strip() for k in ("sys_vendor", "product_name"))
        if product:
            return product if not vendor or product.lower().startswith(vendor.lower()) else f"{vendor} {product}"
        tree = (self.files.text("/sys/firmware/devicetree/base/model") or "").strip("\0 \n")
        return tree or vendor or None

    def _cpuinfo(self) -> dict[int, dict[str, str]]:
        out: dict[int, dict[str, str]] = {}
        for stanza in (self.files.text("/proc/cpuinfo") or "").split("\n\n"):
            fields = {k.strip(): v.strip() for k, _, v in (line.partition(":") for line in stanza.splitlines()) if k.strip()}
            if fields.get("processor", "").isdigit():
                out[int(fields["processor"])] = fields
        return out

    def _kinds(self, info: dict[int, dict[str, str]]) -> dict[int, str]:
        kinds: dict[int, str] = {}
        for pmu, kind in HYBRID.items():
            for cpu in ids(self.files.text(f"/sys/devices/{pmu}/cpus")):
                kinds[cpu] = kind
        for cpu, fields in info.items():
            if cpu not in kinds and "CPU part" in fields:
                try:
                    implementer, part = int(fields.get("CPU implementer", "0"), 16), int(fields["CPU part"], 16)
                except ValueError:
                    continue
                named = ARM_PARTS.get(part) if implementer == 0x41 else None
                kinds[cpu] = named or f"implementer {implementer:#x} part {part:#x}"
        return kinds

    def cpus(self) -> list[Cpu]:
        info = self._cpuinfo()
        kinds = self._kinds(info)
        found = sorted(int(n[3:]) for n in self.files.names(CPU) if n.startswith("cpu") and n[3:].isdigit())
        online = set(ids(self.files.text(f"{CPU}/online"))) or set(found) or set(info)
        out = []
        for i in found or sorted(info):
            here = f"{CPU}/cpu{i}"
            core = (ids(self.files.text(f"{here}/topology/thread_siblings_list"))
                    or ids(self.files.text(f"{here}/topology/core_cpus_list")) or (i,))
            out.append(Cpu(i, online=i in online, core=core,
                           package=_number(self.files.text(f"{here}/topology/physical_package_id")),
                           capacity=_number(self.files.text(f"{here}/cpu_capacity")),
                           max_khz=_number(self.files.text(f"{here}/cpufreq/cpuinfo_max_freq")), kind=kinds.get(i)))
        return out

    def cpu_model(self) -> str | None:
        info = self._cpuinfo()
        names = list(dict.fromkeys(f["model name"] for f in info.values() if f.get("model name")))
        if not names:  # ARM's /proc/cpuinfo names no model: its cores' kinds, the fastest class first
            names = list(dict.fromkeys(c.kind for c in self.classes() if c.kind))
        return ", ".join(names) or None

    def usable(self) -> Usable:
        online = tuple(c.index for c in self.cpus() if c.online)
        allowed = self.files.affinity()
        limits = self._cgroup()
        return Usable(online, online if allowed is None else tuple(allowed), limits["cpuset"], limits["quota"])

    def _cgroup(self) -> dict:
        """Its cgroup's limits under cgroup v2, up to the root: the nearest CPU set, and the tightest limits of CPUs and
        bytes."""
        out: dict = {"cpuset": None, "quota": None, "memory": None}
        path = None
        for line in (self.files.text("/proc/self/cgroup") or "").splitlines():
            hierarchy, _, rest = line.partition(":")
            controllers, _, where = rest.partition(":")
            if hierarchy == "0" and not controllers:
                path = where.strip()
        if path is None or not self.cgroup_v2():
            return out
        node = path.rstrip("/")
        while True:
            if out["cpuset"] is None:
                out["cpuset"] = ids(self.files.text(f"{CGROUP}{node}/cpuset.cpus.effective")) or None
            quota, _, period = (self.files.text(f"{CGROUP}{node}/cpu.max") or "").strip().partition(" ")
            if quota.isdigit() and period.isdigit() and int(period):
                cur_q = float("inf") if out["quota"] is None else out["quota"]
                out["quota"] = min(cur_q, int(quota) / int(period))
            limit = _number(self.files.text(f"{CGROUP}{node}/memory.max"))
            if limit is not None:
                cur_m = limit if out["memory"] is None else out["memory"]
                out["memory"] = min(cur_m, limit)
            if not node:
                return out
            node = node.rpartition("/")[0]

    def _interrupts(self) -> tuple[tuple[int, ...], dict[int, tuple[list[int], str]]]:
        """/proc/interrupts: the CPUs its columns are, and each numbered line's counts by column and its name."""
        lines = (self.files.text("/proc/interrupts") or "").splitlines()
        if not lines:
            return (), {}
        columns = tuple(int(name[3:]) for name in lines[0].split() if name.startswith("CPU") and name[3:].isdigit())
        rows: dict[int, tuple[list[int], str]] = {}
        for line in lines[1:]:
            label, _, rest = line.partition(":")
            fields = rest.split()
            if label.strip().isdigit() and len(fields) >= len(columns) and all(f.isdigit() for f in fields[:len(columns)]):
                rows[int(label)] = ([int(f) for f in fields[:len(columns)]], " ".join(fields[len(columns):]))
        return columns, rows

    def gpu_interrupts(self) -> list[GpuInterrupts]:
        columns, rows = self._interrupts()

        def line(number: int) -> Irq:
            counts, name = rows.get(number, ([], ""))
            return Irq(number, name, sum(counts), tuple(cpu for cpu, n in zip(columns, counts) if n),
                       ids(self.files.text(f"/proc/irq/{number}/smp_affinity_list")),
                       ids(self.files.text(f"/proc/irq/{number}/effective_affinity_list")))

        found: dict[str, GpuInterrupts] = {}
        for address in self.files.names(PCI):
            if not (self.files.text(f"{PCI}/{address}/class") or "").strip().lower().startswith("0x03"):
                continue  # the display class: VGA, 3D and other display controllers
            numbers = sorted(int(n) for n in self.files.names(f"{PCI}/{address}/msi_irqs") if n.isdigit())
            if not numbers:  # no MSI: its one legacy line, where it has one
                legacy = _number(self.files.text(f"{PCI}/{address}/irq"))
                numbers = [legacy] if legacy else []
            found[address] = GpuInterrupts(address, self.files.link(f"{PCI}/{address}/driver"),
                                           (self.files.text(f"{PCI}/{address}/vendor") or "").strip() or None,
                                           tuple(line(n) for n in numbers))
        for card in self.files.names("/sys/class/drm"):
            if not re.fullmatch(r"card\d+", card):
                continue
            device = self.files.link(f"/sys/class/drm/{card}/device")
            if not device or device in found:
                continue
            driver = self.files.link(f"/sys/class/drm/{card}/device/driver")
            mine = [n for n, (_, name) in sorted(rows.items()) if device in name or (driver and any(
                word == driver or word.startswith((f"{driver}-", f"{driver}_")) for word in re.split(r"[,\s]+", name)))]
            if mine:  # a GPU that isn't a PCI device, by the lines that carry its name; a plain framebuffer has none
                found[device] = GpuInterrupts(device, driver, None, tuple(line(n) for n in mine))
        return list(found.values())

    def memory(self) -> Memory:
        kb = {}
        for line in (self.files.text("/proc/meminfo") or "").splitlines():
            key, _, rest = line.partition(":")
            if key in ("MemTotal", "MemAvailable") and rest.split()[:1] and rest.split()[0].isdigit():
                kb[key] = int(rest.split()[0])
        if len(kb) < 2:
            raise OSError("/proc/meminfo gave no MemTotal and MemAvailable")
        limit = self._cgroup()["memory"]
        return Memory(kb["MemTotal"] / 2**20, kb["MemAvailable"] / 2**20, "MemAvailable",
                      None if limit is None else limit / 2**30)

    def virtualisation(self) -> str:
        return self._under

    def in_container(self) -> bool:
        return self.files.exists("/.dockerenv") or self.files.exists("/run/.containerenv")

    def psi(self) -> bool:
        return self.files.text("/proc/pressure/cpu") is not None  # there and readable: a kernel booted psi=0 refuses the read

    def cgroup_v2(self) -> bool:
        return self.files.text(f"{CGROUP}/cgroup.controllers") is not None  # the one tree, mounted where Docker looks

    def wsl_gpu(self) -> bool:
        return self.files.exists("/dev/dxg")

    def _docker_info(self) -> Answered | Absent | Unanswered:
        return self.files.docker()


class Guest(Linux):
    """Linux in a virtual machine that isn't WSL2's. Its CPUs' classes and its GPU's interrupts are what it is shown."""

    kind = "guest"


class Wsl2(Guest):
    """A Linux guest of Hyper-V under Windows. Every WSL distribution and Docker's engine share its clock and cgroup
    tree."""

    kind = "wsl2"
    wsl = True
