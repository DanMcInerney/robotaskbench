"""Linux's hosts (the package's text): the machine itself (`Linux`), a guest of Hyper-V under Windows (`Wsl2`) and a
guest of any other hypervisor (`Guest`). All three read the same files of /proc and /sys, through `Files`, and a
guest sees less in them: `of` tells which this is.

`Files` is the machine as it is now. `Recording` is the same, keeping every answer, which `capture` gives as plain
data; `Captured` answers from such data, so what RTB would believe on a machine can be read anywhere (the fixtures of
tests/test_machine.py: a Spark as captured, a WSL2 guest and a cloud's KVM guest as written from what those show).

What is read, and where:
- **CPUs:** /sys/devices/system/cpu/cpu*/ (`topology/thread_siblings_list`, `cpu_capacity`,
  `cpufreq/cpuinfo_max_freq`) and /sys/devices/system/cpu/online; a CPU's kind from /proc/cpuinfo's part numbers on
  ARM (`ARM_PARTS`), and on an x86 hybrid from the kernel's own lists (/sys/devices/cpu_core/cpus, cpu_atom,
  cpu_lowpower).
- **What this process may use:** its affinity (`sched_getaffinity`), and its cgroup's CPU set and limits
  (/proc/self/cgroup, then /sys/fs/cgroup/<its path>/ and each cgroup above it).
- **A GPU's interrupts:** the PCI devices of the display class (/sys/bus/pci/devices/*/class, 0x03....) and their
  lines (`msi_irqs/`, else `irq`); a GPU that isn't a PCI device (a system-on-chip's) by the lines that carry its
  DRM device's or its driver's name. Each line's counts by CPU are /proc/interrupts', and where it is sent
  /proc/irq/<n>/'s (`smp_affinity_list`, `effective_affinity_list`).
- **Memory:** /proc/meminfo, and the cgroup's `memory.max`.
- **The layer under the kernel** (`virtualisation`): none of it needs privilege, so a hypervisor that hides itself
  from all of these reads as none.
"""

from __future__ import annotations

import json
import os
import platform
import re
import socket

from . import (ARCHES, Absent, Answered, Cpu, GpuInterrupts, Host, Irq, Memory, Unanswered, Usable, _ask_docker, wsl)

CPU = "/sys/devices/system/cpu"
CGROUP = "/sys/fs/cgroup"
PCI = "/sys/bus/pci/devices"
DMI = "/sys/class/dmi/id"
HYBRID = {"cpu_core": "core", "cpu_atom": "atom", "cpu_lowpower": "lowpower"}  # an x86 hybrid's PMUs, each with its CPUs
# ARM's own cores by MIDR part number (implementer 0x41), as `lscpu` names them; another is named by its numbers
ARM_PARTS = {0xd03: "Cortex-A53", 0xd05: "Cortex-A55", 0xd07: "Cortex-A57", 0xd08: "Cortex-A72", 0xd09: "Cortex-A73",
             0xd0a: "Cortex-A75", 0xd0b: "Cortex-A76", 0xd0c: "Neoverse-N1", 0xd0d: "Cortex-A77", 0xd40: "Neoverse-V1",
             0xd41: "Cortex-A78", 0xd44: "Cortex-X1", 0xd46: "Cortex-A510", 0xd47: "Cortex-A710", 0xd48: "Cortex-X2",
             0xd49: "Neoverse-N2", 0xd4d: "Cortex-A715", 0xd4e: "Cortex-X3", 0xd4f: "Neoverse-V2", 0xd80: "Cortex-A520",
             0xd81: "Cortex-A720", 0xd82: "Cortex-X4", 0xd84: "Neoverse-V3", 0xd85: "Cortex-X925", 0xd87: "Cortex-A725"}
# A guest's firmware names its hypervisor (/sys/class/dmi/id): the first of these found in its vendor and product
# names, in this order. A cloud's own name says KVM where its guests are KVM's (EC2's Nitro, Google's).
DMI_NAMES = (("kvm", "kvm"), ("qemu", "qemu"), ("vmware", "vmware"), ("virtualbox", "virtualbox"), ("innotek", "virtualbox"),
             ("xen", "xen"), ("parallels", "parallels"), ("bhyve", "bhyve"), ("apple virtualization", "apple"),
             ("hyper-v", "hyperv"), ("virtual machine", "hyperv"), ("google compute engine", "kvm"),
             ("amazon ec2", "kvm"), ("openstack", "kvm"), ("digitalocean", "kvm"), ("hetzner", "kvm"))
CLOCKS = (("kvm-clock", "kvm"), ("hyperv_clocksource", "hyperv"), ("xen", "xen"))  # a guest's paravirtual clock names it


class Files:
    """The machine's own files and the few things beside them, as they are now. A file that isn't there, or can't be
    read, is None, and a directory that isn't there is empty."""

    def text(self, path: str) -> str | None:
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                return f.read()
        except (OSError, ValueError):
            return None

    def first(self, path: str) -> str | None:
        """A file's first line alone (/proc/stat's, whose other lines are as long as the machine is large)."""
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                return f.readline()
        except (OSError, ValueError):
            return None

    def names(self, path: str) -> list[str]:
        try:
            return sorted(os.listdir(path))
        except OSError:
            return []

    def link(self, path: str) -> str | None:
        """The last name of what a symbolic link points to (a device's driver, a DRM card's device)."""
        try:
            return os.path.basename(os.readlink(path))
        except OSError:
            return None

    def exists(self, path: str) -> bool:
        return os.path.exists(path)

    def uname(self) -> dict:
        """The kernel's release, the architecture and the host's name."""
        return {"release": platform.release(), "machine": platform.machine(), "node": socket.gethostname()}

    def affinity(self) -> list[int] | None:
        """The CPUs this process's scheduler mask names; None where it can't be asked."""
        try:
            return sorted(os.sched_getaffinity(0))
        except (AttributeError, OSError):
            return None

    def docker(self) -> Answered | Absent | Unanswered:
        return _ask_docker()


class Recording(Files):
    """`Files`, keeping every answer it gave, each as it first was: `capture` is all of them."""

    def __init__(self) -> None:
        self.kept: dict = {"files": {}, "names": {}, "links": {}, "exists": {}}

    def _once(self, kind: str, key: str, read):
        if key not in self.kept[kind]:
            self.kept[kind][key] = read()
        return self.kept[kind][key]

    def text(self, path: str) -> str | None:
        return self._once("files", path, lambda: Files.text(self, path))

    def first(self, path: str) -> str | None:
        return self._once("files", path, lambda: Files.first(self, path))  # kept as the whole of what was read of it

    def names(self, path: str) -> list[str]:
        return self._once("names", path, lambda: Files.names(self, path))

    def link(self, path: str) -> str | None:
        return self._once("links", path, lambda: Files.link(self, path))

    def exists(self, path: str) -> bool:
        return self._once("exists", path, lambda: Files.exists(self, path))

    def uname(self) -> dict:
        if "uname" not in self.kept:
            self.kept["uname"] = Files.uname(self)
        return self.kept["uname"]

    def affinity(self) -> list[int] | None:
        if "affinity" not in self.kept:
            self.kept["affinity"] = Files.affinity(self)
        return self.kept["affinity"]

    def docker(self) -> Answered | Absent | Unanswered:
        said = Files.docker(self)
        if isinstance(said, Answered):  # only what RTB reads of it: the rest names the machine's networks and plugins
            said = Answered({k: said.value.get(k) for k in ("ServerVersion", "NCPU", "MemTotal", "KernelVersion",
                                                            "OperatingSystem", "Architecture", "CgroupVersion",
                                                            "CgroupDriver")})
        self.kept["docker"] = said.value if isinstance(said, Answered) else None
        return said

    def capture(self, what: str) -> dict:
        """Everything read so far, as plain data for `Captured`, with `what` saying where it is from. A capture is
        made to be kept and shown (a test's fixture, a report of a machine RTB misreads), so it says nothing of whose
        machine it is: the host's name is `host`, and the name of the application whose scope this process ran in
        (its cgroup's last part, `app-NAME-PID.scope`) is `shell`, wherever a path has it. Nothing RTB reads of a
        machine depends on either."""
        kept = {"what": what, **{k: self.kept.get(k) for k in ("uname", "affinity", "docker", "files", "names", "links",
                                                                 "exists")}}
        if isinstance(kept["uname"], dict) and kept["uname"].get("node"):
            kept["uname"] = {**kept["uname"], "node": "host"}
        return json.loads(re.sub(r"app-[^/\\\"]+?-(\d+)\.scope", r"app-shell-\1.scope", json.dumps(kept)))


class Captured(Files):
    """A machine as a capture holds it (`Recording.capture`, or the same written by hand): what the capture doesn't
    hold isn't there."""

    def __init__(self, capture: dict):
        self.held = capture

    def text(self, path: str) -> str | None:
        return (self.held.get("files") or {}).get(path)

    def first(self, path: str) -> str | None:
        text = self.text(path)
        return None if text is None else text.partition("\n")[0]

    def names(self, path: str) -> list[str]:
        return list((self.held.get("names") or {}).get(path) or [])

    def link(self, path: str) -> str | None:
        return (self.held.get("links") or {}).get(path)

    def exists(self, path: str) -> bool:
        return bool((self.held.get("exists") or {}).get(path)) or self.text(path) is not None

    def uname(self) -> dict:
        return dict(self.held["uname"])

    def affinity(self) -> list[int] | None:
        return self.held.get("affinity")

    def docker(self) -> Answered | Absent | Unanswered:
        info = self.held.get("docker")
        return Answered(info) if info else Absent("the capture has no Docker")


def ids(text: str | None) -> tuple[int, ...]:
    """The kernel's list of CPUs ("0-3,8,10-11") as numbers; nothing from nothing."""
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
    """The layer between this kernel and the hardware, by the first of these that names one: a WSL kernel's own name
    ("wsl2", or "wsl" for one that doesn't say which); /sys/hypervisor/type ("xen"); a paravirtual clock among the
    kernel's clock sources (`CLOCKS`); the firmware's vendor and product names (`DMI_NAMES`; an EC2 machine named
    `.metal` is the hardware itself); a device tree's hypervisor node; an x86 CPU's `hypervisor` flag, which says one
    is there and not which ("hypervisor"); the kernel's name where a VM's maker builds its own ("linuxkit", Docker
    Desktop's; "orbstack"). With none of them, "none"."""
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
    """The first CPU's flags (x86's `flags`, ARM's `Features`), a space before each."""
    for line in (files.text("/proc/cpuinfo") or "").splitlines():
        if line.startswith(("flags", "Features")):
            return " " + line.partition(":")[2].strip()
    return ""


def of(files: Files) -> "Linux":
    """The Linux host `files` are a machine's: `Wsl2` by its kernel's name, `Guest` under any other hypervisor
    (`virtualisation`), else `Linux`, the machine itself."""
    under = virtualisation(files)
    if wsl(files.uname()["release"]):
        return Wsl2(files, under)
    return Linux(files, under) if under == "none" else Guest(files, under)


class Linux(Host):
    """Linux on the machine itself (the package's text): every fact from `files`."""

    kind = "linux"
    posix = True
    linux = True

    def __init__(self, files: Files, under: str = "none"):
        self.files, self._under = files, under

    # ---- which machine

    def name(self) -> str:
        return self.files.uname()["node"]

    @property
    def machine(self) -> str:
        return self.files.uname()["machine"]

    @property
    def arch(self) -> str:
        return ARCHES.get(self.machine.lower(), self.machine.lower())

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

    # ---- its CPUs

    def _cpuinfo(self) -> dict[int, dict[str, str]]:
        """/proc/cpuinfo's lines for each processor, by its number."""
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
        """This process's cgroup's limits under cgroup v2: its CPU set (the nearest above it that names one), and the
        tightest CPU-time limit (`cpu.max`, in CPUs) and memory limit (`memory.max`, in bytes) from it up to the root;
        each None with none. In a container the root is the container's own cgroup, so these are its limits."""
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
        """/proc/interrupts: the CPUs its columns are, and each numbered line's counts by column and its name (its
        chip, its number there, its trigger and the drivers that asked for it)."""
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

    def cpu_times(self) -> tuple[int, int]:
        first = (self.files.first("/proc/stat") or "").split()
        if len(first) < 9 or first[0] != "cpu":
            raise OSError("/proc/stat gave no line of the machine's CPU time")
        user, nice, system, idle, iowait, irq, softirq, steal = (int(v) for v in first[1:9])
        busy = user + nice + system + irq + softirq + steal  # a VM's stolen time was busy for the machine
        return busy, busy + idle + iowait

    # ---- its memory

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

    # ---- what it runs under

    def virtualisation(self) -> str:
        return self._under

    def in_container(self) -> bool:
        """Whether this process is in a container (Docker's or Podman's mark at its root): what it reads of the
        machine is then the container's view, its own name and its own cgroup's limits."""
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
    """Linux in a virtual machine that isn't WSL2's (the package's text): the same reading, of what its hypervisor
    shows it. Its CPUs are virtual ones, so their classes and its GPU's interrupt lines are the guest's view."""

    kind = "guest"


class Wsl2(Guest):
    """A Linux guest of Hyper-V under Windows (the package's text), by its kernel's name (`wsl`). Its clock is the one
    every WSL distribution and Docker's engine share, and so is its cgroup tree (rtb/install/doctor.py)."""

    kind = "wsl2"
    wsl = True
