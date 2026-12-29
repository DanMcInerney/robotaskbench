"""The machine's GPUs, of any vendor, and which of them, or the CPU, draws a camera, which its report always names.

`RTB_CAMERA_DEVICE` is `auto` (a GPU of a vendor in DRAWING, else the CPU), `cpu`, `gpu` (an error where there is none)
or `gpu:<k>`, the only way to choose another vendor's. `auto` never falls from a GPU to the CPU once it has chosen.

Under Windows a container reaches every GPU through Direct3D 12 (its vendor is `d3d12`), for which Ubuntu's Mesa has no
Vulkan driver: cameras draw on the CPU there, and only a solver is given the GPU. Tested only on faked listings: Intel
and AMD on native Linux, two NVIDIA GPUs, and Windows.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from .machine import Absent, Answered, Unanswered, host
from .room import sure

SETTING = "RTB_CAMERA_DEVICE"
GIVEN = "RTB_CAMERA_GPU"  # in a container: the one GPU it was given, a `Gpu` as JSON
THREADS = "RTB_CAMERA_THREADS"
CPU = "cpu"
SMI_S = 20.0  # for `nvidia-smi` to list the GPUs, at most
PCI_VENDORS = {0x10de: "nvidia", 0x8086: "intel", 0x1002: "amd", 0x1022: "amd"}
DRAWING = ("nvidia", "intel", "amd")  # the vendors `auto` chooses among; any other but `d3d12` only by name
# llvmpipe's rasteriser threads for a camera on the CPU; unset, it takes one for every core. Measured: 8 are no faster.
CPU_THREADS = 4
SYS_DRM, DEV = Path("/sys/class/drm"), Path("/dev")
DXG = "/dev/dxg"  # WSL2's one node of every GPU
PCI_IDS = (Path("/usr/share/misc/pci.ids"), Path("/usr/share/hwdata/pci.ids"))
WSL_ARGS = ["-v", "/usr/lib/wsl:/usr/lib/wsl:ro", "-e", "GALLIUM_DRIVER=d3d12"]  # its libraries, and its OpenGL by name


class NoSuchDevice(RuntimeError):
    """The camera's device as asked for isn't on this machine, or the setting names none."""


@dataclass(frozen=True)
class Gpu:
    index: int  # on this machine: what `gpu:<k>` names
    vendor: str  # nvidia, intel, amd, d3d12 or other
    name: str
    driver: str  # the kernel's: nvidia, i915, xe, amdgpu, nouveau, dxg, ...
    nodes: tuple[str, ...]  # its device paths
    memory_gb: float | None  # None where the machine doesn't say (a GPU on the system's memory, an integrated one)
    smi: int | None = None  # nvidia-smi's index of it, where nvidia-smi lists it
    version: str | None = None  # its driver's version, where the machine says (NVIDIA's)
    bus: str | None = None  # its PCI address

    @property
    def device(self) -> str:
        return f"gpu:{self.index}"

    def __str__(self) -> str:
        memory = "" if self.memory_gb is None else f", {self.memory_gb:g} GB"
        return f"{self.device} ({self.name}, {self.driver}{f' {self.version}' if self.version else ''}{memory})"


_FOUND: list[Gpu] | None = None  # `gpus`'s, kept for the process


def gpus(fresh: bool = False) -> list[Gpu]:
    """The machine's GPUs, in an order that stays put, looked for once a process. An `nvidia-smi` that doesn't answer is
    asked again, and then `NoAnswer`: a slow one never stands for a machine with no GPU."""
    global _FOUND
    if _FOUND is None or fresh:
        _FOUND = _look()
    return list(_FOUND)


def _look() -> list[Gpu]:
    smi, drm = sure(_nvidia_smi) or [], _drm()
    wsl2 = (DEV / "dxg").exists()
    if wsl2 or host().kind == "windows":
        found = [Gpu(0, "d3d12", row["name"], "dxg", (DXG,), row["memory_gb"], row["smi"], row["version"]) for row in smi]
        if wsl2 and not found:
            found = [Gpu(0, "d3d12", "Direct3D 12's default adapter", "dxg", (DXG,), None)]
        return [replace(g, index=i) for i, g in enumerate(found)]
    own = [row for row in drm if row["driver"] == "nvidia"]  # NVIDIA's own driver's, in the bus's order
    found = []
    if smi:  # each with its nodes: the device at its PCI address, else (an address read differently) the next unmatched
        by_bus = {row["bus"]: row for row in own}
        spare = [row for row in own if row["bus"] not in {s["bus"] for s in smi}]
        for s in smi:
            row = by_bus.get(s["bus"]) or (spare.pop(0) if spare else None)
            found.append(Gpu(0, "nvidia", s["name"], "nvidia", row["nodes"] if row else (), s["memory_gb"], s["smi"],
                             s["version"], s["bus"]))
    else:  # no nvidia-smi: still the order `--gpus device=<k>` counts in
        found += [Gpu(0, "nvidia", row["name"], "nvidia", row["nodes"], row["memory_gb"], n, None, row["bus"])
                  for n, row in enumerate(own)]
    found += [Gpu(0, row["vendor"], row["name"], row["driver"], row["nodes"], row["memory_gb"], None, None, row["bus"])
              for row in drm if row["driver"] != "nvidia"]
    return [replace(g, index=i) for i, g in enumerate(found)]


def _nvidia_smi() -> Answered | Absent | Unanswered:
    """NVIDIA's GPUs as `nvidia-smi` lists them: none where it fails or finds none, which is its answer."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return Absent("there is no `nvidia-smi` on this machine")
    try:
        run = subprocess.run([exe, "--query-gpu=index,name,driver_version,memory.total,pci.bus_id",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=SMI_S,
                             **host().apart())  # one a terminal's Ctrl-C ended would say there are none
    except (OSError, subprocess.TimeoutExpired) as e:
        return Unanswered(f"`nvidia-smi` didn't list the machine's GPUs: {e}")
    rows = []
    for line in run.stdout.splitlines() if run.returncode == 0 else []:
        cells = [c.strip() for c in line.split(",")]
        if len(cells) != 5 or not cells[0].isdigit():
            continue
        index, name, version, memory, bus = cells
        try:
            memory_gb = round(float(memory) / 1024, 1)  # MiB
        except ValueError:  # [N/A]: a GPU on the system's memory (the DGX Spark's GB10)
            memory_gb = None
        rows.append({"smi": int(index), "name": name, "version": version, "memory_gb": memory_gb, "bus": _bus(bus)})
    return Answered(rows)


def _bus(address: str) -> str | None:
    """A PCI address as sysfs writes it (`000f:01:00.0`), from nvidia-smi's (`0000000F:01:00.0`)."""
    try:
        domain, bus, rest = address.strip().lower().split(":")
        return f"{int(domain, 16):04x}:{bus}:{rest}"
    except ValueError:
        return None


def _drm() -> list[dict]:
    """The devices of `/sys/class/drm` with a render node that this process has in `/dev/dri`, in the nodes' order. One
    with no render node draws nothing."""
    rows = []
    try:
        renders = sorted((p for p in SYS_DRM.iterdir() if p.name.startswith("renderD") and p.name[7:].isdigit()),
                         key=lambda p: int(p.name[7:]))
    except OSError:
        return []
    for render in renders:
        device = render / "device"
        try:
            names = sorted(p.name for p in (device / "drm").iterdir() if p.name.startswith(("card", "renderD"))
                           and "-" not in p.name)
        except OSError:
            names = [render.name]
        nodes = tuple(str(DEV / "dri" / n) for n in names if (DEV / "dri" / n).exists())
        if str(DEV / "dri" / render.name) not in nodes:
            continue
        uevent = dict(line.split("=", 1) for line in _read(device / "uevent").splitlines() if "=" in line)
        driver = uevent.get("DRIVER") or (os.path.basename(os.readlink(device / "driver"))
                                          if (device / "driver").is_symlink() else "unknown")
        ids = uevent.get("PCI_ID", "").lower().split(":")
        vendor_id, device_id = (int(ids[0], 16), int(ids[1], 16)) if len(ids) == 2 else (None, None)
        vendor = PCI_VENDORS.get(vendor_id, "other")
        vram = _read(device / "mem_info_vram_total").strip()  # amdgpu's, bytes
        rows.append({"vendor": vendor, "driver": driver, "nodes": nodes, "bus": uevent.get("PCI_SLOT_NAME"),
                     "name": _name(vendor, vendor_id, device_id, driver, uevent),
                     "memory_gb": round(int(vram) / 2**30, 1) if vram.isdigit() and int(vram) else None})
    return rows


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _name(vendor: str, vendor_id: int | None, device_id: int | None, driver: str, uevent: dict) -> str:
    """A DRM device's name: the PCI database's, where the machine has one and it knows the device; else its ids."""
    if vendor_id is None:  # not on PCI: a system-on-chip's
        return uevent.get("OF_COMPATIBLE_0") or f"{driver}'s device"
    maker = {"nvidia": "NVIDIA", "intel": "Intel", "amd": "AMD"}.get(vendor, f"vendor {vendor_id:04x}")
    for ids in PCI_IDS:
        inside = False
        for line in _read(ids).splitlines():
            if not line.startswith(("\t", "#")):
                inside = line.startswith(f"{vendor_id:04x} ")
            elif inside and line.startswith(f"\t{device_id:04x} "):
                return f"{maker} {line.split(None, 1)[1].strip()}"
    return f"{maker} {vendor_id:04x}:{device_id:04x}"


def asked() -> str:
    said = (os.environ.get(SETTING) or "auto").strip().lower()
    if said in ("auto", CPU, "gpu") or (said.startswith("gpu:") and said[4:].isdigit()):
        return said
    raise NoSuchDevice(f"{SETTING}={os.environ.get(SETTING)!r}: one of auto, cpu, gpu, or gpu:<k>, a GPU's index here "
                       "(`rtb doctor` lists them)")


def given() -> Gpu | None:
    """The one GPU this process's container was given by its harness (`container_args`), or None."""
    said = os.environ.get(GIVEN)
    if not said:
        return None
    fields = json.loads(said)
    return Gpu(**{**fields, "nodes": tuple(fields["nodes"])})


def candidates() -> list[Gpu]:
    """The GPUs a camera here may draw on under the setting; none means the CPU. A GPU asked for that the machine
    doesn't show is an error, never the CPU."""
    said, held = asked(), given()
    if said == CPU:
        return []
    found = [g for g in ([held] if held is not None else gpus()) if g.vendor != "d3d12"]
    if said.startswith("gpu:"):
        named = [g for g in found if g.index == int(said[4:])]
        if not named:
            raise NoSuchDevice(f"{SETTING}={said} names no GPU here that a camera can draw on. There is "
                               f"{', '.join(map(str, found)) or 'none'}: name one of those, or set {SETTING}=cpu to "
                               "draw the camera on the CPU")
        return named
    drawing = [g for g in found if g.vendor in DRAWING]
    if said == "gpu" and not drawing:
        others = [g for g in found if g.vendor not in DRAWING]
        raise NoSuchDevice(f"{SETTING}=gpu asks for a GPU and this machine shows none that draws (nvidia-smi and "
                           f"/dev/dri were looked at): set {SETTING}=cpu, or auto, to draw the camera on "
                           "the CPU" + (f", or name one of {', '.join(map(str, others))}" if others else ""))
    return drawing


def chosen() -> str:
    may = candidates()
    return may[0].device if may else CPU


def named(device: str) -> Gpu | None:
    """The GPU `gpu:<k>` stands for, None for the CPU: the one this container was given, else the machine's."""
    if device == CPU:
        return None
    held = given()
    if held is not None and held.device == device:
        return held
    for g in gpus():
        if g.device == device:
            return g
    raise NoSuchDevice(f"the camera was to draw on {device}, and this machine shows "
                       f"{', '.join(map(str, gpus())) or 'no GPU'}: set {SETTING} to one of those, or to cpu")


def cpu_threads() -> int:
    return max(1, int(os.environ.get(THREADS) or CPU_THREADS))


def container_args(gpu: Gpu | None) -> list[str]:
    """`docker run` arguments that give a renderer's container the one GPU it draws on, or none, and tell it which,
    since from inside it can't tell."""
    if gpu is None:
        return ["-e", f"{SETTING}={CPU}", "-e", f"{THREADS}={cpu_threads()}"]
    inside = replace(gpu, smi=None if gpu.smi is None else 0)  # the only one there
    said = ["-e", f"{SETTING}={gpu.device}", "-e", f"{GIVEN}={json.dumps(asdict(inside))}"]
    if gpu.driver == "nvidia":
        return ["--gpus", f"device={gpu.smi}", *said]
    return [*(arg for node in gpu.nodes for arg in ("--device", node)), *said]


def solver_args() -> list[str]:
    """`docker run` arguments that give a solver's container every GPU, for a learned policy of its own. A machine with
    none refuses the run before anything starts."""
    found = [g for g in gpus() if g.vendor != "other"]
    if not found:
        raise NoSuchDevice("the solver was to have the machine's GPUs (its share's `gpu`), and this "
                           "machine shows none (nvidia-smi, /dev/dri and /dev/dxg were looked at)")
    args = ["--gpus", "all"] if any(g.smi is not None or g.vendor == "nvidia" for g in found) else []
    if found[0].vendor == "d3d12":
        return [*(args or ["--device", DXG]), *WSL_ARGS]
    return args + [arg for g in found if g.vendor != "nvidia" for node in g.nodes for arg in ("--device", node)]
