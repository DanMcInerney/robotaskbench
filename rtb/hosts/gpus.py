"""The machine's GPUs, of any vendor, and which of them, or the CPU, draws a camera.

Until 29 November 2026 a robot's camera was drawn only on an NVIDIA GPU: a software renderer was refused by name, an
allowlist of NVIDIA's library names stood for "a GPU", a container got `--gpus all`, and nothing chose which GPU. That
refusal, not any machine, kept camera robots off a Mac, a CI runner and a laptop without an NVIDIA card: Mesa's
llvmpipe draws the house's camera in 98 ms on a Spark's cores, 186 ms as production draws it, inside the 200 ms that
5 pictures a second allow. So the CPU may draw, and what drew is never
silent: every camera's report names it (rtb/render/camera.py).

- **`gpus()`**: what the machine shows, in an order that stays put, each a `Gpu` with its `index` here (what `gpu:<k>`
  names and a trial's room carries, rtb/keeper/). First NVIDIA's, as `nvidia-smi` lists them (its index, name,
  driver and memory), then every other device of `/sys/class/drm` that has a render node, with its PCI vendor, its
  kernel driver and its nodes in `/dev/dri`. A device with no render node draws nothing (a boot framebuffer, a
  server's management chip) and is left out. Under WSL2 (`/dev/dxg`) a GPU is reached through Direct3D 12 whatever
  made it, so its vendor here is `d3d12`: NVIDIA's by `nvidia-smi`, else the one adapter Mesa's d3d12 driver takes
  by default (WSL shows no list of them outside its own libraries).
- **The setting**, `RTB_CAMERA_DEVICE`: `auto` (the default: a GPU where the machine has one that draws, of NVIDIA,
  Intel, AMD or through Direct3D 12; else the CPU), `cpu`, `gpu` (a GPU, and an error where there is none), or
  `gpu:<k>` (that one, of any vendor: a virtual machine's or a phone chip's GPU is `other`, and is used only when
  named). `auto` chooses from what the machine lists, once, before anything is drawn: it never falls from a GPU to
  the CPU. A GPU that was chosen and comes up as a software renderer is an error by name (rtb/render/gl.py's
  `CpuRendering`): that silent fall, WSL2's d3d12 to llvmpipe, is what the rule of 5 November was right about.
- **A container's GPU** (`container_args`): one GPU, or none. NVIDIA's own driver by `--gpus device=<k>` (the
  container toolkit); any other by its `/dev/dri` nodes, for the Mesa in the world's image; under WSL2 `/dev/dxg` and
  WSL's libraries, as since 5 November. The container is told what it was given (`RTB_CAMERA_DEVICE`, and the GPU
  itself in `RTB_CAMERA_GPU`), since from inside it cannot tell the machine's second GPU from its first. A renderer's
  container is given its device so (rtb/render/start.py); a world's draws nothing and is given none.
- **The CPU's cost** (`cpu_threads`): a renderer on the CPU draws with llvmpipe's rasteriser threads, `LP_NUM_THREADS`
  of them, which RTB sets (unset, llvmpipe takes every core), and a container is told the host's count
  (`RTB_CAMERA_THREADS`). Until 1 December 2026 each world drew its own camera, and its allowance counted them; a
  tree's renderer is now one of the machine's other programs to the keeper (rtb/keeper/room.py).

Verified on a DGX Spark (ARM64, one NVIDIA GB10, driver 580.178.04, 29 November 2026): the listing, `--gpus
device=0`, and the CPU. Written from the drivers' documentation and tested only against faked listings: Intel and AMD
on native Linux, a machine with two NVIDIA GPUs, and WSL2, whose NVIDIA arguments are those of 5 November unchanged.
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
GIVEN = "RTB_CAMERA_GPU"  # a harness's word to its container: the one GPU it was given, a `Gpu` as JSON
THREADS = "RTB_CAMERA_THREADS"
CPU = "cpu"
SMI_S = 20.0  # for `nvidia-smi` to list the GPUs, at most
PCI_VENDORS = {0x10de: "nvidia", 0x8086: "intel", 0x1002: "amd", 0x1022: "amd"}
DRAWING = ("nvidia", "intel", "amd", "d3d12")  # the vendors `auto` chooses among; any other only by name
# llvmpipe's rasteriser threads for a camera on the CPU, the count every figure of 28 November was measured at
# (soft_render.txt): the house's picture as production draws it took 186 ms and 0.40 CPU-seconds with 4, and 8 were
# no faster (204 ms against 214 ms at 1280 x 720, for 0.72 CPU-seconds against 0.55). Unset, llvmpipe takes a thread
# for every core of the machine, beside the world it draws for.
CPU_THREADS = 4
SYS_DRM, DEV = Path("/sys/class/drm"), Path("/dev")
PCI_IDS = (Path("/usr/share/misc/pci.ids"), Path("/usr/share/hwdata/pci.ids"))
# WSL2's GPU in a container, beside the device itself: its libraries (Direct3D 12's, and the user-mode driver the
# GPU's Windows driver puts there), read-only, and Mesa's d3d12 driver asked for by name, so that a d3d12 that cannot
# start fails rather than falls to llvmpipe. The world image has /usr/lib/wsl/lib in its LD_LIBRARY_PATH
# (docker/world.Dockerfile).
WSL_ARGS = ["-v", "/usr/lib/wsl:/usr/lib/wsl:ro", "-e", "GALLIUM_DRIVER=d3d12"]
# and on NVIDIA's adapter rather than another (an integrated GPU WSL shows too)
WSL_NVIDIA_ARGS = ["-e", "MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA"]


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
    """The machine's GPUs (the module's text), looked for once a process; `fresh` looks again. An `nvidia-smi` that
    doesn't answer is asked again, and then `NoAnswer` (rtb/hosts/room.py's `sure`): a slow one never stands for a
    machine with no GPU."""
    global _FOUND
    if _FOUND is None or fresh:
        _FOUND = _look()
    return list(_FOUND)


def _look() -> list[Gpu]:
    smi, drm = sure(_nvidia_smi) or [], _drm()
    if (DEV / "dxg").exists():  # WSL2: every GPU through Direct3D 12 (the module's text)
        node = (str(DEV / "dxg"),)
        found = [Gpu(0, "d3d12", row["name"], "dxg", node, row["memory_gb"], row["smi"], row["version"]) for row in smi]
        found = found or [Gpu(0, "d3d12", "Direct3D 12's default adapter", "dxg", node, None)]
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
    """The devices of `/sys/class/drm` with a render node that this process has in `/dev/dri` (a container has only
    those it was given), in the nodes' order."""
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


# ------------------------------------------------------------------------------------------------ the choice

def asked() -> str:
    """The setting: `auto`, `cpu`, `gpu` or `gpu:<k>`."""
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


def candidates(found: list[Gpu] | None = None) -> list[Gpu]:
    """The GPUs a camera here may draw on under the setting, in the machine's order, any one of them as good as
    another; none means the CPU. A GPU asked for that the machine doesn't show is an error by name, never the CPU."""
    said, held = asked(), given()
    if said == CPU:
        return []
    found = ([held] if held is not None else gpus()) if found is None else found
    if said.startswith("gpu:"):
        named = [g for g in found if g.index == int(said[4:])]
        if not named:
            raise NoSuchDevice(f"{SETTING}={said} names no GPU of this machine, which shows "
                               f"{', '.join(map(str, found)) or 'none'}: name one of those, or set {SETTING}=cpu to "
                               "draw the camera on the CPU")
        return named
    drawing = [g for g in found if g.vendor in DRAWING]
    if said == "gpu" and not drawing:
        others = [g for g in found if g.vendor not in DRAWING]
        raise NoSuchDevice(f"{SETTING}=gpu asks for a GPU and this machine shows none that draws (nvidia-smi, "
                           f"/dev/dri and /dev/dxg were looked at): set {SETTING}=cpu, or auto, to draw the camera on "
                           "the CPU" + (f", or name one of {', '.join(map(str, others))}" if others else ""))
    return drawing


def chosen(found: list[Gpu] | None = None) -> str:
    """What a camera started here draws on, told nothing else: `cpu`, or the first GPU it may use, `gpu:<k>`."""
    may = candidates(found)
    return may[0].device if may else CPU


def named(device: str) -> Gpu | None:
    """The GPU a device's name stands for (`gpu:<k>`), None for the CPU: the one this container was given, else the
    machine's."""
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


# --------------------------------------------------------------------------------------------- the CPU's cost

def cpu_threads() -> int:
    """The rasteriser threads of a renderer on the CPU (`CPU_THREADS`; `RTB_CAMERA_THREADS` sets another count): what
    RTB gives llvmpipe as `LP_NUM_THREADS` wherever a renderer opens a context (rtb/render/gl.py), on the host or in a
    container, which is told the host's count (`container_args`)."""
    return max(1, int(os.environ.get(THREADS) or CPU_THREADS))


# ------------------------------------------------------------------------------------------------ a container's

def in_container(gpu: Gpu, wsl2: bool = False) -> Gpu:
    """`gpu` as the container given it sees it: the only one there, so nvidia-smi's first, and on a Docker whose
    kernel is WSL2's a Direct3D 12 device whatever the host called it (a Windows host lists it by nvidia-smi alone)."""
    smi = None if gpu.smi is None else 0
    if wsl2 or gpu.driver == "dxg":
        return replace(gpu, vendor="d3d12", driver="dxg", nodes=("/dev/dxg",), smi=smi)
    return replace(gpu, smi=smi)


def container_args(gpu: Gpu | None, wsl2: bool = False) -> list[str]:
    """`docker run` arguments that give a renderer's container the one GPU it draws on, or none (`gpu` None: the CPU,
    with the host's count of its threads, `RTB_CAMERA_THREADS`, which the container's renderer gives llvmpipe: until
    30 November 2026 a container was given `LP_NUM_THREADS`, which its renderer overwrote with its own default, so
    a host that counted 2 CPUs a camera had 4 threads drawing), and tell it which (the module's text). `wsl2`: the
    Docker host's kernel is WSL2's (docker_cli.py's `docker_on_wsl2`), where a GPU is reached through `/dev/dxg` and
    WSL's libraries: NVIDIA's with `--gpus all` as since 5 November (the toolkit there gives every GPU or none),
    another's by the device itself."""
    if gpu is None:
        return ["-e", f"{SETTING}={CPU}", "-e", f"{THREADS}={cpu_threads()}"]
    seen = in_container(gpu, wsl2)
    said = ["-e", f"{SETTING}={gpu.device}", "-e", f"{GIVEN}={json.dumps(asdict(seen))}"]
    if seen.driver == "dxg":
        if gpu.smi is not None:
            return ["--gpus", "all", *WSL_ARGS, *WSL_NVIDIA_ARGS, *said]
        return ["--device", "/dev/dxg", *WSL_ARGS, *said]
    if gpu.driver == "nvidia":
        return ["--gpus", f"device={gpu.smi}", *said]
    return [*(arg for node in gpu.nodes for arg in ("--device", node)), *said]


def solver_args(wsl2: bool = False, found: list[Gpu] | None = None) -> list[str]:
    """`docker run` arguments that give a solver's container every GPU of the machine that draws (`DRAWING`), for a
    learned policy of its own (rtb/box/share.py's `Share.gpu`), whatever the cameras' setting: NVIDIA's by `--gpus
    all` (the container toolkit's, with CUDA's libraries), another's by its /dev/dri nodes, under WSL2 /dev/dxg and WSL's
    libraries. A machine with none refuses the run by name before anything starts."""
    found = [g for g in (gpus() if found is None else found) if g.vendor in DRAWING]
    if not found:
        raise NoSuchDevice("the solver was to have the machine's GPUs (its share's `gpu`), and this "
                           "machine shows none (nvidia-smi, /dev/dri and /dev/dxg were looked at)")
    if wsl2:
        nvidia = any(g.smi is not None for g in found)
        return ["--gpus", "all", *WSL_ARGS] if nvidia else ["--device", "/dev/dxg", *WSL_ARGS]
    nvidia = ["--gpus", "all"] if any(g.vendor == "nvidia" for g in found) else []
    return nvidia + [arg for g in found if g.vendor != "nvidia" for node in g.nodes for arg in ("--device", node)]
