"""`rtb doctor`: whether this machine can run RTB. Read-only and quick: a line for each thing RTB needs, pass, warn or
fail, and for each that isn't a pass the one thing to do about it. Exit 1 on any failure; warnings pass.

It judges a machine by what a run needs (rtb/install/needs.py), every robot's or, with `--robot`, the robots named: the
CPUs, memory and disk, the images, each robot's model and firmware, the cameras' models. A robot with no real-time
stack (the Crazyflie) needs the CPUs and memory of its solver's container and none of a stack's. What only building a world needs (Blender, Poly Haven's
assets, the people's source files) is a `note` where it is absent, never a failure: a machine that fetched what it runs
has none of them (rtb/install/setup.py). The last line is the verdict: which robots this machine is ready to run, and
for the others the one command that fetches what they lack.

Linux is what it's written for. On Windows, where RTB is developed, what Docker's VM answers is checked the same way and
what only a Linux host can say (its CPU's flags, its kernel's 32-bit programs) is left out.

Under Docker, it says how many things of RTB's are there now. A trial's things are removed by the machine's keeper,
at its end or when its owner is gone (rtb/keeper/cleaning.py).

The last section says how many trials of each robot the machine would run now, as its keeper counts them
(rtb/keeper/): by what trials of that kind were measured to use here, and from how many of them that is known. A
kind never run here is counted at the most it can use, so its count is low until its first trials have ended.
`--profile` runs those first trials before it counts (rtb/bench/profiling.py, which the command hands to
`run_doctor`: nothing here runs a trial). The section asks only once this tree's images are here: its answer comes
from the keeper's container, which starts for it and ends when idle. What the machine doesn't answer is `not
known`, by why, and stops neither the rest nor the verdict.

`--timing` adds what no look at the machine can say: each robot on the real clock, by its own reference, a few minutes in
all. The limits a real-time run must hold are each robot's own (what its makers' programs need to run on time), the same
on every machine, and on a machine that can't hold them a run comes back void, never scored. This says so before anyone pays for one. It runs no solver, so a sealed run's extra load is the
suite's to find (its sealed tests, which a paid run requires).
"""

from __future__ import annotations

import errno
import importlib.util
import json
import math
import os
import platform
import shutil
import struct
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal

from ..blender import blender_exe
from ..core.paths import cache_root
from ..core.ending import MachineUnready
from ..core.root import INSTALLED
from ..core.world import REPO
from ..hosts import docker_cli
from ..box.share import Share
from ..hosts.realtime.asks import DISK_CAP, ask_of
from ..keeper.room import DISK_KEEP_GB
from ..kits import sheet_for
from ..kits.wire import realtime
from . import needs
from ..hosts import machine as adapter  # `machine` here is the doctor's section of that name

MIN_DOCKER = 26  # before it, some versions answer DNS from `--internal` networks through the host (CVE-2024-29018)
BLENDER_SERIES = "5.2"  # the release every render scene is built with
PROBE = "import json; from rtb.render.gl import drawn_by; print(json.dumps(drawn_by()))"  # in the world's image
SETUP = "run `rtb setup`"
NOT_KNOWN = "not known"  # what the machine doesn't answer (the module's text)
TIME_SERVICES = ("systemd-timesyncd", "chrony", "ntp")  # the services a stock distro keeps the time with
CANT_HOLD = ("stop what else is running here and try again; if it still voids, this machine can't hold this robot's "
             "real-time limits and its runs would come back void, never scored: use a faster one")


State = Literal["pass", "note", "warn", "fail"]  # `note`: absent, and no run needs it


@dataclass(frozen=True)
class Line:
    state: State
    text: str
    fix: str = ""


def good(text: str) -> Line:
    return Line("pass", text)


def note(text: str, fix: str) -> Line:
    return Line("note", text, fix)


def warn(text: str, fix: str) -> Line:
    return Line("warn", text, fix)


def bad(text: str, fix: str) -> Line:
    return Line("fail", text, fix)


def _run(*cmd: str, timeout: float = 30.0) -> subprocess.CompletedProcess | None:
    """`cmd`'s result, or None when it isn't installed or doesn't finish."""
    try:
        return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return None


def docker_info() -> dict | None:
    """What Docker's engine says of itself, or None when it doesn't answer."""
    said = _run("docker", "info", "--format", "{{json .}}")
    if said is None or said.returncode != 0:
        return None
    try:
        info = json.loads(said.stdout)
    except ValueError:
        return None
    return info if info.get("ServerVersion") else None


# -------------------------------------------------------------------------------------------------- the machine

def machine(robots=None) -> list[Line]:
    """The CPU and the kernel: what the 32-bit x86 firmware programs need of them, for the robots that have one, and what
    the real-time gate reads, for those with a stack."""
    here = adapter.host()
    arch = platform.machine().lower()
    programs = bool(needs.firmware_builds(robots))
    if arch in ("aarch64", "arm64"):
        if not here.linux:
            return [good(f"ARM64 ({here.system})")]
        from ..hosts import x86

        emu = x86.emulator() if programs else None
        lines = [good("ARM64")] if not programs else [good(f"ARM64: the Crazyflie's and the Burger's firmware, 32-bit x86 programs, run under QEMU ({emu})")
                 if emu else warn("ARM64: no QEMU i386 emulator, which the Crazyflie's and the Burger's firmware (32-bit x86 "
                                  "programs) run under", SETUP)]
    elif arch not in ("x86_64", "amd64"):
        return [bad(f"the CPU is {arch}", "RTB runs on x86-64 and ARM64")]
    elif not here.linux:
        return [good(f"x86-64 ({here.system})")]
    elif not programs:
        lines = [good("x86-64")]
    else:
        with open("/proc/cpuinfo", encoding="ascii", errors="replace") as f:
            flags = next((line.split(":", 1)[1].split() for line in f if line.startswith("flags")), [])
        lines = [good("x86-64 with FMA3") if "fma" in flags else
                 bad("the CPU has no FMA3", "use a CPU with FMA3: the Crazyflie's firmware links a libm that needs it"),
                 ia32_emulation()]
    return [*lines, *topology_lines(here), *([pressure(), *wsl_clock()] if _stacks(robots) else [])]


def topology_lines(here) -> list[Line]:
    """Discovered CPU core classes and GPU IRQ affinity (zero per-machine configuration)."""
    lines: list[Line] = []
    if not here.linux:
        return lines
    try:
        classes = here.classes()
    except Exception:
        classes = []
    if classes:
        parts = []
        for c in classes:
            label = c.kind or f"cap {c.capacity}"
            mhz = f" @ {c.max_mhz:.0f} MHz" if c.max_mhz else ""
            parts.append(f"{len(c.cores)}x {label}{mhz}")
        lines.append(good(f"CPU classes: {', '.join(parts)}"))
    try:
        irqs = sorted(set(here.gpu_interrupt_cpus()))
        total = here.cpu_count()
    except Exception:
        irqs, total = [], 0
    if irqs and total:
        from ..keeper.__main__ import WIDE

        if len(irqs) * WIDE <= total:
            lines.append(good(f"GPU IRQ affinity: CPUs {', '.join(map(str, irqs))} isolated from trial cores"))
        else:
            lines.append(warn(f"GPU IRQs spread across {len(irqs)}/{total} CPUs: IRQ core isolation disabled",
                              "pin GPU interrupts to 1-2 cores or exclude GPU IRQs in irqbalance"))
    return lines


def pressure() -> Line:
    """Whether the kernel keeps CPU pressure (PSI), by which the real-time gate tells the machine's stalls from the
    solver's. Some distributions build it off by default."""
    return (good("the kernel reports CPU pressure (PSI)") if adapter.host().psi() else
            bad("the kernel doesn't report CPU pressure, which the real-time gate reads",
                "boot it with psi=1 on its command line (GRUB_CMDLINE_LINUX)"))


def wsl_clock() -> list[Line]:
    """On WSL, whether a time service runs. Every distro and Docker's engine share one VM clock, which WSL keeps itself, and
    a stock distro's systemd-timesyncd stepped it by about a second every 30 s: `clock_stepped`, every real-time run void
    (9 November 2026). A native Linux host's time service does no such thing."""
    if not adapter.host().wsl:
        return []
    said = {s: _run("systemctl", "is-active", s) for s in TIME_SERVICES}
    running = [s for s, answer in said.items() if answer is not None and answer.stdout.strip() == "active"]
    return [good("no time service against WSL's own clock")] if not running else [
        bad(f"{', '.join(running)} running on WSL, which moves the clock every distro shares and voids real-time runs",
            f"sudo systemctl mask --now {' '.join(running)}")]


def ia32_emulation() -> Line:
    """Whether the kernel runs a 32-bit x86 program, by running the smallest one: exit(0) by int 0x80."""
    code = bytes([0xb8, 1, 0, 0, 0, 0x31, 0xdb, 0xcd, 0x80])
    base, headers = 0x08048000, 52 + 32
    elf = (b"\x7fELF" + bytes([1, 1, 1, 0]) + bytes(8)
           + struct.pack("<HHIIIIIHHHHHH", 2, 3, 1, base + headers, 52, 0, 0, 52, 32, 1, 0, 0, 0)
           + struct.pack("<IIIIIIII", 1, 0, base, base, headers + len(code), headers + len(code), 5, 0x1000) + code)
    with tempfile.TemporaryDirectory(prefix="rtb-doctor-") as d:
        program = Path(d) / "ia32"
        program.write_bytes(elf)
        program.chmod(0o700)
        try:
            ran = subprocess.run([str(program)], capture_output=True, timeout=10)
        except OSError as e:
            if e.errno == errno.ENOEXEC:
                return bad("the kernel doesn't run 32-bit x86 programs", "boot it with ia32_emulation=1 (docs/architecture.md)")
            return warn(f"32-bit x86 programs: not checked ({e})", "let this user run a program from the temporary folder")
    return (good("the kernel runs 32-bit x86 programs") if ran.returncode == 0 else
            warn(f"32-bit x86 programs: a test program exited {ran.returncode}", "see docs/architecture.md, IA32 emulation"))


def sized(info: dict | None, robots=None) -> list[Line]:
    """The CPUs and memory Docker has, against the most one sealed trial of these robots may use, which a machine
    under them never starts: its robot's board, its world with a camera, and its solver's box, each whole (what
    the keeper counts a kind at before it has measured one); where none of them has a stack, the solver's
    container's own budget."""
    if info is None:
        return []
    cpus, gb = info["NCPU"], info["MemTotal"] / 2**30
    if found := [_asks(kit, rt)[1] for kit in needs.robots(robots) if (rt := realtime(kit)) is not None]:
        least = math.ceil(max(ask.use.world_cpus + ask.use.robot_cpus + sum(b.cpus for b in ask.boxes) for ask in found))
        need = max(ask.use.memory_gb + sum(b.memory_gb for b in ask.boxes) for ask in found)
        whose, memory = "a sealed trial at the most", f"a sealed trial with a camera may take {need:.1f} GB"
    else:
        least, need = math.ceil(Share().cpus), Share().memory_gb
        whose, memory = "a solver's box", f"a solver's box is promised {need:.1f} GB"
    return [good(f"{cpus} CPUs ({whose} needs {least})") if cpus >= least else
            bad(f"{cpus} CPUs, under the {least} of {whose}", "use a machine with more CPUs"),
            good(f"{gb:.1f} GB of memory for containers ({memory})") if gb >= need else
            bad(f"{gb:.1f} GB of memory for containers, too little: {memory}",
                "use a machine with more memory, or give Docker more of it")]


def disk(info: dict | None, images_built: bool, robots=None) -> list[Line]:
    """The free space where RTB's files go: what's left of `rtb setup` to run, or once that's done enough to run; on
    Docker's disk also what the keeper wants free to start one sealed run of these robots, whose solver may write its
    own and, on a robot it logs in to, the robot's."""
    from .setup import setup_disk_gb

    need = docker_cli.HOST_DISK_MIN_GB if images_built else setup_disk_gb(robots)
    login = DISK_CAP / 2**30 if any(rt.login for rt in _stacks(robots)) else 0.0
    stack = Share().disk_gb + login + DISK_KEEP_GB
    room = [("the checkout", shutil.disk_usage(REPO).free, need)]
    root = cache_root()
    while not root.exists():
        root = root.parent
    room.append(("the render cache", shutil.disk_usage(root).free, need))
    if info is not None:
        drive = docker_cli.desktop_drive_free()
        if drive is not None:
            room.append(("Docker's disk", drive, stack if images_built else need + stack))
        elif Path(info["DockerRootDir"]).exists():
            room.append(("Docker's disk", shutil.disk_usage(info["DockerRootDir"]).free, stack if images_built else need + stack))
    what = "to run" if images_built else "for `rtb setup`"
    lines = []
    for name, free, wanted in room:
        gb = free / 2**30
        lines.append(good(f"{gb:.0f} GB free for {name} ({wanted:.0f} GB needed {what})") if gb >= wanted else
                     bad(f"{gb:.0f} GB free for {name}, under the {wanted:.0f} GB needed {what}", "free some disk"))
    return lines


# --------------------------------------------------------------------------------------------------------- Docker

def docker(info: dict | None) -> list[Line]:
    if info is None:
        return [bad("Docker's engine doesn't answer",
                    "install Docker Engine (docs.docker.com/engine/install), start it, and let this user use it")]
    version = info["ServerVersion"]
    lines = [good(f"Docker {version}") if int(version.split(".")[0]) >= MIN_DOCKER else
             bad(f"Docker {version}, older than {MIN_DOCKER}", "update Docker Engine")]
    buildx = _run("docker", "buildx", "version")
    lines.append(good(f"buildx {buildx.stdout.split()[1]}") if buildx is not None and buildx.returncode == 0 else
                 bad("no docker buildx", "install the docker-buildx-plugin package"))
    cgroup = str(info.get("CgroupVersion"))
    lines.append(good("cgroup v2") if cgroup == "2" else
                 bad(f"cgroup v{cgroup}", "boot with cgroup v2: the real-time gate reads its files"))
    driver = info.get("Driver") or "unknown"
    io_fast = False
    if cgroup == "2":
        try:
            with open("/sys/fs/cgroup/cgroup.controllers", encoding="ascii") as f:
                io_fast = "io" in f.read().split()
        except OSError:
            pass
    lines.append(good(f"Docker storage: {driver} ({'fast cgroup v2 disk tracking' if io_fast else 'SizeRw fallback'})"))
    if adapter.wsl(info.get("KernelVersion", "")) and info.get("CgroupDriver") == "systemd":
        lines.append(warn("Docker uses systemd's cgroups on WSL, whose distros share one tree: another distro's systemd can "
                          "take a container's CPU limit away, and each such run is void as `cap_lost`",
                          'set {"exec-opts": ["native.cgroupdriver=cgroupfs"], "cgroup-parent": "/rtb"} in '
                          "/etc/docker/daemon.json and restart Docker"))
    return lines


def in_docker() -> list[Line]:
    """How many things of RTB's are in Docker now, by its label: containers, volumes and networks. A trial's are
    removed by the machine's keeper, at the trial's end or when its owner is gone (the module's text), so with no run
    under way here there should be none but a keeper's own container."""
    counts = {}
    for what, listing in (("containers", ("ps", "-aq")), ("volumes", ("volume", "ls", "-q")),
                          ("networks", ("network", "ls", "-q"))):
        found = _run("docker", *listing, "--filter", f"label={docker_cli.LABEL}")
        if found is None or found.returncode != 0:
            return [warn("what RTB has in Docker was not looked at", "check that Docker answers")]
        counts[what] = len(found.stdout.split())
    return [good("RTB has in Docker now: " + ", ".join(f"{n} {what}" for what, n in counts.items()))]


def _setup(robots=None) -> str:
    """The command that gets what these robots' runs lack."""
    return "run `rtb setup" + "".join(f" --robot {r}" for r in robots or ()) + "`"


def absent_images(built: set[str], robots=None) -> list[str]:
    """The images a sealed run of these robots starts that this machine can't start (rtb/install/images.py): an image
    is here when its base is, since the tree's own layer over it is made at a run's start, in seconds. That layer
    names the tree, so it is missing after every edit, and that is no failure."""
    from . import images as im

    return [name for name in needs.images(robots) if im.ref(name) not in built and im.base_ref(name) not in built]


def images(built: set[str], robots=None) -> list[Line]:
    from . import images as im

    names, absent = needs.images(robots), absent_images(built, robots)
    if absent:
        how = (f"pulls them from {im.registry()}" if im.registry() else
               "builds them, up to an hour from nothing (set RTB_REGISTRY to a registry that has them, to pull them)")
        return [bad(f"{len(absent)} of {len(names)} images not here: {', '.join(absent)}", f"{_setup(robots)}, which {how}")]
    waiting = sum(im.ref(name) not in built for name in names)
    return [good(f"all {len(names)} images here" + (
        f" ({waiting} without this tree's layer yet: a run's start adds it, in seconds)" if waiting else ""))]


def built_images() -> set[str]:
    said = _run("docker", "image", "ls", "--format", "{{.Repository}}:{{.Tag}}")
    return set(said.stdout.split()) if said is not None and said.returncode == 0 else set()


def _tagged(image: str) -> str:
    return image if ":" in image else f"{image}:latest"


# ------------------------------------------------------------------------------------------------------------ GPU

def gpu() -> list[Line]:
    """What would draw a camera on this machine, and why: each GPU the machine shows (rtb/hosts/gpus.py), then what the
    setting chooses of them, or the CPU. A machine with no GPU passes: its cameras draw on the CPU, which costs cores
    and time, and the line says so. Only a setting that names what the machine doesn't have fails."""
    from ..hosts import gpus

    found = gpus.gpus(fresh=True)
    lines = [good(f"{g}{'' if g.vendor in gpus.DRAWING else f': used only when {gpus.SETTING} names it'}") for g in found]
    said = os.environ.get(gpus.SETTING)
    setting = f"{gpus.SETTING}={said}" if said else f"{gpus.SETTING} is unset (auto)"
    try:
        may = gpus.candidates(found)
    except gpus.NoSuchDevice as e:
        return [*lines, bad(f"no camera can start: {e}", f"unset {gpus.SETTING}, or name a GPU listed here")]
    if may:
        from ..render import health

        vram_notes = []
        for g in (g for g in may if g.smi is not None):  # a card a renderer could never start on (health.py)
            try:
                state = health.gpu_state(g.smi)
                small = health.too_small(state)
                if state and state.get("free_mb") is not None:
                    vram_notes.append(f"{g.device}: {state['free_mb'] / 1024:.1f} GB free, {state.get('temp_c', 0):.0f}C")
            except RuntimeError:  # silent or lost: said where a renderer starts
                small = None
            if small is not None:
                fix = f"set RTB_GPU_MIN_FREE_MB under its memory, or {gpus.SETTING} to another GPU or cpu"
                return [*lines, bad(f"no camera can start on {g.device}: {small}", fix)]
        rest = f", or on {', '.join(g.device for g in may[1:])}, whichever draws the least" if len(may) > 1 else ""
        from ..render.filament import is_available as filament_available

        backends = "Filament PBR + EGL" if filament_available() else "EGL"
        vram = f" ({'; '.join(vram_notes)})" if vram_notes else ""
        return [*lines, good(f"a camera draws on {may[0].device}{rest} ({setting}); backends: {backends}{vram}")]
    why = setting if said else f"the machine shows no GPU that draws, and {setting}"
    from ..core.voids import CAMERA_SHARE

    return [*lines, good(f"a camera draws on the CPU, with Mesa's llvmpipe on {gpus.cpu_threads()} threads ({why}): "
                         "pictures take tens to hundreds of milliseconds each there. A real-time run whose camera "
                         f"draws under {CAMERA_SHARE:.0%} of its case's rate in a second is void (`camera_late`), never "
                         "scored")]


def gpu_in_container(info: dict | None, built: set[str]) -> list[Line]:
    """A container of the world's image, given what a renderer's is given (the one GPU the setting chooses, or none:
    rtb/render/start.py), opens an OpenGL context as a renderer does: what drew, by the driver's own name."""
    from ..hosts import gpus
    from . import images as im

    world = _tagged(im.ref("world"))
    if info is None or world not in built:
        return [warn("a container's camera: not checked until the world's image is built", SETUP)]
    try:
        may = gpus.candidates()
    except gpus.NoSuchDevice:
        return []  # `gpu`'s line has said so
    given = may[0] if may else None
    wsl2 = adapter.wsl2(info.get("KernelVersion", ""))
    said = _run("docker", "run", "--rm", "--pull", "never", *gpus.container_args(given, wsl2), "--entrypoint",
                "/rtb/.venv/bin/python", world, "-c", PROBE, timeout=120.0)
    cpu = f"or set {gpus.SETTING}=cpu to draw cameras on the CPU"
    fix = (f"install the NVIDIA Container Toolkit, `nvidia-ctk runtime configure --runtime=docker`, and restart Docker "
           f"(docs.nvidia.com/datacenter/cloud-native/container-toolkit), {cpu}" if given and given.driver == "nvidia"
           else f"the Mesa in the world's image needs a driver for it and Docker its device nodes, {cpu}" if given
           else "build the world's image again (`rtb setup`): it holds Mesa's llvmpipe")
    what = f"a container's camera on {given.device if given else 'the CPU'}"
    if said is None or said.returncode != 0:
        tail = "" if said is None else (said.stderr.strip().splitlines() or [""])[-1][:200]
        return [bad(f"{what}: the container did not run: {tail}", fix)]
    try:
        drew = json.loads((said.stdout.strip().splitlines() or [""])[-1])
    except ValueError:
        drew = {"error": said.stdout.strip()[-200:]}
    if "gl" not in drew:
        return [bad(f"{what}: {drew.get('error')}", fix)]
    return [good(f"{what} is drawn by {drew['gl']}")]


# ------------------------------------------------------------------------------------------------- RTB's own files

def python() -> list[Line]:
    uv = _run("uv", "--version")
    lines = [good(uv.stdout.strip()) if uv is not None and uv.returncode == 0 else
             bad("no uv on PATH", "install it: docs.astral.sh/uv/getting-started/installation"),
             good(f"Python {platform.python_version()}") if sys.version_info[:2] == (3, 12) else
             bad(f"Python {platform.python_version()}, RTB needs 3.12", "run RTB with `uv run rtb`, which provides it")]
    return lines


def missing_sdks(robots=None) -> list[str]:
    """The makers' client libraries of these robots (needs.py) that this Python can't import."""
    return [name for name in needs.sdks(robots) if importlib.util.find_spec(name) is None]


def sdks(robots=None) -> list[Line]:
    """The makers' client libraries a program on this machine flies these robots by (your own against `python -m rtb.trial`,
    `rtb dev record`'s and `rtb dev conform`'s). A checkout's venv has them (`rtb setup`). An installed package's (`uvx`, `uv
    tool`) is uv's own, which setup can't sync, and no sealed run needs them there: the agent's image has its own."""
    wanted, gone = needs.sdks(robots), missing_sdks(robots)
    if not wanted:
        return []
    if not gone:
        return [good(f"the robots' client libraries ({', '.join(wanted)})")]
    what = f"no {', '.join(gone)} in this Python"
    if INSTALLED:
        return [note(f"{what}: no sealed run needs it, only a program of your own here, `rtb dev record` and `rtb dev conform`",
                     f"add {' '.join(f'--with {name}' for name in gone)} to the `uvx` or `uv tool install` command")]
    return [bad(f"{what} (uv's group sdks)", _setup(robots))]


def _blender_says() -> subprocess.CompletedProcess | None:
    exe = blender_exe()
    return _run(str(exe), "--version", timeout=60.0) if exe is not None else None


def blender_right() -> bool:
    said = _blender_says()
    return said is not None and said.returncode == 0 and said.stdout.startswith(f"Blender {BLENDER_SERIES}")


def blender() -> list[Line]:
    """Blender, which builds a world's scene and the cameras' models and which no run starts: absent, it is a note."""
    said = _blender_says()
    if said is None:
        return [note("no Blender: no run needs it, only building a world or the cameras' models does",
                     "`rtb setup --build` on Linux; on Windows install Blender 5.2, or set RTB_BLENDER")]
    if said.returncode != 0 or not said.stdout.strip():
        why = (said.stderr.strip().splitlines() or [f"exit {said.returncode}"])[-1][:200]
        return [warn(f"{blender_exe()} doesn't start, which only building a world needs: {why}",
                     "install the libraries README.md lists for Blender")]
    version = said.stdout.strip().splitlines()[0]
    return [good(version) if said.stdout.startswith(f"Blender {BLENDER_SERIES}") else
            warn(f"{version}, not {BLENDER_SERIES}, which building a world needs", "run `rtb setup --build`, or set RTB_BLENDER")]


def missing_assets() -> list[str]:
    """The catalog's Poly Haven assets not complete in the cache."""
    from ..blender.assets import _complete, _select, asset_dir, load_catalog

    return [f"{kind}/{i}" for kind, i, res in _select(load_catalog(), None) if not _complete(asset_dir(kind, i), res)]


def people_missing() -> bool:
    from ..blender.people import _complete, source_dir, wanted_files

    return not _complete(source_dir(), wanted_files())


def missing_camera_models() -> list[str]:
    from . import artifacts

    return [a.name.partition("/")[2] for a in artifacts.cameras() if not a.there()]


def _line(what: str, missing: list[str], fix: str) -> Line:
    return good(what) if not missing else bad(f"{what}: {len(missing)} missing ({', '.join(missing[:4])})", fix)


def files(robots=None) -> list[Line]:
    """What a run of these robots reads from assets/cache and the render cache: each robot's model, its firmware's
    build with the emulator a machine that isn't x86-64 runs it under, and, for a robot with a camera, the cameras'
    models. `rtb setup` fetches each, or builds it where nothing is configured to fetch it from."""
    from . import artifacts

    fix = _setup(robots)
    lines = [_line("the robots' models", needs.missing_models(robots), fix)]
    firmware = artifacts.firmware(robots)
    if firmware:
        lines.append(_line("the firmware builds" + (", and QEMU to run them" if any(a.arch for a in firmware) else ""),
                           [a.name for a in firmware if not a.there()], fix))
    if needs.cameras(robots):
        # a clean machine's first: looking through an empty cache would make its folders
        lines.append(bad(f"the cameras' models: no render cache at {cache_root()}", fix) if not cache_root().is_dir() else
                     _line("the cameras' models", missing_camera_models(), fix))
    return lines


def sources() -> list[Line]:
    """What the cameras' models are built from, beside Blender: Poly Haven's assets and the people's source files.
    No run reads them, so where they are absent it is a note. A folder that isn't there is not looked through:
    looking would make it."""
    fix = "`rtb setup --build` fetches them, to build a world or the cameras' models here"
    assets = cache_root() / "assets"
    polyhaven = missing_assets() if (assets / "polyhaven").is_dir() else ["none fetched"]
    people = people_missing() if (assets / "people").is_dir() else True
    return [good("Poly Haven's assets") if not polyhaven else
            note(f"Poly Haven's assets: {len(polyhaven)} not here ({', '.join(polyhaven[:4])}), and no run reads them", fix),
            good("the people's source files") if not people else
            note("the people's source files (Rocketbox) are not here, and no run reads them", fix)]


def ready(built: set[str], robots, worlds=None) -> dict[str, list[str]]:
    """For each of these robots, what its runs lack on this machine, by name: nothing, for one that is ready. Its
    cameras' models are every world's, or those of `worlds` alone (a run's: rtb/bench/machine.py)."""
    from . import artifacts

    cameras = [] if not cache_root().is_dir() else [a for a in artifacts.cameras(worlds) if not a.there()]
    lacking = {}
    for robot in robots:
        lacks = [f"the {name} image" for name in absent_images(built, [robot])]
        lacks += ["its model"] * bool(needs.missing_models([robot]))
        lacks += ["its firmware"] * any(not a.there() for a in artifacts.firmware([robot]))
        if needs.cameras([robot]) and (cameras or not cache_root().is_dir()):
            of = sorted({a.folder.name.rsplit("-", 1)[0] for a in cameras})  # `<world>-<key>`, and the people's
            lacks.append("the cameras' models" + (f" ({', '.join(of)})" if of else ""))
        lacking[robot] = lacks
    return lacking


def verdict(lacking: dict[str, list[str]], other_failures: int) -> str:
    """The last line: whether this machine is ready to run, which robots, and the command for what the others lack."""
    if other_failures:
        return f"Not ready to run: {other_failures} failure(s) above are the machine's, and each says what to do."
    able = [robot for robot, lacks in lacking.items() if not lacks]
    unable = {robot: lacks for robot, lacks in lacking.items() if lacks}
    if not unable:
        return f"Ready to run: {', '.join(able)}."
    fix = _setup() if len(unable) == len(lacking) else _setup(list(unable))
    return (f"Ready to run: {', '.join(able) or 'no robot yet'}. Not yet: "
            + "; ".join(f"{robot} lacks {', '.join(lacks)}" for robot, lacks in unable.items()) + f": {fix}.")


# ----------------------------------------------------------------------------------------------- real-time stacks

def _stacks(robots=None) -> list:
    """What each of these robots (every robot, by default) that runs on the real-time host declares of its stack."""
    return [rt for rt in map(realtime, needs.robots(robots)) if rt is not None]


def _asks(kit: str, rt) -> tuple:
    """What one trial of `kit` (`rt`, what it declares) asks with its cameras on, unsealed and sealed, of a kind
    never measured (no world is named)."""
    sheet = sheet_for(kit)
    renderers = 1 if (sheet is not None and sheet.cameras) else 0
    return tuple(ask_of(rt, rt.image, renderers=renderers, boxes=boxes) for boxes in ((), (Share(),)))


def first_pair(kit: str):
    """A robot's first shipped pair's case file, or None for one with none yet (rtb/install/needs.py)."""
    from ..core.pairs import shipped

    return next((path for path, robot in shipped() if robot == kit), None)


def trials(robots=None) -> list[str]:
    """`rtb doctor`'s table of trials at once, each of these robots' (every robot's, by default): how many more of
    its first shipped case the machine's keeper would take now, one after another (rtb/keeper/client.py's `holds`),
    unsealed and sealed with a solver's box at the default limits, and from how many measured trials of that kind
    each count is known; then the keeper's target, and why not one more."""
    from ..hosts.realtime.asks import ask_for
    from ..keeper import client as keeper

    rows = [f"{'robot':12}{'unsealed':>10}{'measured':>10}{'sealed':>10}{'measured':>10}"]
    notes: dict[str, None] = {}  # each said once
    for kit in needs.robots(robots):
        path = first_pair(kit)
        if path is None:
            rows.append(f"{kit:12}   no shipped case yet")
            continue
        cells = []
        for sealed in (False, True):
            try:
                held = keeper.holds(ask_for(path, kit, sealed=sealed, share=Share()))
            except MachineUnready as e:
                notes[f"{NOT_KNOWN}: {e}"] = None
                cells += [NOT_KNOWN, ""]
                continue
            cells += [NOT_KNOWN if held["count"] is None else str(held["count"]), f"{held['trials']} trials"]
            what = f"{kit}, {'sealed' if sealed else 'unsealed'}"
            if held["never"]:
                notes[f"{what}, is refused here: {held['never']}"] = None
            elif held["why"]:
                notes[f"one more of {what}: {held['why']}"] = None
        rows.append(f"{kit:12}{cells[0]:>10}{cells[1]:>10}{cells[2]:>10}{cells[3]:>10}")
    try:
        target = keeper.status()["target"]
        said = {"Profiling": "its starting value: no trial has ended here yet", "Steady": "moved by the trials that ran",
                "BackedOff": "lowered by a run the machine voided, and held there for a while"}[target["state"]]
        notes[f"the trials' measured use may fill {target['share']:.0%} of the CPUs that other programs leave free "
              f"({said}). A trial waits for room, it doesn't fail, unless the machine could never hold it."] = None
    except MachineUnready as e:
        notes[f"{NOT_KNOWN}: {e}"] = None
    return [*rows, *notes]


# ------------------------------------------------------------------------------------------------- the real clock

def robot_holds(robot: str) -> Line:
    """Whether this machine holds `robot`'s real-time limits: its reference on its first shipped pair, seed 0, run again
    after a void as a run would, VOID_TRIES in all (each in a world container of its own, as `rtb dev baseline` runs it)."""
    from ..core.case_arg import CaseArg
    from ..core.runner import VOID_TRIES, RunVoid, until_counted
    from ..hosts.realtime import lane

    path = first_pair(robot)
    if path is None:  # a dark robot (rtb/install/needs.py)
        return warn(f"{robot}: not checked, as it has no shipped case yet",
                    f"`rtb dev baseline CASE --robot {robot}` records a run")
    # Onboard stacks pace the physics themselves. A lockstep robot needs the episode's wall clock.
    onboard = realtime(robot)
    args = [CaseArg.of(path).inside(), robot, 0, "realtime" if onboard is None else "fast"]
    voids: list[dict] = []
    try:
        got = until_counted(lambda: lane.as_counted(lane.call(robot, lane.reference, args)), voids)
    except RunVoid:
        return bad(f"{robot} on {path.stem}: all {VOID_TRIES} runs void, the last {voids[-1]['failure']}: {voids[-1]['why']}",
                   CANT_HOLD)
    if onboard is None:
        clock = got.get("clock") or {}
        worst, limit = clock.get("max_lag_s"), clock.get("lag_line_s")
        if clock.get("mode") != "realtime" or clock.get("lag_flagged") is not False:
            worst = None
        scale = 1000
    else:
        worst = (got.get("plant") or {}).get("gate", {}).get("worst", {}).get("lag_ms")
        limit, scale = onboard.limits.lag_ms, 1
    if (not all(type(v) in (int, float) and math.isfinite(v) for v in (worst, limit))
            or limit <= 0 or not 0 <= worst <= limit):
        return bad(f"{robot} on {path.stem}: missing or inconsistent real-time lag measurement", SETUP)
    text = f"{robot} on {path.stem}: the world at most {worst * scale:g} ms late, of the {limit * scale:g} ms it allows"
    return warn(f"{text}, after {len(voids)} void: {voids[0]['failure']}", CANT_HOLD) if voids else good(text)


# --------------------------------------------------------------------------------------------------------- the run

def _show(lines: list[Line]) -> None:
    for line in lines:
        print(f"  {line.state:5} {line.text}", flush=True)
        if line.fix:
            print(f"        fix: {line.fix}", flush=True)


def run_doctor(timing: bool = False, robots: list[str] | None = None,
               profile: Callable[[list[str] | None], list[Line]] | None = None) -> int:
    """Every robot's needs, or those of `robots` (`--robot`, which repeats). `profile` (`--profile`) runs each of
    those robots' first trials here and says what it ran, before the trials at once are counted."""
    try:
        asked = needs.robots(robots)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2
    robots = list(asked) if robots else None
    info = docker_info()
    built = built_images()
    there = not absent_images(built, robots)
    run_needs = {"The images": images(built, robots) if info else [], "RTB's files": files(robots)}
    sections = {"The machine": [*machine(robots), *sized(info, robots), *disk(info, there, robots)],
                "Docker": [*docker(info), *(in_docker() if info else [])],
                "The GPU": [*gpu(), *gpu_in_container(info, built)],
                "Python": [*python(), *sdks(robots)],
                **run_needs,
                "To build worlds (no run needs these)": [*blender(), *sources()]}
    for title, lines in sections.items():
        print(title)
        _show(lines)
    measured = []
    if profile:
        print("Profiling (each robot's first case, sealed, a solver that does nothing: minutes a robot)", flush=True)
        measured = [bad("not profiled until the images are here", _setup(robots))] if not there else profile(robots)
        _show(measured)
    if info:
        print("Trials at once (the machine's keeper's count now, by what trials of each kind were measured to use "
              "here)")
        try:
            rows = trials(robots) if there else [f"{NOT_KNOWN}: this tree's images are not here yet ({_setup(robots)})"]
        except MachineUnready as e:
            rows = [f"{NOT_KNOWN}: {e}"]
        for row in rows:
            print(f"  {row}")
    every = [line.state for lines in [*sections.values(), measured] for line in lines]
    if timing:
        print("The real clock (scripted references without camera rendering or a solver)", flush=True)
        ran = [[bad("not checked until the images are here", _setup(robots))]] if not there else (
            [robot_holds(kit)] for kit in asked)
        for lines in ran:
            _show(lines)
            every += [line.state for line in lines]
    print(f"{every.count('pass')} pass, {every.count('warn')} warn, {every.count('fail')} fail"
          + (f", {every.count('note')} not needed to run" if "note" in every else ""))
    theirs = sum(line.state == "fail" for lines in run_needs.values() for line in lines)
    print(verdict(ready(built, asked), every.count("fail") - theirs), flush=True)
    return 1 if "fail" in every else 0
