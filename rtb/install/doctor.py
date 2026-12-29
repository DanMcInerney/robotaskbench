"""`rtb doctor`: whether this machine can run RTB. It changes nothing, and gives a line for each thing that the robots
asked for need (needs.py), with what to do about one that fails. The last line says which robots are ready. What the
machine doesn't answer is `not known`, and stops nothing else.

It is written for Linux. Elsewhere Docker's VM is checked the same way, and what only a Linux host can say is left out.

`--timing` runs each robot on the real clock, which no look at the machine can replace: one that can't hold a robot's
limits gives voids and never a score."""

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

from ..core.paths import cache_root
from ..hosts.room import MachineUnready
from ..core.root import INSTALLED
from ..core.world import REPO
from ..hosts import docker_cli
from ..box.share import Share
from ..hosts.realtime.asks import DISK_CAP, ask_of
from ..keeper.room import DISK_KEEP_GB
from ..robots import sheet_for
from ..kits.wire import realtime
from . import needs
from ..hosts import machine as adapter  # `machine` here is the doctor's section of that name

MIN_DOCKER = 26  # some older ones answer DNS from `--internal` networks through the host (CVE-2024-29018)
PROBE = "from rtb.render.filament import engine; print(engine().gl); engine().close()"
SETUP = "run `rtb setup`"
NOT_KNOWN = "not known"
TIME_SERVICES = ("systemd-timesyncd", "chrony", "ntp")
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
    """`cmd`'s result; None when it isn't installed or doesn't finish."""
    try:
        return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return None


def docker_info() -> dict | None:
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
    here = adapter.host()
    arch = platform.machine().lower()
    programs = bool(needs.firmware_builds(robots))
    if arch in ("aarch64", "arm64"):
        if not here.linux:
            return [good(f"ARM64 ({here.system})")]
        from ..hosts import x86

        emu = x86.emulator() if programs else None
        lines = [good("ARM64")] if not programs else [
            good(f"ARM64: the Burger's firmware, a 32-bit x86 program, runs under QEMU ({emu})") if emu else
            warn("ARM64: no QEMU i386 emulator, which the Burger's firmware (a 32-bit x86 program) runs under", SETUP)]
    elif arch not in ("x86_64", "amd64"):
        return [bad(f"the CPU is {arch}", "RTB runs on x86-64 and ARM64")]
    elif not here.linux:
        return [good(f"x86-64 ({here.system})")]
    else:
        lines = [good("x86-64"), *([ia32_emulation()] if programs else [])]
    return [*lines, *topology_lines(here), *([pressure(), *picture_room(), *wsl_clock()] if _stacks(robots) else [])]


def topology_lines(here) -> list[Line]:
    from ..keeper.__main__ import WIDE

    lines = []
    if classes := here.classes():
        lines.append(good("CPU classes: " + ", ".join(
            f"{len(c.cores)}x {c.kind or f'cap {c.capacity}'}" + (f" @ {c.max_mhz:.0f} MHz" if c.max_mhz else "")
            for c in classes)))
    if irqs := sorted(set(here.gpu_interrupt_cpus())):
        total = here.cpu_count()
        if len(irqs) * WIDE <= total:
            lines.append(good(f"GPU IRQ affinity: CPUs {', '.join(map(str, irqs))} isolated from trial cores"))
        else:
            lines.append(warn(f"GPU IRQs spread across {len(irqs)}/{total} CPUs: IRQ core isolation disabled",
                              "pin GPU interrupts to 1-2 cores or exclude GPU IRQs in irqbalance"))
    return lines


def pressure() -> Line:
    """The real-time gate tells the machine's stalls from the solver's by the kernel's CPU pressure (PSI), which some
    distributions leave off."""
    return (good("the kernel reports CPU pressure (PSI)") if adapter.host().psi() else
            bad("the kernel doesn't report CPU pressure, which the real-time gate reads",
                "boot it with psi=1 on its command line (GRUB_CMDLINE_LINUX)"))


def picture_room() -> list[Line]:
    """A solver's computer asks for this much room for the camera pictures that reach it (docker/agent-entrypoint.sh)."""
    wanted, limit = 4194304, Path("/proc/sys/net/core/rmem_max")
    if not limit.exists():  # an older kernel shows it to no container
        return []
    return [good("a solver's computer has room for raw camera pictures") if int(limit.read_text()) >= wanted else
            warn("a solver's computer has too little room for raw camera pictures, and loses many when it's busy",
                 f"sudo sysctl -w net.core.rmem_max={wanted}, and that setting in /etc/sysctl.d to keep it")]


def wsl_clock() -> list[Line]:
    """On WSL every distro and Docker share one clock, which WSL keeps. A distro's own time service steps it by about a
    second every 30 s, and each step voids a real-time run (`clock_stepped`)."""
    if not adapter.host().wsl:
        return []
    said = {s: _run("systemctl", "is-active", s) for s in TIME_SERVICES}
    running = [s for s, answer in said.items() if answer is not None and answer.stdout.strip() == "active"]
    return [good("no time service against WSL's own clock")] if not running else [
        bad(f"{', '.join(running)} running on WSL, which moves the clock every distro shares and voids real-time runs",
            f"sudo systemctl mask --now {' '.join(running)}")]


def ia32_emulation() -> Line:
    """Runs the smallest 32-bit x86 program: exit(0) by int 0x80."""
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
            warn(f"32-bit x86 programs: a test program exited {ran.returncode}", "see docs/architecture.md, Images"))


def sized(info: dict | None, robots=None) -> list[Line]:
    """Docker's CPUs and memory against the most that one sealed trial of these robots may use, which a smaller machine
    never starts. With no real-time stack, that is the solver's box."""
    if info is None:
        return []
    cpus, gb = info["NCPU"], info["MemTotal"] / 2**30
    if found := [_ask(kit, rt) for kit in needs.robots(robots) if (rt := realtime(kit)) is not None]:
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
    """The free space where RTB's files go: for what is left of `rtb setup`, or else to run. Docker's disk also needs
    what one sealed trial may write and what the keeper keeps free."""
    from .setup import setup_disk_gb

    need = docker_cli.HOST_DISK_MIN_GB if images_built else setup_disk_gb(robots)
    login = DISK_CAP / 2**30 if any(rt.login for rt in _stacks(robots)) else 0.0
    stack = Share().disk_gb + login + DISK_KEEP_GB
    root = cache_root()
    while not root.exists():
        root = root.parent
    room = [("the checkout", shutil.disk_usage(REPO).free, need),
            ("the render cache", shutil.disk_usage(root).free, need)]
    if info is not None:
        free = docker_cli.desktop_drive_free()
        if free is None and Path(info["DockerRootDir"]).exists():
            free = shutil.disk_usage(info["DockerRootDir"]).free
        if free is not None:
            room.append(("Docker's disk", free, stack if images_built else need + stack))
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
    """How much of RTB's is in Docker now. With no run under way, only a keeper's own container should be."""
    counts = {}
    for what, listing in (("containers", ("ps", "-aq")), ("volumes", ("volume", "ls", "-q")),
                          ("networks", ("network", "ls", "-q"))):
        found = _run("docker", *listing, "--filter", f"label={docker_cli.LABEL}")
        if found is None or found.returncode != 0:
            return [warn("what RTB has in Docker was not looked at", "check that Docker answers")]
        counts[what] = len(found.stdout.split())
    return [good("RTB has in Docker now: " + ", ".join(f"{n} {what}" for what, n in counts.items()))]


def _setup(robots=None) -> str:
    return "run `rtb setup" + "".join(f" --robot {r}" for r in robots or ()) + "`"


def absent_images(built: set[str], robots=None) -> list[str]:
    """The images this machine lacks for these robots' sealed runs. A base is enough: a run's start adds the tree's own
    layer in seconds."""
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
    """What would draw a camera here, and why. A machine with no GPU passes, since cameras can draw on the CPU. Only a
    setting that names a GPU it doesn't have fails."""
    from ..hosts import gpus

    found = gpus.gpus(fresh=True)
    use = {**dict.fromkeys(gpus.DRAWING, ""), "d3d12": ": for solvers alone"}
    lines = [good(f"{g}{use.get(g.vendor, f': used only when {gpus.SETTING} names it')}") for g in found]
    said = os.environ.get(gpus.SETTING)
    setting = f"{gpus.SETTING}={said}" if said else f"{gpus.SETTING} is unset (auto)"
    try:
        may = gpus.candidates()
    except gpus.NoSuchDevice as e:
        return [*lines, bad(f"no camera can start: {e}", f"unset {gpus.SETTING}, or name a GPU listed here")]
    if may:
        from ..render import health

        vram_notes = []
        for g in (g for g in may if g.smi is not None):
            try:
                state = health.gpu_state(g.smi)
                small = health.too_small(state)
                if state and state.get("free_mb") is not None:
                    vram_notes.append(f"{g.device}: {state['free_mb'] / 1024:.1f} GB free, {state.get('temp_c', 0):.0f}C")
            except RuntimeError:
                small = None
            if small is not None:
                fix = f"set RTB_GPU_MIN_FREE_MB under its memory, or {gpus.SETTING} to another GPU or cpu"
                return [*lines, bad(f"no camera can start on {g.device}: {small}", fix)]
        rest = f", or on {', '.join(g.device for g in may[1:])}, whichever draws the least" if len(may) > 1 else ""
        vram = f" ({'; '.join(vram_notes)})" if vram_notes else ""
        return [*lines, good(f"a camera draws on {may[0].device}{rest} ({setting}){vram}")]
    why = setting if said else f"the machine shows no GPU that draws, and {setting}"
    from ..core.voids import CAMERA_SHARE

    return [*lines, good(f"a camera draws on the CPU, with Mesa's lavapipe on {gpus.cpu_threads()} threads ({why}): "
                         "a picture takes 0.1 to 0.2 s there and has no shadows. A real-time run whose camera "
                         f"draws under {CAMERA_SHARE:.0%} of its case's rate in a second is void (`camera_late`), never "
                         "scored")]


def gpu_in_container(info: dict | None, built: set[str]) -> list[Line]:
    """Whether a container started as a renderer's is can draw."""
    from ..hosts import gpus
    from ..render import start
    from . import images as im

    try:
        may = gpus.candidates()
    except gpus.NoSuchDevice:
        return []
    given = may[0] if may else None
    drawing = _tagged(im.ref(start.image(given.device if given else gpus.CPU)))
    if info is None or drawing not in built:
        return [warn("a container's camera: not checked until the renderer's image is built", SETUP)]
    said = _run("docker", "run", "--rm", "--pull", "never", *gpus.container_args(given), "--entrypoint",
                "/rtb/.venv/bin/python", drawing, "-c", PROBE, timeout=120.0)
    cpu = f"or set {gpus.SETTING}=cpu to draw cameras on the CPU"
    fix = (f"install the NVIDIA Container Toolkit, `nvidia-ctk runtime configure --runtime=docker`, and restart Docker "
           f"(docs.nvidia.com/datacenter/cloud-native/container-toolkit), {cpu}" if given and given.driver == "nvidia"
           else f"the Mesa in the renderer's image needs a driver for it and Docker its device nodes, {cpu}" if given
           else "build the world's image again (`rtb setup`): it holds Mesa's lavapipe")
    what = f"a container's camera on {given.device if given else 'the CPU'}"
    drew = next((line for line in said.stdout.splitlines() if line.startswith("Filament on")), None) if said else None
    if drew is None:
        tail = "" if said is None else (said.stderr.strip().splitlines() or [""])[-1][:200]
        return [bad(f"{what}: nothing drew: {tail}", fix)]
    return [good(f"{what} is drawn by {drew}")]


# ------------------------------------------------------------------------------------------------- RTB's own files

def python() -> list[Line]:
    uv = _run("uv", "--version")
    lines = [good(uv.stdout.strip()) if uv is not None and uv.returncode == 0 else
             bad("no uv on PATH", "install it: docs.astral.sh/uv/getting-started/installation"),
             good(f"Python {platform.python_version()}") if sys.version_info[:2] == (3, 12) else
             bad(f"Python {platform.python_version()}, RTB needs 3.12", "run RTB with `uv run rtb`, which provides it")]
    return lines


def missing_sdks(robots=None) -> list[str]:
    return [name for name in needs.sdks(robots) if importlib.util.find_spec(name) is None]


def sdks(robots=None) -> list[Line]:
    """The makers' client libraries, for a program on this machine that flies the robot. No sealed run needs them here:
    the box's image has its own. Setup can't add them to an installed package's Python (`uvx`), so there it's a note."""
    wanted, gone = needs.sdks(robots), missing_sdks(robots)
    if not wanted:
        return []
    if not gone:
        return [good(f"the robots' client libraries ({', '.join(wanted)})")]
    what = f"no {', '.join(gone)} in this Python"
    if INSTALLED:
        return [note(f"{what}: no sealed run needs it, only a program of your own here",
                     f"add {' '.join(f'--with {name}' for name in gone)} to the `uvx` or `uv tool install` command")]
    return [bad(f"{what} (uv's group sdks)", _setup(robots))]


def missing_assets() -> list[str]:
    """The worlds' Poly Haven assets not complete in the cache. Looking through a cache that isn't there would make
    it."""
    from ..places.catalog import _complete, _select, asset_dir, load_catalog

    if not (cache_root() / "assets" / "polyhaven").is_dir():
        return ["all of them"]
    return [f"{kind}/{i}" for kind, i, res in _select(load_catalog(), None) if not _complete(asset_dir(kind, i), res)]


def _line(what: str, missing: list[str], fix: str) -> Line:
    return good(what) if not missing else bad(f"{what}: {len(missing)} missing ({', '.join(missing[:4])})", fix)


def files(robots=None) -> list[Line]:
    from . import artifacts

    fix = _setup(robots)
    lines = [_line("the robots' models", needs.missing_models(robots), fix)]
    firmware = artifacts.firmware(robots)
    if firmware:
        lines.append(_line("the firmware builds" + (", and QEMU to run them" if any(a.arch for a in firmware) else ""),
                           [a.name for a in firmware if not a.there()], fix))
    if needs.cameras(robots):
        lines.append(_line("the worlds' models and textures, from Poly Haven", missing_assets(), fix))
    return lines


def ready(built: set[str], robots) -> dict[str, list[str]]:
    from . import artifacts

    lacking = {}
    for robot in robots:
        lacks = [f"the {name} image" for name in absent_images(built, [robot])]
        lacks += ["its model"] * bool(needs.missing_models([robot]))
        lacks += ["its firmware"] * any(not a.there() for a in artifacts.firmware([robot]))
        lacks += ["the worlds' models and textures"] * bool(needs.cameras([robot]) and missing_assets())
        lacking[robot] = lacks
    return lacking


def verdict(lacking: dict[str, list[str]], other_failures: int) -> str:
    if other_failures:
        return f"Not ready to run: {other_failures} of the failures above stop every robot. Each says what to do."
    able = [robot for robot, lacks in lacking.items() if not lacks]
    unable = {robot: lacks for robot, lacks in lacking.items() if lacks}
    if not unable:
        return f"Ready to run: {', '.join(able)}."
    fix = _setup() if len(unable) == len(lacking) else _setup(list(unable))
    return (f"Ready to run: {', '.join(able) or 'no robot yet'}. Not yet: "
            + "; ".join(f"{robot} lacks {', '.join(lacks)}" for robot, lacks in unable.items()) + f": {fix}.")


# ----------------------------------------------------------------------------------------------- real-time stacks

def _stacks(robots=None) -> list:
    return [rt for rt in map(realtime, needs.robots(robots)) if rt is not None]


def _ask(kit: str, rt):
    """What one sealed trial of `kit` asks with its cameras on. With no world named, its kind was never measured."""
    sheet = sheet_for(kit)
    return ask_of(rt, rt.image, renderers=1 if sheet is not None and sheet.cameras else 0, boxes=(Share(),))


def trials(robots=None) -> list[str]:
    """The table of trials at once: how many more of each robot's first case the keeper would take now, how many
    measured trials that rests on, and why not one more."""
    from ..core.pairs import first_for
    from ..keeper import client as keeper
    from ..trial.trial import Trial

    rows = [f"{'robot':12}{'now':>4}{'measured':>10}  why not one more"]
    for kit in needs.robots(robots):
        if (path := first_for(kit)) is None:
            rows.append(f"{kit:12}  no mission yet")
            continue
        held = keeper.holds(Trial(path, 0, Path(os.devnull), robot=kit).ask())
        now = NOT_KNOWN if held["count"] is None else held["count"]
        rows.append(f"{kit:12}{now:>4}{held['trials']:>10}  {held['never'] or held['why'] or ''}".rstrip())
    return [*rows, f"The trials' measured use may fill {keeper.status()['target']:.0%} of the CPUs that other programs "
                   "leave free: a void the machine causes lowers it, and trials that count raise it. A trial with no "
                   "room waits for it."]


# ------------------------------------------------------------------------------------------------- the real clock

STAND_S = 20.0


def robot_holds(robot: str) -> Line:
    """Whether this machine holds `robot`'s real-time limits: by its reference on its first pair, seed 0, or with none
    by standing STAND_S. A void is run again, as a run would."""
    from ..core.case_arg import CaseArg
    from ..core.pairs import first_for, shipped
    from ..core.runner import VOID_TRIES, RunVoid, until_counted
    from ..trial import lane

    path = first_for(robot)
    if path is None:
        return warn(f"{robot}: not checked, as RTB has no mission of it", "the skill rtb-new-task makes one")
    # Onboard stacks pace the physics themselves. A lockstep robot needs the wall clock
    onboard = realtime(robot)
    case, clock = CaseArg.of(path).inside(), "realtime" if onboard is None else "fast"
    played, args = ((lane.reference, [case, robot, 0, clock]) if (path, robot) in shipped() else
                    (lane.episode, [case, robot, 0, "do-nothing", STAND_S, {}, False, None, clock]))
    voids: list[dict] = []
    try:
        got = until_counted(lambda: lane.call(robot, played, args), voids)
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
    """`profile` runs each robot's first trials before the trials at once are counted (rtb/bench/profiling.py)."""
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
                **run_needs}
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
        print("The real clock (each robot at its scripted reference, or standing where it has none; no camera or solver)", flush=True)
        ran = map(robot_holds, asked) if there else [bad("not checked until the images are here", _setup(robots))]
        for line in ran:
            _show([line])
            every.append(line.state)
    print(f"{every.count('pass')} pass, {every.count('warn')} warn, {every.count('fail')} fail"
          + (f", {every.count('note')} not needed to run" if "note" in every else ""))
    theirs = sum(line.state == "fail" for lines in run_needs.values() for line in lines)
    print(verdict(ready(built, asked), every.count("fail") - theirs), flush=True)
    return 1 if "fail" in every else 0
