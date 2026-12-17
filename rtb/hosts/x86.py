"""How this machine runs a 32-bit x86 program: the firmware built for the PC (the Crazyflie's and the Burger's, built
in the world image's stages: rtb/kits/firmware_build.py), which are 32-bit, the boards' own word size.

An x86-64 machine runs one itself (`native`). An ARM64 Linux machine's CPU has no 32-bit mode at all (a GB10's cores
have none), so it runs one under QEMU's user-mode emulator for i386 (`emulator`): QEMU 8.2.2 built static for the machine
by docker/qemu.Dockerfile, which says why it moves where QEMU puts a program's own mappings (the boards' peripherals
are where stock QEMU puts the program's stack). `rtb setup` builds it into the cache (`build_emulator`), and the world
image takes the cache as it is (docker/world.Dockerfile's `models`), so the host and the image run the one build.
`command(program)` is how to start one either way. QEMU runs with every CPU feature its TCG has (`-cpu max`): the
Crazyflie's libm needs FMA3, and QEMU's floating point is IEEE-exact, fused multiply-adds included, so the program
gives what it gives on x86-64.

QEMU emits no memory barriers for a program of one thread, so the emulated program's stores to the exchange it shares
with the world (rtb/hosts/firmware.py) may be seen out of order: the world doesn't spin on an emulated program's DONE,
and reads it only after the program's done wake-up, an eventfd, whose kernel lock orders what the program wrote before
it. The program's own first look at GO's number, before it blocks on go, has no such order, but it finds GO there only
when the world's whole step came first, which a program blocked on go never sees.

A refusal (`NotHere`, a machine with neither way) is counted in `refusals`, for tests/conftest.py. It imports only the
standard library and the host adapter (rtb/hosts/machine, which says what this machine's architecture is and whether
it is Linux, and imports only the standard library too), so a build stage's own image can import it.
"""

from __future__ import annotations

import hashlib
import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path

from . import machine

from ..core.root import REPO  # noqa: E402
X86_64 = ("x86_64", "amd64")
NOT_HERE = "no way to run a 32-bit x86 program here"  # in `NotHere`'s message, which a container's log carries out
refusals = 0  # how many times this process has refused a firmware program (`NotHere`), caught or not: tests/conftest.py


class NotHere(RuntimeError):
    """A firmware program asked for on a machine that has no way to run it."""


ARM64 = ("aarch64", "arm64")
QEMU_DOCKERFILE = REPO / "docker" / "qemu.Dockerfile"
QEMU_ARGS = ("-cpu", "max")  # every CPU feature QEMU's TCG has, FMA3 among them, which the Crazyflie's libm needs


def native() -> bool:
    """Whether this machine runs a 32-bit x86 program itself: an x86-64 one does."""
    return machine.host().arch == "x86_64"


def emulator_key() -> str:
    """The emulator's build: docker/qemu.Dockerfile's hash, its line endings as committed."""
    return hashlib.sha256(QEMU_DOCKERFILE.read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:16]


def emulator_path() -> Path:
    """Where `rtb setup` builds the emulator for this machine: the cache, under its build's key."""
    return REPO / "assets" / "cache" / "qemu" / emulator_key() / "qemu-i386-static"


def emulator() -> Path | None:
    """QEMU's i386 emulator, for an ARM64 Linux machine: RTB_QEMU_I386, else the cache's (`emulator_path`). Never a stock
    one found on PATH, whose mappings land on the boards' peripherals (docker/qemu.Dockerfile). None elsewhere, or with
    none."""
    here = machine.host()
    if not here.linux or here.arch != "arm64":
        return None
    if os.environ.get("RTB_QEMU_I386"):
        p = Path(os.environ["RTB_QEMU_I386"])
        return p if p.is_file() and os.access(p, os.X_OK) else None
    if not QEMU_DOCKERFILE.is_file():  # a tree without the emulator's recipe has no key to find it by
        return None
    p = emulator_path()
    return p if p.is_file() and os.access(p, os.X_OK) else None


def command(program: Path | str) -> list[str]:
    """How this machine starts a 32-bit x86 program: the program itself, or QEMU with it."""
    if native():
        return [str(program)]
    global refusals
    emu = emulator()
    if emu is None:
        refusals += 1
        raise NotHere(f"{program} is a 32-bit x86 program, and this machine ({platform.machine()}) has no QEMU emulator "
                      f"for one: {NOT_HERE}")
    return [str(emu), *QEMU_ARGS, str(program)]


def build_emulator(log=print) -> Path:
    """The emulator in the cache (`emulator_path`), built by docker/qemu.Dockerfile where it is missing, with QEMU's
    licence files beside it. Processes that build at once each build in a folder of their own and the first one's
    stays."""
    dest = emulator_path()
    if dest.is_file():
        return dest
    if shutil.which("docker") is None:
        raise FileNotFoundError("docker is not installed: QEMU's emulator is built in docker/qemu.Dockerfile")
    dest.parent.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{dest.parent.name}-", dir=dest.parent.parent))
    try:
        cmd = ["docker", "build", "-f", str(QEMU_DOCKERFILE), "--target", "qemu-i386-out", "-o", str(tmp), str(REPO)]
        log("qemu: " + " ".join(cmd))
        subprocess.run(cmd, check=True, env={**os.environ, "DOCKER_BUILDKIT": "1"})
        if not (tmp / dest.name).is_file():
            raise LookupError(f"docker/qemu.Dockerfile's qemu-i386-out gave no {dest.name}")
        try:
            tmp.rename(dest.parent)
        except OSError:  # another process's build is there already
            if not dest.is_file():
                raise
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return dest
