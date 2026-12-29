"""How this machine runs a 32-bit x86 program, a board's firmware built for the PC: itself on x86-64, and on ARM64,
which may have no 32-bit mode, under QEMU's user-mode emulator for i386. That is built by docker/qemu.Dockerfile, which
says why it moves a program's own mappings, and its floating point is IEEE-exact, so the program gives the same.

QEMU emits no memory barriers for a program of one thread, so its stores to the exchange it shares with the world
(firmware.py) may be seen out of order. The world reads them only after the program's done wake-up, an eventfd, whose
kernel lock orders what was written before it.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from ..core.root import REPO
from . import machine


class NotHere(RuntimeError):
    """A firmware program asked for on a machine that has no way to run it."""


QEMU_DOCKERFILE = REPO / "docker" / "qemu.Dockerfile"
QEMU_ARGS = ("-cpu", "max")  # every CPU feature QEMU's TCG has


def native() -> bool:
    return machine.host().arch == "x86_64"


def emulator_key() -> str:
    return hashlib.sha256(QEMU_DOCKERFILE.read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:16]


def emulator_path() -> Path:
    return REPO / "assets" / "cache" / "qemu" / emulator_key() / "qemu-i386-static"


def emulator() -> Path | None:
    """QEMU's i386 emulator on ARM64 Linux: RTB_QEMU_I386, else the cache's; None elsewhere, or with none. Never a stock
    one on PATH, whose mappings land on the boards' peripherals."""
    here, own = machine.host(), os.environ.get("RTB_QEMU_I386")
    if not here.linux or here.arch != "arm64":
        return None
    if not own and not QEMU_DOCKERFILE.is_file():  # a tree without the emulator's recipe has no key to find it by
        return None
    p = Path(own) if own else emulator_path()
    return p if p.is_file() and os.access(p, os.X_OK) else None


def command(program: Path | str) -> list[str]:
    if native():
        return [str(program)]
    emu = emulator()
    if emu is None:
        raise NotHere(f"{program} is a 32-bit x86 program, and this machine ({machine.host().machine}) has no QEMU emulator "
                      "for one")
    return [str(emu), *QEMU_ARGS, str(program)]


def build_emulator(log=print) -> Path:
    """The emulator in the cache, built where it is missing. Of processes that build at once, the first one's stays."""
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
