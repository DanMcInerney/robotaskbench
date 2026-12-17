"""A microcontroller's firmware built for the PC in a stage of the world image, once per key: the one owner of what
every such build shares. Each kit's build module is one `FirmwareBuild` (rtb/robots/crazyflie/build.py,
rtb/robots/turtlebot3/build.py) and keeps only what is its own (the Crazyflie's tables, for one).

- `key()`: the build's identity, a hash of the stage and its out-stage as written in docker/world.Dockerfile (the
  pinned tags, commits and toolchains) and of the sources' files, with line endings as committed (LF). The world image
  carries both (docker/world.Dockerfile copies them), so an episode there has the key of the build it runs.
  `firmware_dir()`: where a build of that key lives, assets/cache/<stage>/<key>/.
- `build()`: `docker build -f docker/world.Dockerfile --target <stage>-out -o DIR`, once per key, never per episode;
  processes that ask at once (test workers) take turns by a lock file in the cache. For a program with no Windows
  build, the stage's image is tagged `<image_tag>:<key>` too, and runs the program on Windows. On ARM64 the stage is
  built for x86-64 all the same, by BuildKit's own QEMU in a builder of its own (`BUILDER`, a container of the pinned
  `BUILDKIT` image, which needs nothing registered on the host): the same toolchain as on x86-64, so the same program.
- `program()`: this platform's program of the current key. `linux(args)`: runs `python3 -m ARGS` where a Linux-only
  program runs (here on Linux; on Windows in the stage's image).
- `identity()`: the key and the program's hash, for the episode cache's key: a kit names its build
  (`firmware_build`), and the robot base's `firmware_identity` gives it.
- `runs_here()`: whether this machine runs the programs, 32-bit x86 ones: an x86-64 machine itself, an ARM64 Linux one
  under QEMU (rtb/hosts/x86.py, which says how: `command`). With neither, `build` and `program` refuse with `NotHere`.

It sits in rtb/kits beside its instances rather than in rtb/hosts: rtb/hosts holds what runs during an episode (the
exchange with a running firmware is rtb/hosts/firmware.py's), and a build is made before any episode, once per key,
like a kit's other assets. It imports nothing outside the standard library (the host adapter, rtb/hosts/machine, which
has the lock and says which platform this is, imports nothing else either), so a kit's firmware module, which imports
its build, runs in a build stage's own image too.
"""

from __future__ import annotations

import hashlib
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from ..hosts import machine, x86
from ..hosts.x86 import NOT_HERE, NotHere, native

from ..core.root import REPO  # noqa: E402 (rtb.core.world's, without its imports: a stage's image has no numpy)
DOCKERFILE = REPO / "docker" / "world.Dockerfile"
# A buildx builder of its own for the stages on ARM64: a container of BuildKit's image, which carries QEMU's emulators and
# runs a foreign stage through them with nothing registered on the host (binfmt_misc)
BUILDER = "rtb-x86"
BUILDKIT = "moby/buildkit@sha256:c5f8862f52499773af85bc07695b2379ef08e8002352b0df2c4864c91d78dabe"  # v0.34.2


def runs_here() -> bool:
    """Whether this machine runs the firmware programs: an x86-64 one itself, an ARM64 Linux one under QEMU (x86.py)."""
    return x86.native() or x86.emulator() is not None


_file_lock = machine.file_lock  # an exclusive lock on a file, across processes, each host's own way (the host adapter's)


@dataclass(frozen=True)
class Source:
    """Files a key hashes: every file under `root`, or only the files `only` names (files a stage borrows from another
    firmware's tree), each named `prefix` + its path under `root`"""

    prefix: str
    root: Path
    only: tuple[str, ...] = ()

    def files(self) -> dict[str, Path]:
        if self.only:
            return {self.prefix + n: self.root / n for n in self.only}
        return {self.prefix + p.relative_to(self.root).as_posix(): p for p in self.root.rglob("*")
                if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"}


@dataclass(frozen=True)
class FirmwareBuild:
    stage: str  # the world image's build stage; its out-stage, `<stage>-out`, exports `outputs`
    title: str  # the firmware's name in messages
    sources: tuple[Source, ...]  # hashed one after another, in this order, each one's files by name
    outputs: tuple[str, ...]
    program_name: str  # the program, as Linux runs it
    windows_program: str | None = None  # its Windows build, where there is one
    image_tag: str | None = None  # no Windows build: the stage's image, tagged `<image_tag>:<key>`, runs it on Windows
    image_dir: Path | None = None  # the world image's own build of the program, Linux's fallback
    how: str = ""  # how to build it, for the message when it is missing

    @property
    def out_stage(self) -> str:
        return self.stage + "-out"

    @property
    def cache(self) -> Path:
        return REPO / "assets" / "cache" / self.stage

    def stage_text(self, dockerfile: Path = DOCKERFILE) -> str:
        """The Dockerfile's build stage and out-stage, as written"""
        return stage_text(self.stage, dockerfile)

    def key(self) -> str:
        h = hashlib.sha256(self.stage_text().encode())
        for source in self.sources:
            files = source.files()
            for name in sorted(files):  # by name as a string: the same order on every platform
                h.update(name.encode() + b"\0")
                h.update(files[name].read_bytes().replace(b"\r\n", b"\n") + b"\0")
        return h.hexdigest()[:16]

    def firmware_dir(self) -> Path:
        return self.cache / self.key()

    def image(self) -> str:
        return f"{self.image_tag}:{self.key()}"

    def _image_needed(self) -> bool:
        return self.image_tag is not None and not machine.host().posix

    def _image_present(self) -> bool:
        return subprocess.run(["docker", "image", "inspect", self.image()], capture_output=True).returncode == 0

    def built(self) -> bool:
        d = self.firmware_dir()
        return all((d / f).is_file() for f in self.outputs) and (not self._image_needed() or self._image_present())

    def build(self, force: bool = False, log=print) -> Path:
        """The current key's build in the cache (and, where the program needs it, its stage's image), made with Docker
        unless it is there already: its directory. Processes that ask at once take turns, and the ones that waited find
        the build there. It fails loudly, and never returns without the build."""
        self.check_here()
        dest = self.firmware_dir()
        if self.built() and not force:
            return dest
        self.cache.mkdir(parents=True, exist_ok=True)
        with _file_lock(self.cache / ".build.lock"):
            if self.built() and not force:  # built while this process waited
                return dest
            return self._build(dest, log)

    def _build(self, dest: Path, log) -> Path:
        if shutil.which("docker") is None:
            raise FileNotFoundError("docker is not installed: the firmware is built in docker/world.Dockerfile's "
                                    f"{self.stage} stage")
        env = {**os.environ, "DOCKER_BUILDKIT": "1"}
        tmp = Path(tempfile.mkdtemp(prefix=f".{dest.name}-", dir=self.cache))
        cmd = ["docker", "build", "-f", str(DOCKERFILE), "--target", self.out_stage, "-o", str(tmp), str(REPO)]
        if not native():  # x86-64's stage all the same, through BuildKit's QEMU (the module's docstring)
            _builder(log)
            cmd[1:2] = ["buildx", "build", "--builder", BUILDER, "--platform", "linux/amd64"]
        log(f"{self.stage}: " + " ".join(cmd))
        try:
            subprocess.run(cmd, check=True, env=env)
            missing = [f for f in self.outputs if not (tmp / f).is_file()]
            if missing:
                raise LookupError(f"the {self.out_stage} stage gave no {', '.join(missing)}")
            if self._image_needed():  # the same stage, from Docker's cache: the image the program runs in here
                subprocess.run(["docker", "build", "-q", "-f", str(DOCKERFILE), "--target", self.stage, "-t",
                                self.image(), str(REPO)], check=True, env=env, stdout=subprocess.DEVNULL)
            if dest.exists():
                shutil.rmtree(dest)
            tmp.rename(dest)
        finally:
            if tmp.exists():
                shutil.rmtree(tmp)
        return dest

    def program(self) -> Path:
        """This platform's program: the cache's for the current key (built from exactly these sources), else, on Linux,
        the world image's where it has one (built from the image's own checkout, which is this one when it runs there).
        A Linux-only program is returned on Windows too, as this machine's file system holds it (it runs through
        `linux`). Missing, it says how to build it."""
        self.check_here()
        here = machine.host()
        name = self.windows_program if here.windows and self.windows_program else self.program_name
        p = self.firmware_dir() / name
        if p.is_file():
            return p
        if here.posix and self.image_dir is not None and (self.image_dir / self.program_name).is_file():
            return self.image_dir / self.program_name
        raise FileNotFoundError(f"no {self.title} firmware for key {self.key()}: {self.how}")

    def check_here(self) -> None:
        if not runs_here():
            x86.refusals += 1
            raise NotHere(f"the {self.title} firmware is a 32-bit x86 program, the board's word size, which this machine "
                          f"({platform.machine()}) runs only under QEMU, and it has no QEMU emulator (`rtb setup` fetches "
                          f"it): {NOT_HERE}")

    def identity(self) -> dict:
        """The build an episode runs, for the episode cache's key (a kit's `firmware_identity`): its key (its sources)
        and this platform's program by content, under its stage's name."""
        return {self.stage: {"key": self.key(), "program_sha16": program_sha16(self.program())}}

    def linux(self, args: list[str], work: Path | None = None, timeout_s: float = 600) -> subprocess.CompletedProcess:
        """`python3 -m ARGS` where the program runs, with `--program PATH` appended (this key's program as that place
        sees it): this interpreter on Linux, the stage's image on Windows (no network; its load is the caller's, as
        the test tier's `-n`). `work`, a directory both sides write, is `{work}` in ARGS. Text output, not checked."""
        d = self.build()
        if machine.host().posix:
            args = [a.replace("{work}", str(work)) for a in args] if work else args
            cmd = [sys.executable, "-m", *args, "--program", str(d / self.program_name)]
            return subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=timeout_s)
        if self.image_tag is None:
            raise RuntimeError(f"the {self.title} program has a Windows build: run it here")
        args = [a.replace("{work}", "/work") for a in args] if work else args
        cmd = ["docker", "run", "--rm", "--network", "none", "-e", "PYTHONDONTWRITEBYTECODE=1",
               "-v", f"{REPO}:/repo:ro", "-v", f"{d}:/fw:ro", *(["-v", f"{work}:/work"] if work else []), "-w", "/repo",
               self.image(), "python3", "-m", *args, "--program", f"/fw/{self.program_name}"]
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s,
                              env={**os.environ, "MSYS_NO_PATHCONV": "1"})

    def platform_name(self) -> str:
        """Where `linux` runs, for a report"""
        posix = machine.host().posix
        if posix or self.image_tag is None:
            return "Linux (here)" if posix else "Windows (here)"
        return f"Linux ({self.image()}, Docker Desktop's WSL2 kernel)"


def _builder(log) -> None:
    """The x86-64 stages' builder on another machine (`BUILDER`), made where it is missing."""
    if subprocess.run(["docker", "buildx", "inspect", BUILDER], capture_output=True, check=False).returncode == 0:
        return
    log(f"making the buildx builder {BUILDER} ({BUILDKIT}), whose QEMU builds x86-64's stages here")
    subprocess.run(["docker", "buildx", "create", "--name", BUILDER, "--driver", "docker-container", "--driver-opt",
                    f"image={BUILDKIT}", "--bootstrap"], check=True, capture_output=True)


def stage_text(stage: str, dockerfile: Path = DOCKERFILE) -> str:
    """docker/world.Dockerfile's stage `stage`, with its out-stage (`<stage>-out`) where it has one, as written (LF)."""
    text = dockerfile.read_text(encoding="utf-8").replace("\r\n", "\n")
    m = re.search(rf"^FROM \S+ AS {re.escape(stage)}\n.*?(?=^FROM (?!scratch AS {re.escape(stage + '-out')}))", text,
                  re.S | re.M)
    if not m:
        raise LookupError(f"{dockerfile}: no {stage} stage")
    lines = m.group(0).splitlines()
    while lines and (not lines[-1].strip() or lines[-1].startswith("#")):  # the next stage's comment
        lines.pop()
    return "\n".join(lines) + "\n"


@lru_cache(maxsize=4)
def program_sha16(path: Path) -> str:
    """The first 16 hex digits of a program file's sha256: which binary a run ran"""
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]
