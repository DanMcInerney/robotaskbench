"""A microcontroller's firmware built for the PC, in a stage of docker/world.Dockerfile, once per key and never per
episode. The key hashes the stage and the sources, with LF line endings, and the build is in
assets/cache/<stage>/<key>/. The programs are 32-bit x86, which ARM64 Linux runs under QEMU (rtb/hosts/x86.py).

It imports only the standard library, so a firmware module that imports its build runs in a stage's own image too.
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
from pathlib import Path

from ..core.root import REPO  # not rtb.core.world's: a stage's image has no numpy
from ..hosts import machine, x86

DOCKERFILE = REPO / "docker" / "world.Dockerfile"
# ARM64's buildx builder: BuildKit's image carries QEMU's emulators, so nothing is registered on the host
BUILDER = "rtb-x86"
BUILDKIT = "moby/buildkit@sha256:c5f8862f52499773af85bc07695b2379ef08e8002352b0df2c4864c91d78dabe"  # v0.34.2


@dataclass(frozen=True)
class FirmwareBuild:
    stage: str  # its out-stage, `<stage>-out`, exports `outputs`
    title: str  # in messages
    sources: tuple[Path, ...]  # folders, hashed in this order
    outputs: tuple[str, ...]  # the program first
    image_dir: Path  # the world image's own build, Linux's fallback

    @property
    def cache(self) -> Path:
        return REPO / "assets" / "cache" / self.stage

    def stage_text(self) -> str:
        """The stage and its out-stage, as docker/world.Dockerfile has them (LF)."""
        text = DOCKERFILE.read_text(encoding="utf-8").replace("\r\n", "\n")
        m = re.search(rf"^FROM \S+ AS {self.stage}\n.*?(?=^FROM (?!scratch AS {self.stage}-out))", text, re.S | re.M)
        if not m:
            raise LookupError(f"{DOCKERFILE}: no {self.stage} stage")
        lines = m.group(0).splitlines()
        while lines and (not lines[-1].strip() or lines[-1].startswith("#")):  # the next stage's comment
            lines.pop()
        return "\n".join(lines) + "\n"

    def key(self) -> str:
        h = hashlib.sha256(self.stage_text().encode())
        for source in self.sources:
            files = {p.relative_to(source.parent).as_posix(): p for p in source.rglob("*")
                     if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"}
            for name in sorted(files):  # by name, as the paths' order differs by platform
                h.update(name.encode() + b"\0")
                h.update(files[name].read_bytes().replace(b"\r\n", b"\n") + b"\0")
        return h.hexdigest()[:16]

    def firmware_dir(self) -> Path:
        return self.cache / self.key()

    def image(self) -> str:
        """The stage's, which runs the program on Windows."""
        return f"rtb-{self.stage}:{self.key()}"

    def _image_needed(self) -> bool:
        return not machine.host().posix

    def _image_present(self) -> bool:
        return subprocess.run(["docker", "image", "inspect", self.image()], capture_output=True).returncode == 0

    def built(self) -> bool:
        d = self.firmware_dir()
        return all((d / f).is_file() for f in self.outputs) and (not self._image_needed() or self._image_present())

    def build(self, force: bool = False, log=print) -> Path:
        """The current key's build, made with Docker unless it is there. Processes that ask at once take turns."""
        self.check_here()
        dest = self.firmware_dir()
        if self.built() and not force:
            return dest
        self.cache.mkdir(parents=True, exist_ok=True)
        with machine.file_lock(self.cache / ".build.lock"):
            if self.built() and not force:
                return dest
            return self._build(dest, log)

    def _build(self, dest: Path, log) -> Path:
        if shutil.which("docker") is None:
            raise FileNotFoundError("docker is not installed: the firmware is built in docker/world.Dockerfile's "
                                    f"{self.stage} stage")
        env = {**os.environ, "DOCKER_BUILDKIT": "1"}
        tmp = Path(tempfile.mkdtemp(prefix=f".{dest.name}-", dir=self.cache))
        cmd = ["docker", "build", "-f", str(DOCKERFILE), "--target", f"{self.stage}-out", "-o", str(tmp), str(REPO)]
        if not x86.native():
            _builder(log)
            cmd[1:2] = ["buildx", "build", "--builder", BUILDER, "--platform", "linux/amd64"]
        log(f"{self.stage}: " + " ".join(cmd))
        try:
            subprocess.run(cmd, check=True, env=env)
            missing = [f for f in self.outputs if not (tmp / f).is_file()]
            if missing:
                raise LookupError(f"the {self.stage}-out stage gave no {', '.join(missing)}")
            if self._image_needed():  # from Docker's cache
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
        """The current key's program from the cache, else, on Linux, the world image's own."""
        self.check_here()
        for folder in (self.firmware_dir(), self.image_dir):
            if (folder / self.outputs[0]).is_file():
                return folder / self.outputs[0]
        raise FileNotFoundError(f"no {self.title} firmware for key {self.key()}: `rtb setup` builds it")

    def check_here(self) -> None:
        """It runs on x86-64 itself, or on ARM64 Linux under QEMU."""
        if not (x86.native() or x86.emulator()):
            raise x86.NotHere(
                f"the {self.title} firmware is a 32-bit x86 program, the board's word size, which this machine "
                f"({platform.machine()}) runs only under QEMU, and it has no QEMU emulator (`rtb setup` fetches it)")

    def linux(self, args: list[str], work: Path | None = None, timeout_s: float = 600) -> subprocess.CompletedProcess:
        """`python3 -m ARGS --program PATH` where the program runs: here on Linux, in the stage's image on Windows, with
        no network. `{work}` in ARGS is `work`, a directory both sides write. A failure isn't checked for."""
        d = self.build()
        if machine.host().posix:
            args = [a.replace("{work}", str(work)) for a in args] if work else args
            cmd = [sys.executable, "-m", *args, "--program", str(d / self.outputs[0])]
            return subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=timeout_s)
        args = [a.replace("{work}", "/work") for a in args] if work else args
        cmd = ["docker", "run", "--rm", "--network", "none", "-e", "PYTHONDONTWRITEBYTECODE=1",
               "-v", f"{REPO}:/repo:ro", "-v", f"{d}:/fw:ro", *(["-v", f"{work}:/work"] if work else []), "-w", "/repo",
               self.image(), "python3", "-m", *args, "--program", f"/fw/{self.outputs[0]}"]
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s,
                              env={**os.environ, "MSYS_NO_PATHCONV": "1"})


def _builder(log) -> None:
    if subprocess.run(["docker", "buildx", "inspect", BUILDER], capture_output=True, check=False).returncode == 0:
        return
    log(f"making the buildx builder {BUILDER} ({BUILDKIT}), whose QEMU builds x86-64's stages here")
    subprocess.run(["docker", "buildx", "create", "--name", BUILDER, "--driver", "docker-container", "--driver-opt",
                    f"image={BUILDKIT}", "--bootstrap"], check=True, capture_output=True)
