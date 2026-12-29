"""The firmware builds, and the QEMU that runs them off x86-64, as downloads pinned by sha256. Each is a folder named
for a key of what it is built from, so this tree's code says which it reads.

`RTB_ARTIFACTS` says where the archives are, and `published.json` pins each. `get` finds one, fetches it, or builds it
where nothing is configured to fetch from, or `--build` or `RTB_BUILD=1` asks. Otherwise it says what is missing: a
build takes 25 minutes or more on ARM64."""

from __future__ import annotations

import gzip
import hashlib
import os
import shutil
import tarfile
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .images import Missing, arch, published

CHUNK = 1 << 20
NOT_PACKED = (".lock", ".log")
FETCH_TIMEOUT_S = 60.0  # of a server's silence, not of the whole download


@dataclass(frozen=True)
class Artifact:
    name: str  # `<kind>/<key>`: its folder's last two names
    folder: Path
    there: Callable[[], bool]
    made_by: str
    make: Callable[[], object]
    arch: str | None = None  # the one architecture it is for, if not all

    @property
    def key(self) -> str:
        return f"{self.name}@{self.arch}" if self.arch else self.name

    @property
    def file(self) -> str:
        return self.key.replace("/", "-").replace("@", "-") + ".tar.gz"


def firmware(robots=None) -> list[Artifact]:
    """The firmware builds these robots run, and the emulator where this machine needs it."""
    from ..hosts import x86
    from . import needs

    builds = needs.firmware_builds(robots)
    found = [Artifact(f"{b.stage}/{b.key()}", b.firmware_dir(), b.built, f"docker/world.Dockerfile's {b.stage} stage",
                      b.build) for b in builds]
    if builds and not x86.native():
        found.append(Artifact(f"qemu/{x86.emulator_key()}", x86.emulator_path().parent,
                              lambda: x86.emulator() is not None, "docker/qemu.Dockerfile", x86.build_emulator, arch()))
    return found


def source() -> str | None:
    return os.environ.get("RTB_ARTIFACTS", "").strip().rstrip("/") or None


def get(a: Artifact, build: bool | None = None, say: Callable[[str], object] = lambda line: None) -> Path:
    if a.there():
        return a.folder
    where, pin = source(), published()["artifacts"].get(a.key)
    if where and pin:
        say(f"  fetching {a.name}: {pin['bytes'] / 1e6:.0f} MB from {where}")
        fetch(a, pin, where)
        return a.folder
    why = (f"no archive of it is published for this tree (rtb/install/published.json names others: this tree's {a.made_by} "
           "differs)" if where else "RTB_ARTIFACTS names no folder or address to fetch it from")
    if build is None:
        build = where is None or os.environ.get("RTB_BUILD") == "1"
    if not build:
        raise Missing(f"{a.name} is not on this machine, and {why}. Build it here with `rtb setup --build` ({a.made_by})")
    say(f"  building {a.name} ({a.made_by}): {why}")
    a.make()
    return a.folder


def fetch(a: Artifact, pin: dict, where: str) -> None:
    """Fetch an archive, check it against its pin, and only then unpack it. The folder appears whole or not at all."""
    a.folder.parent.mkdir(parents=True, exist_ok=True)
    mine = f".{a.folder.name}.{os.getpid()}"
    archive, unpacked = a.folder.parent / f"{mine}.tar.gz", a.folder.parent / f"{mine}.unpacking"
    try:
        h, size = hashlib.sha256(), 0
        with _open(where, pin["file"]) as src, open(archive, "wb") as dst:
            while chunk := src.read(CHUNK):
                h.update(chunk)
                size += len(chunk)
                dst.write(chunk)
        if size != pin["bytes"] or h.hexdigest() != pin["sha256"]:
            raise RuntimeError(f"{where}/{pin['file']} is {size} bytes with sha256 {h.hexdigest()}, and "
                               f"rtb/install/published.json pins {pin['bytes']} bytes and {pin['sha256']}: nothing was "
                               "unpacked. Fetch it again, or ask whoever published it")
        shutil.rmtree(unpacked, ignore_errors=True)
        with tarfile.open(archive, "r:gz") as tar:
            tar.extractall(unpacked, filter="data")
        if a.folder.exists() and not a.there():
            shutil.rmtree(a.folder)
        try:
            unpacked.rename(a.folder)
        except OSError:
            if not a.there():
                raise
    finally:
        archive.unlink(missing_ok=True)
        shutil.rmtree(unpacked, ignore_errors=True)


def _open(where: str, file: str):
    if where.startswith(("http://", "https://")):
        request = urllib.request.Request(f"{where}/{file}", headers={"User-Agent": "rtb-setup"})
        return urllib.request.urlopen(request, timeout=FETCH_TIMEOUT_S)
    path = Path(where).expanduser() / file
    if not path.is_file():
        raise FileNotFoundError(f"{path} is not there: RTB_ARTIFACTS names a folder without it")
    return open(path, "rb")


def pack(a: Artifact, out: Path) -> dict:
    """Write the artifact's archive into `out`; returns its pin. It holds no times or owners and its files are in order,
    so the same folder always packs to the same bytes."""
    if not a.there():
        raise Missing(f"{a.name} is not on this machine to pack: `rtb setup --build` makes it ({a.made_by})")
    out.mkdir(parents=True, exist_ok=True)
    path, unpacked = out / a.file, 0
    with open(path, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as zipped, \
            tarfile.open(fileobj=zipped, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for f in sorted(p for p in a.folder.rglob("*") if p.is_file() and p.suffix not in NOT_PACKED):
            info = tarfile.TarInfo(f.relative_to(a.folder).as_posix())
            info.size, info.mode = f.stat().st_size, 0o755 if os.access(f, os.X_OK) else 0o644
            unpacked += info.size
            with open(f, "rb") as data:
                tar.addfile(info, data)
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return {"file": a.file, "bytes": path.stat().st_size, "sha256": h.hexdigest(), "unpacked_bytes": unpacked,
            "from": a.made_by}
