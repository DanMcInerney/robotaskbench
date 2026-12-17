"""What a run reads that is neither RTB's code nor a Docker image, as downloads with pinned hashes. Each is a folder that only a long build makes:

- the two firmware programs (assets/cache/<stage>/<key>/: 25 minutes or more on ARM64, where BuildKit's QEMU builds
  them for x86-64, rtb/kits/firmware_build.py), and on a machine that isn't x86-64 the QEMU that runs them
  (assets/cache/qemu/<key>/, rtb/hosts/x86.py);
- the cameras' models (the render cache's visuals/<world>-<key>/ and visuals/people-<key>/, rtb/blender/visual.py),
  which only Blender makes, and blender.org has no Blender for ARM64 Linux.

Each folder is named for a key of what it is built from, so this tree's code says which ones it reads (`needed`).
`rtb/install/published.json` names each published one: the archive's file, its bytes, its sha256 and what made it.
`RTB_ARTIFACTS` says where the archives are, a folder or an http(s) address. `get` finds an artifact on this machine, or
fetches it (the bytes checked against the pin before anything is unpacked, the folder moved into place whole), or,
where it may, builds it as before: with no `RTB_ARTIFACTS` set, or when the caller (`rtb setup --build`) or
`RTB_BUILD=1` asks. Otherwise it says in one sentence what is missing and the command (`images.Missing`).

`pack` writes an artifact's archive for publishing: a gzipped tar with the files in name order and no times, owners or
machine in it, so the same folder packs to the same bytes and the same sha256 wherever it is packed. `rtb setup
--publish DIR` is its one caller. Nothing here writes to a server.

The robots' models are no artifact of RTB's: they come from their makers' repositories, pinned there
(rtb/install/needs.py).
"""

from __future__ import annotations

import gzip
import hashlib
import os
import shutil
import tarfile
import urllib.request
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from .images import Missing, arch, published

CHUNK = 1 << 20
NOT_PACKED = (".lock", ".log")  # what a build leaves in its folder that no run reads (a visual model's build.lock, export.log)
FETCH_TIMEOUT_S = 60.0  # a server's silence, not the download's length


@dataclass(frozen=True)
class Artifact:
    name: str  # `<kind>/<key>`: its folder's last two names, and its name where it is published
    folder: Path  # where it is on this machine
    there: Callable[[], bool]  # whether it is, whole
    made_by: str  # what builds it, for published.json's `from` and for the line that says it is missing
    make: Callable[[], object]  # builds it here
    arch: str | None = None  # built for one architecture alone (QEMU, static for the machine it runs on)

    @property
    def key(self) -> str:
        """Its name in published.json."""
        return f"{self.name}@{self.arch}" if self.arch else self.name

    @property
    def file(self) -> str:
        return self.key.replace("/", "-").replace("@", "-") + ".tar.gz"


def firmware(robots=None) -> list[Artifact]:
    """The firmware builds these robots run, at this tree's keys, and the emulator where this machine needs it."""
    from ..hosts import x86
    from . import needs

    builds = needs.firmware_builds(robots)
    found = [Artifact(f"{b.stage}/{b.key()}", b.firmware_dir(), b.built, f"docker/world.Dockerfile's {b.stage} stage",
                      b.build) for b in builds]
    if builds and not x86.native():
        found.append(Artifact(f"qemu/{x86.emulator_key()}", x86.emulator_path().parent,
                              lambda: x86.emulator() is not None, "docker/qemu.Dockerfile", x86.build_emulator, arch()))
    return found


def cameras(worlds: Iterable[str] | None = None) -> list[Artifact]:
    """Every world's visual model (or those of `worlds`, by name) and the people's, at this tree's keys. Naming them
    makes the render cache's folders (rtb/blender/scene.py's `scene_file`), so a caller that only looks asks whether
    there is a cache first."""
    from ..blender.visual import build_people_visual, build_visual, people_visual_dir, visual_dir
    from ..core.world import REPO, WorldMap

    named = None if worlds is None else set(worlds)
    worlds = [w for w in (WorldMap.load(f.stem) for f in sorted((REPO / "worlds").glob("*.yaml"))
                          if f.stem != "assets" and (named is None or f.stem in named))
              if "layout" in w.extra]
    made_by = "Blender 5.2, from the render scene (rtb/blender/visual.py)"
    found = [_visual(visual_dir(w), made_by, lambda w=w: build_visual(w)) for w in worlds]
    return [*found, _visual(people_visual_dir(), made_by, build_people_visual)]


def _visual(folder: Path, made_by: str, make: Callable[[], object]) -> Artifact:
    return Artifact(f"visuals/{folder.name}", folder, lambda: (folder / "done").exists(), made_by, make)


def needed(robots=None) -> list[Artifact]:
    """What a run of these robots (every robot's, by default) reads: `firmware`, and `cameras` if one has a camera."""
    from . import needs

    return [*firmware(robots), *(cameras() if needs.cameras(robots) else [])]


def source() -> str | None:
    """Where the archives are (`RTB_ARTIFACTS`): a folder or an http(s) address, or None."""
    return os.environ.get("RTB_ARTIFACTS", "").strip().rstrip("/") or None


def get(a: Artifact, build: bool | None = None, say: Callable[[str], object] = lambda line: None) -> Path:
    """The artifact's folder on this machine: there, fetched, or built (the module's text says when each)."""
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
    """Fetch the archive `pin` names from `where`, check its bytes against the pin, and unpack it as the artifact's
    folder, which appears whole or not at all: the archive and the unpacking are beside it under names of this
    process's own, and what a broken-off build left in its place goes first."""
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
        except OSError:  # another process's is there already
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
    """Write the artifact's archive into the folder `out` (the module's text: the same bytes wherever it is packed):
    its pin for published.json."""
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
