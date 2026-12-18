"""`rtb setup`: what RTB needs on this machine, from a clean clone, one step at a time. Each step says first what it'll
take. A step that finds its work done skips it, and what a step fetches or builds is kept as it goes, so running it again
picks up where it stopped. It ends with `rtb doctor`.

**It fetches what it can and builds only what it can't**. Until
29 November 2026 it built everything here: 15 steps and 83 to 105 minutes by its own estimates, seven Docker images
from source, the firmware for 25 minutes or more, and Blender, which has no release for ARM64 Linux, for models a run
only reads. Now each thing a run needs has a place it can come from:

- the images' bases from a registry (`RTB_REGISTRY`, rtb/install/images.py), by digest, with the tree's own layer
  built over each in seconds;
- the firmware builds, QEMU and the cameras' models from an artifact folder or address (`RTB_ARTIFACTS`,
  rtb/install/artifacts.py), each archive checked against its pinned sha256;
- the robots' models from their makers' repositories, as before (rtb/install/needs.py).

With both set, someone who only runs installs no Blender, no Poly Haven and no Rocketbox and builds nothing from
source. `rtb setup --robot <one>` (it repeats) fetches one robot's needs: the seal's three images and its own
computer's, its model, its firmware, and the cameras' models if it has a camera.

What can't be fetched, because neither variable is set or because this tree's pins aren't the published ones (someone
changed a world, the firmware or a Dockerfile), is built here as it always was, but only when nothing is configured to
fetch from, or with `--build`: a machine set up to fetch otherwise stops and says what is missing, in a sentence, and
never starts an hour's build unasked. `--build` is the whole of the old path, for someone who changes worlds or
firmware: it also installs what building needs (Poly Haven's assets, the people's source files, Blender), which the
steps leave out when the artifacts are fetched. Until a public
registry and artifact mirror are configured (`RTB_REGISTRY`, `RTB_ARTIFACTS`), `rtb setup` builds locally.

`rtb setup --publish DIR` is the other side: it packs this machine's artifacts into DIR, pushes the bases to
`RTB_REGISTRY` when it is set, and writes both into rtb/install/published.json, to commit. `rtb setup --prune` removes
the images no checkout on this machine uses.

The figures: disks are measured on a 24-CPU Windows laptop unless a step says estimated; times are estimates on a 24-CPU
machine with a fast link, from the builds' own notes. A fetched step's ("1 min" an artifact, "2 min" an image's base)
are guesses, not yet measured: no pull from a registry over a real link has been timed.

Assets are fetched and no more: `rtb dev assets` also decomposes them (group `worlds`), whose results are committed.
"""

from __future__ import annotations

import hashlib
import platform
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ..blender import BLENDER_RELEASE, BLENDER_SHA256, BLENDER_URL
from ..core.paths import cache_dir
from ..core.cachefile import temp_for
from ..core.root import INSTALLED
from ..core.world import REPO
from .. import robots as manifests  # `robots` names the robots asked for, below
from ..hosts import machine
from . import artifacts, doctor, images, needs

# What Docker keeps besides the images when it builds them: their build stages (compilers, a colcon workspace, a Rust
# toolchain). Estimated.
BUILD_STAGES_GB = 30.0
# Each image: how long its base takes to build from nothing, and its size on Docker's disk; a robot's computer's, as its
# manifest says (rtb/robots/<robot>/robot.yaml)
IMAGES = {"world": ("30 min", 5.6), "render": ("3 min", 0.01), "agent": ("5 min", 5.1), "proxy": ("1 min", 0.1),
          **{r.computer.image: (f"{r.computer.base.minutes} min", r.computer.base.gb)
             for r in manifests.every() if r.computer is not None}}


@dataclass(frozen=True)
class Step:
    name: str
    time: str
    disk_gb: float
    done: Callable[[], bool]  # its work is there already
    run: Callable[[], object]
    note: str = ""


def _sync_sdks() -> None:
    subprocess.run(["uv", "sync", "--group", "sdks"], cwd=REPO, check=True)


def _fetch_assets() -> None:
    from ..blender.assets import fetch

    fetch()


def _fetch_people() -> None:
    from ..blender.people import fetch

    fetch()


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def fetch_blender() -> None:
    """On Linux, blender.org's own release, checked and unpacked in the cache, where `blender_exe` finds it."""
    if not machine.host().linux:
        raise RuntimeError("install Blender 5.2 from blender.org, or set RTB_BLENDER to its blender.exe, and run this again")
    if platform.machine().lower() not in ("x86_64", "amd64"):  # the pinned release is linux-x64: it would unpack and not start
        raise RuntimeError(f"blender.org has no Blender for Linux {platform.machine()}: build 5.2 from source and set RTB_BLENDER, or put it "
                           "on PATH as `blender`, and run this again (README.md, \"On ARM64\")")
    home = cache_dir("blender")
    if (home / BLENDER_RELEASE).exists():  # here already, and this step wouldn't have run if it started
        raise RuntimeError("Blender is unpacked but doesn't start: `rtb doctor` says why, README.md lists its libraries")
    archive = home / f"{BLENDER_RELEASE}.tar.xz"
    if not archive.exists():  # an interrupted download left only its part
        part = temp_for(archive)
        with urllib.request.urlopen(BLENDER_URL, timeout=60) as r, open(part, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
        part.replace(archive)
    if (got := _sha256(archive)) != BLENDER_SHA256:
        archive.unlink()
        raise RuntimeError(f"{BLENDER_URL}: sha256 {got}, not the pinned {BLENDER_SHA256}: run this again")
    unpacking = home / f"{BLENDER_RELEASE}.unpacking"
    shutil.rmtree(unpacking, ignore_errors=True)
    with tarfile.open(archive) as tar:
        tar.extractall(unpacking, filter="data")
    (unpacking / BLENDER_RELEASE).replace(home / BLENDER_RELEASE)
    unpacking.rmdir()
    archive.unlink()


def _artifacts(name: str, found: list, build: bool | None, built: tuple[str, float], note: str = "") -> Step:
    """A step for artifacts of one kind: each one missing is fetched, or built where it may be (artifacts.py's `get`).
    `built` is the time and the disk of building them all; fetched, the time is the link's and the disk the pins'."""
    pins = images.published()["artifacts"]
    fetched = artifacts.source() is not None and all(a.key in pins for a in found)
    size = sum(pins[a.key]["bytes"] for a in found) / 1e6 if fetched else 0.0
    return Step(name, "1 min" if fetched else built[0],
                round(sum(pins[a.key]["unpacked_bytes"] for a in found) / 1e9, 2) if fetched else built[1],
                lambda: all(a.there() for a in found),
                lambda: [artifacts.get(a, build=build, say=print) for a in found],
                f"{size:.0f} MB to fetch" if fetched else note)


def _image(name: str, build: bool | None) -> Step:
    """An image's base, pulled or built, and this tree's layer over it (images.py's `ensure`). Docker's own store is
    the step's memory: a pull or a build cut short goes on from the layers it has."""
    time, disk_gb = IMAGES[name]
    pin = images.published()["images"].get(images.base_ref(name))
    pulled = images.registry() is not None
    note = ("" if not pulled else f"{pin['bytes'] / 1e9:.2f} GB to pull, less the layers another image brought" if pin and pin.get("bytes")
            else f"from {images.registry()}")
    return Step(f"the {name} image", "2 min" if pulled else time, disk_gb, lambda: not images.missing(name),
                lambda: images.ensure(name, build=build, show=True), note)


def steps(robots=None, build: bool = False) -> list[Step]:
    """What `rtb setup` does, in order, for these robots (every robot, by default). With `build`, or with no artifact
    folder to fetch from, it includes what building needs."""
    from ..hosts import x86

    allowed = True if build else None  # None: a missing thing is built only when nothing is configured to fetch it from
    tools = build or artifacts.source() is None  # the cameras' models will be built here: Blender and its sources
    firmware = artifacts.firmware(robots)
    emulator, programs = [a for a in firmware if a.arch], [a for a in firmware if not a.arch]
    listed = [
        # an installed package runs in uv's environment, not in its tree's venv (doctor.py's `sdks`)
        *([Step("the robots' client libraries (uv's group sdks)", "2 min", 0.8, lambda: not doctor.missing_sdks(robots),
                _sync_sdks, "the whole venv")] if needs.sdks(robots) and not INSTALLED else []),
        *([Step("Poly Haven's assets", "5 min", 0.9, lambda: not doctor.missing_assets(), _fetch_assets),
           Step("the people's source files (Rocketbox)", "2 min", 0.4, lambda: not doctor.people_missing(), _fetch_people)]
          if tools else []),
        Step("the robots' models", "1 min", 0.1, lambda: not needs.missing_models(robots),
             lambda: needs.fetch_models(robots), "from their makers' repositories"),
        *([Step("Blender 5.2", "1 min", 1.2, doctor.blender_right, fetch_blender, "Linux only, 0.4 GB to download")]
          if tools else []),
        # a scene's build took 8 to 16 s here and its export 7 to 19 s; the people's bake comes with them
        *([_artifacts("the cameras' models", artifacts.cameras(), allowed, ("5 min", 1.5), "built in Blender, estimated")]
          if needs.cameras(robots) else []),
        # an ARM64 machine runs the 32-bit x86 firmware under QEMU's user-mode emulator (rtb/hosts/x86.py)
        *([_artifacts("QEMU's i386 emulator", emulator, allowed, ("2 min", 0.01), "built in Docker")] if emulator else []),
        # on ARM64, built for x86-64 by BuildKit's QEMU (rtb/kits/firmware_build.py): 15 min each on a DGX Spark
        *([_artifacts("the firmware", programs, allowed, ("10 min" if x86.native() else f"{15 * len(programs)} min", 0.1),
                      "built in Docker")] if programs else []),
        # the world's first: render, Microduck and LeKiwi bases build on its base
        *(_image(name, allowed) for name in needs.images(robots)),
        Step(f"the solvers' base, {images.solver_base()}", "1 s", 0.0, images.solver_base_named,
             images.name_solver_base, "the agent image by the name a solver's own Dockerfile starts FROM"),
    ]
    return listed


def setup_disk_gb(robots=None, build: bool = False) -> float:
    """What `rtb setup` adds to the disk at the most: its steps', and Docker's build stages where it builds images."""
    building = build or images.registry() is None
    return sum(step.disk_gb for step in steps(robots, build)) + (BUILD_STAGES_GB if building else 0.0)


def start_registry(robots: list[str] | None = None) -> int:
    """Start RTB's local fleet Docker registry (`rtb-registry` on 127.0.0.1:5000) and push all locally present base
    images (for `robots`, or all known images) so peer hosts can pull them by digest over SSH loopback tunnels."""
    try:
        selected = list(needs.robots(robots)) if robots else None
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2
    addr = images.ensure_local_registry(show=True)
    print(f"rtb setup: local fleet registry listening at {addr}", flush=True)
    candidates = needs.images(selected) if selected else (*images.SEAL, *images.ROBOTS)
    present_bases = [name for name in candidates if images.present(images.base_ref(name))]
    if present_bases:
        pins = images.push(tuple(present_bases), show=True, where=addr)
        for local, pin in pins.items():
            print(f"  pushed {local} -> {addr}/{local.partition(':')[0]}@{pin['digest']}", flush=True)
    else:
        print("  no local base images built yet; run `rtb setup` to build or fetch them, then re-run `--registry`",
              flush=True)
    print(f"rtb setup: fleet hosts can now pull by digest with RTB_REGISTRY={addr} (or automatically via `rtb run --on`)",
          flush=True)
    return 0


def publish(out: Path) -> int:
    """Pack every artifact a run reads into `out`, push every image's base to `RTB_REGISTRY` when it names one, and
    write what was published into rtb/install/published.json (the module's text). Entries for another architecture
    stay as they were: this machine can't make them again."""
    mine = images.arch()
    body = images.published()
    body["artifacts"] = {k: v for k, v in body["artifacts"].items() if "@" in k and not k.endswith(f"@{mine}")}
    for a in artifacts.needed():
        body["artifacts"][a.key] = pin = artifacts.pack(a, out)
        print(f"  {a.key}: {pin['file']}, {pin['bytes'] / 1e6:.1f} MB, sha256 {pin['sha256'][:16]}...", flush=True)
    if images.registry() is None:
        print("  no RTB_REGISTRY: the images' bases were not pushed, and their pins are as they were", flush=True)
    else:
        body["images"] = {k: v for k, v in body["images"].items() if f":{mine}-" not in k}
        for name, pin in images.push(show=True).items():
            body["images"][name] = pin
            size = "" if pin["bytes"] is None else f", {pin['bytes'] / 1e9:.2f} GB"
            print(f"  {name}: {pin['digest'][:23]}...{size}", flush=True)
    images.write_published(body)
    print(f"rtb setup: wrote {images.PUBLISHED.relative_to(REPO)}; the archives are in {out}. Commit the file: a machine "
          "with RTB_ARTIFACTS and RTB_REGISTRY set to where these are served then fetches them by these pins.", flush=True)
    return 0


def run_setup(robots: list[str] | None = None, build: bool = False) -> int:
    try:
        robots = list(needs.robots(robots)) if robots else None
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2
    info = doctor.docker_info()
    blocking = [*doctor.machine(robots), *doctor.docker(info), *doctor.python()]
    blocked = [line for line in blocking if line.state == "fail"]
    for line in blocked:
        print(f"{line.text}\n  fix: {line.fix}")
    if blocked:
        return 1
    every = steps(robots, build)
    again = "rtb setup" + "".join(f" --robot {r}" for r in robots or ()) + (" --build" if build else "")
    sources = [f"images from {images.registry()}" if images.registry() else "images built here",
               f"artifacts from {artifacts.source()}" if artifacts.source() else "artifacts built here"]
    print(f"rtb setup: {len(every)} steps for {', '.join(robots) if robots else 'every robot'} ({'; '.join(sources)}), at "
          f"most {setup_disk_gb(robots, build):.0f} GB (estimated). Stop it whenever you like: it picks up where it was.",
          flush=True)
    for i, step in enumerate(every, 1):
        note = f", {step.note}" if step.note else ""
        print(f"[{i}/{len(every)}] {step.name}: about {step.time}, {step.disk_gb:g} GB{note}", flush=True)
        try:
            if step.done():
                print("  already there", flush=True)
                continue
            began = time.perf_counter()
            step.run()
            print(f"  done in {time.perf_counter() - began:.0f} s", flush=True)
        except Exception as e:  # noqa: BLE001 (each says what went wrong; none needs a traceback to be acted on)
            print(f"  failed: {e}\nRun `{again}` again once that's fixed: it picks up here.", file=sys.stderr, flush=True)
            return 1
    print("rtb setup: done. Checking the machine:", flush=True)
    return doctor.run_doctor(robots=robots)
