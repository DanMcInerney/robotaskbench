"""`rtb setup`: gets what RTB needs on this machine, a step at a time. A step whose work is done is skipped, and what it
fetches or builds is kept as it goes, so running it again goes on where it stopped. It ends with `rtb doctor`.

Images come from a registry (`RTB_REGISTRY`), and firmware from an artifact folder or address (`RTB_ARTIFACTS`). Where
neither is set, or with `--build`, they are built here. A machine set up to fetch never starts an hour's build unasked:
it says what is missing.

Disk sizes are measured unless marked estimated. Times are estimates for 24 CPUs and a fast link, and a fetched step's
is a guess."""

from __future__ import annotations

import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ..core.root import INSTALLED
from ..core.world import REPO
from .. import robots as manifests  # `robots` names those asked for, below
from . import artifacts, doctor, images, needs

# The build stages Docker keeps besides the images it builds (compilers, workspaces). Estimated
BUILD_STAGES_GB = 30.0
# Each image's base: how long it takes to build from nothing, and its size on disk
IMAGES = {"world": ("30 min", 5.6), "render": ("3 min", 0.01), "agent": ("5 min", 5.1), "proxy": ("1 min", 0.1),
          **{r.computer.image: (f"{r.computer.base.build.minutes} min", r.computer.base.build.gb)
             for r in manifests.every() if r.computer is not None}}


@dataclass(frozen=True)
class Step:
    name: str
    time: str
    disk_gb: float
    done: Callable[[], bool]
    run: Callable[[], object]
    note: str = ""


def _sync_sdks() -> None:
    subprocess.run(["uv", "sync", "--group", "sdks"], cwd=REPO, check=True)


def _fetch_assets() -> None:
    from ..places.catalog import fetch

    fetch()


def _artifacts(name: str, found: list, build: bool | None, built: tuple[str, float], note: str = "") -> Step:
    """A step for artifacts of one kind. `built`: the time and the disk of building them all."""
    pins = images.published()["artifacts"]
    fetched = artifacts.source() is not None and all(a.key in pins for a in found)
    size = sum(pins[a.key]["bytes"] for a in found) / 1e6 if fetched else 0.0
    return Step(name, "1 min" if fetched else built[0],
                round(sum(pins[a.key]["unpacked_bytes"] for a in found) / 1e9, 2) if fetched else built[1],
                lambda: all(a.there() for a in found),
                lambda: [artifacts.get(a, build=build, say=print) for a in found],
                f"{size:.0f} MB to fetch" if fetched else note)


def _image(name: str, build: bool | None, listed: tuple[str, ...]) -> Step:
    """An image's base, pulled or built, and this tree's layer over it. A build also makes the bases it takes programs
    from, where no step of its own does (`listed`)."""
    time, disk_gb = IMAGES[name]
    pin = images.published()["images"].get(images.base_ref(name))
    pulled = images.registry() is not None
    first = [] if pulled else [n for n in images.MADE_FROM.get(name, ()) if n not in listed]
    disk_gb += sum(IMAGES[n][1] for n in first)
    if not pulled:
        note = f"after the bases it is made from: {', '.join(first)}" if first else ""
    elif pin and pin.get("bytes"):
        note = f"{pin['bytes'] / 1e9:.2f} GB to pull, less the layers another image brought"
    else:
        note = f"from {images.registry()}"
    return Step(f"the {name} image", "2 min" if pulled else time, disk_gb, lambda: not images.missing(name),
                lambda: images.ensure(name, build=build, show=True), note)


def steps(robots=None, build: bool = False) -> list[Step]:
    from ..hosts import x86

    allowed = True if build else None  # None: built only when nothing is configured to fetch from
    firmware = artifacts.firmware(robots)
    emulator, programs = [a for a in firmware if a.arch], [a for a in firmware if not a.arch]
    listed = [
        # an installed package runs in uv's own environment, which setup can't sync
        *([Step("the robots' client libraries (uv's group sdks)", "2 min", 0.8, lambda: not doctor.missing_sdks(robots),
                _sync_sdks, "the whole venv")] if needs.sdks(robots) and not INSTALLED else []),
        Step("the robots' models", "1 min", 0.1, lambda: not needs.missing_models(robots),
             lambda: needs.fetch_models(robots), "from their makers' repositories"),
        *([Step("the worlds' models and textures", "5 min", 0.9, lambda: not doctor.missing_assets(), _fetch_assets,
                "from Poly Haven")] if needs.cameras(robots) else []),
        *([_artifacts("QEMU's i386 emulator", emulator, allowed, ("2 min", 0.01), "built in Docker")] if emulator else []),
        # on ARM64 BuildKit's QEMU builds it for x86-64: 15 min each on a DGX Spark
        *([_artifacts("the firmware", programs, allowed, ("10 min" if x86.native() else f"{15 * len(programs)} min", 0.1),
                      "built in Docker")] if programs else []),
        *(_image(name, allowed, needs.images(robots)) for name in needs.images(robots)),
        Step(f"the solvers' base, {images.solver_base()}", "1 s", 0.0, images.solver_base_named,
             images.name_solver_base, "the agent image by the name a solver's own Dockerfile starts FROM"),
    ]
    return listed


def setup_disk_gb(robots=None, build: bool = False) -> float:
    building = build or images.registry() is None
    return sum(step.disk_gb for step in steps(robots, build)) + (BUILD_STAGES_GB if building else 0.0)


def publish(out: Path) -> int:
    """`rtb setup --publish`: pack every artifact into `out`, push the bases to `RTB_REGISTRY` if it is set, and write
    published.json, to commit. Pins for another architecture stay: this machine can't make them again."""
    mine = images.arch()
    body = images.published()
    body["artifacts"] = {k: v for k, v in body["artifacts"].items() if "@" in k and not k.endswith(f"@{mine}")}
    for a in artifacts.firmware():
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
