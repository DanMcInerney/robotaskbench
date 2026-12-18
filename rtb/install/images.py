"""RTB's nine Docker images, each in two parts (`docs/architecture.md`).

Until 29 November 2026 each image was one build from the repository, named `rtb-<name>{RTB_SEAL_TAG}`. Every image
carried RTB's code in its middle, so a changed line rebuilt 396 MB of the world's layers of which 7 MB was code, two
checkouts on one Docker replaced each other's images unless each set a tag (a DGX Spark held 47 tagged copies of the world's
on 29 November), and a sealed episode ran three builds before it started. Now:

- **A base** (docker/<name>.Dockerfile) holds everything but RTB's code: the makers' software, ROS 2, MuJoCo, Mesa, the
  firmware programs. Its name says what went into it, `rtb-<name>-base:<arch>-<key>` (`base_ref`): `key` hashes its
  Dockerfile, the repository's files it copies (`INPUTS`), the pins of what the world's takes from assets/cache, and
  the world's key for an image made from the world's (`FROM_WORLD`). Checkouts with the same pins share one base, and a
  changed pin gives a new name, never a changed image under an old one. It comes (`base`) from this machine's Docker;
  else from a registry, when `RTB_REGISTRY` names one, by the digest rtb/install/published.json pins for that name, or
  by the name where no digest is pinned; else it is built here, which takes up to an hour from nothing, and so only
  when no registry is configured, or when the caller (`rtb setup --build`) or `RTB_BUILD=1` asks.
- **The tree's layer** (docker/tree.Dockerfile): RTB's own files laid over the base in one COPY, as
  `rtb-<name>{TAG}:<tree>` (`ref`), `tree` being the fingerprint of the files this process runs
  (rtb/core/provenance.py: every tracked file and every untracked one git doesn't ignore). It is what the world's image
  has in RTB_TREE and what every result names. So an image's name says which code it holds: two worktrees with
  different code have different images with no tag set, and one with the same code finds its images there.

`ensure(*names)` is the one way an image is made (`trial.build` and the world lane call it). Its first step is a single
`docker image inspect` of the names it wants: with all of them there, it is done, and that is all a run's trial pays
after the first (14 ms on a DGX Spark, where three builds took seconds each). Otherwise, under a lock every
process of this cache shares, it gets each missing image's base and builds its layer, a few seconds. It refuses when
the files are no longer the tree this process started on (`Changed`): the image would carry one tree's name and
another's code. A pull or a build that failed is not run again in the same process (`Failed`): a run's every trial
asks, and each would otherwise wait out the same failure. Every failure to make an image is an `ImageFailed`, the first
time and each time after, raised from what stopped it. One that could only pull doesn't stand in the way of one that
may build (`rtb setup --build`), which asks for more. Then it removes this checkout's images of other trees
(`_forget`), which Docker refuses while a container still uses one, so a checkout holds one tree's images and not one
for every edit.

`RTB_SEAL_TAG` still adds its suffix to the tree's images' names, as it did, for the makers who set one (it is not
needed: the tree's fingerprint tells checkouts apart). Bases carry no tag: their names are their content.

**A solver's own image** starts FROM `rtb-solver-base{TAG}` (`solver_base`, rtb/examples/*/Dockerfile): this tree's
agent image, the box a solver runs in, by a name that stays the same from one edit of the checkout to the next, as
`ref`'s does not. `rtb setup` names it (`name_solver_base`), again each time it runs.

What a base cannot be made from is said in one sentence, with the command (`Missing`).

For the host adapter (rtb/hosts/machine.py, A1's): `arch` is this module's one fact about the host.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import tempfile
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from .. import robots
from ..core.provenance import current_tree, stamp
from ..core.world import REPO

TAG = os.environ.get("RTB_SEAL_TAG", "")  # a suffix on the tree's images' names, as it was on the images'
SEAL = ("world", "render", "agent", "proxy")  # what every sealed episode runs


def _computers() -> tuple[dict[str, robots.Computer], dict[str, Path]]:
    """The robots' own computers by their images' names, as their manifests name them (rtb/robots/<robot>/robot.yaml's
    `computer`), and each one's manifest. An image is one robot's: its base and its layer are named for it, so a
    second robot's of that name, or one named as the seal's, is refused."""
    out: dict[str, robots.Computer] = {}
    manifests: dict[str, Path] = {}
    for r in robots.every():
        if r.computer is not None:
            manifest = r.folder / robots.MANIFEST
            if r.computer.image in out or r.computer.image in SEAL:
                raise robots.Refused(f"{manifest}: computer's image {r.computer.image!r} is another's (the seal's are "
                                     f"{', '.join(SEAL)}; the robots' {', '.join(out) or 'none'})")
            out[r.computer.image], manifests[r.computer.image] = r.computer, manifest
    return out, manifests


# The robots' own computers and their manifests, and those whose bases take programs from the world's base, built first
COMPUTERS, MANIFESTS = _computers()
ROBOTS = tuple(COMPUTERS)
FROM_WORLD = frozenset({"render", *(name for name, c in COMPUTERS.items() if c.base.from_world)})
DOCKER = REPO / "docker"
TREE_DOCKERFILE = DOCKER / "tree.Dockerfile"
PUBLISHED = Path(__file__).with_name("published.json")  # what a registry and an artifact folder hold, by digest
# What a base copies from the repository besides its own Dockerfile: files, or folders with everything under them; a
# robot's computer's, as its manifest says. tests/test_images.py holds each Dockerfile's COPY lines to this table, so
# a base can't take a file its name doesn't hash. `rtb/hosts/realtime/rtdev.c` and `rtb/hosts/ros_launch.py` are RTB's
# own, compiled or run in a robot's base (docker/tree.Dockerfile says why they aren't the tree's layer's): a change to
# either makes a new base.
INPUTS: dict[str, tuple[str, ...]] = {
    "world": ("docker/ros2/jazzy.sh", "docker/ros2/jazzy-pins.txt", "docker/ros2/fastdds-world.xml", "docker/microduck",
              "pyproject.toml", "uv.lock", "hosts", "firmware", "assets/cache"),
    "render": ("validate/filament/mujoco.patch", "validate/filament/filament.patch"),
    "agent": ("docker/ros2/fastdds-agent.xml", "docker/ros2/profile.sh"),
    "proxy": (),
    **{name: c.base.inputs for name, c in COMPUTERS.items()},
}
# assets/cache is not hashed as files (version control ignores it, and a machine that pulls a base hasn't got it):
# what the world's base takes from it is hashed by its pins (`_cache_pins`)
UNHASHED = ("assets/cache",)
# Labels on what this module builds: the checkout a tree's image was built from and the base it stands on (`_forget`,
# `prune`), and a base's key
CHECKOUT, ON, BASE_KEY = "robotaskbench.checkout", "robotaskbench.base", "robotaskbench.base-key"
POLL_S = 0.5  # how often a process waiting for the build lock tries it
PULL_TRIES = 2  # a pull a registry cut short is tried once more


class Missing(RuntimeError):
    """An image's base is on no source this machine may use: what is missing and the command that gets it."""


class ImageFailed(RuntimeError):
    """An image this process couldn't make (`ensure`), raised from what stopped it."""


@dataclass(frozen=True)
class Failed:
    """How this process failed to make an image (`ensure`)."""

    error: Exception  # what stopped it: `Missing`, or whatever the build or the pull raised
    build: bool  # whether it could build the base here, or only pull it


_failed: dict[str, Failed] = {}  # the images this process couldn't make, by name (`ensure`)


class Changed(RuntimeError):
    """RTB's files are no longer the tree this process started on, so no image may be built under its name."""


def arch() -> str:
    """This machine's architecture as Docker names it (`amd64`, `arm64`): a base is built for the machine it runs on."""
    from ..hosts import x86

    machine = platform.machine().lower()
    return "amd64" if machine in x86.X86_64 else "arm64" if machine in x86.ARM64 else machine


def registry() -> str | None:
    """The registry bases are pulled from (`RTB_REGISTRY`, a host and port, with a path if it has one), or None."""
    return os.environ.get("RTB_REGISTRY", "").strip().rstrip("/") or None


def filament_image() -> str:
    """Only an explicit, immutable local Docker image ID can select the experimental renderer."""
    value = os.environ.get("RTB_FILAMENT_IMAGE", "").strip()
    if value and not re.fullmatch("sha256:[0-9a-f]{64}", value):
        raise ValueError("RTB_FILAMENT_IMAGE requires a full local sha256 image ID")
    return value


@functools.cache
def render_patch_key() -> str:
    """Stable fingerprint of the Filament renderer patches alone (independent of `world` / `uv.lock` bumps)."""
    h = hashlib.sha256()
    for path in INPUTS["render"]:
        for f in _files(path):
            h.update(f.relative_to(REPO).as_posix().encode() + b"\0" + f.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()[:8]


def tree() -> str:
    """Only reuse a tree image when the running code can be identified."""
    key = stamp()["tree_fingerprint"]
    if not key:
        raise ImageFailed("cannot identify the source tree for the image")
    return key


def ref(name: str) -> str:
    """The name of this tree's image `name` on this machine."""
    _known(name)
    return f"rtb-{name}{TAG}:{tree()}"


SOLVER_BASE = "rtb-solver-base"  # what a solver's own Dockerfile starts FROM, before TAG (`solver_base`)


def solver_base() -> str:
    """The name a solver's own image starts FROM (the module's text)."""
    return f"{SOLVER_BASE}{TAG}"


def solver_base_named() -> bool:
    """Whether `solver_base()` is this tree's agent image now."""
    said = _docker("image", "inspect", "--format", "{{.Id}}", ref("agent"), solver_base(), check=False)
    ids = said.stdout.split()
    return said.returncode == 0 and len(ids) == 2 and ids[0] == ids[1]


def name_solver_base() -> str:
    """This tree's agent image, made where it is missing, named `solver_base()` too: that name."""
    ensure("agent")
    _docker("tag", ref("agent"), solver_base())
    return solver_base()


def _known(name: str) -> None:
    if name not in INPUTS:
        raise ValueError(f"no image {name!r}: RTB's are {', '.join(INPUTS)}")


def _whole(name: str, *, layer: bool = False) -> None:
    """A robot's computer `name` is made from RTB's tree: what its manifest names there for its base (its Dockerfile,
    its base's inputs) as the base is named, or for its `layer` (its files) as the layer is made, is in it, or the
    computer is refused by its manifest's path. Not as the manifest is read: a world's container reads every manifest,
    with no docker/ in its tree, and until 2 December 2026 it refused them there, so no TurtleBot3 trial started. A
    package from an `RTB_ROBOTS` folder may name what only RTB's tree holds (rtb/robots/__init__.py)."""
    if name not in COMPUTERS:
        return
    computer = COMPUTERS[name]
    named = [source for _, source in computer.files] if layer else [f"docker/{name}.Dockerfile", *computer.base.inputs]
    if missing := [path for path in named if not (REPO / path).exists()]:
        raise robots.Refused(f"{MANIFESTS[name]}: its computer names {', '.join(missing)}, which RTB's tree ({REPO}) "
                             "has not, and its images are made from that tree")


# ------------------------------------------------------------------------------------------------ a base's name

def _files(path: str) -> list[Path]:
    """The files an input names: itself, or everything under it but what no build context has (.dockerignore). One
    that isn't here is refused: hashed as nothing, it would name a base no machine has and none could build."""
    p = REPO / path
    if p.is_file():
        return [p]
    if not p.is_dir():
        raise FileNotFoundError(f"{p} is not here, and an image's base is made from it and named by it: this copy of "
                                "RTB is not whole")
    return sorted(f for f in p.rglob("*") if f.is_file() and f.suffix != ".pyc"
                  and not {"__pycache__", ".venv"} & set(f.relative_to(p).parts))


def _cache_pins() -> dict:
    """What the world's base takes from assets/cache, by its pins: each robot's model (its folder, named for its
    commit, and every file's sha256), the Menagerie models' names (their versions are uv.lock's), the firmware builds'
    keys, and on a machine that runs the firmware under QEMU the emulator's."""
    from ..hosts import x86
    from . import needs

    return {"models": {str(m.MODEL_CACHE.relative_to(REPO).as_posix()): sorted(m.MODEL_FILES.items())
                       for m in needs.model_modules(needs.in_world())},
            "menagerie": sorted(needs.MENAGERIE_MODELS),
            "firmware": {b.stage: b.key() for b in needs.firmware_builds(needs.in_world())},
            **({} if x86.native() else {"qemu": x86.emulator_key()})}


def base_key(name: str) -> str:
    """What goes into the base `name`, as 16 hex digits (the module's text). Files count by their path and their bytes
    with line endings as committed (LF), so a Windows checkout names the same base."""
    _known(name)
    _whole(name)
    h = hashlib.sha256(f"{arch()}\0".encode())
    for path in (f"docker/{name}.Dockerfile", *(i for i in INPUTS[name] if i not in UNHASHED)):
        for f in _files(path):
            h.update(f.relative_to(REPO).as_posix().encode() + b"\0" + f.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    if name == "world":
        h.update(json.dumps(_cache_pins(), sort_keys=True).encode())
    if name in FROM_WORLD:
        h.update(base_key("world").encode())
    return h.hexdigest()[:16]


def base_ref(name: str) -> str:
    """The base's name, on this machine and in a registry: what it is for, its architecture and its key."""
    return f"rtb-{name}-base:{arch()}-{base_key(name)}"


def published() -> dict:
    """rtb/install/published.json: `images`, each published base's name with its digest and its size to pull, and
    `artifacts` (rtb/install/artifacts.py). `rtb setup --publish` writes it; nothing else does."""
    if not PUBLISHED.exists():
        return {"images": {}, "artifacts": {}}
    return {"images": {}, "artifacts": {}, **json.loads(PUBLISHED.read_text(encoding="utf-8"))}


def write_published(body: dict) -> None:
    PUBLISHED.write_text(json.dumps(body, indent=1, sort_keys=True) + "\n", encoding="utf-8")


# ------------------------------------------------------------------------------------------------------- Docker

def _docker(*args: str, check: bool = True, show: bool = False) -> subprocess.CompletedProcess:
    """A docker command: every one this module runs, so a test that records Docker in its place makes nothing real.
    `show` lets it print as it goes (a pull's progress, a long build's steps) and captures nothing."""
    run = subprocess.run(["docker", *args], capture_output=not show, text=True, encoding="utf-8", errors="replace",
                         env={**os.environ, "DOCKER_BUILDKIT": "1"})
    if check and run.returncode != 0:
        raise RuntimeError(f"docker {' '.join(args[:3])} ... failed:\n{((run.stdout or '') + (run.stderr or ''))[-3000:]}")
    return run


def present(*refs: str) -> set[str]:
    """Which of these images this machine's Docker has: one command for all of them."""
    if not refs:
        return set()
    said = _docker("image", "inspect", "--format", "{{json .RepoTags}}", *refs, check=False)
    have = {tag for line in said.stdout.splitlines() if line.startswith("[") for tag in json.loads(line)}
    return {r for r in refs if r in have}


@contextlib.contextmanager
def _lock() -> Iterator[None]:
    """One build at a time among the processes that share this cache: Docker fails the second of two builds of one
    name ("already exists"), and the one that waited finds the image there."""
    from ..core.paths import cache_dir
    from ..hosts.machine import Lock

    while (lock := Lock.take(cache_dir("locks") / "images.lock")) is None:
        time.sleep(POLL_S)
    with lock:
        yield


# ------------------------------------------------------------------------------------------------------ the images

def missing(*names: str) -> list[str]:
    """Which of this tree's images `names` this machine doesn't have. The cheap check: one Docker command."""
    refs = {name: ref(name) for name in dict.fromkeys(names)}
    have = present(*refs.values())
    return [name for name, r in refs.items() if r not in have]


def ensure(*names: str, build: bool | None = None, show: bool = False) -> list[str]:
    """This tree's images `names`, made where they are missing (the module's text): the names it had to make. `build`
    says whether a base no registry has may be built here (None: only with no registry configured, or `RTB_BUILD=1`);
    `show` prints a pull's or a build's progress."""
    if not missing(*names):
        return []
    made: list[str] = []
    with _lock():
        todo = missing(*names)  # another process may have made them while this one waited
        if not todo:
            return []
        _same_tree()
        for name in todo:
            before = _failed.get(ref(name))
            if before is not None and (before.build or not _may_build(build)):
                # a run's every trial asks: the pull or the build that failed is not run again
                raise ImageFailed(f"{before.error} (it failed once in this process, which doesn't try it again)"
                                  ) from before.error
            try:
                _layer(name, base(name, build=build, show=show))
            except Exception as e:  # noqa: BLE001 - whatever stopped it stops it for this process
                _failed[ref(name)] = Failed(e, _may_build(build))
                raise ImageFailed(str(e)) from e
            made.append(name)
        try:
            _same_tree()
        except Changed:  # the files moved under the build: what it made is no tree's
            _docker("rmi", *(ref(name) for name in made), check=False)
            raise
        _forget(made)
    return made


def _same_tree() -> None:
    now = current_tree()
    if now is not None and stamp()["tree_fingerprint"] not in (None, now):
        raise Changed(f"RTB's files changed since this process started (tree {tree()} then, {now} now), and its images "
                      "are named for the tree it started on: start the command again")


def _layer(name: str, on: str) -> None:
    """The tree's layer over the base `on`, as this tree's image `name`: docker/tree.Dockerfile's stage, or for a
    robot's computer the layer its manifest names (`robot_layer`)."""
    with tempfile.TemporaryDirectory() as tmp:
        dockerfile = TREE_DOCKERFILE
        if name in COMPUTERS:
            dockerfile = Path(tmp) / f"{name}.tree.Dockerfile"
            dockerfile.write_text(robot_layer(name), encoding="utf-8")
        _docker("build", "-q", "-f", str(dockerfile), "--target", name, "--build-arg", f"BASE={on}",
                *(["--build-arg", f"RTB_TREE={stamp()['tree_fingerprint'] or ''}"] if name in ("world", "render") else []),
                "--label", f"{CHECKOUT}={REPO}", "--label", f"{ON}={on}", "-t", ref(name), str(REPO))


# Every robot's computer has the host's launcher, which starts RTB's device programs there (rtb/hosts/realtime/)
LAUNCHER = ("/opt/rtb/realtime/launcher.py", "rtb/hosts/realtime/launcher.py")


def robot_files(name: str) -> tuple[tuple[str, str], ...]:
    """What the tree's layer puts in the robot's computer `name`: each place in the image, from a file of RTB's tree."""
    return (LAUNCHER, *COMPUTERS[name].files)


def robot_layer(name: str) -> str:
    """The tree's layer of the robot's computer `name`, as docker/tree.Dockerfile has the others': its files in a stage
    FROM scratch, taken over the base in one COPY, which is the image's one layer of RTB's (a RUN would be another)."""
    _whole(name, layer=True)
    copies = "".join(f"COPY {source} {place}\n" for place, source in robot_files(name))
    return (f"ARG BASE=scratch\n\nFROM scratch AS {name}-files\n{copies}\nFROM ${{BASE}} AS {name}\n"
            f"COPY --from={name}-files / /\n")


def _forget(names: list[str]) -> None:
    """Remove this checkout's images `names` of other trees. Docker refuses one a container still uses, which then
    stays until a later build: a running episode keeps its image."""
    for name in names:
        repo = ref(name).partition(":")[0]
        said = _docker("image", "ls", "--filter", f"label={CHECKOUT}={REPO}", "--filter", f"reference={repo}",
                       "--format", "{{.Repository}}:{{.Tag}}", check=False)
        old = [r for r in said.stdout.split() if r.partition(":")[0] == repo and r != ref(name)]
        if old:
            _docker("rmi", *old, check=False)


# -------------------------------------------------------------------------------------------------------- the bases

def _may_build(build: bool | None) -> bool:
    """Whether a base no registry has may be built here: as the caller says, or for None where no registry is
    configured or `RTB_BUILD=1` asks."""
    return build if build is not None else registry() is None or os.environ.get("RTB_BUILD") == "1"


def base(name: str, build: bool | None = None, show: bool = False) -> str:
    """The base of the image `name` on this machine, by its name (`base_ref`): there already, pulled, or built (the
    module's text says when each). `Missing` when none of them may be."""
    local = base_ref(name)
    if present(local):
        return local
    where, why = registry(), ""
    if where:
        why = _pull(local, where, show)
        if not why:
            return local
    if not _may_build(build):
        raise Missing(f"the {name} image's base, {local}, is not on this machine, and {where} doesn't have it "
                      f"({why}): this tree's pins or its docker/ files differ from the published ones. Build it here "
                      "with `rtb setup --build`, which takes up to an hour from nothing")
    _build_base(name, show)
    return local


def _pull(local: str, where: str, show: bool) -> str:
    """Pull the base `local` from the registry `where` and give it its name here: by the digest published.json pins
    for it, which Docker then checks, or by its name where none is pinned. "" when it is here, else why not."""
    repo = local.partition(":")[0]
    pin = published()["images"].get(local)
    remote = f"{where}/{repo}@{pin['digest']}" if pin else f"{where}/{local}"
    for attempt in range(PULL_TRIES):
        pulled = _docker("pull", *([] if show else ["-q"]), remote, check=False, show=show)
        if pulled.returncode == 0:
            break
        why = ((pulled.stderr or "").strip().splitlines() or ["the pull failed"])[-1][:200]
        if attempt + 1 == PULL_TRIES or "not found" in why or "manifest unknown" in why:
            return why
    _docker("tag", remote, local)
    if not pin:
        _docker("rmi", remote, check=False)  # the registry's name for it: its name here stays
    return ""


def _build_base(name: str, show: bool) -> None:
    """Build the base `name` here from docker/<name>.Dockerfile. Docker's cache keeps what an earlier build of it
    made: a base whose last pins changed rebuilds from there, and a broken-off build from its last layer."""
    args = ["build", *([] if show else ["-q"]), "-f", str(DOCKER / f"{name}.Dockerfile"), "--label",
            f"{BASE_KEY}={base_key(name)}", "-t", base_ref(name)]
    with contextlib.ExitStack() as stack:
        if name == "world":
            args += ["--build-context", f"models={stack.enter_context(_models())}"]
        if name in FROM_WORLD:
            args += ["--build-context", f"world=docker-image://{base('world', build=True, show=show)}"]
        _docker(*args, str(REPO), show=show)


@contextlib.contextmanager
def _models() -> Iterator[Path]:
    """A folder holding what the world's base takes from assets/cache and nothing else (docker/world.Dockerfile's
    `models`): the models of the robots it runs (`needs.in_world`) at their pins, fetched first where they are missing, and, on a machine that runs the
    firmware under QEMU, the current keys' builds and the emulator, fetched or built first (rtb/install/artifacts.py);
    on x86-64 the base builds the firmware in its own stages. Hard links where the file system gives them, copies
    otherwise; the cache's other folders (an older key's build, the Menagerie's locks) stay out of the image."""
    from ..hosts import x86
    from . import artifacts, needs

    cache = REPO / "assets" / "cache"
    folders = needs.fetch_models(needs.in_world())
    if not x86.native():
        folders += [artifacts.get(a, build=True) for a in artifacts.firmware(needs.in_world())]
    cache.mkdir(parents=True, exist_ok=True)
    staged = Path(tempfile.mkdtemp(prefix=".base-", dir=cache.parent))
    try:
        for folder in folders:
            for f in (p for p in folder.rglob("*") if p.is_file()):
                to = staged / f.relative_to(cache)
                to.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.link(f, to)
                except OSError:
                    shutil.copy2(f, to)
        yield staged
    finally:
        shutil.rmtree(staged, ignore_errors=True)


# ----------------------------------------------------------------------------------------- publishing, and tidying

REGISTRY_CONTAINER = "rtb-registry"
REGISTRY_VOLUME = "rtb-registry-data"
REGISTRY_IMAGE = "registry:2"
DEFAULT_REGISTRY_PORT = 5000


def loopback_port(where: str | None) -> int | None:
    """If `where` is a loopback registry (`127.0.0.1:PORT` or `localhost:PORT`), return its port; else None."""
    if not where:
        return None
    host_port = where.split("/", 1)[0]
    host, sep, port = host_port.rpartition(":")
    if sep and host in ("127.0.0.1", "localhost") and port.isdigit():
        return int(port)
    return None


def local_registry() -> str | None:
    """Address (`127.0.0.1:PORT`) of RTB's local fleet registry container if it is running here, else None."""
    said = _docker("inspect", "-f", "{{.State.Running}} {{(index (index .NetworkSettings.Ports \"5000/tcp\") 0).HostPort}}",
                   REGISTRY_CONTAINER, check=False)
    parts = said.stdout.strip().split()
    if said.returncode == 0 and len(parts) == 2 and parts[0] == "true" and parts[1].isdigit():
        return f"127.0.0.1:{parts[1]}"
    return None


def ensure_local_registry(port: int = DEFAULT_REGISTRY_PORT, show: bool = False) -> str:
    """Ensure RTB's local fleet Docker registry (`rtb-registry`) is running on `127.0.0.1:<port>` and return its
    address. Reuses an already-running container; starts a stopped one; creates one backed by a persistent volume."""
    import urllib.error
    import urllib.request

    if running := local_registry():
        return running
    state = _docker("inspect", "-f", "{{.State.Status}}", REGISTRY_CONTAINER, check=False)
    if state.returncode == 0:
        _docker("start", REGISTRY_CONTAINER, show=show)
        addr = local_registry() or f"127.0.0.1:{port}"
    else:
        _docker("run", "-d", "--name", REGISTRY_CONTAINER, "--restart", "unless-stopped",
                "-p", f"127.0.0.1:{port}:5000", "-v", f"{REGISTRY_VOLUME}:/var/lib/registry",
                REGISTRY_IMAGE, show=show)
        addr = f"127.0.0.1:{port}"
    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"http://{addr}/v2/", timeout=2) as resp:
                if resp.status == 200:
                    return addr
        except (OSError, urllib.error.URLError):
            time.sleep(0.2)
    raise RuntimeError(f"local fleet registry {REGISTRY_CONTAINER} did not answer on http://{addr}/v2/ in 15 s")


def _repo_path(image: str) -> tuple[str, str]:
    """Split a local image reference into `(repo_path, tag)` suitable for pushing to a registry."""
    name = image.partition("@")[0]
    first, sep, rest = name.partition("/")
    if sep and ("." in first or ":" in first or first == "localhost"):
        name = rest
    repo, colon, tag = name.rpartition(":")
    if not colon or "/" in tag:
        return name, "latest"
    return repo, tag


def push_image(local: str, where: str, show: bool = False) -> str:
    """Push `local` to registry `where` and return its content-addressed digest reference
    (`<where>/<repo>@sha256:...`). Removes the temporary registry tag on this host after pushing."""
    repo_name, tag = _repo_path(local)
    repo = f"{where}/{repo_name}"
    remote = f"{repo}:{tag}"
    _docker("tag", local, remote)
    try:
        _docker("push", *([] if show else ["-q"]), remote, show=show)
        digests = json.loads(_docker("image", "inspect", "--format", "{{json .RepoDigests}}", remote).stdout)
        digest = next(d.partition("@")[2] for d in digests if d.startswith(f"{repo}@"))
        return f"{repo}@{digest}"
    finally:
        _docker("rmi", remote, check=False)


def push(names: tuple[str, ...] = (*SEAL, *ROBOTS), show: bool = False, where: str | None = None) -> dict[str, dict]:
    """Push each named image's base, built here first where it is missing, to `where` (or `RTB_REGISTRY`), under its
    own name: each one's pin for published.json, its digest there and the bytes a machine with none of its layers
    pulls."""
    where = (where or registry() or "").strip().rstrip("/") or None
    if where is None:
        raise Missing("no registry to push to: set RTB_REGISTRY to its host and port, or run `rtb setup --registry`")
    pins = {}
    for name in names:
        local = base(name, build=True, show=show)
        repo = f"{where}/{local.partition(':')[0]}"
        remote = f"{where}/{local}"
        _docker("tag", local, remote)
        try:
            _docker("push", *([] if show else ["-q"]), remote, show=show)
            digests = json.loads(_docker("image", "inspect", "--format", "{{json .RepoDigests}}", remote).stdout)
            digest = next(d.partition("@")[2] for d in digests if d.startswith(f"{repo}@"))
            pins[local] = {"digest": digest, "bytes": _pull_bytes(repo, digest)}
        finally:
            _docker("rmi", remote, check=False)  # the registry's name for it: its name here stays
    return pins


def _pull_bytes(repo: str, digest: str) -> int | None:
    """What a machine with none of its layers pulls for the image `repo@digest`: its config and its layers as the
    registry holds them, compressed. Docker pushes an index (the image and its build's attestation), whose entry for
    this architecture is the image. None where the registry's answer can't be read."""
    def manifest(of: str) -> dict:
        return json.loads(_docker("buildx", "imagetools", "inspect", "--raw", f"{repo}@{of}", check=False).stdout)

    try:
        found = manifest(digest)
        if "manifests" in found:
            found = manifest(next(m["digest"] for m in found["manifests"]
                                  if m.get("platform", {}).get("architecture") == arch()))
        return found["config"]["size"] + sum(layer["size"] for layer in found["layers"])
    except (ValueError, KeyError, StopIteration):
        return None


def prune() -> list[str]:
    """Remove what no checkout on this machine has a use for: a tree's image whose checkout's folder is gone, then a
    base that no remaining tree's image stands on and that is not this tree's own. What it removed. Docker refuses
    an image a container uses, and that one stays."""
    listed = _docker("image", "ls", "--filter", f"label={CHECKOUT}", "--format", "{{.Repository}}:{{.Tag}}", check=False)
    trees = [r for r in listed.stdout.split() if not r.endswith(":<none>")]
    labels = {}
    if trees:
        said = _docker("image", "inspect", "--format", "{{json .RepoTags}}\t{{json .Config.Labels}}", *trees, check=False)
        for line in said.stdout.splitlines():
            tags, _, label = line.partition("\t")
            for tag in json.loads(tags):
                labels[tag] = json.loads(label) or {}
    gone = [r for r in trees if not Path(labels.get(r, {}).get(CHECKOUT, "/")).exists()]
    stood_on = {labels[r].get(ON) for r in trees if r not in gone and r in labels} | {base_ref(n) for n in INPUTS}
    listed = _docker("image", "ls", "--filter", f"label={BASE_KEY}", "--format", "{{.Repository}}:{{.Tag}}", check=False)
    gone += [r for r in listed.stdout.split() if not r.endswith(":<none>") and r not in stood_on]
    removed = [r for r in gone if _docker("rmi", r, check=False).returncode == 0]
    return removed
