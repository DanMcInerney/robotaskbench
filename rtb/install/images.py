"""RTB's Docker images, each in two parts:

- **A base** (docker/<name>.Dockerfile) holds everything but RTB's code. Its name is a hash of all it is made from, so a
  changed pin gives a new name, never a changed image. It is found here, else pulled from `RTB_REGISTRY`, else built,
  which takes up to an hour.
- **The tree's layer** (docker/tree.Dockerfile) is RTB's own files over the base in one COPY, named by the fingerprint
  of the files this process runs, so an image's name says which code it holds.

A solver's own image starts FROM `solver_base()`: this tree's agent image, under a name that edits don't change."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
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
from ..hosts.machine import host
from ..robots.manifest import Computer

TAG = os.environ.get("RTB_SEAL_TAG", "")  # a suffix on the tree's images' names
SEAL = ("world", "render", "agent", "proxy")  # what every boxed trial runs


def _computers() -> tuple[dict[str, Computer], dict[str, Path]]:
    """The robots' own computers and their manifests, by their images' names. Each image is one robot's."""
    out: dict[str, Computer] = {}
    manifests: dict[str, Path] = {}
    for r in robots.every():
        if r.computer is not None:
            manifest = r.folder / robots.MANIFEST
            if r.computer.image in out or r.computer.image in SEAL:
                raise robots.Refused(f"{manifest}: computer's image {r.computer.image!r} is another's (the seal's are "
                                     f"{', '.join(SEAL)}; the robots' {', '.join(out) or 'none'})")
            out[r.computer.image], manifests[r.computer.image] = r.computer, manifest
    return out, manifests


COMPUTERS, MANIFESTS = _computers()
ROBOTS = tuple(COMPUTERS)
# The bases each base takes programs from. The solver's box takes the makers' packages from the robots' bases, so a
# solver's version is its robot's
DOCKER = REPO / "docker"
AGENT = DOCKER / "agent.Dockerfile"
MADE_FROM: dict[str, tuple[str, ...]] = {
    "render": ("world",),
    "agent": tuple(dict.fromkeys(n for n in re.findall(r"--from=(\w+)", AGENT.read_text("utf-8")) if n in ROBOTS))
             if AGENT.is_file() else (),  # a world's tree holds only its own Dockerfiles
}
TREE_DOCKERFILE = DOCKER / "tree.Dockerfile"
PUBLISHED = Path(__file__).with_name("published.json")  # what a registry and an artifact folder hold, by digest
# What a base copies from the repository besides its own Dockerfile: each must be here, or its name doesn't say it
INPUTS: dict[str, tuple[str, ...]] = {
    "world": ("docker/ros2/fastdds-world.xml", "pyproject.toml", "uv.lock", "firmware", "assets/cache"),
    "render": ("validate/filament/mujoco.patch", "validate/filament/filament.patch"),
    "agent": ("docker/ros2/fastdds-agent.xml", "docker/ros2/profile.sh"),
    "proxy": (),
    **{name: c.base.inputs for name, c in COMPUTERS.items()},
}
# Version control ignores it, and a machine that pulls a base hasn't got it: `_cache_pins` hashes its pins instead
UNHASHED = ("assets/cache",)
# Labels: the checkout a tree's image was built from, the base it stands on, and a base's key
CHECKOUT, ON, BASE_KEY = "robotaskbench.checkout", "robotaskbench.base", "robotaskbench.base-key"
POLL_S = 0.5  # how often a process waiting for the build lock tries it
PULL_TRIES = 2


class Missing(RuntimeError):
    """An image's base is on no source this machine may use."""


class ImageFailed(RuntimeError):
    """An image this process couldn't make."""


@dataclass(frozen=True)
class Failed:
    """How this process failed to make an image, which it doesn't try again: every trial of a run asks."""

    error: Exception
    build: bool  # whether it could build the base here, or only pull it


_failed: dict[str, Failed] = {}  # by image name


class Changed(RuntimeError):
    """RTB's files are no longer the tree this process started on, so its images would hold another tree's code."""


def arch() -> str:
    """The machine's, by Docker's name for it."""
    mine = host().arch
    return "amd64" if mine == "x86_64" else mine


def registry() -> str | None:
    return os.environ.get("RTB_REGISTRY", "").strip().rstrip("/") or None


def tree() -> str:
    key = stamp()["tree_fingerprint"]
    if not key:
        raise ImageFailed("cannot identify the source tree for the image")
    return key


def ref(name: str) -> str:
    _known(name)
    return f"rtb-{name}{TAG}:{tree()}"


SOLVER_BASE = "rtb-solver-base"


def solver_base() -> str:
    return f"{SOLVER_BASE}{TAG}"


def solver_base_named() -> bool:
    said = _docker("image", "inspect", "--format", "{{.Id}}", ref("agent"), solver_base(), check=False)
    ids = said.stdout.split()
    return said.returncode == 0 and len(ids) == 2 and ids[0] == ids[1]


def name_solver_base() -> str:
    """Name this tree's agent image, made if missing, `solver_base()` too."""
    ensure("agent")
    _docker("tag", ref("agent"), solver_base())
    return solver_base()


def _known(name: str) -> None:
    if name not in INPUTS:
        raise ValueError(f"no image {name!r}: RTB's are {', '.join(INPUTS)}")


def _whole(name: str, *, layer: bool = False) -> None:
    """Refuse a robot's computer whose manifest names files that RTB's tree lacks. Asked when an image is made, not when
    the manifest is read: a world's container has no docker/."""
    if name not in COMPUTERS:
        return
    computer = COMPUTERS[name]
    named = [*computer.files.values()] if layer else [f"docker/{name}.Dockerfile", *computer.base.inputs]
    if missing := [path for path in named if not (REPO / path).exists()]:
        raise robots.Refused(f"{MANIFESTS[name]}: its computer names {', '.join(missing)}, which RTB's tree ({REPO}) "
                             "has not, and its images are made from that tree")


# ------------------------------------------------------------------------------------------------ a base's name

def _files(path: str) -> list[Path]:
    """The files an input names. A missing one is refused: hashed as nothing, it would name a base nobody could
    build."""
    p = REPO / path
    if p.is_file():
        return [p]
    if not p.is_dir():
        raise FileNotFoundError(f"{p} is not here, and an image's base is made from it and named by it: this copy of "
                                "RTB is not whole")
    return sorted(f for f in p.rglob("*") if f.is_file() and f.suffix != ".pyc"
                  and not {"__pycache__", ".venv"} & set(f.relative_to(p).parts))


def _cache_pins() -> dict:
    """What the world's base takes from assets/cache, by its pins."""
    from ..hosts import x86
    from . import needs

    return {"models": {str(m.MODEL_CACHE.relative_to(REPO).as_posix()): sorted(m.MODEL_FILES.items())
                       for m in needs.model_modules(needs.in_world())},
            "menagerie": sorted(needs.MENAGERIE_MODELS),
            "firmware": {b.stage: b.key() for b in needs.firmware_builds(needs.in_world())},
            **({} if x86.native() else {"qemu": x86.emulator_key()})}


def base_key(name: str) -> str:
    """What goes into the base `name`. Line endings count as LF, so a Windows checkout names the same base."""
    _known(name)
    _whole(name)
    h = hashlib.sha256(f"{arch()}\0".encode())
    for path in (f"docker/{name}.Dockerfile", *(i for i in INPUTS[name] if i not in UNHASHED)):
        for f in _files(path):
            h.update(f.relative_to(REPO).as_posix().encode() + b"\0" + f.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    if name == "world":
        h.update(json.dumps(_cache_pins(), sort_keys=True).encode())
    for other in MADE_FROM.get(name, ()):
        h.update(base_key(other).encode())
    return h.hexdigest()[:16]


def base_ref(name: str) -> str:
    return f"rtb-{name}-base:{arch()}-{base_key(name)}"


def published() -> dict:
    """The published bases' and artifacts' digests, which only `rtb setup --publish` writes."""
    if not PUBLISHED.exists():
        return {"images": {}, "artifacts": {}}
    return {"images": {}, "artifacts": {}, **json.loads(PUBLISHED.read_text(encoding="utf-8"))}


def write_published(body: dict) -> None:
    PUBLISHED.write_text(json.dumps(body, indent=1, sort_keys=True) + "\n", encoding="utf-8")


# ------------------------------------------------------------------------------------------------------- Docker

def _docker(*args: str, check: bool = True, show: bool = False) -> subprocess.CompletedProcess:
    """Run a docker command, as all of this module's are. `show` prints it as it goes, and captures nothing."""
    run = subprocess.run(["docker", *args], capture_output=not show, text=True, encoding="utf-8", errors="replace",
                         env={**os.environ, "DOCKER_BUILDKIT": "1"})
    if check and run.returncode != 0:
        raise RuntimeError(f"docker {' '.join(args[:3])} ... failed:\n{((run.stdout or '') + (run.stderr or ''))[-3000:]}")
    return run


def present(*refs: str) -> set[str]:
    if not refs:
        return set()
    said = _docker("image", "inspect", "--format", "{{json .RepoTags}}", *refs, check=False)
    have = {tag for line in said.stdout.splitlines() if line.startswith("[") for tag in json.loads(line)}
    return {r for r in refs if r in have}


@contextlib.contextmanager
def _lock() -> Iterator[None]:
    """One build at a time on this machine: Docker fails the second of two builds of one name."""
    from ..core.paths import cache_dir
    from ..hosts.machine import Lock

    while (lock := Lock.take(cache_dir("locks") / "images.lock")) is None:
        time.sleep(POLL_S)
    with lock:
        yield


# ------------------------------------------------------------------------------------------------------ the images

def missing(*names: str) -> list[str]:
    """Which of this tree's images this machine lacks, by one Docker command."""
    refs = {name: ref(name) for name in dict.fromkeys(names)}
    have = present(*refs.values())
    return [name for name, r in refs.items() if r not in have]


def ensure(*names: str, build: bool | None = None, show: bool = False) -> list[str]:
    """Make this tree's images that are missing, and return their names. `build`: whether a base that no registry has
    may be built here (None: see `_may_build`)."""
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
        except Changed:  # the files moved under the build, so what it made is no tree's
            _docker("rmi", *(ref(name) for name in made), check=False)
            raise
    if "world" in made:  # once a tree: Docker sizes every image to list some (measured: 19 CPU seconds for 600)
        _forget()
    return made


def _same_tree() -> None:
    now = current_tree()
    if now is not None and stamp()["tree_fingerprint"] not in (None, now):
        raise Changed(f"RTB's files changed since this process started (tree {tree()} then, {now} now), and its images "
                      "are named for the tree it started on: start the command again")


def _layer(name: str, on: str) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        dockerfile = TREE_DOCKERFILE
        if name in COMPUTERS:
            dockerfile = Path(tmp) / f"{name}.tree.Dockerfile"
            dockerfile.write_text(robot_layer(name), encoding="utf-8")
        _docker("build", "-q", "-f", str(dockerfile), "--target", name, "--build-arg", f"BASE={on}",
                *(["--build-arg", f"RTB_TREE={stamp()['tree_fingerprint'] or ''}"] if name in ("world", "render") else []),
                "--label", f"{CHECKOUT}={REPO}", "--label", f"{ON}={on}", "-t", ref(name), str(REPO))


# In every robot's computer: it starts RTB's device programs there
LAUNCHER = ("/opt/rtb/realtime/launcher.py", "rtb/hosts/realtime/launcher.py")


def robot_files(name: str) -> tuple[tuple[str, str], ...]:
    """Each place in the image, and the file of RTB's tree that goes there."""
    return (LAUNCHER, *COMPUTERS[name].files.items())


def robot_layer(name: str) -> str:
    """The Dockerfile of a robot's computer's layer: one COPY, so RTB's files are the image's one layer."""
    _whole(name, layer=True)
    copies = "".join(f"COPY {source} {place}\n" for place, source in robot_files(name))
    return (f"ARG BASE=scratch\n\nFROM scratch AS {name}-files\n{copies}\nFROM ${{BASE}} AS {name}\n"
            f"COPY --from={name}-files / /\n")


def _forget() -> None:
    """Remove this checkout's images of other trees. Docker keeps one that a container still uses."""
    mine = {ref(name).partition(":")[0] for name in (*SEAL, *COMPUTERS)}
    said = _docker("image", "ls", "--filter", f"label={CHECKOUT}={REPO}", "--format", "{{.Repository}}:{{.Tag}}", check=False)
    old = [r for r in said.stdout.split() if r.partition(":")[0] in mine and r.partition(":")[2] != tree()]
    if old:
        _docker("rmi", *old, check=False)


# -------------------------------------------------------------------------------------------------------- the bases

def _may_build(build: bool | None) -> bool:
    """Whether a base may be built here: as asked, else only with no registry configured or with `RTB_BUILD=1`."""
    return build if build is not None else registry() is None or os.environ.get("RTB_BUILD") == "1"


def base(name: str, build: bool | None = None, show: bool = False) -> str:
    """The base of the image `name`: here already, pulled, or built. `Missing` if none of them may be."""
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
    """Pull a base by the digest published.json pins, else by its name. Returns why it could not, or ""."""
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
        _docker("rmi", remote, check=False)
    return ""


def _build_base(name: str, show: bool) -> None:
    args = ["build", *([] if show else ["-q"]), "-f", str(DOCKER / f"{name}.Dockerfile"), "--label",
            f"{BASE_KEY}={base_key(name)}", "-t", base_ref(name)]
    with contextlib.ExitStack() as stack:
        if name == "world":
            args += ["--build-context", f"models={stack.enter_context(_models())}"]
        for other in MADE_FROM.get(name, ()):
            args += ["--build-context", f"{other}=docker-image://{base(other, build=True, show=show)}"]
        _docker(*args, str(REPO), show=show)


@contextlib.contextmanager
def _models() -> Iterator[Path]:
    """A folder with only what the world's base takes from assets/cache: the robots' models at their pins and, where the
    firmware runs under QEMU, its builds and the emulator. What is missing is fetched or built first."""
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

def _repo_path(image: str) -> tuple[str, str]:
    name = image.partition("@")[0]
    first, sep, rest = name.partition("/")
    if sep and ("." in first or ":" in first or first == "localhost"):
        name = rest
    repo, colon, tag = name.rpartition(":")
    if not colon or "/" in tag:
        return name, "latest"
    return repo, tag


def push_image(local: str, where: str, show: bool = False) -> str:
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
    """Push each named image's base, built first if missing, and return its pin for published.json."""
    where = (where or registry() or "").strip().rstrip("/") or None
    if where is None:
        raise Missing("no registry to push to: set RTB_REGISTRY to its host and port")
    pins = {}
    for name in names:
        local = base(name, build=True, show=show)
        repo, _, digest = push_image(local, where, show).partition("@")
        pins[local] = {"digest": digest, "bytes": _pull_bytes(repo, digest)}
    return pins


def _pull_bytes(repo: str, digest: str) -> int | None:
    """The bytes a machine with none of its layers pulls. Docker pushes an index of the image and its build's
    attestation; the entry for this architecture is the image."""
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
    """Remove the trees' images whose checkout is gone, then the bases that nothing here stands on or uses. Docker keeps
    one that a container uses."""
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
