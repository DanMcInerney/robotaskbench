"""A tree's renderers: a container for each device its trials draw on, started by the first trial that needs it
(`ensure`) and ending itself once idle. Its name is the lock: two trials that start it at once start one.

It has no network, and the render cache read-only but for its own folder, where its socket and log are. It carries the
keeper's label and no trial's, so no trial pays for it. A world's container gets the cache and the socket, nothing of a
GPU's.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import time
from pathlib import Path

from ..core.paths import cache_dir
from ..hosts import docker_cli, gpus
from ..hosts.room import NoAnswer
from ..install import images
from . import wire
from .wire import SOCKET

FOLDER = "render"  # in the cache
SHADERS = "shaders"  # in FOLDER, for every tree's: what a GPU's driver compiled, up to 68 ms in a picture to do again
CACHE_MOUNT = "/cache"  # where a container sees the render cache
START_S = 60.0  # for a renderer just started to answer
PYTHON = "/rtb/.venv/bin/python"  # the world's image's


def image(device: str) -> str:
    """The renderer's image has a Filament that reads a GPU's pictures back faster. On the CPU that doesn't matter."""
    return "world" if device == gpus.CPU else "render"


def ident() -> str:
    return f"rtb-render{images.TAG}-{images.tree()[:12]}"


def folder() -> Path:
    return cache_dir(FOLDER, ident())


def _plain(device: str) -> str:
    return device.replace(":", "")


def socket_path(device: str) -> Path:
    return folder() / f"{_plain(device)}.sock"


def _seen(device: str) -> str:
    """`socket_path` in a container."""
    return f"{CACHE_MOUNT}/{FOLDER}/{ident()}/{_plain(device)}.sock"


def name(device: str) -> str:
    """The container's name: of the tree, the render cache it serves and the device."""
    cache = hashlib.sha256(str(cache_dir().resolve()).encode()).hexdigest()[:8]
    return f"{ident()}-{cache}-{_plain(device)}"


def status(device: str) -> dict | None:
    return wire.status(socket_path(device))


def ensure(device: str) -> Path:
    """`socket_path` of a renderer that answers, started if need be. One that runs and doesn't answer in `START_S` is
    hung: it is removed and another started, once. A GPU too busy raises health.py's `NoRoom`."""
    from ..keeper import client as keeper
    from ..keeper.wire import KEEPER, PART
    from .health import check_gpu

    if status(device) is not None:
        return socket_path(device)
    images.ensure(image(device))
    gpu = gpus.named(device)
    if gpu is not None:
        check_gpu(smi=gpu.smi)
    where, shaders = folder(), f"{CACHE_MOUNT}/{FOLDER}/{SHADERS}"
    groups = sorted({os.stat(node).st_gid for node in (gpu.nodes if gpu is not None else ()) if os.path.exists(node)})
    reports = Path(CACHE_MOUNT) / keeper.socket_path().relative_to(cache_dir())
    # The kernel splits a container's weight over the three or four CPUs it keeps busy, so each weighs there what a
    # world does. At Docker's own weight a renderer waited up to 250 ms for a CPU; at twenty robots', worlds waited 118
    # ms.
    weight = 4 * keeper.CLOCK_SHARES
    margin = ["-e", f"RTB_GPU_MIN_FREE_MB={least}"] if (least := os.environ.get("RTB_GPU_MIN_FREE_MB")) else []
    run = ["run", "-d", "--rm", "--name", name(device), "--pull", "never", "--label", f"{KEEPER}={keeper.ident()}",
           "--label", f"{PART}=render", "--cpu-shares", str(weight), "--network", "none",
           "--user", f"{os.getuid()}:{os.getgid()}",
           *(arg for gid in groups for arg in ("--group-add", str(gid))),
           *gpus.container_args(gpu),
           "-v", f"{cache_dir()}:{CACHE_MOUNT}:ro", "-v", f"{where}:{CACHE_MOUNT}/{FOLDER}/{ident()}",
           "-v", f"{cache_dir(FOLDER, SHADERS)}:{shaders}", "-e", "__GL_SHADER_DISK_CACHE=1",
           "-e", f"__GL_SHADER_DISK_CACHE_PATH={shaders}", *margin,
           "-e", f"RTB_CACHE={CACHE_MOUNT}", "-e", "HOME=/tmp", "-e", "PYTHONDONTWRITEBYTECODE=1",
           # with huge pages for a big picture, the kernel stops the renderer while it makes one
           "-e", "NUMPY_MADVISE_HUGEPAGE=0",
           "-e", "PYTHONPATH=/rtb", "--entrypoint", PYTHON, images.ref(image(device)), "-m", "rtb.render",
           _seen(device), "--device", device, "--keeper", str(reports)]
    deadline, started, removed = time.monotonic() + START_S, False, False
    log = socket_path(device).with_suffix(".log")
    while status(device) is None:
        if started and not docker_cli.docker("ps", "-q", "--filter", f"name=^{name(device)}$"):
            said = log.read_text(encoding="utf-8").splitlines()[-1:] if log.exists() else []
            raise NoAnswer(f"this tree's renderer of {device} ended as it started: {' '.join(said) or 'it said nothing'}")
        if time.monotonic() > deadline:
            if not (started or removed):  # one of its name ran all this time and never answered
                try:
                    docker_cli.docker("rm", "-f", name(device), check=False, timeout=docker_cli.STEP_S)
                except subprocess.TimeoutExpired as slow:
                    raise NoAnswer(f"this tree's renderer of {device} ({name(device)}) hung, and Docker did not "
                                   f"remove it in {docker_cli.STEP_S:g} s") from slow
                deadline, removed = time.monotonic() + START_S, True
                continue
            raise NoAnswer(f"this tree's renderer of {device} ({name(device)}) did not answer in {START_S:g} s"
                           f"{', one of its name hung before it' if removed else ''}: its log is {log}")
        if not started:
            try:
                docker_cli.docker(*run)
                started = True
            except subprocess.CalledProcessError as failed:
                if "is already in use" not in (failed.stderr or ""):  # else another starts it, or an old one still goes
                    raise NoAnswer(f"this tree's renderer of {device} did not start: {(failed.stderr or '').strip()}"
                                   ) from failed
        time.sleep(0.25)
    return socket_path(device)


def stop(device: str) -> bool:
    """End this tree's renderer of `device`, and with it every camera that draws there: whether there was one."""
    try:
        docker_cli.docker("stop", "-t", "10", name(device), timeout=docker_cli.STEP_S)
        return True
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return False


def world_args(device: str) -> list[str]:
    """`docker run` arguments for a world whose cameras draw with this tree's renderer of `device`."""
    ensure(device)
    return ["-v", f"{cache_dir()}:{CACHE_MOUNT}:ro", "-e", f"RTB_CACHE={CACHE_MOUNT}",
            "-e", f"{SOCKET}={_seen(device)}"]
