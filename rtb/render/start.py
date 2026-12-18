"""A tree's renderers, each in a container of its own: one for each device the tree's
trials draw on, started by the first trial that needs it (`ensure`) and ending itself once no camera has been
connected for its idle time (rtb/render/__main__.py's `IDLE_S`). Its container's name, of its tree, its device and the
render cache it serves (`name`), is its lock: two trials that start it at once start one, and one of another cache
(`RTB_CACHE`) is another renderer, as its socket is in its own cache's folder. One of its name that runs and does not
answer for `START_S` is hung: it is removed by that name and another started, once, as a shared renderer's fate is
every camera trial's on its device (renderer.py's text).

- **Its container** runs the tree's world image (rtb/install/images.py) as the user who started it, with no network,
  the one GPU it draws on (rtb/hosts/gpus.py's `container_args`) or none, the render cache read-only, and its own
  folder of the cache (`folder`) to write in, where its socket and its log are. No memory limit: what it holds is a
  scene of each world its trials draw (2 GB for the house), and a part for each camera (about 8 MB).
- **Its GPU's driver keeps what it compiles** in the cache's folder `SHADERS`, every tree's renderers' alike. The
  driver compiles a program for each new mix of what a picture asks of OpenGL; with nowhere to keep them (the
  container's home goes with it), every renderer compiled them again, up to 68 ms in one picture of its first trials.
- **No trial pays for it.** It carries the tree's keeper's label (rtb/keeper/wire.py's `KEEPER`) and no trial's: the
  keeper's sweep and its measuring pass it by (rtb/keeper/cleaning.py, measuring.py), and what it uses is the
  machine's other programs' to the keeper's rule (rtb/keeper/room.py). A kind never measured is counted with a
  scene's memory (rtb/keeper/kinds.py's `CAMERA_GB`), so a machine's first trial of a world has room for its scene.
- **Its GPU is judged as it starts** (health.py's `check_gpu`), on the host, with the host's settings.
- **A world's container** (`world_args`) is given the render cache read-only, as its camera reads the visual models'
  names there, and the renderer's socket (wire.py's `SOCKET`): nothing of a GPU's.
"""

from __future__ import annotations

import hashlib
import json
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

FOLDER = "render"  # in the cache: a folder for each tree's renderers
SHADERS = "shaders"  # in FOLDER: what a GPU's driver compiled, for every tree's renderers (the module's text)
CACHE_MOUNT = "/cache"  # where a container sees the render cache
START_S = 60.0  # for a renderer just started to answer
PYTHON = "/rtb/.venv/bin/python"  # the world's image's
WORKERS_ENV = "RTB_RENDER_WORKERS"
_BACKEND_ENVS = ("RTB_RENDERER", "RTB_FILAMENT_API", "RTB_FILAMENT_SW")
_RUNTIME_ENVS = ("RTB_GPU_MIN_FREE_MB",)


def backend(device: str) -> str:
    """Single owner of the renderer backend decision (`'filament'` or `'classic'`)."""
    if device == gpus.CPU or os.environ.get("RTB_RENDERER", "").strip().lower() == "classic":
        return "classic"
    return "filament"


def kind_tag(on_gpu: bool) -> str:
    """Stable keeper kind suffix separating camera draw histories by backend and Filament patch set."""
    if not on_gpu:
        return ""
    if explicit := images.filament_image():
        return explicit
    if backend("gpu:0") == "classic":
        return "classic"
    return f"filament:{images.render_patch_key()}"


def worker_count(device: str) -> int | None:
    """Worker limit for `device` (`RTB_RENDER_WORKERS`, default `auto`): `None` = memory-gated sharding,
    `1` = single-process, `N >= 2` = explicit max worker count."""
    if backend(device) == "classic":
        return 1
    raw = os.environ.get(WORKERS_ENV, "").strip().lower()
    if not raw or raw == "auto":
        return None
    try:
        n = int(raw)
    except ValueError:
        n = 0
    if n < 1:
        raise ValueError(f"{WORKERS_ENV} must be 'auto' or an integer >= 1, got {raw!r}")
    return n


def _check_image(image: str) -> None:
    """Reject stale builds before launching, even if the checkout uses the same seal tag."""
    world, candidate = json.loads(docker_cli.docker("image", "inspect", images.ref("world"), image,
                                                   timeout=docker_cli.STEP_S))
    layers = world["RootFS"]["Layers"]
    labels = candidate["Config"].get("Labels") or {}
    if (candidate["Id"] != image or labels.get("robotaskbench.filament") != images.tree()
            or candidate["RootFS"]["Layers"][:len(layers)] != layers):
        raise ValueError("RTB_FILAMENT_IMAGE must be built on this tree's world image")


def ident() -> str:
    """This tree's renderers' name: deterministic from tree, explicit Filament image, and non-default backend env."""
    key = images.tree()
    extras = [images.filament_image()]
    for env in _BACKEND_ENVS:
        if val := os.environ.get(env, "").strip().lower():
            extras.append(f"{env}={val}")
    if any(extras):
        key = hashlib.sha256(f"{key}/{'/'.join(extras)}".encode()).hexdigest()
    return f"rtb-render{images.TAG}-{key[:12]}"


def folder() -> Path:
    return cache_dir(FOLDER, ident())


def _plain(device: str) -> str:
    return device.replace(":", "")


def socket_path(device: str) -> Path:
    """The socket of this tree's renderer of `device`, on the host."""
    return folder() / f"{_plain(device)}.sock"


def _seen(device: str) -> str:
    """The same socket, as a container sees it."""
    return f"{CACHE_MOUNT}/{FOLDER}/{ident()}/{_plain(device)}.sock"


def name(device: str) -> str:
    """The container of this tree's renderer of `device` for this render cache (the module's text)."""
    cache = hashlib.sha256(str(cache_dir().resolve()).encode()).hexdigest()[:8]
    return f"{ident()}-{cache}-{_plain(device)}"


def preload(device: str, gl_scene: str, seed: int) -> None:
    """Hint one already-built layout to an existing renderer. A miss leaves normal join in charge."""
    from ..blender.visual import visual_dir
    from ..core.world import WorldMap
    from .camera import scene_of

    try:
        name, samples = gl_scene.split(",", 1)[0].rsplit("@", 1)
        path = socket_path(device)
        if not path.exists():
            return
        world = WorldMap.load(name).for_seed(seed)
        if not (visual_dir(world) / "done").exists():
            return
        scene = scene_of(world, samples=int(samples), people=False)
        pipe = wire.connect(path, .25)
        try:
            pipe.send({"op": "preload", "scene": scene})
            pipe.receive(.25)
        finally:
            pipe.close()
    except (OSError, ValueError, wire.Closed, TimeoutError):
        return


def status(device: str) -> dict | None:
    """What this tree's renderer of `device` holds (renderer.py's `status`), or None where none answers."""
    try:
        pipe = wire.connect(socket_path(device), 2.0)
    except OSError:
        return None
    try:
        pipe.send({"op": "status"})
        answer, _ = pipe.receive(5.0)
        return answer.get("status")
    except (OSError, ValueError, wire.Closed, TimeoutError):
        return None
    finally:
        pipe.close()


def ensure(device: str) -> Path:
    """This tree's renderer of `device`, started where none answers (the module's text): its socket on the host. A
    GPU too busy for it is the machine's (health.py's `NoRoom`, `GpuLost`)."""
    from ..keeper import client as keeper
    from ..keeper.wire import KEEPER, PART
    from .health import check_gpu

    explicit = images.filament_image() if device != gpus.CPU else ""
    mode = backend(device)

    def ready() -> bool:
        running = status(device)
        if running is not None and running.get("filament_image", "") != explicit:
            raise NoAnswer("The running renderer does not match the requested Filament image")
        return running is not None

    if ready():
        return socket_path(device)
    if explicit:
        images.ensure("world")
        _check_image(explicit)
        container_image = explicit
    elif mode == "filament":
        images.ensure("render")
        container_image = images.ref("render")
    else:
        images.ensure("world")
        container_image = images.ref("world")
    gpu = gpus.named(device)
    if gpu is not None:
        check_gpu(smi=gpu.smi)
    workers = worker_count(device)
    where, shaders = folder(), f"{CACHE_MOUNT}/{FOLDER}/{SHADERS}"
    groups = sorted({os.stat(node).st_gid for node in (gpu.nodes if gpu is not None else ()) if os.path.exists(node)})
    reports = Path(CACHE_MOUNT) / keeper.socket_path().relative_to(cache_dir())
    forwarded = [arg for env in (*_BACKEND_ENVS, *_RUNTIME_ENVS) if (val := os.environ.get(env))
                 for arg in ("-e", f"{env}={val}")]
    run = ["run", "-d", "--rm", "--name", name(device), "--pull", "never", "--label", f"{KEEPER}={keeper.ident()}",
           "--label", f"{PART}=render", "--network", "none", "--user", f"{os.getuid()}:{os.getgid()}",
           *(arg for gid in groups for arg in ("--group-add", str(gid))),
           *gpus.container_args(gpu, docker_cli.docker_on_wsl2()),
           "-v", f"{cache_dir()}:{CACHE_MOUNT}:ro", "-v", f"{where}:{CACHE_MOUNT}/{FOLDER}/{ident()}",
           "-v", f"{cache_dir(FOLDER, SHADERS)}:{shaders}", "-e", "__GL_SHADER_DISK_CACHE=1",
           "-e", f"__GL_SHADER_DISK_CACHE_PATH={shaders}", *forwarded,
           "-e", f"RTB_CACHE={CACHE_MOUNT}", "-e", "HOME=/tmp", "-e", "PYTHONDONTWRITEBYTECODE=1",
           "-e", "PYTHONPATH=/rtb", "--entrypoint", PYTHON, container_image, "-m", "rtb.render",
           _seen(device), "--device", device, "--keeper", str(reports)]
    if workers is None:
        run.extend(["--workers", "auto"])
    elif workers > 1:
        run.extend(["--workers", str(workers)])
    if explicit:
        run.extend(["--filament-image", explicit])
    deadline, started, removed = time.monotonic() + START_S, False, False
    while not ready():
        if time.monotonic() > deadline:
            if not (started or removed):  # one of its name ran all this time and never answered: hung
                try:
                    docker_cli.docker("rm", "-f", name(device), check=False, timeout=docker_cli.STEP_S)
                except subprocess.TimeoutExpired as slow:
                    raise NoAnswer(f"this tree's renderer of {device} ({name(device)}) hung, and Docker did not "
                                   f"remove it in {docker_cli.STEP_S:g} s") from slow
                deadline, removed = time.monotonic() + START_S, True
                continue
            raise NoAnswer(f"this tree's renderer of {device} ({name(device)}) did not answer in {START_S:g} s"
                           f"{', one of its name hung before it' if removed else ''}: its log is "
                           f"{socket_path(device).with_suffix('.log')}")
        if not started:
            try:
                docker_cli.docker(*run)
                started = True
            except subprocess.CalledProcessError as failed:
                if "is already in use" not in (failed.stderr or ""):  # else another starts it, or one that ended
                    # still goes: tried again
                    raise NoAnswer(f"this tree's renderer of {device} did not start: {(failed.stderr or '').strip()}"
                                   ) from failed
        time.sleep(0.25)
    return socket_path(device)


def stop(device: str) -> bool:
    """End this tree's renderer of `device` now, where one runs: whether there was one. Every camera drawing with it
    stops (renderer.py's text: a shared renderer is a shared fate)."""
    try:
        docker_cli.docker("stop", "-t", "10", name(device), timeout=docker_cli.STEP_S)
        return True
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return False


def world_args(device: str) -> list[str]:
    """`docker run` arguments for a world's container whose cameras draw with this tree's renderer of `device`,
    started where none runs (the module's text)."""
    ensure(device)
    return ["-v", f"{cache_dir()}:{CACHE_MOUNT}:ro", "-e", f"RTB_CACHE={CACHE_MOUNT}",
            "-e", f"{SOCKET}={_seen(device)}"]


def place_world_args(device: str) -> list[str]:
    """`docker run` arguments for a zero-Blender `Place` world container.

    By default routes `Place` worlds through the SAME shared-VRAM `rtb-render` daemon (`world_args(device)`) so
    dozens of concurrent `Place` trials share ONE GPU Vulkan/Filament context with zero per-container GPU passthrough.
    Set `RTB_PLACE_SHARED_RENDER=0` to select per-container GPU passthrough.
    """
    if os.environ.get("RTB_PLACE_SHARED_RENDER", "1").strip().lower() not in ("0", "false", "no"):
        return world_args(device)
    from .health import check_gpu

    gpu = gpus.named(device)
    if gpu is not None:
        check_gpu(smi=gpu.smi)
    groups = sorted({os.stat(node).st_gid for node in (gpu.nodes if gpu is not None else ()) if os.path.exists(node)})
    gl_env = ["-e", "MUJOCO_GL=osmesa"] if gpu is None else []
    return [
        *(arg for gid in groups for arg in ("--group-add", str(gid))),
        *gpus.container_args(gpu, docker_cli.docker_on_wsl2()),
        *gl_env,
        "-v", f"{cache_dir()}:{CACHE_MOUNT}:ro",
        "-e", f"RTB_CACHE={CACHE_MOUNT}",
    ]
