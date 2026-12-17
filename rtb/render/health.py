"""Whether a GPU can take a renderer.

- **A health check before a renderer starts** (`check_gpu`): an NVIDIA GPU must be present, cooler than
  `RTB_GPU_MAX_C` (default 85 °C) and have `RTB_GPU_MIN_FREE_MB` (default 4000 MB) free. A hot or full GPU (a game,
  other renderers) is waited on for up to a minute, then the renderer refuses to start, with the reason; a lost GPU
  refuses at once. Nothing is asked of a GPU `nvidia-smi` doesn't list (Intel's, AMD's: the machine has no one tool
  for them), nor of the CPU. Every refusal here is the machine's, by type: a `NoRoom`, a `NoAnswer` where nvidia-smi
  gives none, or `GpuLost`; but for a GPU whose memory in all is under the floor, which no wait makes room on: it is
  rtb/hosts/room.py's `TooSmall`, at once, and no void, since it would only fail again. Until 2 December 2026 such a
  card waited a minute and voided every camera trial three times, and `rtb doctor` said a camera draws on it.
- **Who asks:** whatever starts a renderer, once, on the host and with the host's settings: start.py before a tree's
  renderer's container, link.py before a process's own. Until 1 December 2026 every camera asked as it started, and
  a trial's world, in a container, was told that its stack had asked for it.
- **How many cameras draw at once is the keeper's to hold** (rtb/keeper/room.py: the seconds of each second a
  device's renderer spends drawing trials' pictures).
"""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import time
from collections.abc import Iterable

from ..core import stopping
from ..core.ending import MachineUnready
from ..hosts.machine import host
from ..hosts.room import NoAnswer, NoRoom, TooSmall

SMI_S = 20.0  # for nvidia-smi to answer, at most


class GpuSilent(NoAnswer):
    """nvidia-smi didn't answer: nothing is known of the GPU now."""


class GpuLost(MachineUnready):
    """nvidia-smi says the GPU is gone, which no wait brings back: the machine's, and no lack of room."""

    failure = "gpu_lost"


def gpu_state(smi: int = 0) -> dict | None:
    """{"temp_c", "free_mb", "used_mb", "util"} of an NVIDIA GPU, by nvidia-smi's index of it; None without
    nvidia-smi. Raises `GpuLost` when nvidia-smi says the GPU is gone, and `GpuSilent` when it doesn't answer."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    try:
        r = subprocess.run([exe, "-i", str(smi), "--query-gpu=temperature.gpu,memory.free,memory.used,utilization.gpu",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=SMI_S,
                           **host().apart())  # one a terminal's Ctrl-C ended would say the GPU is gone
    except subprocess.TimeoutExpired:
        raise GpuSilent(f"nvidia-smi didn't say how the GPU is in {SMI_S:g} s") from None
    text = (r.stdout + r.stderr).strip()
    if r.returncode != 0 or "lost" in text.lower() or "no devices" in text.lower():
        raise GpuLost(f"the GPU is not available: {text[:200]}")
    # Only the explicit N/A memory pair denotes unified memory. A truncated
    # response must not substitute the host's free RAM for a discrete GPU's.
    try:
        temp, free, used, util = map(_number, r.stdout.strip().split(","))
        if temp is None or (free is None) != (used is None):
            raise ValueError
    except ValueError:
        raise GpuSilent(f"nvidia-smi returned incomplete GPU telemetry: {text[:200]}") from None
    if free is None:  # a GPU on the system's memory (DGX Spark's GB10) has none of its own to report
        free, used = _unified_memory_mb()
    return {"temp_c": temp or 0.0, "free_mb": free, "used_mb": used, "util": util or 0.0}


def _number(v: str) -> float | None:
    """nvidia-smi's figure, or None where it says [N/A]."""
    if v.strip() in ("[N/A]", "N/A"):
        return None
    number = float(v)
    if not math.isfinite(number) or number < 0:
        raise ValueError
    return number


def _unified_memory_mb() -> tuple[float, float]:
    """(free, used) MB of the system's memory, which a unified-memory GPU draws from: /proc/meminfo's MemAvailable."""
    info = {}
    with open("/proc/meminfo") as f:
        for line in f:
            key, value = line.split(":", 1)
            info[key] = float(value.split()[0]) / 1024.0
    return info["MemAvailable"], info["MemTotal"] - info["MemAvailable"]


def min_free_mb() -> float:
    """The memory a GPU must have free before another renderer starts there."""
    return float(os.environ.get("RTB_GPU_MIN_FREE_MB", "4000"))


def too_small(s: dict | None) -> str | None:
    """Why the GPU whose state is `s` (`gpu_state`) can never start a renderer: its memory in all is under the floor.
    None where it can, or nothing is known."""
    if s is None or s["free_mb"] + s.get("used_mb", 0.0) >= min_free_mb():
        return None
    return (f"the GPU has {s['free_mb'] + s.get('used_mb', 0.0):.0f} MB in all, under the {min_free_mb():.0f} MB a "
            "renderer needs free there (RTB_GPU_MIN_FREE_MB): set that lower, or draw on the CPU "
            "(RTB_CAMERA_DEVICE=cpu)")


def never_draws(devices: Iterable[str]) -> str | None:
    """Why a trial that may draw on any one of `devices` (its ask's, rtb/hosts/realtime/asks.py) could never start its
    renderer on this machine: each is a GPU too small for one (`too_small`). None where one is not, is the CPU or a GPU
    nvidia-smi doesn't list, or where nothing is known of it (said where a renderer starts). A run's machine names such
    a trial's kind as one it could never hold (rtb/bench/machine.py), so that another machine draws it."""
    from ..hosts import gpus

    whys = []
    for device in devices:
        gpu = gpus.named(device)
        if gpu is None or gpu.smi is None:
            return None
        try:
            why = too_small(gpu_state(gpu.smi))
        except RuntimeError:  # silent or lost: said where a renderer starts
            return None
        if why is None:
            return None
        whys.append(f"{device}: {why}")
    return "; ".join(whys) or None


def _too_busy(s: dict | None) -> str | None:
    max_c = float(os.environ.get("RTB_GPU_MAX_C", "85"))
    if s is None or (s["temp_c"] < max_c and s["free_mb"] >= min_free_mb()):
        return None
    return (f"the GPU is too busy for another renderer: {s['temp_c']:.0f} °C (limit {max_c:.0f}), "
            f"{s['free_mb']:.0f} MB free (need {min_free_mb():.0f})")


def check_gpu(wait_s: float = 60.0, smi: int | None = 0) -> dict | None:
    """Wait until the GPU is cool and has room for one more renderer; `NoRoom` if it does not within wait_s, and
    `TooSmall` at once where it never can (`too_small`). `smi` is nvidia-smi's index of the GPU (a slot's `smi`);
    None, a GPU nvidia-smi doesn't list or the CPU, has nothing to check."""
    if smi is None:
        return None
    end = time.monotonic() + wait_s
    while True:
        try:
            s = gpu_state(smi) if smi else gpu_state()  # the first GPU's asked as it always was
            if (never := too_small(s)) is not None:
                raise TooSmall(never)
            why = _too_busy(s)
        except GpuSilent as silent:
            s, why = None, str(silent)
        if why is None:
            return s
        if time.monotonic() > end:
            raise NoRoom(why)
        stopping.sleep(2.0)
