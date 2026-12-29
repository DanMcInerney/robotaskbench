"""Whether a GPU can take another renderer, asked once, on the host, by whatever starts one (`check_gpu`): an NVIDIA GPU
must be cooler than `RTB_GPU_MAX_C` (85 °C) with `RTB_GPU_MIN_FREE_MB` (4000) free. A refusal is the machine's and voids
the trial, but for a GPU too small ever to have room (`TooSmall`). Other makers' GPUs have no one tool to ask.
"""

from __future__ import annotations

import ctypes
import math
import os
import shutil
import subprocess
import time
from collections.abc import Iterable

from ..core import stopping
from ..hosts.room import MachineUnready
from ..hosts.machine import host
from ..hosts.room import NoAnswer, NoRoom, TooSmall

SMI_S = 20.0  # for nvidia-smi to answer


class GpuSilent(NoAnswer):
    """nvidia-smi didn't answer, so nothing is known of the GPU."""


class GpuLost(MachineUnready):
    """The GPU is gone, and no wait brings it back."""

    failure = "gpu_lost"


def gpu_state(smi: int = 0) -> dict | None:
    """{"temp_c", "free_mb", "used_mb", "util"} by nvidia-smi's index of an NVIDIA GPU. None without nvidia-smi."""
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
    # Only [N/A] for both means unified memory: a cut answer must not put the host's free RAM in place of a GPU's.
    try:
        temp, free, used, util = map(_number, r.stdout.strip().split(","))
        if temp is None or (free is None) != (used is None):
            raise ValueError
    except ValueError:
        raise GpuSilent(f"nvidia-smi returned incomplete GPU telemetry: {text[:200]}") from None
    if free is None:  # a GPU on the system's memory (DGX Spark's GB10)
        free, used = _unified_memory_mb()
    return {"temp_c": temp or 0.0, "free_mb": free, "used_mb": used, "util": util or 0.0}


class _Use(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


class _Memory(ctypes.Structure):
    _fields_ = [(name, ctypes.c_ulonglong) for name in ("total", "free", "used")]


_driver = None  # NVML, once it is open


def gpu_now(smi: int = 0) -> dict | None:
    """`gpu_state`, for asking while cameras draw. To start nvidia-smi holds up every live camera (four a second: the
    median picture of 16 cameras took 47 ms, not 18), and this open connection to the driver does not."""
    global _driver
    if _driver is None:
        try:
            library = ctypes.CDLL("libnvidia-ml.so.1")
        except OSError:
            return None
        if library.nvmlInit_v2():
            return None
        _driver = library
    gpu, temp, use, memory = ctypes.c_void_p(), ctypes.c_uint(), _Use(), _Memory()
    if (_driver.nvmlDeviceGetHandleByIndex_v2(smi, ctypes.byref(gpu))
            or _driver.nvmlDeviceGetTemperature(gpu, 0, ctypes.byref(temp))
            or _driver.nvmlDeviceGetUtilizationRates(gpu, ctypes.byref(use))):
        return None
    if _driver.nvmlDeviceGetMemoryInfo(gpu, ctypes.byref(memory)):  # unified memory, as above
        free, used = _unified_memory_mb()
    else:
        free, used = memory.free / 2**20, memory.used / 2**20
    return {"temp_c": float(temp.value), "free_mb": free, "used_mb": used, "util": float(use.gpu)}


def _number(v: str) -> float | None:
    if v.strip() in ("[N/A]", "N/A"):
        return None
    number = float(v)
    if not math.isfinite(number) or number < 0:
        raise ValueError
    return number


def _unified_memory_mb() -> tuple[float, float]:
    """(free, used) MB of the system's memory, which a unified-memory GPU draws from."""
    info = {}
    with open("/proc/meminfo") as f:
        for line in f:
            key, value = line.split(":", 1)
            info[key] = float(value.split()[0]) / 1024.0
    return info["MemAvailable"], info["MemTotal"] - info["MemAvailable"]


def min_free_mb() -> float:
    return float(os.environ.get("RTB_GPU_MIN_FREE_MB", "4000"))


def too_small(s: dict | None) -> str | None:
    """Why the GPU of state `s` can never take a renderer: its whole memory is under the floor. Else None."""
    if s is None or s["free_mb"] + s.get("used_mb", 0.0) >= min_free_mb():
        return None
    return (f"the GPU has {s['free_mb'] + s.get('used_mb', 0.0):.0f} MB in all, under the {min_free_mb():.0f} MB a "
            "renderer needs free there (RTB_GPU_MIN_FREE_MB): set that lower, or draw on the CPU "
            "(RTB_CAMERA_DEVICE=cpu)")


def never_draws(devices: Iterable[str]) -> str | None:
    """Why a trial that may draw on any of `devices` never could here: each is a GPU too small. Else None."""
    from ..hosts import gpus

    whys = []
    for device in devices:
        gpu = gpus.named(device)
        if gpu is None or gpu.smi is None:
            return None
        try:
            why = too_small(gpu_state(gpu.smi))
        except RuntimeError:  # silent or lost, which is said where a renderer starts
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
    """Wait for the GPU (nvidia-smi's index `smi`, None: nothing to check) to cool and have room, else `NoRoom`."""
    if smi is None:
        return None
    end = time.monotonic() + wait_s
    while True:
        try:
            s = gpu_state(smi)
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
