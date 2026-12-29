"""Docker as RTB uses it: the one door for every command that makes an episode's things (`docker`), and what stands on
it alone. Everything RTB makes carries its label (`LABEL`), by which the machine's keeper finds it.
"""

from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

from . import machine

# a teardown's Docker command at the most: one that hangs is given up, so a teardown's length has a bound
STEP_S = 20.0
# Every Docker command runs outside this process's group: a terminal's Ctrl-C would kill a teardown's commands under it.
APART = machine.host().apart()
# Starts that fail for a moment, tried START_TRIES times in all: Docker Desktop refusing a bind mount's own path
# ("\\?\D:\..."), and the daemon's lock and EOF errors when many start at once.
DESKTOP_PATH_ERROR, START_TRIES = "is not a valid Windows path", 3
TRANSIENT_DOCKER_ERRORS = (
    DESKTOP_PATH_ERROR.lower(),
    "xtables lock",
    "another app is currently holding the xtables lock",
    "resource temporarily unavailable",
    "connection reset by peer",
    "unexpected eof",
    "context deadline exceeded",
    "500 internal server error",
    "503 service unavailable",
)
# With less than this free (GiB) where every container writes, the machine is short of disk: WSL and Docker crash at 1
# GB.
HOST_DISK_MIN_GB = 4.0
# On Windows, Docker Desktop's disk grows as a file on one of Windows' drives, here unless its settings name another
# folder
DESKTOP_SETTINGS, DESKTOP_DISK = ("APPDATA", "Docker/settings-store.json"), ("LOCALAPPDATA", "Docker/wsl/disk")
WATCH_WAIT_S = 30.0  # a call in a look at the disk at the most
LABEL = "robotaskbench"


def docker_ready() -> bool:
    if shutil.which("docker") is None:
        return False
    try:
        run = subprocess.run(["docker", "version", "--format", "{{.Server.Version}}"], capture_output=True, text=True,
                             timeout=STEP_S)
    except subprocess.TimeoutExpired:
        return False
    return run.returncode == 0 and bool(run.stdout.strip())


def docker(*args: str, check: bool = True, stderr: bool = False, timeout: float | None = None) -> str:
    """A docker command's output (with `stderr`, its stderr after its stdout), as UTF-8 whatever Windows' own code page
    is."""
    run = subprocess.run(["docker", *_labelled(args)], check=check, capture_output=True, text=True, encoding="utf-8",
                         errors="replace", timeout=timeout, **APART)
    return (run.stdout + run.stderr) if stderr else run.stdout.strip()


def _labelled(args: tuple[str, ...]) -> tuple[str, ...]:
    if args[:1] == ("run",):
        at, name = 1, next((args[i + 1] for i, a in enumerate(args[:-1]) if a == "--name"), "")
    elif args[:2] in (("volume", "create"), ("network", "create")):
        at, name = 2, args[-1]
    else:
        return args
    labelled = any(a == "--label" and b.partition("=")[0] == LABEL for a, b in zip(args, args[1:]))
    return args if labelled else (*args[:at], "--label", f"{LABEL}={name}", *args[at:])


def is_transient_docker_error(text: str) -> bool:
    low = (text or "").lower()
    return any(tok in low for tok in TRANSIENT_DOCKER_ERRORS)


def patiently(*args: str, undo: Callable[[], object] = lambda: None) -> str:
    """`docker`, asked again after a jittered pause where its refusal is transient, once `undo` has cleared what it left."""
    for n in range(1, START_TRIES + 1):
        try:
            return docker(*args)
        except subprocess.CalledProcessError as failed:
            if n == START_TRIES or not is_transient_docker_error(refusal(failed)):
                raise
            undo()
            time.sleep(random.uniform(0.15, 0.5) * n)


def refusal(failed: subprocess.CalledProcessError) -> str:
    return ((failed.stdout or "") + (failed.stderr or "")).strip()


def run_container(name: str, *args: str) -> str:
    """`docker run -d`: the container's id."""
    return patiently("run", "-d", "--name", name, *args, undo=lambda: docker("rm", "-f", name, check=False))


STATE = "{{.State.Running}} {{.State.ExitCode}} {{.State.OOMKilled}}"
NO_SUCH = ("no such object", "no such container")  # Docker's word, in any case, for a container it has not got


def state(container: str) -> tuple[bool, int | None, bool] | None:
    """Whether a container runs, its exit code, and whether the kernel has killed a process of it for memory (under
    whose limit isn't said). One Docker has not got was removed under its maker: it runs no more, its exit code None.
    None when Docker says nothing definite in STEP_S, and it is then taken to run."""
    try:
        said = docker("inspect", "-f", STATE, container, check=False, stderr=True, timeout=STEP_S)
    except (OSError, subprocess.SubprocessError):
        return None
    for line in said.splitlines():  # its stdout's line first, then whatever it said on stderr
        words = line.split()
        if len(words) == 3 and words[0] in ("true", "false") and words[1].lstrip("-").isdigit():
            return words[0] == "true", int(words[1]), words[2] == "true"
    if any(word in said.lower() for word in NO_SUCH):
        return False, None, False
    return None


def logs(container: str) -> str:
    """What a container has printed: its stdout, then its stderr, or a line that says there was no answer in STEP_S."""
    try:
        return docker("logs", container, check=False, stderr=True, timeout=STEP_S)
    except subprocess.TimeoutExpired:
        return f"(docker logs {container} gave no answer in {STEP_S:g} s)\n"


def desktop_drive_free() -> int | None:
    """On Windows, the bytes free on the drive that holds Docker Desktop's disk, which the VM's own `df` can't see; else
    None."""
    if not machine.host().windows:
        return None
    settings = Path(os.environ[DESKTOP_SETTINGS[0]]) / DESKTOP_SETTINGS[1]
    custom = json.loads(settings.read_text(encoding="utf-8")).get("CustomWslDistroDir") if settings.exists() else None
    folder = Path(custom) if custom else Path(os.environ[DESKTOP_DISK[0]]) / DESKTOP_DISK[1]
    if not folder.is_dir():
        raise RuntimeError(f"Docker Desktop's disk isn't in {folder}: the seal's watch can't see the drive it fills")
    return shutil.disk_usage(folder).free
