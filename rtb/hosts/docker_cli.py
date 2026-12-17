"""Docker, as RTB uses it, whoever asks: the one door every command that makes an episode's things goes through
(`docker`), and what stands on it alone: a container's start, state and logs, and on Windows what is free on the
drive that holds Docker Desktop's disk.
Until 30 November 2026 it was part of the seal (rtb/trial/trial.py), which the real-time host and `rtb doctor`
imported for it.

Everything RTB makes in Docker carries its label (`LABEL`). What a trial makes carries its trial's labels too, which
its maker gives (rtb/keeper/client.py's `TrialLine.labels`): by them the machine's keeper measures it, places it and
removes it, at its trial's end or when its owner is gone. Until 1 December 2026 each thing carried its owner
process's name instead, a sweep judged whether that process still lived, and each removal waited its turn on lock
files in the cache. A network is made by the seal (rtb/trial/trial.py's `make_network`), and an image by
rtb/install/images.py, which has a door of its own.
"""

from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
import time
from pathlib import Path

from . import machine

# Each Docker command of a teardown at the most (rtb/hosts/teardown.py): one that hangs is given up, said, and the next
# step runs, so the teardown's whole length has a bound (rtb/trial/trial.py's `Trial.teardown_bound_s`)
STEP_S = 20.0
# Every Docker command runs apart from this process's group (`docker`): a terminal's Ctrl-C, or `timeout -s INT`, goes to
# the whole foreground group, and killed the teardown's own `docker` clients under it while the teardown, its signals held
# (rtb/hosts/teardown.py), went on (a `network rm` killed so was never tried again, and nothing said it). On Windows, a
# process group of its own, which a console's Ctrl-C does not reach (not tried there).
APART = machine.host().apart()
# Docker Desktop now and then refuses a container's start with a bind mount's own path, as "\\?\D:\...", "is not a valid
# Windows path" (twice in M's runs of 4 camera robots at once, 5 November), and under high concurrent launch load Docker
# occasionally returns transient xtables/daemon lock or EOF errors: such starts are retried with jitter after removing
# any half-made container, START_TRIES in all.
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
# Docker's own disk, where every container's writes go, with less free than this (GiB) is short: the machine's
# (rtb/trial/trial.py's `_look_at_disks`). WSL and Docker crashed with C: at 1 GB free on 5 November, and the watch looks
# every DISK_LOOK_S: room for the writes between two looks.
HOST_DISK_MIN_GB = 4.0
# On Windows, Docker Desktop's disk is a file that grows on a drive of Windows' own, in this folder unless its settings
# name another (`CustomWslDistroDir`): `desktop_drive_free`
DESKTOP_SETTINGS, DESKTOP_DISK = ("APPDATA", "Docker/settings-store.json"), ("LOCALAPPDATA", "Docker/wsl/disk")
WATCH_WAIT_S = 30.0  # a call in a look at the disk at the most
# Every container, volume and network RTB makes carries this label, its value the thing's name (`docker`)
LABEL = "robotaskbench"


def docker_ready() -> bool:
    """Docker is installed and its server answers, in STEP_S: one that hangs is not ready (until 2 December 2026 the
    question waited for it as long as it hung)."""
    if shutil.which("docker") is None:
        return False
    try:
        run = subprocess.run(["docker", "version", "--format", "{{.Server.Version}}"], capture_output=True, text=True,
                             timeout=STEP_S)
    except subprocess.TimeoutExpired:
        return False
    return run.returncode == 0 and bool(run.stdout.strip())


def docker_on_wsl2() -> bool:
    """Whether the Docker host's kernel is WSL2's (Docker Desktop on Windows, or a Docker in a WSL2 distribution),
    whose GPU a container reaches through D3D12."""
    return machine.wsl2(docker("info", "--format", "{{.KernelVersion}}", check=False))


def docker(*args: str, check: bool = True, stderr: bool = False, timeout: float | None = None) -> str:
    """A docker command's output (with `stderr`, its stderr after its stdout: a container's logs); `timeout` raises
    subprocess.TimeoutExpired. Every command that makes an episode's network or containers goes through here, so a
    test that records Docker in its place (tests/test_gpu_guard.py) makes nothing real. Docker's output is UTF-8:
    read in Windows' own code page, a log holding a character such as "●" failed to decode.

    Whatever it makes (`docker run`, `volume create`, `network create`) it labels as RTB's, `LABEL` (valued with the
    thing's name, when the command gives none)."""
    run = subprocess.run(["docker", *_labelled(args)], check=check, capture_output=True, text=True, encoding="utf-8",
                         errors="replace", timeout=timeout, **APART)
    return (run.stdout + run.stderr) if stderr else run.stdout.strip()


def _labelled(args: tuple[str, ...]) -> tuple[str, ...]:
    """A Docker command, with RTB's label on what it makes (`docker`'s text)."""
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


def run_container(name: str, *args: str) -> str:
    """`docker run -d --name <name> <args>`, its container's id. Docker Desktop's refusal of a bind mount's own path
    (`DESKTOP_PATH_ERROR`) and transient daemon/xtables lock races under concurrent launches are tried again with
    jittered backoff after removing any half-made container; any other refusal raises at once."""
    for start in range(1, START_TRIES + 1):
        try:
            return docker("run", "-d", "--name", name, *args)
        except subprocess.CalledProcessError as failed:
            err = (failed.stderr or "") + "\n" + (failed.stdout or "")
            if start == START_TRIES or not is_transient_docker_error(err):
                raise
            docker("rm", "-f", name, check=False)
            time.sleep(random.uniform(0.15, 0.5) * start)


STATE = "{{.State.Running}} {{.State.ExitCode}} {{.State.OOMKilled}}"
NO_SUCH = ("no such object", "no such container")  # Docker's word, in any case, for a container it has not got


def state(container: str) -> tuple[bool, int | None, bool] | None:
    """Whether a container runs, its exit code, and whether the kernel's out-of-memory killer has killed a process of it
    (`OOMKilled`, which doesn't say under whose limit, and is all that's left of a kill that ended the container's first
    process: cgsample.py's text), all of one moment. A container Docker has not got runs no more, its exit code gone
    with it (None): RTB starts none it asks of here with `--rm`, so it was removed under its maker (by the machine's
    keeper, or by hand). Until 2 December 2026 that was taken for no answer, so for a container that ran (the review's
    K2). None when Docker says nothing definite in STEP_S, and a container is then taken to run."""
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
    """What a container has printed: its stdout, then its stderr (where a Python traceback is); STEP_S at the most, and
    what it said of that when it took longer."""
    try:
        return docker("logs", container, check=False, stderr=True, timeout=STEP_S)
    except subprocess.TimeoutExpired:
        return f"(docker logs {container} gave no answer in {STEP_S:g} s)\n"


def desktop_drive_free() -> int | None:
    """On Windows, the bytes free on the drive that holds Docker Desktop's disk (`DESKTOP_DISK`, or the folder its settings
    name), a file that grows there as its VM writes, whose own `df` counts what the file may grow to, not what the drive
    has; None elsewhere, where Docker's disk is the machine's. A folder that isn't there raises: the watch must see it."""
    if not machine.host().windows:
        return None
    settings = Path(os.environ[DESKTOP_SETTINGS[0]]) / DESKTOP_SETTINGS[1]
    custom = json.loads(settings.read_text(encoding="utf-8")).get("CustomWslDistroDir") if settings.exists() else None
    folder = Path(custom) if custom else Path(os.environ[DESKTOP_DISK[0]]) / DESKTOP_DISK[1]
    if not folder.is_dir():
        raise RuntimeError(f"Docker Desktop's disk isn't in {folder}: the seal's watch can't see the drive it fills")
    return shutil.disk_usage(folder).free
