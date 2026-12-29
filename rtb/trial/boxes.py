"""A solver's box: what every one is started with and given, and what is kept of it."""

from __future__ import annotations

import contextlib
import io
import subprocess
import tarfile
import threading
import time
from pathlib import Path

from ..box.network import WayOut
from ..box.share import Share
from ..box.solver import WORK
from .channel import ENV as TASKS_ENV
from ..hosts import docker_cli
from ..hosts.docker_cli import APART, STEP_S
from ..kits.wire import CABLE_IF

BOX_RUN = "/run/rtb"  # the box's volume, in the box
TASKS = "tasks"
BOX_TASKS = f"{BOX_RUN}/{TASKS}"
TASK_COMMAND = "/usr/local/bin/rtb-task"
BOX_PIDS = 2048  # Docker's default is no limit
LOGIN_WAIT_S = 60.0  # for the robot, booting, to leave its login's key


def args(share: Share, volume: str) -> list[str]:
    return [*share.docker_args(), "--pids-limit", str(BOX_PIDS), "--log-driver", "none",
            "--mount", f"type=volume,source={volume},target={BOX_RUN}"]


def environment(robot: str, cable, way_out: WayOut) -> list[str]:
    """A box's environment, which is the solver's contract. `ROBOT_INTERFACE` is for ROS 2, where the robot has a wired
    network of its own (docker/agent-entrypoint.sh)."""
    values = {"ROBOT_HOST": robot, TASKS_ENV: BOX_TASKS, **({} if cable is None else {"ROBOT_INTERFACE": CABLE_IF}),
              **way_out.env(robot)}
    return [arg for k, v in values.items() for arg in ("-e", f"{k}={v}")]


def start(name: str, image: str, *options: str, mount: str | Path | None = None) -> None:
    """A box, idle until its solver's command is run in it, with no capability. `mount`: a developer's folder that
    stands in for the solver's own files."""
    folder = ["-v", f"{Path(mount).resolve()}:/opt/solver:ro"] if mount else []
    docker_cli.docker("run", "-d", "--name", name, *options, *folder, "--cap-drop", "ALL",
                      "--security-opt", "no-new-privileges", image, "sleep", "infinity")
    equip(name)


def equip(box: str) -> None:
    """Put `rtb-task` in a box, and a `/work` that anyone may write in: a box holds no capability, so nothing in it can
    be given to the image's user."""
    program = (Path(__file__).resolve().parents[1] / "box" / "rtb_task.py").read_bytes()
    packed = io.BytesIO()
    with tarfile.open(fileobj=packed, mode="w") as tar:
        entry = tarfile.TarInfo(Path(TASK_COMMAND).name)
        entry.size, entry.mode = len(program), 0o755
        tar.addfile(entry, io.BytesIO(program))
    subprocess.run(["docker", "cp", "-", f"{box}:{Path(TASK_COMMAND).parent.as_posix()}"], input=packed.getvalue(),
                   capture_output=True, check=True, timeout=STEP_S, **APART)
    docker_cli.docker("exec", "-u", "0", box, "sh", "-c", f"mkdir -p {WORK} && chmod 1777 {WORK}", timeout=STEP_S)


def give_login(robot: str, address: str, where: str, to: str, directory: str = "~/.ssh", umask: str = "077") -> None:
    """Copy the login's key and the robot's public key, which the robot's container leaves in `where` as it boots, into
    the container `to`."""
    deadline = time.monotonic() + LOGIN_WAIT_S
    while (looked := subprocess.run(["docker", "exec", robot, "test", "-f", f"{where}/ready"], capture_output=True,
                                    text=True, encoding="utf-8", errors="replace", **APART)).returncode:
        if "is not running" in looked.stderr or "No such container" in looked.stderr:
            raise RuntimeError(f"the robot's container went before its login left the key: {looked.stderr.strip()}")
        if time.monotonic() > deadline:
            raise RuntimeError(f"the robot's login left no key in {where} in {LOGIN_WAIT_S:g} s")
        time.sleep(0.25)
    key = docker_cli.docker("exec", robot, "cat", f"{where}/id_ed25519") + "\n"
    known = f"{address} {docker_cli.docker('exec', robot, 'cat', f'{where}/host_key.pub')}\n"
    for file, text in (("id_ed25519", key), ("known_hosts", known)):  # bytes: a text pipe on Windows writes CRLF
        subprocess.run(["docker", "exec", "-i", to, "sh", "-c",
                        f"umask {umask} && mkdir -p {directory} && cat > {directory}/{file}"],
                       input=text.encode("ascii"), capture_output=True, check=True, **APART)


PACKAGES = {"site-packages", "dist-packages", "node_modules"}  # what a solver installed, not its work


def keep_work_bounded(
    box: str,
    folder: Path,
    *,
    work_dir: str = "/work",
    max_bytes: int = 256 << 20,
    timeout_s: float = 30.0,
) -> None:
    """Copy the solver's own files out of its box, at most `max_bytes` of them, without the packages it installed. A
    file that doesn't fit is left out, and later ones that do are kept; `work-left-out` says how much was."""
    folder.mkdir(parents=True, exist_ok=True)
    cp = subprocess.Popen(["docker", "cp", f"{box}:{work_dir}", "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                          **APART)
    late = threading.Timer(timeout_s, cp.kill)
    late.start()
    kept, left, whole = 0, 0, False
    try:
        with tarfile.open(fileobj=cp.stdout, mode="r|") as tar:
            for member in tar:
                size = member.size + tarfile.BLOCKSIZE
                # a hard link to a file left out: tarfile would look for that file through all the rest of the archive
                adrift = member.islnk() and not Path(folder, member.linkname).exists()
                if adrift or kept + size > max_bytes or PACKAGES & set(Path(member.name).parts):
                    left += size
                    continue
                kept += size
                with contextlib.suppress(tarfile.FilterError, OSError):
                    tar.extract(member, folder, filter="data")
            whole = True
    except (tarfile.TarError, OSError, EOFError):
        whole = kept == left == 0 and late.is_alive()  # the box has no such folder
    finally:
        late.cancel()
        cp.kill()
        cp.wait()
    if left or not whole:
        (folder / "work-left-out").write_text(
            f"of the box's {work_dir}, {left / 2**20:.1f} MiB were not kept: packages, and what went over {max_bytes >> 20} MiB"
            + ("" if whole else f"; and what had not been read within {timeout_s:g} s") + "\n", encoding="utf-8")
