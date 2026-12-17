"""Shared Docker solver-box helpers (`rtb/trial/boxes.py`).

Unifies bounded `/work` extraction (`WORK_KEEP_BYTES` + `tar filter="data"`) across `Trial` and `StandingSlot`
so standing slots enforce the exact same size, timeout, and symlink/device extraction guards as cold trials.
"""

from __future__ import annotations

import subprocess
import tarfile
import tempfile
import time
from pathlib import Path

from ..hosts.docker_cli import APART


def keep_work_bounded(
    box: str,
    folder: Path,
    *,
    work_dir: str = "/work",
    max_bytes: int = 256 << 20,
    timeout_s: float = 30.0,
) -> None:
    """Copy `work_dir` out of `box` into `folder` via streamed `tar` with strict byte/time limits and `filter="data"`."""
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.SpooledTemporaryFile(max_size=16 << 20) as packed:
        cp = subprocess.Popen(
            ["docker", "cp", f"{box}:{work_dir}", "-"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            **APART,
        )
        try:
            assert cp.stdout is not None
            size, deadline = 0, time.monotonic() + timeout_s
            while size <= max_bytes and time.monotonic() < deadline and (more := cp.stdout.read(1 << 20)):
                packed.write(more)
                size += len(more)
            whole = not cp.stdout.read(1)
        finally:
            cp.kill()
            cp.wait()
        if not whole:
            (folder / "work-left-out").write_text(
                f"the box's {work_dir} was more than {max_bytes >> 20} MiB, or took more than {timeout_s:g} s "
                f"to read: not kept ({size >> 20} MiB of it were read)\n",
                encoding="utf-8",
            )
            return
        if not size:
            return
        packed.seek(0)
        with tarfile.open(fileobj=packed, mode="r|") as tar:
            for member in tar:
                try:
                    tar.extract(member, folder, filter="data")
                except (tarfile.TarError, OSError):
                    continue
