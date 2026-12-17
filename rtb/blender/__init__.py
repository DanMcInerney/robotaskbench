"""Blender for RoboTaskBench, offline: assets, world scenes and the cameras' visual models. Nothing
at run time needs it: the cameras draw the visual models with MuJoCo's renderer (rtb/render/).

Blender (GPL-3.0) always runs as its own process. Scripts named `bl_*.py` in this package run inside Blender's own
Python; they import only the standard library, numpy (which Blender bundles), `bpy` and the pure-Python modules of this
package that say so (`layout.py`). The project venv talks to them through a JSON payload file and marked stdout lines.

- `cache_dir()`: downloaded assets and built scenes. It lives outside the repository so every worktree shares one copy
  (`RTB_CACHE`, default `~/.cache/rtb`). Paths stay short, because Blender cannot open files past Windows' 260-character
  limit.
- `blender_exe()`: `RTB_BLENDER`, else the release `rtb setup` unpacked in the cache (Linux), else `blender` on PATH, else
  the default Windows install of Blender 5.2.
- `run_script()`: runs a `bl_*.py` script headless with a JSON payload and returns its last result line.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from ..core.paths import cache_dir, cache_root

HERE = Path(__file__).resolve().parent
DEFAULT_BLENDER = Path(r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe")
RESULT_MARK = "RTB_RESULT "  # a bl_*.py script prints one JSON object after this mark when it succeeds
# what `rtb setup` unpacks on Linux, in the cache's blender/: blender.org's own release, checked by its published sha256
BLENDER_RELEASE = "blender-5.2.1-linux-x64"
BLENDER_URL = f"https://download.blender.org/release/Blender5.2/{BLENDER_RELEASE}.tar.xz"
BLENDER_SHA256 = "a31f524fa99a527d3d52b7f5aaa68c34e1a19d5a1c9473f79c5cc610fd5b10e9"


def blender_exe() -> Path | None:
    env = os.environ.get("RTB_BLENDER")
    if env:
        return Path(env)
    unpacked = cache_root() / "blender" / BLENDER_RELEASE / "blender"
    if unpacked.is_file():
        return unpacked
    found = shutil.which("blender")
    if found:
        return Path(found)
    return DEFAULT_BLENDER if DEFAULT_BLENDER.exists() else None


def blender_command(script: str, payload_path: Path, blend: Path | None = None) -> list[str]:
    exe = blender_exe()
    if exe is None:
        raise RuntimeError("Blender not found: install Blender 5.2, or set RTB_BLENDER to its program (README, \"Install\", "
                           "says how on this kind of machine)")
    # --factory-startup: no user preferences or add-ons, so every machine renders the same scene the same way.
    # --python-exit-code: a Python error in the script makes Blender exit non-zero instead of 0.
    return [str(exe), "-b", "--factory-startup", *([str(blend)] if blend else []), "--python-exit-code", "1",
            "--python", str(HERE / script), "--", str(payload_path)]


def run_script(script: str, payload: dict, *, blend: Path | None = None, timeout: float = 3600.0,
               log: Path | None = None) -> dict:
    """Run `script` in a fresh background Blender with `payload`; return the result it printed after RESULT_MARK."""
    tmp = cache_dir("tmp")
    fd, name = tempfile.mkstemp(prefix="payload-", suffix=".json", dir=tmp)
    os.close(fd)
    payload_path = Path(name)
    payload_path.write_text(json.dumps(payload), encoding="utf-8")
    try:
        proc = subprocess.run(blender_command(script, payload_path, blend), capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=timeout)
    finally:
        payload_path.unlink(missing_ok=True)
    if log is not None:
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(proc.stdout + "\n--- stderr ---\n" + proc.stderr, encoding="utf-8")
    results = [json.loads(line[len(RESULT_MARK):]) for line in proc.stdout.splitlines() if line.startswith(RESULT_MARK)]
    if proc.returncode != 0 or not results:
        tail = "\n".join((proc.stdout + proc.stderr).splitlines()[-40:])
        raise RuntimeError(f"Blender {script} failed (exit {proc.returncode}):\n{tail}")
    return results[-1]
