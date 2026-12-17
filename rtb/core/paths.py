"""Shared host cache directory resolution (`RTB_CACHE`, default `~/.cache/rtb`).

Engine-free (stdlib only) so every subsystem (`core`, `keeper`, `box`, `bench`, `install`, `places`, `render`,
`mujoco`, `validate`, `blender`) resolves the shared cache without importing `rtb.blender`.
"""

from __future__ import annotations

import os
from pathlib import Path


def cache_root() -> Path:
    """Root directory for shared cross-worktree caches (`RTB_CACHE`, default `~/.cache/rtb`)."""
    raw = os.environ.get("RTB_CACHE", "").strip()
    return Path(raw) if raw else (Path.home() / ".cache" / "rtb")


def cache_dir(*parts: str) -> Path:
    """Ensure and return `cache_root().joinpath(*parts)`."""
    p = cache_root().joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


def trial_folder(named: str) -> Path:
    """Return `named` as an existing trial directory `Path`, or raise `rtb.exits.Refused`."""
    from ..exits import Refused

    if not (folder := Path(named)).is_dir():
        raise Refused(f"no trial folder {folder}: a run's folder holds one for each trial, by its id")
    return folder
