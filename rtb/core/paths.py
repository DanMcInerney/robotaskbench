"""Where RTB keeps what all checkouts on a machine share."""

from __future__ import annotations

import os
from pathlib import Path


def cache_root() -> Path:
    """`RTB_CACHE`, or `~/.cache/rtb`."""
    raw = os.environ.get("RTB_CACHE", "").strip()
    return Path(raw) if raw else (Path.home() / ".cache" / "rtb")


def cache_dir(*parts: str) -> Path:
    """A folder of the shared cache, made if it isn't there."""
    p = cache_root().joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


def trial_folder(named: str) -> Path:
    """A trial's folder that must exist."""
    from ..exits import Refused

    if not (folder := Path(named)).is_dir():
        raise Refused(f"no trial folder {folder}: a run's folder holds one for each trial, by its id")
    return folder
