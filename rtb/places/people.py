"""The people and the pet that the robots' cameras draw: Microsoft Rocketbox characters (MIT licence).

people.tar.gz has the meshes and pictures of each pose; nothing here can make it again. The images leave it out: the
host unpacks it into the render cache before a container reads that. people.json has each character's kind, height,
poses and stride (`stride_m`: the distance one walk cycle covers at the speed the clip was captured). Feet are on z = 0,
and the character is centred on x = y = 0, facing -y."""

from __future__ import annotations

import json
import os
import shutil
import tarfile
from pathlib import Path

from ..core.paths import cache_root

MODEL = "people-d86a898f6f"


def library_info() -> dict:
    return json.loads(Path(__file__).with_name("people.json").read_text(encoding="utf-8"))


def people_visual() -> Path:
    """The model in the render cache, unpacked there whole or not at all, under a name of its own bytes."""
    out = cache_root() / "visuals" / MODEL
    if not (out / "done").exists():
        mine = out.with_name(f".{MODEL}.{os.getpid()}")
        with tarfile.open(Path(__file__).with_name("people.tar.gz")) as tar:
            tar.extractall(mine, filter="data")
        try:
            mine.rename(out)
        except OSError:  # another process's is there already
            shutil.rmtree(mine)
    return out
