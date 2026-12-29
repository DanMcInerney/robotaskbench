"""The source tree and the machine that made a record.

A world's container has no git, so its image carries the fingerprint of the tree that built it in RTB_TREE. Only the
trial's result, written on the host, names the host. No cache key and no comparison uses the machine.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
from functools import lru_cache
from pathlib import Path

from ..hosts import machine
from .root import INSTALLED, installed_key
from .world import REPO


def _git(repo: Path, *args: str, stdin: bytes | None = None) -> bytes:
    # Raw bytes, since Windows' code page can't decode every name. Apart, so that a terminal's Ctrl-C can't end it.
    return subprocess.run(["git", *args], cwd=repo, input=stdin, capture_output=True, check=True,
                          **machine.host().apart()).stdout


def _names(out: bytes) -> list[bytes]:
    return [n for n in out.split(b"\0") if n]


def tree_fingerprint(repo: Path = REPO) -> str:
    """A hash of every file's path and content as it is now, but for what git ignores: committing or merging changes
    nothing. An installed package has its build's (`installed_key`)."""
    if INSTALLED and repo == REPO:
        return installed_key()
    blobs = {}
    for line in _names(_git(repo, "ls-files", "--stage", "-z")):
        meta, name = line.split(b"\t", 1)
        blobs[name] = meta.split()[1]
    changed = set(_names(_git(repo, "diff", "--name-only", "--no-renames", "-z")))  # against the index
    changed |= set(_names(_git(repo, "ls-files", "--others", "--exclude-standard", "-z")))
    for name in changed:
        blobs.pop(name, None)  # a deleted file no longer counts
    now = sorted(n for n in changed if (repo / n.decode("utf-8")).is_file())
    if now:  # as `git add` would store it, with its line endings
        blobs.update(zip(now, _git(repo, "hash-object", "--stdin-paths", stdin=b"\n".join(now) + b"\n").split()))
    h = hashlib.sha256()
    for name in sorted(blobs):
        h.update(name + b"\0" + blobs[name] + b"\n")
    return h.hexdigest()[:20]


def current_tree() -> str | None:
    """This checkout's fingerprint; None with no git or no checkout."""
    try:
        return tree_fingerprint()
    except (OSError, subprocess.CalledProcessError):
        return None


@lru_cache(maxsize=1)
def stamp() -> dict:
    """The tree and the machine, worked out once a process."""
    tree = os.environ["RTB_TREE"] if "RTB_TREE" in os.environ else current_tree()
    return {"tree_fingerprint": tree or None, "machine": machine.block()}
