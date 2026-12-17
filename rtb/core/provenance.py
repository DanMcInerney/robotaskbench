"""The exact source tree and machine that made a record. Each result names both, and trial.json records the tree.

The tree is a hash of every file's content as it is now, committed or uncommitted
(`tree_fingerprint`). A world's container has no git: its image was built with the fingerprint of the tree it holds in
RTB_TREE (`trial.build`, docker/world.Dockerfile), so a result from there names the tree that built it.

The machine is the host adapter's block (rtb/hosts/machine's `block`, since 29 November 2026; before it a record
named no host): its name, CPUs by class, memory, kernel, virtualisation and Docker. A process RTB started takes it
from the one that started it (`RTB_MACHINE`). A world's container is given none, so the world's own result.json holds
what a container can see (its own name, `container: true`, no Docker), and the trial's result.json, which its owner
writes on the host (rtb/trial/play.py's `write_record`), names the host. It enters no cache key and no comparison: a
baseline keeps a summary without it, a replay compares its own keys (rtb/testing/replay.py's `SAME_KEYS`), and the
episode cache stores a result whole, the machine that simulated it with it.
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
    # Raw bytes: decoding with Windows' code page fails on characters such as box drawing, and Python's reader thread
    # then returns None instead of raising. Apart, so that a terminal's Ctrl-C can't end it: a run would stop for it.
    return subprocess.run(["git", *args], cwd=repo, input=stdin, capture_output=True, check=True,
                          **machine.host().apart()).stdout


def _names(out: bytes) -> list[bytes]:
    return [n for n in out.split(b"\0") if n]


def tree_fingerprint(repo: Path = REPO) -> str:
    """The code's content: a hash of every tracked file and every untracked one git doesn't ignore, each by its path and
    git's hash of its bytes as they are now. It doesn't matter how much of it is committed, so committing or merging
    files as they are leaves it as it was, and any change to a file's bytes changes it. A file that is only staged
    counts by what it holds now. An installed package's tree has no git: its fingerprint is its build's (root.py's
    `installed_key`, every file of the wheel by its hash)."""
    if INSTALLED and repo == REPO:
        return installed_key()
    blobs = {}
    for line in _names(_git(repo, "ls-files", "--stage", "-z")):
        meta, name = line.split(b"\t", 1)
        blobs[name] = meta.split()[1]
    changed = set(_names(_git(repo, "diff", "--name-only", "--no-renames", "-z")))  # the files against the index
    changed |= set(_names(_git(repo, "ls-files", "--others", "--exclude-standard", "-z")))
    for name in changed:
        blobs.pop(name, None)  # a deleted file counts no more
    now = sorted(n for n in changed if (repo / n.decode("utf-8")).is_file())
    if now:  # git's own hash, through the path's filters (line endings), as `git add` would store it
        blobs.update(zip(now, _git(repo, "hash-object", "--stdin-paths", stdin=b"\n".join(now) + b"\n").split()))
    h = hashlib.sha256()
    for name in sorted(blobs):
        h.update(name + b"\0" + blobs[name] + b"\n")
    return h.hexdigest()[:20]


def current_tree() -> str | None:
    """This checkout's fingerprint, or None with no git to ask or no checkout to ask it of."""
    try:
        return tree_fingerprint()
    except (OSError, subprocess.CalledProcessError):
        return None


@lru_cache(maxsize=1)
def stamp() -> dict:
    """Collect the process's tree fingerprint and host information once for all its records."""
    tree = os.environ["RTB_TREE"] if "RTB_TREE" in os.environ else current_tree()
    return {"tree_fingerprint": tree or None, "machine": machine.block()}
