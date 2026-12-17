"""Putting a file into a cache that several processes may fill at once (pytest-xdist workers, parallel episodes), or
in front of readers that may have it open (a run folder's files, which a controller may read while the episode runs).

Each process writes its own temporary file beside the destination and moves it into place. Two processes fetching the
same pinned file write the same bytes, so when the move fails because another one already put the file there (on
Windows a file that is being moved or read cannot be replaced), the loser drops its copy and uses the winner's. A file
that changes (`replace`) is tried again a few times, and otherwise keeps its previous version.

`fetch_pinned` fills a cache from files pinned by their sha256, the one way a kit's model reaches `assets/cache`.
`owned_by_out` gives what a root process wrote in a mounted folder to whoever owns the folder.
"""

from __future__ import annotations

import hashlib
import os
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path


REWRITE_TRIES = 50


def temp_for(dest: Path, suffix: str = ".part") -> Path:
    """A temporary name beside `dest` that no other process or thread writes."""
    return dest.with_name(f"{dest.name}.{os.getpid()}-{threading.get_ident()}{suffix}")


def publish(tmp: Path, dest: Path) -> None:
    """Move `tmp` onto `dest`; if that fails and another process's `dest` is already there, drop `tmp` and keep it."""
    try:
        tmp.replace(dest)
    except OSError:
        tmp.unlink(missing_ok=True)
        if not dest.exists():
            raise


def write(dest: Path, data: bytes) -> None:
    """Write `data` to `dest` whole, through a temporary file of this process's own."""
    tmp = temp_for(dest)
    tmp.write_bytes(data)
    publish(tmp, dest)


def replace(dest: Path, data: bytes, tries: int = 1) -> bool:
    """Put `data` at `dest` whole, over its previous version, for readers that may have it open: up to `tries` times,
    20 ms apart, since on Windows a file being read cannot be replaced. False if it never was (the readers keep the
    previous version)."""
    tmp = temp_for(dest, ".tmp")
    for i in range(tries):
        try:
            tmp.write_bytes(data)
            tmp.replace(dest)
            return True
        except OSError:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            if i + 1 < tries:
                time.sleep(0.02)
    return False


def rewrite(dest: Path, data: bytes) -> None:
    """`replace`, for a record that must be there: an OSError when it never was."""
    if not replace(dest, data, tries=REWRITE_TRIES):
        raise OSError(f"{dest} could not be written ({REWRITE_TRIES} tries, 20 ms apart): its folder can't be written "
                      "to, its disk is full, or a program keeps the file open")


class NotCached(RuntimeError):
    """A pinned file is not in `assets/cache` and this host could not fetch it (a world container has no network)."""


def _worktree_shared_cache(cache: Path) -> Path | None:
    """If running inside a git worktree whose shared primary repo already populates `assets/cache/...`, return it."""
    parts = cache.parts
    try:
        idx = len(parts) - 1 - parts[::-1].index("assets")
    except ValueError:
        return None
    if idx + 1 >= len(parts) or parts[idx + 1] != "cache":
        return None
    repo_root = Path(*parts[:idx])
    dot_git = repo_root / ".git"
    if not dot_git.is_file():
        return None
    try:
        text = dot_git.read_text(encoding="utf-8").strip()
        if not text.startswith("gitdir:"):
            return None
        gitdir = Path(text.split(":", 1)[1].strip())
        if not gitdir.is_absolute():
            gitdir = (repo_root / gitdir).resolve()
        # `<main_repo>/.git/worktrees/<name>` -> `<main_repo>`
        common = gitdir / "commondir"
        if common.is_file():
            cpath = Path(common.read_text(encoding="utf-8").strip())
            main_git = (gitdir / cpath).resolve() if not cpath.is_absolute() else cpath
            main_repo = main_git.parent
        elif gitdir.parent.name == "worktrees":
            main_repo = gitdir.parent.parent.parent
        else:
            return None
        rel = Path(*parts[idx:])
        cand = main_repo / rel
        return cand if cand.is_dir() and cand.resolve() != cache.resolve() else None
    except OSError:
        return None


def fetch_pinned(cache: Path, files: dict[str, str], url: Callable[[str], str], what: str, pin: str, fetch: str) -> Path:
    """`cache`, holding each of `files` (name: sha256), checked; fetched once, from `url(name)`, on a host with a network,
    and written only when its bytes match. A world image takes the cache as it is at build time, so the host fetches
    before the image builds. `what` names the files in a failure ("the Burger model"), `pin` says what they're pinned to
    and `fetch` is the call to run."""
    missing = [name for name in files if not (cache / name).exists()]
    # Setup, doctor and the world image all consume the checkout-local path. Reuse
    # shared bytes through the same pin check and atomic publication as a download.
    shared = _worktree_shared_cache(cache) if missing else None
    for name in missing:
        if shared is not None and (shared / name).is_file():
            where = shared / name
            data = where.read_bytes()
        else:
            where = url(name)
            try:
                with urllib.request.urlopen(where, timeout=60) as r:
                    data = r.read()
            except urllib.error.URLError as e:
                raise NotCached(f"{what} isn't in assets/cache ({cache}: {len(missing)} files missing); fetch it on a "
                                f"networked host first ({fetch}): {where}: {e.reason}") from e
        got = hashlib.sha256(data).hexdigest()
        if got != files[name]:
            raise RuntimeError(f"{where}: sha256 {got}, not the pinned {files[name]} ({pin}): not written to the cache")
        dest = cache / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        write(dest, data)  # test workers may fetch the same file at once
    for name, sha in files.items():
        got = hashlib.sha256((cache / name).read_bytes()).hexdigest()
        if got != sha:
            raise RuntimeError(f"{cache / name}: sha256 {got}, not the pinned {sha} ({pin}): delete it to fetch it again")
    return cache


def owned_by_out(out: Path) -> None:
    """Everything under `out` to whoever owns `out`. A bench's world runs as root (its links' paths are under /dev), and
    a Linux host's mounted folder stays its user's, who writes there afterwards."""
    st = out.stat()
    for path in out.rglob("*"):
        os.chown(path, st.st_uid, st.st_gid, follow_symlinks=False)
