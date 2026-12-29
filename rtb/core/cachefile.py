"""Writing a file whole where other processes may write or read it: under a temporary name beside it, then moved into
place. On Windows a file that is being read or moved cannot be replaced.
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
    """A name beside `dest` that no other process or thread writes."""
    return dest.with_name(f"{dest.name}.{os.getpid()}-{threading.get_ident()}{suffix}")


def publish(tmp: Path, dest: Path) -> None:
    """Move `tmp` onto `dest`, or keep the one that another process put there: its bytes are the same."""
    try:
        tmp.replace(dest)
    except OSError:
        tmp.unlink(missing_ok=True)
        if not dest.exists():
            raise


def write(dest: Path, data: bytes) -> None:
    tmp = temp_for(dest)
    tmp.write_bytes(data)
    publish(tmp, dest)


def replace(dest: Path, data: bytes, tries: int = 1) -> bool:
    """Put `data` at `dest`, in up to `tries` tries 20 ms apart. If False, readers keep the version before."""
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
    """`replace`, for a record that must be there: it raises."""
    if not replace(dest, data, tries=REWRITE_TRIES):
        raise OSError(f"{dest} could not be written ({REWRITE_TRIES} tries, 20 ms apart): its folder can't be written "
                      "to, its disk is full, or a program keeps the file open")


class NotCached(RuntimeError):
    """A pinned file is not in `assets/cache`, and can't be fetched (a world container has no network)."""


def _worktree_shared_cache(cache: Path) -> Path | None:
    """In a git worktree, the main checkout's folder for the same cache, if it has one."""
    root = next((p for p in cache.parents if (p / ".git").exists()), None)
    if root is None or (root / ".git").is_dir():
        return None
    gitdir = root / (root / ".git").read_text(encoding="utf-8").removeprefix("gitdir:").strip()
    if not (common := gitdir / "commondir").is_file():  # a submodule
        return None
    shared = (gitdir / common.read_text(encoding="utf-8").strip()).resolve().parent / cache.relative_to(root)
    return shared if shared.is_dir() else None


def fetch_pinned(cache: Path, files: dict[str, str], url: Callable[[str], str], what: str, pin: str, fetch: str) -> Path:
    """`cache` with each of `files` (name: sha256) in it, checked, the missing ones fetched from `url(name)`. In a
    failure `what` names the files, `pin` what they are pinned to, and `fetch` the call to run."""
    missing = [name for name in files if not (cache / name).exists()]
    # a worktree takes them from the main checkout, through the same check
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
        write(dest, data)
    for name, sha in files.items():
        got = hashlib.sha256((cache / name).read_bytes()).hexdigest()
        if got != sha:
            raise RuntimeError(f"{cache / name}: sha256 {got}, not the pinned {sha} ({pin}): delete it to fetch it again")
    return cache


def owned_by_out(out: Path) -> None:
    """Give everything under `out` to its owner, who writes there after a world that ran as root."""
    st = out.stat()
    for path in out.rglob("*"):
        os.chown(path, st.st_uid, st.st_gid, follow_symlinks=False)


def path_digest(path: Path) -> str:
    if not path.is_dir():
        with path.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()
    h = hashlib.sha256(b"directory\0")
    for root, dirs, files in path.walk():
        dirs[:] = sorted(set(dirs) - {".git", "__pycache__", ".pytest_cache", ".ruff_cache"})
        for name in sorted(files):
            child = root / name
            if child.is_file():
                h.update(child.relative_to(path).as_posix().encode("utf-8") + b"\0")
                h.update(bytes.fromhex(path_digest(child)))
    return h.hexdigest()
