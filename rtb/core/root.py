"""Where RTB's tree is (`REPO`): the checkout it runs from, or for an installed package (a wheel: `uvx --from PATH rtb`,
`uv tool install git+URL`) a copy of the tree the wheel ships, laid out as the repository is. Standard library only:
a firmware stage's image imports it with no numpy (rtb/kits/firmware_build.py).

A world image holds the repository at its root (docker/tree.Dockerfile), Docker builds from it, and cases, worlds,
firmware and the tests' fixtures are named by their place in it, so an installed package needs the same tree on disk.
Its wheel carries the tree's data under rtb/_tree/ (pyproject.toml's force-include), and the package's first use lays
the code and that data out as a repository in RTB_HOME (by default XDG_DATA_HOME's `rtb`, ~/.local/share/rtb), in a
folder of its own for each build of the package (`installed_key`: a hash of the wheel's RECORD, every file's hash), so
two versions never share one. What a run writes beside it (runs/, the fetched assets, the caches) goes in that folder
too; `rtb run --out` writes a run's results where the user says.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]  # rtb/
SHIPPED = PACKAGE / "_tree"  # an installed package's data; none in a checkout
HOME = "RTB_HOME"
DIST = "robotaskbench"


def is_checkout(root: Path) -> bool:
    return (root / "pyproject.toml").is_file() and (root / "cases").is_dir()


def home() -> Path:
    """Where an installed package keeps its trees: RTB_HOME, or XDG_DATA_HOME's `rtb`."""
    if os.environ.get(HOME):
        return Path(os.environ[HOME]).expanduser()
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "rtb"


def installed_key() -> str:
    """The installed build's fingerprint: a hash of its RECORD, which lists every file of the wheel with its hash."""
    from importlib.metadata import PackageNotFoundError, distribution

    try:
        record = distribution(DIST).read_text("RECORD") or ""
    except PackageNotFoundError:
        record = ""
    if not record:  # a copy of the package on a path, never installed: its own files, hashed
        h = hashlib.sha256()
        for path in sorted(p for p in PACKAGE.rglob("*") if p.is_file() and "__pycache__" not in p.parts):
            h.update(str(path.relative_to(PACKAGE)).encode() + b"\0" + path.read_bytes())
        return h.hexdigest()[:20]
    return hashlib.sha256(record.encode("utf-8")).hexdigest()[:20]


def laid_out(key: str) -> Path:
    """The installed tree for `key` under `home()`, laid out first if it isn't there: the shipped data, and the package
    beside it as `rtb/` (Docker copies it into the images), made in a folder of its own and renamed into place, so a
    process that finds it finds it whole."""
    tree = home() / f"tree-{key}"
    if (tree / "pyproject.toml").is_file():
        return tree
    tree.parent.mkdir(parents=True, exist_ok=True)
    making = Path(tempfile.mkdtemp(prefix=f".{tree.name}-", dir=tree.parent))
    try:
        shutil.copytree(SHIPPED, making, dirs_exist_ok=True)
        shutil.copytree(PACKAGE, making / "rtb", ignore=shutil.ignore_patterns("_tree", "__pycache__"))
        try:
            making.rename(tree)
        except OSError:  # another process laid it out first
            if not (tree / "pyproject.toml").is_file():
                raise
    finally:
        shutil.rmtree(making, ignore_errors=True)
    return tree


INSTALLED = not is_checkout(PACKAGE.parent) and SHIPPED.is_dir()
REPO = laid_out(installed_key()) if INSTALLED else PACKAGE.parent
