"""Where RTB's tree is (`REPO`): the checkout, or an installed package's copy laid out as the repository is, since
Docker builds from it and files are named by their place in it. Standard library only: a firmware image has no numpy.

A wheel carries the tree's data under rtb/_tree/, and its first use lays that and the code out in RTB_HOME, a folder for
each build. What a run writes goes there too.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]  # rtb/
SHIPPED = PACKAGE / "_tree"  # an installed package's data
HOME = "RTB_HOME"
DIST = "robotaskbench"


def is_checkout(root: Path) -> bool:
    return (root / "pyproject.toml").is_file() and (root / "cases").is_dir()


def home() -> Path:
    if os.environ.get(HOME):
        return Path(os.environ[HOME]).expanduser()
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "rtb"


def installed_key() -> str:
    """The build's fingerprint: a hash of the wheel's RECORD, which has every file's hash."""
    from importlib.metadata import PackageNotFoundError, distribution

    try:
        record = distribution(DIST).read_text("RECORD") or ""
    except PackageNotFoundError:
        record = ""
    if not record:  # a copy of the package on a path, never installed
        h = hashlib.sha256()
        for path in sorted(p for p in PACKAGE.rglob("*") if p.is_file() and "__pycache__" not in p.parts):
            h.update(str(path.relative_to(PACKAGE)).encode() + b"\0" + path.read_bytes())
        return h.hexdigest()[:20]
    return hashlib.sha256(record.encode("utf-8")).hexdigest()[:20]


def laid_out(key: str) -> Path:
    """The installed tree for `key`, laid out first if it isn't there, in a folder of its own that is then renamed, so
    that whoever finds it finds it whole."""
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
        except OSError:  # another process was first
            if not (tree / "pyproject.toml").is_file():
                raise
    finally:
        shutil.rmtree(making, ignore_errors=True)
    return tree


INSTALLED = not is_checkout(PACKAGE.parent) and SHIPPED.is_dir()
REPO = laid_out(installed_key()) if INSTALLED else PACKAGE.parent
