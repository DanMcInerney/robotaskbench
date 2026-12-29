"""What a trial keeps holds no secret's value and no string of a lent login. A solver's output is scrubbed as it comes,
but it may leave a secret elsewhere too: in `/work`, in a request its proxy logged, in a message the world recorded. So
once the trial is over, its record and every file of its folder are scrubbed."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterable
from pathlib import Path

from .login import Lent

SECRET_MARK = "[secret]"


def words(secrets: Iterable[str], lent: Iterable[Lent]) -> list[str]:
    """What is replaced: each secret's value and each login's tokens, the longest first, so none is left half
    replaced."""
    found = {os.environ[name] for name in secrets if os.environ.get(name)}
    for each in lent:
        found.update(each.words())
    return sorted(found, key=len, reverse=True)


def text(value: str, words: list[str]) -> str:
    for word in words:
        value = value.replace(word, SECRET_MARK)
    return value


def record(value, words: list[str]):
    """A record (JSON's values) with each text scrubbed, its keys too."""
    if isinstance(value, str):
        return text(value, words)
    if isinstance(value, dict):
        return {record(k, words): record(v, words) for k, v in value.items()}
    if isinstance(value, list):
        return [record(v, words) for v in value]
    return value


def folder(path: Path, words: list[str]) -> tuple[list[str], list[str]]:
    """Scrub each file under `path`, by a new file renamed over it: one a container wrote is another user's. Returns the
    files rewritten, and those that could not be."""
    marks = [(word.encode("utf-8"), SECRET_MARK.encode("utf-8")) for word in words]
    rewritten, stuck = [], []
    for file in sorted(path.rglob("*")):
        if file.is_symlink() or not file.is_file():
            continue
        try:
            data = file.read_bytes()
        except OSError:
            continue
        clean = data
        for word, mark in marks:
            clean = clean.replace(word, mark)
        if clean == data:
            continue
        name, beside = file.relative_to(path).as_posix(), None
        try:
            fd, beside = tempfile.mkstemp(dir=file.parent, prefix=f".{file.name}.")
            with os.fdopen(fd, "wb") as out:
                out.write(clean)
            os.chmod(beside, file.stat().st_mode & 0o777)
            os.replace(beside, file)
            rewritten.append(name)
        except OSError:
            if beside is not None:
                Path(beside).unlink(missing_ok=True)
            stuck.append(name)
    return rewritten, stuck
