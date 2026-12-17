"""What a trial keeps holds no secret: no secret's value and no string of a lent login, in its record or in any file
of its folder (a solver's `secrets`, rtb/box/solver.py; its `logins`, rtb/box/login.py).

A solver's output is scrubbed as it comes (rtb/box/solver.py's `run`), but a solver may leave a secret in anything
else its trial keeps: a file in its `/work`, a request its proxy logged, a command or a message the world recorded, a
login it refreshed and printed afterwards. So once its trial is over, before its record is written, the record and
every file of the trial's folder are scrubbed of its words (`words`) at once (`record`, `folder`), each replaced by
SECRET_MARK. A file this process cannot rewrite (in a folder a container made) is named, for the record to say so.
Until 2 December 2026 only the transcript and the solver's stderr were scrubbed (the review's A-H).
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterable
from pathlib import Path

from .login import Lent

SECRET_MARK = "[secret]"


def words(secrets: Iterable[str], lent: Iterable[Lent]) -> list[str]:
    """What is replaced wherever it would be kept: each secret's value (its name's in this process's environment) and
    each string of the logins `lent`, as lent and as read back, the longest first (so none is left half replaced)."""
    found = {os.environ[name] for name in secrets if os.environ.get(name)}
    for each in lent:
        found.update(each.words())
    return sorted(found, key=len, reverse=True)


def text(value: str, words: list[str]) -> str:
    for word in words:
        value = value.replace(word, SECRET_MARK)
    return value


def record(value, words: list[str]):
    """A record (JSON's values: dicts, lists, texts, numbers) with each text scrubbed, keys too."""
    if isinstance(value, str):
        return text(value, words)
    if isinstance(value, dict):
        return {record(k, words): record(v, words) for k, v in value.items()}
    if isinstance(value, list):
        return [record(v, words) for v in value]
    return value


def folder(path: Path, words: list[str]) -> tuple[list[str], list[str]]:
    """Each file under `path` that holds any of `words`, rewritten with SECRET_MARK in their place: by a new file
    renamed over it, so one a container wrote, in a folder this process may write in, is rewritten too. The files
    rewritten, and those that could not be, each relative to `path`."""
    marks = [(word.encode("utf-8"), SECRET_MARK.encode("utf-8")) for word in words]
    rewritten, stuck = [], []
    for file in sorted(path.rglob("*")):
        if file.is_symlink() or not file.is_file():
            continue
        try:
            data = file.read_bytes()
        except OSError:
            continue  # unreadable here: nothing of it can be shared from here either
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
            os.chmod(beside, file.stat().st_mode & 0o777)  # as it was, for whoever reads it
            os.replace(beside, file)
            rewritten.append(name)
        except OSError:
            if beside is not None:
                Path(beside).unlink(missing_ok=True)
            stuck.append(name)
    return rewritten, stuck
