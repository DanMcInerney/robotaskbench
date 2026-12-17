"""Reading the repository's YAML files: libyaml's C parser when PyYAML has it, and each file parsed once per process.

The C parser reads every YAML file in the repository identically to PyYAML's own (checked on all 70) and about seven
times faster. Case files and world maps are read many times over (every episode, every test that names a case), so a
text is parsed once per process, keyed by the text itself, so an edit is read again however soon it comes (Linux's file
times are a few milliseconds coarse). Every call returns a fresh copy: a caller may change what it gets.
"""

from __future__ import annotations

import copy
from pathlib import Path

import yaml

_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
_parsed: dict[str, object] = {}


def load(path: str | Path) -> object:
    """The YAML document in `path` (None for an empty file). A ValueError names a file that isn't YAML, and where in it
    and why."""
    try:
        text = Path(path).read_text(encoding="utf-8")
        if text not in _parsed:
            _parsed[text] = yaml.load(text, Loader=_LOADER)
    except (yaml.YAMLError, ValueError) as e:  # a ValueError: not UTF-8, or a value no date or number can be
        mark = getattr(e, "problem_mark", None)
        where = f", line {mark.line + 1}, column {mark.column + 1}" if mark is not None else ""
        raise ValueError(f"{path}{where}: not YAML: {getattr(e, 'problem', None) or e}") from None
    return copy.deepcopy(_parsed[text])
