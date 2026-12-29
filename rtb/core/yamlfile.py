"""Reading and writing YAML. A text is parsed once a process, since cases and maps are read many times over. The cache
goes by the text, so that an edit is always seen.
"""

from __future__ import annotations

import copy
from pathlib import Path

import yaml

_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
_parsed: dict[str, object] = {}


def load(path: str | Path) -> object:
    """The document in `path`, a copy that the caller may change. A ValueError says where and why it isn't YAML."""
    try:
        text = Path(path).read_text(encoding="utf-8")
        if text not in _parsed:
            _parsed[text] = yaml.load(text, Loader=_LOADER)
    except (yaml.YAMLError, ValueError) as e:  # a ValueError: not UTF-8, or an impossible date or number
        mark = getattr(e, "problem_mark", None)
        where = f", line {mark.line + 1}, column {mark.column + 1}" if mark is not None else ""
        raise ValueError(f"{path}{where}: not YAML: {getattr(e, 'problem', None) or e}") from None
    return copy.deepcopy(_parsed[text])


class _Dumper(getattr(yaml, "CSafeDumper", yaml.SafeDumper)):
    pass


def _short(dumper: yaml.Dumper, data) -> yaml.Node:
    node = yaml.SafeDumper.represent_list(dumper, data) if isinstance(data, list) else yaml.SafeDumper.represent_dict(dumper, data)
    inner = data if isinstance(data, list) else data.values()
    node.flow_style = all(not isinstance(v, (list, dict)) or not any(isinstance(w, (list, dict)) for w in (v if isinstance(v, list) else v.values())) for v in inner)
    return node


_Dumper.add_representer(list, _short)
_Dumper.add_representer(dict, _short)


def dump(data: object) -> str:
    """YAML with a line for each thing of a list."""
    return yaml.dump(data, Dumper=_Dumper, sort_keys=False, width=1000, allow_unicode=True)
