"""Text that a solver wrote, made safe once, where RTB reads it: then any of RTB's files can hold it, UTF-8 or XML. JSON
can spell what they can't, such as half a character ("\\ud800") or a null, and can hold more than Python's reader takes.
"""

from __future__ import annotations

import json
import re

# all but XML 1.0's characters (its production 2, `Char`), which are all UTF-8's too
_UNSAFE = re.compile("[^\t\n\r\x20-퟿-�\U00010000-\U0010ffff]")
MARK = "�"  # replaced, not dropped, so that no word is made of another's pieces


def clean(text: str) -> str:
    """`text` with MARK for each character that UTF-8 or XML 1.0 can't hold."""
    return _UNSAFE.sub(MARK, text)


def loads(text: str | bytes) -> object:
    """The value of a JSON text, each name and string in it cleaned. Whatever can't be read is a ValueError."""
    try:
        value = json.loads(text)
    except RecursionError:
        raise ValueError("JSON nested too deep to read") from None
    read = [value]
    left: list[dict | list] = [read]
    while left:  # no recursion: it may be nested as deep as JSON's reader goes
        box = left.pop()
        if isinstance(box, dict):
            items = [(clean(name), held) for name, held in box.items()]
            box.clear()
            box.update(items)
        else:
            items = list(enumerate(box))
        for at, held in items:
            if isinstance(held, str):
                box[at] = clean(held)
            elif isinstance(held, (dict, list)):
                left.append(held)
    return read[0]
