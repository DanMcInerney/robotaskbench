"""Text a solver wrote (what its program prints, a request of its client's, either in a fleet host's answer), made safe
once, where RTB reads it: after that it is text any of RTB's files can hold, UTF-8 and XML alike.

JSON can spell what neither can: `"\\ud800"` is half of a character, which UTF-8 can't write, and `"\\u0000"` one that XML
1.0 doesn't allow. It can also be more than Python's reader takes (a number of over 4,300 digits, 10,000 brackets deep).
Until 30 November 2026 one line of a solver's, `{"rtb_error": "\\ud800"}`, stopped its whole batch as the summary was
written, and a line with such a number or such brackets took its own failed run out of the score.
"""

from __future__ import annotations

import json
import re

# All but XML 1.0's characters (its production 2, `Char`), which has no surrogate, so the rest is UTF-8's too
_UNSAFE = re.compile("[^\t\n\r\x20-퟿-�\U00010000-\U0010ffff]")
MARK = "�"  # what stands for each: it is replaced, not dropped, so no word is made of the pieces of another


def clean(text: str) -> str:
    """`text`, with MARK for each character that UTF-8 or XML 1.0 can't hold."""
    return _UNSAFE.sub(MARK, text)


def one_line(text: str, most: int = 200) -> str:
    """`text` in one line of a report, so it can't write a line of its own there: `clean`, `most` characters of it."""
    return " ".join(clean(text[:10 * most]).split())[:most]


def loads(text: str | bytes) -> object:
    """The value of JSON `text`, every name and string in it `clean`. Whatever can't be read is a ValueError."""
    try:
        value = json.loads(text)
    except RecursionError:
        raise ValueError("JSON nested too deep to read") from None
    read = [value]
    left: list[dict | list] = [read]
    while left:  # no recursion: the value may be nested as deep as JSON's reader goes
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
