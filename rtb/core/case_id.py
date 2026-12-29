"""A shipped case's id, `h3-go-find-dock`: its world's letter, how many parts it has, each part's block, and a letter
from `b` on for another case of the same shape. Parts are not tasks: `h3-go-go-go-b` is one sentence in three.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

LETTERS = {"house": "h", "office": "o", "street": "s", "depot": "d", "city": "c"}  # by the world's key
_WORLDS = {letter: world for world, letter in LETTERS.items()}


@dataclass(frozen=True)
class CaseId:
    world: str
    blocks: tuple[str, ...]
    variant: str = ""

    @classmethod
    def of(cls, text: str) -> CaseId | None:
        """The id that `text` is; None for text of another form (`sv-race`, or a chain's id with its `~`)."""
        head, *words = text.split("-")
        match = re.fullmatch(r"([a-z])([1-9]\d*)", head)
        if match is None or match[1] not in _WORLDS:
            return None
        blocks, rest = words[:int(match[2])], words[int(match[2]):]
        variant = rest[0] if len(rest) == 1 and re.fullmatch("[b-z]", rest[0]) else ""
        found = cls(_WORLDS[match[1]], tuple(blocks), variant)
        return found if str(found) == text and all(re.fullmatch("[a-z]+", b) for b in blocks) else None

    def __str__(self) -> str:
        return "-".join([f"{LETTERS[self.world]}{len(self.blocks)}", *self.blocks, *filter(None, [self.variant])])
