"""A shipped case's id, read and written in one place, and the shipped worlds' letters.

An id is its world's letter, how many parts its case has, the block of each, and for another case of the same shape a
letter from `b` on: `h1-go`, `h1-go-b`, `h3-go-find-dock`. The number counts the parts and not the tasks: `h3-go-go-go-b` is one sentence in three.

Only a shipped world has a letter, and a letter is never read back from a name somebody typed: a world is known by its
key (`world.world_key`), so a map of somebody's own called `hangar.yaml` is not the house.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

LETTERS = {"house": "h", "office": "o", "street": "s", "depot": "d", "city": "c"}  # each shipped world's, by its key
_WORLDS = {letter: world for world, letter in LETTERS.items()}


@dataclass(frozen=True)
class CaseId:
    """A shipped case's id: its world's key, its blocks, one a part, and its variant's letter (none for the first)."""

    world: str
    blocks: tuple[str, ...]
    variant: str = ""

    @classmethod
    def of(cls, text: str) -> CaseId | None:
        """The id `text` is; None for text of another form (a versus case's id, `sv-race`; a chain's, with its `~`)."""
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
