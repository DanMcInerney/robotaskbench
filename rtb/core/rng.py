"""A seeded stream for each source of variation. The numbered ones are fixed: the recorded references hang on them."""

from __future__ import annotations

import hashlib

import numpy as np


def domain_key(namespace: str, *parts: object) -> int:
    """The stream's name as a 128-bit number."""
    h = hashlib.sha256(b"rtb.rng\0")
    h.update(str(namespace).encode("utf-8") + b"\0")
    for part in parts:
        h.update(str(part).encode("utf-8") + b"\0")
    return int.from_bytes(h.digest()[:16], "big")


def rng_stream(seed: int, namespace: str, *parts: object) -> np.random.Generator:
    return np.random.default_rng([int(seed), domain_key(namespace, *parts)])


# Slots 0 to 6 are the movers', 7 the robots', and 11, 13, 17 and 19 the placement's (placement.py). A third number lets
# any number of movers share their seven.
def mover_rng(seed: int, index: int) -> np.random.Generator:
    group, slot = divmod(index, 7)
    return np.random.default_rng([seed, slot, group])


def side_rng(seed: int, side: str) -> np.random.Generator:
    """The noise of a lone robot, or of one side of a match."""
    return np.random.default_rng([seed, 7, int(side == "b")])
