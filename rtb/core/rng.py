"""Independent seeded streams for each source of variation.

Named streams use a 128-bit SHA-256 domain tag. Numeric slots for movers,
sides and object placement are fixed so reference trajectories are reproducible.
"""

from __future__ import annotations

import hashlib

import numpy as np


def domain_key(namespace: str, *parts: object) -> int:
    """Deterministic 128-bit unsigned domain tag for `(namespace, *parts)`."""
    h = hashlib.sha256(b"rtb.rng\0")
    h.update(str(namespace).encode("utf-8") + b"\0")
    for part in parts:
        h.update(str(part).encode("utf-8") + b"\0")
    return int.from_bytes(h.digest()[:16], "big")


def rng_stream(seed: int, namespace: str, *parts: object) -> np.random.Generator:
    """An independent deterministic RNG for `(seed, namespace, *parts)`."""
    return np.random.default_rng([int(seed), domain_key(namespace, *parts)])


# Numeric stream slots are part of a trial's seed definition. Movers occupy
# slots 0..6, single and paired robots use 7, and placement uses 11, 13, 17
# and 19. A third seed word lets any number of movers share those seven slots.
def mover_rng(seed: int, index: int) -> np.random.Generator:
    group, slot = divmod(index, 7)
    return np.random.default_rng([seed, slot, group])


def side_rng(seed: int, side: str) -> np.random.Generator:
    """Noise for a single robot or one of the two sides of a match."""
    return np.random.default_rng([seed, 7, int(side == "b")])
