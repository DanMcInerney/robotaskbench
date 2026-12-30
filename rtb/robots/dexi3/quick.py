"""The DEXI 3 with no computer (rtb/kits/quick.py): its body and sensors under RTB's own flight controller, not PX4."""

from __future__ import annotations

from .game import Quad
from .kit import HERE


class Quick(Quad):
    quick = True

    def __init__(self, options=None):
        super().__init__(HERE, options)

    def report(self):
        return {**super().report(), "direct_dev_proxy": True, "kit": self.name}
