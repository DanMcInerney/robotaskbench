"""The DEXI 3 with no computer (rtb/kits/quick.py): its body and sensors under RTB's own flight controller, not PX4."""

from __future__ import annotations

from rtb.mujoco.robots.px4 import Px4Quad

from .kit import HERE


class Quick(Px4Quad):
    quick = True

    def __init__(self, options=None):
        super().__init__(HERE, options)

    def report(self):
        return {**super().report(), "direct_dev_proxy": True, "kit": self.name}
