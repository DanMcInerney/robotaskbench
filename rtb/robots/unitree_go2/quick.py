"""The Go2 with no computer (rtb/kits/quick.py), and so with no walk: it stands."""

from __future__ import annotations

from rtb.kits.quick import Driven

from . import kit
from .realtime import STANDING, Body

HOLDS, MOST_NM = (100.0, 4.0), 45.0  # N m a radian, and a radian a second


class Quick(Driven):
    Kit = kit.Kit
    TRAITS = dict(locomotion=dict(kind="legged"), sensors=[dict(name="imu", kind="imu", hz=100)])

    def __init__(self, options=None):
        super().__init__(options)
        self.stands = "the Go2 walks on RTB's own controller, in its container: in this quick mode it only stands"

    def bind(self, model, data, prefix, rng):
        Body(model, data, prefix, rng.spawn(1)[0], pose=STANDING, lidar=False)  # standing, on its feet
        super().bind(model, data, prefix, rng)
        for motor in self.held:
            motor.holds, motor.lo, motor.hi = HOLDS, -MOST_NM, MOST_NM
