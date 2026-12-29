"""RTB's stand-in for the Python package `pyquaternion`: what hello_helpers asks of a rotation, for the base's trajectories."""

import math


class Quaternion:
    def __init__(self, w=1.0, x=0.0, y=0.0, z=0.0, axis=None, angle=0.0):
        if axis is not None:
            n = math.sqrt(sum(a * a for a in axis))
            s = math.sin(angle / 2) / n
            w, (x, y, z) = math.cos(angle / 2), (a * s for a in axis)
        self.w, self.x, self.y, self.z = float(w), float(x), float(y), float(z)

    @property
    def yaw_pitch_roll(self) -> tuple[float, float, float]:
        n = math.sqrt(self.w ** 2 + self.x ** 2 + self.y ** 2 + self.z ** 2)
        w, x, y, z = self.w / n, self.x / n, self.y / n, self.z / n
        return (math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)),
                math.asin(max(-1.0, min(1.0, 2 * (w * y - x * z)))),
                math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
