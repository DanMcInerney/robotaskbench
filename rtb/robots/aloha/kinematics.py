"""One of ALOHA's arms from the joints to its hand and back, for RTB's pilot (privileged): exact, since the last three
axes meet in the wrist. The hand's frame is x out of the hand, y the way the fingers close."""

from __future__ import annotations

import functools
import math

import mujoco
import numpy as np

from . import arms

MARGIN = 0.01  # rad kept from each joint's end


def aim(heading: float, tilt: float = 0.0, roll: float = 0.0) -> np.ndarray:
    """A hand's frame (its columns x, y, z): straight down and closing across `heading`, tilted up by `tilt` toward it
    (pi/2: level), and turned by `roll` about its own x."""
    c, s = math.cos(heading), math.sin(heading)
    x = np.array([math.sin(tilt) * c, math.sin(tilt) * s, -math.cos(tilt)])
    y = np.array([-s, c, 0.0])
    z = np.cross(x, y)
    return np.stack([x, math.cos(roll) * y + math.sin(roll) * z, math.cos(roll) * z - math.sin(roll) * y], axis=1)


@functools.cache
def _geometry() -> dict:
    """The arm at its joints' zero, in its base's axes (m), and the joints' ranges."""
    m = arms.body().compile()
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    out = {"base": {}, "turned": {}}
    for side in arms.SIDES:
        base = m.body(f"{side}/base_link").id
        out["base"][side], out["turned"][side] = d.xpos[base].copy(), d.xmat[base].reshape(3, 3).copy()
    base = d.xpos[m.body("left/base_link").id]
    joints = [m.joint(f"left/{name}").id for name in arms.JOINTS]
    out["shoulder"], out["elbow"], out["wrist"] = (d.xanchor[joints[i]] - base for i in (1, 2, 4))
    out["hand"] = d.site_xpos[m.site("left/gripper").id] - base
    out["range"] = m.jnt_range[joints].copy()
    return out


def _turn(axis: int, angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[[1, 0, 0], [0, c, -s], [0, s, c]], [[c, 0, s], [0, 1, 0], [-s, 0, c]], [[c, -s, 0], [s, c, 0], [0, 0, 1]]][axis])


class Arm:
    """An arm of an ALOHA whose table's middle is at `pos`, turned by `yaw`. Points and frames are the world's."""

    def __init__(self, side: str, pos, yaw: float):
        g = _geometry()
        turn = _turn(2, yaw)
        self.base, self.turned = np.asarray(pos, float) + turn @ g["base"][side], turn @ g["turned"][side]
        self.shoulder, self.hand_of_wrist = g["shoulder"], g["hand"] - g["wrist"]
        upper, fore = g["elbow"] - g["shoulder"], g["wrist"] - g["elbow"]
        self.upper, self.fore = (np.hypot(v[0], v[2]) for v in (upper, fore))
        self.upper_at, self.fore_at = (math.atan2(-v[2], v[0]) for v in (upper, fore))  # their pitch, down positive, at zero
        self.lo, self.hi = g["range"][:, 0] + MARGIN, g["range"][:, 1] - MARGIN

    def hand(self, q) -> tuple[np.ndarray, np.ndarray]:
        waist, shoulder, elbow, roll, bend, turn = (float(v) for v in q)
        a, b = shoulder + self.upper_at, shoulder + elbow + self.fore_at
        out = self.shoulder[0] + self.upper * math.cos(a) + self.fore * math.cos(b)
        wrist = _turn(2, waist) @ np.array([out, 0.0, self.shoulder[2] - self.upper * math.sin(a) - self.fore * math.sin(b)])
        frame = _turn(2, waist) @ _turn(1, shoulder + elbow) @ _turn(0, roll) @ _turn(1, bend) @ _turn(0, turn)
        return self.base + self.turned @ (wrist + frame @ self.hand_of_wrist), self.turned @ frame

    def solve(self, p, frame: np.ndarray, near) -> np.ndarray | None:
        """The joints that put the hand at `p` with `frame`, the nearest to `near`. None where there are none."""
        frame = self.turned.T @ frame
        wrist = self.turned.T @ (np.asarray(p, float) - self.base) - frame @ self.hand_of_wrist
        near = np.asarray(near, float)
        found = []
        for back in (0.0, math.pi):  # the waist toward the point, or away and the arm over its own back
            waist = _wrapped(math.atan2(wrist[1], wrist[0]) + back)
            out = math.hypot(wrist[0], wrist[1]) * (1.0 if back == 0.0 else -1.0) - self.shoulder[0]
            down = self.shoulder[2] - wrist[2]
            bend = (out * out + down * down - self.upper ** 2 - self.fore ** 2) / (2.0 * self.upper * self.fore)
            if abs(bend) > 1.0:
                continue
            for knee in (math.acos(bend), -math.acos(bend)):
                a = math.atan2(down, out) - math.atan2(self.fore * math.sin(knee), self.upper + self.fore * math.cos(knee))
                shoulder = _wrapped(a - self.upper_at)
                elbow = _wrapped(a + knee - self.fore_at - shoulder)
                left = (_turn(2, waist) @ _turn(1, shoulder + elbow)).T @ frame
                bent = math.atan2(math.hypot(left[1, 0], left[2, 0]), left[0, 0])
                for wrist_angle in (bent, -bent):
                    s = math.copysign(1.0, wrist_angle)
                    if bent < 1e-6:  # straight: only the sum of the two rolls counts
                        roll = near[3]
                        turn = math.atan2(left[2, 1], left[1, 1]) - roll
                    else:
                        roll, turn = math.atan2(s * left[1, 0], -s * left[2, 0]), math.atan2(s * left[0, 1], s * left[0, 2])
                    q = np.array([waist, shoulder, elbow, roll, wrist_angle, _wrapped(turn)])
                    if (q >= self.lo).all() and (q <= self.hi).all():
                        found.append(q)
        return min(found, key=lambda q: float(np.abs(q - near).max())) if found else None


def _wrapped(angle: float) -> float:
    return math.remainder(angle, 2.0 * math.pi)
