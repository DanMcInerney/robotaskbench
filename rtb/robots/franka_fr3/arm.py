"""The arm's kinematics, for its pilot (privileged). Points and directions are the world's."""

from __future__ import annotations

import functools
import math

import mujoco
import numpy as np

from .body import JOINTS, START, fr3_spec

MARGIN = 0.05  # rad kept from each joint's limits
TURN_M = 0.3  # what a radian of the hand's turn weighs against a metre of its place
NEAR = 1.0  # rad
SWINGS, SWING = (0.0, 0.7, -0.7), np.array([1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0])
SEEDS = (0.0, 0.8, -0.8, 1.6, -1.6)  # how far the hand's joint starts from where it is


@functools.lru_cache(maxsize=1)
def _model() -> mujoco.MjModel:
    return fr3_spec().compile()


def hand_down(yaw: float) -> np.ndarray:
    """The hand's frame pointing straight down, its fingers closing along the heading `yaw` (rad)."""
    z, y = np.array([0.0, 0.0, -1.0]), np.array([math.cos(yaw), math.sin(yaw), 0.0])
    return np.stack([np.cross(y, z), y, z], axis=1)


class Arm:

    def __init__(self, pos, yaw: float):
        self.model = m = _model()
        self.data = mujoco.MjData(m)
        c, s = math.cos(yaw), math.sin(yaw)
        self.base, self.turn = np.asarray(pos, float), np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        joints = [m.joint(name) for name in JOINTS]
        self.q, self.v = np.array([int(j.qposadr[0]) for j in joints]), np.array([int(j.dofadr[0]) for j in joints])
        self.lo, self.hi = np.array([j.range for j in joints]).T + [[MARGIN], [-MARGIN]]
        self.tcp = m.site("tcp").id

    def solve(self, p, frame: np.ndarray, q_now) -> np.ndarray | None:
        """The angles that put the point between the fingertips at `p`, the hand turned as `frame` (its axes, in
        columns): from `q_now` if no joint turns more than `NEAR`, else the nearest found, or None."""
        p, frame = self.turn.T @ (np.asarray(p, float) - self.base), self.turn.T @ frame
        q_now = np.asarray(q_now, float)
        best, far = None, math.inf
        toward = START + np.eye(7)[0] * math.atan2(p[1], p[0])
        for elbow in SWINGS:  # its first and third joints turn against each other, and swing the elbow round
            for more, start in ((m, s + elbow * SWING) for m in SEEDS for s in (q_now, toward)):
                q = self._from(start + np.eye(7)[6] * more, p, frame)
                if q is not None and (turned := float(np.abs(q - q_now).max())) < far:
                    best, far = q, turned
                if far < NEAR:
                    return best
            if best is not None:
                break
        return best

    def _from(self, q, p, frame) -> np.ndarray | None:
        m, d = self.model, self.data
        q = np.clip(q, self.lo, self.hi)
        moves, turns = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        for _ in range(80):
            d.qpos[self.q] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            now = d.site_xmat[self.tcp].reshape(3, 3)
            off = np.concatenate([p - d.site_xpos[self.tcp], TURN_M * 0.5 * sum(np.cross(now[:, k], frame[:, k]) for k in range(3))])
            facing = float(np.trace(now.T @ frame))
            if np.linalg.norm(off) < 5e-4 and facing > 2.9:
                return q
            mujoco.mj_jacSite(m, d, moves, turns, self.tcp)
            j = np.vstack([moves[:, self.v], TURN_M * turns[:, self.v]])
            held = np.zeros(7, bool)
            for _ in range(4):  # a joint that would pass its limit stays there, and the others make up for it
                k = np.where(held, 0.0, j)
                back = k.T @ np.linalg.inv(k @ k.T + 1e-5 * np.eye(6))
                middle = np.where(held, 0.0, START - q) - back @ (k @ (START - q))  # its middle pose, until it is nearly there
                step = back @ off + middle * min(0.1, 5 * float(np.linalg.norm(off)))
                past = ((q >= self.hi - 1e-9) & (step > 0)) | ((q <= self.lo + 1e-9) & (step < 0))
                if not (past & ~held).any():
                    break
                held |= past
            step = np.where(held, 0.0, step)
            q = np.clip(q + step * min(1.0, 0.3 / max(1e-9, float(np.abs(step).max()))), self.lo, self.hi)
        return None
