"""The B601-DM's kinematics and statics, for its pilot (privileged) and its kit, in the world's axes."""

from __future__ import annotations

import functools
import math

import mujoco
import numpy as np

from .body import JOINTS, KP, LIMITS_DEG, MODEL_JOINTS, b601_spec

MARGIN = 0.02  # rad kept from each joint's limit
IK_ITERS, IK_LAMBDA, IK_W = 200, 0.02, 0.25  # DLS iterations, damping, metres per radian of orientation error
IK_POS_TOL, IK_ROT_TOL = 0.001, 0.02  # m, rad
STEP_MAX = 0.25  # rad: the most a joint moves in one iteration
# arm shapes the solver also starts from (degrees: lift, elbow, wrist flex), the pan turned toward the point
SHAPES = ((-110.0, -80.0, 70.0), (-130.0, -60.0, 60.0), (-90.0, -100.0, 80.0), (-120.0, -100.0, 40.0),
          (-100.0, -60.0, 30.0), (-140.0, -40.0, 80.0))
LIMP_S = 2.0  # how long the arm is let settle (`limp`): it is still by 1.5 s


@functools.lru_cache(maxsize=1)
def _model() -> mujoco.MjModel:
    return b601_spec().compile()


def hand_down(yaw: float) -> np.ndarray:
    """`grasp`'s frame (x out of the hand, y the jaws' axis) straight down, the jaws closing along `yaw` (rad)."""
    x = np.array([0.0, 0.0, -1.0])
    y = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    return np.stack([x, y, np.cross(x, y)], axis=1)


def looking_at(lens: np.ndarray, target: np.ndarray, away: np.ndarray) -> np.ndarray:
    """`lens`'s frame (x along its axis, z up in its picture) at `lens` looking at `target`. Up is the world's as near
    as the axis allows, or toward `away` (horizontal) when it looks straight down."""
    f = np.asarray(target, float) - np.asarray(lens, float)
    f /= np.linalg.norm(f)
    up = np.array([0.0, 0.0, 1.0])
    z = up - (up @ f) * f
    if np.linalg.norm(z) < 1e-3:
        z = np.asarray(away, float) - (np.asarray(away, float) @ f) * f
    z /= np.linalg.norm(z)
    return np.stack([f, np.cross(z, f), z], axis=1)


class Arm:
    """The arm bolted at `base_pos` (the surface under its base's centre), facing `base_yaw` (rad)."""

    def __init__(self, base_pos, base_yaw: float):
        self.model = m = _model()
        self.data = mujoco.MjData(m)
        self.base = np.asarray(base_pos, dtype=float)
        self.yaw = float(base_yaw)
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        self.rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        joints = [m.joint(MODEL_JOINTS[n]) for n in JOINTS]
        self.jq = np.array([int(j.qposadr[0]) for j in joints])
        self.jd = np.array([int(j.dofadr[0]) for j in joints])
        ranges = np.array([m.jnt_range[j.id] for j in joints])
        soft = np.radians(np.array([LIMITS_DEG[n] for n in JOINTS]))
        self.lo = np.maximum(ranges[:, 0], soft[:, 0]) + MARGIN
        self.hi = np.minimum(ranges[:, 1], soft[:, 1]) - MARGIN
        self.kp = np.array([KP[n] for n in JOINTS])
        self.sites = {name: m.site(name).id for name in ("grasp", "lens")}
        mujoco.mj_kinematics(m, self.data)
        self.shoulder = self.data.xanchor[joints[1].id].copy()  # in the base's frame
        points = [self.data.xanchor[j.id] for j in joints[1:4]] + [self.data.site_xpos[self.sites["grasp"]]]
        self.reach = float(sum(np.linalg.norm(b - a) for a, b in zip(points, points[1:])))

    def local(self, p) -> np.ndarray:
        return self.rot.T @ (np.asarray(p, dtype=float) - self.base)

    def world(self, p) -> np.ndarray:
        return self.base + self.rot @ np.asarray(p, dtype=float)

    def pose(self, q, site: str = "grasp") -> tuple[np.ndarray, np.ndarray]:
        d = self.data
        d.qpos[self.jq] = q
        mujoco.mj_kinematics(self.model, d)
        return self.world(d.site_xpos[self.sites[site]]), self.rot @ d.site_xmat[self.sites[site]].reshape(3, 3)

    def solve(self, site: str, p, frame: np.ndarray, q_now) -> np.ndarray | None:
        """The joint angles nearest to `q_now` that put `site` at `p` with `frame` (its columns x, y and z), or None."""
        p_local, frame_local = self.local(p), self.rot.T @ frame
        if site == "grasp" and float(np.linalg.norm(p_local - self.shoulder)) > self.reach + IK_POS_TOL:
            return None
        q_now = np.asarray(q_now, dtype=float)
        found = []
        for q0 in [q_now, *self._seeds(p_local)]:
            q, ok = self._dls(q0, self.sites[site], p_local, frame_local)
            if ok:
                found.append(q)
                if len(found) == 2:
                    break
        return min(found, key=lambda q: float(np.abs(q - q_now).sum())) if found else None

    def _seeds(self, p_local: np.ndarray) -> list[np.ndarray]:
        pan = math.atan2(p_local[1], p_local[0])
        return [np.clip(np.array([pan, *np.radians(shape), 0.0, 0.0]), self.lo, self.hi) for shape in SHAPES]

    def _dls(self, q, site: int, p: np.ndarray, frame: np.ndarray) -> tuple[np.ndarray, bool]:
        """Damped least squares on MuJoCo's Jacobians."""
        m, d = self.model, self.data
        q = np.clip(np.array(q, dtype=float), self.lo, self.hi)
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        damping = np.eye(6) * IK_LAMBDA ** 2
        for _ in range(IK_ITERS):
            d.qpos[self.jq] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            cur = d.site_xmat[site].reshape(3, 3)
            ep = p - d.site_xpos[site]
            er = 0.5 * sum(np.cross(cur[:, k], frame[:, k]) for k in range(3))
            if float(np.linalg.norm(ep)) < IK_POS_TOL and float(np.linalg.norm(er)) < IK_ROT_TOL:
                return q, True
            mujoco.mj_jacSite(m, d, jp, jr, site)
            J = np.vstack([jp[:, self.jd], IK_W * jr[:, self.jd]])
            dq = J.T @ np.linalg.solve(J @ J.T + damping, np.concatenate([ep, IK_W * er]))
            big = float(np.abs(dq).max())
            if big > STEP_MAX:
                dq *= STEP_MAX / big
            q = np.clip(q + dq, self.lo, self.hi)
        return q, False

    def gravity(self, q) -> np.ndarray:
        """The torque that holds the arm still at `q` (N m)."""
        m, d = self.model, self.data
        d.qpos[self.jq] = q
        d.qvel[:] = 0.0
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        bias = np.zeros(m.nv)
        mujoco.mj_rne(m, d, 0, bias)
        return bias[self.jd]

    def holding(self, q) -> np.ndarray:
        """The goals that hold the joints at `q`: MIT mode's spring sags by the torque over kp."""
        return np.asarray(q, dtype=float) + self.gravity(q) / self.kp


@functools.lru_cache(maxsize=1)
def limp() -> tuple[np.ndarray, np.ndarray]:
    """The six joints and the two fingers where the arm settles with its motors off, on a board flush with its base."""
    spec = b601_spec()
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1.0, 1.0, 0.1], contype=1, conaffinity=1)
    m = spec.compile()
    d = mujoco.MjData(m)
    for _ in range(int(LIMP_S / m.opt.timestep)):
        mujoco.mj_step(m, d)
    joints = np.array([d.qpos[m.joint(MODEL_JOINTS[n]).qposadr[0]] for n in JOINTS])
    return joints, np.array([d.qpos[m.joint(f).qposadr[0]] for f in ("finger_left", "finger_right")])
