"""The reBot B601-DM's arm on its own: its kinematics and its statics, for its pilot (privileged) and its kit.

One MuJoCo model of the arm alone (`b601.body.b601_spec`, compiled once a process), on a scratch `MjData` of each
`Arm`: nothing here touches a scene's simulation. The kit gives the pose its base is bolted at (`Arm(base_pos,
base_yaw)`), and every point and direction here is in the world.

- `solve`: joint angles that put a site at a pose: the hand's `grasp` with the fingers pointing down and the jaws
  closing across a heading (`hand_down`, a pick or a put), or the wrist camera's `lens` looking at a point
  (`looking_at`). Damped least squares on MuJoCo's Jacobians, from where the arm is and from a few arm shapes turned
  toward the point, within LeRobot's soft limits and the joints' own less `MARGIN`. None where no start reaches it,
  and at once for a point beyond the arm's reach (`reach`).
- `gravity`: the torque each joint's motor must give to hold the arm still at q, with a payload in the hand. LeRobot's
  MIT command is a spring and a damper about the goal, with no torque of its own (rtb/robots/b601/body.py), so the arm
  sags by that torque over kp; a goal past q by as much holds it at q.
- `limp`: where the arm comes to rest from its sit-down pose (the model's zero) with its motors off, as it is at
  power-on: the wrist falls under the gripper and the camera until the palm lies on the forearm, and the fingers stay
  shut.
"""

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
# Arm shapes the solver starts from besides where the arm is (degrees: lift, elbow, wrist flex), the pan turned toward
# the point: the upper arm from raised to leaning out, the forearm from folded to out, the hand down
SHAPES = ((-110.0, -80.0, 70.0), (-130.0, -60.0, 60.0), (-90.0, -100.0, 80.0), (-120.0, -100.0, 40.0),
          (-100.0, -60.0, 30.0), (-140.0, -40.0, 80.0))
LIMP_S = 2.0  # how long the arm is let settle from its sit-down pose (`limp`): it is still by 1.5 s
G = 9.81


@functools.lru_cache(maxsize=1)
def _model() -> mujoco.MjModel:
    """The arm alone, compiled once a process: its base at the origin, nothing else in the world."""
    return b601_spec().compile()


def hand_down(yaw: float) -> np.ndarray:
    """The hand's frame (`grasp`'s: x out of the hand, y the jaws' axis) pointing straight down, the jaws closing along
    the heading `yaw` (rad): what a pick or a put from above asks."""
    x = np.array([0.0, 0.0, -1.0])
    y = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    return np.stack([x, y, np.cross(x, y)], axis=1)


def looking_at(lens: np.ndarray, target: np.ndarray, away: np.ndarray) -> np.ndarray:
    """The camera's frame (`lens`'s: x along its axis, z up in its picture) at `lens` looking at `target`, its picture
    upright: up as near the world's up as the axis leaves it, or, looking straight down, toward `away` (a horizontal
    direction: the picture's top is the far side)."""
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
        # the farthest the hand reaches from the shoulder: the links joint to joint, and the wrist to the hand point
        points = [self.data.xanchor[j.id] for j in joints[1:4]] + [self.data.site_xpos[self.sites["grasp"]]]
        self.reach = float(sum(np.linalg.norm(b - a) for a, b in zip(points, points[1:])))

    # ---------------------------------------------------------------- frames
    def local(self, p) -> np.ndarray:
        """A world point in the base's frame."""
        return self.rot.T @ (np.asarray(p, dtype=float) - self.base)

    def world(self, p) -> np.ndarray:
        """A point in the base's frame in the world."""
        return self.base + self.rot @ np.asarray(p, dtype=float)

    def pose(self, q, site: str = "grasp") -> tuple[np.ndarray, np.ndarray]:
        """Where the site is with the joints at q, and its frame, in the world."""
        d = self.data
        d.qpos[self.jq] = q
        mujoco.mj_kinematics(self.model, d)
        return self.world(d.site_xpos[self.sites[site]]), self.rot @ d.site_xmat[self.sites[site]].reshape(3, 3)

    # ---------------------------------------------------------------- inverse kinematics
    def solve(self, site: str, p, frame: np.ndarray, q_now) -> np.ndarray | None:
        """Joint angles that put `site` at the world point `p` with the world frame `frame` (its columns the site's x,
        y and z), the one nearest `q_now` of those the starts reach; None where none does."""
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

    # ---------------------------------------------------------------- statics
    def gravity(self, q, payload_kg: float = 0.0) -> np.ndarray:
        """The torque each joint's motor gives to hold the arm still at q (N m), with `payload_kg` at the hand."""
        m, d = self.model, self.data
        d.qpos[self.jq] = q
        d.qvel[:] = 0.0
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        bias = np.zeros(m.nv)
        mujoco.mj_rne(m, d, 0, bias)
        tau = bias[self.jd].copy()
        if payload_kg:
            jp = np.zeros((3, m.nv))
            mujoco.mj_jacSite(m, d, jp, None, self.sites["grasp"])
            tau += jp[:, self.jd].T @ np.array([0.0, 0.0, payload_kg * G])
        return tau

    def holding(self, q, payload_kg: float = 0.0) -> np.ndarray:
        """The goals that hold the joints at q: q, and past it by the torque gravity asks over each motor's kp."""
        return np.asarray(q, dtype=float) + self.gravity(q, payload_kg) / self.kp


@functools.lru_cache(maxsize=1)
def limp() -> tuple[np.ndarray, np.ndarray]:
    """The six joints and the two fingers where the arm settles from its sit-down pose (the model's zero) with its motors
    off (rtb/robots/b601/body.py's actuators, limp until a command), on a board flush with its base, as a station's
    surface and a table's top are: the arm at power-on, its fingers resting on the board. (Settled over nothing, they
    hung 9 mm below the base, inside any board it is bolted to.)"""
    spec = b601_spec()
    # a world's board: the model's own defaults collide with nothing
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1.0, 1.0, 0.1], contype=1, conaffinity=1)
    m = spec.compile()
    d = mujoco.MjData(m)
    for _ in range(int(LIMP_S / m.opt.timestep)):
        mujoco.mj_step(m, d)
    joints = np.array([d.qpos[m.joint(MODEL_JOINTS[n]).qposadr[0]] for n in JOINTS])
    return joints, np.array([d.qpos[m.joint(f).qposadr[0]] for f in ("finger_left", "finger_right")])
