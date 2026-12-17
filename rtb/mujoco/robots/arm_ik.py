"""The SO-101 arm's kinematics: where its joints and hand point are in the model, and the inverse kinematics that
finds joint angles for a hand target (`solve`) or for its wrist camera looking at a point (`look`).

Our own damped least-squares solver on MuJoCo's Jacobians, run on a scratch `MjData` (`ik`) so that trying targets
never disturbs the simulation. The arm may ride on a moving base (LeKiwi's chassis): its base pose is read from `ik`,
which the caller brings to the state it wants to solve for before `solve` (`sync` copies the simulation's state in);
bolted down (the SO-101 at a station), it never moves. The pilots (rtb/robots/lekiwi/kit.py, rtb/robots/so101/kit.py)
decide what to ask and how to move there.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from ...core.angles import wrap

ARM = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
GRIP = "gripper"
# The hand point, in the gripper body: midway between the fixed jaw's tips (x -0.007, so 3.25 cm away: the
# reference's jaw_offset_m) and the open moving jaw (x 0.058), 1.7 cm above the fingertips. The jaws close along +x
# to -x: the moving jaw pushes an object onto the fixed one.
TCP = (0.0255, 0.0, -0.085)
GRIP_OPEN, GRIP_CLOSED = 0.8, -0.17  # jaw servo angles (rad)
# jaw gap (m) against the jaw servo angle, measured between the jaws' inner faces on the model
GAP = np.array([[-0.17, 0.0], [0.0, 0.0197], [0.2, 0.0332], [0.4, 0.0465], [0.6, 0.0592], [0.8, 0.0706],
                [1.0, 0.0804], [1.4, 0.0934], [1.74, 0.0966]])
REST = np.array([0.0, -1.6, 0.6, 1.6, 0.0])  # switched on: the hand pulled in, 0.15 m out and 0.18 m up
SEED_SHAPES = ((-1.2, 1.3, 1.2), (-0.5, 0.5, 1.5), (0.0, 0.0, 1.5), (0.5, -0.5, 1.5), (-1.0, 1.5, 0.5))  # lift, elbow, wrist
TILTS_DEG = (0, 15, 30, 45, 60)  # approach tilts tried, outward from vertical
IK_ITERS, IK_LAMBDA, IK_W = 150, 0.02, 0.2  # DLS iterations, damping, metres per radian of orientation error
IK_POS_TOL, IK_ROT_TOL = 0.0015, 0.03
IK_W_TILTED, IK_ROT_TOL_TILTED = 0.04, 0.15  # a tilted approach: position first, the tilt within about 9 degrees
LIMIT_MARGIN = 0.02  # rad kept from each joint limit
CAMERA = "wrist_cam"  # Menagerie's wrist camera, on The Robot Studio's mount on the fixed jaw
LOOK_POS_TOL, LOOK_AXIS_TOL = 0.002, 0.03  # m, rad: the camera where it is asked, its axis on the point


class ArmKinematics:
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, prefix: str, *, arm_body: int):
        """The arm's addresses (its names under `prefix`). `arm_body` is the arm's base body, which `ik` places."""
        self.model, self.data = model, data
        joint = [model.joint(prefix + n) for n in ARM]
        self.jq = np.array([int(j.qposadr[0]) for j in joint])
        self.jd = np.array([int(j.dofadr[0]) for j in joint])
        rng_ = np.array([j.range for j in joint])
        self.lo, self.hi = rng_[:, 0] + LIMIT_MARGIN, rng_[:, 1] - LIMIT_MARGIN
        self.act = np.array([model.actuator(prefix + n).id for n in ARM])
        self.gq = int(model.joint(prefix + GRIP).qposadr[0])
        self.gd = int(model.joint(prefix + GRIP).dofadr[0])
        self.gact = model.actuator(prefix + GRIP).id
        self.cam = model.camera(prefix + CAMERA).id
        self.tcp = model.site(prefix + "tcp").id
        self.ik = mujoco.MjData(model)
        mujoco.mj_kinematics(model, self.ik)
        self.pan_sign = 1.0 if self.ik.xaxis[joint[0].id][2] > 0 else -1.0  # Menagerie's pan axis points down
        self.arm_body = arm_body
        # The farthest the hand point can be from the pan joint: the links' lengths, joint to joint and the last to the
        # hand point, summed (no pose reaches farther). A point beyond it is refused at once: a solve that cannot
        # succeed tries every seed and tilt, about 75 ms on the world's thread in a real-time run, which a robot's
        # 75 ms allowance cannot take (versus step 7: a knife hunt asking for a knife another robot had carried off).
        self.pan_joint = joint[0].id
        points = [self.ik.xanchor[j.id] for j in joint] + [self.ik.site_xpos[self.tcp]]
        self.reach = float(sum(np.linalg.norm(b - a) for a, b in zip(points, points[1:])))

    def rest(self) -> None:
        """The arm at REST, jaws closed, its servos told to hold them."""
        self.data.qpos[self.jq] = REST
        self.data.ctrl[self.act] = REST
        self.data.qpos[self.gq] = self.data.ctrl[self.gact] = GRIP_CLOSED

    def base(self) -> tuple[np.ndarray, float]:
        """Where the arm's base is (x, y, z) and which way it faces."""
        rot = self.ik.xmat[self.arm_body].reshape(3, 3)
        return self.ik.xpos[self.arm_body].copy(), math.atan2(rot[1, 0], rot[0, 0])

    def sync(self) -> None:
        """Bring `ik` to the simulation's state, so that the base's pose is where it is now."""
        self.ik.qpos[:] = self.data.qpos
        mujoco.mj_kinematics(self.model, self.ik)

    # ---------------------------------------------------------------- inverse kinematics
    def solve(self, p: np.ndarray, yaw: float | None, q_now: np.ndarray, tilts=TILTS_DEG,
              either_way: bool = True) -> np.ndarray | None:
        """Joint angles that put the hand point at p, fingers down (or tilted outward as little as works, of `tilts`),
        jaws along yaw if given: either way round, or with `either_way` False the moving jaw toward `yaw` (the SO-101's
        pilot: its station's reference turns what the jaws hold by the turn it asks for), from the wrist's roll as it is
        and half a turn from it, since the jaws one way round may need the roll the other side, where the solver's
        orientation error, the columns' cross products, is nothing (a look leaves the roll there: the SO-101's Find,
        then its Place). None when no tilt works, and at once for a point beyond the arm's reach (`reach`, from where
        its pan joint is now)."""
        if float(np.linalg.norm(np.asarray(p, float) - self.ik.xanchor[self.pan_joint])) > self.reach + IK_POS_TOL:
            return None
        seeds = [q_now] + self._seeds(p, q_now[4])
        one_way = yaw is not None and not either_way
        if one_way:
            seeds += self._seeds(p, q_now[4] - math.pi if q_now[4] > 0 else q_now[4] + math.pi)
        for tilt in tilts:
            found = []
            # straight down is exact; a tilt is a preference the arm's offsets can only meet to within some degrees
            w, tol = (IK_W, IK_ROT_TOL) if tilt == 0 else (IK_W_TILTED, IK_ROT_TOL_TILTED)
            for y in ([None] if yaw is None else [yaw, yaw + math.pi] if either_way else [yaw]):
                rot = self._target_rot(p, y, math.radians(tilt))
                for q0 in seeds:
                    q, ok = self._dls(q0, p, rot, y is not None, w, tol)
                    if ok and one_way and float(self.ik.site_xmat[self.tcp].reshape(3, 3)[:, 0] @ rot[:, 0]) <= 0.0:
                        ok = False  # the jaws the other way round, which the cross products don't tell at half a turn
                    if ok:
                        found.append(q)
                        break
            if found:
                return min(found, key=lambda q: abs(q[4] - q_now[4]) + 0.2 * float(np.abs(q - q_now).sum()))
        return None

    def _seeds(self, p: np.ndarray, roll: float) -> list[np.ndarray]:
        """Starts for the solver: arm shapes from tucked to stretched, turned toward the target, the wrist's roll kept."""
        base, base_yaw = self.base()
        rel = p[:2] - base[:2]
        pan = self.pan_sign * wrap(math.atan2(rel[1], rel[0]) - base_yaw)
        return [np.clip(np.array([pan, *s, roll]), self.lo, self.hi) for s in SEED_SHAPES]

    def _target_rot(self, p: np.ndarray, yaw: float | None, tilt: float) -> np.ndarray:
        """Columns: the jaw axis, its normal, and the gripper's z (opposite the fingers)."""
        base, base_yaw = self.base()
        r = p[:2] - base[:2]
        n = float(np.linalg.norm(r))
        r = r / n if n > 1e-6 else np.array([math.cos(base_yaw), math.sin(base_yaw)])
        z = np.array([-r[0] * math.sin(tilt), -r[1] * math.sin(tilt), math.cos(tilt)])
        j = np.array([math.cos(yaw), math.sin(yaw), 0.0]) if yaw is not None else np.array([-r[1], r[0], 0.0])
        x = j - (j @ z) * z
        x /= np.linalg.norm(x)
        return np.stack([x, np.cross(z, x), z], axis=1)

    def _dls(self, q, p, rot, use_yaw: bool, w: float = IK_W, rot_tol: float = IK_ROT_TOL) -> tuple[np.ndarray, bool]:
        """Damped least squares from q, at most IK_ITERS iterations. It runs on the world's thread in a real-time run
        (the pilot's `move_hand_to`), up to 60 times a solve, so an iteration is kept lean: the orientation error's
        cross products in floats (`_cross`, the same bits as np.cross at a tenth of its time), the norms as
        np.linalg.norm takes them (a dot product's square root) and the Jacobian filled in place. Its answers are bit
        for bit those of the plain numpy form it replaced (tests/test_lekiwi_realtime.py)."""
        m, d = self.model, self.ik
        q = np.clip(np.array(q, dtype=float), self.lo, self.hi)
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        eye = np.eye(6) * IK_LAMBDA ** 2
        want = rot.T.tolist()  # the target's columns
        J = np.empty((6, len(self.jd)), order="F")  # laid out as np.vstack lays out jp's and jr's columns: the same sums
        for _ in range(IK_ITERS):
            d.qpos[self.jq] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            cur = d.site_xmat[self.tcp].reshape(3, 3).T.tolist()  # the hand's columns
            ep = p - d.site_xpos[self.tcp]
            if use_yaw:
                er = np.array(_half_sum(*(_cross(cur[k], want[k]) for k in range(3))))
            else:
                er = np.array(_cross(cur[2], want[2]))
            if math.sqrt(ep.dot(ep)) < IK_POS_TOL and math.sqrt(er.dot(er)) < rot_tol:  # np.linalg.norm's own sum
                return q, True
            mujoco.mj_jacSite(m, d, jp, jr, self.tcp)
            J[:3] = jp[:, self.jd]
            J[3:] = w * jr[:, self.jd]
            e = np.concatenate([ep, w * er])
            dq = J.T @ np.linalg.solve(J @ J.T + eye, e)
            big = float(np.abs(dq).max())
            if big > 0.3:
                dq *= 0.3 / big
            q = np.clip(q + dq, self.lo, self.hi)
        return q, False

    def look(self, lens: np.ndarray, target: np.ndarray, q_now: np.ndarray) -> np.ndarray | None:
        """Joint angles that put the wrist camera (`CAMERA`) at the world point `lens` with its axis on `target`, the
        one nearest `q_now` of those the starts reach (where the arm is, and its shapes turned toward the point); None
        where none does. Five joints meet five numbers: the camera's place and its axis's direction, so how the
        picture turns about its axis is the arm's to say."""
        m, d, cam = self.model, self.ik, self.cam
        lens, target = np.asarray(lens, float), np.asarray(target, float)
        want = target - lens
        want /= np.linalg.norm(want)
        body = int(m.cam_bodyid[cam])
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        eye = np.eye(6) * IK_LAMBDA ** 2
        q_now = np.asarray(q_now, float)
        found = []
        for q0 in [q_now, *self._seeds(target, q_now[4])]:
            q = np.clip(np.array(q0, dtype=float), self.lo, self.hi)
            for _ in range(IK_ITERS):
                d.qpos[self.jq] = q
                mujoco.mj_kinematics(m, d)
                mujoco.mj_comPos(m, d)
                mujoco.mj_camlight(m, d)  # the cameras' poses: mj_kinematics leaves them as they were
                ep = lens - d.cam_xpos[cam]
                er = np.cross(-d.cam_xmat[cam].reshape(3, 3)[:, 2], want)  # MuJoCo's camera looks down its -z
                if np.linalg.norm(ep) < LOOK_POS_TOL and np.linalg.norm(er) < LOOK_AXIS_TOL:
                    found.append(q)
                    break
                mujoco.mj_jac(m, d, jp, jr, d.cam_xpos[cam], body)
                J = np.vstack([jp[:, self.jd], IK_W * jr[:, self.jd]])
                dq = J.T @ np.linalg.solve(J @ J.T + eye, np.concatenate([ep, IK_W * er]))
                big = float(np.abs(dq).max())
                if big > 0.3:
                    dq *= 0.3 / big
                q = np.clip(q + dq, self.lo, self.hi)
            if len(found) == 2:
                break
        return min(found, key=lambda q: float(np.abs(q - q_now).sum())) if found else None

    def camera(self) -> tuple[np.ndarray, np.ndarray]:
        """Where the wrist camera is in the simulation now, and the way it looks."""
        d = self.data
        return d.cam_xpos[self.cam].copy(), -d.cam_xmat[self.cam].reshape(3, 3)[:, 2].copy()

    # ---------------------------------------------------------------- reads
    def hand(self) -> np.ndarray:
        """(x, y, z, yaw, tilt) of the hand point: yaw of the jaw axis, tilt of the fingers from straight down."""
        d = self.data
        rot = d.site_xmat[self.tcp].reshape(3, 3)
        x, z = rot[:, 0], rot[:, 2]
        return np.array([*d.site_xpos[self.tcp], math.atan2(x[1], x[0]), math.acos(max(-1.0, min(1.0, z[2])))])

    def hand_pos(self) -> np.ndarray:
        return self.data.site_xpos[self.tcp].copy()

    def gap(self) -> float:
        return float(np.interp(self.data.qpos[self.gq], GAP[:, 0], GAP[:, 1]))


def _cross(a, b) -> tuple[float, float, float]:
    """np.cross of two 3-vectors given as floats: each component the difference of the same two rounded products, so
    the same bits."""
    return a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]


def _half_sum(x, y, z) -> tuple[float, float, float]:
    """0.5 * sum((x, y, z)) as numpy has it of three arrays: from 0, in order, then halved."""
    return tuple(0.5 * (((0 + x[i]) + y[i]) + z[i]) for i in range(3))
