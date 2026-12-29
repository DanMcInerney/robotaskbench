"""An imported robot's arm: its hand goes where it is told (`reach`), its gripper closes by as much as it is told (`grip`)."""

from __future__ import annotations

import mujoco
import numpy as np

DOWN = np.array([0.0, 0.0, -1.0])
AGAIN_S = 0.1  # how often it works out its joints afresh for the same goal: its base may have moved, or it may sag


class Arm:
    def __init__(self, robot, trait):
        m, parts = robot.model, robot.parts
        self.name, self.trait = trait.name, trait
        ids = {kind: mujoco.mj_name2id(m, getattr(mujoco.mjtObj, f"mjOBJ_{kind}"), robot.prefix + name) if name else -1
               for kind, name in (("SITE", trait.ee_site), ("BODY", trait.ee_body))}
        self.site, self.body = ids["SITE"], ids["BODY"]
        if self.body < 0:
            self.body = int(m.site_bodyid[self.site]) if self.site >= 0 else robot.view.root
        motors = parts.motors.values()
        # The fingers, by what the traits name or, where they name nothing, by the model's own words; and the rest.
        self.fingers = [x for x in motors if x.name in trait.gripper_actuators or x.joint_name in trait.gripper_joints] or \
            [x for x in parts.named("grip", "finger", "jaw") if len(robot.traits.manipulators) == 1 or trait.name.lower() in x.name.lower()]
        mine = [x for x in motors if x not in self.fingers]
        self.motors = [x for x in mine if x.name in trait.actuators or set(x.joint_name.split()) & set(trait.joints)] or \
            [x for x in mine if x.joints and not any(w in f"{x.name} {x.joint_name}".lower() for w in
                                                                 ("wheel", "steer", "drive", "head", "hip", "knee", "ankle", "waist"))]
        d = robot.data
        point = d.xmat[self.body].reshape(3, 3).T @ (self.at(d) - d.xpos[self.body])
        long = float(np.linalg.norm(point))
        self.points = point / long if long > 0.01 else None  # the way its fingers point, in the hand's own axes
        self.goal = self.along = None
        self.closed, self.due_s = 0.0, 0.0  # how far its gripper is shut, of 1

    def at(self, data) -> np.ndarray:
        return (data.site_xpos[self.site] if self.site >= 0 else data.xpos[self.body]).copy()

    def reach(self, goal, along) -> None:
        """Its hand to `goal`, its fingers pointing `along`: a direction, None for down if it can, or "free"."""
        self.goal, self.along, self.due_s = np.array(goal, dtype=float), along, 0.0

    def step(self, robot, t: float) -> None:
        for motor in self.fingers:
            motor.share(1 - self.closed if self.trait.gripper_close_is_low else self.closed)
        if self.goal is None:
            return
        if t >= self.due_s:
            self.due_s = t + AGAIN_S
            self.places = self._solve(robot)
        for motor, place in zip(self.motors, self.places):
            motor.to(place)

    def _solve(self, robot) -> list[float]:
        """The joints that put the hand at its goal: damped least squares from where they are. An arm of six joints or
        more also points its fingers; where it can't do both and nobody asked it to, it reaches as it can."""
        m, d = robot.model, robot.thinking
        d.qpos[:] = robot.data.qpos
        points = None if self.points is None or len(self.motors) < 6 or isinstance(self.along, str) else \
            DOWN if self.along is None else np.asarray(self.along, dtype=float) / np.linalg.norm(self.along)
        if self._descend(m, d, points, 14) > 0.025 and points is not None and self.along is None:
            self._descend(m, d, None, 10)
        return [sum(by * d.qpos[m.jnt_qposadr[j]] for j, by in motor.joints.items()) for motor in self.motors]

    def _descend(self, m, d, points, steps: int) -> float:
        place, turn, off = np.zeros((3, m.nv)), np.zeros((3, m.nv)), 0.0
        for _ in range(steps):
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            gap = self.goal - self.at(d)
            off, lean = float(np.linalg.norm(gap)), np.zeros(3)
            if points is not None:
                now = d.xmat[self.body].reshape(3, 3) @ self.points
                lean = np.cross(now, points) if now @ points > -0.5 else np.array([0.0, 0.6, 0.0])
            if off < 0.003 and np.linalg.norm(lean) < 0.06:
                break
            mujoco.mj_jac(m, d, place, turn, self.at(d), self.body)
            both = np.concatenate([place, 0.18 * turn if points is not None else 0.0 * turn])
            J = np.column_stack([both[:, [m.jnt_dofadr[j] for j in motor.joints]].mean(axis=1) for motor in self.motors])
            wants = np.concatenate([np.clip(gap, -0.08, 0.08), 0.18 * np.clip(lean, -0.35, 0.35)])
            change = J.T @ np.linalg.solve(J @ J.T + 0.0025 * np.eye(6), wants)
            for motor, by in zip(self.motors, change):
                for j in motor.joints:
                    lo, hi = m.jnt_range[j] if m.jnt_limited[j] else (-np.inf, np.inf)
                    q = m.jnt_qposadr[j]
                    d.qpos[q] = np.clip(d.qpos[q] + by / len(motor.joints), lo, hi)
        return off
