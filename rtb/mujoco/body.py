"""A body view: one attached robot's addresses inside the compiled model.

Code that indexes qpos and qvel from 0 and looks bodies up by unprefixed name reads through this view instead.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np


class BodyView:
    """`fixed`: the root is welded to the world, with no joint of its own (an arm bolted to its station); its pose is
    then where the scene attached it, it never moves, and `qadr` and `dadr` point at the first joint below it."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, prefix: str, root: str, fixed: bool = False):
        self.model, self.data, self.prefix = model, data, prefix
        self.root = model.body(prefix + root).id
        self.fixed = fixed
        j = int(model.body_jntadr[self.root])
        if fixed:
            if j >= 0 or model.body_parentid[self.root] != 0:
                raise ValueError(f"{prefix}{root} is not welded to the world")
            j = next((i for i in range(model.njnt) if model.joint(i).name.startswith(prefix)), -1)
            if j < 0:
                raise ValueError(f"{prefix}{root} is welded to the world and has no joint below it")
        elif j < 0 or model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError(f"{prefix}{root} has no free joint")
        self.qadr = int(model.jnt_qposadr[j])  # free joint: 7 qpos, then the robot's hinges in tree order
        self.dadr = int(model.jnt_dofadr[j])
        self.actuators = np.array(
            [i for i in range(model.nu) if model.actuator(i).name.startswith(prefix)], dtype=int)
        self.bodies = {i for i in range(model.nbody) if model.body(i).name.startswith(prefix)}

    def sensor(self, name: str) -> np.ndarray:
        s = self.model.sensor(self.prefix + name)
        return self.data.sensordata[s.adr[0]:s.adr[0] + s.dim[0]]

    def quat(self) -> np.ndarray:
        """Integrated root orientation (wxyz), even before the next forward pass."""
        if self.fixed:
            return self.model.body_quat[self.root]
        return self.data.qpos[self.qadr + 3:self.qadr + 7]

    def pos(self) -> np.ndarray:
        if self.fixed:
            return self.model.body_pos[self.root].copy()
        return self.data.qpos[self.qadr:self.qadr + 3].copy()

    def yaw(self) -> float:
        """From the free joint's quaternion, so it is valid before mj_forward has filled xmat."""
        w, x, y, z = self.quat()
        return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    def up_z(self) -> float:
        """World z of the body's up axis: 1 upright, 0 on its side, -1 upside down (from the free joint's quaternion)."""
        _, x, y, _ = self.quat()
        return float(1 - 2 * (x * x + y * y))

    def lin_vel(self) -> np.ndarray:
        if self.fixed:
            return np.zeros(3)
        return self.data.qvel[self.dadr:self.dadr + 3].copy()

    def ang_vel(self) -> np.ndarray:
        """World axes, as for lin_vel. Free joint rotation rates are local."""
        world = np.zeros(3)
        if not self.fixed:
            mujoco.mju_rotVecQuat(world, self.data.qvel[self.dadr + 3:self.dadr + 6], self.quat())
        return world


class SensorGeometry:
    """One scratch scene shared by all cameras, range sensors and IMUs on the physics thread.

    After mj_step the integrated qpos and the collision transforms are one step apart.
    Refresh only when a sensor is due. Do not disturb contacts or controller feedback.
    """

    def __init__(self):
        self._scratch = None

    def at(self, model, data):
        if self._scratch is None:
            self._scratch = mujoco.MjData(model)
        d = self._scratch
        d.time = data.time
        d.qpos[:] = data.qpos
        d.mocap_pos[:] = data.mocap_pos
        d.mocap_quat[:] = data.mocap_quat
        mujoco.mj_fwdKinematics(model, d)
        return d

    def motion_at(self, model, data):
        """Express the completed step's acceleration at the integrated pose and velocity.

        Only the kinematic pass is needed. Solving contacts again would change the
        acceleration and cost a second dynamics step on every IMU tick.
        """
        d = self.at(model, data)
        d.qvel[:] = data.qvel
        d.qacc[:] = data.qacc
        mujoco.mj_comVel(model, d)
        mujoco.mj_rnePostConstraint(model, d)
        return d
