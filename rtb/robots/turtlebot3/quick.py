"""The TurtleBot3 with no computer (rtb/kits/quick.py): its wheels turned by RTB, at the OpenCR's most."""

from __future__ import annotations

from rtb.kits.quick import Driven

from . import kit


class Quick(Driven):
    Kit = kit.Kit
    TRAITS = dict(locomotion=dict(kind="diff", max_speed_mps=0.2097, max_yaw_rate_rad_s=1.8, wheel_radius_m=kit.TYRE_R),
                  sensors=[dict(name="imu", kind="imu", hz=100), dict(name="lidar", kind="lidar", hz=10, extra=dict(pos=(-0.032, 0, 0.172), range_min=0.1, range_max=8.0))])

    def bind(self, model, data, prefix, rng):
        super().bind(model, data, prefix, rng)
        for motor in self.drive.motors:  # turning, a servo's own gears don't drag at it
            model.dof_frictionloss[model.jnt_dofadr[motor.joint]] = 0.001
