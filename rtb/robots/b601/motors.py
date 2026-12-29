"""The B601-DM's motors as the plant drives them: each Damiao motor's newest command as its MuJoCo actuator's law for a
step, in its output's rad and N m. MuJoCo integrates the speed's term implicitly, which keeps the damping stable.

Damiao's modes (register 10, CTRL_MODE), as motorbridge sends them:
- MIT `(p, v, kp, kd, t)`: kp (p - angle) + kd (v - speed) + t. LeRobot's for the joints
- POS_VEL `(p, v)`: the motor's own loop on a goal that moves to p at v at the most. LeRobot's `control_mode=POS_VEL`
- VEL `(v)`: that loop on a goal that moves at v, kept near the motor so that a stalled one doesn't wind up
- FORCE_POS `(p, v, limit)`: POS_VEL with its torque limited to `limit`. LeRobot's for the gripper

The own loop's gains (`OWN`) are estimates. It starts again at each `epoch`, an enable or a change of mode."""

from __future__ import annotations

from dataclasses import dataclass

from rtb.kits.damiao import FORCE_POS, MIT, POS_VEL, VEL, Command

from .body import GRIP_KI, GRIP_KP, GRIP_KV, GRIP_RAD_PER_M, GRIPPER, JOINTS, KD, KP, MOTORS, PEAK_NM

# With the integral the joint's polynomial is J s³ + kd s² + kp s + kp ki, so even a single inertia J needs ki < kd / J.
# Tuned for the arm at full reach, where the fingers' faster integral would make it oscillate
JOINT_KI = 1.5  # 1/s
# stiffness (N m/rad), damping (N m s/rad) and integral rate (1/s) at each motor's output
OWN = {**{n: (KP[n], KD[n], JOINT_KI) for n in JOINTS},
       GRIPPER: (GRIP_KP / GRIP_RAD_PER_M ** 2, GRIP_KV / GRIP_RAD_PER_M ** 2, GRIP_KI)}


@dataclass(frozen=True)
class Torque:
    """A torque of gain x ctrl + b0 + b1 x angle + b2 x speed, limited to `limit` either way."""

    gain: float
    b0: float
    b1: float
    b2: float
    ctrl: float
    limit: float


OFF = Torque(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


@dataclass(frozen=True)
class Own:
    """The motor's own loop: its goal (rad) and its integral (rad of goal)."""

    epoch: int
    goal: float
    i: float


class Law:
    """`own` is None while the motor runs no loop of its own (disabled, or in MIT)."""

    def __init__(self, name: str):
        self.name = name
        self.peak = PEAK_NM[MOTORS[name]]
        self.kp, self.kd, self.ki = OWN[name]
        self.own: Own | None = None

    def torque(self, cmd: Command, angle: float, speed: float, dt: float, supply: float = 1.0) -> Torque:
        """For the step to come. `supply` derates the peak linearly, a conservative estimate."""
        if not cmd.enabled:
            self.own = None
            return OFF
        peak = self.peak * supply
        if cmd.mode == MIT:
            self.own = None
            p, v, kp, kd, t = cmd.mit
            return Torque(kp, kd * v + t, -kp, -kd, p, peak)
        if cmd.mode not in (POS_VEL, VEL, FORCE_POS):
            raise ValueError(f"{self.name}: no mode {cmd.mode}")  # the devices side takes no other (damiao.py)
        own = self.own if self.own is not None and self.own.epoch == cmd.epoch else Own(cmd.epoch, angle, 0.0)
        limit = min(peak, cmd.force_pos[2]) if cmd.mode == FORCE_POS else peak
        reach = limit / self.kp  # how far from the angle a goal makes the whole limit
        if cmd.mode == VEL:
            goal_speed = cmd.vel
            goal = angle + min(reach, max(-reach, own.goal + goal_speed * dt - angle))
        else:
            p, v = cmd.pos_vel if cmd.mode == POS_VEL else cmd.force_pos[:2]
            step = abs(v) * dt
            move = min(step, max(-step, p - own.goal))
            goal, goal_speed = own.goal + move, move / dt
        i = min(reach, max(-reach, own.i + self.ki * (goal - angle) * dt))
        self.own = Own(cmd.epoch, goal, i)
        return Torque(self.kp, self.kd * goal_speed + self.kp * i, -self.kp, -self.kd, goal, limit)
