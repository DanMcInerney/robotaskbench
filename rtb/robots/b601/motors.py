"""The reBot B601-DM's motors as the plant drives them: each Damiao motor's newest
command, as the bus left it in the motor's register file (rtb/kits/damiao.py's `Command`), made its MuJoCo actuator's
torque before each physics step (`Law.torque`), and the motor's angle, speed and torque written back for its feedback
(rtb/robots/b601/kit.py's `sense`).

**One law for the seven,** in each motor's own units: the angle on its output (rad) and the torque there (N m). A
joint's actuator is its joint's; the gripper's is the pinion's, its gear -GRIP_RAD_PER_M on the left finger's slide
(rtb/robots/b601/body.py), so its length is the pinion's angle and its force the pinion's torque. Each actuator is
MuJoCo's affine one, gain x ctrl + b0 + b1 x angle + b2 x speed, limited to `limit` either way: the law sets all six
each step (`Torque`), and MuJoCo integrates the speed's term implicitly (implicitfast), so a motor's damping is as
stable as a joint's own.

**The modes,** Damiao's (register 10, CTRL_MODE), as motorbridge's protocol sends them:
- **disabled**, whatever the mode: no torque, and the motor's own loop forgets its goal;
- **MIT** `(p, v, kp, kd, t)`: kp (p - angle) + kd (v - speed) + t, the frame's own law, up to the motor's peak torque
  (rtb/robots/b601/body.py's `PEAK_NM`): what LeRobot's follower sends each joint;
- **POS_VEL** `(p, v)`: the motor's own position loop, on a goal that moves to p at v at the most, up to the peak: what
  LeRobot's follower sends with `control_mode=POS_VEL`;
- **VEL** `(v)`: the same loop on a goal that moves at v from where the motor is, kept within what makes the peak of
  where the motor is, so a motor held still doesn't wind up: a speed loop;
- **FORCE_POS** `(p, v, limit)`: POS_VEL's loop with its torque limited to `limit`, the frame's share of the motor's
  torque mapping: what LeRobot's follower sends the gripper, whose squeeze is that limit.
The motor's own loop applies stiffness and damping to the moving goal and integrates the position error to hold a
load, up to the torque limit. Its gains (`OWN`) are RTB estimates. The joints use LeRobot's DM profile for stiffness
and damping. The MIT frame's cap on damping applies only to gains sent in that frame. The gripper has its own tuning
in the pinion's units. The loop starts again from the current angle on enable or a mode change. The command's `epoch`
records those transitions even between two steps.

Nothing here touches MuJoCo: the kit applies what `torque` returns, and the tests drive a law on its own.
"""

from __future__ import annotations

from dataclasses import dataclass

from rtb.kits.damiao import FORCE_POS, MIT, POS_VEL, VEL, Command

from .body import GRIP_KI, GRIP_KP, GRIP_KV, GRIP_RAD_PER_M, GRIPPER, JOINTS, KD, KP, MOTORS, PEAK_NM

# Integrating position error at rate ki adds kp * ki to the constant term of the joint's characteristic
# polynomial J s³ + kd s² + kp s + kp ki. Even a single inertia J needs ki < kd / J. Tune for the coupled
# arm at full reach, where the fingers' fast integral would drive a sustained oscillation.
JOINT_KI = 1.5  # 1/s
# Stiffness (N m/rad), damping (N m s/rad) and integral rate (1/s) at each motor's output.
OWN = {**{n: (KP[n], KD[n], JOINT_KI) for n in JOINTS},
       GRIPPER: (GRIP_KP / GRIP_RAD_PER_M ** 2, GRIP_KV / GRIP_RAD_PER_M ** 2, GRIP_KI)}


@dataclass(frozen=True)
class Torque:
    """An actuator's law for one step: a torque of gain x ctrl + b0 + b1 x angle + b2 x speed, limited to `limit` either
    way (the module's text)."""

    gain: float
    b0: float
    b1: float
    b2: float
    ctrl: float
    limit: float


OFF = Torque(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


@dataclass(frozen=True)
class Own:
    """The motor's own loop, for the one epoch it runs in (damiao.py's `Command`): its goal (rad) and its integral (rad
    of goal)."""

    epoch: int
    goal: float
    i: float


class Law:
    """One motor's law (the module's text), with its own loop's state: `own` is None while the motor runs none (disabled,
    or in MIT)."""

    def __init__(self, name: str):
        self.name = name
        self.peak = PEAK_NM[MOTORS[name]]
        self.kp, self.kd, self.ki = OWN[name]
        self.own: Own | None = None

    def torque(self, cmd: Command, angle: float, speed: float, dt: float, supply: float = 1.0) -> Torque:
        """The actuator's law for the step to come: the motor's command `cmd`, at `angle` and `speed` now."""
        if not cmd.enabled:
            self.own = None
            return OFF
        # Conservative linear derating estimate. A smaller commanded torque cap remains absolute.
        peak = self.peak * supply
        if cmd.mode == MIT:
            self.own = None
            p, v, kp, kd, t = cmd.mit
            return Torque(kp, kd * v + t, -kp, -kd, p, peak)
        if cmd.mode not in (POS_VEL, VEL, FORCE_POS):
            raise ValueError(f"{self.name}: no mode {cmd.mode}")  # the devices side takes no other (damiao.py)
        own = self.own if self.own is not None and self.own.epoch == cmd.epoch else Own(cmd.epoch, angle, 0.0)
        limit = min(peak, cmd.force_pos[2]) if cmd.mode == FORCE_POS else peak
        reach = limit / self.kp  # the goal's distance from the angle that makes the whole limit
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
