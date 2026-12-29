"""RTB's two servo models against real servos on a test bench (`rtb dev validate --kit servos`).

**The recordings** are BAM's raw logs (Duclusaud, Passault, Padois and Ly, "Extended Friction Models for the Physics
Simulation of Servo Actuators", ICRA 2025; https://github.com/Rhoban/bam). One servo swings a pendulum (a mass on a rod,
hanging down at 0) through a scripted goal for 6 s: an XL330-M288 on 7.5 V, whose `load` is its Present PWM over 885
(the duty), or an STS3215 on 7.4 V, whose `load` is always 0. The STS3215's logs give no rod's mass: taken as 0, as
BAM's own loader does.

**The models** are BAM's own fits, stepped every 5 ms as the kits do: the XL330's M6 at `62bd8ce` (rtb/kits/xl330.py)
and the STS3215's m1 (rtb/kits/sts3215_law.py). So this checks RTB's writing of BAM's laws, not the laws: the logs may
be the ones they were fitted to.

**The bench** is BAM's (`bam/testbench.py`): inertia (m + m_rod / 3) L^2 about the pivot and torque -(m + m_rod / 2) g L
sin q. The encoder's 0 is taken as straight down: BAM's fitted offsets (0.015 and -0.068 rad) are not applied.

**The replay.** A window starts every `STRIDE_S` at the logged angle and speed, and steps with the logged goals, torque
switch and supply. The STS3215 is also run over each whole log from its first reading alone."""

from __future__ import annotations

import json
import math
import zipfile
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from ..kits import sts3215_law
from ..kits.so101_arm import MID, STEPS_PER_RAD
from ..kits.xl330 import CENTRE, PULSES_PER_RAD, XL330, XL330_M6, actuator_setup, joint_setup
from ..kits.xseries import XL330M288
from ..mujoco.assets import menagerie_spec
from .table import Row, spread

SOURCES = {"xl330": "bam-xl330", "sts3215": "bam-sts3215"}
G = 9.81
HORIZONS_S = (0.05, 0.1, 0.2, 0.5, 1.0, 2.0)
STRIDE_S = 0.5
STEP_S = 0.005  # the Microduck's physics step and the SO-101's own
LEROBOT_P = 16  # what LeRobot writes to an SO-101 follower's servos (its `configure`)
ROBOTD_SHUTDOWN = 52  # as `robotd` writes it: the Input Voltage bit out of the mask (rtb/kits/xseries.py)


@dataclass
class Log:
    """The pendulum (kg, m), the P gain, and at each exchange the time (s), angle (rad), speed (rad/s), duty where
    logged, supply (V), goal (rad) and torque switch."""

    name: str
    motor: str
    mass: float
    rod_mass: float
    length: float
    kp: int
    trajectory: str
    t: np.ndarray
    position: np.ndarray
    speed: np.ndarray
    duty: np.ndarray
    volts: np.ndarray
    goal: np.ndarray
    torque: np.ndarray


def parse(name: str, body: bytes) -> Log:
    d = json.loads(body)
    e = d["entries"]
    col = lambda key: np.array([x[key] for x in e], float)  # noqa: E731
    return Log(name, d["motor"], float(d["mass"]), float(d.get("arm_mass", d.get("arm-mass", 0.0))),
               float(d["length"]), int(d["kp"]), d["trajectory"], col("timestamp"), col("position"), col("speed"),
               col("load"), col("input_volts"), col("goal_position"), np.array([bool(x["torque_enable"]) for x in e]))


def logs(archive: Path) -> list[Log]:
    with zipfile.ZipFile(archive) as z:
        return [parse(Path(n).stem, z.read(n)) for n in sorted(z.namelist()) if n.endswith(".json")]


def pendulum(log: Log) -> tuple[mujoco.MjSpec, mujoco.MjsJoint]:
    """One body on a hinge about y, hanging along -z at 0. MuJoCo needs a mass, so with no load it is too light to
    matter."""
    spec = mujoco.MjSpec()
    spec.option.timestep = STEP_S
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.gravity = [0.0, 0.0, -G]
    m, L = log.mass + log.rod_mass, log.length
    about_pivot = (log.mass + log.rod_mass / 3.0) * L * L
    body = spec.worldbody.add_body(name="arm")
    if m > 0.0 and L > 0.0:
        c = (log.mass + log.rod_mass / 2.0) * L / m  # the centre of mass below the pivot
        own = max(about_pivot - m * c * c, 1e-9)
        body.mass, body.ipos, body.inertia = m, [0.0, 0.0, -c], [own, own, 1e-9]
    else:
        body.mass, body.ipos, body.inertia = 1e-6, [0.0, 0.0, 0.0], [1e-9, 1e-9, 1e-9]
    body.explicitinertial = True
    joint = body.add_joint(name="servo", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0.0, 1.0, 0.0])
    return spec, joint


def at(log: Log, t: float, values: np.ndarray) -> float:
    return float(np.interp(t, log.t, values))


def starts(log: Log, horizon_s: float) -> list[int]:
    """The entries a window starts at: the first after every STRIDE_S with `horizon_s` of log left."""
    out, t = [], float(log.t[0])
    while t + horizon_s <= float(log.t[-1]):
        i = int(np.searchsorted(log.t, t))
        if log.t[i] + horizon_s <= log.t[-1] and (not out or i != out[-1]):
            out.append(i)
        t += STRIDE_S
    return out


class Xl330Bench:
    def __init__(self, log: Log):
        spec, joint = pendulum(log)
        joint_setup(joint)
        actuator_setup(spec.add_actuator(name="servo", target="servo", trntype=mujoco.mjtTrn.mjTRN_JOINT))
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.servo = XL330M288(1, SHUTDOWN=ROBOTD_SHUTDOWN)
        self.servo.set("POSITION_P_GAIN", log.kp)
        self.servo.set("POSITION_D_GAIN", 0)
        self.law = XL330()

    def window(self, log: Log, i: int, horizons_s) -> dict[float, tuple[float, float]]:
        from ..robots.microduck.kit import friction_forces

        m, d, servo, law = self.model, self.data, self.servo, self.law
        mujoco.mj_resetData(m, d)
        d.qpos[0], d.qvel[0] = log.position[i], log.speed[i]
        mujoco.mj_forward(m, d)
        t0, j, out = float(log.t[i]), i, {}
        marks = {round(h / STEP_S): h for h in horizons_s}
        for k in range(max(marks)):
            t = t0 + k * STEP_S
            while j + 1 < len(log.t) and log.t[j + 1] <= t:
                j += 1
            servo.set("TORQUE_ENABLE", int(log.torque[j]))
            servo.set("GOAL_POSITION", CENTRE + round(float(log.goal[j]) * PULSES_PER_RAD))
            omega = float(d.qvel[0])
            d.ctrl[0] = law.torque(servo, float(d.qpos[0]), omega, float(log.volts[j]))
            external = -d.qfrc_bias[0] + d.qfrc_constraint[0] - friction_forces(m, d)[0]
            m.dof_frictionloss[0] = law.friction(float(d.qfrc_actuator[0]), float(external), omega)
            m.dof_damping[0] = XL330_M6.friction_viscous
            mujoco.mj_step(m, d)
            if k + 1 in marks:
                out[marks[k + 1]] = (float(d.qpos[0]), law.duty)
        return out


def _so101_servo():
    default = menagerie_spec("robotstudio_so101", "so101").find_default("sts3215")
    return default.joint, default.actuator


def whole_steps(goal_rad: float) -> float:
    """A goal (rad) in whole encoder steps about MID, as the kit gives it to a servo (rtb/kits/so101_arm.py)."""
    return (MID + round(goal_rad * STEPS_PER_RAD) - MID) / STEPS_PER_RAD


class Sts3215Bench:
    """The law's internal target follows the commands while torque is on and the shaft while it is off; the logged angle
    only sets where a window starts."""

    def __init__(self, log: Log):
        spec, joint = pendulum(log)
        sts3215_law.joint_setup(joint)
        sts3215_law.actuator_setup(spec.add_actuator(name="servo", target="servo", trntype=mujoco.mjtTrn.mjTRN_JOINT))
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        law, j, self.targets = sts3215_law.Law(float(log.position[0])), 0, []
        for k in range(int((float(log.t[-1]) - float(log.t[0])) / STEP_S) + 1):
            while j + 1 < len(log.t) and log.t[j + 1] <= float(log.t[0]) + k * STEP_S:
                j += 1
            self.targets.append(law.target)
            law.torque(whole_steps(float(log.goal[j])), float(log.position[j]), float(log.speed[j]), log.kp,
                       bool(log.torque[j]), STEP_S, volts=float(log.volts[j]))

    def window(self, log: Log, i: int, horizons_s) -> dict[float, tuple[float, float]]:
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        d.qpos[0], d.qvel[0] = log.position[i], log.speed[i]
        start = min(round((float(log.t[i]) - float(log.t[0])) / STEP_S), len(self.targets) - 1)
        law = sts3215_law.Law(self.targets[start])
        t0, j, out = float(log.t[i]), i, {}
        marks = {round(h / STEP_S): h for h in horizons_s}
        for k in range(max(marks)):
            t = t0 + k * STEP_S
            while j + 1 < len(log.t) and log.t[j + 1] <= t:
                j += 1
            d.ctrl[0] = law.torque(whole_steps(float(log.goal[j])), float(d.qpos[0]), float(d.qvel[0]), log.kp,
                                   bool(log.torque[j]), STEP_S, volts=float(log.volts[j]))
            mujoco.mj_step(m, d)
            if k + 1 in marks:
                out[marks[k + 1]] = (float(d.qpos[0]), math.nan)
        return out


BENCHES = {"xl330": Xl330Bench, "sts3215": Sts3215Bench}


def measure(motor: str, all_logs: list[Log], set_name: str, horizons_s=HORIZONS_S, progress=None) -> tuple[list[Row], dict]:
    """One servo model's rows over these logs, and the notes: its error at the middle horizon by P gain and by goal."""
    source = SOURCES[motor]
    groups = {"position": lambda log: True}
    if motor == "sts3215":
        groups = {"position, P 16": lambda log: log.kp == LEROBOT_P, "position, any P": lambda log: True}
    per = {(q, h): ([], []) for q in (*groups, "duty") for h in horizons_s}
    used = {q: set() for q in (*groups, "duty")}
    mid = horizons_s[len(horizons_s) // 2]
    by_kp, by_goal = {}, {}
    whole = {}
    for n, log in enumerate(all_logs):
        if progress:
            progress(n, len(all_logs), log.name)
        bench = BENCHES[motor](log)
        if motor == "sts3215":
            # One open-loop rollout a recording, never put back on the encoder on the way.
            times = np.arange(1, 1 + int((log.t[-1] - log.t[0]) / STEP_S)) * STEP_S
            states = bench.window(log, 0, times)
            recorded = np.interp(log.t[0] + times, log.t, log.position)
            predicted = np.array([states[t][0] for t in times])
            errors, holds = whole.setdefault(log.mass, ([], []))
            errors.append(float(np.sqrt(np.mean((predicted - recorded)**2))))
            holds.append(float(np.sqrt(np.mean((log.position[0] - recorded)**2))))
        for i in starts(log, max(horizons_s)):
            states = bench.window(log, i, horizons_s)
            for h in horizons_s:
                t = float(log.t[i]) + h
                a = abs(states[h][0] - at(log, t, log.position))
                b = abs(float(log.position[i]) - at(log, t, log.position))
                for q, belongs in groups.items():
                    if belongs(log):
                        per[(q, h)][0].append(a)
                        per[(q, h)][1].append(b)
                        used[q].add(log.name)
                if motor == "xl330":
                    per[("duty", h)][0].append(abs(states[h][1] - at(log, t, log.duty)))
                    per[("duty", h)][1].append(abs(float(log.duty[i]) - at(log, t, log.duty)))
                    used["duty"].add(log.name)
                if h == mid:
                    by_kp.setdefault(log.kp, ([], []))[0].append(a)
                    by_kp[log.kp][1].append(b)
                    by_goal.setdefault(log.trajectory, ([], []))[0].append(a)
                    by_goal[log.trajectory][1].append(b)
    rows = []
    for q in (*groups, "duty"):
        for h in horizons_s:
            a, b = per[(q, h)]
            if a:
                rows.append(Row(set_name, q, h, *spread(a), *spread(b), "rad" if q != "duty" else "of full duty",
                                len(used[q]), len(a), source))
    for mass, (errors, holds) in sorted(whole.items()):
        rows.append(Row(set_name, f"trajectory RMSE, {mass:g} kg", None, *spread(errors), *spread(holds),
                        "rad", len(errors), len(errors), source))
    brief = lambda d: {str(k): {"rtb": round(float(np.median(v[0])), 5), "held": round(float(np.median(v[1])), 5),  # noqa: E731
                                "windows": len(v[0])} for k, v in sorted(d.items(), key=lambda kv: str(kv[0]))}
    return rows, {"logs": len(all_logs), f"position_rad_at_{mid:g}s_by_p_gain": brief(by_kp),
                  f"position_rad_at_{mid:g}s_by_goal": brief(by_goal)}
