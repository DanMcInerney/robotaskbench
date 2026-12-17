"""RTB's two servo models against real servos on a test bench (`rtb dev validate --kit servos`).

**The recordings: BAM's raw logs** (Duclusaud, Passault, Padois and Ly, "Extended Friction Models for the Physics
Simulation of Servo Actuators", ICRA 2025; https://github.com/Rhoban/bam, Apache-2.0, whose documentation links the
logs at https://huggingface.co/buckets/Gregwar/bam_data; read 29 November 2026). One servo turns a pendulum (a mass on
a rod, hanging down at 0) through a scripted goal, and the host logs, at each exchange, the goal it wrote, whether the
torque is on, and the servo's Present Position and Present Velocity, with the supply's voltage:
- `xl330_raw.zip`: 358 logs of 6 s at about 100 Hz of an XL330-M288 on 7.5 V; four masses (40 to 159 g), three rods
  (0.11 to 0.17 m, 16.36 g), Position P Gain 50 to 300, six goals (two sines, a sine of the time squared, steps, up
  and down, lift and drop: the torque switched off in the air). `load` is its Present PWM over 885: the duty;
- `feetech_sts3215_raw.zip`: 100 logs of 6 s at about 330 Hz of an STS3215 on 7.4 V; no load, or 0.546 and 1.084 kg
  at 0.10 and 0.15 m (no rod's mass is logged: taken as 0, as BAM's own loader does); P 4, 8, 16 and 32; five goals.
  Its `load` is 0 in every entry (the recorder leaves it out), so there is no current or duty to compare.
The bucket states no licence of its own, so no extract of these logs is committed: these rows
are measured only where `rtb dev validate --fetch` has brought the logs.

**RTB's models, as the kits step them.**
- *The XL330* (the Microduck's 15): rtb/kits/xl330.py's `XL330` on a hinge built by its `joint_setup` and
  `actuator_setup`, with a register file (`XL330M288`) as `robotd` leaves it and the log's P gain; each 5 ms step,
  as rtb/robots/microduck/kit.py's `_drive` does: the law's torque from the goal, the angle, the speed and the logged
  supply, then the friction budget into MuJoCo's `frictionloss` and `damping`. Its numbers are BAM's own M6 fit at
  `62bd8ce`, so this is RTB's writing of BAM's law against BAM's logs, not an independent check of the law: the logs
  in the bucket are dated 20 July 2026 and may be the ones that fit was made on, or later ones.
- *The STS3215* (LeKiwi's arm): Menagerie's SO-101 servo class as LeKiwi's kit uses it, unchanged (a position
  actuator of kp 998.22 and kv 2.731 held to 2.94 N m, on a hinge with damping 0.60, friction 0.052 and armature
  0.028, read from the model's `sts3215` class, never copied here), given the goal in whole encoder steps as the kit
  gives it; with the torque off the kit sets the actuator's target to where the joint is, and so does this. The
  kit's servo ignores the P register (rtb/kits/sts3215.py), so RTB answers every P the same; LeRobot writes P 16 to
  an SO-101, so the rows over P 16 are the like-for-like ones, and the rows over every P say what ignoring P costs.
- *The STS3215 under physics calibrated* (LeKiwi's arm when a case says `physics: calibrated`, the rows named `, calibrated`):
  rtb/kits/sts3215_law.py's `Law`, BAM's m1 fit of the servo, on a hinge built by its `joint_setup` and
  `actuator_setup`, given the log's P, goals in whole steps and torque switch. Each prediction window starts with the
  internal target reconstructed from the preceding commands and torque-off encoder readings. Whole trajectories
  instead initialize from a single reading, including through disable/enable transitions. Like the XL330's rows, these check RTB's writing of BAM's law on BAM's logs, not the
  law.

**The bench**, in both: BAM's pendulum (`bam/testbench.py`): the inertia (m + m_rod / 3) L^2 about the pivot and the
weight's torque -(m + m_rod / 2) g L sin q, as one body on one hinge under RTB's gravity. The encoder's 0 is taken as
straight down (BAM fits an offset of 0.015 rad for the XL330 and -0.068 rad for the STS3215: not applied).

**The replay.** A window starts every `STRIDE_S` of a log. The hinge is put at the logged position and speed, then
stepped with the logged goals, torque switch and supply, each held until the next entry; at each horizon its angle
(and the XL330's duty) is compared with the log's, read between its two nearest entries. Held: the angle and the
duty at the window's start.
"""

from __future__ import annotations

import json
import math
import zipfile
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from ..robots.crazyflie.sensing import G
from ..kits import sts3215_law
from ..kits.so101_arm import MID, STEPS_PER_RAD
from ..kits.xl330 import CENTRE, PULSES_PER_RAD, XL330, XL330_M6, actuator_setup, joint_setup
from ..kits.xseries import XL330M288
from ..mujoco.assets import menagerie_spec
from .table import Row, spread

SOURCES = {"xl330": "bam-xl330", "sts3215": "bam-sts3215"}
ARCHIVES = {"xl330": "xl330_raw.zip", "sts3215": "feetech_sts3215_raw.zip"}
HORIZONS_S = (0.05, 0.1, 0.2, 0.5, 1.0, 2.0)
STRIDE_S = 0.5
STEP_S = 0.005  # the Microduck's physics step and the SO-101's own: both kits step their servos every 5 ms
LEROBOT_P = 16  # what LeRobot writes to an SO-101 follower's servos (its `configure`)
ROBOTD_SHUTDOWN = 52  # as `robotd` writes it: the Input Voltage bit out of the mask (rtb/kits/xseries.py)


@dataclass
class Log:
    """One bench log: the pendulum (kg, m), the servo's P gain, and at each exchange the time (s), the servo's angle
    (rad, 0 straight down) and speed (rad/s), the duty where logged, the supply (V), the goal (rad) and the torque
    switch."""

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
    """Every log of one of BAM's archives, by name."""
    with zipfile.ZipFile(archive) as z:
        return [parse(Path(n).stem, z.read(n)) for n in sorted(z.namelist()) if n.endswith(".json")]


def pendulum(log: Log) -> tuple[mujoco.MjSpec, mujoco.MjsJoint]:
    """BAM's bench as one body on one hinge about y, hanging along -z at 0 (the module's text). A log with no load
    gets a body too light to matter (MuJoCo needs one), so only the servo's own armature turns."""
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
    """A logged value at time `t`, between its two nearest entries."""
    return float(np.interp(t, log.t, values))


def starts(log: Log, horizon_s: float) -> list[int]:
    """The entries a window starts at: the first at or after every STRIDE_S, with `horizon_s` of log after it."""
    out, t = [], float(log.t[0])
    while t + horizon_s <= float(log.t[-1]):
        i = int(np.searchsorted(log.t, t))
        if log.t[i] + horizon_s <= log.t[-1] and (not out or i != out[-1]):
            out.append(i)
        t += STRIDE_S
    return out


class Xl330Bench:
    """RTB's XL330 on the bench of one log (the module's text)."""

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
    """Menagerie's SO-101 servo class, as LeKiwi's kit uses it: (the joint's defaults, the actuator's)."""
    default = menagerie_spec("robotstudio_so101", "so101").find_default("sts3215")
    return default.joint, default.actuator


class Sts3215Bench:
    """RTB's STS3215, the SO-101's servo as LeKiwi's kit drives it, on the bench of one log (the module's text)."""

    def __init__(self, log: Log):
        joint_class, actuator_class = _so101_servo()
        spec, joint = pendulum(log)
        joint.armature, joint.damping, joint.frictionloss = (joint_class.armature, joint_class.damping,
                                                             joint_class.frictionloss)
        act = spec.add_actuator(name="servo", target="servo", trntype=mujoco.mjtTrn.mjTRN_JOINT)
        act.gaintype, act.biastype = actuator_class.gaintype, actuator_class.biastype
        act.gainprm, act.biasprm = actuator_class.gainprm, actuator_class.biasprm
        act.forcelimited, act.forcerange = True, actuator_class.forcerange
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)

    def window(self, log: Log, i: int, horizons_s) -> dict[float, tuple[float, float]]:
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        d.qpos[0], d.qvel[0] = log.position[i], log.speed[i]
        t0, j, out = float(log.t[i]), i, {}
        marks = {round(h / STEP_S): h for h in horizons_s}
        for k in range(max(marks)):
            t = t0 + k * STEP_S
            while j + 1 < len(log.t) and log.t[j + 1] <= t:
                j += 1
            # the arm's servos on the body (rtb/kits/so101_arm.py): the goal in whole steps about MID; with the torque
            # off, where the joint is
            steps = MID + round(float(log.goal[j]) * STEPS_PER_RAD)
            d.ctrl[0] = (steps - MID) / STEPS_PER_RAD if log.torque[j] else float(d.qpos[0])
            mujoco.mj_step(m, d)
            if k + 1 in marks:
                out[marks[k + 1]] = (float(d.qpos[0]), math.nan)
        return out


def whole_steps(goal_rad: float) -> float:
    """A goal (rad) as the kit gives it to a servo: in whole encoder steps about MID (rtb/kits/so101_arm.py's
    `Servos.follow`)."""
    return (MID + round(goal_rad * STEPS_PER_RAD) - MID) / STEPS_PER_RAD


class CalibratedSts3215Bench:
    """Physics calibrated's STS3215 (rtb/kits/sts3215_law.py: BAM's m1 fit, as LeKiwi's kit drives it under a case's
    `physics: calibrated`) on the bench of one log: its joint BAM's gearbox, its actuator the law's torque from the log's P,
    goal (in whole steps, as the kit gives it) and torque switch. The internal target follows commands while
    enabled and the shaft during torque-off periods. Only window initial conditions use logged feedback."""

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


CALIBRATED = ", calibrated"  # physics calibrated's rows (a case's `physics: calibrated`): the STS3215 as BAM's law
BENCHES = {"xl330": Xl330Bench, "sts3215": Sts3215Bench}


def measure(motor: str, all_logs: list[Log], set_name: str, horizons_s=HORIZONS_S, progress=None) -> tuple[list[Row], dict]:
    """The rows of one servo model over these logs, and the notes: its position error at the middle horizon by P
    gain and by goal."""
    source = SOURCES[motor]
    groups = {"position": lambda log: True}
    if motor == "sts3215":
        groups = {"position, P 16": lambda log: log.kp == LEROBOT_P, "position, any P": lambda log: True}
    # physics calibrated's rows beside basic's: the same groups, of calibrated's bench (the STS3215's alone: the XL330's law is BAM's
    # already, in basic and calibrated alike)
    calibrated_groups = {q + CALIBRATED: belongs for q, belongs in groups.items()} if motor == "sts3215" else {}
    per = {(q, h): ([], []) for q in (*groups, *calibrated_groups, "duty") for h in horizons_s}
    used = {q: set() for q in (*groups, *calibrated_groups, "duty")}
    mid = horizons_s[len(horizons_s) // 2]
    by_kp, by_kp_calibrated, by_goal = {}, {}, {}
    whole = {}
    for n, log in enumerate(all_logs):
        if progress:
            progress(n, len(all_logs), log.name)
        bench = BENCHES[motor](log)
        bench_calibrated = CalibratedSts3215Bench(log) if calibrated_groups else None
        if bench_calibrated is not None:
            # One open-loop rollout per recording. Never re-anchor to the encoder mid-trajectory.
            times = np.arange(1, 1 + int((log.t[-1] - log.t[0]) / STEP_S)) * STEP_S
            states = bench_calibrated.window(log, 0, times)
            recorded = np.interp(log.t[0] + times, log.t, log.position)
            predicted = np.array([states[t][0] for t in times])
            errors, holds = whole.setdefault(log.mass, ([], []))
            errors.append(float(np.sqrt(np.mean((predicted - recorded)**2))))
            holds.append(float(np.sqrt(np.mean((log.position[0] - recorded)**2))))
        for i in starts(log, max(horizons_s)):
            states = bench.window(log, i, horizons_s)
            states_calibrated = bench_calibrated.window(log, i, horizons_s) if bench_calibrated is not None else {}
            for h in horizons_s:
                t = float(log.t[i]) + h
                a = abs(states[h][0] - at(log, t, log.position))
                b = abs(float(log.position[i]) - at(log, t, log.position))
                for q, belongs in groups.items():
                    if belongs(log):
                        per[(q, h)][0].append(a)
                        per[(q, h)][1].append(b)
                        used[q].add(log.name)
                for q, belongs in calibrated_groups.items():
                    if belongs(log):
                        per[(q, h)][0].append(abs(states_calibrated[h][0] - at(log, t, log.position)))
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
                    if bench_calibrated is not None:
                        by_kp_calibrated.setdefault(log.kp, ([], []))[0].append(abs(states_calibrated[h][0] - at(log, t, log.position)))
                        by_kp_calibrated[log.kp][1].append(b)
    rows = []
    for q in (*groups, *calibrated_groups, "duty"):
        for h in horizons_s:
            a, b = per[(q, h)]
            if a:
                rows.append(Row(set_name, q, h, *spread(a), *spread(b), "rad" if q != "duty" else "of full duty",
                                len(used[q]), len(a), source))
    for mass, (errors, holds) in sorted(whole.items()):
        rows.append(Row(set_name, f"trajectory RMSE, {mass:g} kg, calibrated", None, *spread(errors), *spread(holds),
                        "rad", len(errors), len(errors), source))
    brief = lambda d: {str(k): {"rtb": round(float(np.median(v[0])), 5), "held": round(float(np.median(v[1])), 5),  # noqa: E731
                                "windows": len(v[0])} for k, v in sorted(d.items(), key=lambda kv: str(kv[0]))}
    return rows, {"logs": len(all_logs), f"position_rad_at_{mid:g}s_by_p_gain": brief(by_kp),
                  **({f"position_rad_at_{mid:g}s_by_p_gain_calibrated": brief(by_kp_calibrated)} if by_kp_calibrated else {}),
                  f"position_rad_at_{mid:g}s_by_goal": brief(by_goal)}
