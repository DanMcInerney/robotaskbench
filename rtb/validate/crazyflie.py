"""The Crazyflie's plant against real flights (`rtb dev validate --kit crazyflie`; the package's text says what a row is).

**The recordings: NanoBench** (Ullah and Baca, arXiv 2603.09908, 2026; https://github.com/syediu/nanobench at
`934a1ab`, BSD-3-Clause; read 29 November 2026). One Crazyflie 2.1 (`CF_01` in every flight's metadata) with three
markers and the wireless-charging deck, 40.85 g (its README), firmware 2025.12.1, flown under a 12-camera Vicon on
the firmware's PID and Mellinger controllers on 2, 4 and 5 March 2026. One CSV a flight on Vicon's 100 Hz time base:
Vicon's position, quaternion, velocity (a difference of the position) and body rates (the quaternions differentiated
through a Savitzky-Golay filter), and, from the drone's own log, the four motors' PWM (`motor.m1`..`m4`, 0 to 65535)
and the battery's voltage (`pm.vbat`, 10 Hz). What the files hold differs from what the source says of them:
- the README says 172 flights; the commit holds 107 CSVs under `datasets/dataset/`, of which 87 are distinct (20 are
  byte for byte another repetition's file), and 2 of those never leave the floor. Flights are taken once, by content;
- the PWM and the voltage are not held between the log's samples, as the README has it, but interpolated in a straight
  line onto Vicon's times, and extrapolated in a straight line past the log's last sample where the radio link ended
  before the recording did (9 of the 87 flights; the line leaves 0..65535 and a cell's voltages). So a sample is used only
  where its PWM is within 0..65535, its voltage within `VBAT_OK`, and it is not in a run of `LINE_RUN` samples or more
  whose four PWMs each lie on one straight line (a stretch with no log sample under it);
- Vicon's rows skip a sample here and there (up to 40 ms): a break of up to `FILL_S` is filled in a straight line, a
  longer one ends the windows around it.

**What `motor.mN` is** (measured, not assumed): the firmware's log group `motor` is `motor_ratios[]` in `motors.c`
(read on Bitcraze's master on 29 November 2026, not at the 2025.12.1 tag the flights name), the duty the timer is
given, after the firmware's battery compensation. The hover flights confirm it:
the logged PWM rises from 53,200 to 58,900 as the battery falls from 3.60 to 3.30 V, where a thrust command would
stay level. So the duty times the logged voltage is the motor's voltage, which is exactly what the plant's `Motors`
takes.

**The replay.** The plant's own body (`crazyflie.plant.crazyflie_spec`, Menagerie's options as the kit's worlds step it)
at the recorded drone's mass, its inertia scaled with the mass as `crazyflie_spec` scales Menagerie's, stepped every 1
ms as the kit steps it, with no floor: the recorded drone stays above `AIRBORNE_M` throughout a window, so a floor could
only stop a replay that had already fallen, which lying still would then count as close to a drone that is moving (it
did, until 29 November: at 2 s the fallen replays' velocity and body rate came out under the held state's). A window
starts every `STRIDE_S` of a flight where the drone is in the air (above `AIRBORNE_M`) and every sample is usable from
`WARM_S` before the start to the longest horizon after it. The body is put at the recorded position, attitude, velocity
and body rates; the plant's `Motors` are first run alone over the `WARM_S` of PWM and voltage before the start (their
thrust is a state nobody recorded: seven of their time constants); then the recorded PWM and voltage drive the motors
and the motors the body, open loop, each sample held for its 10 ms. At each horizon the body is compared with the
recording: position (the distance, m), velocity (the difference's size, m/s), attitude (the angle of the rotation
between them, degrees) and body rate (the difference's size, rad/s). The baseline is the state at the window's start,
held. A row is the median over the windows, with the 90th percentile beside it.

**Two families of rows.** Open loop, a quadrotor tumbles on any torque its controller was holding against, and a
real unit always has one: its centre of mass is not at its rotors' centre and its four motors are not equal. The
recorded drone's controller holds a mean torque of 0.3 to 1.1 mN m by the plant's own rotors (the flights' mean PWMs
differ by up to 15 % between motors), which turns the plant's body, balanced to the micrometre, a quarter turn in
0.35 s. So:
- *position*, *velocity*, *attitude*, *body rate*: the plant as it is. These say what replaying a real unit's PWM
  into RTB does, and they are dominated by that tumble;
- the same four with *, balanced*: the recorded unit's balance taken off first. Over a flight's usable airborne
  samples the real drone's mean angular acceleration is nothing, so the mean torque the plant's rotors make of its
  PWM is the unit's imbalance; it is given to the replay as three lever arms (m: the mean torque over the mean
  thrust, per axis), and each step's rotor torque is reduced by the arms times that step's thrust. Three numbers a
  flight, taken from that flight's own PWM, describing the unit and not the model; nothing of the plant is fitted.
  These rows say how the plant's thrust, lag, inertia and drag carry a real flight forward.

**Physics calibrated's rows** (`, calibrated`; a case's `physics: calibrated`, rtb/robots/crazyflie/plant.py's text): the balanced family again
with calibrated's rotor drag and ground effect on the body each step, from the replay's own state, as the kit puts them there
(`, balanced, calibrated`); and the drag force again with calibrated's rotor drag beside the fluid force (`drag force, calibrated`). calibrated's drawn
imbalance is not replayed: the recorded unit's own is in its PWM, and the balanced family takes it off. The rotor drag's
size is these flights' own straight fit, so its rows say how well a force linear in the speed carries them.

**The direct rows** need no replay of the body:
- *thrust in hover*: over the samples of a hover flight (`HOVER`) where the drone is level, slow and not accelerating
  (`STEADY`), the plant's four thrusts from the recorded PWM and voltage, summed, against the weight; the row is the
  median of |thrust - weight| / weight. Held: the weight itself, so 0.
- *thrust in flight*: over every usable airborne sample, the plant's thrust against the force along the body's z
  axis the motion needs, m (a + g) . z, with the acceleration a second difference of Vicon's position over `ACC_SPAN`
  samples each side; the row is the median of the difference as a share of the weight. Held: the weight (a hover's
  thrust at every sample).
- *drag force*: the force across the body's z axis the recorded motion shows, m (a + g) in the body's x and y less
  the flight's mean of it (a tilt between Vicon's object and the thrust's axis reads as a constant force), every
  `DRAG_EVERY` samples; against the plant's own force on the body at the recorded velocity and attitude (MuJoCo's
  fluid force on the body's inertia box at Menagerie's air density). Held: no force at all.
- *battery voltage*, at `BATTERY_HORIZONS_S`: the plant's `Battery` started at the charge whose loaded voltage is the
  recorded one (under the plant's thrust at the window's start), then drained by the plant's thrust from the
  recorded PWM and voltage; its voltage against the recorded voltage. A window every `BATTERY_STRIDE_S`, in the air
  throughout. Held: the voltage at the window's start. The recorded cell is the 2.1's, its age unknown.
- *balance, roll and pitch* and *balance, yaw*: the size of each flight's imbalance by the plant's rotors, as a share
  of the most torque those rotors can make about that axis at hover thrust (`authority`); the plant's own imbalance
  is nothing, so "RTB" is the recorded unit's figure and "held" 0: the row is how far a real unit is from the
  plant's perfect one, and no error of a replay.

**What this does not show**: the recorded drone is a 2.1 with a charging deck
and markers, not RTB's 2.1+ with its three decks, and which propellers it flew is not recorded; so a thrust
difference is the plant's curve and the recorded drone's propellers together. It is one unit. Nothing here is fitted
to the data, and the plant is not changed by it.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from ..robots.crazyflie.plant import (ARM, DT, I_ELECTRONICS, POWER_K, R_INTERNAL, ROTORS, THRUST2TORQUE, Battery,
                                      Motors, crazyflie_spec, ground_factor, rotor_drag)
from ..robots.crazyflie.sensing import G
from .table import Row, spread

SOURCE = "nanobench"
RECORDED_MASS = 0.04085  # kg: "a measured 40.85 g" (NanoBench's README): the airframe, markers and charging deck
SAMPLE_S = 0.01  # Vicon's time base
HORIZONS_S = (0.1, 0.2, 0.5, 1.0, 2.0)
STRIDE_S = 1.0  # a window starts this often
WARM_S = 0.5  # the motors alone before a window: 7 of the plant's 0.072 s
AIRBORNE_M = 0.3  # a window's drone stays above this in the recording, so the floor is not what is compared
PWM_FULL = 65535.0
VBAT_OK = (2.8, 4.3)  # V: one LiPo cell under load, empty to full; outside it the logged voltage is no battery's
LINE_RUN = 10  # samples: 100 ms of PWM on one straight line is the source's interpolation over no log sample
FILL_S = 0.04  # a break in Vicon's rows up to this long is filled in a straight line
HOVER = "C4_battery_drain"  # the hover flights' names begin so
# a steady sample of a hover: tilted under 3 degrees, slower than 5 cm/s, accelerating under 0.3 m/s^2
STEADY = dict(tilt=math.radians(3.0), speed=0.05, acc=0.3)
ACC_SPAN = 5  # samples each side for the acceleration from Vicon's position: 50 ms
DRAG_EVERY = 10  # samples between two readings of the drag force: their accelerations share no position sample
BATTERY_HORIZONS_S = (5.0, 10.0, 20.0)
BATTERY_STRIDE_S = 5.0
COLUMNS = ("t", "px", "py", "pz", "qw", "qx", "qy", "qz", "vx", "vy", "vz", "wx_vicon", "wy_vicon", "wz_vicon",
           "motor_motor_m1", "motor_motor_m2", "motor_motor_m3", "motor_motor_m4", "pwr_pm_vbat")
EXTRACT_ROWS = 460  # a committed stretch's rows: three windows, each WARM_S before and the longest horizon after
# the committed extract: (flight, its first row), each stretch in the air for its three windows: the one nearest the
# middle of the flight
EXTRACT = (("B3_figure8_fast_rep1", 1340), ("B5_helix_fast_rep1", 2110), ("C4_battery_drain_rep2", 4560))
_X, _Y, _TURN = (np.array([r[i] for r in ROTORS]) for i in range(3))


@dataclass
class Flight:
    """One recorded flight on a 100 Hz time base with no sample missing: `t` from its first sample (s), Vicon's
    position (m, world), quaternion (w, x, y, z: body to world), velocity (m/s, world) and body rates (rad/s, body),
    the motors' duty (0 to 1) and the battery's loaded voltage (V); `ok`: the samples that can be used (the module's
    text); `sha`: its file's sha256; `out_of_range`: the samples whose PWM or voltage no motor or battery gives (the
    source's straight line past the log's end)."""

    name: str
    t: np.ndarray
    pos: np.ndarray
    quat: np.ndarray
    vel: np.ndarray
    omega: np.ndarray
    duty: np.ndarray
    vbat: np.ndarray
    ok: np.ndarray
    sha: str
    out_of_range: int = 0

    def __len__(self) -> int:
        return len(self.t)

    @property
    def airborne(self) -> np.ndarray:
        return self.ok & (self.pos[:, 2] > AIRBORNE_M)


def _on_a_line(pwm: np.ndarray) -> np.ndarray:
    """The samples inside a run of LINE_RUN or more over which each motor's PWM lies on one straight line."""
    n = len(pwm)
    out = np.zeros(n, bool)
    if n < 3:
        return out
    flat = np.zeros(n, bool)
    flat[1:-1] = (np.abs(pwm[2:] - 2.0 * pwm[1:-1] + pwm[:-2]) < 1e-4).all(axis=1)
    edges = np.flatnonzero(np.diff(np.concatenate(([0], flat.view(np.int8), [0]))))
    for a, b in zip(edges[::2], edges[1::2]):
        if b - a + 2 >= LINE_RUN:
            out[max(0, a - 1):b + 1] = True
    return out


def load(path: Path) -> Flight:
    """A flight from a NanoBench CSV (or a committed extract of one: the same columns, a stretch of its rows), on a
    time base with no sample missing (breaks up to FILL_S filled in a straight line, longer ones marked unusable)."""
    raw = Path(path).read_bytes()
    header = raw[:raw.index(b"\n")].decode().strip().split(",")
    missing = [c for c in COLUMNS if c not in header]
    if missing:
        raise ValueError(f"{path} is not a NanoBench flight: it has no column {', '.join(missing)}")
    a = np.loadtxt(path, delimiter=",", skiprows=1, usecols=[header.index(c) for c in COLUMNS], ndmin=2)
    t = a[:, 0] - a[0, 0]
    k = np.rint(t / SAMPLE_S).astype(int)  # each row's place on the 100 Hz base
    n = int(k[-1]) + 1
    grid = np.arange(n) * SAMPLE_S
    full = np.column_stack([np.interp(grid, t, a[:, c]) for c in range(1, a.shape[1])])
    ok = np.ones(n, bool)
    for i0, i1 in zip(k[:-1], k[1:]):  # a break longer than FILL_S: nothing between its ends is usable
        if (i1 - i0) * SAMPLE_S > FILL_S + 1e-9:
            ok[i0 + 1:i1] = False
    pwm, vbat = full[:, 13:17], full[:, 17]
    in_range = ((pwm >= 0.0) & (pwm <= PWM_FULL)).all(axis=1) & (vbat >= VBAT_OK[0]) & (vbat <= VBAT_OK[1])
    ok &= in_range
    ok &= ~_on_a_line(pwm) | (pwm >= PWM_FULL).all(axis=1)  # four motors held at full duty are no interpolation
    quat = full[:, 3:7] / np.linalg.norm(full[:, 3:7], axis=1, keepdims=True)
    return Flight(Path(path).stem, grid, full[:, 0:3], quat, full[:, 7:10], full[:, 10:13],
                  np.clip(pwm, 0.0, PWM_FULL) / PWM_FULL, np.clip(vbat, *VBAT_OK), ok, hashlib.sha256(raw).hexdigest(),
                  int((~in_range).sum()))


def flights(folder: Path) -> list[Path]:
    """The flights' CSVs in a folder, by name, each content once (the source repeats 20 files under other names)."""
    seen, out = set(), []
    for p in sorted(Path(folder).glob("*.csv")):
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        if sha not in seen:
            seen.add(sha)
            out.append(p)
    return out


def cut(path: Path, first: int, rows: int = EXTRACT_ROWS) -> str:
    """A stretch of a NanoBench flight as the committed extract keeps it (validate/extract/nanobench/): the COLUMNS
    alone, `rows` rows from row `first` (0 the first under the header), each value as the source wrote it."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    header = lines[0].split(",")
    keep = [header.index(c) for c in COLUMNS]
    body = [",".join(line.split(",")[i] for i in keep) for line in lines[1 + first:1 + first + rows]]
    if len(body) < rows:
        raise ValueError(f"{path} has {len(lines) - 1} rows: no {rows} from row {first}")
    return "\n".join([",".join(COLUMNS), *body]) + "\n"


def starts(flight: Flight, horizon_s: float = max(HORIZONS_S)) -> list[int]:
    """The samples a window starts at (the module's text): every STRIDE_S, usable and in the air from WARM_S before
    to `horizon_s` after."""
    warm, ahead, stride = round(WARM_S / SAMPLE_S), round(horizon_s / SAMPLE_S), round(STRIDE_S / SAMPLE_S)
    air = flight.airborne
    return [i for i in range(warm, len(flight) - ahead, stride) if air[i - warm:i + ahead + 1].all()]


def rotation(quat: np.ndarray) -> np.ndarray:
    """The rotation matrix of a quaternion (w, x, y, z)."""
    out = np.empty(9)
    mujoco.mju_quat2Mat(out, np.asarray(quat, float))
    return out.reshape(3, 3)


def angle_between(q0: np.ndarray, q1: np.ndarray) -> float:
    """The angle (rad) of the rotation that takes one attitude to the other."""
    return 2.0 * math.acos(min(1.0, abs(float(np.dot(q0, q1)))))


def rotor_torque(thrust: np.ndarray) -> np.ndarray:
    """The torque about the body's x, y and z (N m) the plant's four rotors make of these thrusts (N; one row a
    sample), as `add_rotors` places and gears them."""
    thrust = np.atleast_2d(thrust)
    return np.column_stack([(thrust * _Y).sum(axis=1), -(thrust * _X).sum(axis=1),
                            (thrust * _TURN).sum(axis=1) * THRUST2TORQUE])


def authority(hover_thrust: float) -> tuple[float, float]:
    """The most torque the plant's rotors can make about (roll or pitch, yaw) while their thrusts sum to
    `hover_thrust` (N) and none is under 0: two rotors off, the other two sharing the thrust."""
    return hover_thrust * ARM, hover_thrust * THRUST2TORQUE


def plant_thrust(flight: Flight) -> np.ndarray:
    """The plant's four thrusts (N), sample by sample, from the flight's PWM and voltage: its `Motors` run over the
    whole flight."""
    motors, out = Motors(), np.empty((len(flight), 4))
    ticks = round(SAMPLE_S / DT)
    for j in range(len(flight)):
        for _ in range(ticks):
            thrust = motors.step(DT, flight.duty[j], float(flight.vbat[j]))
        out[j] = thrust
    return out


def balance(flight: Flight, thrust: np.ndarray) -> np.ndarray:
    """The recorded unit's imbalance in this flight, as three lever arms (m; the module's text): the mean torque the
    plant's rotors make of its PWM over its usable airborne samples, over their mean thrust."""
    air = flight.airborne
    if not air.any():
        return np.zeros(3)
    return rotor_torque(thrust[air]).mean(axis=0) / float(thrust[air].sum(axis=1).mean())


class Replay:
    """The plant's drone at `mass`, driven open loop by recorded PWM and voltage (the module's text)."""

    def __init__(self, mass: float = RECORDED_MASS):
        spec = crazyflie_spec()
        body = spec.body("cf2")
        k = mass / body.mass
        body.mass = mass
        body.inertia = [x * k for x in body.inertia]
        self.mass = mass
        self.model = spec.compile()
        if abs(self.model.opt.timestep - DT) > 1e-12:
            raise RuntimeError("the plant's step is not its DT")
        self.data = mujoco.MjData(self.model)
        self.root = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "cf2")
        self.motor_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"motor{i}") for i in range(1, 5)]
        self.ticks = round(SAMPLE_S / DT)

    def warmed(self, flight: Flight, i: int) -> Motors:
        """The plant's motors as the PWM and voltage of the WARM_S before sample `i` leave them."""
        motors = Motors()
        for j in range(max(0, i - round(WARM_S / SAMPLE_S)), i):
            for _ in range(self.ticks):
                motors.step(DT, flight.duty[j], float(flight.vbat[j]))
        return motors

    def window(self, flight: Flight, i: int, horizons_s=HORIZONS_S, arms: np.ndarray | None = None,
               calibrated: bool = False) -> dict[float, tuple]:
        """From sample `i`'s recorded state, open loop: {horizon: (position, velocity, quaternion, body rate)}. `arms`:
        the unit's balance to take off each step's rotor torque (`balance`), or None for the plant as it is; `calibrated`:
        physics calibrated's rotor drag and ground effect on the body each step, as the kit puts them there
        (rtb/robots/crazyflie/kit.py's `Kit._calibrated`), from the replay's own state (the drone's own imbalance is the
        recorded unit's, in its PWM)."""
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        d.qpos[:3], d.qpos[3:7] = flight.pos[i], flight.quat[i]
        d.qvel[:3], d.qvel[3:6] = flight.vel[i], flight.omega[i]
        motors = self.warmed(flight, i)
        marks = {round(h / SAMPLE_S): h for h in horizons_s}
        out = {}
        for k in range(max(marks)):
            duty, vbat = flight.duty[i + k], float(flight.vbat[i + k])
            for _ in range(self.ticks):
                thrust = motors.step(DT, duty, vbat)
                d.ctrl[self.motor_ids] = thrust * ground_factor(float(d.qpos[2])) if calibrated else thrust
                if arms is not None:  # the free joint's turning forces are the body's own axes'
                    d.qfrc_applied[3:6] = -arms * float(thrust.sum())
                if calibrated:  # its free joint's force is the world frame's
                    R = rotation(d.qpos[3:7])
                    d.qfrc_applied[:3] = R @ rotor_drag(thrust, R.T @ d.qvel[:3])
                mujoco.mj_step(m, d)
            if k + 1 in marks:
                out[marks[k + 1]] = (d.qpos[:3].copy(), d.qvel[:3].copy(), d.qpos[3:7].copy(), d.qvel[3:6].copy())
        return out


    def passive_force(self, flight: Flight, i: int) -> np.ndarray:
        """The plant's own force on the body at sample `i`'s recorded state, apart from its rotors and its weight (N,
        the body's x and y): MuJoCo's fluid force on the moving body."""
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        d.qpos[:3], d.qpos[3:7] = flight.pos[i], flight.quat[i]
        d.qvel[:3], d.qvel[3:6] = flight.vel[i], flight.omega[i]
        mujoco.mj_forward(m, d)
        return (rotation(flight.quat[i]).T @ d.qfrc_passive[:3])[:2]


def errors(flight: Flight, i: int, horizon_s: float, state: tuple | None) -> tuple[float, float, float, float]:
    """(position m, velocity m/s, attitude degrees, body rate rad/s) of `state` against the recording at
    `horizon_s` after sample `i`; of the held start when `state` is None."""
    j = i + round(horizon_s / SAMPLE_S)
    pos, vel, quat, omega = state if state is not None else (flight.pos[i], flight.vel[i], flight.quat[i],
                                                             flight.omega[i])
    return (float(np.linalg.norm(pos - flight.pos[j])), float(np.linalg.norm(vel - flight.vel[j])),
            math.degrees(angle_between(quat / np.linalg.norm(quat), flight.quat[j])),
            float(np.linalg.norm(omega - flight.omega[j])))


QUANTITIES = (("position", "m"), ("velocity", "m/s"), ("attitude", "deg"), ("body rate", "rad/s"))
BALANCED = ", balanced"
CALIBRATED = ", calibrated"  # physics calibrated's rows (a case's `physics: calibrated`): the balanced replay with calibrated's drag, and calibrated's drag force
# the families of replays: (its rows' suffix, the unit's balance taken off, physics calibrated)
FAMILIES = (("", False, False), (BALANCED, True, False), (BALANCED + CALIBRATED, True, True))


def needed_thrust(flight: Flight, mass: float) -> tuple[np.ndarray, np.ndarray]:
    """(the force along the body's z axis the recorded motion needs, N; the samples it is known at): m (a + g) . z,
    the acceleration a second difference of Vicon's position over ACC_SPAN samples each side."""
    n, s = len(flight), ACC_SPAN
    need, known = np.zeros(n), np.zeros(n, bool)
    if n <= 2 * s:
        return need, known
    h = s * SAMPLE_S
    acc = (flight.pos[2 * s:] - 2.0 * flight.pos[s:-s] + flight.pos[:-2 * s]) / (h * h)
    acc[:, 2] += G
    z = np.array([rotation(q)[:, 2] for q in flight.quat[s:-s]])
    need[s:-s] = mass * np.einsum("ij,ij->i", acc, z)
    air = flight.airborne
    known[s:-s] = air[2 * s:] & air[s:-s] & air[:-2 * s]
    return need, known


def steady(flight: Flight, mass: float) -> np.ndarray:
    """The samples of a hover that are steady (STEADY)."""
    need, known = needed_thrust(flight, mass)
    tilt = np.arccos(np.clip(1.0 - 2.0 * (flight.quat[:, 1] ** 2 + flight.quat[:, 2] ** 2), -1.0, 1.0))
    return (known & (tilt < STEADY["tilt"]) & (np.linalg.norm(flight.vel, axis=1) < STEADY["speed"])
            & (np.abs(need / mass - G) < STEADY["acc"]))


def lateral_force(flight: Flight) -> tuple[np.ndarray, np.ndarray]:
    """(the specific force across the body's z axis the recorded motion shows, m/s^2, in the body's x and y; the
    samples it is known at): R^T (a + g), the acceleration as `needed_thrust` takes it."""
    n, s = len(flight), ACC_SPAN
    out, known = np.zeros((n, 2)), np.zeros(n, bool)
    if n <= 2 * s:
        return out, known
    h = s * SAMPLE_S
    acc = (flight.pos[2 * s:] - 2.0 * flight.pos[s:-s] + flight.pos[:-2 * s]) / (h * h)
    acc[:, 2] += G
    R = np.array([rotation(q) for q in flight.quat[s:-s]])
    out[s:-s] = np.einsum("nji,nj->ni", R, acc)[:, :2]
    air = flight.airborne
    known[s:-s] = air[2 * s:] & air[s:-s] & air[:-2 * s]
    return out, known


def loaded_voltage(used: float, thrust: np.ndarray) -> float:
    """The plant's battery's voltage at this charge used under these four thrusts, settled: its open-circuit voltage
    less the drop of the current that the thrusts' power draws at that voltage (`Battery.step`'s law)."""
    battery = Battery(used)
    open_v = battery.open_circuit()
    power = POWER_K * float(np.sum(np.maximum(thrust, 0.0) ** 1.5))
    v = open_v
    for _ in range(30):
        v = open_v - R_INTERNAL * (power / v + I_ELECTRONICS)
    return v


def battery_at(volts: float, thrust: np.ndarray) -> Battery | None:
    """The plant's battery at the charge whose loaded voltage under `thrust` is `volts`; None if no charge gives it
    (a recorded voltage above the plant's full cell's, or under its empty one's)."""
    lo, hi = 0.0, 1.0
    if not loaded_voltage(hi, thrust) <= volts <= loaded_voltage(lo, thrust):
        return None
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if loaded_voltage(mid, thrust) > volts:
            lo = mid
        else:
            hi = mid
    battery = Battery(0.5 * (lo + hi))
    battery.voltage = volts
    return battery


def battery_windows(flight: Flight, thrust: np.ndarray, horizons_s=BATTERY_HORIZONS_S) -> tuple[list, int]:
    """([(horizon, the plant's error V, the held voltage's error V)], the windows no charge of the plant's battery
    could start): the module's text."""
    ahead, stride = round(max(horizons_s) / SAMPLE_S), round(BATTERY_STRIDE_S / SAMPLE_S)
    marks = {round(h / SAMPLE_S): h for h in horizons_s}
    air = flight.airborne
    out, refused = [], 0
    for i in range(0, len(flight) - ahead, stride):
        if not air[i:i + ahead + 1].all():
            continue
        battery = battery_at(float(flight.vbat[i]), thrust[i])
        if battery is None:
            refused += 1
            continue
        for k in range(ahead):
            volts = battery.step(SAMPLE_S, thrust[i + k])
            if k + 1 in marks:
                j = i + k + 1
                out.append((marks[k + 1], abs(volts - float(flight.vbat[j])),
                            abs(float(flight.vbat[i]) - float(flight.vbat[j]))))
    return out, refused


def measure(paths: list[Path], set_name: str, mass: float = RECORDED_MASS, horizons_s=HORIZONS_S,
            progress=None) -> tuple[list[Row], dict]:
    """The Crazyflie's rows over these flights (the module's text), and what the notes keep of each flight: its
    windows, its balance, and the plant's thrust against the weight, signed."""
    replay = Replay(mass)
    weight = mass * G
    roll_most, yaw_most = authority(weight)
    per = {(q + fam, h): ([], []) for fam, _, _ in FAMILIES for q, _ in QUANTITIES for h in horizons_s}
    flown, hover, in_flight, hover_files, tilt_share, yaw_share, facts = set(), [], [], set(), [], [], []
    drag, drag_files, volts, volt_files, drag_fit = ([], []), set(), {h: ([], []) for h in BATTERY_HORIZONS_S}, set(), []
    drag_calibrated = []
    for n, path in enumerate(paths):
        flight = load(path)
        if progress:
            progress(n, len(paths), flight.name)
        thrust = plant_thrust(flight)
        arms = balance(flight, thrust)
        begin = starts(flight, max(horizons_s))
        for i in begin:
            for fam, balanced, calibrated in FAMILIES:
                states = replay.window(flight, i, horizons_s, arms if balanced else None, calibrated)
                for h in horizons_s:
                    rtb, hold = errors(flight, i, h, states[h]), errors(flight, i, h, None)
                    for (q, _), a, b in zip(QUANTITIES, rtb, hold):
                        per[(q + fam, h)][0].append(a)
                        per[(q + fam, h)][1].append(b)
            flown.add(flight.name)
        total = thrust.sum(axis=1)
        need, known = needed_thrust(flight, mass)
        fact = {"flight": flight.name, "sha256": flight.sha, "samples": len(flight),
                "airborne": int(flight.airborne.sum()), "windows": len(begin)}
        if flight.out_of_range:
            fact["out_of_range"] = flight.out_of_range
        if flight.airborne.any():
            torque = arms * float(total[flight.airborne].mean())
            tilt_share.append(float(np.hypot(torque[0], torque[1])) / roll_most * 100.0)
            yaw_share.append(abs(float(torque[2])) / yaw_most * 100.0)
            fact |= {"balance_mm": [round(float(x) * 1e3, 3) for x in arms],
                     "torque_mNm": [round(float(x) * 1e3, 4) for x in torque],
                     "vbat": [round(float(flight.vbat[flight.airborne].min()), 3),
                              round(float(flight.vbat[flight.airborne].max()), 3)]}
        if known.any():
            in_flight.append(((total - need)[known] / weight, (weight - need)[known] / weight))
            fact["thrust_over_need_pct"] = round(float(np.median((total - need)[known] / weight)) * 100.0, 2)
        side, side_known = lateral_force(flight)
        picks = np.flatnonzero(side_known)[::DRAG_EVERY]
        if len(picks) >= 20:
            shown = side[picks] - side[side_known].mean(axis=0)
            own = np.array([replay.passive_force(flight, j) for j in picks]) / mass
            drag[0].extend(np.linalg.norm(shown - own, axis=1) / G * 100.0)
            drag[1].extend(np.linalg.norm(shown, axis=1) / G * 100.0)
            drag_files.add(flight.name)
            body_v = np.array([rotation(flight.quat[j]).T @ flight.vel[j] for j in picks])
            speed = body_v[:, :2]
            own_calibrated = own + np.array([rotor_drag(thrust[j], v)[:2] for j, v in zip(picks, body_v)]) / mass
            drag_calibrated.extend(np.linalg.norm(shown - own_calibrated, axis=1) / G * 100.0)
            drag_fit.append((speed, shown, own, own_calibrated))
        cells, refused = battery_windows(flight, thrust)
        for h, a, b in cells:
            volts[h][0].append(a)
            volts[h][1].append(b)
            volt_files.add(flight.name)
        if refused:
            fact["battery_windows_no_charge_gives"] = refused
        if flight.name.startswith(HOVER):
            ok = steady(flight, mass)
            if ok.any():
                hover.append((total[ok] - weight) / weight)
                hover_files.add(flight.name)
                fact["hover_thrust_over_weight_pct"] = round(float(np.median(hover[-1])) * 100.0, 2)
        facts.append(fact)
    rows = []
    for fam, _, _ in FAMILIES:
        for q, unit in QUANTITIES:
            for h in horizons_s:
                a, b = per[(q + fam, h)]
                if a:
                    rows.append(Row(set_name, q + fam, h, *spread(a), *spread(b), unit, len(flown), len(a), SOURCE))
    if hover:
        x = np.concatenate(hover)
        rows.append(Row(set_name, "thrust in hover", None, *spread(np.abs(x) * 100.0), 0.0, 0.0, "% of weight",
                        len(hover_files), len(x), SOURCE))
    if in_flight:
        x, y = np.concatenate([a for a, _ in in_flight]), np.concatenate([b for _, b in in_flight])
        rows.append(Row(set_name, "thrust in flight", None, *spread(np.abs(x) * 100.0), *spread(np.abs(y) * 100.0),
                        "% of weight", len(in_flight), len(x), SOURCE))
    notes = {"mass_kg": mass, "flights": facts}
    if drag[0]:
        rows.append(Row(set_name, "drag force", None, *spread(drag[0]), *spread(drag[1]), "% of weight",
                        len(drag_files), len(drag[0]), SOURCE))
        rows.append(Row(set_name, "drag force" + CALIBRATED, None, *spread(drag_calibrated), *spread(drag[1]), "% of weight",
                        len(drag_files), len(drag_calibrated), SOURCE))
        v = np.concatenate([x[0] for x in drag_fit]).ravel()
        shown, own, own_calibrated = (np.concatenate([x[i] for x in drag_fit]).ravel() for i in (1, 2, 3))
        # the recorded force per unit of speed, through the origin (each flight's mean is already off), the plant's,
        # and physics calibrated's
        notes["drag"] = {"recorded_force_per_speed_1_per_s": round(float(-(v @ shown) / (v @ v)), 4),
                         "plant_force_per_speed_1_per_s": round(float(-(v @ own) / (v @ v)), 4),
                         "plant_calibrated_force_per_speed_1_per_s": round(float(-(v @ own_calibrated) / (v @ v)), 4),
                         "speed_rms_mps": round(float(np.sqrt((v * v).mean())), 3), "samples": int(len(v) // 2)}
    for h in BATTERY_HORIZONS_S:
        if volts[h][0]:
            rows.append(Row(set_name, "battery voltage", h, *spread(volts[h][0]), *spread(volts[h][1]), "V",
                            len(volt_files), len(volts[h][0]), SOURCE))
    if tilt_share:
        rows.append(Row(set_name, "balance, roll and pitch", None, *spread(tilt_share), 0.0, 0.0, "% of authority",
                        len(tilt_share), len(tilt_share), SOURCE))
        rows.append(Row(set_name, "balance, yaw", None, *spread(yaw_share), 0.0, 0.0, "% of authority",
                        len(yaw_share), len(yaw_share), SOURCE))
    return rows, notes
