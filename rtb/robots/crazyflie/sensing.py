"""What the Crazyflie 2.1+'s IMU, barometer, Flow deck and Multi-ranger sense: their physical models, written from how
the parts are built (read 24 October 2026). Bitcraze's firmware, in the loop, reads them through its emulated chips with its own drivers and fuses them in its own
Kalman filter; nothing here imitates the firmware:
- the PMW3901 optical flow sensor sees the floor through a lens that is in focus only from about 8 cm up, counts
  pixels of shift, and needs texture, light and a floor that is not shiny (`FlowDeck`: `look` and `window` every
  10 ms, `counts` every 1 ms, which the chip carries to the firmware's 10 ms read);
- the VL53L1x time-of-flight rangers see a 27 degree cone, report the strongest return, and reach as far as the light
  and the target let them (ST's datasheet: the long mode, which the Multi-ranger leaves at ST's default, reaches 3.6 m
  in the dark on a grey target and 0.73 m in strong ambient light; the medium mode, which `zranger2.c` selects, 2.9 m
  and 0.76 m) (`Rangers.answer`: one measurement, as the chip takes it);
- the BMI088 gyro and accelerometer have a raw zero-rate offset that the firmware's start-up calibration measures, a
  scale error and noise that motor vibration adds to in flight (`ChipImu.sample`, every 1 ms); the BMP388 gives a
  pressure, which the firmware turns into an altitude above sea level (`Baro.read`, through `pressure_pa`).

Everything RTB assumed where Bitcraze and the datasheets publish nothing is marked "RTB's" below and in the sheet.
Removed with PR 2 (3 November 2026), when every episode went onto the firmware: the kit's imitation of the filter
(`Estimator`, its constants and rotation helpers) and the kit's own reading paths (`Imu.measure`, `FlowDeck.sample`,
`Rangers.read`), which only the imitation called.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from rtb.kits.surfaces import AMBIENT_INDOORS, AMBIENT_OUTDOORS, FURNITURE, PLAIN, Floors, Surface

from .firmware import VL53_NO_TARGET, VL53_VALID

G = 9.81


# ----------------------------------------------------------------------------------------------- the rangers

# ST's datasheet (the VL53L1X's maximum distance on a grey 17 % target): dark and in strong ambient light, by mode.
# The medium mode is zranger2.c's; the long mode is ST's default, which multiranger.c leaves.
TOF_DARK_M = {"medium": 2.9, "long": 3.6}
TOF_BRIGHT_M = {"medium": 0.76, "long": 0.73}
TOF_CAP_M = {"medium": 3.0, "long": 4.0}    # nothing beyond is reported, whatever the target (Bitcraze: "up to 4 m")
GREY = 0.17                                  # the datasheet's reference target
OFFSET_SD_M = 0.008                          # RTB's: each sensor's own range offset (calibrated, not exact)
NOISE_M = 0.003                              # RTB's: the noise floor of one reading
CONE_HALF_DEG = 13.5                         # ST: a 27 degree field of view
CEILING_ALBEDO, GLASS_ALBEDO = 0.85, 0.08


def cone(axis, half_deg: float = CONE_HALF_DEG) -> np.ndarray:
    """Nine unit rays over the field of view: the axis, four at half the angle and four, turned 45 degrees, at nearly
    the edge. Rows in the frame the axis is given in."""
    axis = np.asarray(axis, float)
    u = np.cross(axis, [0.0, 0.0, 1.0] if abs(axis[2]) < 0.9 else [1.0, 0.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    out = [axis]
    for frac, phase in ((0.5, 0.0), (0.95, math.pi / 4)):
        a = math.radians(half_deg * frac)
        for k in range(4):
            p = phase + k * math.pi / 2
            out.append(math.cos(a) * axis + math.sin(a) * (math.cos(p) * u + math.sin(p) * v))
    return np.array(out)


def tof_reach(mode: str, ambient: float) -> float:
    """How far the mode sees a grey 17 % target at this ambient light (between ST's dark and bright figures)."""
    return TOF_DARK_M[mode] ** (1.0 - ambient) * TOF_BRIGHT_M[mode] ** ambient


# What a VL53L1x measurement's rates are in mega counts per second, RTB's: a return exactly at the mode's reach is
# ST's minimum signal rate (the API's 0.25 Mcps check), and strong ambient light about 4 Mcps
SIGNAL_REF_MCPS, AMBIENT_REF_MCPS = 0.25, 4.0


def strongest(dist: np.ndarray, cos: np.ndarray, rho: np.ndarray, shine: np.ndarray, reach: float, rng):
    """The VL53L1x's verdict on its rays (each: the distance it hit at, inf for none, the cosine of incidence, the
    reflectance there and the shine): None when nothing is hit; else (the strongest return's distance, its signal as a
    share of the weakest the mode reports at this light, its sigma in m, whether it is reported). The return is
    reported when its signal clears the threshold, at random as it nears it (one uniform draw, only then)."""
    n = len(dist)
    hit = np.isfinite(dist)
    if not hit.any():
        return None
    signal = np.where(hit, rho * cos / np.maximum(dist, 0.02) ** 2, 0.0)
    # the chip histograms the returns by range and reports the peak: the rays that agree with each other to within a
    # few centimetres add up, and the group with the most signal wins (a wall's edge in a corner of the field of view
    # does not beat the floor that fills the rest of it)
    groups: list[list[int]] = []
    for i in np.argsort(dist):
        if not hit[i]:
            break
        if groups and dist[i] - dist[groups[-1][-1]] <= 0.04 + 0.01 * dist[i]:
            groups[-1].append(int(i))
        else:
            groups.append([int(i)])
    best = max(groups, key=lambda g: float(signal[g].sum()))
    near = np.zeros(n, dtype=bool)
    near[best] = True
    k = best[int(np.argmax(signal[best]))]
    ratio = float(signal[near].sum()) / n / (GREY / reach ** 2)
    reported = not (ratio <= 1.0 or rng.random() < math.exp(-3.0 * (ratio - 1.0)))
    d = float(np.sum(signal[near] * dist[near]) / signal[near].sum())
    sigma = NOISE_M * (1.0 + 2.0 * float(shine[k])) + 0.02 * ratio ** -1.5
    return d, ratio, sigma, reported


def vl53_answer(verdict, offset: float, ambient: float, rng) -> tuple[float, float, float, float, int]:
    """What one VL53L1x measurement saw, as the chip takes it (exchange.h's rtb_vl53_answer): (distance m, signal Mcps,
    ambient Mcps, sigma mm, range status). A reported return draws its noise (one normal draw)."""
    amb = ambient * AMBIENT_REF_MCPS
    if verdict is None:
        return 0.0, 0.0, amb, 0.0, VL53_NO_TARGET
    d, ratio, sigma, reported = verdict
    if not reported:
        return 0.0, ratio * SIGNAL_REF_MCPS, amb, sigma * 1000.0, VL53_NO_TARGET
    return (max(0.0, d + offset + sigma * float(rng.standard_normal())), ratio * SIGNAL_REF_MCPS, amb, sigma * 1000.0,
            VL53_VALID)


class Rangers:
    """One VL53L1x per call to `answer`: nine rays over its 27 degree field of view, each returning a signal that goes
    as albedo x cos(incidence) / distance squared. The sensor reports the strongest return: the signal-weighted mean of
    the rays that agree with it to within a few centimetres, never merely the nearest hit. It reports nothing when the
    return is too weak for the mode and the light (always beyond the mode's cap, at random as the signal nears its
    threshold)."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, root: int, floors: Floors, rng):
        self.m, self.d, self.root, self.floors, self.rng = model, data, root, floors, rng
        self.ambient = AMBIENT_OUTDOORS if floors.outdoors else AMBIENT_INDOORS
        self.ceiling = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ceiling")  # -1: an open sky
        self.floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        rgba = model.geom_rgba
        self.albedo = np.where(rgba[:, 3] < 0.5, GLASS_ALBEDO, rgba[:, :3].mean(axis=1))
        self._geomid = np.zeros(9, dtype=np.int32)
        self._dist = np.zeros(9)
        self._normal = np.zeros(27)

    def _ceiling_hits(self, p: np.ndarray, dirs: np.ndarray, limit: float):
        """The worlds' ceiling is invisible, which MuJoCo's rays skip, so its slab is intersected here: (distance, cos
        of incidence) for each ray, inf where it is beyond `limit` or not met."""
        g = self.ceiling
        zc = float(self.d.geom_xpos[g][2] - self.m.geom_size[g][2])
        dz = dirs[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(dz > 1e-9, (zc - p[2]) / dz, np.inf)
        t = np.where((t >= 0.0) & (t <= limit), t, np.inf)
        return t, np.where(np.isfinite(t), dz, 0.0)

    def surface_below(self, origin_w: np.ndarray, direction_w: np.ndarray) -> tuple[float, Surface]:
        """(the true distance along the axis to what the Flow deck's PMW3901 looks at, what it looks like): the floor's
        material at that place, or a counter or a piece of furniture."""
        geom = np.array([-1], dtype=np.int32)
        d = mujoco.mj_ray(self.m, self.d, origin_w, direction_w, None, 1, self.root, geom)
        if d < 0.0 or geom[0] < 0:
            return math.inf, self.floors.ground
        gid = int(geom[0])
        if gid == self.floor:
            p = origin_w + direction_w * d
            return float(d), self.floors.at(float(p[0]), float(p[1]))
        return float(d), FURNITURE if self.m.geom(gid).name.startswith(("model/", "hull/")) else PLAIN

    def answer(self, origin_w: np.ndarray, dirs_w: np.ndarray, mode: str, offset: float):
        """One measurement as the VL53L1x chip in the firmware takes it (`vl53_answer`)."""
        return vl53_answer(self._verdict(origin_w, dirs_w, mode), offset, self.ambient, self.rng)

    def _verdict(self, origin_w: np.ndarray, dirs_w: np.ndarray, mode: str):
        cap = TOF_CAP_M[mode]
        n = len(dirs_w)
        # a finite cutoff would drop the floor, an infinite plane: cast far and ignore what lies beyond the cap
        mujoco.mj_multiRay(self.m, self.d, origin_w, dirs_w.reshape(-1), None, 1, self.root, self._geomid, self._dist,
                           self._normal, n, 100.0)
        dist = np.where((self._dist >= 0.0) & (self._dist <= cap), self._dist, np.inf)
        cos = np.abs(np.einsum("ij,ij->i", self._normal.reshape(n, 3), dirs_w))
        rho = np.where(self._geomid >= 0, self.albedo[np.maximum(self._geomid, 0)], 0.0)
        shine = np.zeros(n)
        for i in np.nonzero((self._geomid == self.floor) & np.isfinite(dist))[0]:  # a floor ray: the floor there
            s = self.floors.at(*(origin_w[:2] + dirs_w[i, :2] * dist[i]))
            rho[i], shine[i] = s.albedo * (1.0 - 0.5 * s.shine), s.shine
        if self.ceiling >= 0:
            t, c = self._ceiling_hits(origin_w, dirs_w, cap)
            nearer = t < dist
            dist, cos = np.where(nearer, t, dist), np.where(nearer, c, cos)
            rho = np.where(nearer, CEILING_ALBEDO, rho)
        return strongest(dist, cos, rho, shine, tof_reach(mode, self.ambient), self.rng)


# --------------------------------------------------------------------------------------------- the IMU and baro

GYRO_SCALE_SD = 0.005       # BMI088: sensitivity tolerance +-1 % (Bosch's forum; the datasheet's table did not read)
GYRO_BIAS_SD = math.radians(0.02)       # RTB's: what the start-up calibration leaves (BMI088: +-1 deg/s before it)
GYRO_THERMAL_SD = math.radians(0.04)    # RTB's: the offset's drift as the board warms (BMI088: +-0.015 deg/s/K)
GYRO_THERMAL_TAU_S = 100.0
GYRO_NOISE = math.radians(0.15)         # BMI088: 0.014 deg/s/sqrt(Hz) over the firmware's bandwidth
GYRO_VIBRATION = math.radians(0.5)      # RTB's: added at hover thrust (the motors' vibration)
ACC_BIAS_SD_G = 0.01                    # BMI088: zero-g offset +-20 mg over life; the firmware does not trim it
ACC_NOISE_G = 0.003                     # BMI088: 175 ug/sqrt(Hz)
ACC_VIBRATION_G = (0.03, 0.03, 0.06)    # RTB's: added at hover thrust, x, y, z


class Imu:
    """The BMI088's scale error, noise and accelerometer bias: `sample` gives the gyro and accelerometer readings of
    this instant. `ChipImu` below is the part the firmware reads, with its raw offset."""

    def __init__(self, rng):
        self.rng = rng
        self.scale = GYRO_SCALE_SD * rng.standard_normal(3)
        # The offset the kit's imitation of the firmware's calibration left. ChipImu, the only Imu in use, replaces it
        # with the raw zero-rate offset; it is still drawn only to keep the random stream as it was, so the draws after
        # it, and with them the baselines, hold.
        self.bias0 = GYRO_BIAS_SD * rng.standard_normal(3)
        self.thermal = GYRO_THERMAL_SD * rng.standard_normal(3)
        self.acc_bias = ACC_BIAS_SD_G * rng.standard_normal(3)
        self.t = 0.0

    def bias(self) -> np.ndarray:
        return self.bias0 + self.thermal * (1.0 - math.exp(-self.t / GYRO_THERMAL_TAU_S))

    def gyro_sd(self, thrust: float) -> float:
        """The gyro's noise in one sample (rad/s), with the motors' vibration at this share of hover thrust."""
        return math.sqrt(GYRO_NOISE ** 2 + (GYRO_VIBRATION * thrust) ** 2)

    def sample(self, dt: float, omega: np.ndarray, spec_force: np.ndarray, thrust: float):
        """(gyro rad/s, accelerometer m/s^2) of this instant, `dt` after the last: `omega` the true body rate,
        `spec_force` the true accelerometer reading (m/s^2), `thrust` the thrust as a share of hover (vibration).
        Nine normal draws."""
        self.t += dt
        rng = self.rng
        gyro = (1.0 + self.scale) * omega + self.bias() + self.gyro_sd(thrust) * rng.standard_normal(3)
        acc = spec_force + G * (self.acc_bias + ACC_NOISE_G * rng.standard_normal(3)
                                + thrust * np.array(ACC_VIBRATION_G) * rng.standard_normal(3))
        return gyro, acc


# The raw BMI088 for the firmware in the loop: before the firmware's own start-up calibration, the gyro has its whole
# zero-rate offset (+-1 deg/s typical at 25 C, offset cancellation off: Bosch's BMI088 datasheet, Rev 1.3), which the
# calibration measures and removes. RTB's (assumed): a seeded draw per axis with that +-1 deg/s as two standard
# deviations, never smaller than the minimum, so the raw axes never all read 0 (the firmware's self-test fails on that)
GYRO_ZERO_RATE_SD = math.radians(0.5)
GYRO_ZERO_RATE_MIN = math.radians(0.1)


class ChipImu(Imu):
    """The BMI088 as its chip in the firmware takes it: `sample`, one a 1 ms tick, in the body frame. The gyro's offset
    is its raw zero-rate offset plus the thermal drift (the firmware calibrates it out at start-up, and does not follow
    the drift); scale, noise and the accelerometer's bias are `Imu`'s (its draws first, the offset's after)."""

    def __init__(self, rng):
        super().__init__(rng)
        z = GYRO_ZERO_RATE_SD * rng.standard_normal(3)
        self.zero_rate = np.copysign(np.maximum(np.abs(z), GYRO_ZERO_RATE_MIN), z)

    def bias(self) -> np.ndarray:
        return self.zero_rate + self.thermal * (1.0 - math.exp(-self.t / GYRO_THERMAL_TAU_S))


ASL_SITE_M, ASL_WEATHER_SD_M = (0.0, 300.0), 70.0   # RTB's: a site's height (a uniform draw) and the day's pressure
BARO_NOISE_M = 0.1          # RTB's: BMP388 pressure noise through the firmware's filtering, in metres of altitude
BARO_DRIFT_M = 0.02         # RTB's: the pressure's drift (weather, air conditioning, self-heating), m per root second
BARO_WASH_M = 0.5           # RTB's: the propellers' wash lowers the pressure at the board at hover thrust
BARO_WASH_TAU_S = 0.4


class Baro:
    """`baro.asl`: the altitude above sea level that the firmware takes from the BMP388's pressure against a fixed
    1015.7 hPa reference (so tens to hundreds of metres here, whatever the weather did to it), drifting."""

    def __init__(self, rng):
        self.rng = rng
        self.base = float(rng.uniform(*ASL_SITE_M) + ASL_WEATHER_SD_M * rng.standard_normal())
        self.drift = 0.0
        self.wash = 0.0

    def read(self, dt: float, height: float, thrust: float) -> float:
        self.drift += BARO_DRIFT_M * math.sqrt(dt) * float(self.rng.standard_normal())
        self.wash += (1.0 - math.exp(-dt / BARO_WASH_TAU_S)) * (BARO_WASH_M * thrust ** 2 - self.wash)
        return self.base + height + self.drift + self.wash + BARO_NOISE_M * float(self.rng.standard_normal())


# the firmware's barometric formula (sensors_bmi088_bmp3xx.c's sensorsScaleBaro), and its inverse
SEA_HPA, BARO_PF, BARO_T0_K, LAPSE = 1015.7, 0.1902630958, 298.15, 0.0065
BARO_TEMPERATURE_C = 25.0   # RTB's: the BMP388's die temperature, constant (the firmware fixes 25 C in its formula)


def pressure_pa(asl: float) -> float:
    """The pressure for which the firmware's formula gives `asl`: asl = ((1015.7 / p_hPa)^0.19026 - 1) T0 / 0.0065."""
    return 100.0 * SEA_HPA / (1.0 + asl * LAPSE / BARO_T0_K) ** (1.0 / BARO_PF)


# --------------------------------------------------------------------------------------------- the Flow deck

N_PIX, THETA_PIX = 35.0, 0.71674        # mm_flow.c: 35 pixels over 2 sin(42 degrees / 2) radians
K_PIX = N_PIX / THETA_PIX
COUNTS_PER_PIXEL = 10.0                 # mm_flow.c: "We get the measurements in 10x the motion pixels"
FOCUS_M = 0.08                          # the PMW3901's nearest focus (its datasheet: 80 mm to infinity, PX4's notes)
FOCUS_BAND_M = 0.02                     # RTB's: the image blurs out over this band round it
TILT_MIN = 0.5                          # RTB's: beyond about 60 degrees the sensor no longer looks at the floor
SQUAL_REF = 100.0                       # RTB's: surface quality of a busy matt floor at 1 m (the register runs to 255)
SQUAL_FULL, SQUAL_NONE = 30.0, 8.0      # RTB's: quality at which every sample tracks, and at which none does
SQUAL_GOOD, UNDERREAD = 50.0, 0.08      # RTB's: below this quality the flow reads short, by up to this share
LIGHT_INDOORS = 0.9                     # RTB's: Bitcraze: "The room should be well-lit"
HEIGHT_SCALE_M = 2.5                    # RTB's: how fast a floor's texture blurs with height
YAW_FLOW_RATE = 3.0                     # RTB's: the yaw rate (rad/s) at which tracking quality halves
# The PMW3901's count noise in a 10 ms sample, along each axis, falling with the surface quality q: FLOW_NOISE_A +
# FLOW_NOISE_B / (1 + q / SQUAL_NOISE) counts (RTB's shape). The two constants put it through the one published
# measurement against motion capture, BatDeck's (arXiv 2412.10048, Table III: a Crazyflie on the Flow deck v2, flown in
# one dimension at about 0.1 m/s): the raw optical flow's velocity error, an MSE of 0.009 (m/s)^2 at 0.55 m over a
# feature-rich carpet and 0.112 at 0.56 m over a featureless table, which at 2.048 mrad a count (mm_flow.c's 35 pixels
# over 0.71674 rad, ten counts a pixel) are 0.842 and 2.918 counts a 10 ms sample. Measured, an upper bound: the error
# also holds the flow's latency and scale error, which RTB models apart. RTB reads the carpet as its busiest matt floor
# (fabric_pattern_05: q 73.0 at 0.55 m in a lit room) and the table as PLAIN (q 12.1 at 0.56 m). Over the register's
# 0 to 255 the noise stays positive (0.12 counts at 255; RTB's surfaces reach 100 at most, 0.60 counts). No source gives
# yawing a noise of its own: it lowers q (YAW_FLOW_RATE), and the noise rises with that.
FLOW_NOISE_A, FLOW_NOISE_B, SQUAL_NOISE = -0.2517, 5.0852, 20.0
FLOW_SCALE_SD, FLOW_SLOPE_SD = 0.02, 0.015   # RTB's: the optical scale error, and its change per metre of height
LEVER_SD_M = 0.003                      # RTB's: where the sensor really sits against where the filter thinks (mounting)
FLOW_POS = np.array([0.0, 0.0, -0.0105])     # the sensor under the board, from the body origin


class FlowDeck:
    """The PMW3901 under the Flow deck: pixel counts of the floor's shift, as `mm_flow.c` models them, from the true
    body motion, the true height over the surface below and the surface's quality.

    Below its focus (about 8 cm) the lens cannot see texture: it counts nothing, so the filter is told the drone is
    standing still. Over a surface with too little texture, too much shine, too little light or from too high up the
    sensor loses the pattern: samples drop out and the filter coasts on its attitude. Tilted past about 60 degrees it
    looks at the wall or the ceiling and counts whatever moves there."""

    def __init__(self, rng, outdoors: bool):
        self.rng = rng
        self.light = 1.0 if outdoors else LIGHT_INDOORS
        self.scale = FLOW_SCALE_SD * float(rng.standard_normal())
        self.slope = FLOW_SLOPE_SD * float(rng.standard_normal())
        self.lever = FLOW_POS + np.array([LEVER_SD_M, LEVER_SD_M, 0.0]) * rng.standard_normal(3)
        self.squal = self.texture_squal = self.focus = 0.0

    def look(self, surface: Surface, h: float, tilt: float, yaw_rate: float) -> None:
        """What the sensor sees now: its surface quality (`motion.squal`, 0 to 255), the quality the surface would
        give with the lens in focus, and how far it is in focus."""
        self.focus = float(np.clip((h - FOCUS_M) / FOCUS_BAND_M + 0.5, 0.0, 1.0))
        self.texture_squal = (SQUAL_REF * surface.texture * self.light * (1.0 - 0.6 * surface.shine)
                              / (1.0 + (h / HEIGHT_SCALE_M) ** 2) / (1.0 + (yaw_rate / YAW_FLOW_RATE) ** 2)
                              * float(np.clip((tilt - 0.4) / 0.2, 0.0, 1.0)))
        self.squal = self.texture_squal * self.focus

    def window(self, v_cam: np.ndarray, omega: np.ndarray, seeing_floor: bool) -> bool:
        """Whether the sensor tracks over the next 10 ms (the firmware reads it every 10 ms). Seeing the floor, it tracks at random as its quality allows: one uniform draw. At the wall, the
        ceiling or the sky it tracks whatever it sees, while that moves."""
        if not seeing_floor:
            return float(np.linalg.norm(omega)) + float(np.linalg.norm(v_cam)) >= 0.2
        q = self.texture_squal
        return bool(self.rng.random() < float(np.clip((q - SQUAL_NONE) / (SQUAL_FULL - SQUAL_NONE), 0.0, 1.0)))

    def _motion(self, dt: float, v_cam: np.ndarray, omega: np.ndarray, r22: float, h: float):
        """While it tracks the floor: (the motion over `dt` in pixels along the body's x and y, its noise in counts
        over a 10 ms sample)."""
        q = self.texture_squal
        k = ((1.0 + self.scale) * (1.0 + self.slope * (h - 1.0)) * self.focus
             * (1.0 - UNDERREAD * (1.0 - min(1.0, q / SQUAL_GOOD))))  # a weak surface under-reads a little
        px = dt * K_PIX * k * np.array([v_cam[0] * r22 / h - omega[1], v_cam[1] * r22 / h + omega[0]])
        return px, FLOW_NOISE_A + FLOW_NOISE_B / (1.0 + q / SQUAL_NOISE)

    @staticmethod
    def _wander(omega: np.ndarray) -> float:
        """The counts over a 10 ms sample of what the sensor tracks off the floor (at the wall, the ceiling, the sky)."""
        return 2.0 + 5.0 * float(np.linalg.norm(omega))

    def counts(self, dt: float, v_cam: np.ndarray, omega: np.ndarray, r22: float, h: float,
               seeing_floor: bool) -> tuple[float, float]:
        """The PMW3901 as its chip in the firmware takes it (`look` and `window` every 10 ms, this every 1 ms): the
        motion over this `dt` while tracking, in counts along the body's x and y (ten to a pixel), with a 10 ms
        sample's noise (`_motion`) spread over its ten ms, unrounded (the chip carries fractions): two normal draws."""
        rng = self.rng
        spread = math.sqrt(0.01 / dt)
        if not seeing_floor:
            sigma = self._wander(omega) / spread
            return sigma * float(rng.standard_normal()), sigma * float(rng.standard_normal())
        px, sigma = self._motion(dt, v_cam, omega, r22, h)
        sigma = sigma / spread
        return (COUNTS_PER_PIXEL * float(px[0]) + sigma * float(rng.standard_normal()),
                COUNTS_PER_PIXEL * float(px[1]) + sigma * float(rng.standard_normal()))
