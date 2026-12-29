"""A PX4 quadrotor: MuJoCo owns contacts and flight, PX4 estimation, control and motor mixing. Its package says which
airframe it is, and its sensors what PX4 is given, with a real one's errors. No packet carries the simulator's pose.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from ...core.rng import rng_stream
from ...hosts import FROM_LOG
from ...hosts.px4 import Autopilot, Companion
from .imported import ImportedRobot

# What a simulated board needs, whatever the airframe. The simulated pressure has no rotor wash, so no dead zone near
# the ground. IMU_GYRO_CAL_EN=0: that calibration resets its own timer at every arming, and PX4's timers for a PC can
# then lose another program's for good (hrt_call_invoke re-enters), so the drone refuses to arm (measured: 1 in 150).
# The estimator finds the gyro's bias without it.
_BOARD = dict(EKF2_MULTI_IMU=0, SENS_IMU_MODE=1, IMU_INTEG_RATE=250, IMU_GYRO_CAL_EN=0, COM_RC_IN_MODE=4,
              SDLOG_MODE=-1, MAV_SYS_ID=1, SYS_FAILURE_EN=0, SIM_BAT_ENABLE=0, COM_LOW_BAT_ACT=0, EKF2_BARO_NOISE=.1,
              EKF2_GND_EFF_DZ=0)
_NO_COMPASS = dict(EKF2_MAG_TYPE=5)
# With range as the height reference, v1.16.1's terrain stays invalid and flow never fuses: without GPS the barometer
# gives height and the range sensor terrain.
_NO_GPS = dict(EKF2_GPS_CTRL=0, COM_ARM_WO_GPS=1, EKF2_HGT_REF=0, EKF2_RNG_CTRL=2)
_FLOW = dict(EKF2_OF_CTRL=1, EKF2_OF_N_MIN=.05, EKF2_OF_N_MAX=.15, EKF2_RNG_NOISE=.02, EKF2_OF_DELAY=0,
             EKF2_RNG_DELAY=0)
_TICK_S = .004
_BOOT_TICKS, _GPS_BOOT_TICKS = 2250, 5000  # powered up and still, before the world starts: with GPS, until it has a home
_GPS_EVERY, _GPS_LATE = 50, 27  # ticks: a fix every 0.2 s, each 0.11 s old when it arrives (PX4's EKF2_GPS_DELAY)
_GPS_WANDERS_S = 60.  # a receiver's error drifts about the truth over minutes, at about a centimetre a second
_STICKS_EVERY = 5  # 50 Hz
_COMPASS_EVERY = 4
_COMPASS_NOISE_G, _COMPASS_OFFSET_G = .003, .004  # gauss: PX4's X500 model, and what a calibration leaves behind
_FLOW_SCALE, _FLOW_NOISE = .02, .03  # the flow camera's own scale error, one per flight, and its noise in rad/s
_LOG = "motors.npy"


class Rotor(BaseModel):
    """A motor and its propeller, as a Gazebo motor model has them. Without one, thrust is linear in PX4's command and
    25 ms behind."""

    model_config = ConfigDict(extra="forbid")
    thrust_n_s2: float = Field(gt=0)  # newtons at a speed, over its square
    idle_rad_s: float = Field(ge=0)  # the speeds PX4's 0 and 1 mean, once armed
    max_rad_s: float = Field(gt=0)
    speeds_up_s: float = Field(gt=0)
    slows_down_s: float = Field(gt=0)
    drag_n_s2_per_m: float = Field(ge=0)  # the push of air across the propeller, by its speed and the air's


class Airframe(BaseModel):
    model_config = ConfigDict(extra="forbid")
    airframe: str  # its start-up file, as PX4 ships it (rtb/hosts/px4.py)
    params: dict[str, float]  # set over that file's
    compass: bool
    cells: int = Field(ge=1)
    endurance_s: float = Field(gt=0)  # of its battery, with the motors running
    # how far its gyro's zero wanders, in rad/s per root second, in place of RTB's figure and of what a realism profile
    # adds
    gyro_walk: float | None = Field(default=None, ge=0)
    rotor: Rotor | None = None
    companion: Companion | None = None  # how it speaks to the computer the drone carries, if it has one
    # What its owner's transmitter sends while nobody touches it, in microseconds a channel
    transmitter: list[int] | None = Field(default=None, min_length=1, max_length=18)


class Px4Quad(ImportedRobot):
    computer = None
    wait = None
    replay = None

    @property
    def lag_line_s(self):
        return .15 if self.entity == "robot" else super().lag_line_s

    def start(self, case, seed):
        self.airframe = Airframe.model_validate(self.traits.extra["px4"])
        self.outputs = []
        self.drag = np.zeros(6)
        self.spin = np.zeros(4)
        self.tick = 0
        self.powered_ticks = 0
        if self.replay_of is not None:
            self.replay = np.load(self.replay_of, allow_pickle=False)
            if self.replay.ndim != 2 or self.replay.shape[1] != 4 or not np.isfinite(self.replay).all():
                raise ValueError("Invalid PX4 motor log")
            return
        if self.link is None:
            return  # in-process development scripts use ImportedRobot's control API
        if len(self.drive.ids) != 4 or not math.isclose(_TICK_S / self.control_dt, round(_TICK_S / self.control_dt)):
            raise ValueError("PX4 requires four site motors and a control interval dividing 4 ms")
        self.gps = self.sensor_cfg("gps")
        self.flow = self.sensor_cfg("rangefinder") is not None and self.sensor_cfg("optical_flow") is not None
        if self.sensor_cfg("imu") is None or (self.gps is None and not self.flow):
            raise ValueError("PX4 requires an IMU, and GPS or a downward range sensor with optical flow")
        if self.airframe.gyro_walk is not None:
            self.gyro_walk = self.airframe.gyro_walk
            if "imu_bias_drift" not in case.realism.model_fields_set:
                self.imu_bias_drift = 0.
        # A drone with GPS judges whether its battery lasts the way home, and PX4 reads a battery message as no time
        # left. So it has PX4's own simulated pack, full again at each disarming.
        own_pack = {} if self.gps is None else dict(
            SIM_BAT_ENABLE=1, SIM_BAT_DRAIN=self.airframe.endurance_s, SIM_BAT_MIN_PCT=0, BAT1_N_CELLS=self.airframe.cells)
        params = {**_BOARD, **own_pack, **({} if self.airframe.compass else _NO_COMPASS), **(_FLOW if self.flow else {}),
                  **(_NO_GPS if self.gps is None else {}), **self.airframe.params}
        if self.imu_bias_drift:  # a gyro that wanders further than PX4 takes one to
            params["EKF2_GYR_B_NOISE"] = min(.01, math.hypot(.0005, self.imu_bias_drift))
        self.link.start(self, case.realism.numbers()["control_delay_ms"])
        self.computer = Autopilot(self.airframe.airframe, params, self.airframe.companion)
        self.noise = rng_stream(seed, "px4", self.noise_stream)
        self.alt0 = float(self.view.pos()[2])
        self.flow_scale = 1 + _FLOW_SCALE * self.noise.normal()
        self.fixes, self.fix_error, self.fix_t = deque(), None, None
        if self.airframe.compass:
            from pymavlink.mavextra import get_mag_field_ef

            turn, dip, gauss = get_mag_field_ef(*self._origin()[:2])
            flat = gauss * math.cos(math.radians(dip))  # east, north, up: magnetic north is `turn` east of true
            self.field = np.array([flat * math.sin(math.radians(turn)), flat * math.cos(math.radians(turn)),
                                   -gauss * math.sin(math.radians(dip))])
            self.field_offset = self.noise.normal(0, _COMPASS_OFFSET_G, 3)
        self.boot_ticks = _BOOT_TICKS if self.gps is None else _GPS_BOOT_TICKS
        # power up on the mat with the world's clock stopped: no commands or camera before the episode
        try:
            for i in range(self.boot_ticks):
                self._sample(i, boot=True)
            if not self.computer.streaming or "Startup script returned successfully" not in self.computer.log.read_text():
                raise self.computer.failed("did not complete startup")
        except BaseException:
            self.close()
            raise

    def _sample(self, tick, *, boot=False):
        fc = self.computer
        m = fc.protocol
        us = (tick + 1) * 4000
        if boot:
            ax, ay, az, gx, gy, gz = self.noise.normal(0, [.01, .01, .01, .001, .001, .001])
            ax, ay, az = self.sensors["imu"][0].accel_zero + [ax, ay, az + 9.80665]
            gx, gy, gz = self.sensors["imu"][0].gyro_zero + [gx, gy, gz]
        else:
            imu = self.samples["imu"].value
            ax, ay, az = imu["linear_acceleration"]
            gx, gy, gz = imu["angular_velocity"]
        height = float(self.view.pos()[2]) - self.alt0
        # standard-atmosphere pressure in hPa, at the height above where it was switched on
        pressure = 1013.25 * (1 - height / 44330) ** 5.255 + self.noise.normal(0, .003)
        packets = []
        if self.flow and tick % 5 == 0:
            packets += self._ground(us)
        if self.gps is not None:
            packets += self._fixes_due(us, tick, boot)
        if self.airframe.transmitter and tick % _STICKS_EVERY == 0:
            sticks = self.airframe.transmitter
            packets.append(m.rc_channels_encode(us // 1000, len(sticks), *sticks, *[0] * (18 - len(sticks)), 100))
        field, fields = (0., 0., 0.), 0x1fff
        if self.airframe.compass:
            if tick % _COMPASS_EVERY:
                fields &= ~0x1c0
            else:
                rotation = self.data.xmat[self.view.root].reshape(3, 3)
                x, y, z = rotation.T @ self.field + self.field_offset + self.noise.normal(0, _COMPASS_NOISE_G, 3)
                field = x, -y, -z
        packets.append(m.hil_sensor_encode(us, ax, -ay, -az, gx, -gy, -gz, *field, pressure, 0., height, 20., fields))
        # one continuous pack across landings, as the external battery sensor at 10 Hz on the IMU's clock
        charge = (max(0., 1 - self.powered_ticks * _TICK_S / self.airframe.endurance_s)
                  if self.gps is None and tick % 25 == 0 else None)
        self.link.pump(fc, None if boot else self.tick * _TICK_S, charge, self.airframe.cells)
        return fc.exchange(*packets)

    def _ground(self, us):
        """The range to the ground and its motion past the flow camera, which PX4 corrects for the drone's own
        turning."""
        m, reading = self.computer.protocol, self.samples["proximity"].value[0]
        dist, valid = reading["range_m"], reading["hit"]
        nearest, farthest = round(reading["min_range_m"] * 100), round(reading["max_range_m"] * 100)
        # image-plane displacement integrated over a 20 ms exposure, FRD
        rotation = self.data.xmat[self.view.root].reshape(3, 3)
        vx, vy, _ = rotation.T @ self.view.lin_vel()
        gx, gy, gz = rotation.T @ self.view.ang_vel()
        fx, fy = np.array([vy / dist + gx, vx / dist - gy]) * self.flow_scale + self.noise.normal(0, _FLOW_NOISE, 2)
        quality = 240 if valid and max(abs(fx), abs(fy)) < 7.4 else 0
        return [m.distance_sensor_encode(us // 1000, nearest, farthest, round(dist * 100) if valid else farthest + 1,
                                         0, 0, 25, 0),
                m.hil_optical_flow_encode(us, 0, 20000, .02 * fx, .02 * fy, .02 * gx, -.02 * gy, -.02 * gz, 2000,
                                          quality, 0, dist if valid else -1.)]

    def _origin(self):
        """Where on Earth the world's (0, 0, 0) is: latitude, longitude and height."""
        cfg = self.gps or {}
        return tuple(float(cfg.get(f"origin_{name}", value))
                     for name, value in (("lat", 39.1031), ("lon", -84.5120), ("alt", 150.)))

    def _fixes_due(self, us, tick, boot):
        """The receiver's fixes, each of where the drone was `_GPS_LATE` ticks before it arrives."""
        if boot:
            fix = self.sensors["gps"][0].take(self, tick * _TICK_S) if tick % _GPS_EVERY == 0 else None
        else:
            sample = self.samples["gps"]
            fix, self.fix_t = sample.value if sample.t != self.fix_t else None, sample.t
        if fix is not None:
            self.fixes.append((tick + _GPS_LATE, self._fix(us, fix)))
        due = []
        while self.fixes and self.fixes[0][0] <= tick:
            due.append(self.fixes.popleft()[1])
        return due

    def _fix(self, us, fix):
        m, (lat0, lon0, alt0) = self.computer.protocol, self._origin()
        if fix["denied"]:
            return m.hil_gps_encode(us, 0, 0, 0, 0, 65535, 65535, 0, 0, 0, 0, 65535, 0)
        # `Gps` draws a new error for every fix, and a receiver's drifts smoothly: that draw, through two filters
        error, sigma = np.asarray(fix["enu_m"]) - self.view.pos(), fix["sigma_m"]
        keeps = math.exp(-_GPS_EVERY * _TICK_S / _GPS_WANDERS_S)
        if self.fix_error is None:
            self.fix_error, self.fix_pull = error, error / math.sqrt(2)
        else:
            self.fix_pull = keeps * self.fix_pull + math.sqrt(1 - keeps * keeps) * error
            self.fix_error = keeps * self.fix_error + (1 - keeps) * math.sqrt(2) * self.fix_pull
        east, north, up = self.view.pos() + self.fix_error + self.noise.normal(0, .02, 3)
        ve, vn, vu = self.view.lin_vel() + self.noise.normal(0, .05 + .1 * sigma, 3)
        course = round(math.degrees(math.atan2(ve, vn)) % 360 * 100) % 36000
        return m.hil_gps_encode(
            us, 3, round((lat0 + north / 111320) * 1e7),
            round((lon0 + east / (111320 * math.cos(math.radians(lat0)))) * 1e7), round((alt0 + up) * 1000),
            round(100 * max(.5, sigma)), round(100 * max(.8, 1.4 * sigma)), round(100 * math.hypot(ve, vn)),
            round(100 * vn), round(100 * ve), round(-100 * vu), course, max(7, round(17 / fix["hdop"])))

    def pace(self, wait):
        self.wait = wait

    def control(self, t):
        if self.computer is None and self.replay is None:
            return super().control(t)
        if t + 1e-8 < self.tick * _TICK_S:
            return
        if self.replay is not None:
            if self.tick >= len(self.replay):
                raise RuntimeError("PX4 motor log ends before this tick")
            thrust = self.replay[self.tick]
        else:
            if self.wait is not None:
                self.wait(t)
            cmd = self._sample(self.boot_ticks + self.tick)
            if cmd is None or not all(math.isfinite(u) for u in cmd):
                raise RuntimeError("Invalid PX4 actuator frame")
            self._turn(np.clip(cmd, 0., 1.))
            thrust = self.drive.thrust
            self.outputs.append(thrust.copy())
            if np.max(thrust) >= .001:
                self.powered_ticks += 1
        self.data.ctrl[self.drive.ids] = thrust
        if self.airframe.rotor is not None:
            self._blow(thrust)
        self.tick += 1

    def _turn(self, cmd):
        rotor = self.airframe.rotor
        if rotor is None:
            self.drive.thrust += (self.drive.hi * cmd - self.drive.thrust) * (1 - math.exp(-_TICK_S / .025))
            return
        target = rotor.idle_rad_s + cmd * (rotor.max_rad_s - rotor.idle_rad_s) if self.computer.armed else np.zeros(4)
        lag = np.where(target > self.spin, rotor.speeds_up_s, rotor.slows_down_s)
        self.spin += (target - self.spin) * (1 - np.exp(-_TICK_S / lag))
        self.drive.thrust = rotor.thrust_n_s2 * self.spin ** 2

    def _blow(self, thrust):
        """The air's push on each turning propeller, across its shaft: with the body's drag, what makes it lean into the
        wind."""
        rotor, root, d = self.airframe.rotor, self.view.root, self.data
        up = d.xmat[root].reshape(3, 3)[:, 2]
        wind, turning = self.model.opt.wind, self.view.ang_vel()
        drag = np.zeros(6)
        for aid, speed in zip(self.drive.ids, np.sqrt(thrust / rotor.thrust_n_s2)):
            arm = d.site_xpos[self.model.actuator_trnid[aid, 0]] - d.xipos[root]
            air = self.view.lin_vel() + np.cross(turning, arm) - wind
            push = -rotor.drag_n_s2_per_m * speed * (air - up * (up @ air))
            drag += np.concatenate([push, np.cross(arm, push)])
        d.xfrc_applied[root] += drag - self.drag  # beside whatever else pushes it
        self.drag = drag

    def motors_stopped(self):
        if self.computer is None and self.replay is None:
            return super().motors_stopped()
        return bool(np.max(self.data.ctrl[self.drive.ids]) < .001)

    def controlled(self):
        return not self.motors_stopped() or super().controlled()

    def command(self, cmd, t):
        if self.link is not None or self.replay_of is not None:
            return {"ok": False, "error": "Use the PX4 MAVLink interface"}
        return super().command(cmd, t)

    def refuse(self, cmd, capabilities):
        if self.link is not None or self.replay_of is not None:
            return "Use the PX4 MAVLink interface"
        return super().refuse(cmd, capabilities)

    def report(self):
        if self.link is None and self.replay_of is None:
            return {"host": {"link": "direct"}}
        return {"host": {"link": FROM_LOG if self.replay_of else "wire", "log": _LOG, "firmware": "PX4 v1.16.1",
                         "ticks": self.tick, "off": self.computer is not None and self.computer.off}}

    def save(self, out_dir):
        if self.computer is not None:
            np.save(out_dir / _LOG, np.asarray(self.outputs).reshape(-1, 4), allow_pickle=False)
            (out_dir / "px4.log").write_bytes(self.computer.log.read_bytes())

    def close(self):
        if self.computer is not None:
            self.computer.close()
            self.computer = None
