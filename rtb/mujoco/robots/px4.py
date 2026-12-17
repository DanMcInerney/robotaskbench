"""PX4 quad-X. MuJoCo owns contacts and flight, PX4 owns estimation and motor mixing."""
from __future__ import annotations

import math

import numpy as np

from ...core.rng import rng_stream
from ...hosts import FROM_LOG
from ...hosts.px4 import Autopilot
from .imported import ImportedRobot

# DroneBlocks/dexi-fc-params, dexi-3 indoor. The simulated sensors already use body axes.
_INDOOR = dict(EKF2_MULTI_IMU=0, SENS_IMU_MODE=1, EKF2_GPS_CTRL=0, EKF2_OF_CTRL=1,
               EKF2_RNG_CTRL=2, EKF2_MAG_TYPE=5, COM_ARM_WO_GPS=1,
               MC_ROLLRATE_K=.7, MC_PITCHRATE_K=.7, MC_ROLLRATE_D=.003, MC_PITCHRATE_D=.003,
               MC_ROLLRATE_MAX=220, MC_PITCHRATE_MAX=220, MC_YAWRATE_MAX=200, MC_YAW_P=2.8,
               MPC_THR_HOVER=.48, MPC_TKO_RAMP_T=1.5, MPC_XY_VEL_MAX=4, BAT1_N_CELLS=3)
# With range as the height reference in stock v1.16.1, terrain stays invalid and flow never fuses.
# Use the barometer for height and range for terrain. The simulated pressure sensor has no rotor wash.
_SITL = dict(EKF2_HGT_REF=0, EKF2_GND_EFF_DZ=0, SENS_FLOW_MINHGT=.03, IMU_INTEG_RATE=250, EKF2_OF_N_MIN=.05,
             EKF2_OF_N_MAX=.15, EKF2_RNG_NOISE=.02, EKF2_BARO_NOISE=.1, EKF2_OF_DELAY=0,
             EKF2_RNG_DELAY=0, COM_RC_IN_MODE=4, MPC_XY_CRUISE=4, MPC_VEL_MANUAL=4,
             SDLOG_MODE=-1, MAV_SYS_ID=1, SYS_FAILURE_EN=0, SIM_BAT_ENABLE=0)
_BOOT_TICKS = 2250
_LOG = "motors.npy"


class Px4Quad(ImportedRobot):
    computer = None
    wait = None
    replay = None

    @property
    def lag_line_s(self):
        return .15 if self.entity == "robot" else super().lag_line_s

    def start(self, case, seed):
        self.outputs = []
        self.tick = 0
        self.powered_ticks = 0
        if self.replay_of is not None:
            self.replay = np.load(self.replay_of, allow_pickle=False)
            if self.replay.ndim != 2 or self.replay.shape[1] != 4 or not np.isfinite(self.replay).all():
                raise ValueError("Invalid PX4 motor log")
            return
        if self.link is None:
            return  # in-process development scripts use ImportedRobot's control API
        if len(self._rotor_aids) != 4 or not math.isclose(.004 / self.control_dt, round(.004 / self.control_dt)):
            raise ValueError("PX4 requires four site motors and a control interval dividing 4 ms")
        if not all(self.has_sensor(s) for s in ("imu", "rangefinder", "optical_flow")):
            raise ValueError("PX4 indoor flight requires IMU, downward range and optical flow")
        params = {**_INDOOR, **_SITL}
        params["EKF2_GYR_B_NOISE"] = min(.01, math.hypot(.0005, self.imu_bias_drift))
        for i, aid in enumerate(self._rotor_aids):
            site = self.model.actuator_trnid[aid, 0]
            x, y, _ = self.model.site_pos[site] - self.model.body_ipos[self.view.root]
            params[f"CA_ROTOR{i}_PX"] = float(x)
            params[f"CA_ROTOR{i}_PY"] = float(-y)
            params[f"CA_ROTOR{i}_KM"] = -float(self.model.actuator_gear[aid, 5])
        self.link.start(self, case.realism.resolved()["control_delay_ms"])
        self.computer = Autopilot(params)
        self.noise = rng_stream(seed, "px4", self.noise_stream)
        self.alt0 = float(self.view.pos()[2])
        # Power up on the mat with the world's clock stopped. No commands or camera before the episode.
        try:
            for i in range(_BOOT_TICKS):
                self._sample(i, boot=True)
            if not self.computer.streaming or "Startup script returned successfully" not in self.computer.log.read_text():
                raise RuntimeError("PX4 did not complete startup")
        except BaseException:
            self.close()
            raise

    def _sample(self, tick, *, boot=False):
        fc = self.computer
        m = fc.protocol
        us = (tick + 1) * 4000
        if boot:
            ax, ay, az, gx, gy, gz = self.noise.normal(0, [.01, .01, .01, .001, .001, .001])
            ax, ay, az = self._imu_accel_bias + [ax, ay, az + 9.80665]
            gx, gy, gz = self._imu_gyro_bias + [gx, gy, gz]
        else:
            imu = self.samples["imu"].value
            ax, ay, az = imu["linear_acceleration"]
            gx, gy, gz = imu["angular_velocity"]
        height = float(self.view.pos()[2]) - self.alt0
        # Standard-atmosphere pressure in hPa. Never supply a GPS fix or world pose.
        pressure = 1013.25 * (1 - height / 44330) ** 5.255 + self.noise.normal(0, .003)
        packets = []
        if tick % 5 == 0:
            reading = self.samples["proximity"].value[0]
            dist = reading["range_m"]
            valid = reading["hit"]
            packets.append(m.distance_sensor_encode(us // 1000, 2, 500, round(dist * 100) if valid else 501,
                                                    0, 0, 25, 0))
            # Image-plane displacement integrated over a 20 ms exposure, FRD. PX4 compensates rotation.
            rotation = self.data.xmat[self.view.root].reshape(3, 3)
            vx, vy, _ = rotation.T @ self.view.lin_vel()
            gx_flow, gy_flow, gz_flow = rotation.T @ self.view.ang_vel()
            fx, fy = vy / dist + gx_flow, vx / dist - gy_flow
            quality = 240 if valid and max(abs(fx), abs(fy)) < 7.4 else 0
            packets.append(m.hil_optical_flow_encode(us, 0, 20000, .02 * fx, .02 * fy, .02 * gx_flow, -.02 * gy_flow,
                                                     -.02 * gz_flow, 2000, quality, 0, dist if valid else -1.))
        packets.append(m.hil_sensor_encode(us, ax, -ay, -az, gx, -gy, -gz, 0., 0., 0., pressure, 0., height,
                                           20., 0x1fff))
        # Report one continuous pack across landings. Drive the external battery sensor at 10 Hz
        # on the same clock as the IMU. PX4 still owns low-charge and stale-sensor decisions.
        charge = max(0., 1 - self.powered_ticks * .004 / 600) if tick % 25 == 0 else None
        self.link.pump(fc.serial, None if boot else self.tick * .004, charge)
        return fc.exchange(*packets)

    def pace(self, wait):
        self.wait = wait

    def control(self, t):
        if self.computer is None and self.replay is None:
            return super().control(t)
        if t + 1e-8 < self.tick * .004:
            return
        if self.replay is not None:
            if self.tick >= len(self.replay):
                raise RuntimeError("PX4 motor log ends before this tick")
            thrust = self.replay[self.tick]
        else:
            if self.wait is not None:
                self.wait(t)
            cmd = self._sample(_BOOT_TICKS + self.tick)
            if cmd is None or not all(math.isfinite(u) for u in cmd):
                raise RuntimeError("Invalid PX4 actuator frame")
            target = self._rotor_hi * np.clip(cmd, 0., 1.)
            self._motor_thrust += (target - self._motor_thrust) * (1 - math.exp(-.004 / .025))
            thrust = self._motor_thrust
            self.outputs.append(thrust.copy())
            if np.max(thrust) >= .001:
                self.powered_ticks += 1
        self.data.ctrl[self._rotor_aids] = thrust
        self.tick += 1

    def motors_stopped(self):
        if self.computer is None and self.replay is None:
            return super().motors_stopped()
        return bool(np.max(self.data.ctrl[self._rotor_aids]) < .001)

    def _controlled(self):
        return not self.motors_stopped() or super()._controlled()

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
        return {"host": {"link": FROM_LOG if self.replay_of else "wire", "log": _LOG,
                         "firmware": "PX4 v1.16.1", "ticks": self.tick}}

    def save(self, out_dir):
        if self.computer is not None:
            np.save(out_dir / _LOG, np.asarray(self.outputs).reshape(-1, 4), allow_pickle=False)
            (out_dir / "px4.log").write_bytes(self.computer.log.read_bytes())

    def close(self):
        if self.computer is not None:
            self.computer.close()
            self.computer = None
