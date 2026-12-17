"""Thread-safe in-process hardware bus relays for zero-Docker `direct_dev` adapters (`so101`, `lekiwi`, `b601`)."""

from __future__ import annotations

import json
import math

import numpy as np

from ...kits import sts3215
from ...kits.lerobot_relay import PERIOD_S
from .arm_ik import ARM, GRIP

_RESOLUTION = 4096


def _to_value(cal: dict, name: str, steps: int, *, is_grip: bool) -> float:
    c = cal[name]
    if is_grip:
        bounded = min(c["range_max"], max(c["range_min"], steps))
        span = max(1, c["range_max"] - c["range_min"])
        return (bounded - c["range_min"]) / span * 100.0
    return (steps - (c["range_min"] + c["range_max"]) / 2.0) * 360.0 / (_RESOLUTION - 1)


def _to_steps(cal: dict, name: str, value: float, *, is_grip: bool) -> int:
    c = cal[name]
    if is_grip:
        return int(round(value / 100.0 * (c["range_max"] - c["range_min"]) + c["range_min"]))
    return int(round(value * (_RESOLUTION - 1) / 360.0 + (c["range_min"] + c["range_max"]) / 2.0))


def _configure_lerobot_arm_servo(servo: sts3215.Servo, *, is_grip: bool) -> None:
    """Apply LeRobot 0.6.1 `SO101Follower.configure()` / `LeKiwi.configure()` hardware register limits.

    Ensures zero-Docker fast/gym/prove runs match sealed real-hardware grip strength, servo compliance (P=16),
    current limits (1.625 A on gripper), and 25% stall-overload foldback under `physics: calibrated`.
    """
    servo.mem[sts3215.MAX_ACCELERATION] = servo.mem[sts3215.ACCELERATION] = 254
    servo.mem[sts3215.P_COEFFICIENT] = 16
    servo.mem[22] = 32  # D_Coefficient
    servo.mem[23] = 0   # I_Coefficient
    if is_grip:
        servo.put(sts3215.MAX_TORQUE_LIMIT, 2, 500)      # 50% PWM ceiling
        servo.put(sts3215.TORQUE_LIMIT, 2, 500)
        servo.put(sts3215.PROTECTION_CURRENT, 2, 250)    # 250 * 6.5 mA = 1.625 A
        servo.mem[sts3215.OVERLOAD_TORQUE] = 25          # 25% continuous overload trip


def _set_pos_servo(servo: sts3215.Servo, steps: int) -> None:
    servo.mem[sts3215.MODE] = 0
    servo.mem[sts3215.TORQUE] = 1
    servo.put(sts3215.GOAL_POS, 2, sts3215.sign_magnitude(int(steps), 15))


def _set_vel_servo(servo: sts3215.Servo, ticks_s: int) -> None:
    servo.mem[sts3215.MODE] = 1
    servo.mem[sts3215.TORQUE] = 1
    servo.put(sts3215.GOAL_VEL, 2, sts3215.sign_magnitude(int(ticks_s), 15))


class DirectSO101Relay:
    """In-process LeRobot SO-101 follower relay driving `kit.servos` directly."""

    def __init__(self, kit):
        self.kit = kit
        self.cal = kit.calibration()
        self.names = (*ARM, GRIP)
        self.pending: dict[str, float] = {}
        self.out = b""
        self.due_s = 0.0
        self.sent = 0
        self.lost = 0

    def connect(self) -> None:
        # Mirror LeRobot SO101Follower.configure() + enable torque at present positions
        self.kit.arm_servos.sense()
        for name in self.names:
            sid = self.cal[name]["id"]
            sv = self.kit.servos[sid]
            _configure_lerobot_arm_servo(sv, is_grip=(name == GRIP))
            pos = sv.present()[0]
            _set_pos_servo(sv, pos)
        self._emit_obs()

    def _emit_obs(self) -> None:
        obs = {}
        for name in self.names:
            sid = self.cal[name]["id"]
            pos = self.kit.servos[sid].present()[0]
            obs[f"{name}.pos"] = float(_to_value(self.cal, name, pos, is_grip=(name == GRIP)))
        self.out += (json.dumps(obs) + "\n").encode("utf-8")

    def tick(self, t: float) -> None:
        if t < self.due_s - 1e-9:
            return
        self.due_s += PERIOD_S * max(1, math.floor((t - self.due_s) / PERIOD_S) + 1)
        if self.pending:
            for k, v in self.pending.items():
                if k.endswith(".pos"):
                    name = k[:-4]
                    if name in self.cal:
                        sid = self.cal[name]["id"]
                        _set_pos_servo(self.kit.servos[sid], _to_steps(self.cal, name, float(v), is_grip=(name == GRIP)))
            self.pending.clear()
        self._emit_obs()

    def send(self, line: bytes) -> str | None:
        self.pending.update(json.loads(line))
        self.sent += 1
        return None

    def take(self) -> bytes:
        out, self.out = self.out, b""
        return out

    def flush(self) -> None:
        return None

    def report(self) -> dict:
        return {"sent": self.sent, "lost": self.lost}

    def close(self) -> None:
        return None


class DirectLeKiwiRelay:
    """In-process LeRobot LeKiwi host relay driving `kit.servos` (6 arm + 3 omniwheels) directly."""

    def __init__(self, kit):
        from ...robots.lekiwi.kit import KIN, STEPS_PER_DEG, WHEEL_IDS, WHEEL_R, body_from_wheels

        self.kit = kit
        self.cal = kit.calibration()
        self.arm_names = tuple(f"arm_{n}" for n in (*ARM, GRIP))
        self._kin = KIN
        self._wheel_r = WHEEL_R
        self._steps_per_deg = STEPS_PER_DEG
        self._wheel_ids = WHEEL_IDS
        self._body_from_wheels = body_from_wheels
        self.pending: dict[str, float] = {}
        self.out = b""
        self.due_s = 0.0
        self.last_base_t = 0.0
        self.sent = 0
        self.lost = 0

    def connect(self) -> None:
        self.kit.sense_servos(self.kit.servos)
        for name in self.arm_names:
            sid = self.cal[name]["id"]
            sv = self.kit.servos[sid]
            _configure_lerobot_arm_servo(sv, is_grip=(name == f"arm_{GRIP}"))
            pos = sv.present()[0]
            _set_pos_servo(sv, pos)
        for sid in self._wheel_ids:
            sv = self.kit.servos[sid]
            sv.mem[sts3215.MAX_ACCELERATION] = sv.mem[sts3215.ACCELERATION] = 254
            _set_vel_servo(sv, 0)
        self._emit_obs()

    def _emit_obs(self) -> None:
        obs: dict[str, float] = {}
        for name in self.arm_names:
            sid = self.cal[name]["id"]
            pos = self.kit.servos[sid].present()[0]
            obs[f"{name}.pos"] = float(_to_value(self.cal, name, pos, is_grip=(name == f"arm_{GRIP}")))
        raw_vel = np.array([self.kit.servos[sid].present()[1] for sid in self._wheel_ids], dtype=float)
        vx, vy, th_deg = self._body_from_wheels(raw_vel)
        obs["x.vel"], obs["y.vel"], obs["theta.vel"] = float(vx), float(vy), float(th_deg)
        self.out += (json.dumps(obs) + "\n").encode("utf-8")

    def tick(self, t: float) -> None:
        if t < self.due_s - 1e-9:
            return
        self.due_s += PERIOD_S * max(1, math.floor((t - self.due_s) / PERIOD_S) + 1)
        if self.pending:
            for k, v in self.pending.items():
                if k.endswith(".pos"):
                    name = k[:-4]
                    if name in self.cal:
                        sid = self.cal[name]["id"]
                        _set_pos_servo(
                            self.kit.servos[sid],
                            _to_steps(self.cal, name, float(v), is_grip=(name == f"arm_{GRIP}")),
                        )
            if any(k in self.pending for k in ("x.vel", "y.vel", "theta.vel")):
                vx = float(self.pending.get("x.vel", 0.0))
                vy = float(self.pending.get("y.vel", 0.0))
                th = math.radians(float(self.pending.get("theta.vel", 0.0)))
                wheel_lin = self._kin @ np.array([vx, vy, th], dtype=float)
                raw_f = np.degrees(wheel_lin / self._wheel_r) * self._steps_per_deg
                # Mirror real LeRobot 0.6.1 lekiwi_host proportional max_raw = 3000 scaling (prevents 4x overspeed & 15-bit overflow)
                max_abs = float(np.max(np.abs(raw_f)))
                if max_abs > 3000.0:
                    raw_f = raw_f * (3000.0 / max_abs)
                raw = np.round(raw_f).astype(int)
                for sid, r in zip(self._wheel_ids, raw):
                    _set_vel_servo(self.kit.servos[sid], int(r))
                self.last_base_t = t
            self.pending.clear()
        if t - self.last_base_t > 0.5:
            for sid in self._wheel_ids:
                _set_vel_servo(self.kit.servos[sid], 0)
        self._emit_obs()

    def send(self, line: bytes) -> str | None:
        self.pending.update(json.loads(line))
        self.sent += 1
        return None

    def take(self) -> bytes:
        out, self.out = self.out, b""
        return out

    def flush(self) -> None:
        return None

    def report(self) -> dict:
        return {"sent": self.sent, "lost": self.lost}

    def close(self) -> None:
        return None


class DirectB601Relay:
    """Thread-safe in-process Damiao bus relay for `b601` (MIT mode for arm + FORCE_POS for gripper)."""

    def __init__(self, kit):
        from ...kits import damiao as dm
        from ...robots.b601.body import (
            GRIP_SPEED_DEG_S,
            GRIP_TORQUE_RATIO,
            GRIPPER,
            JOINTS,
            KD,
            KD_MAX,
            KP,
            LIMITS_DEG,
            PROTOCOL_TMAX_4310,
        )

        self.kit = kit
        self._dm = dm
        self._joints = JOINTS
        self._gripper = GRIPPER
        self._names = (*JOINTS, GRIPPER)
        self._kp = KP
        self._kd = KD
        self._kd_max = KD_MAX
        self._limits = LIMITS_DEG
        self._grip_vel = math.radians(GRIP_SPEED_DEG_S)
        self._grip_tau = GRIP_TORQUE_RATIO * PROTOCOL_TMAX_4310
        self.pending: dict[str, float] = {}
        self.out = b""
        self.due_s = 0.0
        self.count = 0
        self.sent = 0
        self.lost = 0

    def _write_motor(self, idx: int, name: str, target_deg: float) -> None:
        _, _, _, _, _, mem = self.kit.motors[idx]
        lo, hi = self._limits[name]
        clamped_rad = math.radians(max(lo, min(hi, float(target_deg))))
        self.count += 1
        if name == self._gripper:
            cmd = self._dm.Command(
                phase=self._dm.Following(self._dm.FORCE_POS),
                epoch=1,
                count=self.count,
                force_pos=(clamped_rad, self._grip_vel, self._grip_tau),
            )
        else:
            cmd = self._dm.Command(
                phase=self._dm.Following(self._dm.MIT),
                epoch=1,
                count=self.count,
                mit=(clamped_rad, 0.0, float(self._kp[name]), float(min(self._kd[name], self._kd_max)), 0.0),
            )
        mem[0:self._dm.COMMAND.size] = cmd.pack()

    def connect(self) -> None:
        self.kit.sense_body()
        for idx, (name, (_, qa, _, gear, _, _)) in enumerate(zip(self._names, self.kit.motors)):
            cur_deg = math.degrees(gear * float(self.kit.data.qpos[qa]))
            self._write_motor(idx, name, cur_deg)
        self._emit_obs()

    def _emit_obs(self) -> None:
        obs = {}
        for name, (_, qa, _, gear, _, _) in zip(self._names, self.kit.motors):
            obs[f"{name}.pos"] = round(math.degrees(gear * float(self.kit.data.qpos[qa])), 4)
        self.out += (json.dumps(obs) + "\n").encode("utf-8")

    def tick(self, t: float) -> None:
        if t < self.due_s - 1e-9:
            return
        self.due_s += PERIOD_S * max(1, math.floor((t - self.due_s) / PERIOD_S) + 1)
        if self.pending:
            for idx, name in enumerate(self._names):
                k = f"{name}.pos"
                if k in self.pending:
                    self._write_motor(idx, name, float(self.pending[k]))
            self.pending.clear()
        self._emit_obs()

    def send(self, line: bytes) -> str | None:
        self.pending.update(json.loads(line))
        self.sent += 1
        return None

    def take(self) -> bytes:
        out, self.out = self.out, b""
        return out

    def flush(self) -> None:
        return None

    def report(self) -> dict:
        return {"sent": self.sent, "lost": self.lost}

    def close(self) -> None:
        return None
