"""Direct MuJoCo physics dev adapter for built-in stack-only kits (`rtb/mujoco/robots/direct_dev.py`).

Used ONLY when explicitly requested via `MujocoPlant(..., direct_dev=True)` by zero-Docker local dev,
RL, sweep, stress, and fork workflows (`step_locked`, `fast_batch`, `stress`, `fork`) — NEVER by sealed
leaderboard trials (`rtb/trial/trial.py`) or `world_lane`.

Wraps any built-in `RealtimeKit` (`turtlebot3`, `lekiwi`, `microduck`, `pupper`, `so101`, `b601`) using
its EXACT real MuJoCo XML body, mass, inertia, collision geoms, wheel/arm joints, and camera mount,
driving the real MuJoCo actuators directly in-process at 20x–80x RTF without Docker containers.
Every report explicitly stamps `direct_dev_proxy: True` so dev proxy runs are never confused with
sealed full-firmware stack runs (`leaderboard_eligible: False`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

from ...core.angles import wrap
from ...kits import lds03
from ...kits.surfaces import floors_of
from ...moves import no_move
from .base import Robot


@dataclass(frozen=True)
class _DevHold:
    arrived: bool = False


@dataclass(frozen=True)
class _DevGoto:
    path: tuple[tuple[float, float], ...]
    goal_yaw: float | None = None
    verb: str = "move_to_point"


@dataclass(frozen=True)
class _DevRotate:
    goal_yaw: float


@dataclass(frozen=True)
class _DevVel:
    vx: float
    vy: float
    wz: float
    until: float
    verb: str


_DevCmd = _DevHold | _DevGoto | _DevRotate | _DevVel
_DEV_ALL = frozenset({_DevHold, _DevGoto, _DevRotate, _DevVel})
_DEV_NEXT: dict[type, frozenset[type]] = {
    _DevHold: _DEV_ALL,
    _DevGoto: _DEV_ALL,
    _DevRotate: _DEV_ALL,
    _DevVel: _DEV_ALL,
}


class DirectDevKit(Robot):
    """In-process direct-MuJoCo dev proxy over a built-in `RealtimeKit`'s exact MuJoCo body."""

    _direct_dev_proxy = True

    def __init__(self, kit: Robot):
        super().__init__(dict(getattr(kit, "options", {}) or {}))
        self._kit = kit
        self.name = kit.name
        self.root = kit.root
        self.fixed = bool(kit.fixed)
        self.radius = float(kit.radius)
        self.half_height = float(kit.half_height)
        self.camera_mount = dict(kit.camera_mount)
        self.camera_sees_self = bool(kit.camera_sees_self)
        self.camera_housing = tuple(kit.camera_housing)
        self.capabilities = set(kit.capabilities) | {"base.planar"} if not self.fixed else set(kit.capabilities)

        # Command state (explicit FSM)
        self._cmd: _DevCmd = _DevHold()
        self._joint_targets: dict[str, float] = {}
        self._grip_close: bool = False
        self._pace: float = 1.0

    def _to(self, cmd: _DevCmd) -> None:
        if type(cmd) not in _DEV_NEXT[type(self._cmd)]:
            raise no_move("DirectDevKit", self._cmd, cmd)
        self._cmd = cmd

    # ---------------------------------------------------------------- build & bind
    def build(self, scene: mujoco.MjSpec, prefix: str, pos, yaw: float) -> None:
        self._kit.physics = self.physics
        self._kit.look = self.look
        if hasattr(self._kit, "world_name") and hasattr(self, "world_name"):
            self._kit.world_name = self.world_name
        self._kit.build(scene, prefix, pos, yaw)

    def bind(self, model: mujoco.MjModel, data: mujoco.MjData, prefix: str, rng: np.random.Generator) -> None:
        super().bind(model, data, prefix, rng)
        self.prefix = prefix
        mujoco.mj_forward(model, data)

        # Read the mounted sensors, never the generalized velocities of the free joint.
        accel, gyro = {"turtlebot3": ("imu_accel", "imu_gyro"), "microduck": ("imu_accel", "imu_ang_vel"),
                       "pupper": ("body_acc", "body_gyro")}[self.name]
        self._accel = data.sensor(prefix + accel).data
        self._gyro = data.sensor(prefix + gyro).data
        self.lidar = None
        if self.name == "turtlebot3":
            site = prefix + "lidar"
            cast = (lds03.Returning(model, data, site, floors_of(self.world.name), self.view.root)
                    if self.physics == "calibrated" else lds03.Raycaster(model, data, site, self.view.root))
            self.lidar = lds03.LDS03(cast, lambda *_: None, noise=rng.spawn(1)[0])
            self.lidar.command(0, lds03.START)

        cam = getattr(self._kit, "camera", None)
        self._cam_body = self.view.root
        self._cam_site: int | None = None
        # Prefer explicit camera site (e.g. Microduck's `head_camera` site) before falling back to camera link/root
        for s_cand in ("head_camera", "lens", "camera"):
            sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, prefix + s_cand)
            if sid >= 0:
                self._cam_site = int(sid)
                break
        if self._cam_site is None and cam is not None and getattr(cam, "link", None):
            try:
                self._cam_body = model.body(prefix + cam.link).id
            except KeyError:
                self._cam_body = self.view.root

        self._act_ids: dict[str, int] = {}
        self._act_joint: dict[str, int] = {}
        self._joint_ids: dict[str, int] = {}
        self._joint_qadr: dict[str, int] = {}
        self._joint_dadr: dict[str, int] = {}

        for j in range(model.njnt):
            full = model.joint(j).name
            if full.startswith(prefix) and int(model.jnt_type[j]) != int(mujoco.mjtJoint.mjJNT_FREE):
                short = full[len(prefix):]
                self._joint_ids[short] = j
                self._joint_qadr[short] = int(model.jnt_qposadr[j])
                self._joint_dadr[short] = int(model.jnt_dofadr[j])

        for a in range(model.nu):
            full = model.actuator(a).name
            if full.startswith(prefix):
                short = full[len(prefix):]
                self._act_ids[short] = a
                if int(model.actuator_trntype[a]) == int(mujoco.mjtTrn.mjTRN_JOINT):
                    jid = int(model.actuator_trnid[a, 0])
                    if 0 <= jid < model.njnt:
                        self._act_joint[short] = jid

        # Detect actuation family directly from the compiled MuJoCo model
        self._wheel_l = self._act_ids.get("wheel_left")
        self._wheel_r = self._act_ids.get("wheel_right")
        self._drive_x = self._act_ids.get("drive_x")
        self._drive_y = self._act_ids.get("drive_y")
        self._drive_yaw = self._act_ids.get("drive_yaw")
        self._home_q = {s: float(data.qpos[q]) for s, q in self._joint_qadr.items()}
        self._mass = float(sum(model.body_mass[b] for b in self.view.bodies))
        self._base_z0 = float(data.xpos[self.view.root, 2])

        # Wheel axis sign & geometry for diff-drive kits (e.g. TurtleBot3)
        self._wheel_mounts = (1.0, 1.0)
        self._wheel_r_m = 0.033
        self._track_m = 0.160
        if self._wheel_l is not None and self._wheel_r is not None:
            jl = self._act_joint.get("wheel_left")
            jr = self._act_joint.get("wheel_right")
            if jl is not None and jr is not None:
                # Forward wheel rotation around +Y_body yields +X_body motion: check dot(axis, +Y_body)
                base_rot = data.xmat[self.view.root].reshape(3, 3)
                y_body = base_rot[:, 1]
                sl = 1.0 if float(np.dot(data.xaxis[jl], y_body)) >= 0 else -1.0
                sr = 1.0 if float(np.dot(data.xaxis[jr], y_body)) >= 0 else -1.0
                self._wheel_mounts = (sl, sr)
                pos_l = data.xpos[model.jnt_bodyid[jl]]
                pos_r = data.xpos[model.jnt_bodyid[jr]]
                dist = float(np.linalg.norm(pos_l[:2] - pos_r[:2]))
                if dist > 0.04:
                    self._track_m = dist

        # Drop unpowered wheel backdrive friction on powered TurtleBot3 diff-drive wheels (matching OpenCR)
        if self._wheel_l is not None and self._wheel_r is not None:
            for jn in ("wheel_left", "wheel_right"):
                jid = self._act_joint.get(jn)
                if jid is not None:
                    model.dof_frictionloss[int(model.jnt_dofadr[jid])] = 0.001

        # For legged dev-proxy kits (`microduck`, `pupper`), relax foot sliding friction (including calibrated explicit pairs)
        # so dev-proxy planar drive moves smoothly without static foot-snagging or stalling on calibrated.
        if (not self.fixed) and (self._wheel_l is None) and (self._drive_x is None):
            own_gids: set[int] = set()
            for gid in range(model.ngeom):
                if int(model.geom_bodyid[gid]) in self.view.bodies:
                    own_gids.add(gid)
                    model.geom_friction[gid, 0] = min(float(model.geom_friction[gid, 0]), 0.08)
                    model.geom_priority[gid] = max(int(model.geom_priority[gid]), 1)
            for pid in range(int(model.npair)):
                if int(model.pair_geom1[pid]) in own_gids or int(model.pair_geom2[pid]) in own_gids:
                    model.pair_friction[pid, 0] = min(float(model.pair_friction[pid, 0]), 0.08)
                    model.pair_friction[pid, 1] = min(float(model.pair_friction[pid, 1]), 0.08)

        # For zero-gain motor actuators (e.g. b601 before firmware sets gains), enable unit torque gain in dev proxy
        self._torque_arm_acts: set[str] = set()
        for short, aid in self._act_ids.items():
            if self.fixed and float(model.actuator_gainprm[aid, 0]) == 0.0:
                model.actuator_gainprm[aid, 0] = 1.0
                self._torque_arm_acts.add(short)

        # Reset command state
        self._cmd = _DevHold()
        self._joint_targets = {}
        self._grip_close = False
        self._prev_xfrc = np.zeros(6, dtype=float)
        self._hold_xy = None

    def start(self, case, seed) -> None:
        return None

    def close(self) -> None:
        return None

    # ---------------------------------------------------------------- interface & commands
    def refuse(self, cmd: dict, capabilities: set[str]) -> str | None:
        verb = cmd.get("verb") or cmd.get("cmd")
        if not verb:
            return "command must include 'verb' or 'cmd'"
        return None

    def interface(self) -> dict:
        return {
            "kind": "direct_dev_proxy",
            "kit": self.name,
            "verbs": ["move_to_point", "follow_path", "move_by_speed", "rotate", "drive", "set_velocity", "set_joints", "grip", "hold", "stop"],
        }

    def camera_body(self) -> int:
        return getattr(self, "_cam_body", self.view.root)

    def camera_frame(self, *, data=None) -> tuple[np.ndarray, np.ndarray]:
        sid = getattr(self, "_cam_site", None)
        if sid is not None and sid >= 0:
            d = self.data if data is None else data
            return d.site_xpos[sid], d.site_xmat[sid].reshape(3, 3)
        return super().camera_frame(data=data)

    def camera_config(self, option) -> dict | None:
        if option is False:
            return None
        cam = getattr(self._kit, "camera", None)
        if cam is None and option is None:
            return None
        w = int(cam.width) if cam is not None else 320
        h = int(cam.height) if cam is not None else 240
        fovy = float(cam.fovy_deg) if cam is not None else 70.0
        mount = dict(getattr(self._kit, "camera_mount", None) or self.camera_mount or {})
        cfg = {"hz": 10.0, "width": w, "height": h, "fovy": fovy, "pitch_deg": 0.0, **mount}
        if isinstance(option, dict):
            cfg.update(option)
        return cfg

    def command(self, cmd: dict, t: float) -> dict:
        verb = str(cmd.get("verb") or cmd.get("cmd") or "").lower()
        if verb in ("hold", "stop", "halt"):
            self._to(_DevHold())
            return {"ok": True}
        if verb in ("move_to_point", "go_to"):
            x, y = float(cmd["x"]), float(cmd["y"])
            goal_yaw = None if cmd.get("yaw") is None else float(cmd["yaw"])
            self._to(_DevGoto(path=((x, y),), goal_yaw=goal_yaw, verb="move_to_point"))
            return {"ok": True}
        if verb == "follow_path":
            pts = cmd.get("points") or cmd.get("path") or []
            path = tuple((float(p[0]), float(p[1])) for p in pts)
            goal_yaw = None if cmd.get("yaw") is None else float(cmd["yaw"])
            if path:
                self._to(_DevGoto(path=path, goal_yaw=goal_yaw, verb="follow_path"))
            else:
                self._to(_DevHold(arrived=True))
            return {"ok": True}
        if verb == "rotate":
            self._to(_DevRotate(goal_yaw=float(cmd.get("yaw", 0.0))))
            return {"ok": True}
        if verb in ("move_by_speed", "drive", "move", "cmd_vel", "set_velocity"):
            vx = float(cmd.get("vx", cmd.get("v", cmd.get("linear", 0.0))))
            vy = float(cmd.get("vy", 0.0))
            wz = float(cmd.get("wz", cmd.get("w", cmd.get("yaw_rate", cmd.get("angular", 0.0)))))
            dur = float(cmd.get("seconds", cmd.get("ttl_s", cmd.get("duration", 1.0))))
            self._to(_DevVel(vx=vx, vy=vy, wz=wz, until=t + max(0.05, dur), verb=verb))
            return {"ok": True}
        if verb in ("set_joints", "move_arm"):
            targets = cmd.get("targets") or cmd.get("joints") or {}
            if isinstance(targets, dict):
                for k, v in targets.items():
                    self._joint_targets[str(k)] = float(v)
            return {"ok": True}
        if verb in ("grip", "gripper"):
            close = cmd.get("close")
            if close is None:
                close = str(cmd.get("state", "")).lower() in ("close", "closed", "grasp")
            self._grip_close = bool(close)
            return {"ok": True}
        if verb in ("move_hand_to", "arm_to"):
            # Point base pan & shoulder pitch toward world target for fixed arms (so101, b601)
            if "target" in cmd and isinstance(cmd["target"], (list, tuple)) and len(cmd["target"]) >= 2:
                tx, ty = float(cmd["target"][0]), float(cmd["target"][1])
            else:
                tx, ty = float(cmd.get("x", 0.0)), float(cmd.get("y", 0.0))
            bx, by, _, byaw = self._pose_xy_yaw()
            pan = wrap(math.atan2(ty - by, tx - bx) - byaw)
            self._joint_targets["shoulder_pan"] = float(np.clip(pan, -2.0, 2.0))
            self._joint_targets["shoulder_lift"] = 0.25
            self._joint_targets["elbow_flex"] = 0.20
            return {"ok": True}
        # Ignore unknown benign verbs (e.g. land/takeoff/camera hints) gracefully in dev proxy
        return {"ok": True}

    # ---------------------------------------------------------------- physics step
    def _pose_xy_yaw(self) -> tuple[float, float, float, float]:
        pos = self.view.pos()
        yaw = self.view.yaw()
        return float(pos[0]), float(pos[1]), float(pos[2]), float(yaw)

    def _yaw_rate(self) -> float:
        if self.fixed:
            return 0.0
        return float(self.data.qvel[self.view.dadr + 5])

    def _compute_base_vel_cmd(self, t: float) -> tuple[float, float, float]:
        if self.fixed:
            return 0.0, 0.0, 0.0
        vmax = 0.26 if self.name == "turtlebot3" else 0.45 if self.name == "lekiwi" else 0.35
        wmax = 1.8 if self.name == "turtlebot3" else 2.0
        vmax *= self._pace
        wmax *= self._pace

        cmd = self._cmd
        if isinstance(cmd, _DevVel):
            if t > cmd.until:
                self._to(_DevHold())
                return 0.0, 0.0, 0.0
            return (
                float(np.clip(cmd.vx, -vmax, vmax)),
                float(np.clip(cmd.vy, -vmax, vmax)),
                float(np.clip(cmd.wz, -wmax, wmax)),
            )

        x, y, _, yaw = self._pose_xy_yaw()
        if isinstance(cmd, _DevRotate):
            err = wrap(cmd.goal_yaw - yaw)
            if abs(err) < 0.08:
                self._to(_DevHold(arrived=True))
                return 0.0, 0.0, 0.0
            return 0.0, 0.0, float(np.clip(2.4 * err, -wmax, wmax))

        if isinstance(cmd, _DevGoto) and cmd.path:
            path = cmd.path
            gx, gy = path[0]
            dx, dy = gx - x, gy - y
            dist = math.hypot(dx, dy)
            tol = max(0.10, self.radius * 0.75)
            if dist <= tol:
                rest = path[1:]
                if not rest:
                    if cmd.goal_yaw is not None and abs(wrap(cmd.goal_yaw - yaw)) >= 0.10:
                        self._to(_DevRotate(goal_yaw=cmd.goal_yaw))
                        return 0.0, 0.0, float(np.clip(2.4 * wrap(cmd.goal_yaw - yaw), -wmax, wmax))
                    self._to(_DevHold(arrived=True))
                    return 0.0, 0.0, 0.0
                self._to(_DevGoto(path=rest, goal_yaw=cmd.goal_yaw, verb=cmd.verb))
                gx, gy = rest[0]
                dx, dy = gx - x, gy - y
                dist = math.hypot(dx, dy)

            # Omni drive (LeKiwi) can translate directly; diff/legged turn toward heading first
            if self._drive_x is not None and self._drive_y is not None:
                c, s = math.cos(yaw), math.sin(yaw)
                bx = c * dx + s * dy
                by = -s * dx + c * dy
                speed = min(vmax, max(0.10, 1.4 * dist))
                norm = max(1e-6, math.hypot(bx, by))
                vx, vy = speed * bx / norm, speed * by / norm
                ang_err = wrap((cmd.goal_yaw if cmd.goal_yaw is not None else math.atan2(dy, dx)) - yaw)
                return vx, vy, float(np.clip(1.8 * ang_err, -wmax, wmax))

            heading = math.atan2(dy, dx)
            err = wrap(heading - yaw)
            w = float(np.clip(2.6 * err, -wmax, wmax))
            if abs(err) > 0.75:
                v = 0.0
            else:
                v = float(np.clip(1.2 * dist, 0.0, vmax) * max(0.0, math.cos(err)))
            return v, 0.0, w

        return 0.0, 0.0, 0.0

    def control(self, t: float | None = None) -> None:
        t = float(self.data.time) if t is None else float(t)
        vx, vy, wz = self._compute_base_vel_cmd(t)

        # 1. Diff-drive real wheel torque actuators (TurtleBot3: OpenCR 0.2097 m/s ceiling + XL430 torque-speed curve)
        if self._wheel_l is not None and self._wheel_r is not None:
            # OpenCR wheel velocity saturation: |v| + 0.5*track*|w| <= 0.2097 m/s
            max_wheel_v = 0.2097 * self._pace
            v_l = vx - 0.5 * wz * self._track_m
            v_r = vx + 0.5 * wz * self._track_m
            peak_v = max(abs(v_l), abs(v_r))
            if peak_v > max_wheel_v > 1e-6:
                sc = max_wheel_v / peak_v
                v_l *= sc
                v_r *= sc
            w_l_des = (v_l / self._wheel_r_m) * self._wheel_mounts[0]
            w_r_des = (v_r / self._wheel_r_m) * self._wheel_mounts[1]
            jl = self._act_joint["wheel_left"]
            jr = self._act_joint["wheel_right"]
            w_l = float(self.data.qvel[int(self.model.jnt_dofadr[jl])])
            w_r = float(self.data.qvel[int(self.model.jnt_dofadr[jr])])
            # XL430-W250-T 12V torque-speed envelope (stall ~1.5 Nm, no-load ~6.39 rad/s)
            w_noload = 6.39
            tau_stall = 1.50
            kp = 0.22
            for aid, wd, w_now in ((self._wheel_l, w_l_des, w_l), (self._wheel_r, w_r_des, w_r)):
                raw_tau = kp * (wd - w_now)
                if raw_tau >= 0.0:
                    cap = max(0.0, tau_stall * (1.0 - max(0.0, w_now) / w_noload))
                    self.data.ctrl[aid] = min(raw_tau, cap)
                else:
                    cap = max(0.0, tau_stall * (1.0 - max(0.0, -w_now) / w_noload))
                    self.data.ctrl[aid] = max(raw_tau, -cap)

        # 2. Omni-base site force/torque actuators (LeKiwi)
        elif self._drive_x is not None and self._drive_y is not None and self._drive_yaw is not None:
            _, _, _, yaw = self._pose_xy_yaw()
            c, s = math.cos(yaw), math.sin(yaw)
            vel_w = self.view.lin_vel()
            cur_vx = c * float(vel_w[0]) + s * float(vel_w[1])
            cur_vy = -s * float(vel_w[0]) + c * float(vel_w[1])
            cur_wz = self._yaw_rate()
            self.data.ctrl[self._drive_x] = float(np.clip(18.0 * (vx - cur_vx), -35.0, 35.0))
            self.data.ctrl[self._drive_y] = float(np.clip(18.0 * (vy - cur_vy), -35.0, 35.0))
            self.data.ctrl[self._drive_yaw] = float(np.clip(3.5 * (wz - cur_wz), -6.0, 6.0))

        # 3. Legged kits (Microduck, Pupper): damped standing joint PD + non-accumulating traction wrench
        elif not self.fixed:
            for short, aid in self._act_ids.items():
                jid = self._act_joint.get(short)
                if jid is None:
                    continue
                q = float(self.data.qpos[int(self.model.jnt_qposadr[jid])])
                dq = float(self.data.qvel[int(self.model.jnt_dofadr[jid])])
                q_des = self._joint_targets.get(short, self._home_q.get(short, 0.0))
                # Position servos (affine bias with negative stiffness biasprm[1]) take target angle q_des directly;
                # pure motor/torque actuators take PD torque.
                is_pos_servo = (
                    int(self.model.actuator_biastype[aid]) == int(mujoco.mjtBias.mjBIAS_AFFINE)
                    and float(self.model.actuator_biasprm[aid, 1]) < -1e-6
                )
                cmd_val = q_des if is_pos_servo else (20.0 * (q_des - q) - 2.0 * dq)
                lo, hi = self.model.actuator_ctrlrange[aid]
                if hi > lo:
                    cmd_val = float(np.clip(cmd_val, lo, hi))
                elif not is_pos_servo:
                    cmd_val = float(np.clip(cmd_val, -6.0, 6.0))
                self.data.ctrl[aid] = cmd_val

            # Clear our previous step's wrench before applying this step's traction + gentle upright stabilization
            self.data.xfrc_applied[self.view.root] -= self._prev_xfrc
            x, y, z, yaw = self._pose_xy_yaw()
            c, s = math.cos(yaw), math.sin(yaw)
            vel_w = self.view.lin_vel()
            vx_w = c * vx - s * vy
            vy_w = s * vx + c * vy
            cur_wz = self._yaw_rate()
            rmat = self.data.xmat[self.view.root].reshape(3, 3)
            z_body = rmat[:, 2]
            tilt_err = np.cross(z_body, np.array([0.0, 0.0, 1.0]))
            # Freejoint rotational qvel is in the body's local frame; rotate to world frame to match xfrc_applied.
            ang_vel_w = rmat @ self.data.qvel[self.view.dadr + 3:self.view.dadr + 6]
            fmax = max(8.0, self._mass * 14.0)
            holding = isinstance(self._cmd, _DevHold)
            if holding:
                if getattr(self, "_hold_xy", None) is None:
                    self._hold_xy = (x, y)
                    self._hold_yaw = yaw
                hx, hy = self._hold_xy
                hyaw = float(getattr(self, "_hold_yaw", yaw))
                fx = float(np.clip(self._mass * (45.0 * (hx - x) - 14.0 * float(vel_w[0])), -fmax, fmax))
                fy = float(np.clip(self._mass * (45.0 * (hy - y) - 14.0 * float(vel_w[1])), -fmax, fmax))
                tz = float(np.clip(self._mass * (1.2 * wrap(hyaw - yaw) - 0.22 * float(ang_vel_w[2])), -1.5, 1.5))
            else:
                self._hold_xy = None
                self._hold_yaw = None
                fx = float(np.clip(self._mass * 18.0 * (vx_w - float(vel_w[0])), -fmax, fmax))
                fy = float(np.clip(self._mass * 18.0 * (vy_w - float(vel_w[1])), -fmax, fmax))
                tz = float(np.clip(self._mass * 0.35 * (wz - float(ang_vel_w[2])), -1.5, 1.5))
            fz = 0.0
            # Light linear balance assist ONLY within normal upright stance (up_z > 0.72) and capped at <= 0.35 N*m
            # so small Microduck dev-proxy stands stably while any real impact/shock (> 0.5 N*m) genuinely tips it over!
            if float(z_body[2]) > 0.72:
                cap_t = min(0.35, 0.45 * self._mass)
                tx = float(np.clip(self._mass * (2.2 * float(tilt_err[0]) - 0.12 * float(ang_vel_w[0])), -cap_t, cap_t))
                ty = float(np.clip(self._mass * (2.2 * float(tilt_err[1]) - 0.12 * float(ang_vel_w[1])), -cap_t, cap_t))
            else:
                tx = 0.0
                ty = 0.0
            wrench = np.array([fx, fy, fz, tx, ty, tz], dtype=float)
            self.data.xfrc_applied[self.view.root] += wrench
            self._prev_xfrc = wrench

        # 4. Arm & gripper actuators (SO-101, B601, LeKiwi arm)
        for short, aid in self._act_ids.items():
            if short in ("wheel_left", "wheel_right", "drive_x", "drive_y", "drive_yaw"):
                continue
            if not self.fixed and short not in self._joint_targets and "arm" not in short and "grip" not in short:
                continue
            jid = self._act_joint.get(short)
            if jid is None:
                continue
            q_des = self._joint_targets.get(short, self._home_q.get(short, 0.0))
            if "grip" in short:
                lo, hi = self.model.actuator_ctrlrange[aid]
                if hi > lo:
                    q_des = lo if self._grip_close else hi
            if short in self._torque_arm_acts:
                q = float(self.data.qpos[int(self.model.jnt_qposadr[jid])])
                dq = float(self.data.qvel[int(self.model.jnt_dofadr[jid])])
                self.data.ctrl[aid] = float(np.clip(35.0 * (q_des - q) - 3.0 * dq, -20.0, 20.0))
            else:
                lo, hi = self.model.actuator_ctrlrange[aid]
                self.data.ctrl[aid] = float(np.clip(q_des, lo, hi)) if hi > lo else float(q_des)

    # ---------------------------------------------------------------- observation & facts
    def sample_sensors(self, t: float, *, reset: bool = False) -> bool:
        # Packets accrue at physics cadence, even if no client is polling.
        if self.lidar is not None:
            if reset:
                # A fork cannot inherit a complete ring from the future or
                # fill the intervening time with copies of one frozen view.
                self.lidar = lds03.LDS03(self.lidar.cast, lambda *_: None, noise=self.lidar.noise)
                self.lidar.command(round(t * 1e9), lds03.START)
            self.lidar.measure(round(t * 1e9))
            self.lidar.log.clear()  # no serial link or firmware log in the dev proxy
        return False

    def observe(self) -> dict[str, Any]:
        x, y, z, yaw = self._pose_xy_yaw()
        vel = self.view.lin_vel()
        wz = self._yaw_rate()
        joints = {s: round(float(self.data.qpos[q]), 5) for s, q in self._joint_qadr.items()}
        pose = [round(x, 5), round(y, 5), round(z, 5), round(yaw, 5)]
        cmd = self._cmd
        active = ("hold" if isinstance(cmd, _DevHold) else
                  "rotate" if isinstance(cmd, _DevRotate) else cmd.verb)
        arrived = isinstance(cmd, _DevHold) and cmd.arrived
        samples = {"imu": {"t": float(self.data.time), "linear_acceleration": self._accel.tolist(),
                           "angular_velocity": self._gyro.tolist()}}
        if self.lidar is not None and self.lidar.ring is not None:
            end, mm = self.lidar.ring
            samples["scan"] = {"t": end / 1e9, "mm": mm.copy(), "first_deg": lds03.STEP_DEG,
                               "step_deg": lds03.STEP_DEG, "clockwise": True}
        return {
            **samples,
            "pose": pose,
            "vel": [round(float(vel[0]), 4), round(float(vel[1]), 4), round(float(vel[2]), 4), round(wz, 4)],
            "active": active,
            "arrived": arrived,
            "joints": joints,
            "sensors": {name: {"t": packet["t"]} for name, packet in samples.items()},
            "state": {"pose": pose, "joints": joints},
        }

    def senses_index(self) -> dict[str, Any]:
        return {
            "kind": "direct_dev_proxy",
            "kit": self.name,
            "streams": {"state": {"file": "state.jsonl", "fields": ["pose", "joints"]},
                        "imu": {"file": "imu.jsonl", "fields": ["t", "linear_acceleration", "angular_velocity"]},
                        **({"scan": {"file": "scan.jsonl", "fields": ["t", "mm", "first_deg", "step_deg", "clockwise"]}}
                           if self.lidar is not None else {})},
        }

    def senses(self) -> dict[str, Any]:
        obs = self.observe()
        return {k: obs[k] for k in ("state", "scan", "imu") if k in obs}

    def report(self) -> dict[str, Any]:
        return {
            "direct_dev_proxy": True,
            "kit": self.name,
            "note": "Direct MuJoCo physics dev proxy (no Docker/firmware; leaderboard_eligible=False).",
        }


def make_direct_dev_adapter(name: str, options: dict | None = None) -> Robot:
    """Create a thread-safe, zero-Docker in-process dev adapter for any built-in stack-only kit.

    - `so101`, `lekiwi`, `b601`: subclass the REAL kit with an in-process register relay so RTB's full
      `Pilot`, `ArmKinematics` / `Arm` IK, real gripper contact grasping, and station/carry/push/pickup
      references work natively at 15–40x RTF across threads with zero monkeypatching.
    - `turtlebot3`, `microduck`, `pupper`: wrap the exact MuJoCo body in `DirectDevKit`.
    """
    from ...kits import kit_module
    from .direct_relays import DirectB601Relay, DirectLeKiwiRelay, DirectSO101Relay

    if name == "so101":
        from ...robots.so101 import kit as so101_mod

        class FastSO101DevKit(so101_mod.Kit):
            on_wall_clock = False
            _direct_dev_kit = True

            def __init__(self, opts=None):
                super().__init__({**(opts or {}), "relay": True})
                self._direct = None

            def ring_pictures(self, crossing):
                return None

            def start(self, case, seed: int) -> None:
                self.arm_servos.sense()
                for s in self.servos.values():
                    s.hold()
                self._direct = DirectSO101Relay(self)
                self.relay = self._direct
                self._direct.connect()

            def control(self, t: float) -> None:
                self.sense_body()
                if self._direct is not None:
                    self._direct.tick(t)
                self.step_body(None)

            def report(self) -> dict:
                return {"direct_dev_proxy": True, "kit": "so101", "bus_packets": self._direct.sent if self._direct else 0}

        return FastSO101DevKit(options)

    if name == "lekiwi":
        from ...robots.lekiwi import kit as lekiwi_mod

        class FastLeKiwiDevKit(lekiwi_mod.Kit):
            on_wall_clock = False
            _direct_dev_kit = True

            def __init__(self, opts=None):
                super().__init__({**(opts or {}), "relay": True})
                self._direct = None

            def ring_pictures(self, crossing):
                return None

            def start(self, case, seed: int) -> None:
                self.sense_servos(self.servos)
                for s in self.servos.values():
                    s.hold()
                self._direct = DirectLeKiwiRelay(self)
                self.relay = self._direct
                self._direct.connect()

            def control(self, t: float) -> None:
                self.sense_body()
                if self._direct is not None:
                    self._direct.tick(t)
                self.step_body(None)

            def report(self) -> dict:
                return {"direct_dev_proxy": True, "kit": "lekiwi", "bus_packets": self._direct.sent if self._direct else 0}

        return FastLeKiwiDevKit(options)

    if name == "b601":
        from ...robots.b601 import kit as b601_mod

        class FastB601DevKit(b601_mod.Kit):
            on_wall_clock = False
            _direct_dev_kit = True

            def __init__(self, opts=None):
                super().__init__({**(opts or {}), "relay": True})
                self._direct = None

            def ring_pictures(self, crossing):
                return None

            def start(self, case, seed: int) -> None:
                self.sense_body()
                self._direct = DirectB601Relay(self)
                self.relay = self._direct
                self._direct.connect()

            def control(self, t: float) -> None:
                self.sense_body()
                if self._direct is not None:
                    self._direct.tick(t)
                self.step_body(None)

            def report(self) -> dict:
                return {"direct_dev_proxy": True, "kit": "b601", "bus_frames": self._direct.count if self._direct else 0}

        return FastB601DevKit(options)

    return DirectDevKit(kit_module(name).Kit(options))
