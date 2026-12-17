"""Gymnasium-compatible single environment (`RTBEnv`) & GIL-free parallel `RTBVecEnv` (`rtb/gym/env.py`)."""

from __future__ import annotations

import enum
import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np

from ..core.case_arg import resolve_case
from ..core.case import Case
from ..core.episode import Episode
from ..fake.plant import KinematicPlant
from ..moves import no_move, refused


class _EnvPhase(enum.Enum):
    INIT = "init"
    RUNNING = "running"
    DONE = "done"
    CLOSED = "closed"


_ENV_NEXT: dict[_EnvPhase, frozenset[_EnvPhase]] = {
    _EnvPhase.INIT: frozenset({_EnvPhase.RUNNING, _EnvPhase.CLOSED}),
    _EnvPhase.RUNNING: frozenset({_EnvPhase.RUNNING, _EnvPhase.DONE, _EnvPhase.CLOSED}),
    _EnvPhase.DONE: frozenset({_EnvPhase.RUNNING, _EnvPhase.CLOSED}),
    _EnvPhase.CLOSED: frozenset(),
}


class _VecPhase(enum.Enum):
    OPEN = "open"
    CLOSED = "closed"


_VEC_NEXT: dict[_VecPhase, frozenset[_VecPhase]] = {
    _VecPhase.OPEN: frozenset({_VecPhase.CLOSED}),
    _VecPhase.CLOSED: frozenset(),
}

try:
    import gymnasium as _gym  # type: ignore[import-not-found]

    _ENV_BASE: type = _gym.Env
except Exception:  # noqa: BLE001
    _gym = None
    _ENV_BASE = object


class BoxSpace:
    """Minimal Gymnasium `spaces.Box`-compatible continuous space (used when `gymnasium` is not installed)."""

    def __init__(self, low: np.ndarray | float, high: np.ndarray | float, shape: tuple[int, ...], dtype=np.float32):
        self.dtype = np.dtype(dtype)
        self.shape = tuple(int(s) for s in shape)
        self.low = np.broadcast_to(np.asarray(low, dtype=self.dtype), self.shape).copy()
        self.high = np.broadcast_to(np.asarray(high, dtype=self.dtype), self.shape).copy()
        self._rng = np.random.default_rng()

    def seed(self, seed: int | None = None) -> None:
        self._rng = np.random.default_rng(seed)

    def sample(self) -> np.ndarray:
        lo = np.where(np.isfinite(self.low), self.low, -1.0)
        hi = np.where(np.isfinite(self.high), self.high, 1.0)
        return self._rng.uniform(lo, hi).astype(self.dtype)

    def contains(self, x: Any) -> bool:
        arr = np.asarray(x, dtype=self.dtype)
        return arr.shape == self.shape and bool(np.all(arr >= self.low - 1e-6) and np.all(arr <= self.high + 1e-6))

    def __repr__(self) -> str:
        return f"BoxSpace(shape={self.shape}, dtype={self.dtype})"


class DictSpace:
    """Minimal Gymnasium `spaces.Dict`-compatible composite space (used when `gymnasium` is not installed)."""

    def __init__(self, spaces: dict[str, Any]):
        self.spaces = dict(spaces)

    def __getitem__(self, key: str) -> Any:
        return self.spaces[key]

    def sample(self) -> dict[str, Any]:
        return {k: sp.sample() for k, sp in self.spaces.items()}

    def contains(self, x: Any) -> bool:
        return isinstance(x, dict) and all(k in x and sp.contains(x[k]) for k, sp in self.spaces.items())

    def __repr__(self) -> str:
        return f"DictSpace({self.spaces!r})"


def _make_box(low: np.ndarray | float, high: np.ndarray | float, shape: tuple[int, ...], dtype=np.float32):
    if _gym is not None:
        return _gym.spaces.Box(low=low, high=high, shape=shape, dtype=dtype)
    return BoxSpace(low=low, high=high, shape=shape, dtype=dtype)


def _make_dict(spaces: dict[str, Any]):
    if _gym is not None:
        return _gym.spaces.Dict(spaces)
    return DictSpace(spaces)


def _stack_obs(obs_list: list[Any]) -> Any:
    if not obs_list:
        return np.zeros((0,), dtype=np.float32)
    first = obs_list[0]
    if isinstance(first, dict):
        return {k: _stack_obs([o[k] for o in obs_list]) for k in first}
    return np.stack(obs_list, axis=0)


def _flatten_obs(obs: dict[str, Any], truth: Any, max_joints: int = 8) -> np.ndarray:
    """Convert raw RTB observation + state into a fixed-length float32 vector `[x, y, z, yaw, vx, vy, vz, wz, j0..j7]`."""
    pose = obs.get("pose")
    if pose is None and isinstance(obs.get("state"), dict):
        pose = obs["state"].get("pose")
    if pose is None and truth is not None and "robot" in getattr(truth, "pos", {}):
        p = truth.pos["robot"]
        rf = getattr(truth, "extra", {}).get("robots", {}).get("robot", {})
        pose = [float(p[0]), float(p[1]), float(p[2]), float(rf.get("yaw", 0.0))]
    pose_arr = np.zeros(4, dtype=np.float32)
    if pose is not None:
        vals = [float(v) for v in pose]
        for i in range(min(4, len(vals))):
            pose_arr[i] = vals[i]

    vel = obs.get("vel")
    vel_arr = np.zeros(4, dtype=np.float32)
    if vel is not None:
        vals = [float(v) for v in vel]
        for i in range(min(4, len(vals))):
            vel_arr[i] = vals[i]

    joints_arr = np.zeros(max_joints, dtype=np.float32)
    joints = obs.get("joints")
    if joints is None and isinstance(obs.get("state"), dict):
        joints = obs["state"].get("joints")
    if isinstance(joints, dict):
        for i, (_, val) in enumerate(sorted(joints.items())[:max_joints]):
            if isinstance(val, (int, float)):
                joints_arr[i] = float(val)
    elif isinstance(joints, (list, tuple, np.ndarray)):
        for i, val in enumerate(joints[:max_joints]):
            joints_arr[i] = float(val)

    return np.concatenate([pose_arr, vel_arr, joints_arr]).astype(np.float32)


class RTBEnv(_ENV_BASE):
    """Single Gymnasium-compatible RTB environment powered by zero-Docker `step_locked` physics & partial rewards.

    `reward_mode`:
    - `"dense"` (default): potential-based continuous shaping `delta(partial.final_progress) + success_bonus - 0.002`
    - `"stl"`: continuous STL robustness delta `0.1 * delta(stl_rho) + success_bonus`
    - `"milestone"`: latched milestone completion reward + success bonus
    - `"sparse"`: `1.0` on task success, `0.0` otherwise

    `action_mode`:
    - `"continuous"` (default): normalized vector in `[-1, 1]^A` automatically mapped to robot base velocity and/or joints
    - `"dict"`: pass RTB command dicts directly (`{"verb": ...}` or list of command dicts)
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(
        self,
        case_or_chain: Case | str | Path,
        *,
        robot: str | None = None,
        obs_mode: Literal["state", "rgb", "rgbd", "dict"] = "state",
        cameras: Sequence[str] = ("front",),
        camera_size: tuple[int, int] = (224, 224),
        visual_dr: bool | dict[str, Any] = False,
        reward_mode: Literal["dense", "stl", "milestone", "sparse"] = "dense",
        action_mode: Literal["continuous", "dict"] = "continuous",
        control_dt: float = 0.05,
        max_steps: int | None = None,
        render_mode: str | None = None,
        realism_profile: str | None = None,
    ):
        self.case = resolve_case(case_or_chain, robot=robot)
        if realism_profile is not None:
            from ..core.case import Realism

            rdict = self.case.realism.model_dump()
            rdict["profile"] = realism_profile
            self.case = self.case.model_copy(update={"realism": Realism.model_validate(rdict)})

        self.obs_mode = obs_mode
        self.cameras = tuple(cameras) if cameras else ("front",)
        self.camera_size = (int(camera_size[0]), int(camera_size[1]))
        self.visual_dr = visual_dr
        self.reward_mode = reward_mode
        self.action_mode = action_mode
        self.control_dt = float(control_dt)
        self.max_steps = max_steps
        self.render_mode = render_mode

        self._plant = None
        self._ep: Episode | None = None
        self._fast_cam: Any = None
        self._fast_cam_model: Any = None
        self._phase: _EnvPhase = _EnvPhase.INIT
        self._step_count = 0
        self._prev_progress = 0.0
        self._prev_rho: float | None = None
        self._prev_milestones: set[str] = set()
        self._is_fixed_arm = self.case.robot.name in ("so101", "b601")
        self._joint_names: list[str] = []
        self._obs_dim = 16
        self._act_dim = 7 if self.case.robot.name == "b601" else 6 if self._is_fixed_arm else 3
        if self.case.robot.name not in ("point", "so101", "b601", "lekiwi", "turtlebot3", "crazyflie", "microduck", "pupper"):
            try:
                from ..robots.traits import traits_for

                tr = traits_for(self.case.robot.name)
                self._is_fixed_arm = bool(tr.fixed_base and tr.manipulators)
                if self._is_fixed_arm:
                    arm_dof = sum(len(m.actuators) or m.dof for m in tr.manipulators)
                    grip_dof = sum(len(m.gripper_actuators) or (1 if m.gripper_max_m else 0) for m in tr.manipulators)
                    self._act_dim = max(6, arm_dof + grip_dof)
            except Exception:
                pass
        h, w = self.camera_size[1], self.camera_size[0]
        if self.obs_mode == "state":
            self.observation_space = _make_box(-np.inf, np.inf, (self._obs_dim,))
        elif self.obs_mode == "rgb" and len(self.cameras) == 1:
            self.observation_space = _make_box(0, 255, (h, w, 3), dtype=np.uint8)
        else:
            sp: dict[str, Any] = {}
            if self.obs_mode == "dict":
                sp["state"] = _make_box(-np.inf, np.inf, (self._obs_dim,))
            for cname in self.cameras:
                sp[cname] = _make_box(0, 255, (h, w, 3), dtype=np.uint8)
                if self.obs_mode == "rgbd":
                    sp[f"{cname}_depth"] = _make_box(0.0, np.inf, (h, w), dtype=np.float32)
            self.observation_space = _make_dict(sp)
        self.action_space = _make_box(-1.0, 1.0, (self._act_dim,))

    def _to(self, new: _EnvPhase) -> None:
        if new not in _ENV_NEXT[self._phase]:
            raise no_move("RTBEnv", self._phase, new)
        self._phase = new

    def _build_plant(self):
        if self.case.engine == "fake" or self.case.robot.name == "point":
            return KinematicPlant()
        from ..mujoco.plant import MujocoPlant

        # Strip visual-only glTF foliage/textures/HDRIs in state-only RL mode (~39x lower RAM, ~10x faster build)
        headless = self.obs_mode == "state" and self.render_mode is None
        return MujocoPlant(render=False, direct_dev=True, headless_physics=headless)

    def _ensure_fast_camera(self, *, randomize_seed: int | None = None):
        if self._plant is None or not hasattr(self._plant, "model"):
            return None
        from ..mujoco.fast_camera import FastMuJoCoCamera

        if self._fast_cam is None or self._fast_cam.plant is not self._plant or self._fast_cam_model is not self._plant.model:
            if self._fast_cam is not None:
                self._fast_cam.close()
            self._fast_cam = FastMuJoCoCamera(
                self._plant,
                width=self.camera_size[0],
                height=self.camera_size[1],
                visual_dr=self.visual_dr,
                seed=0 if randomize_seed is None else randomize_seed,
            )
            self._fast_cam_model = self._plant.model
        elif randomize_seed is not None and self.visual_dr:
            self._fast_cam.randomize(seed=randomize_seed)
        return self._fast_cam

    def _build_obs(self, *, randomize_seed: int | None = None, truth: Any = None) -> Any:
        assert self._ep is not None
        if truth is None:
            truth = self._ep.truth()
        state_vec = _flatten_obs(self._ep.solver.obs, truth)
        if self.obs_mode == "state":
            return state_vec
        cam = self._ensure_fast_camera(randomize_seed=randomize_seed)
        want_depth = self.obs_mode == "rgbd"
        h, w = self.camera_size[1], self.camera_size[0]
        if cam is None:
            imgs: dict[str, Any] = {c: np.zeros((h, w, 3), dtype=np.uint8) for c in self.cameras}
            if want_depth:
                for c in self.cameras:
                    imgs[f"{c}_depth"] = np.zeros((h, w), dtype=np.float32)
        else:
            imgs = cam.render_many(self.cameras, depth=want_depth)
        if self.obs_mode == "rgb" and len(self.cameras) == 1:
            return imgs[self.cameras[0]]
        if self.obs_mode == "dict":
            return {"state": state_vec, **imgs}
        return imgs

    def _extract_state_metrics(self) -> tuple[float, float | None, set[str], dict[str, Any], Any]:
        assert self._ep is not None
        ref = self._ep.solver.referee
        truth = self._ep.truth()
        moved = bool(ref.motion.moved)
        if getattr(ref, "partial", None) is not None:
            prog = ref.progress()  # the progress the score is made from
            part = ref.partial.summary(prog, moved)
        else:
            prog = float(ref.success.progress(truth)) if moved else 0.0
            part = {}
        stl_tracker = getattr(ref, "stl", None)
        stl_sum = stl_tracker.summary() if stl_tracker is not None else None
        rho = float(stl_sum["final"]) if (isinstance(stl_sum, dict) and stl_sum.get("final") is not None) else None
        achieved = {
            str(m["name"]) for m in (part.get("milestones") or [])
            if isinstance(m, dict) and m.get("achieved")
        }
        return prog, rho, achieved, part, truth

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if self._phase is _EnvPhase.CLOSED:
            raise refused("RTBEnv", "reset", self._phase)
        self._close_episode()
        ep_seed = int(seed if seed is not None else 0)
        if self._plant is None:
            self._plant = self._build_plant()

        self._ep = Episode(self._plant, self.case, ep_seed, clock="fast", control_dt=self.control_dt, label="gym")
        self._step_count = 0
        self._to(_EnvPhase.RUNNING)

        # Discover joint ordering for arm action mapping
        ad = getattr(self._plant, "adapters", {}).get("robot") if hasattr(self._plant, "adapters") else None
        if ad is not None and hasattr(ad, "_joint_qadr"):
            self._joint_names = sorted(ad._joint_qadr.keys())
        elif self.case.robot.name == "so101":
            self._joint_names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
        elif self.case.robot.name == "b601":
            self._joint_names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_yaw", "wrist_roll", "gripper"]
        else:
            self._joint_names = []

        prog, rho, achieved, part, truth = self._extract_state_metrics()
        self._prev_progress = prog
        self._prev_rho = rho
        self._prev_milestones = achieved

        obs_out = self._build_obs(randomize_seed=ep_seed, truth=truth)
        info = {
            "t": self._ep.t,
            "case": self.case.id,
            "robot": self.case.robot.name,
            "seed": ep_seed,
            "partial": part,
            "stl_rho": rho,
            "leaderboard_eligible": False,
            "clock_mode": "step_locked",
        }
        return obs_out, info

    def _action_to_commands(self, action: Any) -> list[dict[str, Any]]:
        if self.action_mode == "dict" or isinstance(action, (dict, list)) and (
            isinstance(action, dict) or (action and isinstance(action[0], dict))
        ):
            return [action] if isinstance(action, dict) else list(action)

        vec = np.asarray(action, dtype=float).ravel()
        if self._is_fixed_arm:
            if self.case.robot.name == "so101":
                names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
                # LeRobot send_action expects degrees (-90..90) and gripper (0..100)
                cmd: dict[str, Any] = {"verb": "send_action"}
                for i, n in enumerate(names):
                    v = float(np.clip(vec[i] if i < len(vec) else 0.0, -1.0, 1.0))
                    cmd[f"{n}.pos"] = round((v + 1.0) * 50.0, 2) if n == "gripper" else round(v * 90.0, 2)
                return [cmd]
            if self.case.robot.name == "b601":
                names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_yaw", "wrist_roll", "gripper"]
                cmd = {"verb": "send_action"}
                for i, n in enumerate(names):
                    v = float(np.clip(vec[i] if i < len(vec) else 0.0, -1.0, 1.0))
                    cmd[f"{n}.pos"] = round(-135.0 * (v + 1.0), 2) if n == "gripper" else round(v * 90.0, 2)
                return [cmd]
            targets = {n: float(np.clip(vec[i], -1.0, 1.0)) * 1.5 for i, n in enumerate(self._joint_names[:len(vec)])}
            return [{"verb": "set_joints", "joints": targets}]

        # Mobile robot: `[vx, vy, wz]` normalized in [-1, 1]
        vx = float(np.clip(vec[0] if len(vec) > 0 else 0.0, -1.0, 1.0)) * 0.45
        vy = float(np.clip(vec[1] if len(vec) > 1 else 0.0, -1.0, 1.0)) * 0.35
        wz = float(np.clip(vec[2] if len(vec) > 2 else 0.0, -1.0, 1.0)) * 1.8
        if self.case.robot.name == "lekiwi":
            return [{
                "verb": "send_action",
                "x.vel": round(vx, 4),
                "y.vel": round(vy, 4),
                "theta.vel": round(math.degrees(wz), 2),
            }]
        return [{"verb": "move_by_speed", "vx": vx, "vy": vy, "yaw_rate": wz, "ttl_s": max(0.1, self.control_dt * 2.0)}]

    def step(self, action: Any) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self._phase is not _EnvPhase.RUNNING or self._ep is None:
            raise refused("RTBEnv", "step", self._phase)

        if self._ep.solver.turn(False):
            pass  # multi-task chains advance automatically on hold completion

        for cmd in self._action_to_commands(action):
            self._ep.solver.send(cmd)
        self._ep.run_scripted()
        self._ep.tick()
        self._step_count += 1

        prog, rho, achieved, part, truth = self._extract_state_metrics()
        disqualified = bool(getattr(self._ep.solver.referee.safety, "disqualified", None))
        # the referee's verdict: a run disqualified has not succeeded, though its check held (rtb/core/referee.py)
        success = bool(self._ep.solver.last_task and self._ep.solver.referee.done) and not disqualified
        terminated = success or disqualified
        truncated = (not terminated) and (
            (not self._ep.running) or (self.max_steps is not None and self._step_count >= self.max_steps)
        )

        # Compute shaped reward from exact continuous partial/STL/milestone progress
        if self.reward_mode == "sparse":
            reward = 1.0 if success else 0.0
        elif self.reward_mode == "milestone":
            new_ms = achieved - self._prev_milestones
            reward = 0.5 * len(new_ms) + (1.0 if success else 0.0)
        elif self.reward_mode == "stl":
            delta_rho = 0.0 if (rho is None or self._prev_rho is None) else float(np.clip(rho - self._prev_rho, -2.0, 2.0))
            reward = 0.1 * delta_rho + (1.0 if success else 0.0) - 0.002
        else:  # dense partial progress shaping
            delta_p = prog - self._prev_progress
            reward = float(delta_p) + (1.0 if success else 0.0) - 0.002

        if disqualified:
            reward -= 1.0

        self._prev_progress = prog
        self._prev_rho = rho
        self._prev_milestones = achieved

        obs_out = self._build_obs(truth=truth)
        info: dict[str, Any] = {
            "t": round(self._ep.t, 4),
            "step": self._step_count,
            "success": success,
            "disqualified": disqualified,
            "progress": round(prog, 4),
            "partial": part,
            "stl_rho": round(rho, 4) if rho is not None else None,
            "leaderboard_eligible": False,
        }
        if terminated or truncated:
            self._to(_EnvPhase.DONE)
            res = self._ep.result("gym")
            info["result"] = res
            info["score"] = float((res.get("score") or {}).get("value", 0.0))
        return obs_out, float(reward), terminated, truncated, info

    def render(self, view: str | None = None) -> np.ndarray | None:
        if self._ep is None or self._phase is _EnvPhase.CLOSED:
            return None
        cam = self._ensure_fast_camera()
        if cam is not None:
            return cam.render(view or self.cameras[0])
        cobs = self._ep.solver.obs.get("camera")
        if isinstance(cobs, dict) and isinstance(cobs.get("rgb"), np.ndarray):
            return cobs["rgb"]
        return None

    def _close_episode(self, *, close_camera: bool = False) -> None:
        if close_camera and self._fast_cam is not None:
            try:
                self._fast_cam.close()
            finally:
                self._fast_cam = None
                self._fast_cam_model = None
        if self._ep is not None:
            try:
                self._ep.close()
            finally:
                self._ep = None

    def close(self) -> None:
        if self._phase is _EnvPhase.CLOSED:
            return
        self._to(_EnvPhase.CLOSED)
        self._close_episode(close_camera=True)
        if self._plant is not None:
            try:
                self._plant.close()
            finally:
                self._plant = None

    def __enter__(self) -> RTBEnv:
        return self

    def __exit__(self, *args) -> None:
        self.close()


def _vec_worker_main(conn, env_kwargs: dict[str, Any], num_local: int, env_stride: int, auto_reset: bool) -> None:
    """Spawned subprocess worker holding `num_local` `RTBEnv` instances with zero Python GIL contention."""
    envs = [RTBEnv(**env_kwargs) for _ in range(num_local)]
    seeds = [0] * num_local
    try:
        while True:
            cmd, payload = conn.recv()
            if cmd == "close":
                break
            if cmd == "reset":
                seeds = list(payload)
                out = [env.reset(seed=s) for env, s in zip(envs, seeds)]
                conn.send(out)
            elif cmd == "step":
                out = []
                for idx, (env, act) in enumerate(zip(envs, payload)):
                    obs, rew, term, trunc, info = env.step(act)
                    if auto_reset and (term or trunc):
                        final_info = dict(info)
                        seeds[idx] += env_stride
                        obs, reset_info = env.reset(seed=seeds[idx])
                        info = {**reset_info, "final_info": final_info}
                    out.append((obs, rew, term, trunc, info))
                conn.send(out)
            elif cmd == "spaces":
                conn.send((envs[0].observation_space, envs[0].action_space))
    finally:
        for e in envs:
            try:
                e.close()
            except Exception:
                pass
        conn.close()


class RTBVecEnv:
    """Multi-core parallel vectorized RTB environment (`backend="thread"` or true zero-GIL `backend="process"`)."""

    def __init__(
        self,
        case_or_chain: Case | str | Path,
        *,
        num_envs: int = 4,
        robot: str | None = None,
        obs_mode: Literal["state", "rgb", "rgbd", "dict"] = "state",
        cameras: Sequence[str] = ("front",),
        camera_size: tuple[int, int] = (224, 224),
        visual_dr: bool | dict[str, Any] = False,
        reward_mode: Literal["dense", "stl", "milestone", "sparse"] = "dense",
        action_mode: Literal["continuous", "dict"] = "continuous",
        control_dt: float = 0.05,
        max_steps: int | None = None,
        realism_profile: str | None = None,
        auto_reset: bool = True,
        workers: int | None = None,
        backend: Literal["thread", "process"] = "thread",
    ):
        self.num_envs = max(1, int(num_envs))
        self.auto_reset = bool(auto_reset)
        self.backend = "process" if (backend == "process" and self.num_envs > 1) else "thread"
        self._seeds = list(range(self.num_envs))
        self._phase = _VecPhase.OPEN
        self._procs: list[Any] = []
        self._conns: list[Any] = []
        self._slices: list[tuple[int, int]] = []
        self._pool: ThreadPoolExecutor | None = None
        self.envs: list[RTBEnv] = []

        env_kwargs = {
            "case_or_chain": case_or_chain,
            "robot": robot,
            "obs_mode": obs_mode,
            "cameras": cameras,
            "camera_size": camera_size,
            "visual_dr": visual_dr,
            "reward_mode": reward_mode,
            "action_mode": action_mode,
            "control_dt": control_dt,
            "max_steps": max_steps,
            "realism_profile": realism_profile,
        }
        # EGL OpenGL contexts are thread-affine; cap thread backend to 1 worker when visual rendering is active
        default_w = 1 if (obs_mode != "state" and self.backend == "thread") else min(os.cpu_count() or 4, self.num_envs)
        self._n_workers = max(1, min(int(workers or default_w), self.num_envs))

        if self.backend == "process":
            import multiprocessing as mp

            ctx = mp.get_context("spawn")
            # Warm disk .mjb cache once so every spawned worker loads compiled MjModel in ~15 ms
            probe_env = RTBEnv(**env_kwargs)
            self.single_observation_space = probe_env.observation_space
            self.single_action_space = probe_env.action_space
            probe_env.close()

            base_q, rem = divmod(self.num_envs, self._n_workers)
            start = 0
            for wi in range(self._n_workers):
                cnt = base_q + (1 if wi < rem else 0)
                if cnt <= 0:
                    continue
                parent_c, child_c = ctx.Pipe()
                proc = ctx.Process(
                    target=_vec_worker_main,
                    args=(child_c, env_kwargs, cnt, self.num_envs, self.auto_reset),
                    daemon=True,
                )
                proc.start()
                child_c.close()
                self._procs.append(proc)
                self._conns.append(parent_c)
                self._slices.append((start, start + cnt))
                start += cnt
        else:
            self.envs = [RTBEnv(**env_kwargs) for _ in range(self.num_envs)]
            self.single_observation_space = self.envs[0].observation_space
            self.single_action_space = self.envs[0].action_space
            self._pool = ThreadPoolExecutor(max_workers=self._n_workers)

    def reset(
        self, *, seed: int | None = None, seeds: Sequence[int] | None = None
    ) -> tuple[Any, list[dict[str, Any]]]:
        if self._phase is not _VecPhase.OPEN:
            raise refused("RTBVecEnv", "reset", self._phase)
        if seeds is not None:
            raw = [int(s) for s in seeds] or [0]
            self._seeds = [raw[i % len(raw)] for i in range(self.num_envs)]
        elif seed is not None:
            base = int(seed)
            self._seeds = [base + i for i in range(self.num_envs)]
        if self.backend == "process":
            for conn, (lo, hi) in zip(self._conns, self._slices):
                conn.send(("reset", [self._seeds[i % len(self._seeds)] for i in range(lo, hi)]))
            obs_list, infos = [], []
            for conn in self._conns:
                for o, inf in conn.recv():
                    obs_list.append(o)
                    infos.append(inf)
            return _stack_obs(obs_list), infos
        if self._n_workers == 1:
            obs_list, infos = [], []
            for i in range(self.num_envs):
                o, inf = self.envs[i].reset(seed=self._seeds[i])
                obs_list.append(o)
                infos.append(inf)
            return _stack_obs(obs_list), infos
        # Warm compiled MjModel cache on env 0 once before fanning out across threads
        assert self._pool is not None
        first_obs, first_info = self.envs[0].reset(seed=self._seeds[0])
        obs_list = [first_obs]
        infos = [first_info]
        if self.num_envs > 1:
            futs = [
                self._pool.submit(self.envs[i].reset, seed=self._seeds[i])
                for i in range(1, self.num_envs)
            ]
            for fut in futs:
                o, inf = fut.result()
                obs_list.append(o)
                infos.append(inf)
        return _stack_obs(obs_list), infos

    def step(self, actions: Sequence[Any] | np.ndarray) -> tuple[Any, np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        if self._phase is not _VecPhase.OPEN:
            raise refused("RTBVecEnv", "step", self._phase)
        if self.backend == "process":
            for conn, (lo, hi) in zip(self._conns, self._slices):
                conn.send(("step", [actions[i] for i in range(lo, hi)]))
            results = []
            for conn in self._conns:
                results.extend(conn.recv())
        else:
            def _step_one(idx: int):
                env = self.envs[idx]
                obs, rew, term, trunc, info = env.step(actions[idx])
                if self.auto_reset and (term or trunc):
                    final_info = dict(info)
                    self._seeds[idx] += self.num_envs
                    obs, reset_info = env.reset(seed=self._seeds[idx])
                    info = {**reset_info, "final_info": final_info}
                return obs, rew, term, trunc, info

            if self._n_workers == 1:
                results = [_step_one(i) for i in range(self.num_envs)]
            else:
                assert self._pool is not None
                results = list(self._pool.map(_step_one, range(self.num_envs)))
        obs_b = _stack_obs([r[0] for r in results])
        rew_b = np.asarray([r[1] for r in results], dtype=np.float32)
        term_b = np.asarray([r[2] for r in results], dtype=bool)
        trunc_b = np.asarray([r[3] for r in results], dtype=bool)
        infos = [r[4] for r in results]
        return obs_b, rew_b, term_b, trunc_b, infos

    def close(self) -> None:
        if self._phase is _VecPhase.CLOSED:
            return
        if _VecPhase.CLOSED not in _VEC_NEXT[self._phase]:
            raise no_move("RTBVecEnv", self._phase, _VecPhase.CLOSED)
        self._phase = _VecPhase.CLOSED
        if self.backend == "process":
            for conn in self._conns:
                try:
                    conn.send(("close", None))
                except Exception:
                    pass
                try:
                    conn.close()
                except Exception:
                    pass
            for proc in self._procs:
                try:
                    proc.join(timeout=5.0)
                    if proc.is_alive():
                        proc.terminate()
                except Exception:
                    pass
            self._conns.clear()
            self._procs.clear()
            return
        try:
            if self._pool is not None:
                self._pool.shutdown(wait=True)
        finally:
            for e in self.envs:
                e.close()

    def __enter__(self) -> RTBVecEnv:
        return self

    def __exit__(self, *args) -> None:
        self.close()


def make_env(case_or_chain: Case | str | Path, **kwargs: Any) -> RTBEnv:
    """Convenience factory returning an `RTBEnv` for any RTB Case YAML, task ID, or inline chain string."""
    return RTBEnv(case_or_chain, **kwargs)
