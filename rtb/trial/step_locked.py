"""Native zero-Docker `clock: step_locked` runner for macOS, Windows, and Linux (Phase 7.1).

Lets developers and researchers iterate locally with Python agents, `policy://HOST:PORT` VLA/RL HTTP
servers, and interactive IDE breakpoints with zero Docker containers:
- Simulation time advances strictly AFTER each `agent.act(obs)` returns (breakpoint-safe!).
- Every result and `trial.json` is explicitly badged:
  - `clock_mode: "step_locked"`
  - `leaderboard_eligible: false`
  - `unsealed: true`
  - `docker_required: false`
  so dev/RL step-locked runs are never mixed with sealed real-clock leaderboard evaluations.
"""

from __future__ import annotations

import email.utils
import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .. import record
from ..core.adaptive import backoff_delay
from ..core.agents import Agent
from ..core.case import Case, load_case
from ..core.episode import Episode
from ..core.plant import Plant
from ..fake.plant import KinematicPlant


def _json_safe(obj: Any) -> Any:
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return repr(obj)


class StepLockedPolicyClient(Agent):
    """Calls a local or remote `policy://HOST:PORT` or `http://HOST:PORT/act` HTTP JSON policy server."""

    name = "step-locked-policy"

    def __init__(self, endpoint: str, *, timeout_s: float = 60.0):
        ep = endpoint.strip()
        if ep.startswith("policy://"):
            ep = "http://" + ep[len("policy://"):]
        if not ep.startswith(("http://", "https://")):
            ep = "http://" + ep
        self.base_url = ep.rstrip("/")
        self.act_url = self.base_url if self.base_url.endswith("/act") else f"{self.base_url}/act"
        self.timeout_s = float(timeout_s)
        self._case_id = ""
        self._say = ""

    def reset(self, case, world, obs) -> None:
        self._case_id = getattr(case, "id", "")
        self.next_task(case, world, obs)

    def next_task(self, case, world, obs) -> None:
        self._say = getattr(case, "say", "")

    def act(self, obs, state=None):
        from ..core.http_retry import post_json_with_retry

        reply = post_json_with_retry(
            self.act_url,
            {"case": self._case_id, "say": self._say, "obs": _json_safe(obs)},
            timeout_s=self.timeout_s,
            max_retries=4,
        )
        if isinstance(reply, list):
            return reply
        if isinstance(reply, dict):
            if "commands" in reply and isinstance(reply["commands"], list):
                return reply["commands"]
            if "verb" in reply:
                return [reply]
        return []


def _make_local_plant(case: Case, *, record_dir: Path | None = None, render: bool = False) -> Plant:
    if case.engine == "fake" or (not case.is_multi_robot and case.robot.name == "point"):
        return KinematicPlant()
    from ..mujoco.plant import MujocoPlant

    return MujocoPlant(render=render, record_dir=record_dir, direct_dev=True)


def run_step_locked(
    case_or_path: Case | str | Path,
    *,
    seed: int = 0,
    robot: str | None = None,
    limit_s: float | None = None,
    time_scale: float | None = None,
    agent: Agent | dict[str, Agent] | None = None,
    solver: str | None = None,
    policy_url: str | None = None,
    out_dir: str | Path | None = None,
    control_dt: float = 0.05,
    render: bool = False,
    cameras: list[str] | tuple[str, ...] | None = None,
    camera_size: tuple[int, int] = (224, 224),
    camera_stride: int = 1,
    visual_dr: bool | dict[str, Any] = False,
    step_hook: Callable[[float, dict, list[dict]], None] | None = None,
) -> dict[str, Any]:
    """Run a deterministic, zero-Docker, breakpoint-safe `clock: step_locked` episode.

    Accepts a `Case`, YAML file path, listed task ID (`h1-go`), or inline chain string
    (`"house@hall/0: go:kitchen"`). Pass an in-process `Agent`, `policy_url`, `solver`
    (`auto|house|still|policy://...|openpi://...|lerobot://...`), or neither (defaults to `AGENTS["auto"]`).
    A roster takes an agent per solver ID, or a single agent if only one robot needs a solver.
    A solver name or policy URL creates an independent agent for each unassigned solver.
    Pass `cameras=("front", "third_person")` to stream GPU-rendered MuJoCo RGB frames into `obs["camera"]`
    (and save PNGs under `<out_dir>/world/eyes/<cam>/` when `out_dir` is set) with zero Blender dependency.
    Every output is explicitly stamped `clock_mode="step_locked"` and `leaderboard_eligible=False`.
    """
    from ..core.case_arg import resolve_case
    from ..core.pairs import require_attempt
    from .fast_batch import make_agent_factory

    case = resolve_case(case_or_path, robot=robot).with_limit(limit_s, time_scale=time_scale)
    require_attempt(case)
    entities = case.solver_entities
    if isinstance(agent, dict):
        agents = dict(agent)
        if unknown := sorted(set(agents) - set(entities)):
            raise ValueError(f"{case.id}: no solver for {unknown}")
        if len({id(a) for a in agents.values()}) != len(agents):
            raise ValueError(f"{case.id}: each solver needs its own agent instance")
    elif agent is None:
        agents = {}
    elif len(entities) == 1:
        agents = {entities[0]: agent}
    elif solver is not None or policy_url is not None:
        agents = {}  # a named solver such as the HTTP worker's validated selection
    else:
        raise ValueError(f"{case.id}: give a solver name or one agent for each of {entities}")
    for entity in entities:
        if entity not in agents:
            agents[entity] = StepLockedPolicyClient(policy_url) if policy_url else make_agent_factory(solver)()
    names = {entity: getattr(a, "name", "step-locked") for entity, a in agents.items()}

    rec_dir = Path(out_dir).resolve() if out_dir is not None else None
    if rec_dir is not None:
        rec_dir.mkdir(parents=True, exist_ok=True)

    cam_views = tuple(cameras) if cameras else ()
    plant = _make_local_plant(case, record_dir=rec_dir, render=render)
    t_wall0 = time.perf_counter()
    try:
        from ..kits.pilot import piloted

        aname = names[entities[0]]
        ep = Episode(plant, case, seed, clock="fast", control_dt=control_dt, out_dir=rec_dir, label=aname)
        fast_cam = None
        if cam_views and hasattr(plant, "model"):
            from ..mujoco.fast_camera import FastMuJoCoCamera, encode_png

            fast_cam = FastMuJoCoCamera(
                plant,
                width=int(camera_size[0]),
                height=int(camera_size[1]),
                visual_dr=visual_dr,
                seed=seed,
            )
        try:
            ticks = 0
            stride = max(1, int(camera_stride))
            last_imgs: dict[str, Any] = {}
            eyes_dirs: dict[str, Path] = {}
            if fast_cam is not None and rec_dir is not None:
                for cv in cam_views:
                    ed = rec_dir / "world" / "eyes" / cv
                    ed.mkdir(parents=True, exist_ok=True)
                    eyes_dirs[cv] = ed
            # Check if case/robot requests depth on the front camera
            ad0 = next(iter((getattr(plant, "adapters", None) or {}).values()), None)
            want_depth = bool(ad0.has_sensor("depth")) if (ad0 is not None and hasattr(ad0, "has_sensor")) else False

            if case.is_multi_robot:
                # Cooperative roster or match: instantiate one agent per side
                side_views = {v.robot.entity: v for v in case.sides()}
                side_agents: dict[str, Agent] = {}
                for ent, view in side_views.items():
                    ag_p = piloted(view, agents[ent], plant)
                    ag_p.reset(view, ep.world, ep.sides[ent].obs)
                    side_agents[ent] = ag_p
                while True:
                    for ent, side in ep.sides.items():
                        ag_p = side_agents[ent]
                        closes_e = bool(getattr(ag_p, "closes", False))
                        side.expire(closes_e)
                        if side.turn(closes_e):
                            ag_p.give(side.legs[side.leg], ep.world, side.obs)
                    if not ep.running:
                        break
                    for ent, side in ep.sides.items():
                        if not side.accepting:
                            continue
                        ag_p = side_agents[ent]
                        cmds = ag_p.act(side.obs, ep.truth() if getattr(ag_p, "privileged", False) else None) or []
                        if step_hook is not None:
                            step_hook(ep.t, side.obs, cmds)
                        for cmd in cmds:
                            side.send(cmd)
                    ep.run_scripted()
                    ep.tick()
                    if ep.poses is not None:
                        ep.poses.line(ep)
                    if ep.senses is not None:
                        ep.senses.line(ep)
                    ticks += 1
                res = ep.result(*(getattr(side_agents[e], "name", aname) for e in ep.sides))
            else:
                active_agent = piloted(case, agents["robot"], plant)
                active_agent.reset(case, ep.world, ep.solver.obs)
                closes = bool(getattr(active_agent, "closes", False))
                while True:
                    ep.solver.expire(closes)
                    if ep.solver.turn(closes):
                        active_agent.give(ep.solver.legs[ep.solver.leg], ep.world, ep.solver.obs)
                    if not ep.running:
                        break
                    obs = ep.solver.obs
                    if fast_cam is not None:
                        if ticks % stride == 0 or not last_imgs:
                            last_imgs = fast_cam.render_many(cam_views, depth=want_depth)
                            if eyes_dirs:
                                for cv in cam_views:
                                    rgb = last_imgs.get(cv)
                                    if rgb is None:
                                        continue
                                    fname = f"frame_{ticks:06d}.png"
                                    (eyes_dirs[cv] / fname).write_bytes(encode_png(rgb))
                                    with (eyes_dirs[cv] / "index.jsonl").open("a", encoding="utf-8") as idxf:
                                        idxf.write(json.dumps({"t": round(float(ep.t), 4), "file": fname}) + "\n")
                        cam_obs: dict[str, Any] = {"rgb": last_imgs[cam_views[0]], "views": {cv: last_imgs[cv] for cv in cam_views if cv in last_imgs}, "t": ep.t}
                        if want_depth and f"{cam_views[0]}_depth" in last_imgs:
                            cam_obs["depth"] = last_imgs[f"{cam_views[0]}_depth"]
                        obs = {**obs, "camera": cam_obs}
                    if ep.solver.accepting:
                        cmds = active_agent.act(obs, ep.truth() if getattr(active_agent, "privileged", False) else None) or []
                        if step_hook is not None:
                            step_hook(ep.t, obs, cmds)
                        for cmd in cmds:
                            ep.solver.send(cmd)
                    ep.run_scripted()
                    ep.tick()
                    if ep.poses is not None:
                        ep.poses.line(ep)
                    if ep.senses is not None:
                        ep.senses.line(ep)
                    ticks += 1
                    if ep.solver.last_task and ep.solver.referee.done and not closes:
                        break
                res = ep.result(aname)
            is_proxy = any(
                getattr(ad, "_direct_dev_proxy", False) or getattr(ad, "_direct_dev_kit", False)
                for ad in (getattr(plant, "adapters", None) or {}).values()
            )
            res["clock_mode"] = "step_locked"
            res["leaderboard_eligible"] = False
            res["unsealed"] = True
            res["docker_required"] = False
            res["sim_fidelity_mode"] = "direct_dev_physics" if is_proxy else "native"
            if cam_views:
                res["cameras"] = list(cam_views)
            res["step_locked_ticks"] = ticks
            res["step_locked_wall_s"] = round(time.perf_counter() - t_wall0, 4)
            if rec_dir is not None:
                ep.save(res, rec_dir)
        finally:
            if fast_cam is not None:
                fast_cam.close()
            ep.close()
        if rec_dir is not None:
            if hasattr(plant, "save"):
                plant.save(rec_dir)
            record.write_trial(
                rec_dir,
                case,
                seed,
                robots={r.entity: r.name for r in case.robots},
                players=names,
                run={
                    **({"limit_override_s": limit_s} if limit_s is not None else {}),
                    **({"time_scale": time_scale} if time_scale is not None else {}),
                    "clock_mode": "step_locked",
                    "leaderboard_eligible": False,
                    "unsealed": True,
                    "docker_required": False,
                    "sim_fidelity_mode": res["sim_fidelity_mode"],
                },
            )
            (rec_dir / record.RESULT).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        return res
    finally:
        plant.close()
