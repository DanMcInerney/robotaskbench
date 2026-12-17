"""Time-travel replay (`rtb fork <trial>@<t>`, Phase 6.2).

Replay recorded commands and task transitions up to a MuJoCo checkpoint, verify the
physics state, then continue with another solver. A single task controlled over a native wire
can only restore physics, since its commands bypass the episode log. Both kinds are diagnostic.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .. import record
from ..core.agents import Agent, ReplayAgent
from ..core.case import Case
from ..core.episode import Episode
from ..core.world import WorldMap
from ..exits import Refused
from ..mujoco.plant import MujocoPlant
from .capture import KEYFRAME_SPEC, load_keyframe_at
from .reader import TrialRecord


def parse_fork_target(spec: str) -> tuple[Path, float]:
    """Parse `<trial_dir>@<t_seconds>` into `(Path(trial_dir), float(t_seconds))`."""
    if "@" not in spec:
        raise Refused(f"fork target {spec!r} must be `<trial_dir>@<seconds>`, e.g. runs/r1/t0@3.0")
    dir_part, t_part = spec.rsplit("@", 1)
    folder = Path(dir_part)
    if not folder.is_dir():
        raise Refused(f"no trial folder at {folder}")
    try:
        target_t = float(t_part)
    except ValueError:
        raise Refused(f"invalid fork timestamp {t_part!r} in {spec!r}") from None
    if target_t < 0.0:
        raise Refused(f"fork timestamp must be >= 0, got {target_t}")
    return folder, target_t


def _resolve_agent(solver: str | Agent, case: Case) -> Agent:
    if isinstance(solver, Agent):
        return solver
    from ..core.runner import AGENTS, HOUSE_LEVELS
    from ..trial.fast_batch import make_agent_factory

    key = solver.strip()
    if key.startswith(("policy://", "http://", "https://")):
        return make_agent_factory(key)()
    low = key.lower()
    if low.startswith("house:"):
        low = low.split(":", 1)[1]
    if low in ("idle", "still", "do-nothing", "noop"):
        return AGENTS["do-nothing"]()
    if low in HOUSE_LEVELS:
        return AGENTS[HOUSE_LEVELS[low]]()
    if low in AGENTS:
        return AGENTS[low]()
    raise Refused(
        f"unknown fork solver {solver!r}; pass an Agent, `policy://HOST:PORT`, "
        f"or one of {sorted(set(AGENTS) | set(HOUSE_LEVELS) | {'still'})}"
    )


def fork_trial(
    trial_dir: str | Path,
    at_s: float,
    *,
    agent: Agent | str = "auto",
    out_dir: str | Path | None = None,
    extra_s: float | None = None,
) -> dict[str, Any]:
    """Resume with the chosen agent at a recorded checkpoint."""
    src = Path(trial_dir).resolve()
    trial_json = src / record.TRIAL
    if not trial_json.is_file():
        raise Refused(f"missing {trial_json}; cannot fork trial")
    kf_path = record.world(src) / "keyframes.mjstate"
    if not kf_path.is_file():
        raise Refused(f"missing {kf_path}; trial was recorded without keyframe checkpoints")

    meta = json.loads(trial_json.read_text(encoding="utf-8"))
    case = Case.model_validate(meta["case"])
    seed = int(meta.get("seed", 0))
    actual_t, state_vec = load_keyframe_at(kf_path, float(at_s))
    if case.is_multi_robot:
        raise Refused("a fork needs one solver and a single command history")
    expected = TrialRecord.load(src).world_result
    commands = record.world(src) / "commands.jsonl"
    physics_only = not case.tasks and "commands_sent" in expected and expected["commands_sent"] is None
    if actual_t and not physics_only and (not commands.is_file() or expected.get("commands_sent") is None):
        raise Refused("a fork needs its command history to restore assignments and credit")

    # Optional override for remaining episode duration
    if extra_s is not None:
        case = case.model_copy(update={"limit_s": max(case.limit_s, actual_t + float(extra_s))})

    fork_out = Path(out_dir).resolve() if out_dir is not None else (src.parent / f"{src.name}_fork_{actual_t:.1f}s")
    if fork_out == src or (fork_out.exists() and (not fork_out.is_dir() or any(fork_out.iterdir()))):
        raise Refused("choose a new or empty output directory for a fork")
    fork_out.mkdir(parents=True, exist_ok=True)

    ag = _resolve_agent(agent, case)
    plant = MujocoPlant(render=False, record_dir=fork_out, direct_dev=True)
    try:
        from ..core.runner import RecordedDriver, _InProcess, drive
        from ..kits.pilot import piloted

        ep = Episode(plant, case, seed, out_dir=fork_out, label=getattr(ag, "name", "fork"))
        try:
            if actual_t and not physics_only:
                # Reuse ordinary scoring, command queues and task transitions. A pose vector
                # alone cannot restore a claim window or what the robot has already earned.
                import mujoco
                import numpy as np

                prefix = ReplayAgent(commands, control_dt=ep.control_dt)
                if len(prefix.log) != expected["commands_sent"]:
                    raise Refused("the command history is incomplete")
                prefix.reset(case, ep.world, ep.solver.obs)
                drive(ep, RecordedDriver(prefix, expected, until=actual_t))
                observed = np.empty(mujoco.mj_stateSize(plant.model, KEYFRAME_SPEC))
                mujoco.mj_getState(plant.model, plant.data, observed, KEYFRAME_SPEC)
                if observed.shape != state_vec.shape or not np.allclose(observed, state_vec, rtol=0, atol=1e-8):
                    raise Refused("the command history did not reproduce the checkpoint")
            elif actual_t:
                plant.restore_state(state_vec)
                ep.t = float(plant.data.time)
                ep.solver.obs = plant.observe()
            active_ag = piloted(case, ag, plant)
            active_ag.reset(ep.solver.legs[ep.solver.leg] if ep.solver.leg else case, ep.world, ep.solver.obs)
            drive(ep, _InProcess(active_ag, stop_on_success=True))
            res = ep.result(getattr(ag, "name", "fork"))
            res["fork_mode"] = "physics_only" if physics_only and actual_t else "command_replay"
            res["leaderboard_eligible"] = False
            res["forked_from"] = str(src)
            res["fork_restored_s"] = actual_t
            ep.save(res, fork_out)
        finally:
            ep.close()
        plant.save(fork_out)
        record.write_trial(
            fork_out,
            case,
            seed,
            robots={view.robot.entity: view.robot.name for view in case.sides()},
            players={e: getattr(ag, "name", "fork") for e in plant.adapters},
            run={"forked_from": str(src), "fork_requested_s": float(at_s), "fork_restored_s": actual_t},
        )
        (fork_out / record.RESULT).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        return res
    finally:
        plant.close()
