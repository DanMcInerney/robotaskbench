"""`rtb fork TRIAL@T`: a trial replayed to a checkpoint, its physics verified, and continued with another solver, for
diagnosis. A trial driven over the product's own wire restores its physics alone: its commands are not recorded."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from .. import record
from .inputs import case_of, write_trial
from ..core.agents import Agent, ReplayAgent
from ..core.case import Case
from ..core.episode import Episode
from ..exits import Refused
from ..mujoco.plant import MujocoPlant
from ..trial.step_locked import agent_for
from .capture import KEYFRAME_SPEC, load_keyframe_at
from .reader import TrialRecord


def parse_fork_target(spec: str) -> tuple[Path, float]:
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


def _physics_only(case: Case, expected: dict[str, Any]) -> bool:
    return not case.tasks and "commands_sent" in expected and expected["commands_sent"] is None


def cannot_fork(trial_dir: str | Path, at_s: float = math.inf) -> str | None:
    src = Path(trial_dir)
    if not (src / record.TRIAL).is_file():
        return f"no trial in {src}: it has no {record.TRIAL}"
    if not (record.world(src) / "keyframes.mjstate").is_file():
        return f"{src.name} has no checkpoints to fork from"
    case = case_of(src)
    if case.is_multi_robot:
        return "a fork is of one robot's trial, and this one has several"
    expected = TrialRecord.load(src).world_result
    if at_s and not _physics_only(case, expected) and (not (record.world(src) / "commands.jsonl").is_file()
                                                       or expected.get("commands_sent") is None):
        return ("this trial has several tasks, and what it had earned can't be restored: its robot's commands went to the "
                "robot's own programs, so its record has none to replay. A run with `--clock step_locked` can be forked")
    return None


def fork_trial(
    trial_dir: str | Path,
    at_s: float,
    *,
    agent: Agent | str = "auto",
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    src = Path(trial_dir).resolve()
    if (why := cannot_fork(src, at_s)) is not None:
        raise Refused(why)

    meta = json.loads((src / record.TRIAL).read_text(encoding="utf-8"))
    case = Case.model_validate(meta["case"])
    seed = int(meta.get("seed", 0))
    actual_t, state_vec = load_keyframe_at(record.world(src) / "keyframes.mjstate", float(at_s))
    expected = TrialRecord.load(src).world_result
    commands = record.world(src) / "commands.jsonl"
    physics_only = _physics_only(case, expected)

    fork_out = Path(out_dir).resolve() if out_dir is not None else (src.parent / f"{src.name}_fork_{actual_t:.1f}s")
    if fork_out == src or (fork_out.exists() and (not fork_out.is_dir() or any(fork_out.iterdir()))):
        raise Refused("choose a new or empty output directory for a fork")
    fork_out.mkdir(parents=True, exist_ok=True)

    ag = agent if isinstance(agent, Agent) else agent_for(agent)
    plant = MujocoPlant(render=False, record_dir=fork_out, direct_dev=True)
    try:
        from ..core.runner import RecordedDriver, InProcess, drive
        from ..kits.pilot import piloted

        ep = Episode(plant, case, seed, out_dir=fork_out, label=ag.name)
        try:
            if actual_t and not physics_only:
                # Replayed through the ordinary episode: a pose alone cannot restore a claim window or what was earned.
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
            drive(ep, InProcess(active_ag, stop_on_success=True))
            res = ep.result(ag.name)
            res["fork_mode"] = "physics_only" if physics_only and actual_t else "command_replay"
            res["leaderboard_eligible"] = False
            res["forked_from"] = str(src)
            res["fork_restored_s"] = actual_t
            ep.save(res, fork_out)
        finally:
            ep.close()
        plant.save(fork_out)
        write_trial(
            fork_out,
            case,
            seed,
            robots={view.robot.entity: view.robot.name for view in case.sides()},
            players={e: ag.name for e in plant.adapters},
            run={"forked_from": str(src), "fork_requested_s": float(at_s), "fork_restored_s": actual_t},
        )
        (fork_out / record.RESULT).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        return res
    finally:
        plant.close()
