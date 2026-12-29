"""The development clock (`rtb run --clock step_locked`): a trial in this process, with no Docker, whose world waits for
each answer, so that a breakpoint stops everything.

It is the ordinary episode (`rtb.core.runner.run_roster`) with a direct controller in place of the robot's own software.
Its results say so (`clock_mode`, `leaderboard_eligible: false`), and never count as a trial on the real clock.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from .. import record
from ..core.agents import Agent
from ..core.case import Case
from ..core.categories import POINT
from ..core.runner import InProcess, local_agent, run_roster
from ..exits import Exit
from ..fake.plant import KinematicPlant

BADGE = {"clock_mode": "step_locked", "leaderboard_eligible": False, "unsealed": True, "docker_required": False}
RETRIED = frozenset({408, 429, 500, 502, 503, 504, 529})  # HTTP answers that say to ask again
POLICY = ("policy://", "http://", "https://")


class StepLockedPolicyClient(Agent):
    """Asks an HTTP policy server for each step's commands: POST {"case", "say", "obs"} to its `/act`, answered with a
    command, a list of them, or {"commands": [...]}."""

    name = "step-locked-policy"

    def __init__(self, endpoint: str, *, timeout_s: float = 60.0):
        url = endpoint.strip().removeprefix("policy://").rstrip("/")
        url = url if url.startswith(("http://", "https://")) else f"http://{url}"
        self.act_url = url if url.endswith("/act") else f"{url}/act"
        self.timeout_s = timeout_s
        self._case_id = self._say = ""

    def reset(self, case, world, obs) -> None:
        self._case_id = case.id
        self.next_task(case, world, obs)

    def next_task(self, case, world, obs) -> None:
        self._say = case.say

    def act(self, obs, state=None):
        reply = self._ask({"case": self._case_id, "say": self._say, "obs": obs})
        if isinstance(reply, dict):
            reply = reply.get("commands", [reply] if "verb" in reply else [])
        return reply if isinstance(reply, list) else []

    def _ask(self, body: dict, tries: int = 5) -> Any:
        """The server's answer, asked again where it says it is busy: the world waits."""
        data = json.dumps(body, default=_plain).encode()
        for left in reversed(range(tries)):
            try:
                request = urllib.request.Request(self.act_url, data, {"Content-Type": "application/json"})
                with urllib.request.urlopen(request, timeout=self.timeout_s) as answer:
                    return json.loads(answer.read() or b"{}")
            except urllib.error.HTTPError as e:
                if not left or e.code not in RETRIED:
                    raise
                after = e.headers.get("Retry-After") or ""
                time.sleep(min(float(after), 15.0) if after.replace(".", "", 1).isdigit() else 0.3 * 2 ** (tries - left))
            except OSError:
                if not left:
                    raise
                time.sleep(0.3 * 2 ** (tries - left))


def _plain(value):
    return value.tolist() if hasattr(value, "tolist") else repr(value)


def agent_for(solver: str | None) -> Agent:
    """A new agent for a solver's name: one of the house's levels, or an HTTP policy's address."""
    if solver and solver.startswith(POLICY):
        return StepLockedPolicyClient(solver)
    return local_agent(solver or "auto", house="auto")


def run_step_locked(
    case_or_path: Case | str | Path,
    *,
    seed: int = 0,
    robot: str | None = None,
    limit_s: float | None = None,
    time_scale: float | None = None,
    agent: Agent | dict[str, Agent] | None = None,
    solver: str | None = None,
    out_dir: str | Path | None = None,
    camera: bool = False,
) -> dict[str, Any]:
    """One trial of a case, its file, its id or a chain's text. `agent` plays: one for a lone solver, or one for each of
    a roster's solvers by name; `solver` (`agent_for`) makes one for every solver without. With `camera`
    the robots' own cameras draw, each picture that is due waited for."""
    from ..core.case_arg import resolve_case
    from ..core.pairs import require_attempt

    case = resolve_case(case_or_path, robot=robot).with_limit(limit_s, time_scale=time_scale)
    require_attempt(case)
    entities = case.solver_entities
    if isinstance(agent, Agent) and len(entities) > 1:
        raise ValueError(f"{case.id}: give a solver name or one agent for each of {entities}")
    agents = agent if isinstance(agent, dict) else {} if agent is None else {entities[0]: agent}
    if unknown := sorted(set(agents) - set(entities)):
        raise ValueError(f"{case.id}: no solver for {unknown}")
    if len({id(a) for a in agents.values()}) != len(agents):
        raise ValueError(f"{case.id}: each solver needs its own agent instance")
    agents = {entity: agents.get(entity) or agent_for(solver) for entity in entities}
    folder = Path(out_dir).resolve() if out_dir is not None else None

    if case.engine == "fake" or all(side.robot.name == POINT for side in case.sides()):
        plant = KinematicPlant()
    else:
        from ..mujoco.plant import MujocoPlant

        plant = MujocoPlant(render=camera, record_dir=folder, direct_dev=True)
        plant.on_exposure = lambda frame: None  # so each is waited for (rtb/mujoco/eye.py)

    override = {name: value for name, value in (("limit_override_s", limit_s), ("time_scale", time_scale)) if value}
    began = time.perf_counter()
    try:
        result = run_roster(plant, case, seed, agents, out_dir=folder, stop_on_success=not case.is_multi_robot,
                            driver=InProcess, run={**BADGE, **override}, also=lambda: {
                                **BADGE, "sim_fidelity_mode": fidelity(plant), "wall_s": round(time.perf_counter() - began, 4)})
        if folder is not None:
            plant.save(folder)
            (folder / record.RESULT).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        return result
    finally:
        plant.close()


def verdict(result: dict) -> tuple[Exit, str]:
    """How `rtb run` ends after such a trial, and the line that says so. A match passes once it was judged."""
    if "success" not in result:
        judged = result["status"] == "ok" and result["outcome"] in ("a", "b", "draw")
        return (Exit.PASSED if judged else Exit.NO_VERDICT,
                f"step_locked ({result['case']}): {result['outcome'] or 'not judged'}")
    score = result.get("score") or {}
    peak = (result.get("partial") or {}).get("peak_progress", score.get("progress", 0.0))
    return Exit.PASSED if result["success"] else Exit.FAILED, (
        f"step_locked ({result['case']} / {result.get('robot')}): {'PASSED' if result['success'] else 'FAILED'} "
        f"[score={score.get('value', 0.0)}, peak_partial={peak}, mode={result['sim_fidelity_mode']}, "
        f"leaderboard_eligible={result['leaderboard_eligible']}, sim_time={result.get('sim_time_s')}s]")


def fidelity(plant) -> str:
    """Whether a direct controller stood in for a robot's own software on `plant`."""
    return "direct_dev_physics" if any(robot.quick for robot in plant.adapters.values()) else "native"
