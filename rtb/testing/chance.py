"""`rtb dev chance`: what random commands score on each shipped pair, the graded score's chance level.

`RandomAgent` runs to the pair's own limit and never closes. Each pair's runs are kept in runs/chance/, so that a
stopped sweep goes on where it was; delete a pair's file to measure it anew. `--table` writes `CHANCE_LEVELS`."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from ..core import cachefile, stopping, yamlfile
from ..core.agents import RandomAgent
from ..core.case import load_case
from ..core.case_arg import CaseArg
from ..core.pairs import case_for, shipped
from ..core.runner import RUNS_DIR, run_episode, until_counted
from ..core.runs import all_of
from ..core.world import REPO
from ..engines import plant_factory
from ..exits import Exit
from ..trial import lane
from .baselines import git_commit
from .suite import default_workers, usable_cpus

OUT = RUNS_DIR / "chance"
CHANCE_LEVELS = REPO / "tests" / "chance_levels.yaml"
FIELDS = ("mean", "max", "moved", "success", "n", "seeds", "date")


@dataclass(frozen=True)
class Job:
    path: str  # the case file, from the repository's root: the world image has it there too
    case: str
    robot: str
    seed: int  # the world's
    run: int  # its number in the pair, and the agent's own seed


def run_once(path: str, robot: str, seed: int, run: int) -> dict:
    case = case_for(REPO / path, robot)
    plant = plant_factory(case)()
    try:
        r = run_episode(plant, case, seed, RandomAgent(plant, seed=run, closes=True), counted=True)
    finally:
        plant.close()
    return {"run": run, "seed": r["seed"], "value": r["score"]["value"], "progress": r["score"]["progress"],
            "success": r["success"], "basis": r["success_basis"], "limit_s": r["limit_s"],
            "moved": r["first_motion_t"] is not None, "path_m": r["path_m"], "commands_sent": r["commands_sent"]}


def _here(job: Job) -> dict:
    return until_counted(lambda: run_once(job.path, job.robot, job.seed, job.run))


def _in_stack(job: Job) -> dict:
    args = [job.path, job.robot, job.seed, job.run]
    return until_counted(lambda: lane.call(job.robot, run_once, args))


def _or_why(run: Callable[[], dict]) -> dict:
    try:
        return run()
    except stopping.Stopped:
        raise
    except Exception as e:  # noqa: BLE001
        return {"why": f"{type(e).__name__}: {str(e)[-1000:]}"}


def _file(out: Path, case: str, robot: str) -> Path:
    return out / f"{case}__{robot}.json"


def _read(out: Path, case: str, robot: str) -> list[dict]:
    path = _file(out, case, robot)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def _keep(out: Path, job: Job, got: dict, commit: str) -> None:
    """Says how a job ended, and keeps its row if it counted."""
    said = f"score {got['value']:g}, progress {got['progress']:g}" if "value" in got else f"not counted: {got['why']}"
    print(f"{job.case} {job.robot} run {job.run} (seed {job.seed}): {said}", flush=True)
    if "value" in got:
        rows = [*_read(out, job.case, job.robot), {**got, "commit": commit, "at": time.strftime("%Y-%m-%d %H:%M:%S")}]
        cachefile.rewrite(_file(out, job.case, job.robot),
                          (json.dumps(sorted(rows, key=lambda r: r["run"]), indent=2) + "\n").encode("utf-8"))


def pairs_for(robots: list[str] | None = None, cases: list[str] | None = None) -> list[tuple[Path, str]]:
    """The shipped pairs asked for, but no case that asks a question: its chance level is a blind guess's."""
    chosen = [(path, robot) for path, robot in shipped()
              if (not robots or robot in robots) and (not cases or path.stem in cases) and not load_case(path).answer]
    if not chosen:
        raise ValueError(f"no shipped pair has robot in {robots} and case in {cases}")
    return chosen


def plan(pairs: list[tuple[Path, str]], runs: int, out: Path) -> list[Job]:
    """The runs still to do, every pair's first before any pair's second."""
    jobs = []
    for path, robot in pairs:
        case = case_for(path, robot)
        world = case.seeds.dev + case.seeds.test
        done = {r["run"] for r in _read(out, case.id, robot)}
        jobs += [Job(CaseArg.of(path).inside(), case.id, robot, world[i % len(world)], i)
                 for i in range(runs) if i not in done]
    return sorted(jobs, key=lambda j: j.run)


def sweep(runs: int, robots: list[str] | None = None, cases: list[str] | None = None, workers: int | None = None,
          table: bool = False, out: Path = OUT, pairs: list[tuple[Path, str]] | None = None) -> int:
    """`runs` runs of each pair, those already in `out` left alone. `pairs`: these, shipped or not."""
    pairs = pairs_for(robots, cases) if pairs is None else pairs
    out.mkdir(parents=True, exist_ok=True)
    head, dirty = git_commit()
    commit = head[:12] + ("+dirty" if dirty else "")
    jobs = plan(pairs, runs, out)
    here = [j for j in jobs if not lane.unavailable(j.robot)]
    stacks = [j for j in jobs if lane.unavailable(j.robot)]
    if here:  # before the stacks, whose clock their load would disturb
        with ProcessPoolExecutor(workers or default_workers()) as pool:
            running = {pool.submit(_here, job): job for job in here}
            for future in as_completed(running):
                _keep(out, running[future], _or_why(future.result), commit)
    if stacks:  # as many at once as the machine's keeper finds room for
        lane.image({j.robot for j in stacks})
        all_of([lambda job=job: _or_why(lambda: _in_stack(job)) for job in stacks],
               lambda i, got: _keep(out, stacks[i], got, commit), at_once=usable_cpus())
    levels = {f"{path.stem}__{robot}": level(_read(out, case_for(path, robot).id, robot)) for path, robot in pairs}
    for pair, row in levels.items():
        print(f"{pair}: {row}")
    if table:
        write_table(levels)
    short = [f"{pair}: {row['n']} of {runs}" for pair, row in levels.items() if row["n"] < runs]
    if short:
        print(f"rtb dev chance: {len(short)} pairs short of runs ({'; '.join(short)})")
    return Exit.NO_VERDICT if short else Exit.PASSED  # a sweep judges nothing, so it never fails


def level(runs: list[dict]) -> dict:
    values = [r["value"] for r in runs]
    return {"mean": round(sum(values) / len(values), 4) if values else None, "max": max(values, default=None),
            "moved": sum(r["moved"] for r in runs), "success": sum(r["success"] for r in runs), "n": len(runs),
            "seeds": sorted({r["seed"] for r in runs}), "date": max((r["at"] for r in runs), default="")[:10]}


def write_table(levels: dict[str, dict]) -> None:
    """In the manifest's order. A pair with no run stays as it was."""
    table = yamlfile.load(CHANCE_LEVELS) or {} if CHANCE_LEVELS.exists() else {}
    table |= {pair: row for pair, row in levels.items() if row["n"]}
    lines = [HEADER]
    for path, robot in shipped():
        if (row := table.get(f"{path.stem}__{robot}")) is not None:
            shown = {**row, "date": f'"{row["date"]}"'}
            lines.append(f"{path.stem}__{robot}: {{{', '.join(f'{k}: {shown[k]}' for k in FIELDS)}}}")
    cachefile.rewrite(CHANCE_LEVELS, ("\n".join(lines) + "\n").encode("utf-8"))


HEADER = """\
# The graded score's chance level per shipped pair: what random commands score at the pair's own limit, judged as a live
# agent that never closes (`score.value`; docs/architecture.md, "The score"). `mean` and `max` over `n` runs, `moved`
# of them moving the robot at all, `success` of them succeeding, on the world seeds `seeds`, measured on `date`. Written
# by `rtb dev chance --table` (rtb/testing/chance.py). A pair that isn't here has no measured chance."""
