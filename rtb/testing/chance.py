"""The graded score's chance level, measured: what a body with no idea of the task scores on each shipped pair. It is benchmark maintenance, as a baseline is, and no test.

`rtb dev chance` runs `RandomAgent` (rtb/core/agents.py), to the pair's own time limit, on the pair's dev and test seeds
in order, past them the same seeds again with the agent on a new seed of its own. Each run goes the way a live agent's
is judged: nobody closes, so the referee judges it at the limit, through the case's hold window
(`RandomAgent(closes=True)`), and `score.value` is that of the state the last tick left.

A robot on the real-time host runs in its own stack, one container each, as a reference's run does for `rtb dev baseline`
(rtb/hosts/realtime/lane.py), its wall clock the world's: as many at once as the machine's keeper has room for
(`_next_stack`). A run its host voids is run again, VOID_TRIES in all, and each void is kept beside
the run that counted. A lockstep robot (the Crazyflie) runs in this machine's processes, and they finish first: their
load would void the stacks' runs.

What it writes, under runs/chance/ (never committed):
- `<case>__<robot>.json`, one per pair: `runs`, one row per run that counted, and `unfinished`, the runs that didn't: every
  try voided, or the run failed. A run in `runs` is never run again, so a sweep stopped at any point goes on where it was
  and a finished pair is not touched; to measure a pair anew, delete its file.
- `summary.json` and `summary.md`, over every pair measured there so far: per pair the mean and the most of
  `score.value`, the successes, how far it got, the voids and what is unfinished.

`--table` also writes those pairs' levels into the committed table `CHANCE_LEVELS`. Until 1 December 2026 a batch's report set each pair's level beside its mean score; a run's report does not.
"""

from __future__ import annotations

import json
import os
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from ..core import stopping, yamlfile
from ..exits import Exit
from ..core.agents import RandomAgent
from ..core.case_arg import CaseArg
from ..core.case import load_case
from ..core.pairs import case_for, shipped
from ..core.runner import RUNS_DIR, VOID_TRIES, RunVoid, run_episode, until_counted
from ..core.runs import Pool
from ..core.world import REPO
from ..engines import plant_factory
from ..hosts import machine
from ..hosts.realtime import lane
from .baselines import git_commit
from .suite import default_workers

OUT = RUNS_DIR / "chance"
CHANCE_LEVELS = REPO / "tests" / "chance_levels.yaml"  # what `rtb dev chance --table` writes


def mean(xs) -> float | None:
    """The mean of `xs` that are not None, to 4 places; None for none."""
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 4) if xs else None


@dataclass(frozen=True)
class Job:
    path: str  # the case file, from the repository's root (where the world image has it too)
    case: str
    robot: str
    seed: int  # the world's
    run: int  # its number in the pair, and the agent's own seed


def run_once(path: str, robot: str, seed: int, run: int) -> dict:
    """One run, in this process: its row, of a run that counts. A robot that runs only in the world image has this
    called there, in a container of its own (the lane's `call`)."""
    case = case_for(REPO / path, robot)
    plant = plant_factory(case)()
    try:
        r = run_episode(plant, case, seed, RandomAgent(plant, seed=run, closes=True), counted=True)
    finally:
        plant.close()
    score = r["score"]
    return {"seed": r["seed"], "value": score["value"], "progress": score["progress"], "parts_done": score["parts_done"],
            "of": score["of"], "stopped_at": score["stopped_at"], "composite": r["composite"], "success": r["success"],
            "reached": r["success_reached"], "basis": r["success_basis"], "limit_s": r["limit_s"],
            "first_motion_t": r["first_motion_t"],
            "path_m": r["path_m"], "commands_sent": r["commands_sent"], "refusals": r["refusals"],
            "wall_s": r["clock"]["wall_s"]}


def _counted(once) -> dict:
    """`once()`'s row once a run counts (a void one raises `RunVoid`), each void before it kept in `voids`; only
    `voids`, when every one voided."""
    voids: list[dict] = []
    try:
        return {**until_counted(once, voids), "voids": voids}
    except RunVoid:
        return {"voids": voids, "why": f"every one of its {VOID_TRIES} runs was void"}


def _here(job: Job) -> dict:
    return _counted(lambda: run_once(job.path, job.robot, job.seed, job.run))


def _in_stack(job: Job) -> dict:
    return _counted(lambda: lane.as_counted(lane.call(job.robot, run_once, [job.path, job.robot, job.seed, job.run])))


# ---------------------------------------------------------------- the pair's file


def _file(out: Path, case: str, robot: str) -> Path:
    return out / f"{case}__{robot}.json"


def _read(out: Path, case: str, robot: str) -> dict:
    path = _file(out, case, robot)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"case": case, "robot": robot, "runs": [], "unfinished": []}


def write_whole(path: Path, text: str) -> None:
    """Written whole or not at all: a sweep may be stopped at any moment, and only ever by this process's main thread (also
    `rtb dev staleness`'s, rtb/testing/staleness.py)."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _keep(out: Path, job: Job, got: dict, commit: str) -> None:
    """A finished job's row, in its pair's file."""
    pair = _read(out, job.case, job.robot)
    pair["unfinished"] = [u for u in pair["unfinished"] if u["run"] != job.run]
    if "value" in got:
        pair["runs"] = sorted([*pair["runs"], {"run": job.run, **got, "commit": commit, "at": time.strftime("%Y-%m-%d %H:%M:%S")}],
                              key=lambda r: r["run"])
    else:
        pair["unfinished"].append({"run": job.run, "seed": job.seed, **got})
    write_whole(_file(out, job.case, job.robot), json.dumps(pair, indent=2) + "\n")


# ---------------------------------------------------------------- what is run


def pairs_for(robots: list[str] | None = None, cases: list[str] | None = None) -> list[tuple[Path, str]]:
    """The shipped (case file, robot) pairs asked for: every one, or those of the given robots and cases. A case that asks
    a question isn't among them: `RandomAgent` never answers, and its chance level is a blind guess's (`chance_level`)."""
    chosen = [(path, robot) for path, robot in shipped()
              if (not robots or robot in robots) and (not cases or path.stem in cases) and not load_case(path).answer]
    if not chosen:
        raise ValueError(f"no shipped pair has robot in {robots} and case in {cases}")
    return chosen


def plan(pairs: list[tuple[Path, str]], runs: int, out: Path) -> list[Job]:
    """The runs still to do for `runs` runs of each pair, every pair's first run before any pair's second: a sweep that
    stops early has its width."""
    jobs = []
    for path, robot in pairs:
        case = case_for(path, robot)
        world = case.seeds.dev + case.seeds.test
        done = {r["run"] for r in _read(out, case.id, robot)["runs"]}
        jobs += [Job(CaseArg.of(path).inside(), case.id, robot, world[i % len(world)], i)
                 for i in range(runs) if i not in done]
    return sorted(jobs, key=lambda j: j.run)


def _next_stack(waiting: deque[Job], running: list[Job]) -> Job | None:
    """The next job the machine's keeper has room for beside those running (rtb/keeper/client.py's `holds`). The
    keeper counts the trials it holds; those of the sweep's jobs that have started and not asked it yet are counted
    beside them. With none running the first starts whatever the keeper says: it waits at the keeper's door, or is
    refused by name."""
    from ..core.ending import MachineUnready
    from ..keeper import client as keeper

    try:
        coming = [lane.ask(job.robot) for job in running[len(keeper.status()["trials"]):]]
        for job in waiting:
            if keeper.holds(lane.ask(job.robot), beside=coming, most=1)["count"]:
                return job
    except MachineUnready:  # the machine doesn't say: asked again the next time round
        pass
    return waiting[0] if waiting and not running else None


def _or_why(run: Callable[[], dict]) -> dict:
    """What `run` returned; for one that cannot start or crashes (no room for an hour, a broken pool), why, which
    stops no other. A stop of the sweep is raised (rtb/core/stopping.py): its run says nothing."""
    try:
        return run()
    except stopping.Stopped:
        raise
    except Exception as e:  # noqa: BLE001
        return {"voids": [], "why": f"{type(e).__name__}: {str(e)[-1000:]}"}


def _finished(out: Path, job: Job, got: dict, commit: str) -> None:
    """A job that has ended: its row kept, and said, whatever it was."""
    _keep(out, job, got, commit)
    said = (f"score {got['value']:g} (progress {got['progress']:g}), {got['commands_sent']} commands, "
            f"{len(got['voids'])} voids, {got['wall_s']:g} s" if "value" in got else f"not counted: {got['why']}")
    print(f"{job.case} {job.robot} run {job.run} (seed {job.seed}): {said}", flush=True)


def sweep(runs: int, robots: list[str] | None = None, cases: list[str] | None = None, workers: int | None = None,
          table: bool = False, out: Path = OUT, pairs: list[tuple[Path, str]] | None = None) -> int:
    """Measure the chance level of the pairs asked for (the module's text): `runs` runs each, those already kept in `out`
    left alone. 0 when every pair has them all, else 2 (rtb/exits.py: nothing was judged, so never 1). `pairs` names pairs outside the shipped list (a test's)."""
    pairs = pairs_for(robots, cases) if pairs is None else pairs
    out.mkdir(parents=True, exist_ok=True)
    jobs = plan(pairs, runs, out)
    head, dirty = git_commit()
    commit = head[:12] + ("+dirty" if dirty else "")
    here = [j for j in jobs if not lane.unavailable(j.robot)]
    stacks = deque(j for j in jobs if lane.unavailable(j.robot))
    t0 = time.perf_counter()
    print(f"rtb dev chance: {len(jobs)} runs of {len(pairs)} pairs, {len(here)} lockstep, {len(stacks)} on the real-time host",
          flush=True)
    if here:
        with ProcessPoolExecutor(workers or default_workers()) as pool:
            running = {pool.submit(_here, job): job for job in here}
            for future in as_completed(running):
                _finished(out, running[future], _or_why(future.result), commit)
    if stacks:
        lane.image({j.robot for j in stacks})  # built once, before the threads ask for it
        pool, under_way = Pool(), []

        def ended(job: Job, got: dict) -> None:
            under_way.remove(job)
            _finished(out, job, got, commit)

        def more() -> bool:
            if (job := _next_stack(stacks, under_way)) is None:
                return False
            stacks.remove(job)
            under_way.append(job)
            pool.start(lambda: _or_why(lambda: _in_stack(job)), lambda got: ended(job, got))
            return True

        pool.play(more, lambda: bool(stacks))
    asked = [level(_read(out, case_for(path, robot).id, robot)) for path, robot in pairs]
    summary = {"commit": commit, "at": time.strftime("%Y-%m-%d %H:%M:%S"), "machine": machine.block(),
               "pairs": [level(json.loads(f.read_text(encoding="utf-8"))) for f in sorted(out.glob("*__*.json"))]}
    write_whole(out / "summary.json", json.dumps(summary, indent=2) + "\n")
    write_whole(out / "summary.md", render_md(summary))
    if table:
        write_table(asked)
    short = [f"{p['case']} {p['robot']}: {p['n']} of {runs}" for p in asked if p["n"] < runs]
    print(f"rtb dev chance: {time.perf_counter() - t0:.0f} s; results in {(out / 'summary.md')}"
          + (f"; {len(short)} pairs short of runs ({'; '.join(short)})" if short else ""), flush=True)
    return Exit.NO_VERDICT if short else Exit.PASSED  # a sweep judges nothing: short of runs is no verdict


# ---------------------------------------------------------------- the numbers


def level(pair: dict) -> dict:
    """What a pair's runs come to: the summary's row, the committed table's fields among it."""
    runs = pair["runs"]
    parts: dict[str, int] = {}
    for r in runs:
        parts[str(r["parts_done"])] = parts.get(str(r["parts_done"]), 0) + 1
    return {"case": pair["case"], "robot": pair["robot"], "n": len(runs), "seeds": sorted({r["seed"] for r in runs}),
            "mean": mean(r["value"] for r in runs), "max": max((r["value"] for r in runs), default=None),
            "moved": sum(r["first_motion_t"] is not None for r in runs),
            "success": sum(r["success"] for r in runs), "reached": sum(r["reached"] for r in runs),
            "progress": mean(r["progress"] for r in runs), "parts_done": dict(sorted(parts.items())),
            "of": next((r["of"] for r in runs), None), "path_m": mean(r["path_m"] for r in runs),
            "voids": sum(len(r["voids"]) for r in runs), "unfinished": pair["unfinished"],
            "date": max((r["at"] for r in runs), default="")[:10]}


def render_md(s: dict) -> str:
    out = [f"# Chance levels, {s['at']} ({s['commit']})", "",
           "`RandomAgent` to each pair's own limit, judged at the limit. A timed success there earns 0.95, else 0.9 "
           "times the progress of the final state. Moved: the runs in which the robot moved at all (the motion gate's). "
           "Reached: the check held at some tick, not necessarily at the limit. Parts: how many runs did that many of the "
           "task's parts.", "",
           "| case | robot | n | mean score | max | moved | success | reached | mean progress | parts (of N) | path m "
           "| voids | unfinished |", "|" + " --- |" * 13]
    for p in s["pairs"]:
        parts = ", ".join(f"{k}: {n}" for k, n in p["parts_done"].items()) + (f" (of {p['of']})" if p["of"] else "")
        why = "; ".join(f"run {u['run']}: {u['why']}" for u in p["unfinished"])
        out.append(f"| {p['case']} | {p['robot']} | {p['n']} | {p['mean']} | {p['max']} | {p['moved']} | {p['success']} "
                   f"| {p['reached']} | {p['progress']} | {parts} | {p['path_m']} | {p['voids']} | {why} |")
    return "\n".join(out) + "\n"


def write_table(levels: list[dict]) -> None:
    """The committed table, with these pairs' levels in place of what it held (a pair with no run left as it was), in the
    manifest's order. A row is a line, so a re-measured pair is a line of the diff."""
    table = yamlfile.load(CHANCE_LEVELS) or {} if CHANCE_LEVELS.exists() else {}
    for p in levels:
        if p["n"]:
            table[f"{p['case']}__{p['robot']}"] = {k: p[k] for k in ("mean", "max", "moved", "success", "n", "seeds", "date")}
    lines = [HEADER]
    for path, robot in shipped():
        if (row := table.get(f"{path.stem}__{robot}")) is not None:
            lines.append(f"{path.stem}__{robot}: {{mean: {row['mean']}, max: {row['max']}, moved: {row['moved']}, "
                         f"success: {row['success']}, n: {row['n']}, seeds: {row['seeds']}, date: \"{row['date']}\"}}")
    write_whole(CHANCE_LEVELS, "\n".join(lines) + "\n")


HEADER = """\
# The graded score's chance level per shipped pair: what random commands score at the pair's own limit, judged as a live
# agent that never closes (`score.value`). `mean` and `max` over `n` runs, `moved`
# of them moving the robot at all, `success` of them succeeding, on the world seeds `seeds`, measured on `date`. Written
# by `rtb dev chance --table` (rtb/testing/chance.py). A pair that isn't here has no measured chance."""
