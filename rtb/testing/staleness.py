"""The staleness sweep: at which stall of the physics' thread a robot's
reference run stops coming out as it does unstalled. It is benchmark maintenance, as `rtb dev chance` is, and no test.

`rtb dev staleness` runs the reference on a real-time robot's case with the kit's test-only `stall` fault
(rtb/hosts/realtime/kit.py: the physics' thread held X ms at seeded moments, `--per-min` of them a minute), in the
robot's own stack, one container each (rtb/hosts/realtime/lane.py), its wall clock the world's. A run is judged as
`rtb dev baseline` would judge it, and the stall's own `world_late` is put out of the way: the run's gate is judged a second
time with only the physics lag in the hold and catch-up seconds set aside. The real verdict stays in the row.
Per-second maxima cannot distinguish another physics stall in the same second.

**Rounds.** A round is, for each robot, one unstalled run and one run at each X, the stalls' seed the round's number; a round
ends before the next starts, so a sweep stopped at any moment has balanced cells. At most `--at-once` stacks run together,
never two of one robot. `--budget-min` starts no round that the mean round so far wouldn't see end in the minutes left.
A sweep that finds three jobs in a row that could not run at all (Docker down, no room) stops, exit 2.

**What it writes**, under runs/staleness/<name>/ (never committed; `<name>` is `windows` or `linux` by default):
- `<case>__<robot>.json`, one per pair: `rows`, one per run that ran, each with its cell (`round`, `seed`, `ms`, `per_min`), and
  `errors`, the jobs that could not run. A job whose row is there is not run again, so a sweep stopped at any point goes on
  where it was; an error is run again. Use a new name for a different source tree. Earlier records remain readable.
- `summary.json` and `summary.md`, over every row there: per robot a table, a row an X (X = 0 first), and its proposal.

**How a run is read** (`kind`, `fails`). Unstalled: X = 0, or the run ended before its first hold. Dropped, by reason, counted
and in no cell: the machine's own void, or RTB's, in that second verdict (`clock_stepped`, `cap_lost`, `devices_failed`,
`tty_failed`, `host_unseen`, `camera_failed`, a symptom the host starved), or a second with lag over the robot’s limit that
holds no stall nor follows one.
Kept: everything else, `world_late` at the stall's own seconds included. A kept run passes when
- it matches the baseline as a reference's run must: success, time to success inside the robot's band, the safety counts
  (`baselines.compare`).
- its end pose is no farther from the unstalled runs' mean than the farthest of them, in position and in yaw (unjudged with
  fewer than MIN_UNSTALLED of them). A fixed base says nothing about arm motion and cannot set a limit.
- with the injected lag set aside the gate says nothing else: no void, no scored symptom, no unit's death among them.

**The proposal** reads "the largest X at which every run succeeds inside the robot's own time band and its end pose is inside the
spread of unstalled reruns, halved" two ways, and gives both: `x_pass`, the largest X such that it and every smaller X
measured passed in all their kept runs, at least MIN_RUNS of them, and the limit proposed as half of it (the first reading); and
the same with the end pose required inside half the unstalled spread, the limit proposed as that X itself (the second). A cell's
bound is the 95% upper limit on the share of runs that would fail when all n kept runs passed: 1 - 0.05 ** (1 / n).
"""

from __future__ import annotations

import json
import math
import statistics
import time
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path

from ..core import provenance, stopping
from ..core.agents import Reference
from ..core.case_arg import CaseArg
from ..core.pairs import case_for
from ..core.runner import RUNS_DIR, run_episode
from ..core.runs import Pool
from ..core.voids import camera_voids
from ..core.world import REPO
from ..engines import plant_factory
from ..hosts import machine
from ..hosts.realtime import Limits, lane
from ..kits import KITS
from ..kits.wire import realtime
from ..robots.traits import traits_for
from . import baselines
from .chance import write_whole

OUT = RUNS_DIR / "staleness"
XS = (50.0, 100.0, 150.0, 250.0, 400.0)  # ms held
CASE = "h1-go"
LATE_MS = 20.0  # a second with lag over this is in the row's `late`
MIN_RUNS = 4  # kept runs a cell needs to set a proposal
MIN_UNSTALLED = 3  # unstalled runs the end pose's spread needs
STUCK = 3  # jobs in a row that could not run at all, past which the sweep stops
# voids that are the machine's, or RTB's own, whatever the stall
MACHINE = ("clock_stepped", "cap_lost", "devices_failed", "tty_failed", "host_unseen", "camera_failed")


@dataclass(frozen=True)
class Job:
    path: str  # the case file, from the repository's root (where the world image has it too)
    case: str
    robot: str
    seed: int  # the world's
    round: int  # also the stall's seed
    ms: float  # 0: no stall
    per_min: float  # 0 for no stall: the unstalled arm is the cell of every rate

    @property
    def key(self) -> tuple:
        return (self.round, self.seed, self.ms, self.per_min)


# ---------------------------------------------------------------- one run, in the world's container


def without_stall_lag(report: dict, seconds: set[int]) -> dict:
    """Rejudge the same host samples without the injected physics delay. Raising the limit also hides device stalls."""
    return {**report, "seconds": [[t, 0 if t in seconds else lag, *rest] for t, lag, *rest in report["seconds"]]}


def run_once(path: str, robot: str, seed: int, ms: float, per_min: float, stall_seed: int) -> dict:
    """One run, in the world's container (the lane's `call`): its row. The stall is set on the kit's class before the
    episode makes the kit, in this one-episode process, as lekiwi's `records` is in tests/test_lekiwi_realtime.py's
    `bus_log_run`."""
    from ..hosts.realtime.kit import Stall, stall_moments
    from ..kits import kit_module

    case = case_for(CaseArg.from_root(path).source, robot)
    if ms > 0:
        kit_module(robot).Kit.stall = Stall(ms, stall_moments(per_min, stall_seed, case.limit()))
    plant = plant_factory(case)()
    try:
        result = run_episode(plant, case, seed, Reference())
        kit = plant.adapter
        report = kit.host.report()
        anchor_s = kit.phase.anchor_ns / 1e9
        made = [] if kit.stall is None else [list(h) for h in kit.stall.made]
        held = {int(anchor_s + t + kit.step_ns / 1e9) for t, _ in made}  # the seconds whose steps started late by a hold
        judged = [r for r in report["seconds"] if r[0] >= int(anchor_s) + 1]  # the gate's: the ready line's second is the boot's

        affected = held | {second + 1 for second in held}  # catching up may run into the next second
        limit = kit.REALTIME.limits.lag_ms
        loose = kit.judged(report=without_stall_lag(report, affected))
        state = plant.truth()
        gate = result["plant"]["gate"]
        camera = camera_voids(result["plant"])
        scored, partial = whole_seconds(loose["scored"], state.t)
        return {**baselines.summarize(result), "score": result["score"]["value"],
                "problems": baselines.compare([result], baselines.load(case.id, robot)),
                "end": [*(float(v) for v in state.pos["robot"][:2]), float(state.extra["robots"]["robot"]["yaw"])],
                "made": made, "gate": {"void": gate["void"], "worst": gate["worst"]},
                "loose": {"void": loose["void"], "scored": scored, "partial": partial},
                "camera_void": camera[0]["failure"] if camera else None,
                "limit_ms": limit,
                "late": [[round(r[0] - anchor_s, 2), r[1], r[0] in affected] for r in judged if r[1] > min(LATE_MS, limit)],
                "lag_ms": max((r[1] for r in judged if r[0] in affected), default=None),
                "wall_s": result["clock"]["wall_s"]}
    finally:
        plant.close()


def whole_seconds(scored: list[dict], ended_s: float) -> tuple[list[dict], list[dict]]:
    """The gate's scored symptoms split into those that began in a second the run was whole in and those that began in the one it
    ended in. The Pupper's loop is counted at the physics' steps, which stop with the run, so that its last second reads as a
    slow loop (147 of 450 arrivals in an unstalled run) though it is no second of the run's: it is set aside, and kept in the row."""
    return [s for s in scored if s["t_s"] + 1 <= ended_s], [s for s in scored if s["t_s"] + 1 > ended_s]


# ---------------------------------------------------------------- the pair's file


def pair_file(out: Path, case: str, robot: str) -> Path:
    return out / f"{case}__{robot}.json"


def read_pair(out: Path, case: str, robot: str) -> dict:
    path = pair_file(out, case, robot)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"case": case, "robot": robot, "rows": [], "errors": []}


def _key_of(row: dict) -> tuple:
    return (row["round"], row["seed"], row["ms"], row["per_min"])


def keep(out: Path, job: Job, got: dict, commit: str) -> None:
    """A finished job in its pair's file: its row, or for one that could not run its error, which is run again next time."""
    pair = read_pair(out, job.case, job.robot)
    cell = {"round": job.round, "seed": job.seed, "ms": job.ms, "per_min": job.per_min}
    pair["errors"] = [e for e in pair["errors"] if _key_of(e) != job.key]
    if "error" in got:
        pair["errors"].append({**cell, **got})
    else:
        pair["rows"] = sorted([*(r for r in pair["rows"] if _key_of(r) != job.key),
                               {**cell, **got, "tree_fingerprint": provenance.stamp()["tree_fingerprint"],
                                "commit": commit, "at": time.strftime("%Y-%m-%d %H:%M:%S")}], key=_key_of)
    write_whole(pair_file(out, job.case, job.robot), json.dumps(pair, indent=2) + "\n")


def read_all(out: Path) -> tuple[list[dict], list[dict]]:
    """Every row and every error under `out`, each with its pair's case and robot."""
    rows, errors = [], []
    for f in sorted(out.glob("*__*.json")):
        pair = json.loads(f.read_text(encoding="utf-8"))
        rows += [{**r, "case": pair["case"], "robot": pair["robot"]} for r in pair["rows"]]
        errors += [{**e, "case": pair["case"], "robot": pair["robot"]} for e in pair["errors"]]
    return rows, errors


# ---------------------------------------------------------------- what is run


def jobs_of(round_: int, path: str, case: str, robots: list[str], seed: int, xs: tuple[float, ...], per_min: float) -> list[Job]:
    """A round's jobs, an X's runs of every robot together, so that two stacks at once are two robots'."""
    return [Job(path, case, robot, seed, round_, ms, 0.0 if ms == 0 else per_min) for ms in (0.0, *xs) for robot in robots]


def pending(jobs: list[Job], out: Path) -> list[Job]:
    done = {j.robot: {_key_of(r) for r in read_pair(out, j.case, j.robot)["rows"]} for j in jobs}
    return [j for j in jobs if j.key not in done[j.robot]]


def _in_stack(job: Job) -> dict:
    return lane.as_counted(lane.call(job.robot, run_once,
                                     [job.path, job.robot, job.seed, job.ms, job.per_min, job.round]))


def _round(jobs: list[Job], at_once: int, out: Path, commit: str) -> int:
    """`jobs` run, at most `at_once` at a time and never two of one robot together, each kept as it ends. How many ended in a
    row, at the round's end, that could not run. They are one pool's (rtb/core/runs.py): Ctrl-C or SIGTERM ends the
    stacks under way at once, one that waits for room or a boot too, and is raised once they are removed; until 30
    November 2026 an interrupt waited for each to end by itself."""
    waiting: deque[Job] = deque(jobs)
    running: list[Job] = []
    pool, stuck = Pool(), [0]

    def or_why(job: Job) -> dict:
        try:
            return _in_stack(job)
        except stopping.Stopped:  # the round's stop: its run says nothing
            raise
        except Exception as e:  # noqa: BLE001 - one run that cannot start or crashes (no room for an hour, a broken pool)
            return {"error": f"{type(e).__name__}: {str(e)[-1000:]}"}

    def ended(job: Job, began: float, got: dict) -> None:
        running.remove(job)
        stuck[0] = stuck[0] + 1 if "error" in got else 0
        keep(out, job, got, commit)
        print(_said(job, got, time.perf_counter() - began), flush=True)
        if stuck[0] >= STUCK:
            waiting.clear()  # the machine is down: start no more

    def more() -> bool:
        job = next((job for job in waiting
                    if len(running) < at_once and all(other.robot != job.robot for other in running)), None)
        if job is None:
            return False
        waiting.remove(job)
        running.append(job)
        began = time.perf_counter()
        pool.start(lambda: or_why(job), lambda got: ended(job, began, got))
        return True

    pool.play(more, lambda: bool(waiting))
    return stuck[0]


def _said(job: Job, got: dict, took_s: float) -> str:
    head = f"round {job.round} {job.robot} " + (f"stalled {job.ms:g} ms {job.per_min:g}/min" if job.ms else "unstalled")
    if "error" in got:
        return f"{head}: could not run ({got['error'][:200]}), {took_s:.0f} s"
    time_s = got["time_to_success_s"]
    seen = (f", held {got['made'][0][1]:.0f} ms x {len(got['made'])}, lag {_g(got['lag_ms'])} ms" if got["made"]
            else ", no hold made")
    return (f"{head}: {kind({**got, 'ms': job.ms})}, {'success' if got['success'] else 'no success'}"
            f"{'' if time_s is None else f' at {time_s:g} s'}{seen}, {took_s:.0f} s")


def swept(case_id: str, seed: int) -> list[str]:
    """The robots a sweep that names none is of: every one on the real-time host whose reference has a baseline of the
    case on the seed, since a run is judged against it (the B601, which drives nowhere, has none of h1-go)."""
    return [robot for robot in KITS if realtime(robot) is not None and baselines.path_for(case_id, robot).exists()
            and str(seed) in baselines.load(case_id, robot)["seeds"]]


def sweep(robots: list[str] | None = None, case_id: str = CASE, xs: tuple[float, ...] = XS, per_min: float = 3.0,
          rounds: int = 20, seed: int = 0, at_once: int = 2, budget_min: float | None = None, name: str | None = None,
          out_root: Path = OUT) -> int:
    """Run the rounds still to do up to round `rounds` (the module's text): 0 when it ends, by its rounds or its budget, 2 when
    jobs would not run. Rows already kept are left alone."""
    robots = list(robots or swept(case_id, seed))
    if not robots:
        raise ValueError(f"no robot on the real-time host has a baseline of {case_id} on seed {seed}: `rtb dev baseline` records one")
    if at_once < 1:
        raise ValueError("--at-once is 1 or more: the machine's keeper holds what it has no room for (rtb/keeper/)")
    if per_min <= 0 or not xs or any(x <= 0 for x in xs):
        raise ValueError("--per-min and every --x are above 0")
    path = (REPO / "cases" / f"{case_id}.yaml")
    for robot in robots:
        if realtime(robot) is None:
            raise ValueError(f"{robot} is not on the real-time host: its stalls are the simulator's")
        if str(seed) not in baselines.load(case_for(path, robot).id, robot)["seeds"]:
            raise ValueError(f"{case_id} has no baseline for {robot} on seed {seed}: `rtb dev baseline` records one")
    out = out_root / (name or ("windows" if machine.host().windows else "linux"))
    out.mkdir(parents=True, exist_ok=True)
    rows, _ = read_all(out)
    tree = provenance.stamp()["tree_fingerprint"]
    if rows and (not tree or any(row.get("tree_fingerprint") != tree for row in rows)):
        raise ValueError("staleness results have a different or unknown source tree. Choose a fresh --name")
    head, dirty = baselines.git_commit()
    commit = head[:12] + ("+dirty" if dirty else "")
    lane.image(set(robots))  # built once, before the threads ask for it
    rel = CaseArg.of(path).inside()
    began, round_times, code = time.perf_counter(), [], 0
    print(f"rtb dev staleness: {case_id} seed {seed}, {', '.join(robots)}, X in {', '.join(f'{x:g}' for x in xs)} ms at {per_min:g} a "
          f"minute, {at_once} at once, rounds up to {rounds}, in {out}", flush=True)
    for round_ in range(1, rounds + 1):
        todo = pending(jobs_of(round_, rel, case_id, robots, seed, xs, per_min), out)
        if not todo:
            continue
        spent = time.perf_counter() - began
        if budget_min is not None and round_times and spent + statistics.mean(round_times) > budget_min * 60:
            print(f"rtb dev staleness: round {round_} would not end in the budget ({spent / 60:.0f} of {budget_min:g} minutes spent, "
                  f"rounds take {statistics.mean(round_times) / 60:.1f})", flush=True)
            break
        t0 = time.perf_counter()
        stuck = _round(todo, at_once, out, commit)
        round_times.append(time.perf_counter() - t0)
        print(f"rtb dev staleness: round {round_} of {len(todo)} runs took {round_times[-1] / 60:.1f} minutes", flush=True)
        write_summary(out, commit)
        if stuck >= STUCK:
            print(f"rtb dev staleness: the last {stuck} jobs could not run: stopped", flush=True)
            code = 2
            break
    write_summary(out, commit)
    print(f"rtb dev staleness: {(time.perf_counter() - began) / 60:.0f} minutes; results in {out / 'summary.md'}", flush=True)
    return code


# ---------------------------------------------------------------- the numbers


def machine_void(row: dict) -> str | None:
    """Why a run is the machine's and no data (the module's text), or None."""
    void = row["loose"]["void"]
    if void and "starved" in void["why"]:
        return "host_starved"
    if void and void["failure"] in MACHINE:
        return void["failure"]
    if row.get("camera_void"):
        return row["camera_void"]
    if row["made"] and row.get("lag_ms") is None:
        return "missing_lag_sample"
    limit = row.get("limit_ms", Limits().lag_ms)
    if any(lag > limit and not explained for _, lag, explained in row["late"]):
        return "late_unexplained"
    return None


@dataclass(frozen=True)
class Dropped:
    """The machine's run, no data, by `machine_void`'s reason."""
    why: str

    def __str__(self) -> str:
        return f"dropped: {self.why}"


@dataclass(frozen=True)
class Unstalled:
    """The unstalled arm's run: X = 0, or it ended before its first hold."""

    def __str__(self) -> str:
        return "unstalled"


@dataclass(frozen=True)
class Kept:
    """A stalled run that counts in its cell."""

    def __str__(self) -> str:
        return "kept"


Kind = Dropped | Unstalled | Kept


def kind(row: dict) -> Kind:
    """How a run is read (the module's text): `Dropped`, `Unstalled` or `Kept`, written as `dropped: <reason>`, `unstalled`
    or `kept`."""
    if why := machine_void(row):
        return Dropped(why)
    return Unstalled() if row["ms"] == 0 or not row["made"] else Kept()


def _dropped_by(rows: list[dict]) -> Counter:
    """The dropped runs among `rows`, counted by reason."""
    return Counter(k.why for r in rows if isinstance(k := kind(r), Dropped))


def _yaw_off(a: float, b: float) -> float:
    return abs((a - b + math.pi) % (2 * math.pi) - math.pi)


def arm_of(rows: list[dict]) -> dict:
    """The unstalled runs' figures: their times, the mean of their end poses, and how far from it the farthest ends (None with
    fewer than MIN_UNSTALLED)."""
    times = [r["time_to_success_s"] for r in rows if r["time_to_success_s"] is not None]
    ends = [r["end"] for r in rows]
    arm = {"n": len(rows), "success": sum(r["success"] for r in rows), "in_band": sum(not r["problems"] for r in rows),
           "t_median": statistics.median(times) if times else None, "t_min": min(times, default=None),
           "t_max": max(times, default=None), "score": statistics.mean(r["score"] for r in rows) if rows else None,
           "centre": None, "spread_m": None, "spread_yaw": None}
    if ends:
        x, y = statistics.mean(e[0] for e in ends), statistics.mean(e[1] for e in ends)
        yaw = math.atan2(statistics.mean(math.sin(e[2]) for e in ends), statistics.mean(math.cos(e[2]) for e in ends))
        arm["centre"] = [x, y, yaw]
        if len(ends) >= MIN_UNSTALLED:
            arm["spread_m"] = max(math.hypot(e[0] - x, e[1] - y) for e in ends)
            arm["spread_yaw"] = max(_yaw_off(e[2], yaw) for e in ends)
    return arm


def pose_off(row: dict, arm: dict) -> tuple[float, float] | None:
    """How far a run's end pose is from the unstalled mean: metres and radians, None with no unstalled run."""
    if arm["centre"] is None:
        return None
    x, y, yaw = arm["centre"]
    return math.hypot(row["end"][0] - x, row["end"][1] - y), _yaw_off(row["end"][2], yaw)


def pose_ok(row: dict, arm: dict, share: float = 1.0) -> bool | None:
    """Whether the end pose is inside `share` of the unstalled spread, None when there is no spread to judge by."""
    if arm["spread_m"] is None:
        return None
    off = pose_off(row, arm)
    return off[0] <= share * arm["spread_m"] and off[1] <= share * arm["spread_yaw"]


def _label(problem: str) -> str:
    what = problem.split(": ", 1)[-1]
    return "success" if what.startswith("success") else "time band" if what.startswith(("time to success", "task ")) else \
        "no baseline" if what.startswith("no baseline") else "safety counts"


def fails(row: dict, arm: dict, share: float = 1.0) -> list[str]:
    """Which rules a kept run broke (the module's text), by name: `success`, `time band`, `safety counts`, `end pose`, and what
    else the gate said with the injected lag set aside (its failure's name). None: it passes. An end pose with no spread to judge
    by is not a fail."""
    void = row["loose"]["void"]
    found = [_label(p) for p in row["problems"]]
    if not row["success"]:
        found.append("success")
    if pose_ok(row, arm, share) is False:
        found.append("end pose")
    found += ([void["failure"]] if void else []) + [s["failure"] for s in row["loose"]["scored"]]
    return list(dict.fromkeys(found))


def bound(n: int) -> float:
    """The 95% upper limit on the share of runs that would fail, when all n passed."""
    return 1 - 0.05 ** (1 / n)


def cell_of(rows: list[dict], arm: dict, dropped: Counter, errors: int) -> dict:
    """A cell's figures from its rows (all stalled, at one X and rate): the kept ones, the dropped counted by reason."""
    kept = [r for r in rows if kind(r) == Kept()]
    first, half = [fails(r, arm) for r in kept], [fails(r, arm, 0.5) for r in kept]
    times = [r["time_to_success_s"] for r in kept if r["time_to_success_s"] is not None]
    shift = [t - arm["t_median"] for t in times] if arm["t_median"] is not None else []
    offs = [off for r in kept if (off := pose_off(r, arm)) is not None]
    labels = Counter(label for f in first for label in f)
    voids = Counter(r["gate"]["void"]["failure"] for r in rows if r["gate"]["void"])
    return {"kept": len(kept), "dropped": dict(dropped), "errors": errors, "gate_voids": dict(voids),
            "held_ms": statistics.median(h for r in kept for _, h in r["made"]) if kept else None,
            "lag_ms": statistics.median(r["lag_ms"] for r in kept if r["lag_ms"] is not None) if kept else None,
            "success": sum(r["success"] for r in kept), "in_band": sum(not r["problems"] for r in kept),
            "shift_median": statistics.median(shift) if shift else None, "shift_max": max(shift, key=abs, default=None),
            "pose_max_m": max((o[0] for o in offs), default=None), "pose_ok": sum(pose_ok(r, arm) is True for r in kept),
            "pose_half_ok": sum(pose_ok(r, arm, 0.5) is True for r in kept),
            "safety_ok": sum(not any(_label(p) == "safety counts" for p in r["problems"]) for r in kept),
            "other_ok": sum(not r["loose"]["void"] and not r["loose"]["scored"] for r in kept),
            "score": statistics.mean(r["score"] for r in kept) if kept else None,
            "passes": sum(not f for f in first), "passes_half": sum(not f for f in half),
            "fails": dict(labels), "bound": bound(len(kept)) if kept and not any(first) else None}


def proposal(cells: list[dict]) -> dict:
    """A robot's limit at one rate from its cells (the module's text): `x_pass`, the largest X that it and every smaller X
    measured passed in all their kept runs, at least MIN_RUNS of them, and the limit proposed, half of it; `x_pass_half` and
    its limit, the second reading. `why` says what stopped each, and `under` that it was runs failing at the smallest X
    measured: the limit is under it."""
    out: dict = {}
    for key, passes in (("", "passes"), ("_half", "passes_half")):
        best, why, under = None, None, False
        for c in sorted(cells, key=lambda c: c["ms"]):
            if why := c.get("unjudged"):
                break
            if c["kept"] < MIN_RUNS:
                why = f"{c['kept']} kept runs at {c['ms']:g} ms, {MIN_RUNS} needed"
                break
            if c[passes] < c["kept"]:
                why, under = f"{c['kept'] - c[passes]} of {c['kept']} runs fail at {c['ms']:g} ms", best is None
                break
            best = c
        out[f"x_pass{key}"] = None if best is None else best["ms"]
        out[f"lag_ms{key}"] = None if best is None else best["ms"] if key else best["ms"] / 2
        out[f"n{key}"] = None if best is None else best["kept"]
        out[f"bound{key}"] = None if best is None else bound(best["kept"])
        out[f"why{key}"], out[f"under{key}"] = why, under
    return out


def summarize(rows: list[dict], errors: list[dict] | None = None) -> list[dict]:
    """The sweep's figures from every row: a group for each case, seed and robot, with its unstalled arm, its cells (an X at a rate)
    and a proposal at each rate. Unreliable controls leave the comparison unjudged."""
    groups = []
    for (case, seed, robot) in sorted({(r["case"], r["seed"], r["robot"]) for r in rows}):
        mine = [r for r in rows if (r["case"], r["seed"], r["robot"]) == (case, seed, robot)]
        mine_errors = [e for e in errors or () if (e["case"], e["seed"], e["robot"]) == (case, seed, robot)]
        controls = [r for r in mine if kind(r) == Unstalled()]
        arm = arm_of(controls)
        issue = None
        if len(controls) < MIN_UNSTALLED:
            issue = f"{len(controls)} unstalled controls, {MIN_UNSTALLED} needed"
        elif any(fails(r, arm) for r in controls):
            issue = "unstalled controls failed the reference or gate checks"
        elif traits_for(robot).fixed_base:
            issue = "a fixed base cannot measure arm motion"
        arm["dropped"] = dict(_dropped_by([r for r in mine if r["ms"] == 0]))
        arm["errors"] = sum(e["ms"] == 0 for e in mine_errors)
        cells = []
        for per_min, ms in sorted({(r["per_min"], r["ms"]) for r in mine if r["ms"] > 0} | {(e["per_min"], e["ms"]) for e in mine_errors if e["ms"] > 0}):
            here = [r for r in mine if (r["per_min"], r["ms"]) == (per_min, ms)]
            dropped = _dropped_by(here)
            cell = cell_of(here, arm, dropped, sum((e["per_min"], e["ms"]) == (per_min, ms) for e in mine_errors))
            if issue:
                cell.update(unjudged=issue, passes=0, passes_half=0, bound=None)
            # `unstalled`: runs that ended before their first hold, which are the unstalled arm's
            cells.append({"ms": ms, "per_min": per_min, "unstalled": sum(kind(r) == Unstalled() for r in here), **cell})
        groups.append({"case": case, "seed": seed, "robot": robot, "unstalled": arm, "cells": cells,
                       "proposals": {str(per_min): proposal([c for c in cells if c["per_min"] == per_min])
                                     for per_min in sorted({c["per_min"] for c in cells})}})
    return groups


def write_summary(out: Path, commit: str) -> None:
    rows, errors = read_all(out)
    summary = {"commit": commit, "at": time.strftime("%Y-%m-%d %H:%M:%S"), "machine": machine.block(),
               "groups": summarize(rows, errors)}
    write_whole(out / "summary.json", json.dumps(summary, indent=2) + "\n")
    write_whole(out / "summary.md", render_md(summary))


def _of(k: int, n: int) -> str:
    return f"{k} of {n}"


def _g(value: float | None, digits: int = 4) -> str:
    return "-" if value is None else f"{value:.{digits}g}"


def render_md(summary: dict) -> str:
    out = [f"# Staleness sweep, {summary['at']} ({summary['commit']})", "",
           "The reference on the case, the physics' thread held X ms at seeded moments (the kit's test-only `stall`). Kept: the "
           "runs that count in the diagnostic comparison. Original gate voids count all runs at each requested delay, "
           "including dropped runs. They still invalidate the trial. Held: the median of the holds as "
           "made. Lag: the median of the worst lag in a stall's seconds. Success and band: kept runs that succeeded, and "
           "that matched the baseline (success, time inside the robot's band, the safety counts). Shift: time to success less "
           "the unstalled median, median and largest. Pose: the farthest kept end from the unstalled mean, then the runs "
           "inside the unstalled spread (inside half of it). Other rules: kept runs for which, with injected lag set aside, the "
           "gate says nothing else. Bound: the 95% upper limit on the share of runs that would fail, when all kept pass.", ""]
    for g in summary["groups"]:
        u = g["unstalled"]
        spread = ("not judged (fewer than %d runs)" % MIN_UNSTALLED if u["spread_m"] is None
                  else f"{u['spread_m'] * 100:.1f} cm and {math.degrees(u['spread_yaw']):.1f} deg")
        out += [f"## {g['robot']}: {g['case']}, seed {g['seed']}", "",
                f"Unstalled: {u['n']} run{'' if u['n'] == 1 else 's'}" +(f", dropped {_dropped(u['dropped'])}" if u["dropped"] else "")
                + (f", {u['errors']} could not run" if u["errors"] else "")
                + f"; {_of(u['success'], u['n'])} succeed, {_of(u['in_band'], u['n'])} match the baseline; time {_g(u['t_median'])} s"
                f" (from {_g(u['t_min'])} to {_g(u['t_max'])}); end pose spread {spread}; score {_g(u['score'])}.", "",
                "| X ms | per min | kept | dropped | original gate voids | held ms | lag ms | success | band | shift s | pose cm | pose in (half) | safety "
                "| other rules | score | diagnostic passes | fails | bound |", "|" + " --- |" * 18]
        for c in g["cells"]:
            dropped = _dropped(c["dropped"]) + (f" ({c['errors']} could not run)" if c["errors"] else "")
            k = c["kept"]
            out.append("| " + " | ".join([
                f"{c['ms']:g}", f"{c['per_min']:g}", str(k), dropped, _dropped(c["gate_voids"]),
                _g(c["held_ms"]), _g(c["lag_ms"]), _of(c["success"], k),
                _of(c["in_band"], k), f"{_g(c['shift_median'])} / {_g(c['shift_max'])}",
                "-" if c["pose_max_m"] is None else f"{c['pose_max_m'] * 100:.1f}",
                f"{_of(c['pose_ok'], k)} ({c['pose_half_ok']})", _of(c["safety_ok"], k), _of(c["other_ok"], k), _g(c["score"]),
                "unjudged" if c.get("unjudged") else _of(c["passes"], k), ", ".join(f"{name} {n}" for name, n in sorted(c["fails"].items())) or "-",
                "-" if c["bound"] is None else f"{c['bound']:.0%}"]) + " |")
        out.append("")
        for per_min, p in g["proposals"].items():
            out.append(f"Proposal at {float(per_min):g} a minute: " + _proposal_text(p))
        out.append("")
    return "\n".join(out) + "\n"


def _dropped(dropped: dict) -> str:
    return ", ".join(f"{n} {why}" for why, n in sorted(dropped.items())) or "0"


def _proposal_text(p: dict) -> str:
    """A proposal for a person: both readings of §2.7's "halved" (the module's text), and what stopped them."""
    if p["x_pass"] is None:
        return f"none ({p['why']})."
    first = (f"`x_pass` {p['x_pass']:g} ms, so `lag_ms` {p['lag_ms']:g} (half the largest passing X); "
             f"n = {p['n']} kept runs at it, the share failing under {p['bound']:.0%} at 95%")
    second = ("with the end pose inside half the unstalled spread, " + (
        f"`x_pass` {p['x_pass_half']:g} ms, so `lag_ms` {p['lag_ms_half']:g}" if p["x_pass_half"] is not None
        else f"none ({p['why_half']})"))
    return f"{first}; {second}. Provisional: these runs, this case and seed, this rate, this platform."