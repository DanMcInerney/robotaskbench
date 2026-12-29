"""The reference's recorded results, `tests/baselines/<case>__<robot>.json`, and the suite's comparison with them.

MuJoCo repeats exactly, so a run must match exactly. A robot on the real-time host runs on the wall's clock, so its time
may be within its kit's band. A versus case has one file a side, `versus/<case>__<kit>__<side>.json`. Record them again
(`rtb dev baseline`) after a deliberate change to a robot, world, case or the reference."""

from __future__ import annotations

import json
import multiprocessing
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path

from ..core import cachefile
from ..core.agents import Reference
from ..core.case import SIDES, load_case
from ..core.case_arg import CaseArg
from ..core.pairs import CASES, VERSUS_CASES, attempt, case_for
from ..core.reference_time import MATCH_KEYS, baseline_path, versus_baseline_path
from ..core.runner import reference_run, refuse_void, run_match
from ..core.world import REPO
from ..engines import plant_factory
from ..hosts import machine
from ..trial import lane

EXACT_TIME_S = 0.1
COUNTS = ("contacts", "near_misses", "static_bumps", "falls")


def pinned(case_path: CaseArg | str | Path) -> CaseArg:
    """A baseline's case is a file: a chain's text is refused."""
    named = CaseArg.of(case_path)
    if named.chain is not None:
        raise ValueError(f"a baseline is the record of a pinned case, and {named.chain!r} is a chain's text: write it "
                         "as a short file in cases/, list it in cases/shipped.yaml, and record that file's "
                         "baseline")
    return named


def time_band(robot: str, tasks: Sequence[str] = (), baseline_s: float | None = None) -> tuple[float, str]:
    """How far a time over `tasks` (their categories) may be from the baseline's, either way, and where that comes from.
    A kit's band for a task overrides its general one; a kit may give a share of `baseline_s` instead."""
    from ..kits.wire import kit_link

    link = kit_link(robot)
    if link is None or link.realtime is None:
        return EXACT_TIME_S, "a lockstep run repeats exactly"
    declared = link.realtime
    if declared.time_band_s is None and declared.time_band_rel is None:
        raise ValueError(f"{robot} runs on the wall's clock and its kit sets neither `Realtime.time_band_s` nor "
                         "`Realtime.time_band_rel`: calibrate one from its reruns before comparing a baseline")
    if declared.time_band_rel is not None:
        kits = 0.0 if baseline_s is None else declared.time_band_rel * baseline_s
        source = (f"{robot}'s band on the wall's clock, {declared.time_band_rel:.0%} of the baseline's time "
                  f"({'none' if baseline_s is None else format(baseline_s, 'g') + ' s'}), `Realtime.time_band_rel` from "
                  f"its kit (rtb/robots/{robot}/wire.py's REALTIME)")
    else:
        kits = declared.time_band_s
        source = (f"{robot}'s band on the wall's clock, `Realtime.time_band_s` from its kit "
                  f"(rtb/robots/{robot}/wire.py's REALTIME)")
    by_task = link.task_bands_s
    own = [task for task in tasks if task in by_task]
    if not own:
        return kits, source
    bands = (f"{robot}'s band for {' and '.join(own)} on the wall's clock, `TASK_BANDS_S` from its kit "
             f"(rtb/robots/{robot}/wire.py)")
    if len(own) == len(tasks):
        return sum(by_task[task] for task in own), bands
    return sum(by_task[task] for task in own) + kits, f"{bands}, and for the rest {source}"


def load(case_id: str, robot: str) -> dict:
    path = baseline_path(case_id, robot)
    if not path.exists():
        raise FileNotFoundError(f"no baseline {path.relative_to(REPO)}; record it with "
                                f"`python -m rtb dev baseline cases/{case_id}.yaml --robot {robot}`")
    return json.loads(path.read_text(encoding="utf-8"))


def summarize(result: dict) -> dict:
    safety = result["safety"]
    # each task's own time, of which its limit is a multiple
    parts = {"parts_s": [t["time_s"] for t in result["tasks"]]} if result.get("tasks") else {}
    return {"success": bool(result["success"]), "time_to_success_s": result["time_to_success_s"], **parts,
            **{k: len(safety[k]) for k in COUNTS}}


def git_commit() -> tuple[str, bool]:
    """(HEAD, whether the tree has changes)."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()
    return git("rev-parse", "HEAD"), bool(git("status", "--porcelain"))


def stamp() -> str:
    """The tree that records a baseline."""
    commit, dirty = git_commit()
    return commit + ("+dirty" if dirty else "")


def record(case_path: CaseArg | str | Path, robot: str | None = None, commit: str | None = None) -> list[Path]:
    """On every dev and test seed of the case, a match's on both sides. A file is written once all its runs have
    counted."""
    commit, named = commit or stamp(), pinned(case_path)
    match = load_case(named.source).match is not None
    case = case_for(named.source, robot)
    if not match and (reasons := attempt(case, robot)):
        raise ValueError(f"{case.id} with {robot} is N/A, so it has no reference run: {'; '.join(reasons)}")
    kit = case.kit if match else case.robot.name
    seeds = [*case.seeds.dev, *case.seeds.test]
    if lane.unavailable(kit) is None:
        with multiprocessing.get_context("spawn").Pool(min(len(seeds), max(1, int(machine.host().usable().count)))) as pool:
            results = pool.starmap(reference_match_here if match else reference_here, [(named.host_ref(), kit, seed) for seed in seeds])
    elif match:
        results = [lane.in_match_stack(named, kit, reference_match_here, [seed]) for seed in seeds]
    else:
        results = lane.counted(kit, reference_here, [[named.inside(), kit, seed] for seed in seeds])
    if match:
        files = {versus_baseline_path(case.id, kit, side): {
            r["seed"]: {**summarize(r["sides"][side]), **{k: r[k] for k in MATCH_KEYS}} for r in results} for side in SIDES}
    else:
        files = {baseline_path(case.id, kit): {r["seed"]: summarize(r) for r in results}}
    for side, (path, by_seed) in zip(SIDES if match else (None,), files.items(), strict=True):
        text = json.dumps({"case": case.id, "robot": kit, **({"side": side} if match else {}), "engine": case.engine,
                           "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "commit": commit,
                           "seeds": {str(seed): by_seed[seed] for seed in sorted(by_seed)}}, indent=2) + "\n"
        path.parent.mkdir(parents=True, exist_ok=True)
        cachefile.rewrite(path, text.encode("utf-8"))
    return list(files)


def record_all(robot: str | None = None, said=print) -> list[str]:
    """Every shipped and versus pair, or only `robot`'s. What failed, a line each: it stops no other pair."""
    from ..core.pairs import shipped, versus

    pairs = [(path, kit) for path, kit in (*shipped(), *versus()) if robot in (None, kit)]
    if not pairs:
        raise ValueError(f"no shipped or versus pair has {robot!r}")
    began, failed = stamp(), []  # each file written makes the tree read changed
    for path, kit in pairs:
        try:
            for file in record(path, kit, began):
                said(str(file))
        except Exception as e:
            failed.append(f"{path.stem} with {kit}: {type(e).__name__}: {' '.join(str(e).split())}")
            said(f"FAILED {failed[-1]}")
    return failed


def reference_here(case: str, robot: str, seed: int) -> dict:
    """One seed's result that counts, in a process or container of its own."""
    body = case_for(CaseArg.from_root(case).source, robot)
    return reference_run(plant_factory(body), body, seed)


def reference_match_here(case: str, kit: str, seed: int) -> dict:
    """The reference against itself on one seed. A match that its host voided raises `RunVoid`."""
    body = case_for(CaseArg.from_root(case).source, kit)
    plant = plant_factory(body)()
    try:
        record = run_match(plant, body, seed, Reference(), Reference())
    finally:
        plant.close()
    return refuse_void(record)


def compare(results: list[dict], baseline: dict) -> list[str]:
    """What in the reference's `results` does not match `baseline`; empty when they match."""
    tasks = load_case((VERSUS_CASES if "side" in baseline else CASES) / f"{baseline['case']}.yaml").category
    problems = []
    for r in results:
        side = f" side {baseline['side']}" if "side" in baseline else ""
        tag = f"{baseline['case']}/{baseline['robot']}{side} seed {r['seed']}"
        want = baseline["seeds"].get(str(r["seed"]))
        if want is None:
            problems.append(f"{tag}: no baseline for this seed")
            continue
        got = summarize(r)
        if got["success"] != want["success"]:
            problems.append(f"{tag}: success {got['success']}, baseline {want['success']}")
        t0 = want["time_to_success_s"]
        times = [("time to success", tasks, got["time_to_success_s"], t0)]
        parts, parts0 = got.get("parts_s", []), want.get("parts_s", [])
        if len(parts) == len(parts0) == len(tasks):
            times += [(f"task {i} ({task})", [task], *pair) for i, (task, *pair) in enumerate(zip(tasks, parts, parts0), 1)]
        for what, done, t, was in times:
            band, source = time_band(r.get("robot") or baseline["robot"], done, t0)  # a share is of the whole's time
            if (t is None) != (was is None) or (t is not None and abs(t - was) > band + 1e-9):
                problems.append(f"{tag}: {what} {t} s, baseline {was} s (allowed ±{band:g} s: {source})")
        for k in COUNTS:
            if got[k] != want[k]:
                problems.append(f"{tag}: {got[k]} {k.replace('_', ' ')}, baseline {want[k]}")
    return problems
