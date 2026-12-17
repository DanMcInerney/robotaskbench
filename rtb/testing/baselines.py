"""Recorded reference results per case and robot, and the comparison the suite makes against them.

A baseline is `tests/baselines/<case>__<robot>.json`: per seed, the reference's success, time to success and safety
counts (contacts, near misses, static bumps, falls).

MuJoCo repeats exactly, so a run must match exactly: success equal, time within 0.1 s, every count equal. A robot on
the real-time host runs on the wall's clock, which doesn't repeat: its time is within its kit's band instead
(`Realtime.time_band_s`, or the kit's own for a task whose reruns spread wider, or a share of the baseline's own time
where the reruns spread with the time walked, `Realtime.time_band_rel`), its success and counts still exact
(`time_band`). A task is known by its category, which the case says and the end of its id does not: an h2-carry-dock
would have a Carry, and an h1-push-b be a Push. In a case of several tasks each task's time is compared too, within
its own band, so a slow Dock does not pass inside the Carry's.

Re-record after a deliberate change to a robot, world, case or the reference (`rtb dev baseline <case> --robot R`), and
say why in the commit; `rtb dev baseline --all [--robot R]` records every pair's (`record_all`), and a script some of them
(`record_pairs`). However many there are, recording.py makes their runs: every image first, before any file is
written, then as many runs at once as this machine safely can, lockstep ones before real-time ones. A robot that runs
only in the world image (the TurtleBot3) is recorded there, from any host. A baseline is only of runs that count: a run
its host voids is run again, VOID_TRIES in all, and the baseline fails naming each void (`rtb.core.runner.RunVoid`). Its
file is written whole, once every one of its runs has counted. Its `commit` is the tree's `stamp` before the first run
of the recording, however many pairs that holds: each file written makes the tree read changed.

A versus case's baselines are one per side, `tests/baselines/versus/<case>__<kit>__<side>.json`, each in the same form
(`record_match`): per seed, that side's result in the case's reference against itself, the house's reference on the
other side (`reference_match`), and the match's outcome, what decided it and when (`outcome`, `decided_by`,
`decided_t`: `MATCH_KEYS`), the same in both files. A match ends at its decision, so the side that
lost a seed has no time on it. Each side's results compare with its own file as a lone solver's do (`compare`).
`rtb dev baseline` records both.
"""

from __future__ import annotations

import json
import subprocess
import time
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from ..core import cachefile
from ..core.agents import Reference
from ..core.case import SIDES, Case, load_case
from ..core.case_arg import CaseArg
from ..core.pairs import CASES, VERSUS_CASES, attempt, case_for  # tests and replay.py import case_for from here
from ..core.reference_time import BASELINES, MATCH_KEYS, baseline_path, versus_baseline_path
from ..core.runner import reference_run, refuse_void, run_match
from ..core.world import REPO
from ..engines import plant_factory

if TYPE_CHECKING:  # its imports cost 0.9 s, which a run's own process and container, which import this, don't pay
    from .recording import Pair, PairEnd

EXACT_TIME_S = 0.1
COUNTS = ("contacts", "near_misses", "static_bumps", "falls")


def pinned(case_path: CaseArg | str | Path) -> CaseArg:
    """The case a baseline is recorded for, which is a file: a chain's text is refused, here alone, before anything
    runs (`record`, `record_match`, and `rtb dev baseline` through them)."""
    named = CaseArg.of(case_path)
    if named.chain is not None:
        raise ValueError(f"a baseline is the record of a pinned case, and {named.chain!r} is a chain's text: write it "
                         "as a short file in cases/ (docs/architecture.md), list it in cases/shipped.yaml, and record that file's "
                         "baseline")
    return named


def time_band(robot: str, tasks: Sequence[str] = (), baseline_s: float | None = None) -> tuple[float, str]:
    """How far a reference's time to success over `tasks` (the categories of a whole case's, or one of them) may be from
    its baseline's, either way, and where that comes from: MuJoCo's exact repeat, or for a robot on the real-time host,
    which runs on the wall's clock, its kit's `Realtime.time_band_s`. A kit's own band for a task (`kits.wire.task_bands`)
    overrides that one, where the task's reruns spread wider: over several tasks, their own bands together, with the
    kit's once for the rest of them. A kit whose reruns spread with the time it walks declares a share of the baseline's
    time instead (`Realtime.time_band_rel`), taken of `baseline_s`, the baseline's time for the seed: with none, there is
    no time to take a share of, the band is 0 and only a comparison of nothing with nothing meets it. Such a robot with no
    band set has no comparison to make, and says so."""
    from ..kits.wire import realtime, task_bands

    declared = realtime(robot)
    if declared is None:
        return EXACT_TIME_S, "a lockstep run repeats exactly"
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
    by_task = task_bands(robot)
    own = [task for task in tasks if task in by_task]
    if not own:
        return kits, source
    bands = (f"{robot}'s band for {' and '.join(own)} on the wall's clock, `TASK_BANDS_S` from its kit "
             f"(rtb/robots/{robot}/wire.py)")
    if len(own) == len(tasks):
        return sum(by_task[task] for task in own), bands
    return sum(by_task[task] for task in own) + kits, f"{bands}, and for the rest {source}"


def path_for(case_id: str, robot: str) -> Path:
    return baseline_path(case_id, robot)


def load(case_id: str, robot: str) -> dict:
    path = path_for(case_id, robot)
    if not path.exists():
        raise FileNotFoundError(f"no baseline {path.relative_to(REPO)}; record it with "
                                f"`python -m rtb dev baseline cases/{case_id}.yaml --robot {robot}`")
    return json.loads(path.read_text(encoding="utf-8"))


def summarize(result: dict) -> dict:
    """What a baseline keeps of one episode's result (a full result, or a row of `rtb dev gates`)."""
    safety = result["safety"]
    # a case with several tasks: how long the reference took over each, from when it was given, which each task's
    # limit is a multiple of (`reference_time.task_times`)
    parts = {"parts_s": [t["time_s"] for t in result["tasks"]]} if result.get("tasks") else {}
    return {"success": bool(result["success"]), "time_to_success_s": result["time_to_success_s"], **parts,
            **{k: len(safety[k]) for k in COUNTS}}


def git_commit() -> tuple[str, bool]:
    """(HEAD, whether the tree has changes)."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()
    return git("rev-parse", "HEAD"), bool(git("status", "--porcelain"))


def stamp() -> str:
    """A baseline's `commit`: the tree that recorded it, HEAD and `+dirty` where the tree has changes."""
    commit, dirty = git_commit()
    return commit + ("+dirty" if dirty else "")


def record(case_path: CaseArg | str | Path, robot: str, *, commit: str | None = None) -> Path:
    """Run the reference on every dev and test seed and write the case's baseline for `robot` (the module's text). Its
    `commit` is the tree's `stamp`, or the one given."""
    (path,) = _recorded(_solo(case_path, robot, commit or stamp()))
    return path


def record_match(case_path: CaseArg | str | Path, kit: str | None = None, *, commit: str | None = None) -> list[Path]:
    """Run a versus case's reference against itself on every dev and test seed, `kit` on both sides (its file's unless
    given: one of the kits the versus manifest lists for it), and write each side's baseline (the module's text). Their
    `commit` is as `record`'s."""
    return _recorded(_match(case_path, kit, commit or stamp()))


def record_all(robot: str | None = None, said=print) -> list[str]:
    """Every pair's baseline recorded again (`record_pairs`): each shipped pair's (cases/shipped.yaml) and each versus
    pair's (cases/versus.yaml), `robot`'s alone where given, so that each machine of a fleet can take its robots. A robot no pair has is refused (ValueError) before
    anything runs: a typo records nothing."""
    from ..core.pairs import shipped, versus

    pairs = [*shipped(), *versus()]
    if robot is not None and not any(kit == robot for _, kit in pairs):
        raise ValueError(f"no shipped or versus pair has {robot!r}: the robots with pairs are "
                         f"{', '.join(sorted({kit for _, kit in pairs}))}")
    return record_pairs([(path, kit) for path, kit in pairs if robot in (None, kit)], said)


def record_pairs(pairs: Iterable[tuple[CaseArg | str | Path, str]], said=print) -> list[str]:
    """These (case, robot) pairs' baselines recorded together, a versus case's as `record_match`'s and any other as
    `record`'s. Each file is said as it is written; a pair that fails (a refusal, its robot's image, every try of a run
    void) is said and passed, and the failures are returned, one line each, in the pairs' order. Every file has the
    same `commit` (the module's text). A signal stops it whole and raises KeyboardInterrupt (recording.py), with how
    many pairs aren't recorded said first."""
    from . import recording

    began = stamp()
    pairs, plans, written = list(pairs), [], 0

    def failed(case: CaseArg | str | Path, robot: str, error: Exception) -> str:
        return f"{Path(str(case)).stem} with {robot}: {type(error).__name__}: {' '.join(str(error).split())}"

    def heard(pair: Pair, end: PairEnd) -> None:
        nonlocal written
        if isinstance(end, recording.Failed):
            return said(f"FAILED {failed(pair.case, pair.robot, end.error)}")
        written += 1
        for path in end.files:
            said(str(path))

    for case, robot in pairs:
        try:
            match = load_case(pinned(case).source).match is not None
            plans.append((_match if match else _solo)(case, robot, began))
        except Exception as e:  # one pair's refusal is said, and the others are recorded
            plans.append(recording.Failed(e))
            said(f"FAILED {failed(case, robot, e)}")
    try:
        ends = iter(recording.record([plan for plan in plans if isinstance(plan, recording.Pair)], heard))
    except BaseException:
        said(f"stopped: {len(pairs) - written} of {len(pairs)} pairs weren't recorded")
        raise
    ended = [next(ends) if isinstance(plan, recording.Pair) else plan for plan in plans]
    return [failed(*pair, end.error) for pair, end in zip(pairs, ended, strict=True)
            if isinstance(end, recording.Failed)]


def _recorded(pair: Pair) -> list[Path]:
    """The pair's files, recorded alone; what it failed for is raised."""
    from . import recording

    (end,) = recording.record([pair])
    if isinstance(end, recording.Failed):
        raise end.error
    return list(end.files)


def _solo(case_path: CaseArg | str | Path, robot: str, commit: str) -> Pair:
    """What `record` records."""
    from .recording import Pair

    named = pinned(case_path)
    loaded = load_case(named.source)
    if loaded.match is not None:
        raise ValueError(f"a baseline records one solver's reference, and {loaded.id} is a match of two (`a` and "
                         "`b`): `record_match` records its sides'")
    case = case_for(loaded, robot)
    if reasons := attempt(case, robot):  # a baseline is only for a pair that can attempt its case
        raise ValueError(f"{case.id} with {robot} is N/A, so it has no reference run: {'; '.join(reasons)}")
    body = case.robot.name

    def write(results: list[dict]) -> list[Path]:
        return _write({path_for(case.id, body): _text(case, body, commit, {r["seed"]: summarize(r) for r in results})})

    return Pair(named, body, (*case.seeds.dev, *case.seeds.test), reference_here, write)


def _match(case_path: CaseArg | str | Path, kit: str | None, commit: str) -> Pair:
    """What `record_match` records."""
    from .recording import Pair

    named = pinned(case_path)
    case = case_for(named.source, kit)
    if case.match is None:
        raise ValueError(f"{case.id} has one solver: `record` records its baseline")

    def write(records: list[dict]) -> list[Path]:
        return _write({versus_baseline_path(case.id, case.kit, side): _text(
            case, case.kit, commit,
            {r["seed"]: {**summarize(r["sides"][side]), **{k: r[k] for k in MATCH_KEYS}} for r in records}, side=side)
            for side in SIDES})

    return Pair(named, case.kit, (*case.seeds.dev, *case.seeds.test), reference_match_here, write, match=True)


def _text(case: Case, robot: str, commit: str, seeds: Mapping[int, dict], **side: str) -> str:
    """A baseline's file."""
    return json.dumps({"case": case.id, "robot": robot, **side, "engine": case.engine,
                       "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "commit": commit,
                       "seeds": {str(seed): seeds[seed] for seed in sorted(seeds)}}, indent=2) + "\n"


def _write(files: Mapping[Path, str]) -> list[Path]:
    """Each file whole, over the one before it: which they are. All of their text is there before any is written."""
    for path, text in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        cachefile.rewrite(path, text.encode("utf-8"))
    return list(files)


def reference_here(case: str, robot: str, seed: int) -> dict:
    """In a run's own process or container (recording.py): the reference's result on one seed of the case it is named,
    of a run that counts."""
    body = case_for(CaseArg.from_root(case).source, robot)
    return reference_run(plant_factory(body), body, seed)


def reference_match_here(case: str, kit: str, seed: int) -> dict:
    """In a run's own process or a match's stack, as `reference_here`: `reference_match` on one seed."""
    return reference_match(CaseArg.from_root(case).source, seed, kit)


def reference_match(case_path: str | Path, seed: int, kit: str | None = None) -> dict:
    """A versus case's reference against itself on one seed, `kit` on both sides (its file's unless given), the house's
    reference on both sides, here, if it counts: a match its host voided, either side, raises `RunVoid`."""
    case = case_for(case_path, kit)
    plant = plant_factory(case)()
    try:
        record = run_match(plant, case, seed, Reference(), Reference())
    finally:
        plant.close()
    return refuse_void(record)


def compare(results: list[dict], baseline: dict | str | Path) -> list[str]:
    """Problems with `results` (episode results or `rtb dev gates` rows; only the reference's are compared) against
    `baseline` (a loaded baseline or its path). Empty: they match."""
    if not isinstance(baseline, dict):
        baseline = json.loads(Path(baseline).read_text(encoding="utf-8"))
    want_by_seed = baseline.get("seeds", {})
    rows = [r for r in results if r.get("agent", "reference") == "reference"]
    if not rows:
        return ["no reference results to compare"]
    tasks = load_case((VERSUS_CASES if "side" in baseline else CASES) / f"{baseline['case']}.yaml").category
    problems = []
    for r in rows:
        side = f" side {baseline['side']}" if "side" in baseline else ""  # a versus baseline's side
        tag = f"{baseline.get('case')}/{baseline.get('robot')}{side} seed {r['seed']}"
        want = want_by_seed.get(str(r["seed"]))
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
