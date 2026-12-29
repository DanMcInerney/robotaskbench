"""`rtb dev`: maintaining RTB itself. `rtb dev --help` lists the commands."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path

from .commands import Commands, arg, either
from .core.agents import AGENTS
from .core.case import Case
from .core.case_arg import CaseArg, resolve_case
from .exits import Exit, Refused
from .trial.world import key_value, options
from .validate import KITS

command = Commands("rtb dev", "Maintaining and qualifying RTB.")
command.section = "Commands"


class Once(argparse.Action):
    """An option that may be given once: argparse's own `store` keeps the last and says nothing."""

    def __call__(self, parser, namespace, values, option_string=None):
        if getattr(namespace, self.dest) is not None:
            parser.error(f"{option_string} takes one value here and was given twice: give it once")
        setattr(namespace, self.dest, values)


CASE = arg("case", help="a case's id (`rtb tasks` lists them), a case file's path, or a chain's text")
ROBOT = arg("--robot", action=Once,
            help="in place of the case's own; a match's is one that cases/versus.yaml lists for it")
NO_SAVE = arg("--no-save", action="store_true", help="keep no folder of it under runs/")


@command("test", "the suite: the free tests by default, before every change",
         either(arg("--full", dest="level", action="store_const", const="full", default="quick",
                    help="also those that boot a robot's containers: before a merge or a release"),
                arg("--manual", dest="level", action="store_const", const="manual",
                    help="only the manual tests, slow real-time stack tests no other level runs (which, and when to "
                         "run them: docs/architecture.md)")),
         arg("-n", "--workers", type=int, help="tests at once on each machine (default: by its CPUs and free memory)"),
         arg("--on", action="append", metavar="HOST",
             help="a machine for the tests that boot containers: `here`, or one that SSH reaches with no prompt and its "
                  "checkout of the same tree, from its home or absolute (lab-a:robotics/rtb); give one for each"),
         arg("--keep-going", action="store_true",
             help="run every test and show every failure, instead of stopping at the first"),
         arg("-k", "--keyword"))
def test(a) -> int:
    from .testing.suite import run

    return run(level=a.level, workers=a.workers, keyword=a.keyword, keep_going=a.keep_going, on=a.on)


@command("play", "one episode of a case with RTB's own agent (the reference by default), into runs/: exit 0 for a "
                 "success (a match: a side won), 1 for a failure, 2 for a void run or a robot that can't attempt the "
                 "case (N/A)",
         CASE, ROBOT,
         arg("--robot-opt", action="append", default=[], metavar="KEY=VALUE", type=key_value),
         arg("--seed", type=int),
         arg("--agent", default="reference", choices=sorted(AGENTS)),
         arg("--against", choices=sorted(AGENTS), help="a match's: the agent on side b (default: --agent's too)"),
         either(arg("--limit-s", type=float, help="seconds per assignment or shared match"),
                arg("--time-scale", type=float, help="multiply assignment or shared match budgets")),
         NO_SAVE)
def play(a) -> int:
    from .core.runner import episode_dir, run_episode, run_match
    from .engines import plant_factory
    from .trial import lane

    named, case = _asked(a)
    if a.against and case.match is None:
        a.error(f"{case.id} has one solver: --against names the agent on a match's side b")
    opts = options(a.robot_opt)
    case = case.with_options(opts).with_limit(a.limit_s, time_scale=a.time_scale)
    seed = case.seeds.dev[0] if a.seed is None else a.seed
    if _na(case, seed):
        return Exit.NO_VERDICT
    agents = [a.agent] if case.match is None else [a.agent, a.against or a.agent]
    out = None if a.no_save else episode_dir(case, seed, "-vs-".join(agents))

    def here() -> dict:
        plant = plant_factory(case)(record_dir=out)
        try:
            return (run_episode if case.match is None else run_match)(
                plant, case, seed, *(AGENTS[agent]() for agent in agents), out_dir=out)
        finally:
            plant.close()

    def in_a_stack() -> dict:
        if case.match is not None:
            return lane.in_match_stack(named, case.kit, lane.match_here, [seed, *agents, case.limit_s, opts],
                                       out=out and (lambda: out))
        return lane.episodes(named, case.kit, [(a.agent, seed)], limit_s=a.limit_s, time_scale=a.time_scale,
                             options=opts, outs=out and [out])[0]

    code = _verdict(here if lane.unavailable(case.kit) is None else in_a_stack,
                    lambda run: run["success"] if case.match is None else run["outcome"] != "draw")
    if out is not None:
        print(f"watch it: rtb watch {out}", file=sys.stderr)
    return code


@command("gates", "run a case's gates: its reference, do-nothing and random runs must score as the case says: exit 0 "
                  "when they do, 1 when they don't, 2 when a run was void every time it was tried or the robot can't "
                  "attempt the case (N/A)",
         CASE, ROBOT,
         arg("--seed", type=int, action="append", dest="seeds", metavar="SEED",
             help="on this dev seed alone (repeatable), a match's mirror gate too"),
         arg("--exchange", action="append", default=[], choices=["starts", "streams"],
             help="a match's: also play the reference against itself with the two sides' starts, or their robots' "
                  "noise streams, exchanged (repeat for both)"),
         NO_SAVE)
def gates(a) -> int:
    from .core.reference_time import recorded_mirror
    from .core.runner import LONE_GATES, episode_dir, lone_gates, match_gates, run_gates
    from .engines import plant_factory
    from .trial import lane

    named, case = _asked(a)
    if a.exchange and case.match is None:
        a.error(f"{case.id} has one solver: --exchange is a match's")
    if a.seeds:
        if unknown := sorted(set(a.seeds) - set(case.seeds.dev)):
            a.error(f"--seed {unknown}: not a dev seed of {case.id} ({case.seeds.dev})")
        case = case.model_copy(update={"seeds": case.seeds.model_copy(update={"dev": sorted(set(a.seeds))})})
    if _na(case, case.seeds.dev[0]):
        return Exit.NO_VERDICT
    stack, make = lane.unavailable(case.kit) is not None, plant_factory(case)
    if case.match is None:
        if not stack:
            return _verdict(lambda: run_gates(make, case, save=not a.no_save), _held)
        runs = [(agent, seed) for agent in LONE_GATES for seed in case.seeds.dev]
        outs = None if a.no_save else [episode_dir(case, seed, agent) for agent, seed in runs]
        return _verdict(lambda: lone_gates(case, lane.episodes(named, case.kit, runs, outs=outs)), _held)

    def in_a_stack(seed: int, pairing: tuple[str, str], exchanged: str | None) -> dict:
        label = "-vs-".join(pairing) + (f"-{exchanged}-exchanged" if exchanged else "")
        return lane.in_match_stack(named, case.kit, lane.gate_match_here, [seed, *pairing, exchanged, not a.no_save],
                                   out=None if a.no_save else lambda: episode_dir(case, seed, label))

    def told(row: dict) -> None:  # as each match ends, so that a run which stops part way keeps what it played
        print(f"gate match: {json.dumps(row)}", file=sys.stderr, flush=True)

    return _verdict(lambda: match_gates(
        make, case, save=not a.no_save, play=in_a_stack if stack else None, on_row=told,
        recorded=recorded_mirror(case) if stack and not a.seeds else None, exchange=tuple(dict.fromkeys(a.exchange)),
        mirrored=case.seeds.dev if a.seeds else None), _held)


def _held(found: dict) -> bool:
    return found["gates_pass"]


def _asked(a) -> tuple[CaseArg, Case]:
    """The case, with the robot asked for."""
    named = CaseArg.of(a.case)
    case = resolve_case(named)
    return named, resolve_case(case, robot=_robot(a, case))


def _robot(a, case: Case) -> str | None:
    from .core.pairs import versus_kit

    if case.match is None:
        return a.robot
    try:
        return versus_kit(case, a.robot)
    except ValueError as e:
        a.error(str(e))


def _na(case: Case, seed: int) -> dict | None:
    """Whether the case's robot can't attempt it, which is then printed as the result."""
    from .core.pairs import na_result

    if na := na_result(case, case.kit, seed):
        print(json.dumps(na, indent=2))
    return na


COUNTED = ("agent", "seed", "success", "time_to_success_s")  # what is said of a run beside a void one


def _verdict(play: Callable[[], dict], passed: Callable[[dict], bool]) -> Exit:
    """Print what `play` gives, on stdout, and judge it by `passed`. A void run is neither a pass nor a failure: stderr
    says so, with how the runs that did count ended."""
    from .core.runner import RunVoid, refuse_void

    record = void = None
    try:
        record = play()
        refuse_void(record)
    except RunVoid as e:
        void = e
    if record is not None:
        print(json.dumps(record, indent=2))
    if void is None:
        return Exit.PASSED if passed(record) else Exit.FAILED
    print(f"rtb: a run was void every time it was tried, so nothing is judged: {json.dumps(void.voids)}",
          file=sys.stderr)
    if void.counted:
        rows = [{k: r[k] for k in COUNTED if k in r} for r in void.counted]
        print(f"rtb: the runs beside it that counted, not judged without it: {json.dumps(rows)}", file=sys.stderr)
    return Exit.NO_VERDICT


@command("baseline", "record reference baselines again: one case's, or every pair's (--all). Every image the pairs "
                     "need is made first, before any file is written; each file is written whole, once all of its "
                     "runs count. Ctrl-C ends the runs under way and leaves what is recorded (exit code 130)",
         arg("case", nargs="?", help="the case file (or --all)"),
         arg("--all", action="store_true",
             help="every pair's: each shipped pair's and each versus pair's, --robot's alone where given; a pair that "
                  "fails is said and left, and the exit code is then 2"),
         ROBOT)
def baseline(a) -> int:
    from .testing.baselines import pinned, record, record_all

    if a.all == (a.case is not None):
        a.error("rtb dev baseline records one case's baseline (CASE) or every pair's (--all), one of the two")
    try:
        if a.all:
            failed = record_all(a.robot)
            print("\n- ".join([f"{len(failed)} pairs failed", *failed]) if failed else "every pair recorded")
            return Exit.NO_VERDICT if failed else Exit.PASSED
        named = pinned(a.case)
    except ValueError as e:  # a robot no pair has, a chain's text
        raise Refused(str(e)) from None
    robot = _robot(a, resolve_case(named))
    if robot is None:
        a.error("--robot is required for a case of one solver")
    print(*record(named, robot), sep="\n")
    return Exit.PASSED


@command("qualify", "run the full real-time suite, race and controls with offline clients in solver boxes",
         arg("suite", choices=["standard"]),
         arg("--at-once", type=int, default=1, help="maximum simultaneous trials (default 1)"),
         arg("--long-chains", action="store_true",
             help="keep each task in a chain running until its last few seconds (can take hours)"),
         arg("--hold", type=float, default=0.0, metavar="S",
             help="keep every trial running until S seconds of its clock (default: end each once its robot answered)"),
         arg("--mission", type=int, action="append", metavar="N",
             help="measure with mission N alone, repeat for more: a measurement of the machine, no qualification"),
         arg("--copies", type=int, default=1, metavar="N", help="and each seed N times"),
         arg("--out", type=Path, help="a new directory for this pass"))
def qualify(a) -> int:
    from .testing.qualification import qualify

    return qualify(a.suite, a.at_once, a.out, long_chains=a.long_chains, hold_s=a.hold,
                   missions=tuple(a.mission or ()), copies=a.copies)


@command("chance", "measure the graded score's chance level: random commands to each pair's limit",
         arg("--runs", type=int, default=6, metavar="N",
             help="runs per pair: the case's dev and test seeds, then again"),
         arg("--robot", action="append", help="only this robot (it repeats)"),
         arg("--case", action="append", help="only this case, by its id, h1-go (it repeats)"),
         arg("-n", "--workers", type=int, help="lockstep runs at once (default: as `rtb dev test` chooses)"),
         arg("--table", action="store_true", help="write these pairs' levels into the committed table"))
def chance(a) -> int:
    from .testing.chance import sweep

    return sweep(a.runs, a.robot, a.case, a.workers, a.table)


@command("pace", "fit each kit's pace again on the recorded tasks, beside the pace its sheet ships",
         arg("--robot", action="append", help="only this kit (it repeats)"))
def pace(a) -> int:
    from .testing.pace import report

    return report(a.robot)


@command("replay", "replay a recorded trial and say what it did not reproduce",
         arg("run", help="a trial's folder: its trial.json and world/ (result.json and commands.jsonl, with "
                         "trace.jsonl)"),
         arg("--here", action="store_true",
             help="replay in this process, even a trial whose world ran in the world's image"),
         arg("--out", type=Path, help="write the replay's result.json and trace.jsonl here"))
def replay(a) -> int:
    from .core.paths import trial_folder
    from .testing.replay import compared

    found = compared(trial_folder(a.run), here=a.here, out=a.out)
    print(json.dumps(found))
    return Exit.PASSED if not found["differences"] and found["trace_apart_t"] is None else Exit.FAILED


@command("export", "write TRIAL.mcap beside a trial's folder: its poses, senses, commands and result as one MCAP file, "
                   "which Foxglove opens (rtb/record/mcap.py); exit 2 for a folder that lacks them",
         arg("trial", help="a trial's folder: its world/ (poses.jsonl and senses, with scene.json and commands.jsonl), "
                           "its result and trial.json"),
         arg("--frames", action="store_true", help="put the pictures the robot's cameras were given in it too"))
def export(a) -> int:
    from .core.paths import trial_folder
    from .record.mcap import write_mcap

    out = write_mcap(trial_folder(a.trial), frames=a.frames)
    print(f"{out} ({out.stat().st_size / 1e6:.2f} MB)")
    return Exit.PASSED


@command("assets", "download the worlds' assets (worlds/assets.yaml) and make their collision shapes",
         arg("--only", help="comma-separated catalog ids (default: all)"),
         arg("--force", action="store_true", help="download, import and decompose again"),
         arg("--skip-fetch", action="store_true", help="use the cache as it is, no network"))
def assets(a) -> int:
    from .places.catalog import build, table

    print(table(build(a.only.split(",") if a.only else None, force=a.force, skip_fetch=a.skip_fetch)))
    return Exit.PASSED


@command("validate", "RTB's models against recordings of real robots: each kit's fidelity table under validate/, "
                     "measured again and compared with it",
         arg("--kit", action="append", choices=tuple(KITS),
             help="one kit's table (it repeats); every kit's by default"),
         arg("--set", dest="set_name", choices=("extract", "all"),
             help="extract: the stretches committed under validate/extract/, no download (the default); all: every "
                  "recording as well, which --fetch downloads (the default with --fetch)"),
         arg("--fetch", action="store_true",
             help="first download what --set all reads (about 150 MB, under RTB_CACHE/validate/), each source checked "
                  "against its pin"),
         arg("--write", action="store_true",
             help="write what is measured into the tables instead of comparing it with them"))
def validate(a) -> int:
    from .validate import run

    return run(kits=a.kit, set_name=a.set_name, fetch=a.fetch, write_tables=a.write)
