"""`rtb dev`: maintaining RTB itself. Qualification uses the production runner.

    rtb dev qualify standard [--on HOST]... [--per-host N] [--long-chains] [--out DIR]
    rtb dev test [--merge | --full | --manual] [--keep-going] [-n N] [-k EXPR]
                                              # the suite: every test that boots no stack, for every change; --merge:
                                              # and the stack tests the change can reach; --full: every test but the
                                              # manual ones; --manual: the slow real-time ones run only by hand
    rtb dev play CASE [--robot R] [--seed S] [--agent reference|do-nothing] [--against AGENT] [--clock fast|realtime]
                                              # one episode of a case (a match: one match) with RTB's own agent, in
                                              # this process, or a robot on the real-time host's in a stack of its own;
                                              # kept under runs/ unless --no-save
    rtb dev gates CASE [--robot R]            # a case's gates: its reference, do-nothing and random runs score as the
                                              # case says (a versus case's: its match gates)
    rtb dev baseline CASE [--robot R] | --all [--robot R]
                                              # record a case's reference baseline again, or every pair's
    rtb dev chance [--runs 6] [--robot R]... [--case ID]... [-n N] [--table]
                                              # the graded score's chance level: random commands to each pair's limit
    rtb dev pace [--robot R]...               # each kit's pace fitted again on the recorded Go, Dock and Find tasks
    rtb dev staleness [--robot R]... [--case h1-go] [--x 50,100,150,250,400] [...]
                                              # at which stall of the physics' thread a real-time robot's run changes
    rtb dev replay TRIAL [--here] [--out DIR]
                                              # replay a recorded trial and print what it did not reproduce
    rtb dev export TRIAL [--frames]           # TRIAL.mcap beside the trial's folder: the trial as one MCAP file,
                                              # which Foxglove opens
    rtb dev world house [--force]             # a world's render scene and visual model, built in Blender (cached)
    rtb dev render house [--out DIR]          # stills of a world for review: a plan view and eye-level views
    rtb dev assets [--only ID,ID] [--force] [--skip-fetch]
                                              # worlds/assets.yaml: download, normalise, collision; then the cameras'
                                              # people library; --only crazyflie-firmware: its Windows build
    rtb dev record ROBOT --out FILE --case CASE [--seed 0] [...] [-- COMMAND]
                                              # every packet between the robot's SDK and the robot, both ways, timed
    rtb dev conform RECORDING [--host 127.0.0.2] [--client 127.0.0.1]
                                              # replay a Crazyflie's recording to RTB's wire and print how RTB differs
    rtb dev validate [--kit crazyflie|servos|so101] [--set extract|all] [--fetch] [--write]
                                              # RTB's models against recordings of real robots (rtb/validate)

A CASE is a case's id (`rtb tasks` lists them), a case file's path, or a chain's text.
"""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

from .exits import Exit, Refused

COMMANDS = {
    "qualify": "run the full real-time suite, race and controls with offline clients in solver boxes",
    "test": "the suite: the free tests by default, before every change",
    "play": "one episode of a case with RTB's own agent (the reference by default), into runs/: exit 0 for a success "
            "(a match: a side won), 1 for a failure, 2 for a void run or a robot that can't attempt the case (N/A)",
    "gates": "run a case's gates: its reference, do-nothing and random runs must score as the case says: exit 0 when "
             "they do, 1 when they don't, 2 when a run was void every time it was tried or the robot can't attempt "
             "the case (N/A)",
    "baseline": "record reference baselines again: one case's, or every pair's (--all)",
    "chance": "measure the graded score's chance level: random commands to each pair's limit",
    "pace": "fit each kit's pace again on the recorded tasks, beside the pace its sheet ships",
    "staleness": "find at which stall of the physics' thread a real-time robot's reference run changes",
    "replay": "replay a recorded trial and say what it did not reproduce",
    "export": "write TRIAL.mcap beside a trial's folder: its poses, senses, commands and result as one MCAP file, "
              "which Foxglove opens (rtb/record/mcap.py); exit 2 for a folder that lacks them",
    "world": "build a world's render scene and visual model in Blender (cached)",
    "render": "draw stills of a world for review: a plan view and eye-level views",
    "assets": "download and prepare the worlds' assets (worlds/assets.yaml) and the people library",
    "record": "record every packet between a robot's SDK and the robot, both ways, timed; its exit code is "
              "COMMAND's own, or 1 where no packet came",
    "conform": "replay a Crazyflie's recording to RTB's wire and say each way RTB differs from the robot",
    "validate": "RTB's models against recordings of real robots: each kit's fidelity table under validate/, measured "
                "again and compared with it",
}


def main(argv: list[str]) -> int:
    """`rtb dev` (the module's text): its exit code. `rtb`'s own `main` says what it raises."""
    p, sub = parser()
    command = argv[argv.index("--") + 1:] if "--" in argv else []  # record's command, after --
    a = p.parse_args(argv[:len(argv) - len(command) - 1] if "--" in argv else argv)
    p = sub.choices[a.cmd]  # a wrong command line is told with that command's own usage from here on
    if command and a.cmd != "record":
        p.error("only record takes -- COMMAND")
    return HANDLERS[a.cmd](p, a, command)


def parser() -> tuple[argparse.ArgumentParser, argparse._SubParsersAction]:
    from .core.agents import AGENTS

    listed = "\n".join(line for name, text in COMMANDS.items()
                       for line in textwrap.wrap(text, 79, initial_indent=f"  {name:<10}", subsequent_indent=" " * 12))
    p = argparse.ArgumentParser(prog="rtb dev", usage="rtb dev [-h] COMMAND ...",
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                description="Maintaining and qualifying RTB.", epilog=listed)
    sub = p.add_subparsers(dest="cmd", required=True, metavar="COMMAND", prog="rtb dev", help=argparse.SUPPRESS)

    q = sub.add_parser("qualify", help=COMMANDS["qualify"], description=COMMANDS["qualify"])
    q.add_argument("suite", choices=["standard"])
    q.add_argument("--on", action="append", help="here or NAME:CHECKOUT, repeat as for rtb run")
    q.add_argument("--per-host", type=int, default=1, help="maximum simultaneous trials per machine (default 1)")
    q.add_argument("--long-chains", action="store_true",
                   help="keep each task in a chain running until its last few seconds (can take hours)")
    q.add_argument("--out", type=Path, help="a new directory for this pass")

    t = sub.add_parser("test", help=COMMANDS["test"], description=COMMANDS["test"])
    level = t.add_mutually_exclusive_group()
    level.add_argument("--merge", dest="level", action="store_const", const="merge", default="quick",
                       help="also the stack tests the change can reach, judged by its files against main: before a merge")
    level.add_argument("--full", dest="level", action="store_const", const="full",
                       help="every test but the manual ones, every episode simulated: before a release")
    level.add_argument("--manual", dest="level", action="store_const", const="manual",
                       help="only the manual tests, slow real-time stack tests no other level runs (which, and when "
                            "to run them: docs/architecture.md)")
    t.add_argument("-n", "--workers", default="default",
                   help="pytest-xdist workers: default the logical CPUs minus two, on Windows at most 14 (9 for the "
                        "stack tests), fewer when free memory is short (RTB_TEST_WORKERS), or a number")
    t.add_argument("--keep-going", action="store_true",
                   help="run every test and show every failure, instead of stopping at the first")
    t.add_argument("-k", "--keyword")

    for name in ("play", "gates"):
        s = sub.add_parser(name, help=COMMANDS[name], description=COMMANDS[name])
        s.add_argument("case", help="a case's id (`rtb tasks` lists them), a case file's path, or a chain's text")
        s.add_argument("--robot", action=_Once)
        s.add_argument("--robot-opt", action="append", default=[], metavar="KEY=VALUE", type=_key_value)
        s.add_argument("--clock", default="fast", choices=["fast", "realtime"])
        s.add_argument("--no-save", action="store_true")
        if name == "play":
            s.add_argument("--seed", type=int)
            s.add_argument("--agent", default="reference", choices=sorted(AGENTS))
            s.add_argument("--against", choices=sorted(AGENTS),
                           help="a versus case's: the agent on side b (--agent drives side a; default: the same)")
            s.add_argument("--render", action="store_true",
                           help="draw camera frames (on a GPU, or the CPU: RTB_CAMERA_DEVICE)")
            timing = s.add_mutually_exclusive_group()
            timing.add_argument("--limit-s", type=float, help="seconds per assignment or shared match")
            timing.add_argument("--time-scale", type=float, help="multiply assignment or shared match budgets")
        else:
            s.add_argument("--exchange", action="append", default=[], choices=["starts", "streams"],
                           help="a match's: also play the reference against itself with the two sides' starts, or "
                                "their robots' noise streams, exchanged (repeat for both)")
            s.add_argument("--seed", type=int, action="append", dest="seeds", metavar="SEED",
                           help="a match's gates on this dev seed alone (repeatable), the mirror gate too")
            s.add_argument("--keep", action="store_true",
                           help="a match on the real-time host keeps its run folder under runs/")

    b = sub.add_parser("baseline", help=COMMANDS["baseline"],
                       description=COMMANDS["baseline"] + ". Every image the pairs need is made first, before any file "
                                   "is written; each file is written whole, once all of its runs count. Ctrl-C ends the "
                                   "runs under way and leaves what is recorded (exit code 130)")
    b.add_argument("case", nargs="?", help="the case file (or --all)")
    b.add_argument("--all", action="store_true",
                   help="every pair's: each shipped pair's and each versus pair's, --robot's alone where given; a pair "
                        "that fails is said and left, and the exit code is then 2")
    b.add_argument("--robot", action=_Once,
                   help="the robot (a versus case's: one of the kits cases/versus.yaml lists for it, its file's unless "
                        "given)")

    ch = sub.add_parser("chance", help=COMMANDS["chance"], description=COMMANDS["chance"])
    ch.add_argument("--runs", type=int, default=6, metavar="N",
                    help="runs per pair: the case's dev and test seeds, then again")
    ch.add_argument("--robot", action="append", help="only this robot (it repeats)")
    ch.add_argument("--case", action="append", help="only this case, by its id, h1-go (it repeats)")
    ch.add_argument("-n", "--workers", type=int, help="lockstep runs at once (default: as `rtb dev test` chooses)")
    ch.add_argument("--table", action="store_true", help="write these pairs' levels into the committed table")

    pc = sub.add_parser("pace", help=COMMANDS["pace"], description=COMMANDS["pace"])
    pc.add_argument("--robot", action="append", help="only this kit (it repeats)")

    stl = sub.add_parser("staleness", help=COMMANDS["staleness"], description=COMMANDS["staleness"])
    stl.add_argument("--robot", action="append", help="only this robot (it repeats; default: every real-time robot "
                                                       "with a baseline of the case)")
    stl.add_argument("--case", default="h1-go", help="the case, by its id")
    stl.add_argument("--x", default="50,100,150,250,400", help="the holds, ms, comma-separated")
    stl.add_argument("--per-min", type=float, default=3.0, help="stalls a minute")
    stl.add_argument("--rounds", type=int, default=20, help="rounds to reach: each is every robot's unstalled run and "
                                                            "one run an X")
    stl.add_argument("--seed", type=int, default=0, help="the world's seed, the same for the whole sweep")
    stl.add_argument("--at-once", type=int, default=2, help="stacks at once, never two of one robot (1 or 2)")
    stl.add_argument("--budget-min", type=float, help="start no round that would not end in this many minutes")
    stl.add_argument("--name", help="the folder under runs/staleness/ (default: windows or linux)")

    rp = sub.add_parser("replay", help=COMMANDS["replay"], description=COMMANDS["replay"])
    rp.add_argument("run", help="a trial's folder: its trial.json and world/ (result.json and commands.jsonl, with "
                                "trace.jsonl)")
    rp.add_argument("--here", action="store_true", help="replay in this process, even a trial whose world ran in "
                                                         "the world's image")
    rp.add_argument("--out", help="write the replay's result.json and trace.jsonl here")

    mc = sub.add_parser("export", help=COMMANDS["export"], description=COMMANDS["export"])
    mc.add_argument("trial", help="a trial's folder: its world/ (poses.jsonl and senses, with scene.json and "
                                  "commands.jsonl), its result and trial.json")
    mc.add_argument("--frames", action="store_true", help="put the pictures the robot's cameras were given in it too")

    wd = sub.add_parser("world", help=COMMANDS["world"], description=COMMANDS["world"])
    wd.add_argument("world")
    wd.add_argument("--force", action="store_true", help="rebuild even if the cached scene is current")

    rd = sub.add_parser("render", help=COMMANDS["render"], description=COMMANDS["render"])
    rd.add_argument("world")
    rd.add_argument("--out")
    rd.add_argument("--width", type=int, default=960)
    rd.add_argument("--height", type=int, default=720)
    rd.add_argument("--samples", type=int, default=8, help="multisampling")

    asr = sub.add_parser("assets", help=COMMANDS["assets"], description=COMMANDS["assets"])
    asr.add_argument("--only", help="comma-separated catalog ids (default: all)")
    asr.add_argument("--force", action="store_true", help="download, import and decompose again")
    asr.add_argument("--skip-fetch", action="store_true", help="use the cache as it is, no network")

    rec = sub.add_parser("record", help=COMMANDS["record"], description=COMMANDS["record"])
    rec.add_argument("robot", help="lekiwi or crazyflie")
    rec.add_argument("--out", required=True, help="the recording to write (JSON lines)")
    rec.add_argument("--case", required=True, help="the start state RTB replays it from: the case the robot stands in")
    rec.add_argument("--seed", type=int, default=0)
    rec.add_argument("--robot-opt", action="append", default=[], metavar="KEY=VALUE", type=_key_value)
    rec.add_argument("--robot-host", help="the robot's address, for a relay")
    rec.add_argument("--listen", default="127.0.0.3", help="where the relay meets the SDK (its ROBOT_HOST)")
    rec.add_argument("--sdk", help="the SDK and its version, as the recording's notes give them")
    rec.add_argument("--firmware", help="the robot's firmware, as the recording's notes give it")
    rec.add_argument("--note", default="", help="anything else about the recording: the place, the battery")

    cf = sub.add_parser("conform", help=COMMANDS["conform"], description=COMMANDS["conform"])
    cf.add_argument("recording")
    cf.add_argument("--host", default="127.0.0.2", help="where RTB's wire listens")
    cf.add_argument("--client", default="127.0.0.1", help="where the replay sends from")

    va = sub.add_parser("validate", help=COMMANDS["validate"], description=COMMANDS["validate"])
    from .validate import KITS

    va.add_argument("--kit", action="append", choices=tuple(KITS),
                    help="one kit's table (it repeats); every kit's by default")
    va.add_argument("--set", dest="set_name", choices=("extract", "all"),
                    help="extract: the stretches committed under validate/extract/, no download (the default); all: "
                         "every recording as well, which --fetch downloads (the default with --fetch)")
    va.add_argument("--fetch", action="store_true",
                    help="first download what --set all reads (about 150 MB, under RTB_CACHE/validate/), each source "
                         "checked against its pin")
    va.add_argument("--write", action="store_true",
                    help="write what is measured into the tables instead of comparing it with them")
    return p, sub


# ------------------------------------------------------------------------------------------------------ the suite
def _qualify(p, a, _) -> int:
    from .testing.qualification import qualify

    return qualify(a.suite, a.on, a.per_host, a.out, long_chains=a.long_chains)


def _test(p, a, _) -> int:
    from .testing.suite import run as run_suite

    return run_suite(level=a.level, workers=a.workers, keyword=a.keyword, keep_going=a.keep_going)


def _baseline(p, a, _) -> int:
    """`rtb dev baseline` (rtb/testing/baselines.py): each file it wrote in a line, and with `--all` the pairs that
    failed."""
    from .core.case import load_case
    from .testing.baselines import pinned, record, record_all, record_match

    if a.all == (a.case is not None):
        p.error("rtb dev baseline records one case's baseline (CASE) or every pair's (--all), one of the two")
    try:
        if a.all:
            failed = record_all(a.robot)
            print(f"{len(failed)} pairs failed" + "".join(f"\n- {f}" for f in failed) if failed
                  else "every pair recorded")
            return Exit.NO_VERDICT if failed else Exit.PASSED  # it records, and judges no run
        named = pinned(a.case)  # a file: a chain's text has no baseline, and is refused before anything runs
    except KeyboardInterrupt:  # its runs have ended, and removed what they made
        print("rtb dev baseline: stopped, and no pair was written that wasn't whole", file=sys.stderr)
        return Exit.INTERRUPTED
    except ValueError as e:  # a robot no pair has, a chain's text
        raise Refused(str(e)) from None
    if (loaded := load_case(named.source)).match is not None:
        for path in record_match(named, _versus_kit(p, loaded, a.robot)):
            print(path)
        return Exit.PASSED
    if not a.robot:
        p.error("--robot is required for a case of one solver")
    print(record(named, a.robot))
    return Exit.PASSED


def _chance(p, a, _) -> int:
    from .testing.chance import sweep

    try:
        return sweep(a.runs, a.robot, a.case, a.workers, a.table)
    except ValueError as e:  # a robot or case no shipped pair has
        p.error(str(e))


def _pace(p, a, _) -> int:
    from .testing.pace import report

    try:
        return report(a.robot)
    except ValueError as e:  # no such kit
        p.error(str(e))


def _staleness(p, a, _) -> int:
    from .testing.staleness import sweep

    try:
        return sweep(a.robot, a.case, tuple(float(x) for x in a.x.split(",")), a.per_min, a.rounds, a.seed,
                     a.at_once, a.budget_min, a.name)
    except ValueError as e:  # a robot, X or rate the sweep cannot take
        p.error(str(e))


def _replay(p, a, _) -> int:
    from .core.paths import trial_folder
    from .record import world as world_folder
    from .testing.replay import (
        differences,
        first_trace_difference,
        in_world,
        replay,
        replay_in_world,
    )

    run = trial_folder(a.run)
    world = not a.here and in_world(run)
    result, trace, expected = replay_in_world(run) if world else replay(run)
    if a.out:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        (out / "trace.jsonl").write_text("".join(json.dumps(row) + "\n" for row in trace), encoding="utf-8")
    recorded = world_folder(run) / "trace.jsonl"
    apart = (first_trace_difference(trace, [json.loads(line) for line in recorded.read_text(
        encoding="utf-8").splitlines()]) if recorded.exists() else None)
    diffs = differences(result, expected)
    print(json.dumps({"run": str(run), "where": "world image" if world else "here", "platform": result["platform"],
                      "differences": diffs, "trace_recorded": recorded.exists(), "trace_apart_t": apart}))
    return Exit.PASSED if not diffs and apart is None else Exit.FAILED


def _export(p, a, _) -> int:
    from .core.paths import trial_folder
    from .record.mcap import NoMcap, write_mcap

    try:
        out = write_mcap(trial_folder(a.trial), frames=a.frames)
    except NoMcap as e:
        raise Refused(str(e)) from e
    print(f"{out} ({out.stat().st_size / 1e6:.2f} MB)")
    return Exit.PASSED


# ------------------------------------------------------------------------------------------------- the worlds
def _world(p, a, _) -> int:
    from .blender.scene import build_scene
    from .blender.visual import build_visual
    from .core.compose import world_named

    world_named(a.world)  # one that isn't there is refused, with those that are
    out = build_scene(a.world, force=a.force)
    visual = build_visual(a.world, force=a.force)
    print(json.dumps({"world": a.world, "scene": str(out),
                      "stats": json.loads((out.parent / "stats.json").read_text(encoding="utf-8")),
                      "visual": str(visual),
                      "visual_stats": json.loads((visual / "done").read_text(encoding="utf-8"))}, indent=2))
    return Exit.PASSED


def _render(p, a, _) -> int:
    from .core.compose import world_named
    from .mujoco.stills import default_out, render_stills

    world_named(a.world)
    out = Path(a.out) if a.out else default_out(a.world)
    for path in render_stills(a.world, out, width=a.width, height=a.height, samples=a.samples):
        print(path)
    return Exit.PASSED


def _assets(p, a, _) -> int:
    ids = a.only.split(",") if a.only else None
    if ids and "crazyflie-firmware" in ids:  # the firmware's Windows build, from the world image's stage (Docker)
        import subprocess

        from .robots.crazyflie.build import build as build_firmware

        try:
            print(f"crazyflie-firmware: {build_firmware(force=a.force)}")
        except (FileNotFoundError, LookupError, subprocess.CalledProcessError) as e:
            print(f"assets: crazyflie-firmware: {e}", file=sys.stderr)
            return Exit.NO_VERDICT
        ids = [i for i in ids if i != "crazyflie-firmware"]
        if not ids:
            return Exit.PASSED
    from .blender.assets import build, table

    try:
        rows = build(ids, force=a.force, skip_fetch=a.skip_fetch)
    except (ValueError, FileNotFoundError, LookupError) as e:
        print(f"assets: {e}", file=sys.stderr)
        return Exit.NO_VERDICT
    print(table(rows))
    if not a.only:  # the people and pet the cameras draw (Rocketbox, MIT): downloaded and baked once
        from .blender.people import build_library

        print(f"people: {build_library()}")
    return Exit.PASSED


# ------------------------------------------------------------------------------------------- real robots' recordings
def _record(p, a, command) -> int:
    from .conform.record import record
    from .conform.recording import Start
    from .trial.world import options

    try:  # a robot without a recorder, a missing address or a case that does not load: before anything is written
        code, packets = record(a.robot, a.out, Start(a.case, a.seed, options(a.robot_opt)), command or None,
                               robot_host=a.robot_host, listen=a.listen, sdk=a.sdk, firmware=a.firmware,
                               notes=a.note)
    except (ValueError, FileNotFoundError) as e:
        p.error(str(e))
    print(json.dumps({"recording": a.out, "packets": packets, "command_exit": code}))
    return code if packets else Exit.FAILED


def _conform(p, a, _) -> int:
    from .conform.check import conform
    from .conform.recording import load

    report = conform(load(a.recording), host=a.host, client=a.client)
    print(report.text())
    return Exit.PASSED if report.ok else Exit.FAILED


def _validate(p, a, _) -> int:
    from .validate import run as validate

    return validate(kits=a.kit, set_name=a.set_name, fetch=a.fetch, write_tables=a.write)


# --------------------------------------------------------------------------------------- one episode, and gates
def _play_or_gates(p, a, _) -> int:
    """`rtb dev play` and `rtb dev gates` of a case: one episode (a match: one match) with RTB's own agent, or the
    case's gates, in this process or, for a robot on the real-time host, each in a stack of its own."""
    from .core.case import load_case
    from .core.case_arg import CaseArg
    from .core.pairs import case_for, na_result
    from .core.runner import episode_dir, run_gates
    from .engines import plant_factory
    from .hosts.realtime import lane
    from .trial.world import options
    from .verdict import judged, told

    named = CaseArg.of(a.case)  # a file's path or a chain's text (rtb/core/case_arg.py)
    try:
        loaded = load_case(named.source)
    except ValueError as e:
        if named.chain is None:
            raise
        raise Refused(str(e)) from None  # the composer's refusal: a block, a place or a thing the world lacks
    match = loaded.match is not None  # two solvers: played or its gates run, of the kit --robot names
    if match and a.cmd == "play":
        return _play_match(p, a, named, loaded)
    if a.cmd == "play" and a.against:
        p.error(f"{loaded.id} has one solver: --against names the agent on a match's side b")
    if match:
        if a.robot_opt:
            p.error(f"{loaded.id} is a match of two solvers: `rtb dev play` alone takes a --robot-opt for one, for "
                    "both robots")
        versus = case_for(loaded, _versus_kit(p, loaded, a.robot))
        if a.seeds:  # some of its dev seeds: every gate's verdict over those alone, the mirror's too
            if not set(a.seeds) <= set(versus.seeds.dev):
                p.error(f"--seed {sorted(set(a.seeds) - set(versus.seeds.dev))}: not a dev seed of {versus.id} "
                        f"({versus.seeds.dev})")
            seeds = sorted(set(a.seeds))
            versus = versus.model_copy(update={"seeds": versus.seeds.model_copy(update={"dev": seeds}),
                                               "match": versus.match.model_copy(update={"mirror_seeds": len(seeds)})})
        if a.keep and a.no_save:
            p.error("--keep keeps each match's run folder and --no-save keeps none: give one")
        play = recorded = None
        if lane.unavailable(versus.kit):  # two robots on the real-time host: each match in a match's stack
            from .core.reference_time import recorded_mirror

            def play(seed, pairing, exchanged):
                label = "-vs-".join(pairing) + (f"-{exchanged}-exchanged" if exchanged else "")
                return lane.in_match_stack(named, versus.kit, lane.gate_match_here,
                                           [seed, *pairing, exchanged, a.keep],
                                           out=(lambda: episode_dir(versus, seed, label)) if a.keep else None)
            recorded = None if a.seeds else recorded_mirror(versus)

        def row_told(row) -> None:  # as each match ends, on stderr: a run that stops part way keeps what it played
            print(f"gate match: {json.dumps(row)}", file=sys.stderr, flush=True)
        return told(judged(lambda: run_gates(
            plant_factory(versus), versus, clock=a.clock, save=not a.no_save, play=play, recorded=recorded,
            exchange=tuple(dict.fromkeys(a.exchange)), on_row=row_told), _gates_pass))
    case = case_for(loaded, a.robot)
    if a.robot_opt:
        opts = {**case.robot.options, **options(a.robot_opt)}
        case = case.model_copy(update={"robot": case.robot.model_copy(update={"options": opts})})
    if a.cmd == "play":
        case = case.with_limit(a.limit_s, time_scale=a.time_scale)
    if a.cmd == "gates" and (a.exchange or a.seeds or a.keep):  # a match's gates are above
        p.error(f"{case.id} has one solver: --exchange, --seed and --keep are a match's; a lone solver's gates run "
                "every dev seed, and keep each run's folder unless --no-save")
    seed = case.seeds.dev[0] if getattr(a, "seed", None) is None else a.seed
    if (na := na_result(case, case.robot.name, seed)) is not None:  # N/A: nothing is built for it, and nothing judged
        print(json.dumps(na, indent=2))
        return Exit.NO_VERDICT
    if lane.unavailable(case.robot.name) is not None:  # it runs only in the world image: each run in a stack
        return _in_world_lane(p, a, named, case, seed)
    # Camera frames cost a renderer: a scripted run draws them only on request
    make = plant_factory(case, render=getattr(a, "render", False))
    if a.cmd == "gates":
        return told(judged(lambda: run_gates(make, case, clock=a.clock, save=not a.no_save), _gates_pass))

    def run_here() -> dict:
        from .core.agents import AGENTS
        from .core.runner import run_episode

        out_dir = None if a.no_save else episode_dir(case, seed, a.agent)
        # keep what the robot's camera drew, if it draws one (`--render`), in the trial's eyes/: nothing more is drawn
        plant = make(record_dir=out_dir)
        try:
            return run_episode(plant, case, seed, AGENTS[a.agent](), clock=a.clock, out_dir=out_dir)
        finally:
            plant.close()

    return told(judged(run_here, _succeeded))


def _succeeded(result: dict) -> bool:
    return result["success"]


def _a_side_won(record: dict) -> bool:
    return record["outcome"] != "draw"


def _gates_pass(gates: dict) -> bool:
    return gates["gates_pass"]


def _play_match(p, a, named, loaded) -> int:
    """`rtb dev play` of a versus case: one match in this process on its seed, `--agent` on side a and `--against` on
    side b (the same agent unless given), each `--robot-opt` on both robots; saved under runs/ unless --no-save, for
    `rtb watch` to show (rtb/record/watch.py). A match of two robots on the real-time host is played in a match's stack
    (rtb/hosts/realtime/lane.py's `match_here`), its run folder the stack's /out, kept under runs/ (a temporary one with
    --no-save), played once: a match its host voided says so in its record, and has no verdict."""
    from .core.pairs import case_for
    from .core.runner import episode_dir
    from .hosts.realtime import lane
    from .trial.world import options
    from .verdict import judged, told

    case = case_for(loaded, _versus_kit(p, loaded, a.robot)).with_options(options(a.robot_opt))
    case = case.with_limit(a.limit_s, time_scale=a.time_scale)
    seed = case.seeds.dev[0] if a.seed is None else a.seed
    against = a.against or a.agent
    if lane.unavailable(case.kit) is not None:  # two robots on the real-time host: in a match's stack
        if a.render or a.clock != "fast":
            p.error(f"{case.id}'s {case.kit}s run on the real-time host, on its clock, drawn as their case says: "
                    "no --render or --clock")
        play = _match_in_stack
    else:
        play = _match_here
    out_dir = None if a.no_save else episode_dir(case, seed, f"{a.agent}-vs-{against}")
    code = told(judged(lambda: play(a, named, case, seed, against, out_dir), _a_side_won))
    if out_dir is not None:
        print(f"watch it: rtb watch {out_dir}", file=sys.stderr)
    return code


def _in_world_lane(p, a, named, case, seed: int) -> int:
    """`rtb dev play` and `rtb dev gates` of a robot that runs only in the world image (a robot on the real-time host),
    of a file or of a chain's text: each episode in a stack of its own (rtb/hosts/realtime/lane.py's `episodes`), a
    run its host voided run again. `play` is one episode, of `--agent` on its seed; `gates` is what it is in this
    process, the reference on every dev seed and then doing nothing (`runner.lone_gates`), the stacks asked for together
    and started as the machine has room. Each run's folder is kept under runs/, unless --no-save."""
    from .core.runner import episode_dir, lone_gates
    from .hosts.realtime import lane
    from .trial.world import options
    from .verdict import judged, told

    robot = case.robot.name
    if getattr(a, "render", False) or a.clock != "fast":
        p.error(f"{robot} runs on the real-time host, on its clock, drawn as its case says: no --render or --clock")
    runs = ([(a.agent, seed)] if a.cmd == "play" else
            [(agent, s) for agent in ("reference", "do-nothing") for s in case.seeds.dev])
    outs = None if a.no_save else [episode_dir(case, s, agent) for agent, s in runs]

    def rows() -> list[dict]:
        return lane.episodes(named, robot, runs,
                             limit_s=getattr(a, "limit_s", None), time_scale=getattr(a, "time_scale", None),
                             options=options(a.robot_opt), outs=outs)

    if a.cmd == "play":
        return told(judged(lambda: rows()[0], _succeeded))
    return told(judged(lambda: lone_gates(case, rows()), _gates_pass))


def _match_in_stack(a, named, case, seed: int, against: str, out_dir: Path | None) -> dict:
    """`rtb dev play`'s match of two robots on the real-time host, in a match's stack whose /out is `out_dir` (a
    temporary folder with none): its record."""
    from .hosts.realtime import lane
    from .trial.world import options

    args = [named.inside(), case.kit, seed, a.agent, against, case.limit_s, options(a.robot_opt)]
    mount = named.docker_mount()
    return lane.as_counted(lane.call(case.kit, lane.match_here, args, match=True, out=out_dir,
                                     **({"docker_args": mount} if mount else {})))


def _match_here(a, named, case, seed: int, against: str, out_dir: Path | None) -> dict:
    """`rtb dev play`'s match in this process, saved in `out_dir` if given: its record."""
    from .core.agents import AGENTS
    from .core.runner import run_match
    from .engines import plant_factory

    # each side's camera's pictures, if it draws them (`--render`), in a/eyes and b/eyes
    plant = plant_factory(case, render=a.render)(record_dir=out_dir)
    try:
        return run_match(plant, case, seed, AGENTS[a.agent](), AGENTS[against](), clock=a.clock, out_dir=out_dir)
    finally:
        plant.close()


def _versus_kit(p, case, robot: str | None) -> str:
    """The kit a versus case is played with (`pairs.versus_kit`), or the command line's refusal."""
    from .core.pairs import versus_kit

    try:
        return versus_kit(case, robot)
    except ValueError as e:
        p.error(str(e))


class _Once(argparse.Action):
    """An option that takes one value. Given again it is refused by name, where argparse's own `store` keeps the last
    and says nothing."""

    def __call__(self, parser, namespace, values, option_string=None):
        given = getattr(namespace, "_given_once", set())
        if self.dest in given:
            parser.error(f"{option_string} takes one value here and was given twice: give it once")
        setattr(namespace, "_given_once", given | {self.dest})
        setattr(namespace, self.dest, values)


def _key_value(text: str) -> str:
    from .trial.world import key_value

    return key_value(text)


HANDLERS = {"qualify": _qualify, "test": _test, "play": _play_or_gates, "gates": _play_or_gates, "baseline": _baseline, "chance": _chance,
            "pace": _pace, "staleness": _staleness, "replay": _replay, "export": _export, "world": _world,
            "render": _render, "assets": _assets, "record": _record, "conform": _conform, "validate": _validate}
