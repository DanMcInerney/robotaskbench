"""The command line (`docs/architecture.md`). `rtb` and `python -m rtb` are the same.

    rtb setup [--robot R]... [--build]          # get what trials need on this machine (rtb/install/setup.py): fetched
                                                # where RTB_REGISTRY and RTB_ARTIFACTS say, built here otherwise
    rtb setup --publish DIR                     # pack this machine's artifacts for others, and pin them
    rtb setup --prune                           # remove the images no checkout on this machine uses
    rtb doctor [--robot R]... [--timing] [--profile]
                                                # whether this machine is ready, and how many trials of each robot it
                                                # holds now (rtb/install/doctor.py); --profile measures each robot here
                                                # first (rtb/bench/profiling.py)
    rtb check FILE [--require-runnable | --play [--on HOST]... [--out DIR]]
                                                # whether a bench file is sound; --play: whether the house does every
                                                # trial of it (rtb/bench/check.py)
    rtb up FILE [--trial N|ID] [--no-internet] [--reach ADDRESS:PORT]... [--out DIR]
                                                # one trial of the file up as a test bed, and how to attach a tool to
                                                # it; no solver (rtb/bench/up.py)
    rtb run FILE [--solver IMAGE|house[:LEVEL]] [--secret NAME]... [--on HOST]... [--out DIR] [--junit FILE]
                                                # every trial of the file, as many at once as the machines hold, and
                                                # its report (rtb/bench/run.py)
    rtb join ADDRESS [--name NAME]              # this machine takes trials from a run started elsewhere
                                                # (rtb/bench/machine.py): what a run starts on each host by SSH
    rtb watch TRIAL [--eyes]                    # TRIAL.html beside the trial's folder: the trial seen from outside
                                                # (rtb/record/watch.py)
    rtb robots [ROBOT ...] [--world W]... [--why] [--json]
                                                # what each robot can do in each world, block by block
    rtb worlds [WORLD ...] [--json]             # each world's start spots, places and things, which tasks name
    rtb tasks [--robot R]... [--world W]... [--tasks N|MIN-MAX] [--json]
                                                # the listed cases, each with its sentences and its robots
    rtb tasks --draw N [--seed S] [--robot R]... [--world W]... [--tasks MIN-MAX] [--blocks B,B] [--json]
                                                # N fair chains drawn: a chain's text a line, the same for the seed
    rtb dev COMMAND ...                         # maintenance: the suite, baselines, the worlds' builder, the checks
                                                # against real robots' recordings (rtb/dev.py)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import textwrap
import traceback
from pathlib import Path
from typing import Any

if __name__ == "__main__" and not __package__:  # `uv run rtb` from the root, which runs this folder as a script
    _here = Path(__file__).resolve().parent
    sys.path[:] = [_p for _p in sys.path if Path(_p or ".").resolve() != _here]  # its mujoco/ would shadow MuJoCo
    sys.path.insert(0, str(_here.parent))
    from rtb.__main__ import main

    sys.exit(main())

from .core.paths import trial_folder  # noqa: E402
from .exits import Exit, Refused, refusal_payload, said  # noqa: E402

DEBUG = "RTB_DEBUG"  # =1: a refusal prints its traceback, which says where it came from, and not its one line
JSON_ENV = "RTB_JSON"  # =1: refusals are printed as one structured JSON line on stderr


def _want_json(argv: list[str] | None) -> bool:
    if os.environ.get(JSON_ENV) == "1":
        return True
    words = sys.argv[1:] if argv is None else argv
    return "--json" in words


def main(argv: list[str] | None = None) -> int:
    """The command line (the module's text), and its exit code (rtb/exits.py)."""
    # Native renderers also write during shutdown. Keep fd 1 on stderr until process
    # exit and give the CLI its own stream. Embedded main(argv) leaves caller fds alone.
    if argv is None and _want_json(argv) and sys.stdout is sys.__stdout__ and sys.stdout.fileno() == 1:
        sys.stdout.flush()
        sys.stdout = os.fdopen(os.dup(1), "w", encoding=sys.stdout.encoding)
        os.dup2(2, 1)
    return guarded(_main, argv)


def guarded(command, argv: list[str] | None = None) -> int:
    """`command(argv)`'s exit code, whatever it raises. That ends `Exit.NO_VERDICT`, argparse's own code for a wrong
    command line, and never Python's own 1, which says that what was judged failed, but a Ctrl-C, which ends
    `Exit.INTERRUPTED` in one line. A refusal it can say in a line (a wrong argument, a file, an image or a device that
    isn't there, a machine that cannot do what was asked: ValueError, OSError, RuntimeError) is said in one, on stderr,
    or as structured JSON when `--json` or `RTB_JSON=1` is set, or with RTB_DEBUG=1 by its traceback, as any other
    error is. That is what a person is told, and an error of RTB's own can be one of the three: how a world ended is
    read by type (rtb/core/ending.py), never from this line."""
    from .core.ending import REFUSALS

    if hasattr(sys.stdout, "reconfigure"):  # a character the terminal can't show is escaped, and no command ends for it
        sys.stdout.reconfigure(errors="backslashreplace")
    want_json = _want_json(argv)
    try:
        return command(argv)
    except KeyboardInterrupt:  # what it ran has ended and removed what it made
        print("rtb: stopped by Ctrl-C", file=sys.stderr)
        return Exit.INTERRUPTED
    except Exception as e:
        if not isinstance(e, REFUSALS) or os.environ.get(DEBUG) == "1":
            traceback.print_exc()
        elif want_json:
            print(json.dumps(refusal_payload(e)), file=sys.stderr)
        else:
            where = "" if isinstance(e, Refused) else f" ({DEBUG}=1 says where)"  # a refusal says all there is to say
            print(f"rtb: {said(e)}{where}", file=sys.stderr)
        return Exit.NO_VERDICT


# Every command, by who it is for, as `rtb --help` lists them, and what it does
COMMANDS = {
    "Start here": {
        "setup": "get what trials need on this machine: fetched where RTB_REGISTRY and RTB_ARTIFACTS say, built here "
                 "otherwise; resumable, and quick when it's all there",
        "doctor": "whether this machine is ready, and how many trials of each robot it holds now: pass, warn or fail "
                  "per line; it changes nothing of yours, and starts this machine's keeper to count the trials",
        "check": "whether a bench file is sound, without running it: exit 0 for a sound file; --play has the house "
                 "do every trial of it: exit 0 when it did, 1 when it didn't, 2 when a trial could not be judged",
        "run": "play every trial of a bench file, as many at once as the machines hold, and print its report: exit 0 "
               "when the pass mark was met, 1 when it wasn't, 2 with no verdict",
        "tournament": "run a multi-solver N-way rotated arena tournament with OpenSkill standings & cross-play matrix",
    },
    "Trials": {
        "up": "bring one trial of a bench file up as a test bed for a tool of your own: a robot on its own network, "
              "no solver; exit 0 once it ran, 2 for a void one",
        "watch": "write TRIAL.html beside a trial's folder: the trial seen from outside, opened from a double-click; "
                 "exit 2 for a folder that lacks what it's made from",
        "autopsy": "run root-cause failure diagnosis on a trial folder (verdict, STL margins, contacts, stall, filmstrip)",
        "fork": "time-travel replay a trial from an exact mjState checkpoint (`TRIAL@SECONDS`) with a new/patched solver",
        "studio": "launch the interactive Studio viewer or export Rerun (.rrd) & Foxglove (.mcap) recordings",
        "video": "render a Filament PBR H.264 MP4 video (with synced live robot-camera PiP & check HUD) from any trial folder",
        "card": "generate a shareable benchmark README.md & SVG radar HTML card with badges and results table",
        "stress": "run parallel physical stress curves (mass, friction, wind, shocks) -> AUGC & World-Model Resilience Index",
        "worldmodel": "evaluate any physical world model / JEPA predictor on nominal & counterfactual MuJoCo rollouts",
        "sweep": "run development trials in simulation time and measure throughput",
        "fidelity": "quantify Sim-to-Real Fidelity (0-100) between a sim trial and a --real hardware trial with calibration hints",
        "dataset": "export RTB trial or run folders into a HuggingFace / LeRobot v2.1 training dataset",
        "create": "compile a plain-English task description into an audited Place + Case + weighted milestones + preview",
        "diff": "compare two rtb run folders side by side with bootstrap 95% CIs, metric deltas, and regression links",
        "join": "have this machine take trials from a run started elsewhere, as its keeper has room: what a run "
                "starts on each of its hosts by SSH",
    },
    "What there is": {
        "robots": "what each robot can do in each world, block by block: proven (a chain draws it), untried, cannot "
                  "(and why) or nothing to name",
        "worlds": "each world's start spots, places, things and stations: what a chain's text names",
        "tasks": "the listed cases by id, each with its sentences and its robots; --draw N: fair chains drawn from "
                 "the worlds' vocabularies, a chain's text a line, the same for the same seed",
        "suite": "list, inspect, or MuJoCo-audit canonical benchmark suites (`standard`, `standard-mini`, domain subsets)",
        "schema": "print the JSON Schema for a manifest kind (case, bench, station, solver, robot, object, mover, "
                  "package, proof, task, place, arena, part)",
        "export": "bundle a bench file and all its referenced external cases/worlds/proofs into a portable .rtb archive",
        "freeze": "pin a bench file's hashes, worlds, cases, and proof levels into a reproducible bench.lock file",
        "prove": "run fast-clock soundness gates on a case/chain/package and emit a verified proof.json",
        "see": "render a headless PNG preview of a world or case (overhead or robot camera, zero Blender)",
        "objects": "list catalog/articulated objects or import local OBJ/STL/GLB meshes into RTB object packages",
        "assets": "list, search, or fetch 3D PBR glTF models, materials, HDRIs, and lighting presets for Place worlds & tasks",
        "scene": "fit relational scene layouts or build Place worlds from desk photos, OSM JSON, floorplans & heightmaps",
        "media": "inspect uploaded photos or videos (keyframes, storyboard contact sheet, palette & PBR material hints)",
        "mcp": "start the stdio Model Context Protocol (MCP) server exposing RTB authoring and debugging tools",
    },
    "Maintaining RTB": {
        "dev": "the suite, baselines and gates, the worlds' builder, replays, and the checks against real robots' "
               "recordings: `rtb dev --help` lists them",
    },
}
HELP = {name: text for group in COMMANDS.values() for name, text in group.items()}
HOST_HELP = ("a machine that plays trials: `here`, this one, or a machine SSH reaches with no prompt and its RTB "
             "checkout there, from its home or absolute (lab-a:robotics/rtb); give one for each. With none, RTB_HOSTS "
             "names them, between spaces or commas or in a file a line each; with that unset, ~/.config/rtb/hosts "
             "does; with none of those, this machine alone (rtb/bench/hosts.py)")


def _commands_listed() -> str:
    """The commands in their groups, as argparse lists them in one."""
    lines = []
    for group, commands in COMMANDS.items():
        lines += ["", f"{group}:"]
        for name, text in commands.items():
            lines += textwrap.wrap(text, 79, initial_indent=f"  {name:<12}", subsequent_indent=" " * 14)
    return "\n".join(lines[1:])


def parser() -> tuple[argparse.ArgumentParser, argparse._SubParsersAction]:
    """The command line's parser, and its commands' (the module's text)."""

    p = argparse.ArgumentParser(
        prog="rtb", usage="rtb [-h] COMMAND ...", formatter_class=argparse.RawDescriptionHelpFormatter,
        description="RoboTaskBench: robot tasks in moving 3D worlds, each robot by its product's own\n"
                    "interface. A bench file says which; `rtb run FILE` plays them and reports;\n"
                    "`rtb doctor` says whether this machine can; `rtb COMMAND --help` says more.",
        epilog=_commands_listed())
    sub = p.add_subparsers(dest="cmd", required=True, metavar="COMMAND", prog="rtb", help=argparse.SUPPRESS)

    st = sub.add_parser("setup", help=HELP["setup"], description=HELP["setup"])
    st.add_argument("--robot", action="append", metavar="ROBOT",
                    help="only what this robot's trials need (it repeats); every robot's by default")
    st.add_argument("--build", action="store_true",
                    help="also fetch what building needs (Blender, Poly Haven, Rocketbox), and build here whatever "
                         "can't be fetched: for someone who changes worlds, firmware or the images")
    st.add_argument("--publish", metavar="DIR",
                    help="pack this machine's firmware builds, QEMU and cameras' models into DIR, push the images' "
                         "bases to RTB_REGISTRY when it is set, and write their pins into rtb/install/published.json")
    st.add_argument("--registry", action="store_true",
                    help="start a local fleet Docker registry on 127.0.0.1:5000 and push local base images so peer "
                         "hosts can pull them by digest")
    st.add_argument("--prune", action="store_true",
                    help="remove the images of checkouts that are gone and the bases no image stands on, and stop")

    dr = sub.add_parser("doctor", help=HELP["doctor"], description=HELP["doctor"])
    dr.add_argument("--robot", action="append", metavar="ROBOT",
                    help="judge only what this robot's trials need (it repeats); every robot's by default")
    dr.add_argument("--timing", action="store_true",
                    help="also run each robot on the real clock, a few minutes: whether this machine holds its limits")
    dr.add_argument("--profile", action="store_true",
                    help="measure each robot's trials on this machine first, with a solver that does nothing: one, "
                         "then twice as many at once each round, until the keeper has no room for more or a trial is "
                         "void (minutes a robot); the counts below it are then from what it measured")

    ck = sub.add_parser("check", help=HELP["check"], description=HELP["check"] + " (rtb/bench/check.py)")
    ck.add_argument("file", help="the bench file")
    modes = ck.add_mutually_exclusive_group()
    modes.add_argument("--require-runnable", action="store_true",
                       help="exit 2 for any N/A or unsupported standard-worker trial (static check only)")
    modes.add_argument("--play", action="store_true", help="have the house play every trial of it, as `rtb run` would")
    ck.add_argument("--on", action="append", metavar="HOST", help="--play's machines: " + HOST_HELP)
    ck.add_argument("--out", metavar="DIR", help="--play's run folder, new or empty (default: under runs/run/)")
    ck.add_argument("--json", action="store_true", help="print result or refusal as JSON")

    up = sub.add_parser("up", help=HELP["up"], description=HELP["up"] + " (rtb/bench/up.py)")
    up.add_argument("file", help="the bench file")
    up.add_argument("--trial", default="0", metavar="N|ID",
                    help="which of its trials, by its place from 0 as `rtb check` lists them, or by its id (default 0)")
    up.add_argument("--no-internet", action="store_true",
                    help="the tool's container reaches the robot and nothing else (by default it has the internet "
                         "through a proxy that refuses private addresses)")
    up.add_argument("--reach", action="append", default=[], metavar="ADDRESS:PORT",
                    help="an address the tool's container may also reach, host:PORT for this machine (it repeats)")
    up.add_argument("--out", metavar="DIR", help="the trial's folder (default: under runs/)")
    up.add_argument("--studio", action="store_true",
                    help="start a live localhost Studio viewer streaming the trial's state as it runs")

    rn = sub.add_parser("run", help=HELP["run"], description=HELP["run"] + " (rtb/bench/run.py)")
    rn.add_argument("file", help="the bench file")
    rn.add_argument("--solver", metavar="SOLVER",
                    help="the solver in place of the file's: `claude-code`, `codex`, `policy://HOST:PORT`, a local "
                         "path with `--dev`, a Docker image name (its command is its CMD), or `house[:LEVEL]`")
    rn.add_argument("--dev", action="store_true",
                    help="live bind-mount --solver PATH read-only into /opt/solver without building a Docker image "
                         "(marks the run unsealed; runs on `here` alone)")
    rn.add_argument("--secret", action="append", default=[], metavar="NAME",
                    help="an environment variable of yours that --solver's box is given, by its name alone (it "
                         "repeats); naming one is the consent to spend with it")
    rn.add_argument("--login", action="append", default=[], metavar="NAME",
                    help="an agent's login on this machine that --solver's box is lent for its run, codex or "
                         "claude-code (it repeats; rtb/box/login.py); naming one is the consent to spend its plan")
    rn.add_argument("--on", action="append", metavar="HOST", help=HOST_HELP)
    rn.add_argument("--out", metavar="DIR", help="the run's folder, new or empty (default: under runs/run/)")
    rn.add_argument("--stop-on-void", action="store_true",
                    help="stop the fleet on the first infrastructure void, before retrying any trial")
    rn.add_argument("--resume", action="store_true",
                    help="resume an interrupted or quota-paused run folder (`--out DIR` or positional DIR)")
    rn.add_argument("--listen", metavar="HOST:PORT",
                    help="expose a coordinator for join_http_fleet with a real-time executor. Use --on for SSH workers")
    rn.add_argument("--token", metavar="TOKEN",
                    help="optional bearer token for `--listen` HTTP fleet workers")
    rn.add_argument("--retry-upstream", choices=("auto", "pre_motion", "never"),
                    help="upstream 429/529/503 retry policy (default: auto; sets RTB_RETRY_UPSTREAM)")
    rn.add_argument("--wait-for-quota", action="store_true",
                    help="sleep through long-horizon quota resets instead of draining for `--resume`")
    rn.add_argument("--max-concurrency", type=int, metavar="N",
                    help="optional ceiling on adaptive concurrent trials for this run (sets RTB_MAX_CONCURRENCY)")
    rn.add_argument("--junit", metavar="FILE", help="also write a JUnit report there, a trial a test case")
    rn.add_argument("--no-tui", action="store_true",
                    help="disable the live terminal progress dashboard and print plain status lines on stderr")
    rn.add_argument("--real", metavar="ROBOT_HOST",
                    help="run against a LAN hardware robot endpoint (`HOST:PORT`) with a local solver "
                         "(`reference` by default, `still` or `auto`). Paced control requires a kit pilot")
    rn.add_argument("--clock", default="real", choices=("real", "step_locked"),
                    help="clock mode: `real` (default sealed real-clock) or `step_locked` (zero-Docker local dev/RL)")
    rn.add_argument("--robot", metavar="ROBOT", help="robot override for `--clock step_locked` or `--real`")
    rn.add_argument("--seed", type=int, default=0, help="seed for `--clock step_locked` or `--real` (default 0)")
    rn.add_argument("--record-cameras", metavar="VIEWS",
                    help="comma-separated GPU MuJoCo camera views to record in `--clock step_locked` (e.g. front,third_person)")
    rn.add_argument("--visual-dr", action="store_true",
                    help="enable seeded visual domain randomization for `--record-cameras` in `--clock step_locked`")
    rn.add_argument("--json", action="store_true", help="print result as JSON (for `--clock step_locked` / `--real`)")

    jn = sub.add_parser("join", help=HELP["join"], description=HELP["join"] + " (rtb/bench/machine.py)")
    jn.add_argument("address", help="coordinator URL (`http://host:port`), SSH socket, or `manifest` URL")
    jn.add_argument("--name", help="this machine's name to the run (default: its host name)")
    jn.add_argument("--token", help="optional bearer token for HTTP fleet coordinator")
    jn.add_argument("--concurrency", type=int, default=1,
                    help="concurrent trial workers for an HTTP fleet connection (default 1)")
    jn.add_argument("--manifest", choices=("kubernetes", "slurm", "modal", "skypilot", "ssh"),
                    help="emit a ready-to-submit fleet worker manifest for this scheduler instead of running")
    jn.add_argument("--workers", type=int, default=4, help="worker count for `--manifest` (default 4)")
    jn.add_argument("--gpus", type=int, default=0, help="GPUs per worker for `--manifest` (default 0)")

    wt = sub.add_parser("watch", help=HELP["watch"], description=HELP["watch"] + " (rtb/record/watch.py)")
    wt.add_argument("trial", help="a trial's folder: its trial.json, result and world/")
    wt.add_argument("--eyes", action="store_true",
                    help="first draw each robot's own camera's view from the record, for a trial that kept no "
                         "pictures (its cameras off), into TRIAL.eyes beside it: needs the GPU "
                         "(rtb/record/pictures.py)")

    rb = sub.add_parser("robots", help=HELP["robots"], description=HELP["robots"] + " (rtb/core/abilities.py)")
    rb.add_argument("robot", nargs="*", help="these robots, or `doctor ROBOT` / `import SRC` / `match QUERY` / `workspace ROBOT`")
    rb.add_argument("--robot", action="append", dest="robot_flags", metavar="ROBOT",
                    help="these robots, repeatable (same as positional ROBOT)")
    rb.add_argument("--world", action="append", help="this world (it repeats; default: every one)")
    rb.add_argument("--why", action="store_true", help="under each robot, what each verdict rests on")
    rb.add_argument("--out", "-o", metavar="PATH", help="output directory (for `import`) or proof.json path (for `doctor`)")
    rb.add_argument("--name", help="robot package name override (for `import`)")
    rb.add_argument("--locomotion", help="locomotion trait override (for `import`)")
    rb.add_argument("--bridge", default="direct", help="bridge family (direct|ros2|lerobot|ardupilot|px4; for `import`)")
    rb.add_argument("--max-rung", type=int, default=4, help="highest Qualification Ladder rung to run (0..5; for `doctor`)")
    rb.add_argument("--limit", type=int, default=5, help="max matches to return (for `match`)")
    rb.add_argument("--mount", default="0,0,0.76", help="mount world x,y,z in metres (for `workspace`, default 0,0,0.76)")
    rb.add_argument("--yaw", type=float, default=0.0, help="mount yaw in degrees (for `workspace`, default 0)")
    rb.add_argument("--points", help="JSON dict or list of [x,y,z] world points to verify reachability (for `workspace`)")
    rb.add_argument("--json", action="store_true", help="the tables or qualification/import/match/workspace result as JSON")

    wd = sub.add_parser("worlds", help=HELP["worlds"], description=HELP["worlds"] + " (rtb/core/compose.py)")
    wd.add_argument("world", nargs="*", help="these worlds (default: every one a task can name)")
    wd.add_argument("--json", action="store_true", help="as JSON")

    ts = sub.add_parser("tasks", help=HELP["tasks"],
                        description=HELP["tasks"] + " (rtb/core/catalog.py; rtb/core/chains.py)")
    ts.add_argument("action", nargs="*", help="optional `add CASE_YAML` to validate and register a custom task into RTB")
    ts.add_argument("--robot", action="append", help="those this robot is scored on, or --draw's chains fair for it "
                                                     "(it repeats: for each)")
    ts.add_argument("--world", action="append", help="those in this world (it repeats)")
    ts.add_argument("--tasks", metavar="N|MIN-MAX", help="those that give so many tasks one after another (2, or 2-3); "
                                                         "--draw's default 1-4")
    ts.add_argument("--draw", type=int, metavar="N", help="draw N fair chains instead, each a trial nobody has seen")
    ts.add_argument("--seed", type=int, help="--draw's seed: the same seed, the same chains (default 0)")
    ts.add_argument("--blocks", metavar="BLOCK,BLOCK", help="--draw's: tasks of these blocks alone")
    ts.add_argument("--custom", action="store_true", help="list registered custom tasks under cases/custom/")
    ts.add_argument("--id", dest="task_id", help="override registered task id (for `tasks add`)")
    ts.add_argument("--dest", help="custom destination root directory (for `tasks add`, default cases/custom/)")
    ts.add_argument("--suite", help="optional suite YAML file to also append this task to (for `tasks add`)")
    ts.add_argument("--no-verify", action="store_true", help="skip soundness proof gate when registering (for `tasks add`)")
    ts.add_argument("--no-preview", action="store_true", help="skip rendering preview_sheet.png (for `tasks add`)")
    ts.add_argument("--json", action="store_true", help="as JSON")

    sc = sub.add_parser("schema", help=HELP["schema"], description=HELP["schema"] + " (rtb/core/schemas.py)")
    sc.add_argument("kind", nargs="?", help="the manifest kind to print (omit to list all available kinds)")
    sc.add_argument("--json", action="store_true", help="output JSON (always JSON for a kind; JSON list when omitted)")

    ex = sub.add_parser("export", help=HELP["export"], description=HELP["export"] + " (rtb/share/bundle.py)")
    ex.add_argument("bench", help="bench YAML file to export")
    ex.add_argument("-o", "--out", required=True, metavar="OUT.rtb", help="output .rtb bundle file path")
    ex.add_argument("--offline", action="store_true", help="mark bundle as offline-ready")
    ex.add_argument("--json", action="store_true", help="print bundle metadata as JSON")

    fr = sub.add_parser("freeze", help=HELP["freeze"], description=HELP["freeze"] + " (rtb/share/freeze.py)")
    fr.add_argument("bench", help="bench YAML file to freeze or verify")
    fr.add_argument("-o", "--out", metavar="LOCK", help="output lockfile path (default: <bench>.lock)")
    fr.add_argument("--verify", metavar="LOCK", help="verify bench against an existing lockfile instead of writing")
    fr.add_argument("--json", action="store_true", help="print lock/verify result as JSON")

    pr = sub.add_parser("prove", help=HELP["prove"], description=HELP["prove"] + " (rtb/author/prove.py)")
    pr.add_argument("source", help="case YAML file, chain string, or listed case id to prove")
    pr.add_argument("--robot", help="robot to prove on (defaults to the case's robot)")
    pr.add_argument("--seeds", help="comma-separated seeds to prove (default: all dev seeds)")
    pr.add_argument("--proven-by", default="reference", choices=("soundness", "reference", "demonstration", "solver"),
                    help="proof level tag recorded when all soundness gates pass")
    pr.add_argument("--soundness-only", "--no-reference", dest="soundness_only", action="store_true",
                    help="verify schema, auditor, physics settling, non-trivial start, inaction, random & cheater gates "
                         "without requiring a passing reference controller (emits proven_by='soundness')")
    pr.add_argument("-o", "--out", metavar="PROOF.json", help="write ProofRecord JSON to this path")
    pr.add_argument("--json", action="store_true", help="print ProofRecord as JSON")

    se = sub.add_parser("see", help=HELP["see"], description=HELP["see"] + " (rtb/author/see.py)")
    se.add_argument("source", help="world name, case YAML file, or chain string to preview")
    se.add_argument("-o", "--out", required=True, metavar="OUT.png", help="output PNG path")
    se.add_argument("--seed", type=int, default=0, help="world seed (default 0)")
    se.add_argument("--robot", help="optional robot override")
    se.add_argument("--view", default="overhead", choices=("overhead", "camera", "iso", "front", "side", "sheet"),
                    help="camera viewpoint (use `sheet` for a 2x2 multi-angle contact sheet)")
    se.add_argument("--width", type=int, default=640, help="output image width in pixels (default 640)")
    se.add_argument("--height", type=int, default=480, help="output image height in pixels (default 480)")
    se.add_argument("--azimuth", type=float, help="custom free-camera azimuth in degrees")
    se.add_argument("--elevation", type=float, help="custom free-camera elevation in degrees (negative looks down)")
    se.add_argument("--distance", type=float, help="custom free-camera distance in metres")
    se.add_argument("--lookat", help="optional camera focus override `x,y,z` in metres")
    se.add_argument("--pose", help="teleport mobile/aerial robot to `x,y,yaw_deg` or `x,y,z,yaw_deg` before rendering")
    se.add_argument("--entity", help="optional robot entity name in multi-robot scenes (for --pose and --view camera)")
    se.add_argument("--camera", help="optional onboard camera name on multi-camera robots (e.g. front, wrist)")
    se.add_argument("--eval-checks", action="store_true",
                    help="evaluate live Referee checks, leaf margins & in_view rays at the rendered state")
    se.add_argument("--json", action="store_true", help="print preview metadata as JSON")

    au = sub.add_parser("autopsy", help=HELP["autopsy"], description=HELP["autopsy"] + " (rtb/record/autopsy.py)")
    au.add_argument("trial", help="trial folder to diagnose")
    au.add_argument("--filmstrip", metavar="OUT.png", help="write an annotated diagnostic filmstrip PNG")
    au.add_argument("--json", action="store_true", help="print structured autopsy JSON")

    fk = sub.add_parser("fork", help=HELP["fork"], description=HELP["fork"] + " (rtb/record/fork.py)")
    fk.add_argument("target", help="trial checkpoint spec `<trial_dir>@<seconds>`")
    fk.add_argument("--solver", default="auto", help="solver to resume with (`auto`, `house`, `still`, `policy://...`)")
    fk.add_argument("--out", metavar="DIR", help="output directory for the forked trial record")
    fk.add_argument("--extra-s", type=float, help="override remaining duration in seconds")
    fk.add_argument("--json", action="store_true", help="print forked trial result as JSON")

    st_p = sub.add_parser("studio", help=HELP["studio"], description=HELP["studio"] + " (rtb/record/studio.py)")
    st_p.add_argument("trial", help="trial folder to visualize or export")
    st_p.add_argument("--compare", metavar="TRIAL_B", help="optional second trial folder for side-by-side comparison")
    st_p.add_argument("--port", type=int, default=8088, help="localhost port to serve Studio on (default 8088)")
    st_p.add_argument("--rrd", metavar="OUT.rrd", help="export Rerun .rrd recording to this path")
    st_p.add_argument("--mcap", metavar="OUT.mcap", help="export Foxglove .mcap recording to this path")
    st_p.add_argument("--html", metavar="OUT.html", help="write standalone interactive Studio HTML to this path")
    st_p.add_argument("--serve", action="store_true", help="keep serving localhost HTTP even when export flags are given")
    st_p.add_argument("--no-serve", action="store_true", help="export files only without starting an HTTP server")
    st_p.add_argument("--json", action="store_true", help="print export/server metadata as JSON")

    vd = sub.add_parser("video", help=HELP["video"], description=HELP["video"] + " (rtb/record/video.py)")
    vd.add_argument("trial", help="trial folder to replay and render")
    vd.add_argument("-o", "--out", required=True, metavar="OUT.mp4", help="output H.264 MP4 video path")
    vd.add_argument("--view", default="iso", choices=("iso", "overhead", "front", "side"),
                    help="camera preset (default: iso)")
    vd.add_argument("--width", type=int, default=1280, help="output width in pixels (default 1280)")
    vd.add_argument("--height", type=int, default=720, help="output height in pixels (default 720)")
    vd.add_argument("--fps", type=int, default=24, help="output frames per second (default 24)")
    vd.add_argument("--speed", type=float, default=0.0,
                    help="fixed playback speed multiplier (0 = adaptive timelapse over idle thinking phases)")
    vd.add_argument("--idle-speed", type=float, default=12.0, help="adaptive speed during idle phases (default 12.0)")
    vd.add_argument("--active-speed", type=float, default=2.0, help="adaptive speed during active motion (default 2.0)")
    vd.add_argument("--azimuth", type=float, help="optional camera azimuth override in degrees")
    vd.add_argument("--elevation", type=float, help="optional camera elevation override in degrees")
    vd.add_argument("--distance", type=float, help="optional camera distance override in metres")
    vd.add_argument("--lookat", help="optional camera focus override `x,y,z` in metres")
    vd.add_argument("--no-hud", action="store_true", help="omit the sidebar HUD and robot-camera PiP")
    vd.add_argument("--title", help="optional title override in the HUD")
    vd.add_argument("--solver-label", help="optional solver display label in the HUD")
    vd.add_argument("--bundle", type=Path, help="original .rtb bundle for a relocated recording")
    vd.add_argument("--storyboard", metavar="OUT.png", help="also save a 2x3 6-frame storyboard contact sheet PNG")
    vd.add_argument("--json", action="store_true", help="print video export metadata as JSON")

    cd = sub.add_parser("card", help=HELP["card"], description=HELP["card"] + " (rtb/record/card.py)")
    cd.add_argument("source", help="run folder, tournament folder, trial folder, or bench YAML")
    cd.add_argument("-o", "--out", required=True, metavar="README.md", help="output markdown card path")
    cd.add_argument("--html", metavar="CARD.html", help="also write interactive SVG Capability Radar HTML card")
    cd.add_argument("--stress", metavar="STRESS.json", help="optional `rtb stress` JSON to embed World-Model Resilience")
    cd.add_argument("--title", help="custom card title")
    cd.add_argument("--preview", metavar="IMAGE.png", help="optional preview PNG to embed in the card")
    cd.add_argument("--json", action="store_true", help="print card metadata as JSON")

    sr = sub.add_parser("stress", help=HELP["stress"], description=HELP["stress"] + " (rtb/bench/stress.py)")
    sr.add_argument("case", help="case YAML file, task id (`h1-go`), or chain string (`house@hall/0: go:kitchen`)")
    sr.add_argument("--robot", help="optional robot override")
    sr.add_argument("--solver", default="auto", help="solver (`auto`, `house`, `still`, or `policy://HOST:PORT`)")
    sr.add_argument("--axes", default="mass,friction,wind,shock", help="comma-separated axes (mass,friction,wind,shock)")
    sr.add_argument("--baseline", default="ideal", choices=("ideal", "case"),
                    help="baseline realism for non-shock axes (`ideal` deduplicates nominal; `case` keeps case realism)")
    sr.add_argument("--seeds", default="0", help="comma-separated seeds (default: 0)")
    sr.add_argument("--workers", type=int, help="parallel MuJoCo worker threads")
    sr.add_argument("-o", "--out", metavar="STRESS.json", help="optional output JSON file")
    sr.add_argument("--json", action="store_true", help="print full stress profile as JSON")

    wm = sub.add_parser("worldmodel", help=HELP["worldmodel"], description=HELP["worldmodel"] + " (rtb/bench/worldmodel.py)")
    wm.add_argument("case", help="case YAML file, task id (`h1-go`), or chain string (`house@hall/0: go:kitchen`)")
    wm.add_argument("--robot", help="optional robot override")
    wm.add_argument("--predictor", default="constant_velocity",
                    help="world model (`oracle`, `noisy_physics`, `nominal_memorizer`, `constant_velocity`, or `worldmodel://HOST:PORT`)")
    wm.add_argument("--interventions", default="mass,friction,shock",
                    help="comma-separated counterfactual interventions (mass,friction,wind,shock)")
    wm.add_argument("--horizon-s", type=float, default=3.5, help="prediction rollout horizon in seconds (default 3.5)")
    wm.add_argument("--seed", type=int, default=0, help="world seed (default 0)")
    wm.add_argument("--visual", action="store_true", help="also render RGB rollouts & score pixel PSNR / visual counterfactual sensitivity")
    wm.add_argument("--camera-view", default="third_person", help="camera view for `--visual` (front|wrist|overhead|third_person)")
    wm.add_argument("-o", "--out", metavar="WM.json", help="optional output JSON file")
    wm.add_argument("--json", action="store_true", help="print full world-model evaluation report as JSON")

    sw = sub.add_parser("sweep", help=HELP["sweep"], description=HELP["sweep"] + " (rtb/trial/fast_batch.py)")
    sw.add_argument("case", help="case YAML file, task id (`h1-go`), or chain string (`house@hall/0: go:kitchen`)")
    sw.add_argument("--robot", help="optional robot override")
    sw.add_argument("--solver", default="auto", help="solver (`auto`, `house`, `still`, or `policy://HOST:PORT`)")
    seeds = sw.add_mutually_exclusive_group()
    seeds.add_argument("--seeds", default="0,1,2,3", help="comma-separated seeds (default: 0,1,2,3)")
    seeds.add_argument("--count", type=int, help="run this many consecutive seeds starting at zero")
    sw.add_argument("--workers", type=int, help="parallel workers, or the upper limit with --tune")
    sw.add_argument("--backend", choices=("process", "thread"), default="process", help="worker type (default: process)")
    sw.add_argument("--camera", action="store_true", help="deliver the configured camera rig on its simulation clock")
    sw.add_argument("--tune", action="store_true", help="repeat a sample to select the fastest serial-matching worker count")
    sw.add_argument("--json", action="store_true", help="print batch sweep summary as JSON")

    fd = sub.add_parser("fidelity", help=HELP["fidelity"], description=HELP["fidelity"] + " (rtb/record/sim2real.py)")
    fd.add_argument("sim_trial", help="simulated trial folder")
    fd.add_argument("real_trial", help="real-hardware (--real) trial folder")
    fd.add_argument("--entity", default="robot", help="tracked body to compare, e.g. hand on a fixed arm")
    fd.add_argument("--json", action="store_true", help="print fidelity report as JSON")

    ds = sub.add_parser("dataset", help=HELP["dataset"], description=HELP["dataset"] + " (rtb/integrations/lerobot.py)")
    ds.add_argument("sources", nargs="+", help="one or more RTB trial or run directories to export")
    ds.add_argument("-o", "--out", required=True, metavar="DIR", help="output LeRobot v2.1 dataset directory")
    ds.add_argument("--repo-id", default="local/rtb-dataset", help="dataset repo_id recorded in meta/info.json")
    ds.add_argument("--fps", type=int, default=20, help="frame rate recorded in meta/info.json (default 20)")
    ds.add_argument("--success-only", action="store_true", help="export only passing trials")
    ds.add_argument("--copy-images", action="store_true", help="copy recorded eyes/ camera frames alongside episodes")
    ds.add_argument("--json", action="store_true", help="print export metadata as JSON")

    cr = sub.add_parser("create", help=HELP["create"], description=HELP["create"] + " (rtb/author/copilot.py)")
    cr.add_argument("prompt", help="plain-English task description")
    cr.add_argument("-o", "--out", required=True, metavar="DIR", help="output directory for generated Place, Case & Bench")
    cr.add_argument("--name", help="optional task identifier slug")
    cr.add_argument("--robot", help="optional robot override (built-in kit or imported robot package)")
    cr.add_argument("--realism", choices=("ideal", "lab", "field", "harsh"), help="optional realism profile override")
    cr.add_argument("--no-preview", action="store_true", help="skip headless PNG preview rendering")
    cr.add_argument("--json", action="store_true", help="print blueprint metadata as JSON")

    df = sub.add_parser("diff", help=HELP["diff"], description=HELP["diff"] + " (rtb/bench/diff.py)")
    df.add_argument("run_a", help="baseline run folder (or its report.json)")
    df.add_argument("run_b", help="candidate run folder (or its report.json)")
    df.add_argument("--json", action="store_true", help="print structured diff JSON")

    tn = sub.add_parser("tournament", help=HELP["tournament"],
                        description=HELP["tournament"] + " (rtb/bench/tournament.py)")
    tn.add_argument("file", help="bench YAML (with `solvers:`) or arena/match case YAML")
    tn.add_argument("--solvers", help="comma-separated solver list overriding the bench file's `solvers:`")
    tn.add_argument("--seeds", default="0", help="comma-separated seeds (default: 0)")
    tn.add_argument("--rotations", type=int, help="number of slot rotations per group/seed (default: N slots)")
    tn.add_argument("--out", metavar="DIR", help="output directory for tournament.json, tournament.md, and matches")
    tn.add_argument("--json", action="store_true", help="print full tournament JSON")
    for command in (rn, ck, up, tn, sw):
        timing = command.add_mutually_exclusive_group()
        timing.add_argument("--time-scale", type=float, metavar="FACTOR",
                            help="multiply each assignment or shared match budget, leaving judging windows unchanged")
        timing.add_argument("--limit-s", type=float, metavar="SECONDS",
                            help="override each assignment's seconds, shared by all sides in a match or team "
                                 "(default: benchmark or case limits)")

    ob = sub.add_parser("objects", help=HELP["objects"], description=HELP["objects"] + " (rtb/objects/)")
    ob.add_argument("action", nargs="?", default="list", choices=("list", "import"),
                    help="list catalog objects or import a local OBJ/STL/GLB mesh")
    ob.add_argument("source", nargs="?", help="mesh path (.obj/.stl/.glb) for `import`")
    ob.add_argument("--out", metavar="DIR", help="output directory for imported object package")
    ob.add_argument("--name", help="override object name")
    ob.add_argument("--mass", type=float, default=0.25, help="object mass in kg (default 0.25)")
    ob.add_argument("--height", type=float, help="rescale object to target height in metres")
    ob.add_argument("--affordance", help="filter `list` by affordance tag")
    ob.add_argument("--json", action="store_true", help="print result as JSON")

    sc = sub.add_parser("scene", help=HELP["scene"], description=HELP["scene"] + " (rtb/places/)")
    sc.add_argument("action", choices=("audit", "fit", "from-desk", "from-osm", "from-floorplan", "from-heightmap"),
                    help="scene audit, relational layout fit, or world importer action")
    sc.add_argument("source", help="case YAML (for `audit`), layout YAML/JSON, desk photo PNG, OSM JSON, floorplan, or heightmap PNG")
    sc.add_argument("-o", "--out", metavar="OUT", help="output file or directory (required except for `audit`)")
    sc.add_argument("--name", help="place/task name override")
    sc.add_argument("--robot", help="robot override (defaults to case robot for `audit`, `so101` for `from-desk`)")
    sc.add_argument("--seed", type=int, default=0, help="world seed for `audit` (default 0)")
    sc.add_argument("--no-camera", action="store_true", help="skip 1-step camera render sanity check during `audit`")
    sc.add_argument("--json", action="store_true", help="print result as JSON")

    md = sub.add_parser("media", help=HELP["media"], description=HELP["media"] + " (rtb/author/multimodal.py)")
    md.add_argument("action", choices=("inspect",), help="media action (`inspect`)")
    md.add_argument("sources", nargs="+",
                    help="one or more photos (.png/.jpg/.webp), videos (.mp4/.mov/.webm/.gif), or a directory of media")
    md.add_argument("-o", "--out", metavar="DIR", help="output directory for extracted keyframes & storyboard.png")
    md.add_argument("--frames", type=int, default=6, help="max keyframes to extract per video (default 6)")
    md.add_argument("--json", action="store_true", help="print structured JSON metadata")

    as_p = sub.add_parser("assets", help=HELP["assets"], description=HELP["assets"] + " (rtb/places/assets.py)")
    as_p.add_argument("action", nargs="?", default="list", choices=("list", "search", "fetch"),
                      help="list local assets, search by keyword, or fetch a Poly Haven CC0 asset by ID")
    as_p.add_argument("query", nargs="?", default="", help="search query or Poly Haven asset ID (for `fetch`)")
    as_p.add_argument("--kind", default="all", choices=("all", "models", "materials", "textures", "hdris", "lighting"),
                      help="asset kind filter (default: all)")
    as_p.add_argument("--limit", type=int, default=20, help="max search results (default: 20)")
    as_p.add_argument("--online", action="store_true", help="also search Poly Haven's public CC0 catalog online")
    as_p.add_argument("--res", default="1k", help="Poly Haven download resolution for `fetch` (default: 1k)")
    as_p.add_argument("--json", action="store_true", help="print structured JSON")

    su = sub.add_parser("suite", help=HELP["suite"], description=HELP["suite"] + " (rtb/bench/suites.py)")
    su.add_argument("action", nargs="?", default="list", choices=("list", "info", "audit", "prefetch"),
                    help="list suites, show task table (`info`), prefetch Menagerie models (`prefetch`), or audit (`audit`)")
    su.add_argument("name", nargs="?", default="standard", help="suite or subset name (default: standard)")
    su.add_argument("--no-cameras", action="store_true", help="skip GPU camera render check during `audit`")
    su.add_argument("--json", action="store_true", help="print structured JSON")

    sub.add_parser("mcp", help=HELP["mcp"], description=HELP["mcp"] + " (rtb/mcp/server.py)")

    sub.add_parser("dev", help=HELP["dev"], description=HELP["dev"], add_help=False)
    return p, sub


def _main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["dev"]:  # its own command line (rtb/dev.py)
        from .dev import main as dev

        return dev(argv[1:])
    p, sub = parser()
    a = p.parse_args(argv)
    p = sub.choices[a.cmd]  # a wrong command line is told with that command's own usage from here on
    return COMMAND[a.cmd](p, a)


def _setup(p: argparse.ArgumentParser, a: argparse.Namespace) -> int:
    from .install import setup

    if sum(map(bool, (a.prune, a.publish, a.registry, a.build))) > 1 or (a.robot and (a.prune or a.publish)):
        p.error("--prune, --publish DIR, --registry, and setting up (--robot, --build) are each done alone")
    if a.prune:
        from .install.images import prune

        removed = prune()
        print("\n".join(removed) if removed else "nothing to remove")
        return Exit.PASSED
    if a.publish:
        return setup.publish(Path(a.publish))
    if a.registry:
        return setup.start_registry(robots=a.robot)
    return setup.run_setup(robots=a.robot, build=a.build)


def _doctor(p: argparse.ArgumentParser, a: argparse.Namespace) -> int:
    from .install.doctor import run_doctor

    profile = None
    if a.profile:
        from .bench.profiling import profile
    return run_doctor(timing=a.timing, robots=a.robot, profile=profile)


def _check(p: argparse.ArgumentParser, a: argparse.Namespace) -> int:
    from .bench.check import check

    if (a.on or a.out) and not a.play:
        p.error("--on and --out are --play's: a check that plays nothing runs nowhere")
    from .bench.suites import resolve_suite_bench

    target = resolve_suite_bench(a.file) or a.file
    checked = check(target, play=a.play, on=a.on, out=a.out, limit_s=a.limit_s, time_scale=a.time_scale)
    code, message = checked.code, checked.said()
    if a.require_runnable:
        blocked = [t.id for t in checked.trials if t.worker_limitation or t.na]
        if blocked:
            code = int(Exit.NO_VERDICT)
            message += f"\n{len(blocked)} trials cannot run on the standard worker: " + ", ".join(blocked)
    if a.json:
        print(json.dumps({"ok": code == Exit.PASSED, "code": code,
                          "name": checked.bench.name, "hash": checked.bench.hash,
                          "trials": [t.said() for t in checked.trials],
                          "message": message}, indent=2))
    else:
        print(message)
    return code


def _up(p: argparse.ArgumentParser, a: argparse.Namespace) -> int:
    from .bench.up import command

    srv = None
    if a.studio and a.out:
        from .record.studio import StudioServer

        Path(a.out).mkdir(parents=True, exist_ok=True)
        srv = StudioServer(a.out, port=0)
        print(f"RTB Studio live at {srv.start()}", file=sys.stderr)
    try:
        return command(a.file, trial=a.trial, internet=not a.no_internet, reach=a.reach, out=a.out,
                       limit_s=a.limit_s, time_scale=a.time_scale)
    finally:
        if srv is not None:
            srv.close()


def _run(p: argparse.ArgumentParser, a: argparse.Namespace) -> int:
    from .bench import report as R
    from .bench.run import run
    from .box import presets

    if a.real is not None and (not a.real.strip() or a.clock != "real"):
        raise Refused("--real requires a hardware endpoint and the real clock")
    if a.clock == "step_locked":
        from .trial.step_locked import run_step_locked

        policy_url = a.solver if (a.solver and a.solver.startswith(("policy://", "http://", "https://"))) else None
        out_dir = Path(a.out) if a.out else None
        rec_cams = [c.strip() for c in a.record_cameras.split(",") if c.strip()] if a.record_cameras else None
        res = run_step_locked(
            a.file,
            limit_s=a.limit_s, time_scale=a.time_scale,
            seed=a.seed,
            robot=a.robot,
            solver=None if policy_url else a.solver,
            policy_url=policy_url,
            out_dir=out_dir,
            cameras=rec_cams,
            visual_dr=bool(a.visual_dr),
        )
        if res.get("match") is not None and "success" not in res:
            if a.json:
                print(json.dumps(res, indent=2))
            else:
                print(f"step_locked ({res['case']}): {res.get('outcome') or 'not judged'}")
            return Exit.PASSED if res.get("status") == "ok" and res.get("outcome") in ("a", "b", "draw") else Exit.NO_VERDICT
        if a.json:
            print(json.dumps(res, indent=2))
        else:
            peak = (res.get("partial") or {}).get("peak_progress", (res.get("score") or {}).get("progress", 0.0))
            print(
                f"step_locked ({res.get('case')} / {res.get('robot')}): "
                f"{'PASSED' if res.get('success') else 'FAILED'} "
                f"[score={(res.get('score') or {}).get('value', 0.0)}, peak_partial={peak}, "
                f"mode={res.get('sim_fidelity_mode')}, leaderboard_eligible={res['leaderboard_eligible']}, "
                f"sim_time={res.get('sim_time_s')}s]"
            )
        return Exit.PASSED if res.get("success") else Exit.FAILED

    if a.real:
        from .core.case_arg import resolve_case
        from .core.runner import local_agent
        from .trial.real import run_real_episode

        case = resolve_case(a.file, robot=a.robot)
        ag = local_agent("reference" if a.solver is None else a.solver, house="reference")
        out_dir = Path(a.out) if a.out else Path("runs") / f"real-{case.id}"
        if not a.out and out_dir.exists():
            from uuid import uuid4

            out_dir = out_dir.with_name(f"{out_dir.name}-{uuid4().hex[:8]}")
        res = run_real_episode(a.real, case, seed=int(a.seed), agent=ag, out_dir=out_dir,
                               limit_s=a.limit_s, time_scale=a.time_scale)
        if a.json:
            print(json.dumps(res, indent=2))
        else:
            print(f"real trial ({a.real}): {'PASSED' if res.get('success') else 'FAILED'} -> {out_dir}")
        return Exit.PASSED if res.get("success") else Exit.FAILED

    if a.dev and (a.solver is None or a.solver.partition(":")[0] == "house"):
        p.error("--dev mounts a local solver folder or script given to --solver PATH")
    solver = a.solver
    if a.secret or a.login or a.dev:
        if a.solver is None or a.solver.partition(":")[0] == "house":
            p.error("--secret and --login are given to --solver's box: a file's own solver names its secrets and "
                    "logins in the file, and the house has none")
        if a.dev or a.solver in presets.PRESET_NAMES or presets.is_policy(a.solver) or presets.is_local_path(a.solver):
            solver = {"preset": a.solver, "secrets": a.secret, "logins": a.login, **({"dev": True} if a.dev else {})}
        else:
            solver = {"image": a.solver, "secrets": a.secret, "logins": a.login}
    from .bench.suites import resolve_suite_bench

    env_overrides: dict[str, str] = {}
    if a.retry_upstream:
        env_overrides["RTB_RETRY_UPSTREAM"] = a.retry_upstream
    if a.wait_for_quota:
        env_overrides["RTB_WAIT_FOR_QUOTA"] = "1"
    if a.max_concurrency is not None:
        if a.max_concurrency < 1:
            p.error("--max-concurrency must be at least 1")
        env_overrides["RTB_MAX_CONCURRENCY"] = str(a.max_concurrency)

    out_dir = a.out
    target_arg = a.file
    if a.resume:
        cand = Path(a.file)
        if cand.is_dir() and (cand / "run.json").is_file():
            out_dir = str(cand)
            saved = json.loads((cand / "run.json").read_text(encoding="utf-8"))
            bench_file = saved.get("bench_file") or (saved.get("bench") or {}).get("file")
            if not bench_file:
                p.error(f"cannot infer bench file from {cand / 'run.json'}: pass `rtb run BENCH.yaml --out {cand} --resume`")
            target_arg = str(bench_file)
        elif not out_dir:
            p.error("--resume requires `--out DIR` (or passing the existing run folder directly as FILE)")

    target = resolve_suite_bench(target_arg) or target_arg
    prev_env = {k: os.environ.get(k) for k in env_overrides}
    os.environ.update(env_overrides)
    try:
        the_run = run(target, solver=solver, dev=a.dev, on=a.on, out=out_dir, tui=False if a.no_tui else None,
                      limit_s=a.limit_s, time_scale=a.time_scale,
                      resume=bool(a.resume), listen=a.listen, token=a.token, stop_on_void=a.stop_on_void)
    finally:
        for k, old in prev_env.items():
            if old is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old
    report = the_run.report()
    print(R.markdown(report))
    if a.junit:
        Path(a.junit).write_text(R.junit(report), encoding="utf-8")
    print(f"results: {the_run.folder}" + (f"; JUnit: {a.junit}" if a.junit else ""))
    return the_run.code


def _join(p: argparse.ArgumentParser, a: argparse.Namespace) -> int:
    if a.manifest:
        from .bench.schedulers import render_scheduler_manifest

        print(render_scheduler_manifest(a.manifest, a.address, workers=a.workers, gpus=a.gpus), end="")
        return Exit.PASSED
    if a.address.startswith(("http://", "https://")):
        from .bench.http_worker import join_http_fleet

        summary = join_http_fleet(a.address, name=a.name, token=a.token, concurrency=max(1, int(a.concurrency)))
        print(f"worker {summary['worker']} ({summary['arch']}): completed {summary['completed']} trial(s)")
        return Exit.PASSED
    from .bench.machine import join

    return join(a.address, name=a.name)


def _watch(p: argparse.ArgumentParser, a: argparse.Namespace) -> int:
    from .record.pictures import NoPictures, draw, undrawn_note
    from .record.watch import NoWatch, write_watch

    folder = trial_folder(a.trial)
    try:
        if a.eyes:
            drew = draw(folder)
            print("drawn afterwards: " + ", ".join(f"{e}'s camera, {n} pictures" for e, n in drew.items()),
                  file=sys.stderr)
        out = write_watch(folder)
    except (NoWatch, NoPictures) as e:
        raise Refused(str(e)) from e
    print(f"{out} ({out.stat().st_size / 1e6:.2f} MB)")
    if note := undrawn_note(folder):
        print(note, file=sys.stderr)
    return Exit.PASSED


def _robots(p: argparse.ArgumentParser, a: argparse.Namespace) -> int:
    if a.robot and a.robot[0] == "import":
        from .robots.importer import import_robot
        from .robots.traits import traits_for

        if len(a.robot) < 2:
            p.error("rtb robots import SRC --out DIR")
        out_dir = a.out or str(Path(a.robot[1]).stem + "_pkg")
        pkg = import_robot(a.robot[1], out_dir, name=a.name, locomotion=a.locomotion, bridge=a.bridge)
        tr = traits_for(pkg)
        payload = {"ok": True, "package": str(pkg), "robot": tr.name, "locomotion": tr.locomotion.kind,
                   "bridge": tr.bridge, "capabilities": sorted(tr.capabilities())}
        if a.json:
            print(json.dumps(payload, indent=2))
        else:
            print(f"imported {tr.name} ({tr.locomotion.kind}/{tr.bridge}) -> {pkg}")
        return Exit.PASSED

    if a.robot and a.robot[0] == "doctor":
        from .robots.ladder import qualify_robot

        if len(a.robot) < 2:
            p.error("rtb robots doctor ROBOT_OR_PKG [--max-rung 4] [-o proof.json]")
        rec = qualify_robot(a.robot[1], max_rung=a.max_rung, out_proof=a.out)
        if a.json:
            print(json.dumps(rec.model_dump(mode="json"), indent=2))
        else:
            status = "PASSED" if rec.passed else "FAILED"
            total_s = sum(float(g.duration_s or 0.0) for g in rec.gates.values())
            print(f"{status} robot qualification for {rec.robot or rec.target_id} ({total_s:.2f}s):")
            for name, g in rec.gates.items():
                print(f"  [{'ok' if g.passed else 'FAIL'}] {name}: {g.detail}")
        return Exit.PASSED if rec.passed else Exit.FAILED

    if a.robot and a.robot[0] == "match":
        from .author.multimodal import match_robot

        if len(a.robot) < 2:
            p.error("rtb robots match QUERY [--limit 5] [--json]")
        query = " ".join(a.robot[1:])
        res = match_robot(query, limit=a.limit)
        if a.json:
            print(json.dumps(res, indent=2))
        else:
            for m in res["matches"]:
                imp = f"  [{m['import_cmd']}]" if "import_cmd" in m else ""
                print(f"  {m['id']:<34s} ({m['source']}, {m['setting']})  {m['summary']}{imp}")
            if not res["matches"]:
                print(f"no robot matched {query!r}")
        return Exit.PASSED

    if a.robot and a.robot[0] == "workspace":
        from .author.multimodal import probe_robot_workspace

        if len(a.robot) < 2:
            p.error("rtb robots workspace ROBOT [--mount X,Y,Z] [--yaw DEG] [--points JSON] [--json]")
        mount = tuple(float(x.strip()) for x in a.mount.split(","))
        if len(mount) != 3:
            p.error("--mount must be three comma-separated numbers `x,y,z`")
        pts = json.loads(a.points) if a.points else None
        res = probe_robot_workspace(a.robot[1], mount=mount, yaw_deg=a.yaw, points=pts)
        if a.json:
            print(json.dumps(res, indent=2))
        else:
            box = res["recommended_local_box"]
            print(f"{res['robot']} ({res['setting']}, reach={res['reach_m']} m, station_required={res['station_required']})")
            print(f"  recommended local box: x={box['x_m']} m, y={box['y_m']} m, z_above={box['z_above_surface_m']} m")
            for pname, info in (res.get("points") or {}).items():
                mark = "ok" if info["reachable"] else "OUT_OF_REACH"
                print(f"  [{mark}] {pname}: world={info['world_xyz']} local={info['local_xyz']} d={info['dist_m']} m")
        return Exit.PASSED if res.get("all_reachable", True) else Exit.FAILED

    from .core.abilities import every_robot, render, table

    selected = list(dict.fromkeys([*(a.robot or ()), *(a.robot_flags or ())]))
    from .core.categories import is_imported_robot

    known = list(every_robot())
    if unknown := [r for r in selected if r not in known and not is_imported_robot(r)]:
        raise Refused(f"no robot {', '.join(unknown)}; the robots: {', '.join(known)}",
                      code="unknown_robot", choices=known)
    try:  # as a trial plays it: each robot on its product's own link
        tables = table(a.world, selected or None, True)
    except ValueError as e:  # no such world
        from .core.compose import world_names

        raise Refused(str(e), code="unknown_world", choices=world_names()) from None
    if a.json:
        print(json.dumps({w: {r: {b: {"verdict": x.verdict, "why": x.why} for b, x in row.items()}
                              for r, row in rows.items()} for w, rows in tables.items()}, indent=1))
    else:
        print(render(tables, why=a.why))
    return Exit.PASSED


def _worlds(p: argparse.ArgumentParser, a: argparse.Namespace) -> int:
    from .core.catalog import render_worlds, worlds

    try:
        found = worlds(a.world or None)
    except Refused as e:
        if e.choices is None:
            from .core.compose import world_names

            raise Refused(str(e), code="unknown_world", choices=world_names()) from None
        raise
    print(json.dumps([w.said() for w in found], indent=1) if a.json else render_worlds(found))
    return Exit.PASSED


def _schema(p: argparse.ArgumentParser, a: argparse.Namespace) -> int:
    from .core.schemas import kinds, schema_of

    if a.kind is None:
        avail = list(kinds())
        print(json.dumps({"kinds": avail}, indent=2) if a.json else "\n".join(avail))
        return Exit.PASSED
    print(json.dumps(schema_of(a.kind), indent=2))
    return Exit.PASSED


def _tasks(p: argparse.ArgumentParser, a: argparse.Namespace) -> int:
    if a.action and a.action[0] == "add":
        from .author.multimodal import register_task

        if len(a.action) < 2:
            p.error("rtb tasks add CASE_YAML [--id ID] [--dest DIR] [--suite SUITE] [--no-verify] [--json]")
        res = register_task(
            a.action[1],
            dest_root=a.dest,
            task_id=a.task_id,
            suite=a.suite,
            verify=not a.no_verify,
            render_sheet=not a.no_preview,
        )
        if a.json:
            print(json.dumps(res, indent=2))
        elif res.get("ok"):
            print(f"registered task `{res['id']}` -> {res['dest']}")
            if res.get("preview_sheet"):
                print(f"  preview: {res['preview_sheet']}")
            if res.get("proof_json"):
                print(f"  proof:   {res['proof_json']}")
        else:
            print(f"failed to register task: {res.get('error')}", file=sys.stderr)
        return Exit.PASSED if res.get("ok") else Exit.FAILED

    if a.action:
        p.error(f"unknown tasks action {a.action[0]!r}; expected `add CASE_YAML`")

    if getattr(a, "custom", False):
        from .core import pairs
        from .core.case import load_case

        rows = []
        for path, cid in pairs.custom_listed():
            try:
                c = load_case(path)
                rows.append({"id": cid, "robot": c.kit, "world": c.world, "say": c.say, "case_yaml": str(path)})
            except Exception as exc:
                rows.append({"id": cid, "error": str(exc), "case_yaml": str(path)})
        if a.json:
            print(json.dumps(rows, indent=2))
        else:
            for r in rows:
                if "error" in r:
                    print(f"  {r['id']}  [INVALID: {r['error']}]")
                else:
                    print(f"  {r['id']}  ({r['robot']})  {r['say'][:90]}")
            if not rows:
                print("no custom tasks registered under cases/custom/ yet (add one with `rtb tasks add CASE.yaml`)")
        return Exit.PASSED

    if a.draw is None:
        if a.seed is not None or a.blocks:
            p.error("--seed and --blocks are --draw's: give them with --draw N")
        from dataclasses import asdict

        from .core.catalog import cases, render

        found = cases(a.robot, tasks=a.tasks, worlds=a.world)
        print(json.dumps([asdict(case) for case in found], indent=2) if a.json else render(found))
        return Exit.PASSED
    from .core.chains import TASKS, sample
    from .core.compose import chain_id

    texts = sample(a.draw, seed=a.seed or 0, worlds=a.world, robots=a.robot, tasks=a.tasks or TASKS,
                   blocks=[b.strip() for b in a.blocks.split(",")] if a.blocks else None, sealed=True)
    print(json.dumps([{"id": chain_id(t), "chain": t} for t in texts], indent=2) if a.json else "\n".join(texts))
    return Exit.PASSED


def _export(p: argparse.ArgumentParser, a: argparse.Namespace) -> int:
    from .share.bundle import export_bundle

    res = export_bundle(a.bench, a.out, offline=a.offline)
    if a.json:
        print(json.dumps(res, indent=2))
    else:
        print(f"exported {res['bundle']} ({res['size_bytes']} bytes, {res['compression']}, sha256={res['sha256'][:16]})")
    return Exit.PASSED


def _freeze(p: argparse.ArgumentParser, a: argparse.Namespace) -> int:
    from .share.freeze import freeze_bench, verify_lock

    if a.verify:
        res = verify_lock(a.bench, a.verify)
        if a.json:
            print(json.dumps(res, indent=2))
        elif res["ok"]:
            print(f"verified {a.bench} against {a.verify}: ok")
        else:
            for d in res["diffs"]:
                print(f"drift: {d}", file=sys.stderr)
        return Exit.PASSED if res["ok"] else Exit.FAILED
    res = freeze_bench(a.bench, out_path=a.out)
    if a.json:
        print(json.dumps(res, indent=2))
    else:
        print(f"froze {res['lockfile']} ({res['trials_count']} trials, hash={res['bench']['hash']})")
    return Exit.PASSED


def _prove(p: argparse.ArgumentParser, a: argparse.Namespace) -> int:
    from .author.prove import prove

    seeds = [int(s.strip()) for s in a.seeds.split(",") if s.strip()] if a.seeds else None
    rec = prove(
        a.source,
        robot=a.robot,
        seeds=seeds,
        proven_by=a.proven_by,
        out_path=a.out,
        require_reference=not bool(getattr(a, "soundness_only", False)),
    )
    if a.json:
        print(json.dumps(rec.model_dump(mode="json"), indent=2))
    else:
        status = "PASSED" if rec.passed else "FAILED"
        print(f"prove {rec.target_id} ({rec.robot}): {status} [proven_by={rec.proven_by}]")
        for name, g in rec.gates.items():
            mark = "ok" if g.passed else "FAIL"
            print(f"  [{mark}] {name}: {g.detail}")
    return Exit.PASSED if rec.passed else Exit.FAILED


def _see(p: argparse.ArgumentParser, a: argparse.Namespace) -> int:
    from .author.see import see

    lookat = None
    if a.lookat:
        parts = [float(x.strip()) for x in a.lookat.split(",")]
        if len(parts) != 3:
            p.error("--lookat must be three comma-separated numbers `x,y,z`")
        lookat = (parts[0], parts[1], parts[2])
    pose = None
    if a.pose:
        parts = [float(x.strip()) for x in a.pose.split(",")]
        if len(parts) not in (3, 4):
            p.error("--pose must be `x,y,yaw_deg` (3 values) or `x,y,z,yaw_deg` (4 values)")
        pose = tuple(parts)
    res = see(
        a.source,
        out_png=a.out,
        seed=a.seed,
        robot=a.robot,
        view=a.view,
        width=a.width,
        height=a.height,
        azimuth=a.azimuth,
        elevation=a.elevation,
        distance=a.distance,
        lookat=lookat,
        pose=pose,
        entity=a.entity,
        camera=a.camera,
        eval_checks=bool(a.eval_checks),
    )
    if a.json:
        print(json.dumps(res, indent=2))
    else:
        msg = f"rendered {res['path']} ({res['width']}x{res['height']}, {res['view']})"
        if res.get("checks"):
            leaves = res["checks"].get("leaves") or {}
            sat = sum(1 for v in leaves.values() if v.get("satisfied"))
            msg += f" | checks {sat}/{len(leaves)} basis_holding={res['checks']['basis_holding']}"
        print(msg)
    return Exit.PASSED


def _video(p: argparse.ArgumentParser, a: argparse.Namespace) -> int:
    from .record.video import VideoOptions, render_trial_video

    lookat = None
    if a.lookat:
        parts = [float(x.strip()) for x in a.lookat.split(",")]
        if len(parts) != 3:
            p.error("--lookat must be three comma-separated numbers `x,y,z`")
        lookat = (parts[0], parts[1], parts[2])
    opts = VideoOptions(
        width=a.width,
        height=a.height,
        fps=a.fps,
        view=a.view,
        azimuth=a.azimuth,
        elevation=a.elevation,
        distance=a.distance,
        lookat=lookat,
        speed=a.speed,
        idle_speed=a.idle_speed,
        active_speed=a.active_speed,
        hud=not a.no_hud,
        title=a.title,
        solver_label=a.solver_label,
        bundle=a.bundle,
        storyboard=Path(a.storyboard) if a.storyboard else None,
    )
    res = render_trial_video(a.trial, a.out, opts)
    if a.json:
        print(json.dumps(res, indent=2))
    else:
        print(f"rendered {res['video']} ({res['frames']} frames, {res['video_s']}s @ {res['fps']}fps, {res['renderer']})")
    return Exit.PASSED


def _autopsy(p: argparse.ArgumentParser, a: argparse.Namespace) -> int:
    from .record.autopsy import autopsy, render_autopsy

    rep = autopsy(a.trial, filmstrip_png=a.filmstrip)
    print(json.dumps(rep, indent=2) if a.json else render_autopsy(rep))
    return Exit.PASSED


def _fork(p: argparse.ArgumentParser, a: argparse.Namespace) -> int:
    from .record.fork import fork_trial, parse_fork_target

    trial_dir, at_s = parse_fork_target(a.target)
    res = fork_trial(trial_dir, at_s, agent=a.solver, out_dir=a.out, extra_s=a.extra_s)
    if a.json:
        print(json.dumps(res, indent=2))
    else:
        status = "PASSED" if res.get("success") else "FAILED"
        print(f"forked {trial_dir}@{res['fork_restored_s']:.2f}s -> {status} (sim_time={res.get('sim_time_s')}s)")
    return Exit.PASSED if res.get("success") else Exit.FAILED


def _studio(p: argparse.ArgumentParser, a: argparse.Namespace) -> int:
    import time as _time

    from .record.studio import StudioServer, build_studio_html, collect_studio_bundle, export_mcap, export_rerun

    info: dict = {"trial": str(Path(a.trial).resolve())}
    if a.rrd:
        info["rrd"] = export_rerun(a.trial, a.rrd)
    if a.mcap:
        info["mcap"] = export_mcap(a.trial, a.mcap)
    if a.html:
        html_out = Path(a.html).resolve()
        html_out.parent.mkdir(parents=True, exist_ok=True)
        cmp_b = collect_studio_bundle(a.compare) if a.compare else None
        html_out.write_text(build_studio_html(collect_studio_bundle(a.trial), compare_bundle=cmp_b), encoding="utf-8")
        info["html"] = str(html_out)
    if a.no_serve or ((a.rrd or a.mcap or a.html) and not a.serve):
        print(json.dumps(info, indent=2) if a.json else f"studio exported: {info}")
        return Exit.PASSED
    srv = StudioServer(a.trial, compare_dir=a.compare, port=a.port)
    url = srv.start()
    info["url"] = url
    print(json.dumps(info, indent=2) if a.json else f"RTB Studio serving {a.trial} at {url} (Ctrl-C to stop)")
    try:
        while True:
            _time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        srv.close()
    return Exit.PASSED


def _card(p: argparse.ArgumentParser, a: argparse.Namespace) -> int:
    from .record.card import generate_card

    res = generate_card(a.source, a.out, title=a.title, preview_png=a.preview, out_html=a.html, stress_json=a.stress)
    print(json.dumps(res, indent=2) if a.json else f"wrote benchmark card -> {res['card']} ({res['rows']} rows)")
    return Exit.PASSED


def _stress(p: argparse.ArgumentParser, a: argparse.Namespace) -> int:
    from .bench.stress import render_stress_report, stress_test

    axes = [x.strip() for x in a.axes.split(",") if x.strip()]
    seeds = [int(s.strip()) for s in a.seeds.split(",") if s.strip()]
    rep = stress_test(
        a.case,
        robot=a.robot,
        solver=a.solver,
        axes=axes,
        seeds=seeds,
        baseline=a.baseline,
        workers=a.workers,
        out_json=a.out,
    )
    print(json.dumps(rep, indent=2) if a.json else render_stress_report(rep))
    return Exit.PASSED


def _sweep(p: argparse.ArgumentParser, a: argparse.Namespace) -> int:
    from .core.case_arg import resolve_case
    from .trial.fast_batch import BatchJob, make_agent_factory, run_fast_batch

    case = resolve_case(a.case, robot=a.robot).with_limit(a.limit_s, time_scale=a.time_scale)
    if a.tune and a.solver not in ("auto", "still", "house", "reference"):
        raise Refused("--tune repeats trials and requires a local scripted solver")
    seeds = range(a.count) if a.count is not None else [int(s) for s in a.seeds.split(",") if s.strip()]
    if not seeds:
        raise Refused("provide at least one seed or a positive --count")
    jobs = [BatchJob(id=f"{case.id}:s{s}", case=case, seed=s) for s in seeds]
    rep = run_fast_batch(jobs, make_agent_factory(a.solver), workers=a.workers, backend=a.backend,
                         camera=a.camera, tune=a.tune)
    if a.json:
        print(json.dumps(rep, indent=2))
    else:
        if tune := rep.get("tuning"):
            print(f"Compared {tune['sample_size']} seeds per setting. Total including tuning {tune['elapsed_s']}s.")
            for attempt in tune["candidates"]:
                if attempt["mismatched_trials"] or attempt["errors"]:
                    fields = ", ".join(f"{k} ({v})" for k, v in attempt["changed_fields"].items())
                    print(f"Rejected {attempt['workers']} workers. {attempt['mismatched_trials']}/{tune['sample_size']} "
                          f"trials differed starting at {attempt['first_mismatch']}. Changes by field were {fields}.")
        print(f"sweep {case.id} ({case.robot.name}), development only, "
              f"{rep['passed']}/{rep['count']} passed, {rep['errors']} errors, "
              f"mean_score={rep['mean_score']}, mean_peak={rep['mean_peak_progress']}, "
              f"{rep['trials_per_s']} trials/s, {rep['aggregate_rtf']}x RTF "
              f"({rep['workers']} workers, {rep['backend']}, {rep['wall_s']}s wall)")
        if rep["errors"]:
            print(next(row["error"] for row in rep["trials"] if row.get("failed")), file=sys.stderr)
    if (mismatch := rep.get("tuning", {}).get("first_mismatch")) is not None:
        print(f"Final sweep differed from the serial reference at {mismatch}.", file=sys.stderr)
        return Exit.NO_VERDICT
    return Exit.NO_VERDICT if rep["errors"] else Exit.PASSED


def _fidelity(p: argparse.ArgumentParser, a: argparse.Namespace) -> int:
    from .record.sim2real import compute_sim2real_fidelity, render_fidelity_report

    rep = compute_sim2real_fidelity(a.sim_trial, a.real_trial, entity=a.entity)
    print(json.dumps(rep, indent=2) if a.json else render_fidelity_report(rep))
    return Exit.PASSED


def _create(p: argparse.ArgumentParser, a: argparse.Namespace) -> int:
    from .author.copilot import compile_intent

    res = compile_intent(
        a.prompt,
        a.out,
        name=a.name,
        robot=a.robot,
        realism=a.realism,
        render_preview=not a.no_preview,
    )
    if a.json:
        print(json.dumps(res, indent=2))
    else:
        print("Proposed grading", json.dumps(res["grading"], indent=2))
        print(f"created {res['id']} -> {res['out_dir']} (milestones={res['milestones']}, audit={res['audit']['detail']})")
    return Exit.PASSED


def _diff(p: argparse.ArgumentParser, a: argparse.Namespace) -> int:
    from .bench.diff import diff_runs, render_diff

    rep = diff_runs(a.run_a, a.run_b)
    print(json.dumps(rep, indent=2) if a.json else render_diff(rep))
    return Exit.PASSED


def _tournament(p: argparse.ArgumentParser, a: argparse.Namespace) -> int:
    from .bench.tournament import main as run_tournament_cli

    return run_tournament_cli(a)


def _objects(p: argparse.ArgumentParser, a: argparse.Namespace) -> int:
    from .objects import default_catalog, import_object

    if a.action == "import":
        if not a.source or not a.out:
            p.error("`rtb objects import SRC --out DIR` requires both SRC and --out DIR")
        res = import_object(a.source, a.out, name=a.name, mass_kg=a.mass, target_height_m=a.height)
        payload = {
            "name": res.name,
            "package_dir": str(res.package_dir),
            "size_xyz": list(res.size_xyz),
            "mass_kg": res.mass_kg,
            "affordances": res.affordances,
            "grasp_candidates": res.grasp_candidates,
        }
        if a.json:
            print(json.dumps(payload, indent=2))
        else:
            print(f"imported object {res.name} -> {res.package_dir} (size={res.size_xyz}, grasps={len(res.grasp_candidates)})")
        return Exit.PASSED

    items = default_catalog().list(affordance=a.affordance)
    if a.json:
        print(json.dumps([e.model_dump(mode="json") for e in items], indent=2))
    else:
        for e in items:
            print(f"  {e.id:<22} {e.kind:<16} [{', '.join(e.affordances)}]")
    return Exit.PASSED


def _scene(p: argparse.ArgumentParser, a: argparse.Namespace) -> int:
    import yaml as _yaml

    if a.action == "audit":
        from .author.audit_scene import audit_scene

        rep = audit_scene(
            a.source,
            seed=a.seed,
            robot=a.robot,
            check_camera=not bool(a.no_camera),
        )
        if a.json:
            print(json.dumps(rep, indent=2))
        else:
            status = "PASS" if rep["ok"] else "FAIL"
            print(f"[{status}] scene audit {rep['case']} (robot={rep['robot']}, errors={len(rep['errors'])}, warnings={len(rep['warnings'])})")
            for e in rep["errors"]:
                print(f"  ERROR: {e}")
            for w in rep["warnings"]:
                print(f"  WARN:  {w}")
            for info in rep["info"]:
                print(f"  INFO:  {info}")
        return Exit.PASSED if rep["ok"] else Exit.FAILED

    if not a.out:
        p.error(f"`rtb scene {a.action}` requires -o/--out")

    from .places import (
        fit_scene_layout,
        import_desk_photo,
        import_floorplan,
        import_heightmap,
        import_osm_street,
    )

    if a.action == "fit":
        raw = _yaml.safe_load(Path(a.source).read_text(encoding="utf-8"))
        fitted = fit_scene_layout(raw)
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(_yaml.safe_dump(fitted, sort_keys=False), encoding="utf-8")
        print(json.dumps(fitted, indent=2) if a.json else f"fitted {len(fitted)} items -> {out}")
        return Exit.PASSED
    if a.action == "from-desk":
        res = import_desk_photo(a.source, a.out, name=a.name or "desk_sort", robot=a.robot or "so101")
        payload = {k: res[k] for k in ("ok", "warnings", "layout", "mount")}
        payload.update({k: str(res[k]) for k in ("world_yaml", "case_yaml", "bench_yaml")})
        payload.update(items=res["fitted_items"], robot=res["case_dict"]["robot"], success=res["case_dict"].get("success"))
        if a.json:
            print(json.dumps(payload, indent=2))
        else:
            print(f"desk draft -> {res['case_yaml']}\nbench -> {res['bench_yaml']}\nmount -> {res['mount']}")
            print(*res["warnings"], sep="\n")
        return Exit.PASSED if res["ok"] else Exit.NO_VERDICT
    if a.action == "from-osm":
        out, pl = import_osm_street(a.source, a.out, name=a.name or "osm_street")
        payload = {"world_yaml": str(out), "roads": len(pl.roads), "buildings": len(pl.props)}
        print(json.dumps(payload, indent=2) if a.json else f"imported OSM street -> {out} ({len(pl.roads)} roads)")
        return Exit.PASSED
    if a.action == "from-floorplan":
        out, pl = import_floorplan(a.source, a.out, name=a.name or "floorplan_world")
        payload = {"world_yaml": str(out), "rooms": len(pl.rooms), "props": len(pl.props)}
        print(json.dumps(payload, indent=2) if a.json else f"imported floorplan -> {out}")
        return Exit.PASSED
    out, pl = import_heightmap(a.source, a.out, name=a.name or "terrain_world")
    payload = {"world_yaml": str(out), "heightfields": len(pl.heightfields)}
    print(json.dumps(payload, indent=2) if a.json else f"imported heightmap -> {out}")
    return Exit.PASSED


def _worldmodel(p: argparse.ArgumentParser, a: argparse.Namespace) -> int:
    from .bench.worldmodel import evaluate_world_model, render_world_model_report

    ivs = [x.strip() for x in a.interventions.split(",") if x.strip()]
    rep = evaluate_world_model(
        a.case,
        predictor=a.predictor,
        robot=a.robot,
        seed=a.seed,
        horizon_s=a.horizon_s,
        interventions=ivs,
        visual=bool(a.visual),
        camera_view=a.camera_view,
        out_json=a.out,
    )
    print(json.dumps(rep, indent=2) if a.json else render_world_model_report(rep))
    return Exit.PASSED


def _dataset(p: argparse.ArgumentParser, a: argparse.Namespace) -> int:
    from .integrations.lerobot import export_lerobot_dataset

    res = export_lerobot_dataset(
        a.sources,
        a.out,
        repo_id=a.repo_id,
        fps=a.fps,
        success_only=a.success_only,
        copy_images=a.copy_images,
    )
    if a.json:
        print(json.dumps(res, indent=2))
    else:
        print(f"exported LeRobot v2.1 dataset -> {res['out_dir']} ({res['episodes']} episodes, {res['frames']} frames, {res['format']})")
    return Exit.PASSED


def _suite(p: argparse.ArgumentParser, a: argparse.Namespace) -> int:
    from .bench.suites import audit_suite, list_suites, prefetch_suite, render_suite_info, suite_info

    if a.action == "list":
        rows = list_suites()
        if a.json:
            print(json.dumps(rows, indent=2))
        else:
            for r in rows:
                print(f"  {r['name']:<22s} {r['tasks']:>2d} tasks  {r['description']}")
        return Exit.PASSED
    if a.action == "info":
        info = suite_info(a.name)
        print(json.dumps(info, indent=2) if a.json else render_suite_info(info))
        return Exit.PASSED
    if a.action == "prefetch":
        res = prefetch_suite(a.name)
        if a.json:
            print(json.dumps(res, indent=2))
        else:
            print(f"prefetched {len(res['menagerie_models'])} Menagerie models for {res['suite']} in {res['wall_s']}s: {', '.join(res['menagerie_models'])}")
        return Exit.PASSED
    rep = audit_suite(a.name, check_cameras=not a.no_cameras)
    if a.json:
        print(json.dumps(rep, indent=2))
    else:
        print(f"RTB Suite Audit ({rep['suite']}): {rep['passed']}/{rep['total']} passed in {rep['wall_s']}s")
        for r in rep["results"]:
            mark = "PASS" if r["ok"] else "FAIL"
            extra = f"inaction={r.get('inaction_score', '?')} ms={r.get('milestones', '?')} cam_std={r.get('camera_std', '-')}"
            print(f"  [{mark}] {r['id']:<38s} {extra}" + (f"  ERRORS={r['errors']}" if r["errors"] else ""))
    return Exit.PASSED if rep["all_passed"] else Exit.FAILED


def _media(p: argparse.ArgumentParser, a: argparse.Namespace) -> int:
    from .author.multimodal import inspect_media

    src = a.sources[0] if len(a.sources) == 1 else list(a.sources)
    res = inspect_media(src, out_dir=a.out, max_frames=a.frames)
    if a.json:
        print(json.dumps(res, indent=2))
    elif res["kind"] == "media_batch":
        print(f"media batch ({res['count']} files, {res['lighting_cue']})")
        if res.get("storyboard_png"):
            print(f"  storyboard: {res['storyboard_png']}")
        print(f"  suggested materials: {', '.join(res['suggested_materials'])}")
    elif res["kind"] == "video":
        print(f"video {res['path']} ({res['width']}x{res['height']}, {res['duration_s']}s @ {res['fps']}fps)")
        print(f"  storyboard: {res['storyboard_png']} ({len(res['frames'])} keyframes)")
        print(f"  suggested materials: {', '.join(res['suggested_materials'])}")
    else:
        print(f"image {res['path']} ({res['width']}x{res['height']}, {res['lighting_cue']})")
        print(f"  suggested materials: {', '.join(res['suggested_materials'])}")
    return Exit.PASSED


def _assets(p: argparse.ArgumentParser, a: argparse.Namespace) -> int:
    from .places.assets import (
        fetch_polyhaven_asset,
        list_local_hdris,
        list_local_models,
        search_local_assets,
        search_online_polyhaven,
    )
    from .places.pbr_materials import LIGHTING_PRESETS, list_material_presets

    if a.action == "fetch":
        if not a.query:
            raise Refused("rtb assets fetch requires a Poly Haven asset ID (e.g. `rtb assets fetch dining_chair_02`)")
        kind = "models" if a.kind == "all" else a.kind
        res = fetch_polyhaven_asset(a.query, kind=kind, res=a.res)
        print(json.dumps(res, indent=2) if a.json else f"fetched {res['kind']}/{res['id']} ({res['res']}, {res['bytes']/1e6:.1f} MB)")
        return Exit.PASSED

    if a.action == "search":
        res = search_local_assets(a.query, kind=a.kind, limit=a.limit)
        if a.online:
            online_kind = "models" if a.kind == "all" else a.kind
            res["online"] = search_online_polyhaven(a.query, kind=online_kind, limit=a.limit)
        if a.json:
            print(json.dumps(res, indent=2))
            return Exit.PASSED
        if res.get("models"):
            print("3D Models (local cached/catalog):")
            for m in res["models"]:
                bb = m.get("bbox")
                bb_s = f"{bb[0]:.2f}x{bb[1]:.2f}x{bb[2]:.2f}m" if bb else "?"
                tag = "cached" if m.get("cached") else "catalog"
                print(f"  {m['id']:<30s} [{m['category']:<10s}] {bb_s:<18s} ({tag})")
        if res.get("materials"):
            print("PBR Materials:")
            for m in res["materials"]:
                print(f"  {m['id']:<24s} [{m['category']:<10s}] rough={m['roughness']:.2f} metal={m['metallic']:.2f}")
        if res.get("lighting_presets"):
            print("Lighting Presets:")
            for lp in res["lighting_presets"]:
                print(f"  {lp['id']:<22s} {lp['description']}")
        if res.get("hdris"):
            print("Cached HDRIs:")
            for h in res["hdris"]:
                print(f"  {h['id']:<36s} {h['name']}")
        if res.get("online"):
            print("Online Poly Haven CC0 matches (fetch with `rtb assets fetch <id>`):")
            for om in res["online"]:
                print(f"  {om['id']:<30s} {om['name']} ({om['url']})")
        return Exit.PASSED

    # list
    payload: dict[str, Any] = {}
    if a.kind in ("all", "models"):
        payload["models"] = [{k: v for k, v in m.items() if k != "gltf_path"} for m in list_local_models()]
    if a.kind in ("all", "materials", "textures"):
        payload["materials"] = list_material_presets()
    if a.kind in ("all", "hdris", "lighting"):
        payload["hdris"] = [{k: v for k, v in h.items() if k != "path"} for h in list_local_hdris()]
        payload["lighting_presets"] = {k: {"outdoor": v["outdoor"], "description": v["description"]} for k, v in LIGHTING_PRESETS.items()}
    if a.json:
        print(json.dumps(payload, indent=2))
        return Exit.PASSED
    if "models" in payload:
        cached_n = sum(1 for m in payload["models"] if m.get("cached"))
        print(f"3D Models ({cached_n} cached / {len(payload['models'])} total):")
        for m in payload["models"]:
            bb = m.get("bbox")
            bb_s = f"{bb[0]:.2f}x{bb[1]:.2f}x{bb[2]:.2f}m" if bb else "?"
            print(f"  {m['id']:<30s} [{m['category']:<10s}] {bb_s:<18s} {'cached' if m.get('cached') else 'uncached'}")
    if "materials" in payload:
        print(f"\nPBR Material Presets ({len(payload['materials'])}): " + ", ".join(sorted(payload["materials"])))
    if "lighting_presets" in payload:
        print("\nLighting Presets: " + ", ".join(payload["lighting_presets"]))
    if "hdris" in payload:
        print("Cached HDRIs: " + (", ".join(h["id"] for h in payload["hdris"]) or "(none)"))
    return Exit.PASSED


def _mcp(p: argparse.ArgumentParser, a: argparse.Namespace) -> int:
    from .mcp.server import serve_stdio

    return serve_stdio()


COMMAND = {"setup": _setup, "doctor": _doctor, "check": _check, "up": _up, "run": _run, "tournament": _tournament,
           "join": _join, "watch": _watch, "autopsy": _autopsy, "fork": _fork, "studio": _studio, "video": _video,
           "card": _card, "stress": _stress, "worldmodel": _worldmodel, "sweep": _sweep, "fidelity": _fidelity,
           "dataset": _dataset, "create": _create, "diff": _diff, "robots": _robots, "worlds": _worlds,
           "tasks": _tasks, "suite": _suite, "schema": _schema, "export": _export, "freeze": _freeze,
           "prove": _prove, "see": _see, "objects": _objects, "assets": _assets, "scene": _scene, "media": _media,
           "mcp": _mcp}


if __name__ == "__main__":
    sys.exit(main())
