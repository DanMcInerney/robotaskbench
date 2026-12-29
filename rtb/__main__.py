"""The command line: `rtb`, or `python -m rtb`. `rtb --help` lists the commands and `rtb COMMAND --help` says more."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

if __name__ == "__main__" and not __package__:  # run as a script, from the root
    _here = Path(__file__).resolve().parent
    sys.path[:] = [_p for _p in sys.path if Path(_p or ".").resolve() != _here]  # its mujoco/ would shadow MuJoCo
    sys.path.insert(0, str(_here.parent))
    from rtb.__main__ import main

    sys.exit(main())

from .commands import JSON, Commands, arg, either, said  # noqa: E402
from .exits import Exit, Refused, guarded, want_json  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    # What native renderers write to fd 1, even at exit, must not land in the JSON, so they get stderr.
    if argv is None and want_json(argv) and sys.stdout is sys.__stdout__ and sys.stdout.fileno() == 1:
        sys.stdout.flush()
        sys.stdout = os.fdopen(os.dup(1), "w", encoding=sys.stdout.encoding)
        os.dup2(2, 1)
    return guarded(_main, argv)


def _main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    return dev(argv[1:]) if argv[:1] == ["dev"] else command.run(argv)


command = Commands("rtb", "RoboTaskBench: robot tasks in moving 3D worlds, each robot by its product's own\n"
                          "interface. A bench file says which; `rtb run FILE` plays them and reports;\n"
                          "`rtb doctor` says whether this machine can; `rtb COMMAND --help` says more.")

FILE = arg("file", help="a bench file, a suite's name (`standard-smoke`), or one mission: its file, its id or a "
                        "chain's text")
TIMING = either(
    arg("--time-scale", type=float, metavar="FACTOR",
        help="multiply each assignment or shared match budget, leaving judging windows unchanged"),
    arg("--limit-s", type=float, metavar="SECONDS",
        help="override each assignment's seconds, shared by all sides in a match or team (default: benchmark or case "
             "limits)"))
MISSION = (arg("--robot", metavar="ROBOT", help="one mission's robot, in place of its own"),
           arg("--seed", type=int, help="one mission's seed (default 0)"))


def _asked(a) -> dict:
    """`TIMING` and `MISSION`, as given."""
    return dict(limit_s=a.limit_s, time_scale=a.time_scale, robot=a.robot, seed=a.seed)


command.section = "Start here"


@command("setup", "get what trials need on this machine: fetched where RTB_REGISTRY and RTB_ARTIFACTS say, built here "
                  "otherwise; resumable, and quick when it's all there",
         arg("--robot", action="append", metavar="ROBOT",
             help="only what this robot's trials need (it repeats); every robot's by default"),
         arg("--build", action="store_true",
             help="build here whatever can't be fetched: for someone who changes firmware or the images"),
         arg("--publish", metavar="DIR", type=Path,
             help="pack this machine's firmware builds and QEMU into DIR, push the images' bases to RTB_REGISTRY when "
                  "it is set, and write their pins into rtb/install/published.json"),
         arg("--prune", action="store_true",
             help="remove the images of checkouts that are gone and the bases no image stands on, and stop"))
def setup(a) -> int:
    from .install import images, setup

    if sum(map(bool, (a.prune, a.publish, a.robot or a.build))) > 1:
        a.error("--prune, --publish DIR, and setting up (--robot, --build) are each done alone")
    if a.prune:
        print("\n".join(images.prune()) or "nothing to remove")
        return Exit.PASSED
    return setup.publish(a.publish) if a.publish else setup.run_setup(robots=a.robot, build=a.build)


@command("doctor", "whether this machine is ready, and how many trials of each robot it holds now: pass, warn or fail "
                   "per line; it changes nothing of yours, and starts this machine's keeper to count the trials",
         arg("--robot", action="append", metavar="ROBOT",
             help="judge only what this robot's trials need (it repeats); every robot's by default"),
         arg("--timing", action="store_true",
             help="also run each robot on the real clock, a few minutes: whether this machine holds its limits"),
         arg("--profile", action="store_true",
             help="measure each robot's trials on this machine first, with a solver that does nothing: one, then "
                  "twice as many at once each round, until the keeper has no room for more or a trial is void "
                  "(minutes a robot); the counts below it are then from what it measured"))
def doctor(a) -> int:
    from .install.doctor import run_doctor

    profile = None
    if a.profile:
        from .bench.profiling import profile
    return run_doctor(timing=a.timing, robots=a.robot, profile=profile)


@command("check", "whether a bench file is sound, without running it: exit 0 for a sound file; --play has the house do "
                  "every trial of it: exit 0 when it did, 1 when it didn't, 2 when a trial could not be judged",
         FILE,
         either(arg("--require-runnable", action="store_true",
                    help="exit 2 for any N/A or unsupported standard-worker trial (static check only)"),
                arg("--play", action="store_true", help="have the house play every trial of it, as `rtb run` would")),
         arg("--out", metavar="DIR", help="--play's run folder, new or empty (default: under runs/run/)"),
         TIMING, *MISSION, JSON)
def check(a) -> int:
    from .bench.check import check

    if a.out and not a.play:
        a.error("--out is --play's: a check that plays nothing has no run folder")
    checked = check(a.file, play=a.play, out=a.out, **_asked(a))
    code, message = checked.code, checked.said()
    if a.require_runnable and (blocked := [t.id for t in checked.trials if t.worker_limitation or t.na]):
        code = int(Exit.NO_VERDICT)
        message += f"\n{len(blocked)} trials cannot run on the standard worker: " + ", ".join(blocked)
    said(a, {"ok": code == Exit.PASSED, "code": code, "name": checked.bench.name, "hash": checked.bench.hash,
             "trials": [t.said() for t in checked.trials], "message": message}, message)
    return code


@command("run", "play every trial of a bench file, as many at once as this machine holds, and print its report: exit 0 "
                "when the pass mark was met, 1 when it wasn't, 2 with no verdict",
         FILE,
         arg("--solver", metavar="SOLVER",
             help="the solver in place of the file's: `claude-code`, `codex`, a local path with `--dev`, a Docker "
                  "image name (its command is its CMD), or `house[:LEVEL]`"),
         arg("--dev", action="store_true",
             help="live bind-mount --solver PATH read-only into /opt/solver without building a Docker image (marks the "
                  "run unsealed)"),
         arg("--secret", action="append", default=[], metavar="NAME",
             help="an environment variable of yours that --solver's box is given, by its name alone (it repeats); "
                  "naming one is the consent to spend with it"),
         arg("--login", action="append", default=[], metavar="NAME",
             help="an agent's login on this machine that --solver's box is lent for its run: codex, claude-code or "
                  "antigravity (it repeats; rtb/box/login.py). Naming one is the consent to spend its plan"),
         arg("--out", metavar="DIR", help="the run's folder, new or empty (default: under runs/run/)"),
         arg("--stop-on-void", action="store_true",
             help="stop the run on the first infrastructure void, before retrying any trial"),
         arg("--resume", action="store_true",
             help="resume an interrupted or quota-paused run folder (`--out DIR` or positional DIR)"),
         arg("--junit", metavar="FILE", help="also write a JUnit report there, a trial a test case"),
         arg("--no-tui", action="store_true",
             help="disable the live terminal progress dashboard and print plain status lines on stderr"),
         arg("--clock", default="real", choices=("real", "step_locked"),
             help="clock mode: `real` (default sealed real-clock) or `step_locked` (zero-Docker local dev/RL)"),
         arg("--camera", action="store_true",
             help="in `--clock step_locked`, the robots' own cameras draw, each picture that is due waited for"),
         TIMING, *MISSION, JSON)
def run(a) -> int:
    from .bench import report as R
    from .bench.run import run
    from .box import presets

    if a.clock == "step_locked":
        return _step_locked(a)
    if a.camera:
        a.error("--camera is for `--clock step_locked`: a run on the real clock records what each robot's own cameras "
                "see")
    solver = a.solver
    if a.secret or a.login or a.dev:
        if solver is None or solver.partition(":")[0] == "house":
            a.error("--dev, --secret and --login are for the box of a --solver that is no house's: a file's own solver "
                    "names its secrets and logins in the file")
        preset = a.dev or solver in presets.PRESET_NAMES or presets.is_local_path(solver)
        solver = {"preset" if preset else "image": solver, "secrets": a.secret, "logins": a.login,
                  **({"dev": True} if a.dev else {})}
    the_run = run(a.file, solver=solver, dev=a.dev, out=a.out, tui=False if a.no_tui else None,
                  resume=a.resume, stop_on_void=a.stop_on_void, **_asked(a))
    report = the_run.report()
    said(a, report, R.markdown(report))
    if a.junit:
        Path(a.junit).write_text(R.junit(report), encoding="utf-8")
    print(f"results: {the_run.folder}" + (f"; JUnit: {a.junit}" if a.junit else ""),
          file=sys.stderr if a.json else sys.stdout)
    return the_run.code


def _step_locked(a) -> int:
    from .bench.bench import load, only_case
    from .core.case_arg import resolve_case
    from .trial.step_locked import run_step_locked, verdict

    bench = load(a.file)
    arg, robot, seed = only_case(bench)
    case = resolve_case(arg, robot=a.robot or robot)
    asks = bench.conditions if a.limit_s is None and a.time_scale is None else a
    timing = {"limit_s": asks.limit_s, "time_scale": asks.time_scale}
    if not a.json:  # else stderr is for a refusal's JSON
        limit = case.with_limit(timing["limit_s"], time_scale=timing["time_scale"]).limit_s
        print(f"rtb run: {case.id} in quick mode, up to {limit:g} s of it, played by "
              + (a.solver or "RTB's own script `auto`, which knows where everything is"), file=sys.stderr, flush=True)
    result = run_step_locked(case, seed=seed if a.seed is None else a.seed, solver=a.solver, out_dir=a.out,
                             camera=a.camera, **timing)
    code, line = verdict(result)
    said(a, result, line)
    return code


command.section = "Trials"


@command("up", "bring one trial of a bench file up as a test bed for a tool of your own: a robot on its own network, "
               "no solver; exit 0 once it ran, 2 for a void one",
         FILE,
         arg("--trial", default="0", metavar="N|ID",
             help="which of its trials, by its place from 0 as `rtb check` lists them, or by its id (default 0)"),
         arg("--no-internet", action="store_true",
             help="the tool's container reaches the robot and nothing else (by default it has the internet through a "
                  "proxy that refuses private addresses)"),
         arg("--reach", action="append", default=[], metavar="ADDRESS:PORT",
             help="an address the tool's container may also reach, host:PORT for this machine (it repeats)"),
         arg("--out", metavar="DIR", help="the trial's folder (default: under runs/)"),
         TIMING, *MISSION)
def up(a) -> int:
    from .bench.up import command

    return command(a.file, trial=a.trial, internet=not a.no_internet, reach=a.reach, out=a.out, **_asked(a))


@command("watch", "write TRIAL.html beside a trial's folder: the trial seen from outside, opened from a double-click; "
                  "exit 2 for a folder that lacks what it's made from",
         arg("trial", help="a trial's folder: its trial.json, result and world/"),
         arg("--eyes", action="store_true",
             help="first draw each robot's own camera's view from the record, for a trial that kept no pictures (its "
                  "cameras off), into TRIAL.eyes beside it: needs the GPU (rtb/record/pictures.py)"))
def watch(a) -> int:
    from .core.paths import trial_folder
    from .record.pictures import draw, undrawn_note
    from .record.watch import write_watch

    folder = trial_folder(a.trial)
    if a.eyes:
        drew = ", ".join(f"{robot}'s camera, {n} pictures" for robot, n in draw(folder).items())
        print(f"drawn afterwards: {drew}", file=sys.stderr)
    out = write_watch(folder)
    print(f"{out} ({out.stat().st_size / 1e6:.2f} MB)")
    if note := undrawn_note(folder):
        print(note, file=sys.stderr)
    return Exit.PASSED


@command("autopsy", "say why a trial ended as it did: each step met or missed, the checks not met, and what happened",
         arg("trial", help="trial folder to diagnose"),
         arg("--filmstrip", metavar="OUT.png", help="also draw a few frames of the run under its verdict, as a PNG"),
         JSON)
def autopsy(a) -> int:
    from .record.autopsy import autopsy, render_autopsy

    found = autopsy(a.trial, filmstrip_png=a.filmstrip)
    return said(a, found, render_autopsy(found))


@command("fork", "play a trial again from a moment of it, with the same solver or another",
         arg("target", metavar="TRIAL@SECONDS", help="a trial's folder and the moment"),
         arg("--solver", default="auto", help="who takes over: `auto`, `house`, `still` or `policy://HOST:PORT`"),
         arg("--out", metavar="DIR", help="the new trial's folder"),
         JSON)
def fork(a) -> int:
    from .record.fork import fork_trial, parse_fork_target

    trial, at_s = parse_fork_target(a.target)
    result = fork_trial(trial, at_s, agent=a.solver, out_dir=a.out)
    return said(a, result, f"forked {trial}@{result['fork_restored_s']:.2f}s -> "
                f"{'PASSED' if result['success'] else 'FAILED'} (sim_time={result['sim_time_s']}s)", result["success"])


@command("studio", "write a finished trial as one web page: its path, its goal's margins and what the solver said",
         arg("trial", type=Path, help="a finished trial's folder"),
         arg("--compare", metavar="TRIAL_B", help="a second trial to draw over it"),
         arg("--html", metavar="OUT.html", help="the page (default: TRIAL.studio.html, beside the folder)"))
def studio(a) -> int:
    from .record.studio import page

    trial = a.trial.resolve()
    out = Path(a.html or f"{trial}.studio.html").resolve()
    out.write_text(page(trial, a.compare), encoding="utf-8")
    print(out)
    return Exit.PASSED


@command("video", "make a video of a trial, with the robot's own camera and the checks beside it",
         arg("trial", help="the trial's folder"),
         arg("-o", "--out", required=True, metavar="OUT.mp4"),
         arg("--view", default="iso", choices=("iso", "overhead", "front", "side"), help="from where (default: iso)"),
         arg("--width", type=int, default=1280, help="in pixels (default 1280)"),
         arg("--height", type=int, default=720, help="in pixels (default 720)"),
         arg("--fps", type=int, default=24, help="pictures a second (default 24)"),
         arg("--bundle", type=Path, help="the .rtb file its case came in, if that has moved since"),
         arg("--storyboard", type=Path, metavar="OUT.png", help="also save six frames of it on one sheet, as a PNG"),
         JSON)
def video(a) -> int:
    from .record.video import VideoOptions, render_trial_video

    made = render_trial_video(a.trial, a.out, VideoOptions(
        width=a.width, height=a.height, fps=a.fps, view=a.view, bundle=a.bundle, storyboard=a.storyboard))
    return said(a, made, f"rendered {made['video']} ({made['frames']} frames, {made['video_s']}s @ {made['fps']}fps)")


@command("sweep", "play one case on many seeds as fast as the CPUs can, the world waiting for each answer, and say how fast",
         arg("case", help="a case's file or id (`h1-go`), or a chain's text (`house@hall/0: go:kitchen`)"),
         arg("--robot", help="in place of the case's own"),
         arg("--solver", default="auto", help="`auto`, `house`, `still` or `policy://HOST:PORT`"),
         either(arg("--seeds", default="0,1,2,3", metavar="N,N", help="these seeds (default: 0,1,2,3)"),
                arg("--count", type=int, metavar="N", help="the first N seeds")),
         arg("--workers", type=int, metavar="N", help="how many at once, or with --tune at most"),
         arg("--camera", action="store_true", help="the robot's own cameras draw"),
         arg("--tune", action="store_true",
             help="find how many at once is fastest, with every result as it is one at a time"),
         TIMING, JSON)
def sweep(a) -> int:
    from .core.case_arg import resolve_case
    from .trial.fast_batch import BatchJob, make_agent_factory, render, run_fast_batch

    case = resolve_case(a.case, robot=a.robot).with_limit(a.limit_s, time_scale=a.time_scale)
    if a.tune and a.solver not in ("auto", "still", "house", "reference"):
        raise Refused("--tune repeats trials and requires a local scripted solver")
    seeds = range(a.count) if a.count is not None else [int(s) for s in a.seeds.split(",") if s.strip()]
    if not seeds:
        raise Refused("provide at least one seed or a positive --count")
    found = run_fast_batch([BatchJob(id=f"{case.id}:s{s}", case=case, seed=s) for s in seeds],
                           make_agent_factory(a.solver), workers=a.workers, backend="process", camera=a.camera,
                           tune=a.tune)
    said(a, found, render(found, case))
    mismatch = found.get("tuning", {}).get("first_mismatch")
    if mismatch is not None:
        print(f"Final sweep differed from the serial reference at {mismatch}.", file=sys.stderr)
    return Exit.NO_VERDICT if found["errors"] or mismatch is not None else Exit.PASSED


@command("diff", "compare two runs, or two trials: how far their scores are apart, how sure that is, and which got worse",
         arg("run_a", help="the one to compare with: its folder"),
         arg("run_b", help="the new one's"),
         JSON)
def diff(a) -> int:
    from .bench.diff import diff_runs, render_diff

    found = diff_runs(a.run_a, a.run_b)
    return said(a, found, render_diff(found))


@command("play", "play trials for another program, which gives them on stdin and hears of them on stdout, a JSON object "
                 "a line: when each fits this machine, when a model's provider refuses it, and its record "
                 "(rtb/bench/playing.py has the words)")
def play(a) -> int:
    from .bench.playing import serve

    said = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)  # whatever else is printed is no word of a trial
    return serve(sys.stdin, said)


command.section = "What there is"


@command("robots", "what each robot can do in each world, block by block: proven (a chain draws it), untried, cannot "
                   "(and why) or nothing to name",
         arg("robots", nargs="*", metavar="ROBOT", help="these robots (default: every one)"),
         arg("--robot", action="append", default=[], metavar="ROBOT",
             help="this robot, as if named without the option"),
         arg("--world", action="append", help="this world (it repeats; default: every one)"),
         arg("--why", action="store_true", help="under each robot, what each verdict rests on"),
         JSON)
def robots(a) -> int:
    from .core.abilities import every_robot, render, table
    from .robots import is_imported_robot

    known, asked = every_robot(), list(dict.fromkeys(a.robots + a.robot))
    if unknown := [r for r in asked if r not in known and not is_imported_robot(r)]:
        raise Refused(f"no robot {', '.join(unknown)}; the robots: {', '.join(known)}", code="unknown_robot",
                      choices=known)
    tables = table(a.world, asked or None, sealed=True)  # as a trial plays it: each on its product's own link
    return said(a, {w: {r: {b: {"verdict": x.verdict, "why": x.why} for b, x in row.items()} for r, row in rows.items()}
                    for w, rows in tables.items()}, render(tables, why=a.why))


@command("robots import", "make a robot of yours one of RTB's, from its model",
         arg("source", help="a URDF or MJCF file, `menagerie:NAME` or `template:NAME`"),
         arg("-o", "--out", metavar="DIR", help="its folder (default: SOURCE's name and `_pkg`)"),
         arg("--locomotion", help="how it moves, in place of what its model suggests"),
         JSON)
def robots_import(a) -> int:
    from .robots.importer import import_robot
    from .robots.traits import traits_for

    folder = import_robot(a.source, a.out or f"{Path(a.source).stem}_pkg", locomotion=a.locomotion)
    robot = traits_for(folder)
    return said(a, {"ok": True, "package": str(folder), "robot": robot.name, "locomotion": robot.locomotion.kind,
                    "bridge": robot.bridge, "capabilities": sorted(robot.capabilities())},
                f"imported {robot.name} ({robot.locomotion.kind}/{robot.bridge}) -> {folder}")


@command("robots doctor", "whether an imported robot is sound: exit 0 when it is, 1 when it isn't",
         arg("package", help="its folder"),
         arg("-o", "--out", metavar="PROOF.json", help="write what was found there"),
         JSON)
def robots_doctor(a) -> int:
    from .author.doctor import doctor

    return _proof(a, doctor(a.package, out=a.out))


def _proof(a, proof) -> int:
    lines = [f"{'PASSED' if proof.passed else 'FAILED'} {proof.target_id} [proven_by={proof.proven_by}]"]
    lines += [f"  [{'ok' if gate.passed else 'FAIL'}] {name}: {gate.detail}" for name, gate in proof.gates.items()]
    return said(a, proof.model_dump(mode="json"), "\n".join(lines), proof.passed)


@command("robots match", "the robots that fit these words",
         arg("words", nargs="*", help="what it is or can do"),
         JSON)
def robots_match(a) -> int:
    from .author.match import robots_like

    found = robots_like(" ".join(a.words))
    return said(a, found, "\n".join(f"  {r['robot']:<30s} {r['what']}" for r in found))


@command("robots workspace", "whether an arm bolted down here reaches these points: exit 0 when it reaches all, else 1",
         arg("robot"),
         arg("--mount", default="0,0,0.76", metavar="X,Y,Z", help="where it is bolted, in metres (default 0,0,0.76)"),
         arg("--yaw", type=float, default=0.0, metavar="DEG", help="which way it faces (default 0)"),
         arg("--points", type=json.loads, required=True, help='the points in the world, \'{"cup": [X,Y,Z]}\''),
         JSON)
def robots_workspace(a) -> int:
    from .author.reach import reach

    found = reach(a.robot, _numbers(a.mount), a.yaw, a.points)
    return said(a, found, "\n".join(
        f"  {name}: " + (f"at headings {got['headings_deg']}" if got["reachable"] else "OUT OF REACH")
        for name, got in found["points"].items()), found["all_reachable"])


def _numbers(text: str) -> tuple[float, ...]:
    return tuple(float(number) for number in text.split(","))


@command("worlds", "each world's start spots, places, things and stations: what a chain's text names",
         arg("world", nargs="*", help="these worlds (default: every one a task can name)"),
         JSON)
def worlds(a) -> int:
    from .core.catalog import render_worlds, worlds

    found = worlds(a.world)
    return said(a, [world.said() for world in found], render_worlds(found))


@command("tasks", "the listed cases by id, each with its sentences and its robots; --draw N: fair chains drawn from "
                  "the worlds' vocabularies, a chain's text a line, the same for the same seed",
         arg("--robot", action="append",
             help="those this robot is scored on, or --draw's chains fair for it (it repeats: for each)"),
         arg("--world", action="append", help="those in this world (it repeats)"),
         arg("--tasks", metavar="N|MIN-MAX",
             help="those that give so many tasks one after another (2, or 2-3); --draw's default 1-4"),
         arg("--draw", type=int, metavar="N", help="draw N fair chains instead, each a trial nobody has seen"),
         arg("--seed", type=int, help="--draw's seed: the same seed, the same chains (default 0)"),
         arg("--blocks", metavar="BLOCK,BLOCK", help="--draw's: tasks of these blocks alone"),
         JSON)
def tasks(a) -> int:
    from .core import catalog
    from .core.chains import TASKS, sample
    from .core.compose import chain_id

    if a.draw is not None:
        chains = sample(a.draw, seed=a.seed or 0, worlds=a.world, robots=a.robot, tasks=a.tasks or TASKS,
                        blocks=[b.strip() for b in a.blocks.split(",")] if a.blocks else None, sealed=True)
        return said(a, [{"id": chain_id(chain), "chain": chain} for chain in chains], "\n".join(chains))
    if a.seed is not None or a.blocks:
        a.error("--seed and --blocks are --draw's: give them with --draw N")
    found = catalog.cases(a.robot, tasks=a.tasks, worlds=a.world)
    return said(a, [asdict(case) for case in found], catalog.render(found))


@command("tasks add", "prove a case of yours and put it with RTB's own, for every command to name by its id",
         arg("case", help="its file"),
         JSON)
def tasks_add(a) -> int:
    from .author.add import add_task

    added = add_task(a.case)
    return said(a, added, f"{added['id']} is {added['case']}" if added["ok"] else
                f"{added['id']} is not added: {added['error']}", added["ok"])


SUITE = arg("name", nargs="?", default="standard", help="a suite's or a subset's name (default: standard)")


@command("suite list", "the shipped suites", JSON)
def suite_list(a) -> int:
    from .bench.suites import list_suites

    found = list_suites()
    return said(a, found, "\n".join(f"  {r['name']:<22s} {r['tasks']:>2d} tasks  {r['description']}" for r in found))


@command("suite info", "a suite's tasks", SUITE, JSON)
def suite_info(a) -> int:
    from .bench.suites import render_suite_info, suite_info

    found = suite_info(a.name)
    return said(a, found, render_suite_info(found))


@command("suite audit", "whether each task of a suite is sound, in MuJoCo: exit 0 when all are, else 1", SUITE, JSON)
def suite_audit(a) -> int:
    from .bench.suites import audit_suite, render_audit

    found = audit_suite(a.name)
    return said(a, found, render_audit(found), found["all_passed"])


@command("suite prefetch", "download the models of a suite's robots", SUITE, JSON)
def suite_prefetch(a) -> int:
    from .bench.suites import prefetch_suite

    got = prefetch_suite(a.name)
    models = got["menagerie_models"]
    return said(a, got, f"prefetched {len(models)} Menagerie models for {got['suite']} in {got['wall_s']}s: "
                        f"{', '.join(models)}")


@command("schema", "print the JSON Schema for a manifest kind (case, bench, station, solver, robot, object, mover, "
                   "place, proof), or list the kinds",
         arg("kind", nargs="?", help="the kind (default: list them)"),
         JSON)
def schema(a) -> int:
    from .author.schemas import kinds, schema_of

    if a.kind is None:
        return said(a, {"kinds": list(kinds())}, "\n".join(kinds()))
    print(json.dumps(schema_of(a.kind), indent=2))
    return Exit.PASSED


@command("export", "pack a bench or case file and every file of yours that it names into one, for `rtb run` elsewhere",
         arg("bench", help="the bench or case file"),
         arg("-o", "--out", required=True, metavar="OUT.rtb"),
         JSON)
def export(a) -> int:
    from .share import export_bundle

    made = export_bundle(a.bench, a.out)
    return said(a, made, f"exported {made['bundle']} ({made['size_bytes']} bytes, sha256={made['sha256'][:16]})")


@command("prove", "show that a task can be done, and that it earns nothing undone: exit 0 when both hold, else 1",
         arg("source", help="a case's file or id, or a chain's text"),
         arg("--robot", help="in place of the case's own"),
         arg("--seeds", metavar="N,N", help="these seeds (default: all its dev seeds)"),
         arg("--soundness-only", action="store_true",
             help="only that it earns nothing undone: by doing nothing, by moving at random, by claiming"),
         arg("-o", "--out", metavar="PROOF.json", help="write the proof there"),
         JSON)
def prove(a) -> int:
    from .author.prove import prove

    seeds = [int(s) for s in a.seeds.split(",") if s.strip()] if a.seeds else None
    return _proof(a, prove(a.source, robot=a.robot, seeds=seeds, out_path=a.out,
                           require_reference=not a.soundness_only))


@command("see", "draw a picture of a world or a case, from above or as the robot sees it",
         arg("source", help="a world's name, a case's file or a chain's text"),
         arg("-o", "--out", required=True, metavar="OUT.png"),
         arg("--seed", type=int, default=0, help="the world's seed (default 0)"),
         arg("--robot", help="in place of the case's own"),
         arg("--view", default="overhead", choices=("overhead", "camera", "iso", "front", "side", "sheet"),
             help="from where: `camera` is the robot's own, `sheet` four views on one picture (default: overhead)"),
         arg("--width", type=int, default=640, help="in pixels (default 640)"),
         arg("--height", type=int, default=480, help="in pixels (default 480)"),
         arg("--azimuth", type=float, metavar="DEG", help="a view of your own: the way it looks"),
         arg("--elevation", type=float, metavar="DEG", help="how far up it looks (negative: down)"),
         arg("--distance", type=float, metavar="M", help="how far it is from what it looks at"),
         arg("--lookat", metavar="X,Y,Z", help="what the camera looks at, in metres"),
         arg("--pose", metavar="X,Y[,Z],YAW_DEG", help="put a mobile or flying robot there before rendering"),
         arg("--entity", help="which robot of several --pose and --view camera are for"),
         arg("--camera", help="which of a robot's cameras --view camera is (front, wrist, ...)"),
         arg("--eval-checks", action="store_true",
             help="evaluate live Referee checks, leaf margins & in_view rays at the rendered state"),
         JSON)
def see(a) -> int:
    from .author.see import see

    lookat, pose = (_numbers(text) if text else None for text in (a.lookat, a.pose))
    if lookat and len(lookat) != 3:
        a.error("--lookat must be three comma-separated numbers `x,y,z`")
    made = see(a.source, out_png=a.out, seed=a.seed, robot=a.robot, view=a.view, width=a.width, height=a.height,
               azimuth=a.azimuth, elevation=a.elevation, distance=a.distance, lookat=lookat, pose=pose, entity=a.entity,
               camera=a.camera, eval_checks=a.eval_checks)
    text = f"rendered {made['path']} ({made['width']}x{made['height']}, {made['view']})"
    if checks := made.get("checks"):
        held = [leaf["satisfied"] for leaf in checks["leaves"].values()]
        text += f" | checks {sum(held)}/{len(held)} basis_holding={checks['basis_holding']}"
    return said(a, made, text)


@command("scene "
         "audit", "audit a case before any trial: overlaps, reach, sight lines and ways through, in seconds: exit 0 "
                        "when nothing is in the way, else 1",
         arg("source", metavar="CASE", help="the case's file"),
         arg("--robot", help="a robot in place of the case's own"),
         arg("--seed", type=int, default=0, help="the world's seed (default 0)"),
         JSON)
def scene_audit(a) -> int:
    from .author.audit import audit_scene, render

    found = audit_scene(a.source, seed=a.seed, robot=a.robot)
    return said(a, found, render(found), found["ok"])


@command("media "
         "inspect", "look at photos and videos to build a world from: one labelled sheet, each video's frames, the "
                          "colours",
         arg("sources", nargs="+",
             help="one or more photos (.png/.jpg/.webp), videos (.mp4/.mov/.webm/.gif), or a directory of media"),
         arg("-o", "--out", default="media", metavar="DIR",
             help="where the sheet and the videos' frames go (default ./media)"),
         JSON)
def media_inspect(a) -> int:
    from .author.media import inspect_media

    found = inspect_media(a.sources, a.out)
    return said(a, found, f"{len(found['files'])} looked at: {found['sheet']}")


@command("assets search", "find what a world or a task can name: 3D models, materials and lights",
         arg("words", nargs="*", help="words that a name must have"),
         arg("--online", action="store_true", help="search Poly Haven's 3D models, all CC0, in place of what is here"),
         JSON)
def assets_search(a) -> int:
    from .places.assets import search

    found = search(" ".join(a.words), online=a.online)
    return said(a, found, "\n".join("\n".join([f"{kind}:", *(f"  {name:<34} {what}" for name, what in rows.items())])
                                    for kind, rows in found.items() if rows))


@command("assets fetch", "fetch a 3D model from Poly Haven",
         arg("name", help="its name there, as `rtb assets search --online` gives it"),
         JSON)
def assets_fetch(a) -> int:
    from .places.catalog import fetch_one

    got = fetch_one("models", a.name, "1k")
    return said(a, got, f"{got['kind']}/{got['id']} at {got['res']}: {got['bytes'] / 1e6:.1f} MB")


command.section = "Maintaining RTB"


@command("dev", "the suite, baselines and gates, the worlds' builder, replays, and the checks against real robots' "
                "recordings: `rtb dev --help` lists them")
def dev(argv: list[str]) -> int:
    from .dev import command

    return command.run(argv)


if __name__ == "__main__":
    sys.exit(main())
