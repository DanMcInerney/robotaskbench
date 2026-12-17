"""The world lane: what runs only in the world image (docker/world.Dockerfile), run there from any host.

A kit whose robot runs only in the world image says why it cannot run anywhere else (its `Kit.unavailable()`): a
robot on the real-time host, whose makers' programs run in a robot's container beside
the world's. This lane runs such a robot's episodes for every command that needs one, each in a fresh world container
with no network (`--network none`), built from this checkout first (`image`), in three layers:
- **A container** (`run`): a command in a world container, or for a robot on the real-time host in the world of its
  `Stack` (rtb/trial/stack.py), with the robot's container beside it. The stacks start as the machine's keeper has room
  for their trials (rtb/keeper/). One container, one episode: the launcher meets one world's host. A
  robot that doesn't boot, which its world tells in the run's folder (rtb/core/ending.py), is tried once more with new
  containers, as the seal does (boots.py), the first try's files kept in the run's folder (`boot-1`). A match of two of
  such a kit runs in a match's stack: one world and both sides' robots' containers, one trial (rtb/trial/stack.py's
  `Stack` of `robots` a and b).
- **A call** (`call`): one function, called in a container of its own with JSON arguments. What it came to is
  `Returned`, with what the function returned, or `Voided`, with the voids it raised (`RunVoid`): the container's entry
  writes one of the two (`main`) and the host reads it (`take_called`), and nothing else knows how it is written. A call
  that came to neither (a crash, a boot that failed twice, no room) raises. The function may be any module's, of rtb/ or
  tests/. An operator's stop of the thread's run (rtb/core/stopping.py) ends a stack's wait for room, and kills the
  world of one that runs: its stack is removed, and `Stopped` is raised.
- **Runs that count** (`counted`): a call for each run, all asked for at once, a void one run again as soon as it ends:
  the episodes of `rtb dev play` and `rtb dev gates` (`episodes`). They are one pool's (rtb/core/runs.py): Ctrl-C, SIGTERM or
  one run's failure ends them all at once, a stack that waits for room or a boot and one whose world runs alike, and
  says so. A recording of baselines starts its own as the machine has room (rtb/testing/recording.py), each held to
  the same rule for its tries (`tried`, `all_counted`). `rtb dev play`'s and `rtb dev gates`' matches are played one at a time
  (`in_match_stack`).

A run here, being unsealed, has the kit's relay (`relay: true`, which `kits.wire.relayed` gives every unsealed run's
case). The suite's items about such a robot run here too, in containers that rtb/testing/world_lane.py asks for. This
module imports nothing of rtb/testing, and nor does a run it makes for `rtb dev play`, `rtb dev gates` or `rtb doctor`.

The robot's user stays root in the container, as on the robot, and
what the container writes to a mounted folder is left writable by the host's user (`umask 000`): on a Linux host a
root-owned file there could not be replaced by the user's own runs. A plain container has no CPU set; a stack's are
put on the machine's CPUs by its keeper (rtb/keeper/placing.py).
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import tempfile
import threading
import uuid
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ... import record
from ...core import stopping
from ...core.case_arg import CaseArg
from ...core.runner import RunVoid, until_counted
from ...core.runs import all_of
from ...core.world import REPO
from ...keeper.client import Ask
from .. import docker_cli, machine
from . import BootFailed

PYTHON = "/rtb/.venv/bin/python"  # the image's (docker/world.Dockerfile)
TESTS = "/rtb/tests"
TIMEOUT_S = 3600.0  # one container, at most: a bound for a broken run, not a budget (a Cover episode of the Burger
#                     takes minutes of wall, more on a loaded machine)
TAIL_CHARS = 6000  # of a failed container's output, in its failure here
LAUNCHER_CHARS = 1000  # of a real-time robot's launcher's, after it
CALLED = "called.json"  # in a call's /out: what it came to (a match there writes its own result.json)


class WorldUnavailable(RuntimeError):
    """The world container cannot be run here."""


def unavailable(robot: str) -> str | None:
    """Why `robot` cannot run in this process, or None (a kit with no such reason, a robot that is no kit, or any
    robot in the world image). Asked each time, as it costs a look at a mount: an answer kept from before a test stood
    LeKiwi's body in here (tests/conftest.py's `held_lekiwi`) would send that test to a stack."""
    from ...kits import is_kit, kit_module

    if not is_kit(robot):
        return None
    return kit_module(robot).Kit.unavailable()


_built: set[str] = set()  # the images this process has had built (rtb/install/images.py's names)


def image(robots) -> str:
    """The world image, made from this checkout where it is missing (rtb/install/images.py's `ensure`: a test run's
    workers that ask at once take turns, and those that waited find it made), after the robots' models are fetched into
    assets/cache on this host (the image takes the cache as it is, and its containers have no network). A robot on the
    real-time host runs in its own image beside the world's (`_stack`), made after the world's, which a robot's image
    may be built from (`images.FROM_WORLD`): a run's first item of such a robot may be any of its tests."""
    from ...install import images
    from ...kits.wire import realtime

    wanted = ["world", *dict.fromkeys(d.image for d in map(realtime, sorted(robots)) if d is not None)]
    missing = [name for name in wanted if name not in _built]
    if missing:
        from ...kits import kit_module

        if not docker_cli.docker_ready():
            raise WorldUnavailable(f"{', '.join(sorted(robots))} runs only in the world container "
                                   f"({'; '.join(filter(None, map(unavailable, sorted(robots))))}), and Docker is not "
                                   "running here: start Docker")
        if "world" in missing:
            for robot in sorted(robots):
                fetch = getattr(kit_module(robot), "model_dir", None)
                if fetch is not None:
                    fetch()
        images.ensure(*missing)
        _built.update(missing)
    return images.ref("world")


# ---------------------------------------------------------------- a container


def run(image_: str, args: list[str], scratch: Path, *, tests: bool = True, env: dict | None = None,
        timeout_s: float = TIMEOUT_S, robots: Iterable[str] = (), match: bool = False,
        docker_args: Iterable[str] = ()) -> subprocess.CompletedProcess:
    """`python ARGS` in a fresh world container: no network, the host's tests/ read-only over the image's (with
    `tests`), `scratch` at /out, `env`, and `docker_args`, more of `docker run`'s arguments (a mount, an rtprio limit).
    Text output, not checked. The container has a name of its own (`rtb-lane-<id>`), which is removed in any case
    (`docker rm -f`): a timeout or an interrupt ends only the docker client, and would leave the container running. For
    `robots` with one on the real-time host, the container is its stack's world (`_stack`), a match's stack's with
    `match`; otherwise a plain one."""
    # the container's records name this machine, as this process measured it (rtb/hosts/machine's `RTB_MACHINE`): in
    # there its name is the container's own and Docker can't be asked
    values = {"PYTHONDONTWRITEBYTECODE": "1", **machine.environment(), **(env or {})}
    command = "umask 000 && exec " + shlex.join([PYTHON, *args])
    args_ = [*docker_args, *(["-v", f"{REPO / 'tests'}:{TESTS}:ro"] if tests else []),
             *[a for k, v in values.items() for a in ("-e", f"{k}={v}")]]

    def stack():
        return _stack(robots, command, scratch, args_, match=match)

    if (first := stack()) is not None:
        return _in_stacks(first, stack, scratch, timeout_s)
    name = f"rtb-lane-{uuid.uuid4()}"
    cmd = ["docker", "run", "--rm", "--name", name, "--network", "none", "-v", f"{scratch}:/out", *args_,
           "--entrypoint", "sh", image_, "-c", command]
    try:
        return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                              timeout=timeout_s, env={**os.environ, "MSYS_NO_PATHCONV": "1"})
    finally:
        docker_cli.docker("rm", "-f", name, check=False)  # gone already after a run that ended


def _stack(robots: Iterable[str], command: str, scratch: Path, args: list[str], match: bool = False):
    """For a robot on the real-time host (its wire declares `REALTIME`): `command` as the world of its `Stack`, with the
    robot's own container beside it (rtb/trial/stack.py), or with `match` both sides' robots' containers, which waits for
    room on the machine. None for any other robot; a match of one is an error."""
    from ...core.case import SIDES
    from ...kits.wire import realtime
    from ...trial.stack import Stack

    declared = next(filter(None, map(realtime, sorted(robots))), None)
    if declared is None:
        if match:
            raise ValueError(f"a match's stack is of a robot on the real-time host, and {sorted(robots)} has none")
        return None
    return Stack(declared, scratch, ["-c", command], world_args=args, world_entrypoint="sh",
                 robots=SIDES if match else ("robot",))


def _in_stacks(stack, again, scratch: Path, timeout_s: float) -> subprocess.CompletedProcess:
    """`stack`'s world run to its end (`_in_stack`). A robot that didn't boot, which a world that failed told in
    `scratch` (rtb/core/ending.py's `WorldBootFailed`), is tried once more with new containers (`again` makes them), by
    the seal's rule (boots.py). The first try's files are kept in `scratch`'s `boot-1`; the last try's output is
    the result, booted or not."""
    from ...core.ending import Stopped, WorldBootFailed
    from .boots import boot_tries

    def boot(n: int) -> subprocess.CompletedProcess:
        done = _in_stack(stack if n == 1 else again(), timeout_s)  # its world has stopped
        if done.returncode != 0 and isinstance(Stopped.of(scratch, done.returncode).told, WorldBootFailed):
            raise _NotBooted(done)
        return done

    def tear_down(failed: _NotBooted) -> None:  # the stack's containers went as it ended (`_in_stack`)
        said = failed.done.stdout.strip()
        print(f"the robot didn't boot in the world lane, so it's tried once more with new containers: "
              f"{said.splitlines()[-1][-300:] if said else ''}", file=sys.stderr, flush=True)

    try:
        return boot_tries(scratch, boot, tear_down)
    except _NotBooted as failed:
        return failed.done


class _NotBooted(BootFailed):
    """A world lane's stack whose robot didn't boot (`_in_stacks`), with its world's output."""

    def __init__(self, done: subprocess.CompletedProcess):
        super().__init__("the robot didn't boot")
        self.done = done


def _in_stack(stack, timeout_s: float) -> subprocess.CompletedProcess:
    """The stack's world run to its end: its output, and the end of the robot's launcher's. An operator's stop kills
    the world, and once the stack is gone it is raised (the module's text)."""
    with stack:
        with stopping.current().ending(stack.end_world):
            code = stack.wait_world(timeout_s)
        stopping.current().check()  # it was killed: what it left says nothing of its run
        out = stack.world_log() + ("" if code is not None else f"\n(still running after {timeout_s:g} s: stopped)")
    said = ""
    for robot in getattr(stack, "robots", ("robot",)):  # `Stack.stop`'s, each robot's in its `robot/` (rtb/record)
        launcher = record.robot(stack.out, robot) / "launcher.log"
        whose = "the robot's" if robot == "robot" else f"side {robot}'s robot's"
        text = launcher.read_text(encoding="utf-8", errors="replace")[-LAUNCHER_CHARS:] if launcher.exists() else ""
        said += f"\n{whose} launcher: {text}"
    return subprocess.CompletedProcess(stack.world_argv, 1 if code is None else code, out, said)


# ---------------------------------------------------------------- a call


@dataclass(frozen=True)
class Returned:
    """A call that ran to its end: what its function returned."""

    value: Any


@dataclass(frozen=True)
class Voided:
    """A call whose run the machine voided (its function raised `RunVoid`): its voids."""

    voids: list[dict]


Called = Returned | Voided


def _encoded(called: Called) -> str:
    match called:
        case Returned(value):
            return json.dumps({"returned": value})
        case Voided(voids):
            return json.dumps({"voided": voids})


def _decoded(text: str) -> Called:
    match json.loads(text):
        case {"returned": value}:
            return Returned(value)
        case {"voided": voids}:
            return Voided(voids)
    raise ValueError(f"not what a call came to: {text[:300]}")


def take_called(out: Path) -> Called | None:
    """What the call whose container had `out` as its /out came to, taken out of there (what a kept folder holds is
    the run's own); None where it wrote nothing: it failed."""
    path = out / CALLED
    if not path.exists():
        return None
    called = _decoded(path.read_text(encoding="utf-8"))
    path.unlink()
    return called


def as_counted(called: Called) -> Any:
    """What a call returned; for one whose run was void, `RunVoid` with its voids, for `until_counted` to run it
    again."""
    match called:
        case Returned(value):
            return value
        case Voided(voids):
            raise RunVoid(voids)


def calling(function: Callable, args: list, out: Path | None = None) -> list[str]:
    """The arguments of a Python that call `function` with `args` (JSON) and leave what it came to in /out, a
    container's, or in `out`, where the call is a process of this machine (rtb/testing/processes.py): `main` and
    `take_called`. It imports the function from its module, so one no module holds by its name (a lambda, one made in
    another) is refused."""
    if function.__module__ == "__main__" or not function.__qualname__.isidentifier():
        raise ValueError(f"{function.__module__}:{function.__qualname__}: the container imports what it calls, so it "
                         "is a module's own function")
    return ["-m", "rtb.hosts.realtime.lane", "call", f"{function.__module__}:{function.__qualname__}", json.dumps(args),
            *([] if out is None else ["--out", str(out)])]


def ask(robot: str, *, match: bool = False) -> Ask:
    """What the stack of a call for `robot` asks of the machine's keeper (`call`, with its `match`)."""
    return _stack([robot], "", Path(), [], match=match).ask()


def call(robot: str, function: Callable, args: list, *, match: bool = False, out: Path | None = None,
         docker_args: Iterable[str] = ()) -> Called:
    """`function` (the image's, of rtb/, or the host's, of the mounted tests/) called once with `args`, in a world
    container of its own (what runs a `robot` episode takes one: its pins), with `match` in a match's stack of two
    `robot`s: what it came to. A call that came to nothing raises, with the end of what its container said. The
    container's /out is a folder that goes with it, or `out` on the host, kept (a match's run folder)."""
    image_ = image({robot})

    def made(out: Path) -> Called:
        command = calling(function, args)
        extra = tuple(docker_args)
        proc = run(image_, command, out, robots=[robot], match=match, **({"docker_args": extra} if extra else {}))
        if (called := take_called(out)) is None:
            raise RuntimeError(f"{command[-2]}{tuple(args)} failed in the world container ({image_}):\n"
                               f"{(proc.stdout + proc.stderr)[-TAIL_CHARS:]}")
        return called

    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        return made(out)
    with tempfile.TemporaryDirectory(prefix="rtb-world-lane-") as scratch:
        return made(Path(scratch))


# ---------------------------------------------------------------- runs that count


class _Over(Exception):
    """Another run failed, so this one begins no other try (`tried`)."""


def tried(once: Callable[[], Called], failed: threading.Event) -> Called | None:
    """What a run came to, its tries over: a void one is made again (`once`) as soon as it ends, VOID_TRIES in all
    (`until_counted`), and where every one voids it is `Voided`, with each void, which stops no other run. It is one of
    several that one failure ends (`failed`): any other failure sets that and is raised, and once it is set none of
    them begins a try, which is then None. An operator's stop begins none either (`Stopped`)."""

    def again() -> Any:
        if failed.is_set():
            raise _Over
        stopping.current().check()
        return as_counted(once())

    try:
        return Returned(until_counted(again))
    except RunVoid as e:
        return Voided(e.voids)
    except _Over:
        return None
    except BaseException:
        failed.set()  # here, not where it is heard: no other run may begin a try in between
        raise


def all_counted(ends: list[Called]) -> list:
    """What runs that have each had their tries (`tried`) returned, in their order, where each counted; otherwise
    `RunVoid` names every void of every run that never did, and holds what the others returned."""
    if voided := [end for end in ends if isinstance(end, Voided)]:
        raise RunVoid([v for end in voided for v in end.voids],
                      counted=[end.value for end in ends if isinstance(end, Returned)])
    return [end.value for end in ends]


def counted(robot: str, function: Callable, arg_lists: list[list], outs: list[Path] | None = None, *,
            docker_args: Iterable[str] = ()) -> list:
    """A run for each of `arg_lists`, all asked for at once (a real-time robot's stacks start as the machine has room):
    `function` called with it (`call`), and what each returned, in their order, each of a run that counts. A run the
    machine voided is made again as soon as it ends, in a fresh container and wherever the others are, and one whose
    every try was void stops no other (`tried`, `all_counted`). Any other failure ends them all, at once: no run begins
    another try, a stack that waits for room or a boot leaves its wait, the world of one that runs is killed and its
    stack removed, and then it is raised. A signal (Ctrl-C, SIGTERM) does the same, and is raised as KeyboardInterrupt
    (rtb/core/runs.py's `all_of`). With `outs`, each run's /out is its folder there, kept, the same one for each of
    its tries."""
    image({robot})  # built once, before the threads ask for it
    failed = threading.Event()
    folders = outs or [None] * len(arg_lists)
    extra = tuple(docker_args)
    kw = {"docker_args": extra} if extra else {}
    return all_counted(all_of([lambda args=args, out=out: tried(lambda: call(robot, function, args, out=out, **kw),
                                                                failed)
                               for args, out in zip(arg_lists, folders, strict=True)]))


def episodes(case_path: CaseArg | str | Path, robot: str, runs: list[tuple[str, int]], *, limit_s: float | None = None,
             time_scale: float | None = None, options: dict | None = None, outs: list[Path] | None = None) -> list[dict]:
    """An agent's run of the case on a seed, for each (agent's name, seed) of `runs`: their results, in `runs`' order
    (`counted`). For `rtb dev play` and `rtb dev gates` of a robot that runs only in the world image, of a file or of a chain's
    text: `options` are laid over the case's robot's and `limit_s`, if given, is its limit, as those commands set them
    in this process. With `outs`, each run's folder is the host's, kept, with the run's record as `run_episode` saves
    it."""
    named = CaseArg.of(case_path)
    inside = named.inside()
    mount = named.docker_mount()
    scale = [] if time_scale is None else [time_scale]
    return counted(robot, episode, [[inside, robot, seed, agent, limit_s, options or {}, outs is not None, *scale]
                                    for agent, seed in runs], outs, **({"docker_args": mount} if mount else {}))


def in_match_stack(case_path: CaseArg | str | Path, kit: str, function: Callable, args: list,
                   out: Callable[[], Path] | None = None) -> dict:
    """A match of two `kit`s on the real-time host, in a match's stack (`call` with `match`): `function` called there
    with the case's path, the kit and `args`; what it returned, of a match that counted. A void one is played again in a
    fresh stack, VOID_TRIES in all (`until_counted`). One stack at a time: a match's stack takes far more of the
    machine than a lone robot's. With `out`, each stack's /out is the host folder it makes, kept: a
    match the function saves in /out (`WORLD_OUT`) leaves its run folder there."""
    named = CaseArg.of(case_path)
    inside = named.inside()  # the image holds cases/, or an external file is mounted RO at /rtb-content
    mount = named.docker_mount()
    return until_counted(lambda: as_counted(call(kit, function, [inside, kit, *args], match=True,
                                                 out=None if out is None else out(),
                                                 **({"docker_args": mount} if mount else {}))))


# ---------------------------------------------------------------- in the world container: what the lane calls there


def reference(case: str, robot: str, seed: int, clock: str = "fast") -> dict:
    """In the world container: the reference's result on one seed, of a run that counts (a calibration's
    and the doctor's). The plant's record is left in /out, counted or void (`reference_run`'s `keep`): a call's `out`
    keeps it on the host."""
    from ...core.pairs import case_for
    from ...core.runner import reference_run
    from ...engines import plant_factory
    from . import WORLD_OUT

    body = case_for(CaseArg.from_root(case).source, robot)
    return reference_run(plant_factory(body), body, seed, keep=Path(WORLD_OUT), clock=clock)


def episode(case: str, robot: str, seed: int, agent: str, limit_s: float | None, options: dict, kept: bool,
            time_scale: float | None = None) -> dict:
    """In the world container: the agent `agent` (rtb/core/agents' `AGENTS`) on one seed of the case the host named, a
    file from the repository's root or a chain's text, expanded here (`episodes`): its result, of a run that counts.
    With `kept`, the run's record is saved in /out, the host's run folder, counted or void."""
    from ...core.agents import AGENTS
    from ...core.pairs import case_for
    from ...core.runner import run_episode
    from ...engines import plant_factory
    from . import WORLD_OUT

    body = case_for(CaseArg.from_root(case).source, robot)
    if options:
        robot_ = body.robot.model_copy(update={"options": {**body.robot.options, **options}})
        body = body.model_copy(update={"robot": robot_})
    body = body.with_limit(limit_s, time_scale=time_scale)
    plant = plant_factory(body)()
    try:
        return run_episode(plant, body, seed, AGENTS[agent](), counted=True, out_dir=Path(WORLD_OUT) if kept else None)
    finally:
        plant.close()


def match_here(case: str, kit: str, seed: int, a: str, b: str, limit_s: float | None, options: dict) -> dict:
    """In a match's stack: one match, the agent `a` (rtb/core/agents' `AGENTS`) on side a against `b`, each of `options`
    on both robots and the case's limit `limit_s` if given (`rtb dev play` of a versus case on the real-time host), saved in
    the stack's /out, the host's run folder: its record, void or not."""
    from ...core.agents import AGENTS
    from ...core.pairs import case_for
    from ...core.runner import run_match
    from ...engines import plant_factory
    from . import WORLD_OUT

    versus = case_for(CaseArg.from_root(case).source, kit).with_options(options)
    if limit_s is not None:
        versus = versus.model_copy(update={"limit_s": limit_s})
    plant = plant_factory(versus)()
    try:
        return run_match(plant, versus, seed, AGENTS[a](), AGENTS[b](), out_dir=Path(WORLD_OUT))
    finally:
        plant.close()


def gate_match_here(case: str, kit: str, seed: int, a: str, b: str, exchanged: str | None, kept: bool = False) -> dict:
    """In a match's stack: one match of a gate's pairing, `a` against `b`, with what `exchanged` names exchanged
    between the sides (rtb/core/runner.py's `gate_match`): its row, of a match that counts. With `kept`, the match saves
    its record in the stack's /out, the host's run folder (`rtb dev gates --keep`)."""
    from ...core.pairs import case_for
    from ...core.runner import gate_match
    from ...engines import plant_factory
    from . import WORLD_OUT

    versus = case_for(CaseArg.from_root(case).source, kit)
    return gate_match(plant_factory(versus), versus, seed, (a, b), save=kept, counted=True, exchanged=exchanged,
                      out_dir=Path(WORLD_OUT) if kept else None)


def main(argv: list[str] | None = None) -> int:
    """A call's entry (`calling`): `call MODULE:FUNCTION ARGS` calls the function with the JSON list ARGS and writes
    what that came to, its return or the voids it raised (`RunVoid`), to CALLED in /out, or in `--out`. Any other error
    is the process's own, and nothing is written."""
    import argparse
    import importlib

    from . import WORLD_OUT

    p = argparse.ArgumentParser(prog="rtb.hosts.realtime.lane")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("call")
    c.add_argument("target")
    c.add_argument("args")
    c.add_argument("--out", default=WORLD_OUT)
    a = p.parse_args(argv)
    sys.path.insert(0, TESTS)  # a test module's function
    module, name = a.target.split(":")
    function = getattr(importlib.import_module(module), name)
    try:
        called: Called = Returned(function(*json.loads(a.args)))
    except RunVoid as e:
        called = Voided(e.voids)
    Path(a.out, CALLED).write_text(_encoded(called), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
