"""The world lane: runs of a robot that runs only in the world image (its `Kit.unavailable()` says why), from any host.
Each is in a fresh world container with no network, beside its robots' containers where they have computers (stack.py).

`run` runs a command there, `call` one function, and `counted` many calls at once, each void one again. The container's
user is root, as on the robot, so it writes with `umask 000`: the host's user could not replace its files otherwise."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import tempfile
import uuid
from collections.abc import Callable, Iterable, Sequence
from functools import partial
from pathlib import Path
from typing import Any

from .. import record
from ..core import stopping
from ..core.case_arg import CaseArg
from ..core.runner import RunVoid, until_counted
from ..core.runs import all_of
from ..core.world import REPO
from ..keeper.client import Ask
from ..hosts import docker_cli, machine
from ..hosts.realtime import BootFailed

PYTHON = "/rtb/.venv/bin/python"
TESTS = "/rtb/tests"
TIMEOUT_S = 3600.0  # one container, at most: a bound for a broken run, not a budget
TAIL_CHARS = 6000  # of a failed container's output, in its error here
LAUNCHER_CHARS = 1000  # of a robot's launcher's, after it
CALLED = "called.json"  # in a call's /out: what it came to


class WorldUnavailable(RuntimeError):
    """The world container cannot be run here."""


def unavailable(robot: str) -> str | None:
    """Why `robot` cannot run in this process, or None. Asked each time: a test may have put a body in reach since."""
    from ..robots import is_kit, kit_module

    if not is_kit(robot):
        return None
    return kit_module(robot).Kit.unavailable()


_built: set[str] = set()


def image(robots) -> str:
    """The world image and the robots' computers', made if missing. The robots' models are fetched first: the image
    takes the cache as it is, and its containers have no network."""
    from ..install import images
    from ..kits.wire import realtime

    wanted = ["world", *dict.fromkeys(d.image for d in map(realtime, sorted(robots)) if d is not None)]
    missing = [name for name in wanted if name not in _built]
    if missing:
        from ..install import needs

        if not docker_cli.docker_ready():
            raise WorldUnavailable(f"{', '.join(sorted(robots))} runs only in the world container "
                                   f"({'; '.join(filter(None, map(unavailable, sorted(robots))))}), and Docker is not "
                                   "running here: start Docker")
        if "world" in missing:
            needs.fetch_models(sorted(robots))
        images.ensure(*missing)
        _built.update(missing)
    return images.ref("world")


# ---------------------------------------------------------------- a container


def run(image_: str, args: list[str], scratch: Path, *, tests: bool = True, env: dict | None = None,
        timeout_s: float = TIMEOUT_S, robots: Iterable[str] = (), match: bool = False,
        docker_args: Iterable[str] = ()) -> subprocess.CompletedProcess:
    """`python ARGS` in a fresh world container: `scratch` at /out, and with `tests` the host's tests/ over the image's.
    For `robots` with computers it is their stack's world, a match's with `match`."""
    # The machine as measured here: inside, Docker can't be asked and the host name is the container's own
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
        docker_cli.docker("rm", "-f", name, check=False)  # a timeout ends only the docker client


def _stack(robots: Iterable[str], command: str, scratch: Path, args: list[str], match: bool = False):
    """`command` as the world of the robots' stack, or None if none of them has a computer of its own."""
    from ..core.case import SIDES
    from ..kits.wire import realtime
    from .stack import Stack

    declared = next(filter(None, map(realtime, sorted(robots))), None)
    if declared is None:
        if match:
            raise ValueError(f"a match's stack is of a robot on the real-time host, and {sorted(robots)} has none")
        return None
    return Stack(dict.fromkeys(SIDES if match else ("robot",), declared), scratch, ["-c", command], world_args=args,
                 world_entrypoint="sh")


def _in_stacks(stack, again, scratch: Path, timeout_s: float) -> subprocess.CompletedProcess:
    """Run `stack`'s world to its end. If the robot didn't boot, once more in a stack that `again` makes; the first
    try's files are kept in `boot-1`."""
    from ..core.ending import Stopped, WorldBootFailed
    from ..hosts.realtime.boots import boot_tries

    def boot(n: int) -> subprocess.CompletedProcess:
        done = _in_stack(stack if n == 1 else again(), timeout_s)
        if done.returncode != 0 and isinstance(Stopped.of(scratch, done.returncode).told, WorldBootFailed):
            raise _NotBooted(done)
        return done

    def tear_down(failed: _NotBooted) -> None:  # the stack removed its containers as it ended
        said = failed.done.stdout.strip()
        print(f"the robot didn't boot in the world lane, so it's tried once more with new containers: "
              f"{said.splitlines()[-1][-300:] if said else ''}", file=sys.stderr, flush=True)

    try:
        return boot_tries(scratch, boot, tear_down)
    except _NotBooted as failed:
        return failed.done


class _NotBooted(BootFailed):
    """A stack's robot didn't boot; holds its world's output."""

    def __init__(self, done: subprocess.CompletedProcess):
        super().__init__("the robot didn't boot")
        self.done = done


def _in_stack(stack, timeout_s: float) -> subprocess.CompletedProcess:
    """Run the stack's world to its end: its output, and the end of each robot's launcher's."""
    with stack:
        with stopping.current().ending(stack.end_world):
            code = stack.wait_world(timeout_s)
        stopping.current().check()  # it was killed: what it left says nothing of its run
        out = stack.world_log() + ("" if code is not None else f"\n(still running after {timeout_s:g} s: stopped)")
    said = ""
    for robot in stack.computers:
        launcher = record.robot(stack.out, robot) / "launcher.log"
        whose = "the robot's" if robot == "robot" else f"side {robot}'s robot's"
        text = launcher.read_text(encoding="utf-8", errors="replace")[-LAUNCHER_CHARS:] if launcher.exists() else ""
        said += f"\n{whose} launcher: {text}"
    return subprocess.CompletedProcess(stack.world_argv, 1 if code is None else code, out, said)


# ---------------------------------------------------------------- a call


def take_called(out: Path) -> Any:
    """What the call whose /out was `out` returned, taken out of there. A void one raises `RunVoid`, and one that failed
    left nothing to read."""
    path = out / CALLED
    came = json.loads(path.read_text(encoding="utf-8"))
    path.unlink()
    if "voided" in came:
        raise RunVoid(came["voided"])
    return came["returned"]


def calling(function: Callable, args: list) -> list[str]:
    """The Python arguments that call `function` with `args` (JSON) in a container, which imports it by name."""
    if function.__module__ == "__main__" or not function.__qualname__.isidentifier():
        raise ValueError(f"{function.__module__}:{function.__qualname__}: the container imports what it calls, so it "
                         "is a module's own function")
    return ["-m", "rtb.trial.lane", "call", f"{function.__module__}:{function.__qualname__}", json.dumps(args)]


def ask(robot: str, *, match: bool = False) -> Ask:
    return _stack([robot], "", Path(), [], match=match).ask()


def call(robot: str, function: Callable, args: list, *, match: bool = False, out: Path | None = None,
         docker_args: Iterable[str] = ()) -> Any:
    """What `function` (of rtb/ or tests/) returns, called once in a world container of its own, or with `match` in a
    match's stack. A void run raises `RunVoid`. Its /out goes with it, or is `out` on the host, kept."""
    image_ = image({robot})

    def made(out: Path) -> Any:
        command = calling(function, args)
        proc = run(image_, command, out, robots=[robot], match=match, docker_args=docker_args)
        if not (out / CALLED).exists():
            raise RuntimeError(f"{command[-2]}{tuple(args)} failed in the world container ({image_}):\n"
                               f"{(proc.stdout + proc.stderr)[-TAIL_CHARS:]}")
        return take_called(out)

    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        return made(out)
    with tempfile.TemporaryDirectory(prefix="rtb-world-lane-") as scratch:
        return made(Path(scratch))


# ---------------------------------------------------------------- runs that count


def counted(robot: str, function: Callable, arg_lists: list[list], outs: list[Path] | None = None, *,
            docker_args: Sequence[str] = ()) -> list:
    """`function` called with each of `arg_lists`, all at once, and what each returned, in order. If every try of one
    was void, the others still finish before `RunVoid` is raised. `outs`: a folder to keep for each run's /out."""
    image({robot})  # before the threads ask for it

    def made(args: list, out: Path | None) -> Any:
        def once() -> Any:
            stopping.current().check()
            return call(robot, function, args, out=out, docker_args=docker_args)

        try:
            return until_counted(once)
        except RunVoid as void:
            return void

    ends = all_of([partial(made, args, out)
                   for args, out in zip(arg_lists, outs or [None] * len(arg_lists), strict=True)])
    if voids := [v for end in ends if isinstance(end, RunVoid) for v in end.voids]:
        raise RunVoid(voids, counted=[end for end in ends if not isinstance(end, RunVoid)])
    return ends


def episodes(case_path: CaseArg | str | Path, robot: str, runs: list[tuple[str, int]], *, limit_s: float | None = None,
             time_scale: float | None = None, options: dict | None = None, outs: list[Path] | None = None) -> list[dict]:
    """The result of a run of the case for each (agent, seed) of `runs`, its record kept in its folder of `outs`."""
    named = CaseArg.of(case_path)
    return counted(robot, episode, [[named.inside(), robot, seed, agent, limit_s, options or {}, outs is not None,
                                     time_scale] for agent, seed in runs], outs, docker_args=named.docker_mount())


def in_match_stack(case_path: CaseArg | str | Path, kit: str, function: Callable, args: list,
                   out: Callable[[], Path] | None = None) -> dict:
    """`function` called with the case, the kit and `args` in a match's stack, again while it is void. One at a time:
    the stack takes far more of the machine than a lone robot's. `out` makes each stack's /out."""
    named = CaseArg.of(case_path)
    return until_counted(lambda: call(kit, function, [named.inside(), kit, *args], match=True,
                                      out=None if out is None else out(), docker_args=named.docker_mount()))


# ---------------------------------------------------------------- in the world container: what the lane calls there


def reference(case: str, robot: str, seed: int, clock: str = "fast") -> dict:
    """The reference's result on one seed, of a run that counts. The plant's record is left in /out, void or not."""
    from ..core.pairs import case_for
    from ..core.runner import reference_run
    from ..engines import plant_factory
    from ..hosts.realtime import WORLD_OUT

    body = case_for(CaseArg.from_root(case).source, robot)
    return reference_run(plant_factory(body), body, seed, keep=Path(WORLD_OUT), clock=clock)


def episode(case: str, robot: str, seed: int, agent: str, limit_s: float | None, options: dict, kept: bool,
            time_scale: float | None = None, clock: str = "fast") -> dict:
    """The result of an agent on one seed, of a run that counts. `kept`: its record is saved in /out, void or not."""
    from ..core.agents import AGENTS
    from ..core.pairs import case_for
    from ..core.runner import run_episode
    from ..engines import plant_factory
    from ..hosts.realtime import WORLD_OUT

    body = case_for(CaseArg.from_root(case).source, robot)
    if options:
        robot_ = body.robot.model_copy(update={"options": {**body.robot.options, **options}})
        body = body.model_copy(update={"robot": robot_})
    body = body.with_limit(limit_s, time_scale=time_scale)
    plant = plant_factory(body)()
    try:
        return run_episode(plant, body, seed, AGENTS[agent](), counted=True, clock=clock,
                           out_dir=Path(WORLD_OUT) if kept else None)
    finally:
        plant.close()


def match_here(case: str, kit: str, seed: int, a: str, b: str, limit_s: float | None, options: dict) -> dict:
    """The record of one match, `a` against `b`, void or not, also saved in /out."""
    from ..core.agents import AGENTS
    from ..core.pairs import case_for
    from ..core.runner import run_match
    from ..engines import plant_factory
    from ..hosts.realtime import WORLD_OUT

    versus = case_for(CaseArg.from_root(case).source, kit).with_options(options)
    if limit_s is not None:
        versus = versus.model_copy(update={"limit_s": limit_s})
    plant = plant_factory(versus)()
    try:
        return run_match(plant, versus, seed, AGENTS[a](), AGENTS[b](), out_dir=Path(WORLD_OUT))
    finally:
        plant.close()


def gate_match_here(case: str, kit: str, seed: int, a: str, b: str, exchanged: str | None, kept: bool = False) -> dict:
    """The row of one of a gate's matches that counts, with what `exchanged` names exchanged between the sides."""
    from ..core.pairs import case_for
    from ..core.runner import gate_match
    from ..engines import plant_factory
    from ..hosts.realtime import WORLD_OUT

    versus = case_for(CaseArg.from_root(case).source, kit)
    return gate_match(plant_factory(versus), versus, seed, (a, b), save=kept, counted=True, exchanged=exchanged,
                      out_dir=Path(WORLD_OUT) if kept else None)


def main(argv: list[str] | None = None) -> int:
    """`call MODULE:FUNCTION ARGS` writes what the function came to in /out; nothing, if it failed."""
    import argparse
    import importlib

    from ..hosts.realtime import WORLD_OUT

    p = argparse.ArgumentParser(prog="rtb.trial.lane")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("call")
    c.add_argument("target")
    c.add_argument("args")
    a = p.parse_args(argv)
    sys.path.insert(0, TESTS)  # a test module's function
    module, name = a.target.split(":")
    function = getattr(importlib.import_module(module), name)
    try:
        came = {"returned": function(*json.loads(a.args))}
    except RunVoid as e:
        came = {"voided": e.voids}
    Path(WORLD_OUT, CALLED).write_text(json.dumps(came), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
