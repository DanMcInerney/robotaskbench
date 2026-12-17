"""A trial's world: one episode served in this process (rtb/core/bridge.py), its own program.

    python -m rtb.trial CASE [--robot R] [--seed S] [--endpoint [SIDE=]ADDRESS]... [--tasks [SIDE=]PATH]...
                             [--house [SIDE=]LEVEL]... [--wire [SIDE=]HOST]... [--sealed] [--run-dir DIR]
                             [--limit-s S | --time-scale FACTOR] [--first-request-timeout S] [--linger S] [--robot-opt KEY=VALUE]...

It is every trial's world, in its container (`--sealed`, with each solver's task channel, `--tasks`, and the sides the
house plays, `--house`: rtb/trial/trial.py's `serve_argv`), and a world the suite's tests serve on this machine
(rtb/testing/served.py). It is no command of a person's: `rtb up` is a test bed, and `rtb run` plays trials
(rtb/__main__.py). Until 1 December 2026 it was `rtb serve`. A robot on the real-time host is served in its trial's
containers alone, sealed. From its trial's folder's being known to its plant's closing it says in the folder's
`world/` how it is and how it ended (rtb/core/ending.py's `telling`): `ready.json`, the ready line it prints, and
`ended.json`. Its host reads those, and never what it prints. A world served alone, in no trial (not `--sealed`), is
its own trial's owner and writes its `trial.json` too (rtb/record).

**A SIGTERM or Ctrl-C** (or Windows' Ctrl-Break) acts by where the world is (`_Signals`):

- **Starting**, until it is about to say it is ready: it ends the world at once, with nothing to save. It is an
  interrupt, so what was made is still closed, and another cuts that short. The exit code is 130
  (`Exit.INTERRUPTED`), as the test bed's is, and the ending told is `WorldCrashed`, by KeyboardInterrupt. Until 30
  November 2026 a signal here only left word for the bridge, so a boot that was stuck could be ended by SIGKILL alone.
- **Serving**, to the end of the linger: each, however many come, is its owner's stop, which the bridge takes in
  whichever phase it is in (rtb/core/bridge.py). The result is saved whole, a hold window later at the most.
- **Closing** the plant and its wires, the result saved: the first changes nothing, since a host lets a world go with
  one once it has seen the result (rtb/trial/trial.py), and the camera's last pictures are still being
  written. The next cuts the close short: 130, and `WorldCrashed`, beside a result that stands.

Once its ending is told, each signal does again what it did before the world took it.

**The exit code** (`_judged`) is a verdict only where there is one: `Exit.PASSED` for a task done or a match a side won,
else `Exit.FAILED`. It is `Exit.NO_VERDICT` for a run that judged nothing: a void one, lone or a match
(rtb/core/voids.py), one its owner stopped before its solver's part was over, which is no trial
(rtb/trial/classify.py's `stopped_by_owner`), and a pair that cannot attempt its case (N/A: `pairs.na_result`),
for which no world is built. A host goes by the run's result and its ending, so none of these codes
is a failed world to it. What the command line asked for wrongly is `Refused` (rtb/exits.py), which `main` says in a
line, ending `Exit.NO_VERDICT` too."""

from __future__ import annotations

import argparse
import enum
import json
import subprocess
import sys
import threading
from pathlib import Path

from ..core.bridge import serve_episode
from ..core.bridge_client import DEFAULT_ENDPOINT
from ..core.case import Case
from ..core.case_arg import CaseArg
from ..core.ending import telling
from ..core.pairs import case_for, na_result
from ..core.runner import episode_dir
from ..engines import plant_factory
from ..exits import Exit, Refused
from ..hosts.teardown import owner
from ..moves import no_move

FIRST_REQUEST_S, LINGER_S = 300.0, 5.0  # the waits of an episode served here, where the command line gives none


class _Phase(enum.Enum):
    """Where a served world is, which is what a signal does to it (the module's text)."""

    STARTING = enum.auto()
    SERVING = enum.auto()
    CLOSING = enum.auto()
    CLOSING_ON = enum.auto()  # one signal has come as it closes
    OVER = enum.auto()  # its ending told: nothing is left for a signal to cut short, and the handlers go back


_NEXT: dict[_Phase, frozenset[_Phase]] = {
    _Phase.STARTING: frozenset({_Phase.SERVING}),
    _Phase.SERVING: frozenset({_Phase.CLOSING}),
    _Phase.CLOSING: frozenset({_Phase.CLOSING_ON, _Phase.OVER}),
    _Phase.CLOSING_ON: frozenset({_Phase.OVER}),
    _Phase.OVER: frozenset(),
}


class _Signals:
    """What a signal does to a served world, by its phase (the module's text). `take` is what rtb/hosts/teardown.py's
    `owner` calls for each, in the main thread; `request_stop` is the cross-thread stop used by standing slots. `stop`
    is the owner's stop event for the bridge."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._phase = _Phase.STARTING
        self.stop = threading.Event()

    @property
    def phase(self) -> _Phase:
        with self._lock:
            return self._phase

    def _to_locked(self, phase: _Phase) -> None:
        if phase not in _NEXT[self._phase]:
            raise no_move("the served world's signals", self._phase, phase)
        self._phase = phase

    def to(self, phase: _Phase) -> None:
        with self._lock:
            self._to_locked(phase)

    def take(self) -> None:
        with self._lock:
            match self._phase:
                case _Phase.SERVING:
                    self.stop.set()
                case _Phase.CLOSING:
                    self._to_locked(_Phase.CLOSING_ON)
                case _Phase.OVER:
                    pass
                case _:
                    raise KeyboardInterrupt

    def request_stop(self) -> None:
        """Ask the served world to stop from another thread (sets `stop` regardless of phase, never raises)."""
        with self._lock:
            self.stop.set()
            if self._phase is _Phase.CLOSING:
                self._to_locked(_Phase.CLOSING_ON)


def parser() -> argparse.ArgumentParser:
    """The world's command line (the module's text)."""
    p = argparse.ArgumentParser(prog="python -m rtb.trial", description="One trial's world, served in this process "
                                "(rtb/trial/world.py). A trial starts it in its container; `rtb up` is a test bed.")
    p.add_argument("case", help="a case's id, a case file's path, or a chain's text")
    p.add_argument("--robot", help="the robot of a case of one solver (default: its file's)")
    p.add_argument("--robot-opt", action="append", default=[], metavar="KEY=VALUE", type=key_value,
                   help="set robot.options[KEY], VALUE parsed as JSON where it parses; a match's, both robots'")
    p.add_argument("--seed", type=int, help="default: the case's first dev seed")
    p.add_argument("--endpoint", action="append", metavar="[SIDE=]ADDRESS",
                   help=f"where the bridge listens (default {DEFAULT_ENDPOINT}); a match's, SIDE=ADDRESS for each side a "
                        "solver plays; a host written @CIDR is this host's own address on that network")
    p.add_argument("--run-dir", help="where the result and the run's record go (default: under runs/)")
    p.add_argument("--tasks", action="append", metavar="[SIDE=]PATH",
                   help="serve a solver's task channel at this Unix socket (rtb/core/channel.py); a match's, SIDE=PATH "
                        "for each side a solver plays")
    p.add_argument("--house", action="append", metavar="[SIDE=]LEVEL",
                   help="the house plays the solver's part at this level, in this process; a match's, SIDE=LEVEL")
    p.add_argument("--first-request-timeout", type=float,
                   help=f"end the episode, unconnected, if no client speaks within this (default {FIRST_REQUEST_S:g} s)")
    p.add_argument("--linger", type=float,
                   help=f"seconds to keep answering once the episode is over (default {LINGER_S:g})")
    p.add_argument("--wire", action="append", metavar="[SIDE=]HOST",
                   help="also serve the kit's own protocol at HOST; a match's, SIDE=HOST, @CIDR as for --endpoint")
    timing = p.add_mutually_exclusive_group()
    timing.add_argument("--limit-s", type=float, help="seconds per assignment or shared match")
    timing.add_argument("--time-scale", type=float, help="multiply assignment or shared match budgets")
    p.add_argument("--sealed", action="store_true",
                   help="a solver in a box: the bridge answers only what its task channel carries and the first word")
    return p


def main(argv: list[str] | None = None) -> int:
    """`python -m rtb.trial` (the module's text): its exit code."""
    from ..__main__ import guarded

    return guarded(_main, argv)


def _main(argv: list[str] | None) -> int:
    from ..core.case import load_case

    a = parser().parse_args(argv)
    named = CaseArg.of(a.case)  # a file's path or a chain's text (rtb/core/case_arg.py)
    return serve(named, load_case(named.source), a, options(a.robot_opt))


def key_value(text: str) -> str:
    """A `--robot-opt`, as given: one with no `=` is refused, not taken for an option set to nothing."""
    key, given, _ = text.partition("=")
    if not (key and given):
        raise argparse.ArgumentTypeError(f"it takes KEY=VALUE, not {text!r}")
    return text


def options(pairs: list[str]) -> dict:
    """`--robot-opt KEY=VALUE` pairs as robot options, each value parsed as JSON where it parses."""
    opts = {}
    for kv in pairs:
        key, _, raw = kv.partition("=")
        try:
            opts[key] = json.loads(raw)
        except json.JSONDecodeError:
            opts[key] = raw
    return opts


def serve(named: CaseArg, loaded: Case, a: argparse.Namespace, options: dict) -> int:
    """The world of the case `loaded` (named on the command line as `named`) with the command's arguments `a` and its
    `--robot-opt`s, `options`: its exit code (the module's text)."""
    from ..kits.wire import realtime

    case = _case(loaded, a, options)
    multi = case.is_multi_robot
    seed = case.seeds.dev[0] if a.seed is None else a.seed
    if not multi:
        if (na := na_result(case, case.robot.name, seed)) is not None:  # N/A: nothing is built, nothing judged
            print(json.dumps(na, indent=2))
            return Exit.NO_VERDICT
    if not a.sealed:
        for robot in case.robots:
            if realtime(robot.name) is not None:
                raise Refused(f"{robot.name} runs on the real-time host: its world is served in its trial's "
                              "containers, sealed (rtb/trial/trial.py), and `rtb up` is its test bed")
    run_dir = Path(a.run_dir) if a.run_dir else episode_dir(case, seed, "bridge")
    signals = _Signals()
    with owner(act=signals.take):
        try:
            with telling(run_dir) as world:
                result = _served(case, seed, a, run_dir, world, signals)
            signals.to(_Phase.OVER)
        except KeyboardInterrupt:
            _note("interrupted before it served: there is no result" if signals.phase is _Phase.STARTING
                  else f"interrupted as it closed: its last pictures may not be in {run_dir}")
            return Exit.INTERRUPTED
    print(json.dumps(result, indent=2))
    return _judged(result)


def _judged(result: dict) -> Exit:
    """A served run's exit code, lone or a match's, by its result (the module's text), saying why there is no verdict
    where there is none."""
    from ..core.voids import voids_of
    from .classify import stopped_by_owner

    if why := [f"void, {void['failure']}: {void['why']}" for void in voids_of(result)] + stopped_by_owner(result):
        _note(f"no verdict: {'; '.join(why)}")
        return Exit.NO_VERDICT
    done = result["success"] if "success" in result else result["outcome"] != "draw"
    return Exit.PASSED if done else Exit.FAILED


def _note(line: str) -> None:
    print(line, file=sys.stderr, flush=True)


def _case(loaded: Case, a: argparse.Namespace, options: dict) -> Case:
    """The case as it is served: a lone solver's for `--robot`, or a match/roster's, whose options are its robots'."""
    if loaded.is_multi_robot:
        if a.robot:
            raise Refused(f"{loaded.id} has multiple solvers: its world takes no --robot (its kits are its file's)")
        case = loaded.with_options(options)
    else:
        case = case_for(loaded, a.robot)
        robot = case.robot.model_copy(update={"options": {**case.robot.options, **options}})
        case = case.model_copy(update={"robot": robot})
    return case.with_limit(a.limit_s, time_scale=a.time_scale)


def _served(case: Case, seed: int, a: argparse.Namespace, run_dir: Path, world, signals: _Signals) -> dict:
    """The episode served here to its end: its result. `world` (`Telling`) is told when it's ready, and `signals` when
    it serves and when it closes."""
    multi = case.is_multi_robot
    house = _house(case, a.house)
    if not a.sealed:  # a world served alone is its own trial's owner (a trial's is rtb/trial/play.py)
        from ..record import write_trial
        from .trial import TOOL

        robots = {r.entity: r.name for r in case.robots}
        write_trial(run_dir, case, seed, robots,
                    {side: f"house:{house[side]}" if side in house else TOOL for side in case.solver_entities})
    endpoint = _endpoints(case, a.endpoint, tuple(house))
    tasks = _tasks(case, a.tasks)
    if taken := sorted(set(tasks) & set(house)):
        raise Refused(f"{case.id}: the house plays {taken}, which has no solver and so no task channel")
    # each solver's task channel (rtb/core/channel.py), a program of its own beside the world, listening before the
    # world is built: nothing of its start is in the robot's boot or on the solver's clock
    channels = _channels(tasks, endpoint if multi else {"robot": endpoint}) if tasks else []
    # The plant and the wires are each let go however the serving ends, from their making on. Every camera frame the
    # robot rendered is kept (none without a camera): an agent's episode always draws them
    plant = None
    wires = {}
    try:
        plant = plant_factory(case, render=True)(record_dir=run_dir)  # its robots' pictures in their `eyes/`
        wire = _wires(case, a.wire, tuple(house), sealed=a.sealed)
        wires = {} if wire is None else wire if multi else {"robot": wire}

        def ready():
            said = {side: w.address() for side, w in wires.items()}
            line = {"ready": endpoint, **({"wire": said if multi else said["robot"]} if wires else {}),
                    **({"tasks": tasks if multi else tasks["robot"]} if tasks else {})}
            signals.to(_Phase.SERVING)  # before anyone reads that it's ready, and can send its owner's stop
            print(json.dumps(line), flush=True)
            world.ready(line)

        print(json.dumps({"serving": case.id, "robot": case.kit, "seed": seed, "endpoint": endpoint}), flush=True)
        return serve_episode(plant, case, seed, endpoint=endpoint, out_dir=run_dir,
                             linger_s=LINGER_S if a.linger is None else a.linger,
                             first_request_timeout_s=(FIRST_REQUEST_S if a.first_request_timeout is None
                                                      else a.first_request_timeout),
                             on_ready=ready, wire=wire, stop=signals.stop, sealed=a.sealed, house=house)
    finally:
        if signals.phase is _Phase.SERVING:  # an error that ended the serving closes it too
            signals.to(_Phase.CLOSING)
        for channel in channels:
            channel.terminate()
            try:
                channel.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                channel.kill()
                channel.wait(timeout=2.0)
        for w in wires.values():
            w.close()
        if plant is not None:
            plant.close()


CHANNEL_S = 20.0  # for a task channel's program to listen, from its start


def _tasks(case: Case, given: list[str] | None) -> dict[str, str]:
    """The `--tasks` as each solver's socket's path, by its side's entity: a lone solver's one PATH, or a match's
    `SIDE=PATH` for each side that has one (a side the house plays has none). None given: no channel."""
    if not given:
        return {}
    if not case.is_multi_robot:
        if len(given) > 1 or "=" in given[0]:
            raise Refused(f"{case.id} has one solver: serve takes one --tasks PATH, got {given}")
        return {"robot": given[0]}
    sides = _by_side(case, "--tasks", "PATH", given, partial=True)
    if len({Path(p).resolve() for p in sides.values()}) < len(sides):
        raise Refused(f"{case.id}: each solver needs its own --tasks path")
    return sides


def _channels(tasks: dict[str, str], endpoints: dict[str, str]) -> list:
    """Each solver's task channel, started and listening: its program's process (rtb/core/channel.py), which carries
    what comes on the socket to that solver's own endpoint on the bridge and to no other."""
    import subprocess
    import time

    started = []
    try:
        for entity, path in tasks.items():
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).unlink(missing_ok=True)
            started.append(subprocess.Popen([sys.executable, "-m", "rtb.core.channel", path, endpoints[entity]],
                                            stdin=subprocess.DEVNULL))
        deadline = time.monotonic() + CHANNEL_S
        while not all(Path(path).exists() for path in tasks.values()):
            if time.monotonic() > deadline or any(channel.poll() is not None for channel in started):
                raise RuntimeError(f"a task channel was not listening at {sorted(tasks.values())} in {CHANNEL_S:g} s")
            time.sleep(0.02)
    except BaseException:
        for channel in started:
            channel.kill()
        raise
    return started


def _house(case: Case, given: list[str] | None) -> dict[str, str]:
    """The `--house`s, each side the house plays with its level, by the side's entity: a lone solver's `LEVEL`, or a
    match's `SIDE=LEVEL`, once a side (rtb/core/bridge.py checks the levels)."""
    if not given:
        return {}
    if not case.is_multi_robot:
        if len(given) > 1 or "=" in given[0]:
            raise Refused(f"{case.id} has one solver: serve takes one --house LEVEL, got {given}")
        return {"robot": given[0]}
    return _by_side(case, "--house", "LEVEL", given, partial=True)


def _endpoints(case: Case, given: list[str] | None, house: tuple[str, ...] = ()) -> str | dict[str, str]:
    """The `--endpoint`s as the bridge takes them: a lone solver's one address (DEFAULT_ENDPOINT if none), or a
    match's `SIDE=ADDRESS` for each side a solver plays (not `house`'s), each once. A host written `@CIDR` is this
    host's own address on that network (`_own_address`)."""
    if not case.is_multi_robot:
        if given and len(given) > 1:
            raise Refused(f"{case.id} has one solver: serve takes one --endpoint, got {given}")
        found = {"robot": _bound(given[0]) if given else DEFAULT_ENDPOINT}
    else:
        found = {side: _bound(address)
                 for side, address in _by_side(case, "--endpoint", "ADDRESS", given or [], house).items()}
    for address in found.values():  # a socket's folder, which the bridge binds in: the world's own, on no volume
        if address.startswith("ipc://"):
            try:
                Path(address[len("ipc://"):]).parent.mkdir(parents=True, exist_ok=True)
            except OSError:  # one it can't make is the bind's to refuse, once the world is built
                pass
    return found if case.is_multi_robot else found["robot"]


def _wires(case: Case, given: list[str] | None, house: tuple[str, ...] = (), *, sealed: bool = False):
    """The `--wire`s, bound: a lone solver's one wire at its HOST, or a match's `SIDE=HOST` for each side, each once
    (`kits.wire.match_wires` gives the ports); a host written `@CIDR` is this host's own address there, as an
    endpoint's (`_own_host`). None with no `--wire`."""
    from ..kits.wire import match_wires, wire_for

    if not given:
        return None
    if not case.is_multi_robot:
        if len(given) > 1:
            raise Refused(f"{case.id} has one solver: serve takes one --wire, got {given}")
        wire = wire_for(case.robot.name, _own_host(given[0]))
    else:
        hosts = {side: _own_host(host) for side, host in _by_side(case, "--wire", "HOST", given, house).items()}
        if case.match is None:
            return _roster_wires(case, hosts, sealed)
        wire = match_wires(case.kit, hosts)
    if wire is None:
        raise Refused(f"{case.kit} has no wire: only kits with a <kit>_wire.py do")
    return wire


def _roster_wires(case: Case, hosts: dict[str, str], sealed: bool) -> dict:
    """Each solver uses its own kit's native protocol at its own address."""
    from ..bridges.imported_ros2_wire import ImportedRos2Wire
    from ..kits.wire import wire_for

    wires = {}
    try:
        for view in case.sides():
            entity = view.robot.entity
            if entity not in hosts:
                continue
            wire = wire_for(view.robot.name, hosts[entity])
            if wire is None:
                raise Refused(f"{case.id}: {entity}'s {view.robot.name} has no wire")
            wires[entity] = wire
        if sealed:
            ros = [w for w in wires.values() if isinstance(w, ImportedRos2Wire)]
            if len(ros) > 1:
                raise Refused(f"{case.id}: a boxed roster can host only one imported ROS 2 interface")
            if ros:
                ros[0].use_default_domain()
    except BaseException:
        for w in wires.values():
            w.close()
        raise
    return wires


def _by_side(case: Case, option: str, what: str, given: list[str], house: tuple[str, ...] = (),
             *, partial: bool = False) -> dict[str, str]:
    """Parse named options for active sides only. Scripts have neither a client nor a house player."""
    want = [view.robot.entity for view in case.sides() if view.robot.entity not in house]
    sides: dict[str, str] = {}
    for item in given:
        side, eq, value = item.partition("=")
        if not eq or not value or side not in want or side in sides:
            raise Refused(f"{case.id}: serve takes {option} SIDE={what} once for a side of {want}, got {item!r}")
        sides[side] = value
    if not partial and len(sides) != len(want):
        raise Refused(f"{case.id}: serve takes {option} SIDE={what} for each side a solver plays, {want}, "
                      f"got {sorted(sides)}")
    return sides


def _own_host(host: str) -> str:
    """A host, or one written `@CIDR` made this host's own address on that network (`_own_address`)."""
    return _own_address(host[1:]) if host.startswith("@") else host


def _bound(address: str) -> str:
    """A ZeroMQ address with an `@CIDR` host (`tcp://@172.19.0.0/16:7555`) made this host's own address there."""
    scheme, sep, rest = address.partition("://@")
    if not sep:
        return address
    subnet, _, port = rest.rpartition(":")
    return f"{scheme}://{_own_address(subnet)}:{port}"


def _own_address(subnet: str) -> str:
    """This host's own address on the network `subnet` (a CIDR): the source the kernel takes for a datagram there,
    which is the address of the interface on it. Nothing is sent. A host with no interface on it fails, saying so."""
    import ipaddress
    import socket

    net = ipaddress.ip_network(subnet)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect((str(net.network_address + 1), 9))
        except OSError as e:
            raise Refused(f"this host has no address on {subnet}: {e}") from None
        own = s.getsockname()[0]
    if ipaddress.ip_address(own) not in net:
        raise Refused(f"this host has no address on {subnet}: its way there is from {own}")
    return own
