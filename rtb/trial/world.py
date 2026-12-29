"""A trial's world: one episode played in this process, by `python -m rtb.trial` in its container. Its host reads only
the files it writes: `ready.json`, the episode's own, and `ended.json` last.

**A SIGTERM or Ctrl-C** ends a world that is still being built at once. One that plays takes it as its owner's stop and
saves its result whole. One that closes ignores the first, since the cameras' last pictures are still being written,
and cuts its close short at the next."""

from __future__ import annotations

import argparse
import json
import threading
from pathlib import Path

from ..core.case import Case, load_case
from ..core.case_arg import CaseArg
from ..core.ending import telling
from ..core.pairs import case_for
from ..engines import plant_factory
from ..exits import Exit, Refused, guarded
from ..hosts.teardown import owner
from ..kits.wire import Wire, wire_for
from .channel import ENV
from .live import play


class _Owner(threading.Event):
    """What the owner's signal does to a world, by where it is. Once set, the episode is to stop."""

    playing = closing = False

    def signal(self) -> None:
        if self.playing:
            self.set()
        elif self.closing:
            self.closing = False  # the next one cuts it short
        else:
            raise KeyboardInterrupt


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m rtb.trial", description="One trial's world, played in this process. A "
                                "trial starts it in its container; `rtb up` is a test bed.")
    p.add_argument("case", help="a case's id, a case file's path, or a chain's text")
    p.add_argument("--run-dir", type=Path, required=True, help="where the result and the run's record go")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--robot", help="in place of the case's own, for a case of one solver or a match")
    p.add_argument("--robot-opt", action="append", default=[], metavar="KEY=VALUE", type=key_value,
                   help="set robot.options[KEY], VALUE parsed as JSON where it parses")
    p.add_argument("--tasks", action="append", default=[], metavar="SIDE=PATH", type=key_value,
                   help=f"a solver plays this side, with its task channel (rtb/trial/channel.py, `{ENV}`) at this socket")
    p.add_argument("--wire", action="append", default=[], metavar="SIDE=HOST", type=key_value,
                   help="this side's robot serves its product's own protocol at this address; @CIDR is this host's own "
                        "address on that network")
    p.add_argument("--house", action="append", default=[], metavar="SIDE=LEVEL", type=key_value,
                   help="the house plays this side at this level, in this process")
    p.add_argument("--first-word-s", type=float, default=300.0, help="the longest wait for a solver before the clock starts")
    p.add_argument("--linger-s", type=float, default=5.0, help="how long solvers are answered once the episode is over")
    timing = p.add_mutually_exclusive_group()
    timing.add_argument("--limit-s", type=float, help="seconds per assignment or shared match")
    timing.add_argument("--time-scale", type=float, help="multiply assignment or shared match budgets")
    return p


def key_value(text: str) -> tuple[str, str]:
    key, given, value = text.partition("=")
    if not (key and given):
        raise argparse.ArgumentTypeError(f"it takes KEY=VALUE, not {text!r}")
    return key, value


def options(pairs: list[tuple[str, str]]) -> dict:
    """`--robot-opt`s as robot options, each value parsed as JSON where it parses."""
    opts = {}
    for key, raw in pairs:
        try:
            opts[key] = json.loads(raw)
        except json.JSONDecodeError:
            opts[key] = raw
    return opts


def main(argv: list[str] | None = None) -> int:
    return guarded(_main, argv)


def _main(argv: list[str] | None) -> int:
    a = parser().parse_args(argv)
    case = case_for(load_case(CaseArg.of(a.case).source), a.robot).with_options(options(a.robot_opt))
    case = case.with_limit(a.limit_s, time_scale=a.time_scale)
    boss, tasks, wires, plant = _Owner(), dict(a.tasks), {}, None
    with owner(act=boss.signal), telling(a.run_dir) as world:
        try:
            plant = plant_factory(case, render=True)(record_dir=a.run_dir)
            for side, host in a.wire:
                wires[side] = _wire(case, side, host)

            def ready() -> None:
                boss.playing = True  # before anyone reads that it is ready and can send its owner's stop
                world.ready({"tasks": tasks, "wire": {side: wire.address() for side, wire in wires.items()}})

            play(plant, case, a.seed, tasks=tasks, wires=wires, house=dict(a.house), out_dir=a.run_dir,
                 first_word_s=a.first_word_s, linger_s=a.linger_s, on_ready=ready, stop=boss)
        finally:
            boss.closing, boss.playing = boss.playing, False
            for wire in wires.values():
                wire.close()
            if plant is not None:
                plant.close()
    return Exit.PASSED


def _wire(case: Case, side: str, host: str) -> Wire:
    robot = next(view.robot.name for view in case.sides() if view.robot.entity == side)
    wire = wire_for(robot, _own_address(host[1:]) if host.startswith("@") else host)
    if wire is None:
        raise Refused(f"{case.id}: {side}'s {robot} has no wire (rtb/kits/wire.py)")
    return wire


def _own_address(subnet: str) -> str:
    """This host's own address on the network `subnet`: the source the kernel takes for a datagram there. Nothing is
    sent."""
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
