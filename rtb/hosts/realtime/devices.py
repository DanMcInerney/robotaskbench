"""The devices process: a `Host` (world.py) in an interpreter of its own, started by
the physics process's `HostClient` (client.py) as `python -I -m rtb.hosts.realtime.devices SOCKET TABLES [PUBLISHED COMMANDS]`,
with the descriptors it inherits: one end of a `SOCK_SEQPACKET` pair to the client, the tables' memfd (tables.py), and, for a
robot with a mailbox, the mailboxes' two (mailbox.py). It shares no interpreter lock with the physics, which is what lets a
robot's call be answered at once whatever a step is doing.

One JSON object to a message, at most `MAX_CONTROL_MESSAGE`. The client's first says what to make: `{"start": {"robot",
"reference", "root", "module", "layout", "config"}}`. The process opens the tables on its side, makes the kit's models
(`module`'s `make(layout, tables, config)`, which has `asked(what)` for the client's `kit` asks; `module` is a dotted name, or
the path of a file, for a test's kit that is not in the package), makes the host, and says `{"hello": {"pid", "policy",
"boot"}}`, `policy` the scheduling class this process and each of its children (a firmware's) run at (`policies`), and
`boot` what the models recorded of their own making, where they keep one (their `boot`: the Burger's has how long its
firmware ran on the wall before this hello, `firmware_wall_s`), which the client puts in a failed boot's error. From there
the client asks and tells:
- an ask, `{"ask": n, "do": ...}`, is answered by `{"answer": n, ...}`, or `{"answer": n, "error": text}`: `meet` (`wait_s`;
  its answer's `met` is False when the robot's launcher did not come, or did not answer, in that time, which is no
  error of this process's: the client fails the boot),
  `power_on` (the clock's 0, `t0_ns` and `t0_wall_ns`), `gap`, `report` (the host's, less its rows but the open one,
  `last`, and this process's CPU time and its age), `kit` (`what`), `fault` (`kind`, `t_ns`: the models make a test's
  fault, while the host serves; one they refuse, a second `late` while one is held, say, is the error answer, and the
  process serves on);
- a tell has no answer: `open_gap` and `close_gap` open and close the gap's window, `close` ends the process. Before the power-on the client only asks (and may tell `close`): a tell
  then ends the process by name. A call the host's phase refuses (world.py's `Host`) is an ask's error answer.
It says by itself, as they happen, each second's row as it ends (`{"row": [...]}`), each unit's exit (`{"exit"}`, `{"again"}`,
`{"launcher_gone"}`), and, once, `{"failed": text}` as it ends by an error. The client takes a second with no row from it as
a process that has stopped (client.py).

For a robot that declares a real-time priority (`Realtime.devices_priority`, the Burger's), the process takes SCHED_FIFO
at it after it imports the kit's module and before it makes the models, so a firmware's child they start inherits it; a kernel that refuses ends it by an error
(`realtime`), with no fall back to the fair class. What it and its children then run at, read back from the kernel, goes
in its hello, and the client refuses a boot where that is not the declaration (client.py's `policy_refused`).

It ends, 0, on `close` or when the client's end of the channel closes, which is the physics process's death: the host's close
then ends the robot's container. The mailboxes' memfds are the client's: this process only passes them on to a program that
opens a mailbox node, and maps nothing. The models' own hooks (world.py's `Models`) are called here: `attach` at the host's
making, `tick` and `exited` by the host's loop, `fault` on the client's ask, and `close` however the process ends, an error included.
"""

from __future__ import annotations

import importlib.util
import json
import os
import socket
import sys
import time
import traceback
from importlib import import_module
from pathlib import Path

from ...moves import refused
from . import Realtime
from .tables import DEVICES, Layout, Tables
from .world import MAX_CONTROL_MESSAGE, Host, HostPhase

FAILED_CHARS = 4000  # of a traceback, in the message that says the process failed


def _receive(channel: socket.socket) -> dict | None:
    data = channel.recv(MAX_CONTROL_MESSAGE)
    return json.loads(data) if data else None


def _ask(host: Host, models, message: dict) -> dict:
    do = message["do"]
    if do == "meet":
        try:
            host.meet(message["wait_s"])
        except TimeoutError:  # the launcher's coming, or its answer as it prepared the nodes: a socket's wait of `wait_s`
            return {"met": False}
        return {"met": True}
    if do == "power_on":
        host.power_on()
        return {"t0_ns": host.t0, "t0_wall_ns": host.t0_wall}
    if do == "gap":
        return {"gap": host.gap_so_far()}
    if do == "report":
        report = host.report()
        last = report.pop("seconds")[-1]  # the open row: the client has the rest, as they ended
        return {"report": {**report, "last": last, "cpu_s": round(time.process_time(), 3),
                           "up_s": round((time.monotonic_ns() - host.t0) / 1e9, 3)}}
    if do == "kit":
        return {"kit": models.asked(message["what"])}
    if do == "fault":
        if host.phase is not HostPhase.SERVING:
            raise refused("Host", "fault", host.phase)
        models.fault(message["kind"], message["t_ns"])
        return {"ok": True}
    raise ValueError(f"no ask {do!r}")


def _answered(host: Host, models, message: dict) -> dict:
    try:
        return {"answer": message["ask"], **_ask(host, models, message)}
    except Exception as e:  # noqa: BLE001 (the client raises it, naming the ask)
        return {"answer": message["ask"], "error": f"{type(e).__name__}: {e}"}


def _tell(host: Host, models, message: dict) -> None:
    if message["tell"] == "open_gap":
        host.open_gap()
    elif message["tell"] == "close_gap":
        host.close_gap()
    else:
        raise ValueError(f"no tell {message['tell']!r}")


def _serve(channel: socket.socket, start: dict, models, mailbox_fds: tuple[int, int] | None) -> None:
    host = Host(Realtime.from_json(start["robot"]), models, root=start["root"], reference=start["reference"],
                mailbox_fds=mailbox_fds)
    if (attach := getattr(models, "attach", None)) is not None:
        attach(host)
    channel.send(json.dumps({"hello": {"pid": os.getpid(), "policy": policies(),
                                       "boot": getattr(models, "boot", None)}}).encode())
    while host.phase is not HostPhase.POWERED:  # until the clock's 0: the client's `meet` and `power_on`, one at a time
        message = _receive(channel)
        if message is None or message.get("tell") == "close":  # a boot that failed before power-on
            return
        if "tell" in message:
            raise RuntimeError(f"the client told {message['tell']!r} before the power-on, when it only asks")
        channel.send(json.dumps(_answered(host, models, message)).encode())

    def handle(message: dict) -> None:
        if "tell" in message:
            _tell(host, models, message)
        else:
            host.push(_answered(host, models, message))

    host.serve(channel, handle)
    host.close()


def _module(name: str):
    """A kit's devices module: by its dotted name, or, when it ends in `.py`, by its file (a test's kit, outside the package)."""
    if not name.endswith(".py"):
        return import_module(name)
    spec = importlib.util.spec_from_file_location(Path(name).stem, name)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


POLICY_NAMES = {os.SCHED_OTHER: "fair", os.SCHED_FIFO: "FIFO", os.SCHED_RR: "RR", os.SCHED_BATCH: "batch",
                os.SCHED_IDLE: "idle"} if hasattr(os, "SCHED_FIFO") else {}


def policy_of(pid: int) -> list:
    """`[class, priority]` that the kernel says process `pid` (0: this one) runs at: "fair" (SCHED_OTHER), "FIFO", ..."""
    return [POLICY_NAMES.get(policy := os.sched_getscheduler(pid), str(policy)), os.sched_getparam(pid).sched_priority]


def children() -> list[int]:
    """This process's children, every thread's (Linux's /proc/self/task/*/children)."""
    found = []
    for task in Path("/proc/self/task").iterdir():
        try:
            found += map(int, (task / "children").read_text().split())
        except OSError:  # a thread that ended as it was read
            pass
    return sorted(set(found))


def policies() -> dict:
    """What this process and each of its children run at, read back from the kernel: `{"devices": [class, priority],
    "children": {pid: [class, priority]}}` (`policy_of`); a child that ended as it was read is left out."""
    theirs = {}
    for pid in children():
        try:
            theirs[str(pid)] = policy_of(pid)
        except OSError:
            pass
    return {"devices": policy_of(0), "children": theirs}


def realtime(priority: int) -> None:
    """This process, and all it starts from now on, at SCHED_FIFO `priority`, for a robot that declares one
    (`Realtime.devices_priority`); nothing at 0. A kernel's refusal ends the process by an error that says so: the run is
    then RTB's failure, never one in the fair class that the robot's declaration says would void."""
    if not priority:
        return
    try:
        os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(priority))
    except OSError as e:
        raise RuntimeError(f"the devices process could not take SCHED_FIFO priority {priority} ({e.strerror}): its "
                           f"robot declares it (devices_priority), and its world's container needs --ulimit rtprio={priority} "
                           f"(rtb/trial/stack.py's realtime_args)") from None


def run(channel: socket.socket, tables_fd: int, mailbox_fds: tuple[int, int] | None) -> None:
    start = _receive(channel)
    if start is None:
        return
    start = start["start"]
    layout = Layout.from_json(start["layout"])
    tables = Tables.open(layout, tables_fd, DEVICES)
    module = _module(start["module"])  # its imports in the fair class
    realtime(Realtime.from_json(start["robot"]).devices_priority)  # before the models, so a firmware's child inherits it
    models = module.make(layout, tables, start["config"])
    try:
        _serve(channel, start, models, mailbox_fds)
    finally:
        if (close := getattr(models, "close", None)) is not None:
            close()


def main(argv: list[str]) -> None:
    channel_fd, tables_fd, *mailboxes = map(int, argv)
    for fd in (channel_fd, tables_fd, *mailboxes):
        os.set_inheritable(fd, False)  # what this process starts, if anything, takes none
    channel = socket.socket(fileno=channel_fd)
    try:
        run(channel, tables_fd, tuple(mailboxes) if mailboxes else None)
    except Exception:  # noqa: BLE001 (said to the client, best effort, and ended: its failure is RTB's)
        text = traceback.format_exc()
        print(text, file=sys.stderr, flush=True)
        try:
            channel.send(json.dumps({"failed": text[-FAILED_CHARS:]}).encode(), socket.MSG_DONTWAIT)
        except OSError:
            pass
        sys.exit(1)


if __name__ == "__main__":
    main(sys.argv[1:])
