"""The devices process: a `Host` (world.py) in an interpreter of its own, so a robot's device call is answered at once
whatever the physics' step is doing. The physics process starts it (client.py) with descriptors it inherits: its end of
a `SOCK_SEQPACKET` pair, the tables' memfd and the mailboxes' two. Each message is one JSON object:
- the client's first, `{"start": {"robot", "reference", "root", "module", "layout", "config"}}`, is answered by
  `{"hello": {"boot"}}`: what the kit's models recorded of their making;
- an ask, `{"ask": n, "do": ...}`, is answered by `{"answer": n, ...}`, or `{"answer": n, "error": text}`;
- a tell (`open_gap`, `close_gap`, `close`) has no answer. Before the power-on only `close` may come;
- by itself it says each second's row as it ends (`{"row": {...}}`), each unit's exit, and `{"failed": text}` once.

It ends on `close`, or when the client's end closes, which is the physics process's death, and the robot's container
with it. The kit's `module` gives the models (links.py's `Models`) by `make(layout, tables, config)`. A kit with none has
only mailboxes, which the physics answers.
"""

from __future__ import annotations

import importlib.util
import json
import os
import socket
import sys
import traceback
from importlib import import_module
from pathlib import Path

from ..links import Models
from . import Realtime
from .tables import DEVICES, Layout, Tables
from .world import MAX_CONTROL_MESSAGE, Host

FAILED_CHARS = 4000  # of a traceback, in the message that says the process failed


def _receive(channel: socket.socket) -> dict | None:
    data = channel.recv(MAX_CONTROL_MESSAGE)
    return json.loads(data) if data else None


def _ask(host: Host, models: Models, message: dict) -> dict:
    do = message["do"]
    if do == "meet":
        try:
            host.meet(message["wait_s"])
        except TimeoutError:  # the launcher didn't come or didn't answer: the client fails the boot, with no error here
            return {"met": False}
        return {"met": True}
    if do == "power_on":
        host.power_on()
        return {"t0_ns": host.t0, "t0_wall_ns": host.t0_wall}
    if do == "gap":
        return {"gap": host.gap_so_far()}
    if do == "report":
        return {"report": host.report()}
    if do == "kit":
        return {"kit": models.asked(message["what"])}
    raise ValueError(f"no ask {do!r}")


def _answered(host: Host, models: Models, message: dict) -> dict:
    try:
        return {"answer": message["ask"], **_ask(host, models, message)}
    except Exception as e:  # noqa: BLE001 (the client raises it, naming the ask)
        return {"answer": message["ask"], "error": f"{type(e).__name__}: {e}"}


def _tell(host: Host, message: dict) -> None:
    if message["tell"] == "open_gap":
        host.open_gap()
    elif message["tell"] == "close_gap":
        host.close_gap()
    else:
        raise ValueError(f"no tell {message['tell']!r}")


def _serve(channel: socket.socket, start: dict, models: Models, mailbox_fds: tuple[int, int] | None) -> None:
    host = Host(Realtime.from_json(start["robot"]), models, root=start["root"], reference=start["reference"],
                mailbox_fds=mailbox_fds)
    channel.send(json.dumps({"hello": {"boot": models.boot}}).encode())
    while host.t0 is None:  # until the clock's 0: the client's `meet` and `power_on`, one at a time
        message = _receive(channel)
        if message is None or message.get("tell") == "close":  # a boot that failed before power-on
            return
        if "tell" in message:
            raise RuntimeError(f"the client told {message['tell']!r} before the power-on, when it only asks")
        channel.send(json.dumps(_answered(host, models, message)).encode())

    def handle(message: dict) -> None:
        if "tell" in message:
            _tell(host, message)
        else:
            host.push(_answered(host, models, message))

    host.serve(channel, handle)


def module(name: str):
    """A kit's devices module, by its dotted name or, for a test's kit outside the package, its `.py` file."""
    if not name.endswith(".py"):
        return import_module(name)
    spec = importlib.util.spec_from_file_location(Path(name).stem, name)
    made = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = made
    spec.loader.exec_module(made)
    return made


def realtime(priority: int) -> None:
    """This process, and all it starts, at SCHED_FIFO `priority` (0: as it is). A refusal ends it, never the fair
    class."""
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
    kit = module(start["module"]) if start["module"] else None  # its imports in the fair class
    realtime(Realtime.from_json(start["robot"]).devices_priority)  # before the models, so a firmware's child inherits it
    models = kit.make(layout, tables, start["config"]) if kit else Models()
    try:
        _serve(channel, start, models, mailbox_fds)
    finally:
        models.close()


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
