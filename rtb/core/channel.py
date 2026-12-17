"""The task channel: a solver's own way to the world that judges it, beside its robot's interface.

A solver's contract gives it a Unix stream socket at the path in `RTB_TASKS`.
It sends one JSON object a line and reads one JSON object a line back:

    {"op": "status"}                      the time, the limit, whether its part is over, and the task given
    {"op": "task"}                        the task given now: its number, its sentence, whether it is over
    {"op": "report", "answer": "kitchen"} the answer to a task that asks a question
    {"op": "close", "task": 1}            it is done with the task of that number
    {"op": "usage", "usd": 0.12}          what it has spent so far (tokens_in, tokens_out, tokens_cached_in, usd,
                                          turns, tool_calls): the record's cost, which is unknown without it

    {"op": "radio", "text": "ready"}      broadcast over the simulated radio (omit text to read messages)

What each answers is the bridge's to say (rtb/core/bridge.py): this module carries
a request to the world's bridge and the answer back, and judges nothing. `rtb-task` (rtb/box/rtb_task.py) is the same
for a shell.

It is a program of its own, which the world starts beside itself (`python -m rtb.trial --tasks`, rtb/trial/world.py):

    python -m rtb.core.channel /run/rtb/tasks ipc:///run/rtb-world/bridge

so nothing a solver sends is read in the world's own process, whose thread steps the physics. One request is carried
at a time, and the next is read only once its answer has gone back, so a solver that floods its channel is answered
no faster than the bridge answers, and costs the machine no more. A line of more than `MAX_LINE` bytes, or more than
`MOST_OPEN` connections at once, is refused and its connection closed. A request the world gives no answer to in
`ANSWER_S` is answered here, saying so.
"""

from __future__ import annotations

import json
import os
import selectors
import socket
import sys

from .bridge_client import BridgeClient

OPS = ("status", "task", "report", "close", "usage", "signal", "radio")
MAX_LINE = 64 * 1024  # bytes of a request: the bridge's own bound on one (MAX_REQUEST_BYTES)
MOST_OPEN = 16  # connections at once: `rtb-task` opens one for each call, a program one for its run
ANSWER_S = 5.0  # for the world's answer: it answers between its ticks, 50 ms apart
READ_BYTES = 65536
ENV = "RTB_TASKS"  # the box's name for the socket's path


def refusal(why: str) -> dict:
    return {"ok": False, "reason": why}


def read(line: bytes) -> dict:
    """A line as the request it is, or raise ValueError saying why it is none: a JSON object whose `op` is one of
    `OPS`. Its other fields are the bridge's to read (rtb/core/requests.py)."""
    try:
        msg = json.loads(line)
    except (ValueError, RecursionError):
        raise ValueError("a request is one JSON object on a line") from None
    if not isinstance(msg, dict):
        raise ValueError("a request is one JSON object on a line")
    if msg.get("op") not in OPS:
        raise ValueError(f"a request's `op` is one of {list(OPS)}")
    return msg


class _Open:
    """One connection: what it has sent that is no whole line yet."""

    def __init__(self, sock: socket.socket):
        self.sock, self.buffer = sock, b""


def serve(path: str, endpoint: str, stop=lambda: False) -> None:
    """Listen at the Unix socket `path` and carry each request to the bridge at `endpoint`, until `stop()`. The socket
    is there, for anyone to connect to (a solver runs as its image's own user), once this has bound it."""
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(path)
    os.chmod(path, 0o666)
    listener.listen(MOST_OPEN)
    listener.setblocking(False)
    bridge = BridgeClient(endpoint, timeout_ms=int(ANSWER_S * 1000))
    waiting = selectors.DefaultSelector()
    waiting.register(listener, selectors.EVENT_READ)
    opened: dict[socket.socket, _Open] = {}

    def close(conn: socket.socket) -> None:
        waiting.unregister(conn)
        opened.pop(conn, None)
        conn.close()

    def say(conn: socket.socket, reply: dict) -> bool:
        """The reply's line, sent whole; False for a client that has gone or won't read (its connection is closed)."""
        try:
            conn.settimeout(ANSWER_S)
            conn.sendall(json.dumps(reply).encode("utf-8") + b"\n")
            conn.setblocking(False)
            return True
        except OSError:
            close(conn)
            return False

    def answer(line: bytes) -> dict:
        try:
            msg = read(line)
        except ValueError as why:
            return refusal(str(why))
        try:
            return bridge.ask(msg.pop("op"), **msg)
        except Exception as why:  # noqa: BLE001 (no answer, or none that is JSON: the solver is told, and this goes on)
            return refusal(f"the world gave no answer in {ANSWER_S:g} s ({type(why).__name__}): it may be over")

    try:
        while not stop():
            for key, _ in waiting.select(timeout=0.2):
                conn = key.fileobj
                if conn is listener:
                    try:
                        new, _ = listener.accept()
                    except OSError:
                        continue
                    if len(opened) >= MOST_OPEN:
                        try:
                            new.sendall(json.dumps(refusal(f"at most {MOST_OPEN} connections at once")).encode() + b"\n")
                        except OSError:
                            pass
                        new.close()
                        continue
                    new.setblocking(False)
                    waiting.register(new, selectors.EVENT_READ)
                    opened[new] = _Open(new)
                    continue
                mine = opened[conn]
                try:
                    more = conn.recv(READ_BYTES)
                except BlockingIOError:
                    continue
                except OSError:
                    more = b""
                if not more:
                    close(conn)
                    continue
                mine.buffer += more
                while conn in opened and b"\n" in mine.buffer:
                    line, _, mine.buffer = mine.buffer.partition(b"\n")
                    if len(line) > MAX_LINE:
                        if say(conn, refusal(f"a request is at most {MAX_LINE} bytes")):
                            close(conn)
                        break
                    if line.strip():
                        say(conn, answer(line))
                if conn in opened and len(mine.buffer) > MAX_LINE:  # a line that never ends
                    if say(conn, refusal(f"a request is at most {MAX_LINE} bytes")):
                        close(conn)
    finally:
        for conn in list(opened):
            close(conn)
        waiting.close()
        listener.close()
        bridge.disconnect()
        try:
            os.unlink(path)
        except OSError:
            pass


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: python -m rtb.core.channel SOCKET BRIDGE", file=sys.stderr)
        return 2
    try:
        serve(*argv)
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
