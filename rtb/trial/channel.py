"""The task channel: a solver's own way to the world that judges it, beside its robot's interface.

It is a Unix stream socket at the path in `RTB_TASKS`. A line is one JSON object, and so is its answer:

    {"op": "status"}                      the time, the limit, whether its part is over, and the task given
    {"op": "task"}                        the task given now: its number, its sentence, whether it is over
    {"op": "report", "answer": "kitchen"} the answer to a task that asks a question
    {"op": "close", "task": 1}            it is done with the task of that number
    {"op": "usage", "usd": 0.12}          what it has spent so far (tokens_in, tokens_out, tokens_cached_in, usd,
                                          turns, tool_calls): the record's cost, which is unknown without it
    {"op": "signal", "kind": "rate_limit"} its model's provider refused it
    {"op": "radio", "text": "ready"}      broadcast over the simulated radio (omit text to read messages)

`rtb-task` (rtb/box/rtb_task.py) is the same for a shell. requests.py has each op's fields, and live.py what it
answers.

The world answers in the thread that steps its physics, so what a solver sends must cost it little, whatever it is: each
side has one request answered in its turn, a line has a longest length, and nothing waits for a client to read."""

from __future__ import annotations

import json
import os
import socket
import time
import traceback
from collections.abc import Callable, Iterable
from pathlib import Path
from select import select

from ..core.requests import Request, parse

ENV = "RTB_TASKS"  # the box's name for the socket's path
MAX_LINE = 64 * 1024  # bytes
MOST_OPEN = 16  # connections at once: `rtb-task` opens one for each call, a program one for its run
LATE_S = 0.001  # for what has come, once a tick's moment is here


def refusal(why: str) -> dict:
    return {"ok": False, "reason": why}


class Channel:
    """One solver's socket, and who is connected to it."""

    def __init__(self, path: str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.unlink(missing_ok=True)
        self.listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.listener.setblocking(False)
        self.listener.bind(path)
        os.chmod(path, 0o666)  # a solver runs as its image's own user
        self.listener.listen(MOST_OPEN)
        self.unread: dict[socket.socket, bytes] = {}  # what each connection has sent that is not answered yet

    @property
    def asked(self) -> socket.socket | None:
        """A connection whose whole request is here."""
        return next((conn for conn, got in self.unread.items() if b"\n" in got), None)

    def take(self, ready: set, reply: Callable[[Request], dict]) -> None:
        """One thing that waits here: a connection, a request to answer, or more of one. With as many connections open as
        there may be, what waits on them comes before a new one: some may have closed."""
        waiting = next((conn for conn in self.unread if conn in ready), None)
        if self.listener in ready and (len(self.unread) < MOST_OPEN or not (self.asked or waiting)):
            conn, _ = self.listener.accept()
            conn.setblocking(False)
            self.unread[conn] = b""
            if len(self.unread) > MOST_OPEN:
                self._refuse(conn, f"at most {MOST_OPEN} connections at once")
        elif (conn := self.asked) is not None:
            line, _, rest = self.unread.pop(conn).partition(b"\n")
            self.unread[conn] = rest  # last in line again
            if line.strip():
                self._say(conn, answer(line, reply))
        elif waiting is not None:
            try:
                more = waiting.recv(MAX_LINE)
            except OSError:
                more = b""
            self.unread[waiting] += more
            if not more:
                self._drop(waiting)
            elif len(self.unread[waiting]) > MAX_LINE and b"\n" not in more:
                self._refuse(waiting, f"a request is at most {MAX_LINE} bytes")

    def _say(self, conn: socket.socket, reply: dict) -> None:
        try:
            conn.sendall(json.dumps(reply).encode() + b"\n")
        except OSError:  # it has gone, or reads nothing
            self._drop(conn)

    def _refuse(self, conn: socket.socket, why: str) -> None:
        self._say(conn, refusal(why))
        self._drop(conn)

    def _drop(self, conn: socket.socket) -> None:
        self.unread.pop(conn, None)
        conn.close()

    def close(self) -> None:
        for conn in (self.listener, *self.unread):
            conn.close()
        self.path.unlink(missing_ok=True)


def answer(line: bytes, reply: Callable[[Request], dict]) -> dict:
    try:
        request = parse(line)
    except ValueError as why:
        return refusal(str(why))
    try:
        return reply(request)
    except Exception as e:  # noqa: BLE001 (RTB's fault, which a solver must not be able to end the world by)
        traceback.print_exc()
        return refusal(f"request failed: {type(e).__name__}")


def ready(channels: Iterable[Channel], wait_s: float) -> set | None:
    """What waits on the channels: their sockets with something to read. None if nothing does in `wait_s`."""
    asked = any(channel.asked is not None for channel in channels)
    found, _, _ = select([sock for channel in channels for sock in (channel.listener, *channel.unread)], [], [],
                         0 if asked else max(0.0, wait_s))
    return set(found) if found or asked else None


def serve(served: dict[Channel, Callable[[Request], dict]], pacer, until: float) -> None:
    """Answer what comes until the wall's clock reads `until`. Once it does, what has come already has `LATE_S` more."""
    began = time.perf_counter()
    while True:
        waited = time.perf_counter()
        came = ready(served, until - pacer.wall_s())
        pacer.idle(time.perf_counter() - waited)  # waiting is no stage's cost
        if came is None:
            return
        for channel, reply in served.items():
            channel.take(came, reply)
        if pacer.wall_s() >= until and time.perf_counter() - began >= LATE_S:
            return
