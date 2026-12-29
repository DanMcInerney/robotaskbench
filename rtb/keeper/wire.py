"""What a keeper and its askers say to each other: a JSON object a line, on a Unix socket in the keeper's folder. A
connection's first line says what it is for (`op`):

- `status`, `disk` (what a trial's containers wrote, and what is free), and `holds` (how many more trials like this one
  would fit, and why not one more): one answer each.
- `frames`: a renderer's report of its load, with no answer.
- `trial`: **a trial's line**, which its owner holds for the trial's whole life. The keeper answers `waits` with each
  new reason, then `room`. The owner then says `boot`, `up`, `ended` and `remove`, each answered in turn. After `up` its
  world runs on the worlds' cores. With `resume`, a trial that runs already takes its line up again, and says again what
  was not answered.

A line that closes before `remove` was answered means that its owner died, and the keeper removes the trial's things. A
failure in the keeper is answered `refused` instead, and the trial stays. So `Line` raises `Closed` only for a broken
line."""

from __future__ import annotations

import json
import os
import socket
from pathlib import Path

SOCKET = "keeper.sock"  # in the keeper's folder
TRIALS = "trials"  # in the keeper's folder: a folder for each trial of what the keeper measures of it
# The labels on everything a trial makes in Docker: its keeper, its trial, its part, and the file its CPU samples go to
KEEPER, TRIAL, PART, SAMPLE = ("robotaskbench.keeper", "robotaskbench.trial", "robotaskbench.part",
                               "robotaskbench.sample")
WORLD, ROBOT, BOX, OTHER = "world", "robot", "box", "other"  # a container's part
PARTS = (WORLD, ROBOT, BOX, OTHER)
LINE_MOST = 1 << 20  # bytes: nothing said here is near it
SEND_S = 30.0


class Closed(ConnectionError):
    """The other end has gone, or the line broke."""


class Line:
    """One connection, either end."""

    def __init__(self, sock: socket.socket):
        self.sock = sock
        self._buffer = b""

    def send(self, message: dict) -> None:
        self.sock.settimeout(SEND_S)
        try:
            self.sock.sendall(json.dumps(message, separators=(",", ":")).encode("utf-8") + b"\n")
        except OSError as why:
            raise Closed(f"the line broke: {why}") from why

    def receive(self, timeout_s: float | None = None) -> dict:
        """The next message; `TimeoutError` where none came in `timeout_s`."""
        self.sock.settimeout(timeout_s)
        while b"\n" not in self._buffer:
            if len(self._buffer) > LINE_MOST:
                raise Closed("a line past any this wire carries")
            try:
                chunk = self.sock.recv(65536)
            except TimeoutError:
                raise
            except OSError as why:
                raise Closed(f"the line broke: {why}") from why
            if not chunk:
                raise Closed("the other end closed the connection")
            self._buffer += chunk
        line, _, self._buffer = self._buffer.partition(b"\n")
        return json.loads(line.decode("utf-8"))

    def closed(self) -> bool:
        """Whether the other end has closed the line. It takes nothing off it."""
        if self._buffer:
            return False
        try:
            self.sock.settimeout(0.0)
            return self.sock.recv(1, socket.MSG_PEEK) == b""
        except BlockingIOError:
            return False
        except OSError:
            return True

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass


SUN_PATH = 100  # bytes: a Unix socket's address holds 108, its closing zero among them


class _address:
    """A socket file's address: its path, or where that is too long, the same file through its folder held open
    (/proc/self/fd)."""

    def __init__(self, path: Path):
        self.path, self.fd = Path(path), None

    def __enter__(self) -> str:
        if len(os.fsencode(self.path)) <= SUN_PATH:
            return str(self.path)
        self.fd = os.open(self.path.parent, os.O_RDONLY | os.O_DIRECTORY)
        return f"/proc/self/fd/{self.fd}/{self.path.name}"

    def __exit__(self, *exc) -> None:
        if self.fd is not None:
            os.close(self.fd)


def bind(path: Path) -> socket.socket:
    """A socket that listens at `path`, in place of what a keeper before left there."""
    path = Path(path)
    path.unlink(missing_ok=True)
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    with _address(path) as address:
        sock.bind(address)
    sock.listen(128)
    return sock


def dial(path: Path, timeout_s: float = 5.0) -> socket.socket:
    """A socket connected to the one at `path`. `OSError` where none listens."""
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(timeout_s)
    try:
        with _address(Path(path)) as address:
            sock.connect(address)
    except OSError:
        sock.close()
        raise
    return sock


def connect(path: Path, timeout_s: float = 5.0) -> Line:
    """A line to the keeper at `path`. `OSError` where none listens."""
    return Line(dial(path, timeout_s))
